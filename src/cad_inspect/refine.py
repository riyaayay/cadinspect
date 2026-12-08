"""Native-resolution mask warp and anchored per-part local offset refinement (S3)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from cad_inspect.config import InspectConfig
from cad_inspect.mask_utils import warp_id_mask
from cad_inspect.preprocess import effective_edge_sigma
from cad_inspect.schemas import AlignmentResult, PartSpec


@dataclass
class RefinedPartState:
    """Native-resolution warped & locally refined geometry for one part."""

    part_id: int
    anchor_used: bool
    refine_offset_px: tuple[float, float]
    search_radius_px: int
    area_cad_px: int
    area_real_px: int
    bbox_real: tuple[int, int, int, int] | None
    warped_anchor_bbox: tuple[int, int, int, int] | None
    refined_anchor_bbox: tuple[int, int, int, int] | None
    refine_residual: float | None = None


def _compute_search_radius(anchor_area: int, config: InspectConfig) -> int:
    """r_k = clamp(0.5 * d_k, 8, 40) with d_k the anchor equivalent diameter."""
    if anchor_area <= 0:
        return config.refine_r_min_px
    d_k = 2.0 * math.sqrt(float(anchor_area) / math.pi)
    r_k = int(round(config.refine_d_factor * d_k))
    return max(config.refine_r_min_px, min(config.refine_r_max_px, r_k))


def _eval_shift_batch(
    centers_xy: np.ndarray,
    b_dx: np.ndarray,
    b_dy: np.ndarray,
    c_ux: np.ndarray,
    c_uy: np.ndarray,
    dx: int,
    dy: int,
    dist_tf: np.ndarray,
    real_grad: np.ndarray,
    real_ux: np.ndarray,
    real_uy: np.ndarray,
    config: InspectConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate vectorized refinement objective & mean chamfer residual for K centers at (dx, dy)."""
    h_img, w_img = dist_tf.shape[:2]
    # centers_xy: (K, 2), b_dx/b_dy: (P,) -> (K, P)
    sx = centers_xy[:, 0:1] + b_dx[None, :] + dx
    sy = centers_xy[:, 1:2] + b_dy[None, :] + dy
    inb = (sx >= 0) & (sx < w_img) & (sy >= 0) & (sy < h_img)
    sx_c = np.clip(sx, 0, w_img - 1)
    sy_c = np.clip(sy, 0, h_img - 1)

    d_val = dist_tf[sy_c, sx_c]
    cos_align = np.abs(c_ux[None, :] * real_ux[sy_c, sx_c] + c_uy[None, :] * real_uy[sy_c, sx_c])
    sigma = max(1e-3, effective_edge_sigma(w_img, h_img, config))
    orient_edge = np.exp(-d_val / sigma) * cos_align
    grad_val = real_grad[sy_c, sx_c]

    w_inb = inb.astype(np.float32)
    cnt = np.sum(w_inb, axis=1)
    min_req = max(4, len(b_dx) // 4)
    denom = np.maximum(cnt, 1.0)

    mean_orient = np.sum(orient_edge * w_inb, axis=1) / denom
    mean_grad = np.sum(grad_val * w_inb, axis=1) / denom
    mean_chamfer = np.sum(d_val * w_inb, axis=1) / denom

    reg_penalty = config.refine_offset_penalty * math.hypot(dx, dy)
    scores = config.refine_edge_weight * mean_orient + config.refine_grad_weight * mean_grad - reg_penalty
    scores = np.where(cnt >= min_req, scores, -1.0)
    mean_chamfer = np.where(cnt >= min_req, mean_chamfer, 999.0)
    return scores.astype(np.float64), mean_chamfer.astype(np.float64)


def search_best_offsets_batch(
    centers_xy: np.ndarray,
    b_dx: np.ndarray,
    b_dy: np.ndarray,
    c_ux: np.ndarray,
    c_uy: np.ndarray,
    r_k: int,
    real_maps: dict[str, np.ndarray],
    real_ux: np.ndarray,
    real_uy: np.ndarray,
    config: InspectConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run coarse-to-fine [-r_k, r_k]^2 offset search in parallel across K centers.

    Returns (best_dx, best_dy, best_residual_px) of shape (K,).
    """
    K = len(centers_xy)
    if K == 0 or len(b_dx) == 0:
        return np.zeros(K, dtype=np.int32), np.zeros(K, dtype=np.int32), np.full(K, 999.0)

    dist_tf = real_maps["dist_tf"]
    real_grad = real_maps["grad_mag"]
    centers_i = np.round(centers_xy).astype(np.int32)

    best_scores, best_res = _eval_shift_batch(
        centers_i, b_dx, b_dy, c_ux, c_uy, 0, 0, dist_tf, real_grad, real_ux, real_uy, config
    )
    best_dx = np.zeros(K, dtype=np.int32)
    best_dy = np.zeros(K, dtype=np.int32)

    step = max(1, config.refine_step_px)
    for dy in range(-r_k, r_k + 1, step):
        for dx in range(-r_k, r_k + 1, step):
            if dx == 0 and dy == 0:
                continue
            sc, res = _eval_shift_batch(
                centers_i, b_dx, b_dy, c_ux, c_uy, dx, dy, dist_tf, real_grad, real_ux, real_uy, config
            )
            better = sc > best_scores
            if np.any(better):
                best_scores = np.where(better, sc, best_scores)
                best_res = np.where(better, res, best_res)
                best_dx = np.where(better, dx, best_dx)
                best_dy = np.where(better, dy, best_dy)

    if step > 1:
        fine_step = max(1, config.refine_fine_step_px)
        cx0 = best_dx.copy()
        cy0 = best_dy.copy()
        for fdy in range(-step, step + 1, fine_step):
            for fdx in range(-step, step + 1, fine_step):
                if fdx == 0 and fdy == 0:
                    continue
                cand_dx = np.clip(cx0 + fdx, -r_k, r_k)
                cand_dy = np.clip(cy0 + fdy, -r_k, r_k)
                # Evaluate shifted centers directly via centers_i + (cand_dx, cand_dy)
                shifted_centers = centers_i + np.stack([cand_dx, cand_dy], axis=1)
                sc, res = _eval_shift_batch(
                    shifted_centers, b_dx, b_dy, c_ux, c_uy, 0, 0, dist_tf, real_grad, real_ux, real_uy, config
                )
                # Apply the same offset regularization penalty as coarse pass
                reg_pen = config.refine_offset_penalty * np.hypot(cand_dx, cand_dy)
                sc = np.where(sc > -0.5, sc - reg_pen, sc)
                better = sc > best_scores
                if np.any(better):
                    best_scores = np.where(better, sc, best_scores)
                    best_res = np.where(better, res, best_res)
                    best_dx = np.where(better, cand_dx, best_dx)
                    best_dy = np.where(better, cand_dy, best_dy)

    return best_dx, best_dy, best_res


def _extract_anchor_mask_in_real(
    warped_id_map: np.ndarray,
    part: PartSpec,
    H: np.ndarray,
) -> np.ndarray:
    """Extract the warped part mask restricted around the H-transformed anchor cluster."""
    full_mask = (warped_id_map == part.part_id).astype(np.uint8)
    if not np.any(full_mask) or part.anchor_bbox is None:
        return full_mask

    ax, ay, aw, ah = part.anchor_bbox
    corners = np.array(
        [[ax, ay], [ax + aw, ay], [ax + aw, ay + ah], [ax, ay + ah]],
        dtype=np.float32,
    ).reshape(-1, 1, 2)
    t_corners = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    h_img, w_img = warped_id_map.shape[:2]
    pad = max(8, int(round(0.15 * max(aw, ah))))
    x0 = max(0, int(np.floor(t_corners[:, 0].min())) - pad)
    y0 = max(0, int(np.floor(t_corners[:, 1].min())) - pad)
    x1 = min(w_img, int(np.ceil(t_corners[:, 0].max())) + pad)
    y1 = min(h_img, int(np.ceil(t_corners[:, 1].max())) + pad)

    roi = np.zeros_like(full_mask)
    if x1 > x0 and y1 > y0:
        roi[y0:y1, x0:x1] = full_mask[y0:y1, x0:x1]
    if np.any(roi):
        return roi
    return full_mask


def refine_parts(
    id_map: np.ndarray,
    parts: list[PartSpec],
    alignment: AlignmentResult,
    real_maps: dict[str, np.ndarray],
    config: InspectConfig,
) -> tuple[np.ndarray, dict[int, RefinedPartState]]:
    """Warp ID mask at native resolution and search local offset t_k in [-r_k, r_k]^2 around anchor."""
    h_img, w_img = real_maps["dist_tf"].shape[:2]
    H = np.asarray(alignment.H, dtype=np.float64)
    warped_id_map = warp_id_mask(id_map, H, (w_img, h_img), parts, config)

    real_gx = real_maps["gx"]
    real_gy = real_maps["gy"]
    real_g_norm = np.maximum(np.hypot(real_gx, real_gy), 1e-6)
    real_ux = (real_gx / real_g_norm).astype(np.float32)
    real_uy = (real_gy / real_g_norm).astype(np.float32)

    states: dict[int, RefinedPartState] = {}
    boundary_kernel = np.ones((3, 3), dtype=np.uint8)

    for part in parts:
        if part.visibility_class in ("NOT_VISIBLE", "SPECKLE"):
            states[part.part_id] = RefinedPartState(
                part_id=part.part_id,
                anchor_used=False,
                refine_offset_px=(0.0, 0.0),
                search_radius_px=0,
                area_cad_px=part.pixel_area,
                area_real_px=0,
                bbox_real=None,
                warped_anchor_bbox=None,
                refined_anchor_bbox=None,
                refine_residual=None,
            )
            continue

        anchor_mask = _extract_anchor_mask_in_real(warped_id_map, part, H)
        area_real = int(np.count_nonzero(anchor_mask))
        if area_real == 0 or part.anchor_centroid is None:
            states[part.part_id] = RefinedPartState(
                part_id=part.part_id,
                anchor_used=False,
                refine_offset_px=(0.0, 0.0),
                search_radius_px=0,
                area_cad_px=part.pixel_area,
                area_real_px=0,
                bbox_real=None,
                warped_anchor_bbox=None,
                refined_anchor_bbox=None,
                refine_residual=None,
            )
            continue

        bx, by, bw, bh = cv2.boundingRect(anchor_mask)
        warped_bbox = (int(bx), int(by), int(bw), int(bh))
        r_k = _compute_search_radius(part.anchor_area, config)

        if alignment.status == "FAILED":
            states[part.part_id] = RefinedPartState(
                part_id=part.part_id,
                anchor_used=True,
                refine_offset_px=(0.0, 0.0),
                search_radius_px=r_k,
                area_cad_px=part.pixel_area,
                area_real_px=area_real,
                bbox_real=warped_bbox,
                warped_anchor_bbox=warped_bbox,
                refined_anchor_bbox=warped_bbox,
                refine_residual=None,
            )
            continue

        crop = anchor_mask[by : by + bh, bx : bx + bw]
        pad = 4
        crop_p = np.pad(crop, pad, mode="constant", constant_values=0)
        eroded_p = cv2.erode(crop_p, boundary_kernel)
        boundary_p = crop_p - eroded_p
        pts_y_p, pts_x_p = np.where(boundary_p > 0)
        if len(pts_x_p) == 0:
            pts_y_p, pts_x_p = np.where(crop_p > 0)

        crop_f = cv2.GaussianBlur(crop_p.astype(np.float32), (0, 0), sigmaX=1.0)
        cgx = cv2.Sobel(crop_f, cv2.CV_32F, 1, 0, ksize=3)
        cgy = cv2.Sobel(crop_f, cv2.CV_32F, 0, 1, ksize=3)
        c_norm = np.maximum(np.hypot(cgx[pts_y_p, pts_x_p], cgy[pts_y_p, pts_x_p]), 1e-6)
        c_ux = (cgx[pts_y_p, pts_x_p] / c_norm).astype(np.float32)
        c_uy = (cgy[pts_y_p, pts_x_p] / c_norm).astype(np.float32)

        cx_mid = int(round(bw / 2.0))
        cy_mid = int(round(bh / 2.0))
        b_dx = (pts_x_p - pad - cx_mid).astype(np.int32)
        b_dy = (pts_y_p - pad - cy_mid).astype(np.int32)

        if len(b_dx) > config.refine_max_pts:
            idx = np.linspace(0, len(b_dx) - 1, config.refine_max_pts, dtype=np.int32)
            b_dx = b_dx[idx]
            b_dy = b_dy[idx]
            c_ux = c_ux[idx]
            c_uy = c_uy[idx]

        center = np.array([[bx + cx_mid, by + cy_mid]], dtype=np.float64)
        dx_arr, dy_arr, res_arr = search_best_offsets_batch(
            center, b_dx, b_dy, c_ux, c_uy, r_k, real_maps, real_ux, real_uy, config
        )
        best_dx = int(dx_arr[0])
        best_dy = int(dy_arr[0])
        best_res = round(float(res_arr[0]), 4)

        rx0 = max(0, min(w_img - 1, bx + best_dx))
        ry0 = max(0, min(h_img - 1, by + best_dy))
        rw = max(1, min(w_img - rx0, bw))
        rh = max(1, min(h_img - ry0, bh))
        refined_bbox = (int(rx0), int(ry0), int(rw), int(rh))

        states[part.part_id] = RefinedPartState(
            part_id=part.part_id,
            anchor_used=True,
            refine_offset_px=(float(best_dx), float(best_dy)),
            search_radius_px=r_k,
            area_cad_px=part.pixel_area,
            area_real_px=area_real,
            bbox_real=refined_bbox,
            warped_anchor_bbox=warped_bbox,
            refined_anchor_bbox=refined_bbox,
            refine_residual=best_res,
        )

    return warped_id_map, states
