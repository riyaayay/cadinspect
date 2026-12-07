"""Native-resolution mask warp and anchored per-part local offset refinement (S3)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from cad_inspect.config import InspectConfig
from cad_inspect.mask_utils import warp_id_mask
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


def _compute_search_radius(anchor_area: int, config: InspectConfig) -> int:
    """r_k = clamp(0.5 * d_k, 8, 40) with d_k the anchor equivalent diameter."""
    if anchor_area <= 0:
        return config.refine_r_min_px
    d_k = 2.0 * math.sqrt(float(anchor_area) / math.pi)
    r_k = int(round(config.refine_d_factor * d_k))
    return max(config.refine_r_min_px, min(config.refine_r_max_px, r_k))


def _transform_point(H: np.ndarray, pt: tuple[float, float]) -> tuple[float, float]:
    vec = H @ np.array([pt[0], pt[1], 1.0], dtype=np.float64)
    w = float(vec[2]) if abs(float(vec[2])) > 1e-9 else 1.0
    return (float(vec[0] / w), float(vec[1] / w))


def _extract_anchor_mask_in_real(
    warped_id_map: np.ndarray,
    part: PartSpec,
    H: np.ndarray,
) -> np.ndarray:
    """Extract the warped part mask restricted around the H-transformed anchor cluster."""
    full_mask = (warped_id_map == part.part_id).astype(np.uint8)
    if not np.any(full_mask) or part.anchor_bbox is None:
        return full_mask

    # Transform CAD anchor_bbox corners into real coordinates and pad slightly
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

    dist_tf = real_maps["dist_tf"]
    real_grad = real_maps["grad_mag"]
    real_gx = real_maps["gx"]
    real_gy = real_maps["gy"]
    real_g_norm = np.maximum(np.hypot(real_gx, real_gy), 1e-6)
    real_ux = real_gx / real_g_norm
    real_uy = real_gy / real_g_norm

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
            )
            continue

        bx, by, bw, bh = cv2.boundingRect(anchor_mask)
        warped_bbox = (int(bx), int(by), int(bw), int(bh))
        r_k = _compute_search_radius(part.anchor_area, config)

        # If alignment FAILED, skip offset search and report zero offset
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
            )
            continue

        # Compute 1-px inner boundary and padded local normals on the cropped anchor mask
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
        c_ux = cgx[pts_y_p, pts_x_p] / c_norm
        c_uy = cgy[pts_y_p, pts_x_p] / c_norm

        gx_abs = (pts_x_p - pad + bx).astype(np.int32)
        gy_abs = (pts_y_p - pad + by).astype(np.int32)

        # Deterministic subsampling for very large boundary sets (e.g., main box)
        max_pts = 1500
        if len(gx_abs) > max_pts:
            idx = np.linspace(0, len(gx_abs) - 1, max_pts, dtype=np.int32)
            gx_abs = gx_abs[idx]
            gy_abs = gy_abs[idx]
            c_ux = c_ux[idx]
            c_uy = c_uy[idx]

        sigma = max(1e-3, float(config.edge_sigma_px))

        def _score_shift(dx: int, dy: int) -> float:
            sx = gx_abs + dx
            sy = gy_abs + dy
            inb = (sx >= 0) & (sx < w_img) & (sy >= 0) & (sy < h_img)
            if int(np.count_nonzero(inb)) < max(4, len(gx_abs) // 4):
                return -1.0
            sx_v = sx[inb]
            sy_v = sy[inb]
            d_val = dist_tf[sy_v, sx_v]
            cos_align = np.abs(c_ux[inb] * real_ux[sy_v, sx_v] + c_uy[inb] * real_uy[sy_v, sx_v])
            orient_edge = float(np.mean(np.exp(-d_val / sigma) * cos_align))
            grad_val = float(np.mean(real_grad[sy_v, sx_v]))
            reg_penalty = config.refine_offset_penalty * math.hypot(dx, dy)
            return config.refine_edge_weight * orient_edge + config.refine_grad_weight * grad_val - reg_penalty

        # Coarse step grid then 1 px local refinement
        step = max(1, config.refine_step_px)
        best_dx, best_dy = 0, 0
        best_score = _score_shift(0, 0)
        for dy in range(-r_k, r_k + 1, step):
            for dx in range(-r_k, r_k + 1, step):
                sc = _score_shift(dx, dy)
                if sc > best_score:
                    best_score = sc
                    best_dx, best_dy = dx, dy

        if step > 1:
            cx0, cy0 = best_dx, best_dy
            fine_step = max(1, config.refine_fine_step_px)
            for dy in range(max(-r_k, cy0 - step), min(r_k, cy0 + step) + 1, fine_step):
                for dx in range(max(-r_k, cx0 - step), min(r_k, cx0 + step) + 1, fine_step):
                    sc = _score_shift(dx, dy)
                    if sc > best_score:
                        best_score = sc
                        best_dx, best_dy = dx, dy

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
        )

    return warped_id_map, states
