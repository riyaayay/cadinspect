"""Presence engine: hard-negative decoys, content-match, area-stratified z, sibling split/MAD, and optional DINOv2."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from cad_inspect.config import InspectConfig
from cad_inspect.preprocess import effective_edge_sigma, effective_edge_tol
from cad_inspect.refine import RefinedPartState, search_best_offsets_batch
from cad_inspect.schemas import AlignmentResult, PartInspectionResult, PartSpec, Verdict


def _zncc(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 9:
        return 0.0
    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    am = af - np.mean(af)
    bm = bf - np.mean(bf)
    denom = float(np.linalg.norm(am) * np.linalg.norm(bm))
    if denom < 1e-9:
        return 0.0
    return float(np.dot(am, bm) / denom)


def _pure_hog_vec(patch_bgr: np.ndarray, sz: int, bins: int, mask_u8: np.ndarray | None = None) -> np.ndarray:
    """L2-normalized 4x4 spatial gradient-orientation histogram (lighting/polarity robust)."""
    if patch_bgr.size == 0:
        return np.zeros(16 * bins, dtype=np.float64)
    gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY) if patch_bgr.ndim == 3 else patch_bgr
    resized = cv2.resize(gray, (sz, sz), interpolation=cv2.INTER_AREA).astype(np.float32)
    gx = cv2.Sobel(resized, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(resized, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    if mask_u8 is not None and mask_u8.size > 0:
        m_res = cv2.resize(mask_u8, (sz, sz), interpolation=cv2.INTER_NEAREST) > 0
        mag = np.where(m_res, mag, 0.0)
    ang = (np.degrees(np.arctan2(gy, gx)) % 180.0)
    bin_idx = np.clip((ang / (180.0 / bins)).astype(np.int32), 0, bins - 1)

    grid = 4
    cell_h = max(1, sz // grid)
    cell_w = max(1, sz // grid)
    feats: list[np.ndarray] = []
    for r in range(grid):
        for c in range(grid):
            r0, r1 = r * cell_h, min(sz, (r + 1) * cell_h)
            c0, c1 = c * cell_w, min(sz, (c + 1) * cell_w)
            hist = np.bincount(
                bin_idx[r0:r1, c0:c1].ravel(),
                weights=mag[r0:r1, c0:c1].ravel(),
                minlength=bins,
            )
            feats.append(hist)
    vec = np.concatenate(feats).astype(np.float64)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-9 else vec


def _hog_descriptor(patch_bgr: np.ndarray, config: InspectConfig) -> np.ndarray:
    """Torch-free L2-normalized spatial HOG + Z-normalized grayscale descriptor on canonical resize."""
    hog_vec = _pure_hog_vec(patch_bgr, config.sibling_hog_size, config.sibling_hog_bins)

    gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY) if patch_bgr.ndim == 3 else patch_bgr
    gsz = config.sibling_gray_size
    g_small = cv2.resize(gray, (gsz, gsz), interpolation=cv2.INTER_AREA).astype(np.float64)
    g_std = max(float(np.std(g_small)), 1.0)
    g_vec = ((g_small - float(np.mean(g_small))) / g_std).ravel()
    g_norm = float(np.linalg.norm(g_vec))
    if g_norm > 1e-9:
        g_vec /= g_norm

    combined = np.concatenate([hog_vec * config.sibling_hog_weight, g_vec * config.sibling_gray_weight])
    c_norm = float(np.linalg.norm(combined))
    return combined / c_norm if c_norm > 1e-9 else combined


_DINO_CACHE: dict[str, Any] = {}


def _dino_embedding(
    img: np.ndarray,
    bbox: tuple[int, int, int, int],
    config: InspectConfig,
) -> np.ndarray:
    """Extract L2-normalized DINOv2 CLS embedding on expanded anchor crop (lazy torch import)."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "--use-dino requires optional extras from requirements-extra.txt (torch, torchvision)."
        ) from exc

    if "model" not in _DINO_CACHE:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            import timm  # type: ignore[import-not-found]

            model = timm.create_model(
                "vit_small_patch14_dinov2.lvd142m",
                pretrained=True,
                num_classes=0,
                img_size=config.dino_input_size,
            )
        except ImportError:
            model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
        model = model.to(device).eval()
        _DINO_CACHE["model"] = model
        _DINO_CACHE["device"] = device

    model = _DINO_CACHE["model"]
    device = _DINO_CACHE["device"]

    ih, iw = img.shape[:2]
    bx, by, bw, bh = bbox
    cx, cy = bx + bw / 2.0, by + bh / 2.0
    side = max(bw, bh) * config.dino_crop_scale
    x0 = max(0, int(round(cx - side / 2.0)))
    y0 = max(0, int(round(cy - side / 2.0)))
    x1 = min(iw, int(round(cx + side / 2.0)))
    y1 = min(ih, int(round(cy + side / 2.0)))
    crop = img[y0:y1, x0:x1]
    if crop.size == 0:
        crop = img
    rgb = cv2.cvtColor(cv2.resize(crop, (config.dino_input_size, config.dino_input_size)), cv2.COLOR_BGR2RGB)
    arr = rgb.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    normed = np.transpose((arr - mean) / std, (2, 0, 1))
    tensor = torch.from_numpy(normed)[None].to(device)
    with torch.no_grad():
        emb = model(tensor)
        emb = emb / torch.norm(emb, dim=-1, keepdim=True).clamp(min=1e-8)
        return emb[0].cpu().numpy().astype(np.float64)


def _combine_subscores(
    s_edge: float,
    s_struct: float,
    s_content: float,
    s_emb: float | None,
    visibility_class: str,
    config: InspectConfig,
) -> float:
    """Combine sub-scores using config weights (renormalized without S_emb or for TINY parts)."""
    s_st_pos = max(0.0, min(1.0, s_struct))
    s_ct_pos = max(0.0, min(1.0, s_content))
    if s_emb is None or visibility_class == "TINY":
        denom = config.weight_edge + config.weight_struct + config.weight_content
        return (
            config.weight_edge * s_edge
            + config.weight_struct * s_st_pos
            + config.weight_content * s_ct_pos
        ) / max(denom, 1e-9)
    denom = config.weight_edge + config.weight_struct + config.weight_content + config.weight_emb
    return (
        config.weight_edge * s_edge
        + config.weight_struct * s_st_pos
        + config.weight_content * s_ct_pos
        + config.weight_emb * s_emb
    ) / max(denom, 1e-9)


def _area_bucket_thresholds(
    anchor_area: int,
    img_w: int,
    img_h: int,
    config: InspectConfig,
) -> tuple[str, float, float]:
    """Stratify null_z_present and min_edge_abs by normalized anchor-area bucket."""
    area_frac = float(anchor_area) / max(1.0, float(img_w * img_h))
    if area_frac < config.bucket_small_max_frac:
        return "small", config.null_z_present_small, config.min_edge_abs_small
    if area_frac < config.bucket_medium_max_frac:
        return "medium", config.null_z_present_medium, config.min_edge_abs_medium
    return "large", config.null_z_present_large, config.min_edge_abs_large


def _extract_part_geometry(
    warped_id_map: np.ndarray,
    part: PartSpec,
    state: RefinedPartState,
    cad_bgr: np.ndarray,
    cad_grad: np.ndarray,
    H: np.ndarray,
    config: InspectConfig,
) -> dict[str, Any] | None:
    """Extract boundary points, normals, interior mask, CAD grad patch, and CAD content HOG."""
    if not state.anchor_used or state.warped_anchor_bbox is None or state.refined_anchor_bbox is None:
        return None
    bx, by, bw, bh = state.warped_anchor_bbox
    dx = int(round(state.refine_offset_px[0]))
    dy = int(round(state.refine_offset_px[1]))

    raw_mask = (warped_id_map[by : by + bh, bx : bx + bw] == part.part_id).astype(np.uint8)
    if not np.any(raw_mask):
        return None

    pad = 4
    mask_p = np.pad(raw_mask, pad, mode="constant", constant_values=0)
    k3 = np.ones((3, 3), dtype=np.uint8)
    eroded_1 = cv2.erode(mask_p, k3)
    boundary_p = mask_p - eroded_1
    py_p, px_p = np.where(boundary_p > 0)
    if len(px_p) == 0:
        py_p, px_p = np.where(mask_p > 0)

    mask_f = cv2.GaussianBlur(mask_p.astype(np.float32), (0, 0), sigmaX=1.0)
    cgx = cv2.Sobel(mask_f, cv2.CV_32F, 1, 0, ksize=3)
    cgy = cv2.Sobel(mask_f, cv2.CV_32F, 0, 1, ksize=3)
    cnorm = np.maximum(np.hypot(cgx[py_p, px_p], cgy[py_p, px_p]), 1e-6)
    c_ux = (cgx[py_p, px_p] / cnorm).astype(np.float32)
    c_uy = (cgy[py_p, px_p] / cnorm).astype(np.float32)

    cx_mid = int(round(bw / 2.0))
    cy_mid = int(round(bh / 2.0))
    b_dx = (px_p - pad - cx_mid).astype(np.int32)
    b_dy = (py_p - pad - cy_mid).astype(np.int32)

    b_dx_ref, b_dy_ref, c_ux_ref, c_uy_ref = b_dx, b_dy, c_ux, c_uy
    if len(b_dx_ref) > config.refine_max_pts:
        idx_r = np.linspace(0, len(b_dx_ref) - 1, config.refine_max_pts, dtype=np.int32)
        b_dx_ref = b_dx_ref[idx_r]
        b_dy_ref = b_dy_ref[idx_r]
        c_ux_ref = c_ux_ref[idx_r]
        c_uy_ref = c_uy_ref[idx_r]

    max_b = 1200
    if len(b_dx) > max_b:
        idx = np.linspace(0, len(b_dx) - 1, max_b, dtype=np.int32)
        b_dx = b_dx[idx]
        b_dy = b_dy[idx]
        c_ux = c_ux[idx]
        c_uy = c_uy[idx]

    ek = max(1, int(config.erode_px))
    erode_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ek + 1, 2 * ek + 1))
    interior = cv2.erode(raw_mask, erode_kern)
    if int(np.count_nonzero(interior)) < 9:
        interior = raw_mask
    iy, ix = np.where(interior > 0)
    max_int = 1200
    if len(ix) > max_int:
        idx_i = np.linspace(0, len(ix) - 1, max_int, dtype=np.int32)
        ix = ix[idx_i]
        iy = iy[idx_i]

    pts_warped = np.stack([ix + bx, iy + by], axis=1).astype(np.float32).reshape(-1, 1, 2)
    H_inv = np.linalg.inv(H)
    pts_cad = np.round(cv2.perspectiveTransform(pts_warped, H_inv).reshape(-1, 2)).astype(np.int32)
    ch, cw = cad_grad.shape[:2]
    pts_cad[:, 0] = np.clip(pts_cad[:, 0], 0, cw - 1)
    pts_cad[:, 1] = np.clip(pts_cad[:, 1], 0, ch - 1)
    cad_grad_vals = cad_grad[pts_cad[:, 1], pts_cad[:, 0]].astype(np.float32)

    # CAD content-match orientation vector (from CAD anchor bbox)
    if part.anchor_bbox is not None:
        ax0, ay0, aw0, ah0 = part.anchor_bbox
        cad_crop = cad_bgr[ay0 : ay0 + ah0, ax0 : ax0 + aw0]
    else:
        cad_crop = cad_bgr[by : by + bh, bx : bx + bw]
    cad_hog = _pure_hog_vec(cad_crop, config.content_hog_size, config.content_hog_bins)

    return {
        "bw": bw,
        "bh": bh,
        "cx": float(bx + dx + cx_mid),
        "cy": float(by + dy + cy_mid),
        "b_dx": b_dx,
        "b_dy": b_dy,
        "c_ux": c_ux,
        "c_uy": c_uy,
        "b_dx_ref": b_dx_ref,
        "b_dy_ref": b_dy_ref,
        "c_ux_ref": c_ux_ref,
        "c_uy_ref": c_uy_ref,
        "i_dx": (ix - cx_mid).astype(np.int32),
        "i_dy": (iy - cy_mid).astype(np.int32),
        "cad_grad_vals": cad_grad_vals,
        "cad_hog": cad_hog,
        "raw_mask": raw_mask,
    }


def _score_at_center(
    geom: dict[str, Any],
    cx: float,
    cy: float,
    real_bgr: np.ndarray,
    real_maps: dict[str, np.ndarray],
    real_ux: np.ndarray,
    real_uy: np.ndarray,
    config: InspectConfig,
) -> tuple[float, float, float]:
    """Compute (S_edge, S_struct, S_content) when placing `geom` centered at (cx, cy)."""
    dist_tf = real_maps["dist_tf"]
    real_grad = real_maps["grad_mag"]
    h_img, w_img = dist_tf.shape[:2]

    edge_tol = effective_edge_tol(w_img, h_img, config)
    edge_sigma = max(1e-3, effective_edge_sigma(w_img, h_img, config))

    icx, icy = int(round(cx)), int(round(cy))
    bx = geom["b_dx"] + icx
    by = geom["b_dy"] + icy
    inb = (bx >= 0) & (bx < w_img) & (by >= 0) & (by < h_img)
    if int(np.count_nonzero(inb)) < max(4, len(bx) // 4):
        return 0.0, 0.0, 0.0
    bx_v, by_v = bx[inb], by[inb]
    d = dist_tf[by_v, bx_v]
    cos_a = np.abs(geom["c_ux"][inb] * real_ux[by_v, bx_v] + geom["c_uy"][inb] * real_uy[by_v, bx_v])
    edge_match = np.where(
        (d <= edge_tol) & (cos_a >= config.edge_orient_cos_min),
        np.exp(-d / edge_sigma),
        0.0,
    )
    s_edge = float(np.mean(edge_match))

    ix = geom["i_dx"] + icx
    iy = geom["i_dy"] + icy
    iinb = (ix >= 0) & (ix < w_img) & (iy >= 0) & (iy < h_img)
    if int(np.count_nonzero(iinb)) < 9:
        s_struct = 0.0
    else:
        s_struct = _zncc(geom["cad_grad_vals"][iinb], real_grad[iy[iinb], ix[iinb]])

    hw = geom["bw"] // 2
    hh = geom["bh"] // 2
    rx0 = max(0, icx - hw)
    ry0 = max(0, icy - hh)
    rx1 = min(w_img, rx0 + geom["bw"])
    ry1 = min(h_img, ry0 + geom["bh"])
    if rx1 > rx0 and ry1 > ry0:
        r_crop = real_bgr[ry0:ry1, rx0:rx1]
        r_hog = _pure_hog_vec(r_crop, config.content_hog_size, config.content_hog_bins)
        s_content = float(np.dot(geom["cad_hog"], r_hog))
    else:
        s_content = 0.0

    return s_edge, s_struct, s_content


def _build_decoy_pools(
    warped_id_map: np.ndarray,
    parent_part_id: int | None,
    real_maps: dict[str, np.ndarray],
    config: InspectConfig,
) -> dict[str, np.ndarray]:
    """Precompute bare-surface and hard-negative neighboring-structure coordinate pools."""
    h_img, w_img = warped_id_map.shape[:2]
    if parent_part_id is None:
        empty = np.zeros((0, 2), dtype=np.int32)
        return {"bare": empty, "hard": empty}

    parent_mask = (warped_id_map == parent_part_id).astype(np.uint8)
    other_mask = ((warped_id_map > 0) & (warped_id_map != parent_part_id)).astype(np.uint8)

    r_dil = max(1, config.null_decoy_dilate_px)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_dil + 1, 2 * r_dil + 1))
    other_dilated = cv2.dilate(other_mask, kern)
    parent_eroded = cv2.erode(parent_mask, kern)

    bare_valid = (parent_eroded > 0) & (other_dilated == 0)
    bys, bxs = np.where(bare_valid)
    if len(bxs) < config.null_decoy_count:
        bare_valid = (parent_mask > 0) & (other_mask == 0)
        bys, bxs = np.where(bare_valid)

    r_hard = min(config.refine_r_max_px, max(r_dil, int(round(0.011 * max(w_img, h_img)))))
    kern_hard = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_hard + 1, 2 * r_hard + 1))
    hard_excl = cv2.dilate(other_mask, kern_hard)
    real_edges = real_maps["edges"] > 0
    obj_mask = warped_id_map > 0
    hard_valid = obj_mask & real_edges & (hard_excl == 0)
    hys, hxs = np.where(hard_valid)
    if len(hxs) < config.null_decoy_count:
        hys, hxs = np.where(obj_mask & (hard_excl == 0))
    if len(hxs) < config.null_decoy_count:
        hys, hxs = np.where(obj_mask & (other_dilated == 0))
    if len(hxs) < config.null_decoy_count:
        hys, hxs = np.where(obj_mask)

    max_pool = 20000
    if len(bxs) > max_pool:
        idx = np.linspace(0, len(bxs) - 1, max_pool, dtype=np.int32)
        bxs, bys = bxs[idx], bys[idx]
    if len(hxs) > max_pool:
        idx = np.linspace(0, len(hxs) - 1, max_pool, dtype=np.int32)
        hxs, hys = hxs[idx], hys[idx]

    return {
        "bare": np.stack([bxs, bys], axis=1).astype(np.int32) if len(bxs) else np.zeros((0, 2), dtype=np.int32),
        "hard": np.stack([hxs, hys], axis=1).astype(np.int32) if len(hxs) else np.zeros((0, 2), dtype=np.int32),
    }


def _sample_part_decoy_centers(
    pools: dict[str, np.ndarray],
    part_cx: float,
    part_cy: float,
    excl_radius: float,
    K: int,
    config: InspectConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample K hard-negative + bare-surface decoy centers away from the target part itself."""
    bare = pools["bare"]
    hard = pools["hard"]

    def _filter_far(pts: np.ndarray) -> np.ndarray:
        if len(pts) == 0:
            return pts
        d2 = (pts[:, 0] - part_cx) ** 2 + (pts[:, 1] - part_cy) ** 2
        far = pts[d2 >= excl_radius ** 2]
        return far if len(far) >= max(8, K // 4) else pts

    bare_far = _filter_far(bare)
    hard_far = _filter_far(hard)

    n_hard = int(round(K * config.null_decoy_hard_frac))
    n_bare = K - n_hard
    chosen: list[np.ndarray] = []

    if len(hard_far) > 0 and n_hard > 0:
        idx_h = rng.integers(0, len(hard_far), size=n_hard)
        chosen.append(hard_far[idx_h])
    elif len(bare_far) > 0 and n_hard > 0:
        idx_b = rng.integers(0, len(bare_far), size=n_hard)
        chosen.append(bare_far[idx_b])

    if len(bare_far) > 0 and n_bare > 0:
        idx_b2 = rng.integers(0, len(bare_far), size=n_bare)
        chosen.append(bare_far[idx_b2])
    elif len(hard_far) > 0 and n_bare > 0:
        idx_h2 = rng.integers(0, len(hard_far), size=n_bare)
        chosen.append(hard_far[idx_h2])

    if not chosen:
        return np.zeros((0, 2), dtype=np.float64)
    return np.vstack(chosen).astype(np.float64)


def verify_parts(
    cad_bgr: np.ndarray,
    real_bgr: np.ndarray,
    parts: list[PartSpec],
    alignment: AlignmentResult,
    warped_id_map: np.ndarray,
    refined_states: dict[int, RefinedPartState],
    cad_maps: dict[str, Any],
    real_maps: dict[str, np.ndarray],
    config: InspectConfig,
) -> list[PartInspectionResult]:
    """Run S4 Presence Engine (C1-C4 + M9 stratification, S_content, and optional DINOv2)."""
    rng = np.random.default_rng(config.seed)
    H = np.asarray(alignment.H, dtype=np.float64)
    h_img, w_img = real_bgr.shape[:2]

    gx, gy = real_maps["gx"], real_maps["gy"]
    gnorm = np.maximum(np.hypot(gx, gy), 1e-6)
    real_ux = (gx / gnorm).astype(np.float32)
    real_uy = (gy / gnorm).astype(np.float32)

    visible_parts = [p for p in parts if p.visibility_class == "VISIBLE"]
    parent_part = max(visible_parts, key=lambda p: p.anchor_area, default=None)
    parent_id = parent_part.part_id if parent_part is not None else None
    pools = _build_decoy_pools(warped_id_map, parent_id, real_maps, config)

    # 1. Score every VISIBLE / TINY part + K >= 200 refined hard-negative decoys
    raw_info: dict[int, dict[str, Any]] = {}
    dino_real_embs: dict[int, np.ndarray] = {}

    for part in parts:
        st = refined_states[part.part_id]
        if part.visibility_class in ("NOT_VISIBLE", "SPECKLE"):
            continue
        geom = _extract_part_geometry(warped_id_map, part, st, cad_bgr, cad_maps["grad_mag"], H, config)
        if geom is None:
            raw_info[part.part_id] = {
                "s_edge": 0.0,
                "s_struct": 0.0,
                "s_content": 0.0,
                "s_emb": None,
                "score": 0.0,
                "null_pct": 0.0,
                "null_z": -2.0,
            }
            continue

        s_edge, s_struct, s_content = _score_at_center(
            geom, geom["cx"], geom["cy"], real_bgr, real_maps, real_ux, real_uy, config
        )
        s_emb: float | None = None
        if (
            config.use_dino
            and part.visibility_class == "VISIBLE"
            and part.anchor_bbox is not None
            and st.refined_anchor_bbox is not None
        ):
            e_cad = _dino_embedding(cad_bgr, part.anchor_bbox, config)
            e_real = _dino_embedding(real_bgr, st.refined_anchor_bbox, config)
            dino_real_embs[part.part_id] = e_real
            s_emb = max(0.0, min(1.0, 0.5 * (float(np.dot(e_cad, e_real)) + 1.0)))

        s_k = _combine_subscores(s_edge, s_struct, s_content, s_emb, part.visibility_class, config)

        K = max(200, config.null_decoy_count)
        decoy_scores: list[float] = []
        r_k = max(config.refine_r_min_px, st.search_radius_px)

        if part.part_id == parent_id:
            shift_r = max(40.0, 0.12 * max(w_img, h_img))
            centers = []
            for idx_k in range(K):
                ang = (2.0 * math.pi * idx_k) / K
                dcx = float(np.clip(geom["cx"] + shift_r * math.cos(ang), 10, w_img - 10))
                dcy = float(np.clip(geom["cy"] + shift_r * math.sin(ang), 10, h_img - 10))
                centers.append((dcx, dcy))
            decoy_centers = np.asarray(centers, dtype=np.float64)
        else:
            excl_r = max(float(r_k) + 0.5 * max(geom["bw"], geom["bh"]), 20.0)
            decoy_centers = _sample_part_decoy_centers(
                pools, geom["cx"], geom["cy"], excl_r, K, config, rng
            )

        if len(decoy_centers) > 0:
            if part.part_id == parent_id:
                ddx = np.zeros(len(decoy_centers), dtype=np.int32)
                ddy = np.zeros(len(decoy_centers), dtype=np.int32)
            else:
                ddx, ddy, _ = search_best_offsets_batch(
                    decoy_centers,
                    geom["b_dx_ref"],
                    geom["b_dy_ref"],
                    geom["c_ux_ref"],
                    geom["c_uy_ref"],
                    r_k,
                    real_maps,
                    real_ux,
                    real_uy,
                    config,
                )
            for idx_k in range(len(decoy_centers)):
                dcx = float(decoy_centers[idx_k, 0]) + int(ddx[idx_k])
                dcy = float(decoy_centers[idx_k, 1]) + int(ddy[idx_k])
                de, ds, dc_score = _score_at_center(
                    geom, dcx, dcy, real_bgr, real_maps, real_ux, real_uy, config
                )
                decoy_scores.append(_combine_subscores(de, ds, dc_score, None, part.visibility_class, config))

        if decoy_scores:
            arr_d = np.asarray(decoy_scores, dtype=np.float64)
            null_pct = float(100.0 * np.mean(arr_d < s_k))
            mean_null = float(np.mean(arr_d))
            std_null = max(float(np.std(arr_d)), config.null_std_floor)
            null_z = float((s_k - mean_null) / std_null)
        else:
            null_pct = 50.0
            null_z = 0.0

        if s_edge < config.edge_zero_floor and s_struct < config.struct_zero_floor:
            null_pct = 0.0
            null_z = min(null_z, -1.0)

        raw_info[part.part_id] = {
            "s_edge": s_edge,
            "s_struct": s_struct,
            "s_content": s_content,
            "s_emb": s_emb,
            "score": s_k,
            "null_pct": null_pct,
            "null_z": null_z,
        }

    # 2. Test B: MAD z-score for >= 5; S_edge two-cluster gap/split for 3-4; content & DINO sibling checks
    groups: dict[str, list[PartSpec]] = {}
    for part in visible_parts:
        if part.sibling_group:
            groups.setdefault(part.sibling_group, []).append(part)

    sibling_z: dict[int, float] = {}
    dino_sibling_outliers: set[int] = set()
    sibling_split_ids: set[int] = set()
    content_mismatch_ids: set[int] = set()
    group_max_edge: dict[int, float] = {}

    for _, members in groups.items():
        if len(members) < config.sibling_split_min_group_size:
            continue

        edges_for_group = {m.part_id: float(raw_info[m.part_id]["s_edge"]) for m in members if m.part_id in raw_info}
        contents_for_group = {m.part_id: float(raw_info[m.part_id]["s_content"]) for m in members if m.part_id in raw_info}
        if not edges_for_group:
            continue
        e_max = max(edges_for_group.values())
        c_max = max(contents_for_group.values()) if contents_for_group else 0.0
        for m in members:
            group_max_edge[m.part_id] = e_max

        if c_max >= 0.40:
            for pid, c_val in contents_for_group.items():
                if (c_val / c_max) < config.content_rel_floor:
                    content_mismatch_ids.add(pid)

        descs: list[np.ndarray] = []
        valid_ids: list[int] = []
        for m in members:
            st = refined_states[m.part_id]
            if st.refined_anchor_bbox is None:
                continue
            rx, ry, rw, rh = st.refined_anchor_bbox
            patch = real_bgr[ry : ry + rh, rx : rx + rw]
            if patch.size == 0:
                continue
            descs.append(_hog_descriptor(patch, config))
            valid_ids.append(m.part_id)

        if len(valid_ids) >= config.sibling_split_min_group_size:
            mat = np.stack(descs, axis=0)
            med_vec = np.median(mat, axis=0)
            dists = np.linalg.norm(mat - med_vec[None, :], axis=1)
            med_d = float(np.median(dists))
            mad = max(float(np.median(np.abs(dists - med_d))), config.sibling_mad_floor)
            zs = 0.6745 * (dists - med_d) / mad
            for pid, zval in zip(valid_ids, zs):
                sibling_z[pid] = float(zval)

        # Optional DINOv2 sibling embedding outlier check
        if config.use_dino:
            d_ids = [m.part_id for m in members if m.part_id in dino_real_embs]
            if len(d_ids) >= config.sibling_split_min_group_size:
                d_mat = np.stack([dino_real_embs[pid] for pid in d_ids], axis=0)
                d_med = np.median(d_mat, axis=0)
                d_med /= max(float(np.linalg.norm(d_med)), 1e-9)
                d_dists = 1.0 - np.dot(d_mat, d_med)  # cosine distance
                d_med_dist = float(np.median(d_dists))
                d_mad = max(float(np.median(np.abs(d_dists - d_med_dist))), config.dino_sibling_mad_floor)
                d_zs = 0.6745 * (d_dists - d_med_dist) / d_mad
                for pid, dz in zip(d_ids, d_zs):
                    if float(dz) > config.dino_sibling_z_thresh:
                        dino_sibling_outliers.add(pid)

        if config.sibling_split_min_group_size <= len(members) <= config.sibling_split_max_group_size:
            if e_max >= config.sibling_split_min_ref_edge:
                sorted_items = sorted(edges_for_group.items(), key=lambda kv: kv[1])
                vals = [v for _, v in sorted_items]
                best_gap = -1.0
                best_cut = -1
                for cut in range(1, len(vals)):
                    low = vals[:cut]
                    high = vals[cut:]
                    gap = high[0] - low[-1]
                    rel_mean_diff = (float(np.mean(high)) - float(np.mean(low))) / e_max
                    if (
                        gap >= config.sibling_split_abs_gap
                        and rel_mean_diff >= config.sibling_split_rel_gap
                        and gap > best_gap
                    ):
                        best_gap = gap
                        best_cut = cut

                if best_cut > 0:
                    for pid, _ in sorted_items[:best_cut]:
                        sibling_split_ids.add(pid)
                for pid, e_val in sorted_items:
                    if (e_val / e_max) < config.sibling_rel_edge_floor:
                        sibling_split_ids.add(pid)

    # 3. Resolve verdicts & C4 multi-factor confidence
    align_failed = (
        alignment.status == "FAILED" or alignment.confidence < config.alignment_confidence_floor
    )
    results: list[PartInspectionResult] = []

    for part in parts:
        st = refined_states[part.part_id]
        flags: list[str] = []

        if part.visibility_class == "NOT_VISIBLE":
            results.append(
                PartInspectionResult(
                    part_id=part.part_id,
                    name=part.name,
                    verdict="NOT_VISIBLE_IN_CAD",
                    score=None,
                    confidence=1.0,
                    sibling_group=part.sibling_group,
                    anchor_used=False,
                    area_cad_px=0,
                    area_real_px=0,
                    flags=[],
                    reason="Part has 0 pixels in CAD stencil mask.",
                )
            )
            continue

        if part.visibility_class == "SPECKLE":
            flags.append("SPECKLE")
            verdict_sp: Verdict = "UNCERTAIN" if config.speckle_policy == "uncertain" else "NOT_VISIBLE_IN_CAD"
            results.append(
                PartInspectionResult(
                    part_id=part.part_id,
                    name=part.name,
                    verdict=verdict_sp,
                    score=None,
                    confidence=1.0 if verdict_sp == "NOT_VISIBLE_IN_CAD" else 0.0,
                    sibling_group=part.sibling_group,
                    anchor_used=False,
                    area_cad_px=part.pixel_area,
                    area_real_px=0,
                    flags=flags,
                    reason=(
                        f"SPECKLE stencil bleed (coherence={part.coherence:.3f} < {config.coherence_min} "
                        f"or anchor_area={part.anchor_area} < {config.anchor_min_tiny}); excluded from scoring."
                    ),
                )
            )
            continue

        info = raw_info[part.part_id]
        s_k = float(info["score"])
        s_edge = float(info["s_edge"])
        s_struct = float(info["s_struct"])
        s_content = float(info["s_content"])
        s_emb = info["s_emb"]
        null_pct = float(info["null_pct"])
        null_z = float(info["null_z"])

        sub_scores: dict[str, float] = {
            "S_edge": round(s_edge, 4),
            "S_struct": round(s_struct, 4),
            "S_content": round(s_content, 4),
        }
        if s_emb is not None:
            sub_scores["S_emb"] = round(float(s_emb), 4)

        z_val = sibling_z.get(part.part_id)
        e_max = group_max_edge.get(part.part_id)
        group_size = len(groups.get(part.sibling_group or "", []))

        is_mad_outlier = (
            z_val is not None
            and group_size >= config.sibling_mad_min_group_size
            and z_val > config.sibling_z_thresh
        )
        is_dino_outlier = part.part_id in dino_sibling_outliers or (
            s_emb is not None and float(s_emb) < config.dino_min_sim
        )
        is_content_mismatch = (
            s_content < config.min_content_abs
            or part.part_id in content_mismatch_ids
            or is_dino_outlier
        )
        is_sibling_split = part.part_id in sibling_split_ids

        if is_sibling_split:
            flags.append("SIBLING_SPLIT")
        if is_content_mismatch:
            flags.append("CONTENT_MISMATCH")
        if is_dino_outlier:
            flags.append("DINO_OUTLIER")
        if group_size == config.sibling_weak_group_size:
            flags.append("WEAK_GROUP")
        if part.visibility_class == "TINY":
            flags.append("TINY")

        _, z_present_bkt, edge_floor_bkt = _area_bucket_thresholds(
            part.anchor_area, w_img, h_img, config
        )

        if align_failed:
            flags.append("ALIGNMENT_FAILED" if alignment.status == "FAILED" else "LOW_ALIGNMENT_CONFIDENCE")
            results.append(
                PartInspectionResult(
                    part_id=part.part_id,
                    name=part.name,
                    verdict="UNCERTAIN",
                    score=round(s_k, 4),
                    confidence=0.0,
                    sub_scores=sub_scores,
                    null_percentile=round(null_pct, 2),
                    null_z=round(null_z, 3),
                    sibling_group=part.sibling_group,
                    sibling_z=round(z_val, 3) if z_val is not None else None,
                    anchor_used=st.anchor_used,
                    refine_offset_px=st.refine_offset_px,
                    refine_residual=st.refine_residual,
                    area_cad_px=st.area_cad_px,
                    area_real_px=st.area_real_px,
                    bbox_real=st.refined_anchor_bbox,
                    flags=flags,
                    reason=(
                        f"Verdict capped to UNCERTAIN due to alignment status={alignment.status} "
                        f"(conf={alignment.confidence:.2f})."
                    ),
                )
            )
            continue

        verdict: Verdict
        reason: str
        rel_edge_ok = True
        if e_max is not None and e_max >= config.sibling_split_min_ref_edge:
            rel_edge_ok = (s_edge / e_max) >= config.sibling_rel_edge_floor

        if part.visibility_class == "TINY":
            if null_z >= config.tiny_z_present and s_edge >= edge_floor_bkt:
                verdict = "PRESENT"
                reason = (
                    f"TINY part decisively above hard-negative null "
                    f"(null_z={null_z:.2f} >= {config.tiny_z_present:.1f}, S_edge={s_edge:.3f})."
                )
            elif (
                part.anchor_area >= config.tiny_absent_min_anchor_area
                and part.coherence >= config.tiny_absent_min_coherence
                and null_z <= config.tiny_z_absent
                and s_edge < edge_floor_bkt
            ):
                verdict = "ABSENT"
                reason = (
                    f"TINY part inside null (null_z={null_z:.2f}) with sufficient anchor "
                    f"(area={part.anchor_area}, coh={part.coherence:.2f})."
                )
            else:
                verdict = "UNCERTAIN"
                reason = (
                    f"TINY part non-decisive or below TINY ABSENT area/coherence bar "
                    f"(area={part.anchor_area}, coh={part.coherence:.2f}, null_z={null_z:.2f})."
                )
        else:
            passes_null = null_z >= z_present_bkt
            passes_edge_abs = s_edge >= edge_floor_bkt
            max_res_px = config.max_present_residual_frac * max(w_img, h_img)
            high_residual = st.refine_residual is not None and st.refine_residual > max_res_px
            if high_residual:
                flags.append("HIGH_RESIDUAL")
            zero_evidence = s_edge < config.edge_zero_floor and s_struct < config.struct_zero_floor

            if is_sibling_split:
                if not passes_null:
                    verdict = "ABSENT"
                    reason = (
                        f"SIBLING_SPLIT low cluster (S_edge={s_edge:.3f} vs max={e_max:.3f}) "
                        f"and fails null effect-size floor (null_z={null_z:.2f} < {z_present_bkt:.2f})."
                    )
                else:
                    verdict = "UNCERTAIN"
                    reason = (
                        f"SIBLING_SPLIT low cluster (S_edge={s_edge:.3f} vs max={e_max:.3f}); "
                        f"requires check (null_z={null_z:.2f})."
                    )
            elif (
                passes_null
                and passes_edge_abs
                and rel_edge_ok
                and not is_mad_outlier
                and not high_residual
                and not is_content_mismatch
            ):
                verdict = "PRESENT"
                reason = (
                    f"Passes area-stratified null (null_z={null_z:.2f} >= {z_present_bkt:.2f}), "
                    f"edge ({s_edge:.3f}), and content ({s_content:.3f}) checks."
                )
            elif (passes_null or null_z > config.null_z_absent) and (is_mad_outlier or is_content_mismatch):
                verdict = "UNCERTAIN"
                if is_mad_outlier or is_dino_outlier:
                    flags.append("POSSIBLE_SWAP")
                reason = (
                    f"Content/sibling mismatch (S_content={s_content:.3f}, z_sib={z_val}, "
                    f"S_emb={s_emb}); capped to UNCERTAIN."
                )
            elif (
                zero_evidence
                or (null_z <= config.null_z_absent and s_edge < edge_floor_bkt)
                or (null_z <= config.null_z_absent and (is_mad_outlier or is_content_mismatch))
            ):
                verdict = "ABSENT"
                reason = (
                    f"Inside hard-negative null (null_z={null_z:.2f}, pct={null_pct:.1f}%, "
                    f"S_edge={s_edge:.3f})."
                )
            else:
                verdict = "UNCERTAIN"
                reason = (
                    f"Marginal or high-residual evidence (null_z={null_z:.2f}, pct={null_pct:.1f}%, "
                    f"S_edge={s_edge:.3f}, res={st.refine_residual}); requires visual check."
                )

        if verdict == "PRESENT":
            null_margin = min(1.0, 0.4 + 0.6 * max(0.0, (null_z - z_present_bkt) / config.null_z_margin_scale))
        elif verdict == "ABSENT":
            null_margin = min(1.0, 0.4 + 0.6 * max(0.0, (z_present_bkt - null_z) / config.null_z_margin_scale))
        else:
            null_margin = 0.25

        if group_size < config.sibling_split_min_group_size or e_max is None:
            sibling_agree = 0.75
        elif is_sibling_split or is_mad_outlier or is_content_mismatch:
            sibling_agree = 0.85 if verdict == "ABSENT" else 0.30
        elif group_size >= config.sibling_mad_min_group_size and z_val is not None:
            sibling_agree = max(0.25, 1.0 - min(1.0, abs(z_val) / config.sibling_z_thresh))
        else:
            sibling_agree = min(1.0, s_edge / max(e_max, 1e-6))

        raw_conf = (
            config.conf_weight_null * null_margin
            + config.conf_weight_sibling * sibling_agree
            + config.conf_weight_align * alignment.confidence
        )
        conf = round(max(0.0, min(1.0, raw_conf)), 4)

        results.append(
            PartInspectionResult(
                part_id=part.part_id,
                name=part.name,
                verdict=verdict,
                score=round(s_k, 4),
                confidence=conf,
                sub_scores=sub_scores,
                null_percentile=round(null_pct, 2),
                null_z=round(null_z, 3),
                sibling_group=part.sibling_group,
                sibling_z=round(z_val, 3) if z_val is not None else None,
                anchor_used=st.anchor_used,
                refine_offset_px=st.refine_offset_px,
                refine_residual=st.refine_residual,
                area_cad_px=st.area_cad_px,
                area_real_px=st.area_real_px,
                bbox_real=st.refined_anchor_bbox,
                flags=flags,
                reason=reason,
            )
        )

    return results
