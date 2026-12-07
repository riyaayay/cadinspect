"""Presence engine: sub-scores, null decoys (Test A), sibling MAD (Test B), verdict logic (S4)."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from cad_inspect.config import InspectConfig
from cad_inspect.refine import RefinedPartState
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


def _hog_descriptor(patch_bgr: np.ndarray, config: InspectConfig) -> np.ndarray:
    """Torch-free L2-normalized spatial HOG + Z-normalized grayscale descriptor on canonical resize."""
    sz = config.sibling_hog_size
    bins = config.sibling_hog_bins
    gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY) if patch_bgr.ndim == 3 else patch_bgr
    resized = cv2.resize(gray, (sz, sz), interpolation=cv2.INTER_AREA).astype(np.float32)
    gx = cv2.Sobel(resized, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(resized, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = (np.degrees(np.arctan2(gy, gx)) % 180.0)  # sign-invariant orientation [0, 180)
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
    hog_vec = np.concatenate(feats).astype(np.float64)
    hog_norm = float(np.linalg.norm(hog_vec))
    if hog_norm > 1e-9:
        hog_vec /= hog_norm

    gsz = config.sibling_gray_size
    g_small = cv2.resize(gray, (gsz, gsz), interpolation=cv2.INTER_AREA).astype(np.float64)
    g_std = max(float(np.std(g_small)), 1.0)
    g_vec = ((g_small - float(np.mean(g_small))) / g_std).ravel()
    g_norm = float(np.linalg.norm(g_vec))
    if g_norm > 1e-9:
        g_vec /= g_norm

    return np.concatenate([hog_vec * config.sibling_hog_weight, g_vec * config.sibling_gray_weight])


_DINO_CACHE: dict[str, Any] = {}


def _dino_similarity(
    cad_bgr: np.ndarray,
    real_bgr: np.ndarray,
    cad_bbox: tuple[int, int, int, int],
    real_bbox: tuple[int, int, int, int],
    config: InspectConfig,
) -> float:
    """Optional DINOv2 cosine similarity on 3x expanded anchor crops resized to 224."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "--use-dino requires optional extras from requirements-extra.txt (torch, torchvision)."
        ) from exc

    if "model" not in _DINO_CACHE:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device).eval()
        _DINO_CACHE["model"] = model
        _DINO_CACHE["device"] = device

    model = _DINO_CACHE["model"]
    device = _DINO_CACHE["device"]

    def _prep_crop(img: np.ndarray, bbox: tuple[int, int, int, int]) -> Any:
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
        return torch.from_numpy(normed)[None].to(device)

    with torch.no_grad():
        e0 = model(_prep_crop(cad_bgr, cad_bbox))
        e1 = model(_prep_crop(real_bgr, real_bbox))
        e0 = e0 / torch.norm(e0, dim=-1, keepdim=True).clamp(min=1e-8)
        e1 = e1 / torch.norm(e1, dim=-1, keepdim=True).clamp(min=1e-8)
        cos = float((e0 * e1).sum().item())
    return max(0.0, min(1.0, 0.5 * (cos + 1.0)))


def _combine_subscores(
    s_edge: float,
    s_struct: float,
    s_emb: float | None,
    visibility_class: str,
    config: InspectConfig,
) -> float:
    """Combine sub-scores using config weights (renormalized without S_emb or for TINY parts)."""
    s_st_pos = max(0.0, min(1.0, s_struct))
    if s_emb is None or visibility_class == "TINY":
        denom = config.weight_edge + config.weight_struct
        return (config.weight_edge * s_edge + config.weight_struct * s_st_pos) / max(denom, 1e-9)
    denom = config.weight_edge + config.weight_struct + config.weight_emb
    return (
        config.weight_edge * s_edge
        + config.weight_struct * s_st_pos
        + config.weight_emb * s_emb
    ) / max(denom, 1e-9)


def _extract_part_geometry(
    warped_id_map: np.ndarray,
    part: PartSpec,
    state: RefinedPartState,
    cad_grad: np.ndarray,
    H: np.ndarray,
    config: InspectConfig,
) -> dict[str, Any] | None:
    """Extract boundary points, normals, eroded interior mask, and CAD grad patch for one part."""
    if not state.anchor_used or state.warped_anchor_bbox is None or state.refined_anchor_bbox is None:
        return None
    h_img, w_img = warped_id_map.shape[:2]
    bx, by, bw, bh = state.warped_anchor_bbox
    dx = int(round(state.refine_offset_px[0]))
    dy = int(round(state.refine_offset_px[1]))

    # Restrict to warped anchor bbox + part ID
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
    c_ux = cgx[py_p, px_p] / cnorm
    c_uy = cgy[py_p, px_p] / cnorm

    b_rel_x = (px_p - pad).astype(np.int32)
    b_rel_y = (py_p - pad).astype(np.int32)

    # Subsample huge boundary sets deterministically for fast decoy scoring
    max_b = 1200
    if len(b_rel_x) > max_b:
        idx = np.linspace(0, len(b_rel_x) - 1, max_b, dtype=np.int32)
        b_rel_x = b_rel_x[idx]
        b_rel_y = b_rel_y[idx]
        c_ux = c_ux[idx]
        c_uy = c_uy[idx]

    # Eroded interior mask for S_struct (1-3 px; fallback to raw_mask if too small)
    ek = max(1, int(config.erode_px))
    erode_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ek + 1, 2 * ek + 1))
    interior = cv2.erode(raw_mask, erode_kern)
    if int(np.count_nonzero(interior)) < 9:
        interior = raw_mask
    iy, ix = np.where(interior > 0)
    max_int = 2500
    if len(ix) > max_int:
        idx_i = np.linspace(0, len(ix) - 1, max_int, dtype=np.int32)
        ix = ix[idx_i]
        iy = iy[idx_i]

    # Warp CAD gradient magnitude at those interior points via inv(H)
    pts_warped = np.stack([ix + bx, iy + by], axis=1).astype(np.float32).reshape(-1, 1, 2)
    H_inv = np.linalg.inv(H)
    pts_cad = np.round(cv2.perspectiveTransform(pts_warped, H_inv).reshape(-1, 2)).astype(np.int32)
    ch, cw = cad_grad.shape[:2]
    pts_cad[:, 0] = np.clip(pts_cad[:, 0], 0, cw - 1)
    pts_cad[:, 1] = np.clip(pts_cad[:, 1], 0, ch - 1)
    cad_grad_vals = cad_grad[pts_cad[:, 1], pts_cad[:, 0]].astype(np.float32)

    cx_ref = bx + dx + bw / 2.0
    cy_ref = by + dy + bh / 2.0
    return {
        "bx": bx + dx,
        "by": by + dy,
        "bw": bw,
        "bh": bh,
        "cx": cx_ref,
        "cy": cy_ref,
        "b_dx": b_rel_x - int(round(bw / 2.0)),
        "b_dy": b_rel_y - int(round(bh / 2.0)),
        "c_ux": c_ux,
        "c_uy": c_uy,
        "i_dx": (ix - int(round(bw / 2.0))).astype(np.int32),
        "i_dy": (iy - int(round(bh / 2.0))).astype(np.int32),
        "cad_grad_vals": cad_grad_vals,
    }


def _score_at_center(
    geom: dict[str, Any],
    cx: float,
    cy: float,
    real_maps: dict[str, np.ndarray],
    real_ux: np.ndarray,
    real_uy: np.ndarray,
    config: InspectConfig,
) -> tuple[float, float]:
    """Compute (S_edge, S_struct) when placing `geom` centered at (cx, cy)."""
    dist_tf = real_maps["dist_tf"]
    real_grad = real_maps["grad_mag"]
    h_img, w_img = dist_tf.shape[:2]

    icx, icy = int(round(cx)), int(round(cy))
    bx = geom["b_dx"] + icx
    by = geom["b_dy"] + icy
    inb = (bx >= 0) & (bx < w_img) & (by >= 0) & (by < h_img)
    if int(np.count_nonzero(inb)) < max(4, len(bx) // 4):
        return 0.0, 0.0
    bx_v, by_v = bx[inb], by[inb]
    d = dist_tf[by_v, bx_v]
    cos_a = np.abs(geom["c_ux"][inb] * real_ux[by_v, bx_v] + geom["c_uy"][inb] * real_uy[by_v, bx_v])
    edge_match = np.where(
        (d <= config.edge_tol_px) & (cos_a >= config.edge_orient_cos_min),
        np.exp(-d / max(1e-3, config.edge_sigma_px)),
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
    return s_edge, s_struct


def _sample_null_decoys(
    warped_id_map: np.ndarray,
    parts: list[PartSpec],
    parent_part_id: int | None,
    config: InspectConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Build valid bare-surface sampling coordinates on the largest coherent parent surface."""
    h_img, w_img = warped_id_map.shape[:2]
    if parent_part_id is None:
        return np.array([], dtype=np.int32), np.array([], dtype=np.int32)

    parent_mask = (warped_id_map == parent_part_id).astype(np.uint8)
    other_mask = ((warped_id_map > 0) & (warped_id_map != parent_part_id)).astype(np.uint8)

    r_dil = max(1, config.null_decoy_dilate_px)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_dil + 1, 2 * r_dil + 1))
    other_dilated = cv2.dilate(other_mask, kern)
    parent_eroded = cv2.erode(parent_mask, kern)

    valid = (parent_eroded > 0) & (other_dilated == 0)
    ys, xs = np.where(valid)
    if len(xs) < config.null_decoy_count:
        # Relax erosion if surface is narrow
        valid = (parent_mask > 0) & (other_mask == 0)
        ys, xs = np.where(valid)
    return xs.astype(np.int32), ys.astype(np.int32)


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
    """Run S4 Presence Engine (sub-scores, null decoys, sibling-group MAD, verdict logic)."""
    rng = np.random.default_rng(config.seed)
    H = np.asarray(alignment.H, dtype=np.float64)
    h_img, w_img = real_bgr.shape[:2]

    gx, gy = real_maps["gx"], real_maps["gy"]
    gnorm = np.maximum(np.hypot(gx, gy), 1e-6)
    real_ux = gx / gnorm
    real_uy = gy / gnorm

    # Identify largest coherent parent surface
    visible_parts = [p for p in parts if p.visibility_class == "VISIBLE"]
    parent_part = max(visible_parts, key=lambda p: p.anchor_area, default=None)
    parent_id = parent_part.part_id if parent_part is not None else None
    decoy_xs, decoy_ys = _sample_null_decoys(warped_id_map, parts, parent_id, config, rng)

    # Compute raw scores + Test A null percentiles for VISIBLE/TINY parts
    raw_info: dict[int, dict[str, Any]] = {}
    for part in parts:
        st = refined_states[part.part_id]
        if part.visibility_class in ("NOT_VISIBLE", "SPECKLE"):
            continue
        geom = _extract_part_geometry(warped_id_map, part, st, cad_maps["grad_mag"], H, config)
        if geom is None:
            raw_info[part.part_id] = {
                "s_edge": 0.0,
                "s_struct": 0.0,
                "s_emb": None,
                "score": 0.0,
                "null_pct": 0.0,
            }
            continue

        s_edge, s_struct = _score_at_center(
            geom, geom["cx"], geom["cy"], real_maps, real_ux, real_uy, config
        )
        s_emb: float | None = None
        if config.use_dino and part.visibility_class == "VISIBLE" and part.anchor_bbox is not None and st.refined_anchor_bbox is not None:
            s_emb = _dino_similarity(cad_bgr, real_bgr, part.anchor_bbox, st.refined_anchor_bbox, config)

        s_k = _combine_subscores(s_edge, s_struct, s_emb, part.visibility_class, config)

        # Test A: sample K=32 decoy positions
        decoy_scores: list[float] = []
        K = config.null_decoy_count
        if part.part_id == parent_id:
            # For the parent surface itself, test shifted copies across the frame away from true center
            for idx_k in range(K):
                ang = (2.0 * math.pi * idx_k) / K
                shift_r = max(40.0, 0.12 * max(w_img, h_img))
                dcx = float(np.clip(geom["cx"] + shift_r * math.cos(ang), 10, w_img - 10))
                dcy = float(np.clip(geom["cy"] + shift_r * math.sin(ang), 10, h_img - 10))
                de, ds = _score_at_center(geom, dcx, dcy, real_maps, real_ux, real_uy, config)
                decoy_scores.append(_combine_subscores(de, ds, None, part.visibility_class, config))
        elif len(decoy_xs) > 0:
            # Keep decoys inside parent surface far enough from edge if possible, else any sampled parent pixel
            sample_idx = rng.integers(0, len(decoy_xs), size=K)
            for si in sample_idx:
                dcx = float(decoy_xs[si])
                dcy = float(decoy_ys[si])
                de, ds = _score_at_center(geom, dcx, dcy, real_maps, real_ux, real_uy, config)
                decoy_scores.append(_combine_subscores(de, ds, None, part.visibility_class, config))

        if decoy_scores:
            arr_d = np.asarray(decoy_scores, dtype=np.float64)
            null_pct = float(100.0 * np.mean(arr_d < s_k))
        else:
            null_pct = 50.0

        # Zero-edge guard: if practically zero boundary edges match and no strong structure,
        # bare-surface gradient noise must not lift a featureless patch into UNCERTAIN.
        if s_edge < config.edge_zero_floor and s_struct < config.struct_zero_floor:
            null_pct = 0.0

        raw_info[part.part_id] = {
            "s_edge": s_edge,
            "s_struct": s_struct,
            "s_emb": s_emb,
            "score": s_k,
            "null_pct": null_pct,
        }

    # Test B: sibling-group HOG MAD z-scores (VISIBLE parts only)
    groups: dict[str, list[PartSpec]] = {}
    for part in visible_parts:
        if part.sibling_group:
            groups.setdefault(part.sibling_group, []).append(part)

    sibling_z: dict[int, float] = {}
    sibling_weak: set[int] = set()
    for gname, members in groups.items():
        if len(members) < config.sibling_weak_group_size:
            continue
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

        if len(valid_ids) < config.sibling_weak_group_size:
            continue
        mat = np.stack(descs, axis=0)
        med_vec = np.median(mat, axis=0)
        dists = np.linalg.norm(mat - med_vec[None, :], axis=1)
        med_d = float(np.median(dists))
        mad = max(float(np.median(np.abs(dists - med_d))), config.sibling_mad_floor)
        zs = 0.6745 * (dists - med_d) / mad
        for pid, zval in zip(valid_ids, zs):
            sibling_z[pid] = float(zval)
            if len(valid_ids) == config.sibling_weak_group_size:
                sibling_weak.add(pid)

    # Resolve final verdicts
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
        null_pct = float(info["null_pct"])
        sub_scores: dict[str, float] = {
            "S_edge": round(float(info["s_edge"]), 4),
            "S_struct": round(float(info["s_struct"]), 4),
        }
        if info["s_emb"] is not None:
            sub_scores["S_emb"] = round(float(info["s_emb"]), 4)

        z_val = sibling_z.get(part.part_id)
        if part.part_id in sibling_weak:
            flags.append("WEAK_GROUP")
        is_outlier = (
            z_val is not None
            and part.part_id not in sibling_weak
            and abs(z_val) > config.sibling_z_thresh
        )

        if part.visibility_class == "TINY":
            flags.append("TINY")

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
                    sibling_group=part.sibling_group,
                    sibling_z=round(z_val, 3) if z_val is not None else None,
                    anchor_used=st.anchor_used,
                    refine_offset_px=st.refine_offset_px,
                    area_cad_px=st.area_cad_px,
                    area_real_px=st.area_real_px,
                    bbox_real=st.refined_anchor_bbox,
                    flags=flags,
                    reason=f"Verdict capped to UNCERTAIN due to alignment status={alignment.status} (conf={alignment.confidence:.2f}).",
                )
            )
            continue

        # Verdict table (Section 8)
        verdict: Verdict
        conf: float
        reason: str
        if part.visibility_class == "TINY":
            if null_pct >= config.tiny_pct_present:
                verdict = "PRESENT"
                conf = min(1.0, (null_pct - config.tiny_pct_present) / max(1.0, 100.0 - config.tiny_pct_present) * 0.5 + 0.5)
                reason = f"TINY part decisively above null ({null_pct:.1f}% >= {config.tiny_pct_present:.1f}%)."
            elif null_pct <= config.tiny_pct_absent:
                verdict = "ABSENT"
                conf = min(1.0, (config.tiny_pct_absent - null_pct) / max(1.0, config.tiny_pct_absent) * 0.5 + 0.5)
                reason = f"TINY part decisively inside null ({null_pct:.1f}% <= {config.tiny_pct_absent:.1f}%)."
            else:
                verdict = "UNCERTAIN"
                conf = 0.25
                reason = f"TINY part non-decisive (null_percentile={null_pct:.1f}%); capped to UNCERTAIN."
        else:
            above_null = null_pct >= config.null_pct_present
            inside_null = null_pct <= config.null_pct_marginal_low
            well_inside_null = null_pct <= config.null_pct_absent_high

            if above_null and not is_outlier:
                verdict = "PRESENT"
                dist = (null_pct - config.null_pct_present) / max(1.0, 100.0 - config.null_pct_present)
                conf = 0.6 + 0.4 * min(1.0, dist)
                reason = f"Above bare-surface null (pct={null_pct:.1f}%, score={s_k:.3f})."
            elif above_null and is_outlier:
                verdict = "UNCERTAIN"
                flags.append("POSSIBLE_SWAP")
                conf = 0.35
                reason = f"Above null (pct={null_pct:.1f}%) but sibling-group outlier (z={z_val:.2f})."
            elif inside_null and is_outlier:
                verdict = "ABSENT"
                conf = 0.85
                reason = f"Inside bare-surface null (pct={null_pct:.1f}%) and sibling-group outlier (z={z_val:.2f})."
            elif inside_null and not is_outlier:
                if well_inside_null:
                    verdict = "ABSENT"
                    dist = (config.null_pct_absent_high - null_pct) / max(1.0, config.null_pct_absent_high)
                    conf = 0.5 + 0.3 * min(1.0, dist)
                    reason = f"Well inside bare-surface null (pct={null_pct:.1f}%, score={s_k:.3f})."
                else:
                    verdict = "UNCERTAIN"
                    conf = 0.3
                    reason = f"Borderline inside null (pct={null_pct:.1f}%) without sibling corroboration."
            else:
                verdict = "UNCERTAIN"
                conf = 0.3
                reason = f"Marginal null percentile ({null_pct:.1f}%); requires visual check."

        conf = round(max(0.0, min(1.0, conf * alignment.confidence)), 4)
        results.append(
            PartInspectionResult(
                part_id=part.part_id,
                name=part.name,
                verdict=verdict,
                score=round(s_k, 4),
                confidence=conf,
                sub_scores=sub_scores,
                null_percentile=round(null_pct, 2),
                sibling_group=part.sibling_group,
                sibling_z=round(z_val, 3) if z_val is not None else None,
                anchor_used=st.anchor_used,
                refine_offset_px=st.refine_offset_px,
                area_cad_px=st.area_cad_px,
                area_real_px=st.area_real_px,
                bbox_real=st.refined_anchor_bbox,
                flags=flags,
                reason=reason,
            )
        )

    return results
