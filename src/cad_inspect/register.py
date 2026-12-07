"""Gated ECC + silhouette/multi-start registration cascade (S2)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cad_inspect.config import InspectConfig
from cad_inspect.preprocess import compute_cad_maps, compute_real_maps
from cad_inspect.schemas import (
    AlignmentResult,
    AlignmentStatus,
    CandidateScore,
    ExclusionZone,
    PartSpec,
)


def _zncc(a: np.ndarray, b: np.ndarray) -> float:
    """Zero-mean normalized cross-correlation between two 1D float arrays."""
    if a.size < 16:
        return 0.0
    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    am = af - np.mean(af)
    bm = bf - np.mean(bf)
    denom = float(np.linalg.norm(am) * np.linalg.norm(bm))
    if denom < 1e-9:
        return 0.0
    return float(np.dot(am, bm) / denom)


def h_plausible(
    H: np.ndarray,
    cad_silhouette: np.ndarray,
    img_size_wh: tuple[int, int],
    config: InspectConfig,
    is_tier2: bool = False,
) -> bool:
    """Check geometric plausibility of homography H (scale, rotation, shear, persp, cond, trans, frame)."""
    if H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return False
    if abs(float(H[2, 2])) < 1e-8:
        return False
    Hn = H.astype(np.float64) / float(H[2, 2])
    if abs(float(np.linalg.det(Hn))) < 1e-8:
        return False

    A = Hn[:2, :2]
    try:
        u, s, vt = np.linalg.svd(A)
    except np.linalg.LinAlgError:
        return False

    if s[1] <= 1e-9:
        return False
    cond = float(s[0] / s[1])
    if cond >= config.h_cond_max:
        return False
    if s[1] < config.h_scale_min or s[0] > config.h_scale_max:
        return False

    # Rotation angle
    R = u @ vt
    if np.linalg.det(R) < 0:
        return False
    rot_deg = abs(math.degrees(math.atan2(float(R[1, 0]), float(R[0, 0]))))
    if rot_deg > config.h_rot_max_deg:
        return False

    # Shear: cosine between transformed basis vectors
    c0 = A[:, 0]
    c1 = A[:, 1]
    n0 = float(np.linalg.norm(c0))
    n1 = float(np.linalg.norm(c1))
    if n0 < 1e-9 or n1 < 1e-9:
        return False
    shear = abs(float(np.dot(c0, c1) / (n0 * n1)))
    if shear > config.h_shear_max:
        return False

    # Perspective terms in normalized [-1, 1] coordinates
    w, h = img_size_wh
    T_norm = np.array([[2.0 / w, 0.0, -1.0], [0.0, 2.0 / h, -1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_inv = np.linalg.inv(T_norm)
    H_norm = T_norm @ Hn @ T_inv
    if abs(float(H_norm[2, 2])) < 1e-8:
        return False
    H_norm /= float(H_norm[2, 2])
    if abs(float(H_norm[2, 0])) > config.h_persp_max or abs(float(H_norm[2, 1])) > config.h_persp_max:
        return False

    # Translation of silhouette centroid
    ys, xs = np.where(cad_silhouette > 0)
    if len(xs) == 0:
        return False
    cx, cy = float(xs.mean()), float(ys.mean())
    pt = Hn @ np.array([cx, cy, 1.0], dtype=np.float64)
    if abs(float(pt[2])) < 1e-8:
        return False
    tx_eff = float(pt[0] / pt[2]) - cx
    ty_eff = float(pt[1] / pt[2]) - cy
    max_trans_frac = config.h_trans_max_frac_t2 if is_tier2 else config.h_trans_max_frac_t1
    if math.hypot(tx_eff, ty_eff) > max_trans_frac * max(w, h):
        return False

    # At least 95% of warped silhouette inside frame (sample up to ~4000 points deterministically)
    step = max(1, len(xs) // 4000)
    pts = np.stack([xs[::step], ys[::step]], axis=1).astype(np.float32).reshape(-1, 1, 2)
    t_pts = cv2.perspectiveTransform(pts, Hn).reshape(-1, 2)
    inside = (t_pts[:, 0] >= 0) & (t_pts[:, 0] < w) & (t_pts[:, 1] >= 0) & (t_pts[:, 1] < h)
    in_frac = float(np.mean(inside))
    if in_frac < config.h_in_frame_min:
        return False

    return True


def _trimmed_chamfer(dists: np.ndarray, trim_pct: float) -> float:
    """Compute trimmed mean chamfer distance using points <= `trim_pct` percentile."""
    if dists.size == 0:
        return 999.0
    cutoff = float(np.percentile(dists, trim_pct))
    kept = dists[dists <= cutoff]
    return float(np.mean(kept)) if kept.size > 0 else float(np.mean(dists))


def _edge_inlier_fraction(
    H: np.ndarray,
    cad_maps: dict[str, Any],
    real_maps: dict[str, np.ndarray],
    img_size_wh: tuple[int, int],
    config: InspectConfig,
) -> float:
    """Fraction of CAD edges landing within `align_edge_inlier_tol_px` of a real edge."""
    w, h = img_size_wh
    cad_edges: np.ndarray = cad_maps["cad_edges"]
    scoring_mask: np.ndarray = cad_maps["scoring_mask"]
    ey, ex = np.where((cad_edges > 0) & (scoring_mask > 0))
    if len(ex) == 0:
        return 0.0
    pts = np.stack([ex, ey], axis=1).astype(np.float32).reshape(-1, 1, 2)
    t_pts = np.round(cv2.perspectiveTransform(pts, np.asarray(H, dtype=np.float64)).reshape(-1, 2)).astype(np.int32)
    inb = (t_pts[:, 0] >= 0) & (t_pts[:, 0] < w) & (t_pts[:, 1] >= 0) & (t_pts[:, 1] < h)
    if not np.any(inb):
        return 0.0
    dists = real_maps["dist_tf"][t_pts[inb, 1], t_pts[inb, 0]]
    return float(np.sum(dists <= config.align_edge_inlier_tol_px)) / float(len(ex))


def evaluate_candidate(
    name: str,
    H: np.ndarray,
    cad_maps: dict[str, Any],
    real_maps: dict[str, np.ndarray],
    img_size_wh: tuple[int, int],
    config: InspectConfig,
    ecc_cc: float | None = None,
    is_tier2: bool = False,
) -> CandidateScore:
    """Evaluate trimmed chamfer_px, grad_ncc, and h_plausible for a candidate homography H."""
    w, h = img_size_wh
    H_f64 = np.asarray(H, dtype=np.float64)

    cad_edges: np.ndarray = cad_maps["cad_edges"]
    cad_grad_work: np.ndarray = cad_maps["grad_mag_work"]
    scoring_mask: np.ndarray = cad_maps["scoring_mask"]
    scoring_mask_work: np.ndarray = cad_maps["scoring_mask_work"]
    cad_sil: np.ndarray = cad_maps["silhouette"]

    # Native-resolution trimmed chamfer on CAD edge pixels inside scoring band
    ey, ex = np.where((cad_edges > 0) & (scoring_mask > 0))
    if len(ex) > 0:
        pts = np.stack([ex, ey], axis=1).astype(np.float32).reshape(-1, 1, 2)
        t_pts = np.round(cv2.perspectiveTransform(pts, H_f64).reshape(-1, 2)).astype(np.int32)
        inb = (t_pts[:, 0] >= 0) & (t_pts[:, 0] < w) & (t_pts[:, 1] >= 0) & (t_pts[:, 1] < h)
        if np.any(inb):
            dists = real_maps["dist_tf"][t_pts[inb, 1], t_pts[inb, 0]]
            chamfer_px = _trimmed_chamfer(dists, config.chamfer_trim_percentile)
        else:
            chamfer_px = 999.0
    else:
        chamfer_px = 999.0

    # Working-scale grad_ncc (sigma=1.5 at working scale)
    wh, ww = cad_grad_work.shape[:2]
    sx_w, sy_w = ww / float(w), wh / float(h)
    Sw = np.array([[sx_w, 0.0, 0.0], [0.0, sy_w, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    H_work = Sw @ H_f64 @ np.linalg.inv(Sw)
    H_work /= H_work[2, 2]
    w_mask = cv2.warpPerspective(scoring_mask_work, H_work, (ww, wh), flags=cv2.INTER_NEAREST)
    w_grad = cv2.warpPerspective(cad_grad_work, H_work, (ww, wh), flags=cv2.INTER_LINEAR)
    valid = w_mask > 0
    grad_ncc = _zncc(w_grad[valid], real_maps["grad_mag_work"][valid]) if np.any(valid) else 0.0
    plausible = h_plausible(H_f64, cad_sil, img_size_wh, config, is_tier2=is_tier2)

    return CandidateScore(
        name=name,
        chamfer_px=round(chamfer_px, 4),
        grad_ncc=round(grad_ncc, 4),
        ecc_cc=round(float(ecc_cc), 4) if ecc_cc is not None else None,
        h_plausible=plausible,
        selected=False,
        H=[[float(v) for v in row] for row in H_f64],
    )


def _work_scale(w: int, h: int, config: InspectConfig) -> float:
    """Compute coarse registration working scale factor capped at `reg_max_long_side`."""
    long_side = max(w, h)
    if long_side <= config.reg_max_long_side:
        return 1.0
    return float(config.reg_max_long_side) / float(long_side)


def run_ecc_pyramid(
    cad_grad_work: np.ndarray,
    real_grad_work: np.ndarray,
    scoring_mask_work: np.ndarray,
    H_init_native: np.ndarray,
    native_size_wh: tuple[int, int],
    config: InspectConfig,
) -> tuple[np.ndarray, float | None]:
    """Run coarse-to-fine ECC (template=CAD, input=real) at `reg_max_long_side`, returning native H.

    Note: OpenCV's `inputMask` masks `inputImage` in `inputImage` coordinates, so at
    each scale we mask `cad_grad_work` by `scoring_mask_work` and pass the H-warped band as `inputMask`.
    """
    w, h = native_size_wh
    wh, ww = cad_grad_work.shape[:2]
    sx_w = ww / float(w)
    sy_w = wh / float(h)
    Sw = np.array([[sx_w, 0.0, 0.0], [0.0, sy_w, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    Sw_inv = np.array([[1.0 / sx_w, 0.0, 0.0], [0.0, 1.0 / sy_w, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    H_work = Sw @ np.asarray(H_init_native, dtype=np.float64) @ Sw_inv
    H_work /= H_work[2, 2]
    last_cc: float | None = None
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, config.ecc_max_iters, config.ecc_eps)

    for scale in config.ecc_scales:
        sw = max(32, int(round(ww * scale)))
        sh = max(32, int(round(wh * scale)))
        sx = sw / float(ww)
        sy = sh / float(wh)

        S = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        S_inv = np.array([[1.0 / sx, 0.0, 0.0], [0.0, 1.0 / sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        H_s = S @ H_work @ S_inv
        H_s /= H_s[2, 2]

        cad_s = cad_grad_work if scale == 1.0 else cv2.resize(cad_grad_work, (sw, sh), interpolation=cv2.INTER_AREA)
        real_s = real_grad_work if scale == 1.0 else cv2.resize(real_grad_work, (sw, sh), interpolation=cv2.INTER_AREA)
        mask_s = scoring_mask_work if scale == 1.0 else cv2.resize(scoring_mask_work, (sw, sh), interpolation=cv2.INTER_NEAREST)

        # Restrict template gradient to the CAD scoring band
        cad_masked = (cad_s * (mask_s > 0).astype(np.float32)).astype(np.float32)
        real_f = real_s.astype(np.float32)
        # Warp scoring mask into real image coordinates for OpenCV's inputMask
        real_mask_s = cv2.warpPerspective(mask_s, H_s, (sw, sh), flags=cv2.INTER_NEAREST)
        if np.count_nonzero(real_mask_s) < 64:
            H_native = Sw_inv @ H_work @ Sw
            return H_native / H_native[2, 2], None

        use_affine = scale <= config.ecc_affine_max_scale
        try:
            if use_affine:
                W = H_s[:2, :].astype(np.float32)
                cc, W_out = cv2.findTransformECC(
                    cad_masked, real_f, W, cv2.MOTION_AFFINE, criteria, real_mask_s
                )
                H_out = np.vstack([W_out.astype(np.float64), [0.0, 0.0, 1.0]])
            else:
                W = H_s.astype(np.float32)
                cc, W_out = cv2.findTransformECC(
                    cad_masked, real_f, W, cv2.MOTION_HOMOGRAPHY, criteria, real_mask_s
                )
                H_out = W_out.astype(np.float64)
            H_work = S_inv @ H_out @ S
            H_work /= H_work[2, 2]
            last_cc = float(cc)
        except cv2.error:
            H_native = Sw_inv @ H_work @ Sw
            return H_native / H_native[2, 2], None

    H_native = Sw_inv @ H_work @ Sw
    H_native /= H_native[2, 2]
    return H_native, last_cc


def _silhouette_moments_H(
    cad_sil: np.ndarray,
    real_bgr: np.ndarray,
    config: InspectConfig,
) -> np.ndarray | None:
    """Seeded GrabCut real foreground -> moments-based similarity H_init."""
    h, w = real_bgr.shape[:2]
    ys, xs = np.where(cad_sil > 0)
    if len(xs) < 100:
        return None

    x0 = max(0, int(xs.min()) - config.grabcut_margin_px)
    y0 = max(0, int(ys.min()) - config.grabcut_margin_px)
    x1 = min(w - 1, int(xs.max()) + config.grabcut_margin_px)
    y1 = min(h - 1, int(ys.max()) + config.grabcut_margin_px)

    # Downsample to <=512px long side for fast deterministic GrabCut
    scale = min(0.25, 0.5 * _work_scale(w, h, config))
    sw, sh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
    small_bgr = cv2.resize(real_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    rect = (
        max(1, int(x0 * scale)),
        max(1, int(y0 * scale)),
        max(10, int((x1 - x0) * scale)),
        max(10, int((y1 - y0) * scale)),
    )
    gc_mask = np.zeros((sh, sw), dtype=np.uint8)
    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)
    try:
        cv2.grabCut(small_bgr, gc_mask, rect, bgd_model, fgd_model, config.grabcut_iters, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None

    fg_small = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), np.uint8(255), np.uint8(0))
    if np.count_nonzero(fg_small) < 100:
        return None

    cad_small = cv2.resize(cad_sil, (sw, sh), interpolation=cv2.INTER_NEAREST)
    m_cad = cv2.moments(cad_small, binaryImage=True)
    m_real = cv2.moments(fg_small, binaryImage=True)
    if m_cad["m00"] < 10 or m_real["m00"] < 10:
        return None

    cx_c, cy_c = m_cad["m10"] / m_cad["m00"], m_cad["m01"] / m_cad["m00"]
    cx_r, cy_r = m_real["m10"] / m_real["m00"], m_real["m01"] / m_real["m00"]
    s_ratio = math.sqrt(m_real["m00"] / m_cad["m00"])
    if not (config.h_scale_min <= s_ratio <= config.h_scale_max):
        s_ratio = 1.0

    ang_c = 0.5 * math.atan2(2.0 * m_cad["mu11"], m_cad["mu20"] - m_cad["mu02"])
    ang_r = 0.5 * math.atan2(2.0 * m_real["mu11"], m_real["mu20"] - m_real["mu02"])
    dtheta = ang_r - ang_c
    if abs(math.degrees(dtheta)) > config.h_rot_max_deg:
        dtheta = 0.0

    cos_t = s_ratio * math.cos(dtheta)
    sin_t = s_ratio * math.sin(dtheta)
    cx_full, cy_full = cx_c / scale, cy_c / scale
    rx_full, ry_full = cx_r / scale, cy_r / scale
    tx = rx_full - (cos_t * cx_full - sin_t * cy_full)
    ty = ry_full - (sin_t * cx_full + cos_t * cy_full)
    return np.array([[cos_t, -sin_t, tx], [sin_t, cos_t, ty], [0.0, 0.0, 1.0]], dtype=np.float64)


def _multistart_ecc_init(
    cad_grad: np.ndarray,
    real_grad: np.ndarray,
    scoring_mask: np.ndarray,
    config: InspectConfig,
) -> np.ndarray | None:
    """Grid search small rotations & translations at coarse scale (`multistart_scale * reg_max_long_side`)."""
    h, w = cad_grad.shape[:2]
    ws = _work_scale(w, h, config)
    s = ws * config.multistart_scale
    sw, sh = max(32, int(round(w * s))), max(32, int(round(h * s)))
    sx, sy = sw / float(w), sh / float(h)
    cad_s = cv2.resize(cad_grad, (sw, sh), interpolation=cv2.INTER_AREA)
    real_s = cv2.resize(real_grad, (sw, sh), interpolation=cv2.INTER_AREA)
    mask_s = cv2.resize(scoring_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
    cad_m = cad_s * (mask_s > 0).astype(np.float32)

    cx, cy = sw / 2.0, sh / 2.0
    best_ncc = -1.0
    best_H: np.ndarray | None = None
    long_s = max(sw, sh)

    for ang in config.multistart_angles_deg:
        M_rot = cv2.getRotationMatrix2D((cx, cy), -ang, 1.0)
        for fx in config.multistart_shift_fracs:
            for fy in config.multistart_shift_fracs:
                M = M_rot.copy()
                M[0, 2] += fx * long_s
                M[1, 2] += fy * long_s
                w_cad = cv2.warpAffine(cad_m, M, (sw, sh), flags=cv2.INTER_LINEAR)
                w_mask = cv2.warpAffine(mask_s, M, (sw, sh), flags=cv2.INTER_NEAREST) > 0
                if np.count_nonzero(w_mask) < 32:
                    continue
                ncc = _zncc(w_cad[w_mask], real_s[w_mask])
                if ncc > best_ncc:
                    best_ncc = ncc
                    H_s = np.vstack([M, [0.0, 0.0, 1.0]])
                    S = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                    best_H = np.linalg.inv(S) @ H_s @ S
                    best_H /= best_H[2, 2]

    return best_H


def _load_manual_H(
    init_h_path: Path | None,
    anchors_path: Path | None,
) -> np.ndarray | None:
    """Load Tier 3 manual 3x3 homography or >=4 anchor point pairs."""
    if init_h_path is not None:
        data = json.loads(init_h_path.read_text(encoding="utf-8-sig"))
        mat = data["H"] if isinstance(data, dict) and "H" in data else data
        H = np.asarray(mat, dtype=np.float64)
        if H.shape != (3, 3):
            raise ValueError(f"--init-H matrix must be 3x3, got {H.shape}")
        return H
    if anchors_path is not None:
        data = json.loads(anchors_path.read_text(encoding="utf-8-sig"))
        if "cad_points" in data and "real_points" in data:
            src = np.asarray(data["cad_points"], dtype=np.float32)
            dst = np.asarray(data["real_points"], dtype=np.float32)
        elif "pairs" in data:
            src = np.asarray([p["cad"] for p in data["pairs"]], dtype=np.float32)
            dst = np.asarray([p["real"] for p in data["pairs"]], dtype=np.float32)
        else:
            raise ValueError("Anchors JSON must have cad_points/real_points or pairs.")
        if len(src) < 4 or len(src) != len(dst):
            raise ValueError("Anchors JSON requires at least 4 matching CAD/real point pairs.")
        H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        return H
    return None


def _passes_absolute_gates(
    cand: CandidateScore,
    cad_maps: dict[str, Any],
    real_maps: dict[str, np.ndarray],
    img_size_wh: tuple[int, int],
    config: InspectConfig,
) -> bool:
    """C5 absolute quality gates rejecting unrelated or far-off viewpoint scenes."""
    if not cand.h_plausible:
        return False
    if cand.chamfer_px > config.align_abs_max_chamfer_px:
        return False
    if cand.grad_ncc < config.align_abs_min_grad_ncc:
        return False
    inlier_frac = _edge_inlier_fraction(
        np.asarray(cand.H, dtype=np.float64), cad_maps, real_maps, img_size_wh, config
    )
    return inlier_frac >= config.align_abs_min_edge_inlier_frac


def _passes_improvement_gate(
    cand: CandidateScore,
    baseline: CandidateScore,
    config: InspectConfig,
    require_ecc_cc: bool = True,
) -> bool:
    if not cand.h_plausible:
        return False
    if require_ecc_cc and (cand.ecc_cc is None or cand.ecc_cc < config.ecc_cc_min):
        return False
    if cand.chamfer_px > baseline.chamfer_px - config.delta_chamfer_min:
        return False
    if cand.grad_ncc < baseline.grad_ncc + config.grad_ncc_min_delta:
        return False
    return True


def _run_loftr_seed(cad_bgr: np.ndarray, real_bgr: np.ndarray) -> np.ndarray | None:
    """Optional Tier 2b LoFTR seed (imported lazily only when --use-loftr is passed)."""
    try:
        import torch  # type: ignore[import-not-found]
        from kornia.feature import LoFTR  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "--use-loftr requires optional extras from requirements-extra.txt (torch, kornia)."
        ) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    matcher = LoFTR(pretrained="outdoor").to(device).eval()
    h, w = cad_bgr.shape[:2]
    scale = min(1.0, 640.0 / max(w, h))
    sw, sh = int(round(w * scale)), int(round(h * scale))
    g0 = cv2.cvtColor(cv2.resize(cad_bgr, (sw, sh)), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    g1 = cv2.cvtColor(cv2.resize(real_bgr, (sw, sh)), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    t0 = torch.from_numpy(g0)[None, None].to(device)
    t1 = torch.from_numpy(g1)[None, None].to(device)
    with torch.no_grad():
        out = matcher({"image0": t0, "image1": t1})
    mkpts0 = out["keypoints0"].cpu().numpy() / scale
    mkpts1 = out["keypoints1"].cpu().numpy() / scale
    if len(mkpts0) < 8:
        return None
    H, _ = cv2.findHomography(mkpts0, mkpts1, cv2.RANSAC, 5.0)
    return H


def register_case(
    cad_bgr: np.ndarray,
    id_map: np.ndarray,
    parts: list[PartSpec],
    real_bgr: np.ndarray,
    config: InspectConfig,
    init_h_path: Path | None = None,
    anchors_path: Path | None = None,
) -> tuple[AlignmentResult, dict[str, Any], dict[str, np.ndarray]]:
    """Run S2 gated registration cascade and return AlignmentResult + precomputed maps."""
    h, w = cad_bgr.shape[:2]
    img_size_wh = (w, h)
    cad_maps = compute_cad_maps(cad_bgr, id_map, parts, config)
    real_maps = compute_real_maps(real_bgr, config)
    excl_zone: ExclusionZone = cad_maps["exclusion_zone"]

    candidates: list[CandidateScore] = []
    tiers_tried: list[str] = ["identity"]

    # Candidate 0: identity
    H_eye = np.eye(3, dtype=np.float64)
    cand_id = evaluate_candidate("identity", H_eye, cad_maps, real_maps, img_size_wh, config)
    candidates.append(cand_id)

    best_cand: CandidateScore | None = None
    best_status: AlignmentStatus = "FAILED"

    # Tier 1: ecc_tight
    tiers_tried.append("ecc_tight")
    H_t1, cc_t1 = run_ecc_pyramid(
        cad_maps["grad_mag_work"], real_maps["grad_mag_work"], cad_maps["scoring_mask_work"], H_eye, img_size_wh, config
    )
    cand_t1 = evaluate_candidate("ecc_tight", H_t1, cad_maps, real_maps, img_size_wh, config, ecc_cc=cc_t1)
    candidates.append(cand_t1)

    if _passes_improvement_gate(cand_t1, cand_id, config, require_ecc_cc=True) and _passes_absolute_gates(
        cand_t1, cad_maps, real_maps, img_size_wh, config
    ):
        best_cand = cand_t1
        best_status = "OK"

    # Check if identity is valid baseline when T1 didn't pass
    id_is_sane = _passes_absolute_gates(cand_id, cad_maps, real_maps, img_size_wh, config) and (
        cand_id.chamfer_px <= config.identity_max_chamfer_px
        and cand_id.grad_ncc >= config.identity_min_grad_ncc
    )

    # Tier 2: silhouette_init+ecc (or multistart_ecc contingency) if T1 failed or identity weak
    if best_cand is None:
        tiers_tried.append("silhouette_init+ecc")
        H_seed = None
        if config.tier2_mode in ("auto", "silhouette"):
            H_seed = _silhouette_moments_H(cad_maps["silhouette"], real_bgr, config)
        if H_seed is None or config.tier2_mode == "multistart":
            H_seed = _multistart_ecc_init(
                cad_maps["grad_mag_work"], real_maps["grad_mag_work"], cad_maps["scoring_mask_work"], config
            )
            if H_seed is not None:
                # _multistart_ecc_init receives work-scale maps; convert seed back to native coords
                wh, ww = cad_maps["grad_mag_work"].shape[:2]
                Sw = np.array([[ww / float(w), 0.0, 0.0], [0.0, wh / float(h), 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                H_seed = np.linalg.inv(Sw) @ H_seed @ Sw
                H_seed /= H_seed[2, 2]
        if H_seed is not None:
            H_t2, cc_t2 = run_ecc_pyramid(
                cad_maps["grad_mag_work"], real_maps["grad_mag_work"], cad_maps["scoring_mask_work"], H_seed, img_size_wh, config
            )
            cand_t2 = evaluate_candidate(
                "silhouette_init+ecc",
                H_t2,
                cad_maps,
                real_maps,
                img_size_wh,
                config,
                ecc_cc=cc_t2,
                is_tier2=True,
            )
        else:
            cand_t2 = evaluate_candidate(
                "silhouette_init+ecc",
                H_eye,
                cad_maps,
                real_maps,
                img_size_wh,
                config,
                ecc_cc=None,
                is_tier2=True,
            )
        candidates.append(cand_t2)
        if _passes_improvement_gate(cand_t2, cand_id, config, require_ecc_cc=True) and _passes_absolute_gates(
            cand_t2, cad_maps, real_maps, img_size_wh, config
        ):
            best_cand = cand_t2
            best_status = "OK" if (cand_t2.ecc_cc or 0.0) >= config.ecc_cc_min else "DEGRADED"

    # Optional Tier 2b: LoFTR
    if best_cand is None and config.use_loftr:
        tiers_tried.append("loftr+ecc")
        H_loftr = _run_loftr_seed(cad_bgr, real_bgr)
        if H_loftr is not None:
            H_l2, cc_l2 = run_ecc_pyramid(
                cad_maps["grad_mag_work"], real_maps["grad_mag_work"], cad_maps["scoring_mask_work"], H_loftr, img_size_wh, config
            )
            cand_l = evaluate_candidate(
                "loftr+ecc", H_l2, cad_maps, real_maps, img_size_wh, config, ecc_cc=cc_l2, is_tier2=True
            )
            candidates.append(cand_l)
            if _passes_improvement_gate(cand_l, cand_id, config, require_ecc_cc=False) and _passes_absolute_gates(
                cand_l, cad_maps, real_maps, img_size_wh, config
            ):
                best_cand = cand_l
                best_status = "DEGRADED"

    # Tier 3: manual rescue
    if best_cand is None and (init_h_path is not None or anchors_path is not None):
        tiers_tried.append("manual_rescue")
        H_man = _load_manual_H(init_h_path, anchors_path)
        if H_man is not None:
            cand_m = evaluate_candidate(
                "manual_rescue", H_man, cad_maps, real_maps, img_size_wh, config, is_tier2=True
            )
            candidates.append(cand_m)
            if _passes_absolute_gates(cand_m, cad_maps, real_maps, img_size_wh, config) and (
                cand_m.chamfer_px < cand_id.chamfer_px or cand_m.grad_ncc > cand_id.grad_ncc
            ):
                best_cand = cand_m
                best_status = "OK"

    # Fallback to identity if sane
    if best_cand is None and id_is_sane:
        best_cand = cand_id
        best_status = "OK"

    if best_cand is not None:
        for c in candidates:
            if c.name == best_cand.name:
                c.selected = True
                break
        # Confidence combines gradient correlation & chamfer tightness in [0, 1]
        chamfer_term = math.exp(-best_cand.chamfer_px / 10.0)
        ncc_term = max(0.0, min(1.0, (best_cand.grad_ncc + 0.1) / 0.6))
        confidence = round(float(max(0.0, min(1.0, 0.5 * chamfer_term + 0.5 * ncc_term))), 4)
        selected_name = best_cand.name
        selected_H = best_cand.H
    else:
        best_status = "FAILED"
        confidence = 0.0
        selected_name = "none"
        selected_H = [[float(v) for v in row] for row in H_eye]

    result = AlignmentResult(
        candidates=candidates,
        selected=selected_name,
        H=selected_H,
        status=best_status,
        confidence=confidence,
        tiers_tried=tiers_tried,
        exclusion_zone=excl_zone,
        band_frac=config.band_frac,
    )
    return result, cad_maps, real_maps
