"""Preprocessing utilities: alpha drop, CLAHE, Sobel gradients, Canny, and CAD band/edges (S2)."""

from __future__ import annotations

import cv2
import numpy as np

from cad_inspect.config import InspectConfig
from cad_inspect.schemas import ExclusionZone, PartSpec


def effective_edge_tol(w: int, h: int, config: InspectConfig) -> float:
    """Scale edge tolerance proportionally for resolutions above `edge_tol_ref_long_side`."""
    scale = max(1.0, float(max(w, h)) / float(config.edge_tol_ref_long_side))
    return float(config.edge_tol_px * scale)


def effective_edge_sigma(w: int, h: int, config: InspectConfig) -> float:
    """Scale edge distance decay sigma proportionally with image resolution."""
    scale = max(1.0, float(max(w, h)) / float(config.edge_tol_ref_long_side))
    return float(config.edge_sigma_px * scale)


def drop_alpha_array(img: np.ndarray) -> tuple[np.ndarray, int]:
    """Drop alpha channel from BGRA image and return (bgr, n_alpha_lt_255)."""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), 0
    if img.shape[2] == 4:
        n_lt = int(np.count_nonzero(img[:, :, 3] < 255))
        return img[:, :, :3].copy(), n_lt
    return img[:, :, :3].copy(), 0


def to_gray_clahe(bgr: np.ndarray, config: InspectConfig) -> np.ndarray:
    """Convert BGR image to grayscale and apply CLAHE."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    clahe = cv2.createCLAHE(
        clipLimit=config.clahe_clip_limit,
        tileGridSize=(config.clahe_tile_grid, config.clahe_tile_grid),
    )
    return clahe.apply(gray)


def smoothed_sobel_mag(
    gray: np.ndarray,
    sigma: float,
    ksize: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Gaussian-smoothed Sobel gradient magnitude normalized to [0, 1], plus gx, gy."""
    blurred = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=ksize)
    mag = cv2.magnitude(gx, gy)
    hi = float(np.percentile(mag, 99.9)) if mag.size > 0 else 0.0
    if hi > 1e-6:
        mag_norm = np.clip(mag / hi, 0.0, 1.0).astype(np.float32)
    else:
        mag_norm = np.zeros_like(mag, dtype=np.float32)
    return mag_norm, gx, gy


def compute_real_maps(
    real_bgr: np.ndarray,
    config: InspectConfig,
) -> dict[str, np.ndarray]:
    """Precompute CLAHE gray, native & working-scale Sobel gradients, Canny edges, and dist transform."""
    h, w = real_bgr.shape[:2]
    gray_clahe = to_gray_clahe(real_bgr, config)
    grad_mag, gx, gy = smoothed_sobel_mag(gray_clahe, config.grad_sigma, config.sobel_ksize)

    work_scale = min(1.0, float(config.reg_max_long_side) / float(max(w, h)))
    ww, wh = max(64, int(round(w * work_scale))), max(64, int(round(h * work_scale)))
    if work_scale < 1.0:
        gray_work = cv2.resize(gray_clahe, (ww, wh), interpolation=cv2.INTER_AREA)
        grad_mag_work, _, _ = smoothed_sobel_mag(gray_work, config.grad_sigma, config.sobel_ksize)
    else:
        grad_mag_work = grad_mag

    smoothed_u8 = cv2.GaussianBlur(gray_clahe, (0, 0), sigmaX=config.grad_sigma, sigmaY=config.grad_sigma)
    edges = cv2.Canny(smoothed_u8, config.canny_low, config.canny_high)
    inv_edges = np.where(edges > 0, np.uint8(0), np.uint8(255))
    dist_tf = cv2.distanceTransform(inv_edges, cv2.DIST_L2, 5).astype(np.float32)

    return {
        "gray_clahe": gray_clahe,
        "grad_mag": grad_mag,
        "grad_mag_work": grad_mag_work,
        "gx": gx,
        "gy": gy,
        "edges": edges,
        "dist_tf": dist_tf,
    }


def compute_cad_maps(
    cad_bgr: np.ndarray,
    id_map: np.ndarray,
    parts: list[PartSpec],
    config: InspectConfig,
) -> dict[str, object]:
    """Build CAD gradient map, domain-gap-robust label edges, silhouette, and scoring band mask."""
    h, w = id_map.shape[:2]
    gray_cad = cv2.cvtColor(cad_bgr, cv2.COLOR_BGR2GRAY) if cad_bgr.ndim == 3 else cad_bgr
    grad_mag, gx, gy = smoothed_sobel_mag(gray_cad, config.grad_sigma, config.sobel_ksize)

    work_scale = min(1.0, float(config.reg_max_long_side) / float(max(w, h)))
    ww, wh = max(64, int(round(w * work_scale))), max(64, int(round(h * work_scale)))
    if work_scale < 1.0:
        gray_cad_work = cv2.resize(gray_cad, (ww, wh), interpolation=cv2.INTER_AREA)
        grad_mag_work, _, _ = smoothed_sobel_mag(gray_cad_work, config.grad_sigma, config.sobel_ksize)
    else:
        grad_mag_work = grad_mag

    silhouette = (id_map > 0).astype(np.uint8)
    speckle_ids = [p.part_id for p in parts if p.visibility_class == "SPECKLE"]
    speckle_mask = np.isin(id_map, speckle_ids) if speckle_ids else np.zeros((h, w), dtype=bool)

    # CAD edges: silhouette boundary + internal boundaries between non-SPECKLE coherent parts
    sil_k = np.ones((3, 3), dtype=np.uint8)
    sil_edge = cv2.morphologyEx(silhouette, cv2.MORPH_GRADIENT, sil_k) > 0

    diff_h = (id_map[:, :-1] != id_map[:, 1:]) & (~speckle_mask[:, :-1]) & (~speckle_mask[:, 1:])
    diff_v = (id_map[:-1, :] != id_map[1:, :]) & (~speckle_mask[:-1, :]) & (~speckle_mask[1:, :])
    internal = np.zeros((h, w), dtype=bool)
    internal[:, :-1] |= diff_h & ((id_map[:, :-1] > 0) | (id_map[:, 1:] > 0))
    internal[:-1, :] |= diff_v & ((id_map[:-1, :] > 0) | (id_map[1:, :] > 0))

    cad_edges = np.where(sil_edge | internal, np.uint8(255), np.uint8(0))

    # Tight band around CAD silhouette minus bottom exclusion zone and SPECKLE pixels
    long_side = max(w, h)
    band_r = max(1, int(round(config.band_frac * long_side)))
    band_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band_r + 1, 2 * band_r + 1))
    band_mask = cv2.dilate(silhouette, band_kernel)

    scoring_mask = band_mask.copy()
    if config.exclude_bottom_frac > 0.0 and np.any(silhouette):
        _, sy, _, sh = cv2.boundingRect(silhouette)
        y_excl_min = sy + int(round((1.0 - config.exclude_bottom_frac) * sh))
        y_excl_max = sy + sh
        scoring_mask[y_excl_min:, :] = 0
    else:
        y_excl_min = h
        y_excl_max = h

    scoring_mask[speckle_mask] = 0
    scoring_mask = np.where(scoring_mask > 0, np.uint8(255), np.uint8(0))

    excl = ExclusionZone(
        bottom_frac=config.exclude_bottom_frac,
        y_min=int(y_excl_min),
        y_max=int(y_excl_max),
    )
    return {
        "gray": gray_cad,
        "grad_mag": grad_mag,
        "grad_mag_work": grad_mag_work,
        "gx": gx,
        "gy": gy,
        "silhouette": silhouette,
        "cad_edges": cad_edges,
        "scoring_mask": scoring_mask,
        "scoring_mask_work": cv2.resize(scoring_mask, (ww, wh), interpolation=cv2.INTER_NEAREST)
        if work_scale < 1.0
        else scoring_mask,
        "exclusion_zone": excl,
    }
