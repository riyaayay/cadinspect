"""ID-mask decoding, Fragmented-Mask Guard (S1), anchors, and safe warping (S3)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from cad_inspect.config import InspectConfig
from cad_inspect.part_map import assign_sibling_groups
from cad_inspect.schemas import PartSpec, VisibilityClass


def decode_id_mask(
    mask_path: Path,
    palette_map: dict[tuple[int, int, int], int] | None = None,
) -> tuple[np.ndarray, str, list[str]]:
    """Decode stencil ID map from 24-bit R-only BMP, grayscale, RGB palette, or 16-bit image."""
    raw = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Could not read mask image: {mask_path}")

    warnings: list[str] = []
    if raw.ndim == 2:
        return raw.astype(np.uint16), f"grayscale_{raw.dtype}", warnings

    if raw.ndim == 3 and raw.shape[2] >= 3:
        # OpenCV reads BGR: index 0 is B, index 1 is G, index 2 is R.
        b = raw[:, :, 0]
        g = raw[:, :, 1]
        r = raw[:, :, 2]

        if bool(np.all(g == 0) and np.all(b == 0)):
            return r.astype(np.uint16), "rgb_r_channel_only", warnings

        if bool(np.array_equal(r, g) and np.array_equal(g, b)):
            return r.astype(np.uint16), "rgb_grayscale", warnings

        if not palette_map:
            raise ValueError(
                f"Mask {mask_path} is a multi-color RGB image, but no RGB palette map was provided."
            )

        rgb = np.stack([r, g, b], axis=-1)
        flat = rgb.reshape(-1, 3)
        packed = (
            (flat[:, 0].astype(np.uint32) << 16)
            | (flat[:, 1].astype(np.uint32) << 8)
            | flat[:, 2].astype(np.uint32)
        )

        unique_packed, inverse = np.unique(packed, return_inverse=True)
        lut = np.zeros(len(unique_packed), dtype=np.uint16)
        unmapped_colors: list[tuple[int, int, int]] = []

        for idx, pval in enumerate(unique_packed):
            triplet = (int((pval >> 16) & 0xFF), int((pval >> 8) & 0xFF), int(pval & 0xFF))
            if triplet in palette_map:
                lut[idx] = int(palette_map[triplet])
            elif triplet == (0, 0, 0):
                lut[idx] = 0
            else:
                unmapped_colors.append(triplet)
                lut[idx] = 0

        if unmapped_colors:
            warnings.append(f"Unmapped RGB palette colors in mask (mapped to 0): {unmapped_colors[:10]}")

        id_map = lut[inverse].reshape(raw.shape[0], raw.shape[1])
        return id_map, "rgb_palette", warnings

    raise ValueError(f"Unsupported mask shape {raw.shape} for {mask_path}")


def compute_scaled_r_merge(image_width: int, config: InspectConfig) -> int:
    """Scale `r_merge_px` proportionally to image width with floor 1 px."""
    return max(1, int(round(config.r_merge_px * (image_width / float(config.r_merge_ref_width)))))


def analyze_part_masks(
    id_map: np.ndarray,
    parts: list[PartSpec],
    config: InspectConfig,
) -> list[PartSpec]:
    """Run S1 Fragmented-Mask Guard: compute CC stats, anchor cluster, coherence, class, sibling group."""
    _, width = id_map.shape[:2]
    r_merge = compute_scaled_r_merge(width, config)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_merge + 1, 2 * r_merge + 1))

    updated: list[PartSpec] = []
    for part in parts:
        binary = (id_map == part.part_id).astype(np.uint8)
        pixel_area = int(np.count_nonzero(binary))
        if pixel_area == 0:
            updated.append(
                part.model_copy(
                    update={
                        "pixel_area": 0,
                        "largest_cc_area": 0,
                        "n_components": 0,
                        "bbox_full": None,
                        "anchor_area": 0,
                        "anchor_centroid": None,
                        "anchor_bbox": None,
                        "coherence": 0.0,
                        "visibility_class": "NOT_VISIBLE",
                        "sibling_group": None,
                    }
                )
            )
            continue

        n_labels, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )
        n_components = int(n_labels - 1)
        cc_areas = cc_stats[1:, cv2.CC_STAT_AREA]
        largest_cc_idx = int(np.argmax(cc_areas)) + 1
        largest_cc_area = int(cc_areas[largest_cc_idx - 1])
        bx, by, bw, bh = cv2.boundingRect(binary)
        bbox_full = (int(bx), int(by), int(bw), int(bh))

        dilated = cv2.dilate(binary, kernel)
        d_labels, d_map = cv2.connectedComponents(dilated, connectivity=8)
        fg_mask = binary > 0
        weights = np.bincount(d_map[fg_mask], minlength=d_labels)
        if d_labels > 1 and int(np.max(weights[1:])) > 0:
            best_cluster = int(np.argmax(weights[1:])) + 1
            anchor_mask = fg_mask & (d_map == best_cluster)
        else:
            anchor_mask = cc_labels == largest_cc_idx

        anchor_area = int(np.count_nonzero(anchor_mask))
        ay, ax = np.where(anchor_mask)
        anchor_centroid = (float(ax.mean()), float(ay.mean()))
        ax0, ay0, aw, ah = cv2.boundingRect(anchor_mask.astype(np.uint8))
        anchor_bbox = (int(ax0), int(ay0), int(aw), int(ah))

        coherence = float(anchor_area / pixel_area)
        vis_class: VisibilityClass
        if coherence < config.coherence_min or anchor_area < config.anchor_min_tiny:
            vis_class = "SPECKLE"
        elif anchor_area < config.anchor_min_visible:
            vis_class = "TINY"
        else:
            vis_class = "VISIBLE"

        updated.append(
            part.model_copy(
                update={
                    "pixel_area": pixel_area,
                    "largest_cc_area": largest_cc_area,
                    "n_components": n_components,
                    "bbox_full": bbox_full,
                    "anchor_area": anchor_area,
                    "anchor_centroid": anchor_centroid,
                    "anchor_bbox": anchor_bbox,
                    "coherence": coherence,
                    "visibility_class": vis_class,
                }
            )
        )

    return assign_sibling_groups(updated, config)


def warp_id_mask(
    id_map: np.ndarray,
    H: np.ndarray,
    out_size_wh: tuple[int, int],
    parts: list[PartSpec],
    config: InspectConfig,
) -> np.ndarray:
    """Warp ID mask with INTER_NEAREST; re-rasterize TINY parts through transformed contours."""
    out_w, out_h = out_size_wh
    H_f64 = np.asarray(H, dtype=np.float64)
    warped = cv2.warpPerspective(
        id_map.astype(np.uint16),
        H_f64,
        (out_w, out_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    for part in parts:
        if part.visibility_class != "TINY" and not (
            part.visibility_class == "VISIBLE" and part.pixel_area < config.anchor_min_visible
        ):
            continue
        binary = (id_map == part.part_id).astype(np.uint8)
        if not np.any(binary):
            continue
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for cnt in contours:
            if len(cnt) == 0:
                continue
            pts = cnt.astype(np.float32).reshape(-1, 1, 2)
            t_pts = cv2.perspectiveTransform(pts, H_f64)
            poly = np.round(t_pts).astype(np.int32).reshape(-1, 2)
            if len(poly) >= 3:
                cv2.fillPoly(warped, [poly], int(part.part_id))
            elif len(poly) >= 1:
                for px, py in poly:
                    if 0 <= px < out_w and 0 <= py < out_h:
                        warped[py, px] = int(part.part_id)
                cv2.polylines(warped, [poly], isClosed=False, color=int(part.part_id), thickness=1)

    return warped.astype(np.uint16)
