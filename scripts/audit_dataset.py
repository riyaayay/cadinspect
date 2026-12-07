"""M0 Dataset Audit Script: re-derives every dataset fact in Section 2 of the plan."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


def decode_bmp_id_map(mask_path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode ID map from 24-bit RGB BMP (R-channel only) or grayscale/16-bit mask."""
    raw = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Could not read mask: {mask_path}")
    info: dict[str, Any] = {"shape": raw.shape, "dtype": str(raw.dtype)}
    if raw.ndim == 2:
        info["encoding"] = "grayscale_or_16bit"
        return raw.astype(np.uint16), info
    if raw.ndim == 3 and raw.shape[2] >= 3:
        b, g, r = raw[:, :, 0], raw[:, :, 1], raw[:, :, 2]
        g_zero = bool(np.all(g == 0))
        b_zero = bool(np.all(b == 0))
        all_eq = bool(np.array_equal(r, g) and np.array_equal(g, b))
        info["g_all_zero"] = g_zero
        info["b_all_zero"] = b_zero
        if g_zero and b_zero:
            info["encoding"] = "rgb_r_channel_only"
            return r.astype(np.uint16), info
        if all_eq:
            info["encoding"] = "rgb_grayscale"
            return r.astype(np.uint16), info
        info["encoding"] = "rgb_palette_raw"
        return r.astype(np.uint16), info
    raise ValueError(f"Unsupported mask shape {raw.shape} for {mask_path}")


def inspect_png_alpha(img_path: Path) -> dict[str, Any]:
    """Check PNG mode, dimensions, and count of pixels with alpha < 255."""
    with Image.open(img_path) as im:
        mode = im.mode
        size = im.size  # (W, H)
        arr = np.array(im)
    alpha_lt_255 = 0
    if arr.ndim == 3 and arr.shape[2] == 4:
        alpha_lt_255 = int(np.sum(arr[:, :, 3] < 255))
    return {"path": str(img_path), "mode": mode, "size": size, "alpha_lt_255": alpha_lt_255}


def audit_case(case_dir: Path, case_name: str) -> dict[str, Any]:
    """Audit one case directory (CAD, mask, JSON, and real images)."""
    cad_path = case_dir / "FG_00.png"
    mask_path = case_dir / "Mask_00_00.bmp"
    json_files = sorted(case_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No JSON found in {case_dir}")
    json_path = json_files[0]

    raw_text = json_path.read_text(encoding="utf-8-sig")
    data = json.loads(raw_text)
    top_keys = list(data.keys())
    entries = data[top_keys[0]]

    id_map, mask_info = decode_bmp_id_map(mask_path)
    pngs = sorted(case_dir.glob("*.png"))
    png_info = [inspect_png_alpha(p) for p in pngs]

    part_stats: list[dict[str, Any]] = []
    n_visible = 0
    n_fragmented_lt_80 = 0
    visible_areas: list[tuple[int, str, int]] = []

    for entry in entries:
        sid = int(entry["StencilValue"])
        name = str(entry["Name"])
        node_id = int(entry.get("NodeId", 0))
        binary = (id_map == sid).astype(np.uint8)
        area = int(np.sum(binary))
        if area == 0:
            part_stats.append(
                {
                    "part_id": sid,
                    "name": name,
                    "node_id": node_id,
                    "pixel_area": 0,
                    "largest_cc_area": 0,
                    "n_components": 0,
                    "bbox_wh": (0, 0),
                    "largest_cc_ratio": 0.0,
                }
            )
            continue

        n_visible += 1
        visible_areas.append((area, name, sid))
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        cc_areas = stats[1:, cv2.CC_STAT_AREA] if num_labels > 1 else np.array([0])
        largest_cc = int(np.max(cc_areas))
        n_comp = int(num_labels - 1)
        ys, xs = np.where(binary > 0)
        bw = int(xs.max() - xs.min() + 1)
        bh = int(ys.max() - ys.min() + 1)
        ratio = largest_cc / area
        if ratio < 0.80:
            n_fragmented_lt_80 += 1

        part_stats.append(
            {
                "part_id": sid,
                "name": name,
                "node_id": node_id,
                "pixel_area": area,
                "largest_cc_area": largest_cc,
                "n_components": n_comp,
                "bbox_wh": (bw, bh),
                "largest_cc_ratio": round(ratio, 4),
            }
        )

    visible_areas_sorted = sorted(visible_areas, key=lambda t: t[0])
    return {
        "case": case_name,
        "cad_exists": cad_path.exists(),
        "mask": mask_info,
        "json_path": str(json_path),
        "json_top_keys": top_keys,
        "json_top_key_matches_mask": (top_keys[0] == mask_path.name),
        "n_parts_in_json": len(entries),
        "n_visible_parts": n_visible,
        "n_absent_parts": len(entries) - n_visible,
        "n_fragmented_largest_cc_lt_80pct": n_fragmented_lt_80,
        "smallest_visible": visible_areas_sorted[0] if visible_areas_sorted else None,
        "largest_visible": visible_areas_sorted[-1] if visible_areas_sorted else None,
        "pngs": png_info,
        "parts": part_stats,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit CAD Inspect dataset cases.")
    parser.add_argument("--data", type=Path, required=True, help="Path to AI_sample_CAD directory")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to save audit JSON")
    args = parser.parse_args(argv)

    if not args.data.exists():
        print(f"Dataset directory not found: {args.data}", file=sys.stderr)
        return 1

    cases: list[tuple[str, Path]] = [("root", args.data)]
    tc2 = args.data / "TestCase2"
    if tc2.is_dir():
        cases.append(("TestCase2", tc2))

    results = [audit_case(path, name) for name, path in cases]
    for res in results:
        print(f"=== Case: {res['case']} ===")
        print(f"Mask encoding: {res['mask']}")
        print(f"JSON top key: {res['json_top_keys']} (matches mask: {res['json_top_key_matches_mask']})")
        print(
            f"Parts: {res['n_parts_in_json']} total, {res['n_visible_parts']} visible, "
            f"{res['n_absent_parts']} absent, {res['n_fragmented_largest_cc_lt_80pct']} with largest_cc < 80%"
        )
        print(f"Smallest visible: {res['smallest_visible']}, Largest visible: {res['largest_visible']}")
        for p in res["pngs"]:
            print(f"  PNG {Path(p['path']).name}: mode={p['mode']} size={p['size']} alpha<255={p['alpha_lt_255']}")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
