"""C6/M9 Validation Protocol: area-stratified LOCO folds + synthetic ablations (torch-free & --use-dino).

Keeps TestImage* and TestCase2 strictly read-only (never tunes thresholds on them).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cad_inspect.config import InspectConfig
from cad_inspect.loader import load_bgr_drop_alpha, load_case_bundle
from cad_inspect.refine import refine_parts
from cad_inspect.register import register_case
from cad_inspect.verify import verify_parts


def _run_image_mem(cad_bgr, id_map, parts, real_bgr, cfg: InspectConfig):
    cv2.setRNGSeed(cfg.seed)
    cv2.setNumThreads(1)
    cv2.setUseOptimized(False)
    align, cm, rm = register_case(cad_bgr, id_map, parts, real_bgr, cfg)
    warped, states = refine_parts(id_map, parts, align, rm, cfg)
    res = verify_parts(cad_bgr, real_bgr, parts, align, warped, states, cm, rm, cfg)
    return align, res


def _paint_over_part(real_bgr: np.ndarray, id_map: np.ndarray, H: np.ndarray, part_id: int) -> np.ndarray:
    h, w = real_bgr.shape[:2]
    mask = cv2.warpPerspective((id_map == part_id).astype(np.uint8) * 255, H, (w, h), flags=cv2.INTER_NEAREST)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    mask = cv2.dilate(mask, kern)
    return cv2.inpaint(real_bgr, mask, 15, cv2.INPAINT_TELEA)


def _swap_part_patch(real_bgr: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    out = real_bgr.copy()
    x, y, bw, bh = bbox
    cx, cy = x + bw // 2, y + bh // 2
    r = max(12, min(bw, bh) // 3)
    cv2.circle(out, (cx, cy), max(bw, bh) // 2 + 6, (120, 122, 124), -1)
    cv2.rectangle(out, (cx - r, cy - r), (cx + r, cy + r), (75, 75, 75), -1)
    cv2.rectangle(out, (cx - r, cy - r), (cx + r, cy + r), (210, 210, 210), 2)
    return out


def _blur_part_patch(real_bgr: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    out = real_bgr.copy()
    h, w = out.shape[:2]
    x, y, bw, bh = bbox
    pad = 24
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
    roi = out[y0:y1, x0:x1]
    if roi.size > 0:
        out[y0:y1, x0:x1] = cv2.GaussianBlur(roi, (0, 0), sigmaX=14.0, sigmaY=14.0)
    return out


def _vis_stats(parts, results) -> dict[str, Any]:
    vis_ids = {p.part_id for p in parts if p.visibility_class == "VISIBLE"}
    vis = [r for r in results if r.part_id in vis_ids]
    n_vis = len(vis)
    n_pres = sum(1 for r in vis if r.verdict == "PRESENT")
    n_abs = sum(1 for r in vis if r.verdict == "ABSENT")
    n_unc = sum(1 for r in vis if r.verdict == "UNCERTAIN")
    cov = (n_pres + n_abs) / max(1, n_vis)
    return {
        "visible": n_vis,
        "present": n_pres,
        "absent": n_abs,
        "uncertain": n_unc,
        "coverage": round(cov, 4),
    }


def _derive_fold_b_config(base_cfg: InspectConfig, parts_tc2, res_tc2, img_w: int, img_h: int) -> tuple[InspectConfig, dict[str, float]]:
    """Derive area-stratified null_z_present floors strictly from clean fitted TestCase2 VISIBLE parts."""
    clean_fitted_tc2 = {2, 15, 19, 28, 29, 32}
    area_map = {p.part_id: p.anchor_area for p in parts_tc2}
    by_res = {r.part_id: r for r in res_tc2}
    bucket_zs: dict[str, list[float]] = {"small": [], "medium": [], "large": []}
    for pid in clean_fitted_tc2:
        r = by_res[pid]
        frac = area_map[pid] / max(1.0, float(img_w * img_h))
        if frac < base_cfg.bucket_small_max_frac:
            bkt = "small"
        elif frac < base_cfg.bucket_medium_max_frac:
            bkt = "medium"
        else:
            bkt = "large"
        if r.null_z is not None:
            bucket_zs[bkt].append(float(r.null_z))

    # Conservative transfer factor (0.5 * min clean z, bounded to [1.1, 2.2]) without touching root
    derived: dict[str, float] = {}
    for bkt in ("small", "medium", "large"):
        if bucket_zs[bkt]:
            z_floor = round(min(2.2, max(1.1, 0.5 * min(bucket_zs[bkt]))), 2)
        else:
            z_floor = getattr(base_cfg, f"null_z_present_{bkt}")
        derived[f"null_z_present_{bkt}"] = z_floor

    return base_cfg.model_copy(update=derived), derived


def main() -> int:
    parser = argparse.ArgumentParser(description="Run LOCO + synthetic ablations validation.")
    parser.add_argument("--dino-swap-only", action="store_true", help="Run clean baselines + sibling_swap ablations with --use-dino.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to save JSON results.")
    args = parser.parse_args()

    data_dir = Path("AI_sample_CAD")
    if not data_dir.is_dir():
        print("AI_sample_CAD not found.", file=sys.stderr)
        return 1

    cfg = InspectConfig(use_dino=args.dino_swap_only)
    b_root, cad_root, id_root, _ = load_case_bundle(data_dir, cfg, case_id="root")
    real_root, _ = load_bgr_drop_alpha(data_dir / "BG_00.png")

    b_tc2, cad_tc2, id_tc2, _ = load_case_bundle(data_dir / "TestCase2", cfg, case_id="TestCase2")
    real_tc2, _ = load_bgr_drop_alpha(data_dir / "TestCase2" / "BG_00.png")

    align_r, res_r_base = _run_image_mem(cad_root, id_root, b_root.parts, real_root, cfg)
    H_r = np.asarray(align_r.H, dtype=np.float64)
    by_r_base = {r.part_id: r for r in res_r_base}
    root_stats = _vis_stats(b_root.parts, res_r_base)

    align_t, res_t_base = _run_image_mem(cad_tc2, id_tc2, b_tc2.parts, real_tc2, cfg)
    H_t = np.asarray(align_t.H, dtype=np.float64)
    by_t_base = {r.part_id: r for r in res_t_base}
    tc2_stats = _vis_stats(b_tc2.parts, res_t_base)

    output_payload: dict[str, Any] = {
        "use_dino": args.dino_swap_only,
        "root_baseline": root_stats,
        "tc2_baseline": tc2_stats,
    }

    if not args.dino_swap_only:
        print("=== M9 Leave-One-Case-Out (LOCO, torch-free) ===", flush=True)
        print(f"Fold A [cal on root -> eval read-only TestCase2]:", flush=True)
        print(f"  root BG_00 (in-sample): {root_stats}", flush=True)
        print(
            f"  TestCase2 BG_00 (LOCO): {tc2_stats} | "
            f"Bolts_M8: 28={by_t_base[28].verdict}, 29={by_t_base[29].verdict}, "
            f"30={by_t_base[30].verdict}({by_t_base[30].flags}), 31={by_t_base[31].verdict}({by_t_base[31].flags})",
            flush=True,
        )

        # Stratified Fold B derived strictly from TestCase2 clean fitted parts -> evaluated on root BG_00
        th_t, tw_t = real_tc2.shape[:2]
        cfg_fold_b, derived_b = _derive_fold_b_config(cfg, b_tc2.parts, res_t_base, tw_t, th_t)
        _, res_root_b = _run_image_mem(cad_root, id_root, b_root.parts, real_root, cfg_fold_b)
        fold_b_stats = _vis_stats(b_root.parts, res_root_b)
        print(f"Fold B [stratified z from TestCase2 {derived_b} -> eval root BG_00 (LOCO)]: {fold_b_stats}", flush=True)

        # Threshold trade-off table on root/BG_00 negative control
        print("\n=== Negative Control Coverage Trade-off (root/BG_00.png) ===", flush=True)
        tradeoff: list[dict[str, Any]] = []
        for z_sm, z_md, z_lg, c_rel in [
            (1.0, 1.2, 1.5, 0.45),
            (1.2, 1.5, 2.0, 0.50),
            (1.5, 2.0, 2.0, 0.50),
            (2.0, 2.0, 2.0, 0.65),
        ]:
            cfg_sw = cfg.model_copy(
                update={
                    "null_z_present_small": z_sm,
                    "null_z_present_medium": z_md,
                    "null_z_present_large": z_lg,
                    "content_rel_floor": c_rel,
                }
            )
            _, r_sw = _run_image_mem(cad_root, id_root, b_root.parts, real_root, cfg_sw)
            st_sw = _vis_stats(b_root.parts, r_sw)
            row = {"z_small": z_sm, "z_med": z_md, "z_large": z_lg, "content_rel": c_rel, **st_sw}
            tradeoff.append(row)
            print(f"  {row}", flush=True)

        output_payload["fold_a_tc2"] = tc2_stats
        output_payload["fold_b_derived"] = derived_b
        output_payload["fold_b_root"] = fold_b_stats
        output_payload["tradeoff_root"] = tradeoff
    else:
        print("=== M9 --use-dino Baselines & Sibling-Swap Ablation ===", flush=True)
        print(f"  root BG_00 (DINOv2):      {root_stats}", flush=True)
        print(f"  TestCase2 BG_00 (DINOv2): {tc2_stats}", flush=True)

    print("\n=== Synthetic Ablations ===", flush=True)
    vis_root_ids = {p.part_id for p in b_root.parts if p.visibility_class == "VISIBLE"}
    ablation_specs = [
        ("root/BG_00", cad_root, id_root, b_root.parts, real_root, H_r, by_r_base, vis_root_ids, [23, 24, 25]),
        ("TestCase2/BG_00", cad_tc2, id_tc2, b_tc2.parts, real_tc2, H_t, by_t_base, {2, 15, 19, 28, 29, 32}, [28, 29]),
    ]

    ablation_records: list[dict[str, Any]] = []
    for cname, cad_b, id_m, parts, real_b, H_mat, base_by, clean_vis_ids, targets in ablation_specs:
        for pid in targets:
            bbox = base_by[pid].bbox_real
            if bbox is None:
                continue
            cases_to_run = (
                [("sibling_swap", _swap_part_patch(real_b, bbox))]
                if args.dino_swap_only
                else [
                    ("paint_over", _paint_over_part(real_b, id_m, H_mat, pid)),
                    ("sibling_swap", _swap_part_patch(real_b, bbox)),
                    ("local_blur", _blur_part_patch(real_b, bbox)),
                ]
            )
            for kind, img_abl in cases_to_run:
                _, res_a = _run_image_mem(cad_b, id_m, parts, img_abl, cfg)
                by_a = {r.part_id: r for r in res_a}
                target_v = by_a[pid].verdict
                detected = target_v in ("ABSENT", "UNCERTAIN")
                untouched_false_absent = sum(
                    1
                    for oid in clean_vis_ids
                    if oid != pid and by_a[oid].verdict == "ABSENT" and base_by[oid].verdict != "ABSENT"
                )
                rec = {
                    "case": cname,
                    "part_id": pid,
                    "ablation": kind,
                    "target_verdict": target_v,
                    "detected_non_present": detected,
                    "flags": by_a[pid].flags,
                    "sibling_z": by_a[pid].sibling_z,
                    "S_emb": by_a[pid].sub_scores.get("S_emb"),
                    "untouched_false_absent": untouched_false_absent,
                    "untouched_total": len(clean_vis_ids) - 1,
                }
                ablation_records.append(rec)
                print(
                    f"  {cname:<16s} pid={pid:2d} {kind:<13s} -> {target_v:<9s} "
                    f"det={str(detected):<5s} z_sib={str(by_a[pid].sibling_z):<6s} "
                    f"flags={by_a[pid].flags} fa={untouched_false_absent}/{len(clean_vis_ids)-1}",
                    flush=True,
                )

    total_ab = len(ablation_records)
    total_det = sum(1 for r in ablation_records if r["detected_non_present"])
    total_fa = sum(r["untouched_false_absent"] for r in ablation_records)
    total_untouched = sum(r["untouched_total"] for r in ablation_records)
    print(
        f"\nSummary ({'DINOv2 swap-only' if args.dino_swap_only else 'torch-free'}): "
        f"non-PRESENT recall={total_det}/{total_ab} ({100*total_det/max(1,total_ab):.1f}%), "
        f"untouched false-absent={total_fa}/{total_untouched}",
        flush=True,
    )
    output_payload["ablations"] = ablation_records

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(output_payload, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
