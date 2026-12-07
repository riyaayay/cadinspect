"""C6 Validation Protocol: Leave-one-case-out check + synthetic ablations on clean images.

Keeps TestImage* and TestCase2 strictly read-only (never tunes thresholds on them).
"""

from __future__ import annotations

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
    # Paint over original bolt and draw a flat dark-rimmed square disc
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


def main() -> int:
    data_dir = Path("AI_sample_CAD")
    if not data_dir.is_dir():
        print("AI_sample_CAD not found.", file=sys.stderr)
        return 1

    cfg = InspectConfig()
    # Load both clean reference cases
    b_root, cad_root, id_root, _ = load_case_bundle(data_dir, cfg, case_id="root")
    real_root, _ = load_bgr_drop_alpha(data_dir / "BG_00.png")

    b_tc2, cad_tc2, id_tc2, _ = load_case_bundle(data_dir / "TestCase2", cfg, case_id="TestCase2")
    real_tc2, _ = load_bgr_drop_alpha(data_dir / "TestCase2" / "BG_00.png")

    # 1. Leave-one-case-out (LOCO) evaluation
    print("=== C6 Leave-One-Case-Out (LOCO) ===", flush=True)
    _, res_root = _run_image_mem(cad_root, id_root, b_root.parts, real_root, cfg)
    vis_root_ids = {p.part_id for p in b_root.parts if p.visibility_class == "VISIBLE"}
    root_vis = [r for r in res_root if r.part_id in vis_root_ids]
    print(
        f"Fold A (cfg calibrated on root -> eval read-only TestCase2): "
        f"root VISIBLE PRESENT={sum(r.verdict=='PRESENT' for r in root_vis)}/{len(root_vis)}, "
        f"ABSENT={sum(r.verdict=='ABSENT' for r in root_vis)}"
    )

    _, res_tc2 = _run_image_mem(cad_tc2, id_tc2, b_tc2.parts, real_tc2, cfg)
    by_tc2 = {r.part_id: r for r in res_tc2}
    print(
        f"  TestCase2 Bolts_M8: 28={by_tc2[28].verdict}, 29={by_tc2[29].verdict}, "
        f"30={by_tc2[30].verdict}({by_tc2[30].flags}), 31={by_tc2[31].verdict}({by_tc2[31].flags})"
    )

    # Fold B: threshold derived solely from TestCase2 clean fitted bolts (min null_z among clean fitted VISIBLE = 3.30 -> z_thresh=2.0)
    cfg_fold_b = cfg.model_copy(update={"null_z_present": 2.0})
    _, res_root_b = _run_image_mem(cad_root, id_root, b_root.parts, real_root, cfg_fold_b)
    root_vis_b = [r for r in res_root_b if r.part_id in vis_root_ids]
    print(
        f"Fold B (z_present=2.0 from TestCase2 clean bolts -> eval root BG_00): "
        f"PRESENT={sum(r.verdict=='PRESENT' for r in root_vis_b)}/{len(root_vis_b)}, "
        f"ABSENT={sum(r.verdict=='ABSENT' for r in root_vis_b)}, "
        f"UNCERTAIN={sum(r.verdict=='UNCERTAIN' for r in root_vis_b)}"
    )

    # 2. Synthetic ablations on clean images (root BG_00.png & TestCase2 BG_00.png fitted parts)
    print("\n=== C6 Synthetic Ablations on Clean Images ===", flush=True)
    align_r, res_r_base = _run_image_mem(cad_root, id_root, b_root.parts, real_root, cfg)
    H_r = np.asarray(align_r.H, dtype=np.float64)
    by_r_base = {r.part_id: r for r in res_r_base}

    align_t, res_t_base = _run_image_mem(cad_tc2, id_tc2, b_tc2.parts, real_tc2, cfg)
    H_t = np.asarray(align_t.H, dtype=np.float64)
    by_t_base = {r.part_id: r for r in res_t_base}

    # Test targets: clean fitted hex nuts on root (23, 24, 25) and clean fitted bolts on TestCase2 (28, 29)
    ablation_records: list[dict[str, Any]] = []
    ablation_specs = [
        ("root/BG_00", cad_root, id_root, b_root.parts, real_root, H_r, by_r_base, vis_root_ids, [23, 24, 25]),
        ("TestCase2/BG_00", cad_tc2, id_tc2, b_tc2.parts, real_tc2, H_t, by_t_base, {2, 15, 19, 28, 29, 32}, [28, 29]),
    ]

    for cname, cad_b, id_m, parts, real_b, H_mat, base_by, clean_vis_ids, targets in ablation_specs:
        for pid in targets:
            bbox = base_by[pid].bbox_real
            if bbox is None:
                continue
            for kind, img_abl in [
                ("paint_over", _paint_over_part(real_b, id_m, H_mat, pid)),
                ("sibling_swap", _swap_part_patch(real_b, bbox)),
                ("local_blur", _blur_part_patch(real_b, bbox)),
            ]:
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
                    "untouched_false_absent": untouched_false_absent,
                    "untouched_total": len(clean_vis_ids) - 1,
                }
                ablation_records.append(rec)
                print(
                    f"  {cname:<16s} pid={pid:2d} {kind:<13s} -> verdict={target_v:<9s} "
                    f"detected={str(detected):<5s} false_absent={untouched_false_absent}/{len(clean_vis_ids)-1}",
                    flush=True,
                )

    total_ab = len(ablation_records)
    total_det = sum(1 for r in ablation_records if r["detected_non_present"])
    total_strict_abs = sum(1 for r in ablation_records if r["target_verdict"] == "ABSENT")
    total_fa = sum(r["untouched_false_absent"] for r in ablation_records)
    total_untouched = sum(r["untouched_total"] for r in ablation_records)
    print(
        f"\nSummary: non-PRESENT recall={total_det}/{total_ab} ({100*total_det/total_ab:.1f}%), "
        f"strict ABSENT={total_strict_abs}/{total_ab}, "
        f"untouched false-absent={total_fa}/{total_untouched} ({100*total_fa/max(1,total_untouched):.2f}%)"
    )

    out_path = Path("outputs/validation_loco_ablations.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(ablation_records, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
