"""Reproduces the S2 candidate comparison table across all cases & real images.

Includes SIFT as a diagnostic-only row (never used in src/cad_inspect/register.py).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from cad_inspect.config import InspectConfig
from cad_inspect.loader import discover_all_cases, load_bgr_drop_alpha, load_case_bundle
from cad_inspect.register import (
    _multistart_ecc_init,
    _silhouette_moments_H,
    evaluate_candidate,
    register_case,
    run_ecc_pyramid,
)


def _sift_diagnostic_row(
    cad_bgr: np.ndarray,
    real_bgr: np.ndarray,
    cad_maps: dict,
    real_maps: dict,
    img_size_wh: tuple[int, int],
    config: InspectConfig,
) -> dict[str, object]:
    """Diagnostic-only SIFT baseline (not used by the pipeline), run at `reg_max_long_side`."""
    sift = cv2.SIFT_create()
    w, h = img_size_wh
    scale = min(1.0, float(config.reg_max_long_side) / float(max(w, h)))
    sw, sh = int(round(w * scale)), int(round(h * scale))
    g0 = cv2.resize(cv2.cvtColor(cad_bgr, cv2.COLOR_BGR2GRAY), (sw, sh), interpolation=cv2.INTER_AREA)
    g1 = cv2.resize(cv2.cvtColor(real_bgr, cv2.COLOR_BGR2GRAY), (sw, sh), interpolation=cv2.INTER_AREA)
    sil_s = cv2.resize((cad_maps["silhouette"] * 255).astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST)
    kp0, des0 = sift.detectAndCompute(g0, sil_s)
    kp1, des1 = sift.detectAndCompute(g1, None)
    n_inliers = 0
    if des0 is not None and des1 is not None and len(des0) >= 4 and len(des1) >= 4:
        bf = cv2.BFMatcher(cv2.NORM_L2)
        matches = bf.knnMatch(des0, des1, k=2)
        good = [m for pair in matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]
        if len(good) >= 4:
            src = np.float32([kp0[m.queryIdx].pt for m in good]).reshape(-1, 1, 2) / scale
            dst = np.float32([kp1[m.trainIdx].pt for m in good]).reshape(-1, 1, 2) / scale
            H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
            if mask is not None and H is not None:
                n_inliers = int(np.sum(mask))
                cand = evaluate_candidate("sift_diag", H, cad_maps, real_maps, img_size_wh, config, is_tier2=True)
                return {
                    "candidate": "sift_diag",
                    "chamfer_px": cand.chamfer_px,
                    "grad_ncc": cand.grad_ncc,
                    "ecc_cc": None,
                    "h_plausible": cand.h_plausible,
                    "selected": False,
                    "sift_inliers": n_inliers,
                }
    return {
        "candidate": "sift_diag",
        "chamfer_px": None,
        "grad_ncc": None,
        "ecc_cc": None,
        "h_plausible": False,
        "selected": False,
        "sift_inliers": n_inliers,
    }


def run_benchmark(data_dir: Path, out_dir: Path) -> list[dict[str, object]]:
    cfg = InspectConfig()
    rows: list[dict[str, object]] = []
    for case_id, case_dir in discover_all_cases(data_dir):
        bundle, cad_bgr, id_map, _ = load_case_bundle(case_dir, cfg, case_id=case_id)
        for real_path_str in bundle.real_paths:
            rp = Path(real_path_str)
            print(f"[benchmark] Registering {case_id}/{rp.name}...", flush=True)
            real_bgr, _ = load_bgr_drop_alpha(rp)
            res, cad_maps, real_maps = register_case(cad_bgr, id_map, bundle.parts, real_bgr, cfg)

            # Evaluate both GrabCut silhouette init and multi-start ECC init for comparison
            w, h = bundle.image_size
            H_gc = _silhouette_moments_H(cad_maps["silhouette"], real_bgr, cfg)
            gc_cc = None
            gc_cand = None
            if H_gc is not None:
                H_gc_ecc, gc_cc = run_ecc_pyramid(
                    cad_maps["grad_mag_work"], real_maps["grad_mag_work"], cad_maps["scoring_mask_work"], H_gc, (w, h), cfg
                )
                gc_cand = evaluate_candidate(
                    "grabcut_sil+ecc", H_gc_ecc, cad_maps, real_maps, (w, h), cfg, ecc_cc=gc_cc, is_tier2=True
                )

            H_ms_work = _multistart_ecc_init(
                cad_maps["grad_mag_work"], real_maps["grad_mag_work"], cad_maps["scoring_mask_work"], cfg
            )
            ms_cand = None
            if H_ms_work is not None:
                wh, ww = cad_maps["grad_mag_work"].shape[:2]
                Sw = np.array([[ww / float(w), 0.0, 0.0], [0.0, wh / float(h), 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                H_ms = np.linalg.inv(Sw) @ H_ms_work @ Sw
                H_ms /= H_ms[2, 2]
                H_ms_ecc, ms_cc = run_ecc_pyramid(
                    cad_maps["grad_mag_work"], real_maps["grad_mag_work"], cad_maps["scoring_mask_work"], H_ms, (w, h), cfg
                )
                ms_cand = evaluate_candidate(
                    "multistart+ecc", H_ms_ecc, cad_maps, real_maps, (w, h), cfg, ecc_cc=ms_cc, is_tier2=True
                )

            for c in res.candidates:
                rows.append(
                    {
                        "case": case_id,
                        "real_image": rp.name,
                        "candidate": c.name,
                        "chamfer_px": c.chamfer_px,
                        "grad_ncc": c.grad_ncc,
                        "ecc_cc": c.ecc_cc,
                        "h_plausible": c.h_plausible,
                        "selected": c.selected,
                        "status": res.status,
                        "sift_inliers": None,
                    }
                )
            for extra_cand in (gc_cand, ms_cand):
                if extra_cand is not None:
                    rows.append(
                        {
                            "case": case_id,
                            "real_image": rp.name,
                            "candidate": extra_cand.name,
                            "chamfer_px": extra_cand.chamfer_px,
                            "grad_ncc": extra_cand.grad_ncc,
                            "ecc_cc": extra_cand.ecc_cc,
                            "h_plausible": extra_cand.h_plausible,
                            "selected": False,
                            "status": res.status,
                            "sift_inliers": None,
                        }
                    )
            sift_row = _sift_diagnostic_row(cad_bgr, real_bgr, cad_maps, real_maps, (w, h), cfg)
            sift_row["case"] = case_id
            sift_row["real_image"] = rp.name
            sift_row["status"] = res.status
            rows.append(sift_row)

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "benchmark_table.csv"
    fieldnames = [
        "case",
        "real_image",
        "candidate",
        "chamfer_px",
        "grad_ncc",
        "ecc_cc",
        "h_plausible",
        "selected",
        "status",
        "sift_inliers",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    (out_dir / "benchmark_table.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark S2 registration candidates.")
    parser.add_argument("--data", type=Path, default=Path("AI_sample_CAD"))
    parser.add_argument("--out", type=Path, default=Path("outputs/benchmark"))
    args = parser.parse_args(argv)

    rows = run_benchmark(args.data, args.out)
    print(f"{'Case':<10} {'Image':<22} {'Candidate':<20} {'Chamfer':>8} {'GradNCC':>8} {'ECC_CC':>7} {'Plaus':>6} {'Sel':>4} {'SIFT_inl':>8}")
    print("-" * 100)
    for r in rows:
        ch = f"{r['chamfer_px']:.2f}" if r["chamfer_px"] is not None else "-"
        gn = f"{r['grad_ncc']:.3f}" if r["grad_ncc"] is not None else "-"
        ec = f"{r['ecc_cc']:.3f}" if r["ecc_cc"] is not None else "-"
        si = str(r["sift_inliers"]) if r["sift_inliers"] is not None else "-"
        print(
            f"{str(r['case']):<10} {str(r['real_image']):<22} {str(r['candidate']):<20} "
            f"{ch:>8} {gn:>8} {ec:>7} {str(r['h_plausible']):>6} {str(r['selected']):>4} {si:>8}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
