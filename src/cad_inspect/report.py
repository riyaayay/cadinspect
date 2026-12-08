"""Report generation: overlays, side-by-side, debug/alignment.png, JSON, CSV (S5)."""

from __future__ import annotations

import csv
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cad_inspect.config import InspectConfig
from cad_inspect.refine import RefinedPartState
from cad_inspect.schemas import (
    AlignmentResult,
    CaseBundle,
    InspectionReport,
    PartInspectionResult,
    PartSpec,
    Verdict,
)

_VERDICT_COLORS_BGR: dict[Verdict, tuple[int, int, int]] = {
    "PRESENT": (40, 190, 40),
    "ABSENT": (30, 30, 230),
    "UNCERTAIN": (0, 180, 255),
    "NOT_VISIBLE_IN_CAD": (140, 140, 140),
}


def _save_png_deterministic(img_bgr: np.ndarray, out_path: Path) -> None:
    """Write PNG via OpenCV imencode so output bytes are 100% deterministic."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    if not ok:
        raise RuntimeError(f"Failed to encode PNG: {out_path}")
    out_path.write_bytes(buf.tobytes())


def render_alignment_debug_panel(
    cad_bgr: np.ndarray,
    real_bgr: np.ndarray,
    cad_maps: dict[str, Any],
    alignment: AlignmentResult,
    refined_states: dict[int, RefinedPartState] | None,
    out_path: Path,
) -> None:
    """Render deterministic `debug/alignment.png`: scoring region, overlay, and candidate table."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = real_bgr.shape[:2]
    H = np.asarray(alignment.H, dtype=np.float64)

    p1 = cad_bgr.copy()
    scoring_mask = cad_maps["scoring_mask"] > 0
    cad_edges = cad_maps["cad_edges"] > 0
    tint = np.zeros_like(p1)
    tint[scoring_mask] = (0, 180, 0)
    p1 = cv2.addWeighted(p1, 0.75, tint, 0.25, 0)
    y_excl = alignment.exclusion_zone.y_min
    if alignment.exclusion_zone.bottom_frac > 0.0 and y_excl < h:
        cv2.line(p1, (0, y_excl), (w - 1, y_excl), (0, 0, 255), max(2, w // 500))
    p1[cad_edges] = (0, 255, 255)

    p2 = real_bgr.copy()
    warped_edges = cv2.warpPerspective(cad_maps["cad_edges"], H, (w, h), flags=cv2.INTER_NEAREST) > 0
    p2[warped_edges] = (0, 255, 255)
    if refined_states:
        for st in refined_states.values():
            if not st.anchor_used or st.refined_anchor_bbox is None:
                continue
            rx, ry, rw, rh = st.refined_anchor_bbox
            cv2.rectangle(p2, (rx, ry), (rx + rw, ry + rh), (255, 180, 0), max(2, w // 800))

    disp_w = 960
    disp_h = int(round(h * (disp_w / float(w))))
    p1_rgb = cv2.cvtColor(cv2.resize(p1, (disp_w, disp_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    p2_rgb = cv2.cvtColor(cv2.resize(p2, (disp_w, disp_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)

    fig = plt.figure(figsize=(14, 7), dpi=120)
    gs = fig.add_gridspec(2, 2, height_ratios=[3, 1.3], hspace=0.25, wspace=0.12)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(p1_rgb)
    ax1.set_title("CAD Scoring Band (green) & Exclusion Line (red)")
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(p2_rgb)
    ax2.set_title(f"Aligned Overlay [{alignment.selected}] | Status={alignment.status} Conf={alignment.confidence:.2f}")
    ax2.axis("off")

    ax3 = fig.add_subplot(gs[1, :])
    ax3.axis("off")
    col_labels = ["Candidate", "Chamfer (px)", "Grad NCC", "ECC CC", "Plausible", "Selected"]
    table_rows = [
        [
            c.name,
            f"{c.chamfer_px:.2f}",
            f"{c.grad_ncc:.3f}",
            f"{c.ecc_cc:.3f}" if c.ecc_cc is not None else "-",
            str(c.h_plausible),
            "YES" if c.selected else "-",
        ]
        for c in alignment.candidates
    ]
    tbl = ax3.table(cellText=table_rows, colLabels=col_labels, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.0, 1.35)

    # Render deterministically to RGB buffer and save via cv2 (avoids matplotlib PNG metadata variance)
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
    plt.close(fig)
    _save_png_deterministic(bgr, out_path)


def _draw_part_overlay(
    base_bgr: np.ndarray,
    id_mask: np.ndarray,
    results: list[PartInspectionResult],
    parts: list[PartSpec],
    refined_states: dict[int, RefinedPartState] | None,
    use_refined_shift: bool,
) -> np.ndarray:
    """Draw colored contours, translucent fill, and name+score labels for non-background verdicts."""
    canvas = base_bgr.copy()
    fill_layer = base_bgr.copy()
    h, w = canvas.shape[:2]
    part_by_id = {p.part_id: p for p in parts}
    res_by_id = {r.part_id: r for r in results}

    # Draw largest parts first so fasteners stay clearly visible on top
    ordered = sorted(
        parts,
        key=lambda p: p.anchor_area if p.anchor_area > 0 else p.pixel_area,
        reverse=True,
    )
    thickness = max(2, w // 700)
    font_scale = max(0.45, w / 3200.0)

    for p in ordered:
        r = res_by_id.get(p.part_id)
        if r is None or r.verdict == "NOT_VISIBLE_IN_CAD":
            continue
        color = _VERDICT_COLORS_BGR[r.verdict]
        if use_refined_shift and refined_states and p.part_id in refined_states:
            st = refined_states[p.part_id]
            if st.warped_anchor_bbox is None:
                continue
            bx, by, bw, bh = st.warped_anchor_bbox
            dx = int(round(st.refine_offset_px[0]))
            dy = int(round(st.refine_offset_px[1]))
            sub = (id_mask[by : by + bh, bx : bx + bw] == p.part_id).astype(np.uint8)
            mask = np.zeros((h, w), dtype=np.uint8)
            tx0, ty0 = max(0, bx + dx), max(0, by + dy)
            tx1, ty1 = min(w, bx + dx + bw), min(h, by + dy + bh)
            sx0, sy0 = max(0, -bx - dx), max(0, -by - dy)
            if tx1 > tx0 and ty1 > ty0:
                mask[ty0:ty1, tx0:tx1] = sub[sy0 : sy0 + (ty1 - ty0), sx0 : sx0 + (tx1 - tx0)]
        else:
            if p.anchor_bbox is None:
                continue
            bx, by, bw, bh = p.anchor_bbox
            mask = np.zeros((h, w), dtype=np.uint8)
            mask[by : by + bh, bx : bx + bw] = (id_mask[by : by + bh, bx : bx + bw] == p.part_id).astype(np.uint8)

        if not np.any(mask):
            continue

        # Subtle fill for fasteners; contour-only fill-free for huge parent surfaces (>15% image)
        if p.anchor_area < 0.15 * w * h:
            fill_layer[mask > 0] = color
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, color, thickness)

        # Label near anchor bbox top-left (skip labeling huge parent box center clutter if desired, or put at top-left)
        if p.anchor_area < 0.15 * w * h:
            ys, xs = np.where(mask > 0)
            lx = int(xs.min())
            ly = max(24, int(ys.min()) - 6)
            sc_txt = f"{r.score:.2f}" if r.score is not None else "-"
            label = f"{p.name} ({sc_txt})"
            cv2.putText(canvas, label, (lx + 1, ly + 1), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
            cv2.putText(canvas, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, max(1, thickness - 1), cv2.LINE_AA)

    return cv2.addWeighted(fill_layer, 0.22, canvas, 0.78, 0)


def render_overlays_and_side_by_side(
    cad_bgr: np.ndarray,
    real_bgr: np.ndarray,
    id_map: np.ndarray,
    warped_id_map: np.ndarray,
    parts: list[PartSpec],
    results: list[PartInspectionResult],
    refined_states: dict[int, RefinedPartState],
    out_dir: Path,
) -> dict[str, str]:
    """Render `real_overlay.png`, `cad_overlay.png`, and `side_by_side.png` deterministically."""
    cad_ov = _draw_part_overlay(cad_bgr, id_map, results, parts, None, use_refined_shift=False)
    real_ov = _draw_part_overlay(real_bgr, warped_id_map, results, parts, refined_states, use_refined_shift=True)

    cad_path = out_dir / "cad_overlay.png"
    real_path = out_dir / "real_overlay.png"
    sbs_path = out_dir / "side_by_side.png"

    _save_png_deterministic(cad_ov, cad_path)
    _save_png_deterministic(real_ov, real_path)

    # Side-by-side with legend banner
    h, w = real_ov.shape[:2]
    target_w = min(w, 1280)
    target_h = int(round(h * (target_w / float(w))))
    left = cv2.resize(cad_ov, (target_w, target_h), interpolation=cv2.INTER_AREA)
    right = cv2.resize(real_ov, (target_w, target_h), interpolation=cv2.INTER_AREA)
    combined = np.hstack([left, right])

    counts = {v: 0 for v in ("PRESENT", "ABSENT", "UNCERTAIN", "NOT_VISIBLE_IN_CAD")}
    for r in results:
        counts[r.verdict] = counts.get(r.verdict, 0) + 1

    banner_h = 54
    banner = np.full((banner_h, combined.shape[1], 3), 24, dtype=np.uint8)
    legend_items = [
        ("CAD (left) | Real (right)", (235, 235, 235)),
        (f"PRESENT: {counts['PRESENT']}", _VERDICT_COLORS_BGR["PRESENT"]),
        (f"ABSENT: {counts['ABSENT']}", _VERDICT_COLORS_BGR["ABSENT"]),
        (f"UNCERTAIN: {counts['UNCERTAIN']}", _VERDICT_COLORS_BGR["UNCERTAIN"]),
        (f"NOT_VISIBLE_IN_CAD: {counts['NOT_VISIBLE_IN_CAD']}", _VERDICT_COLORS_BGR["NOT_VISIBLE_IN_CAD"]),
    ]
    x_cur = 20
    for txt, col in legend_items:
        cv2.circle(banner, (x_cur, 27), 8, col, -1)
        cv2.putText(banner, txt, (x_cur + 16, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2, cv2.LINE_AA)
        x_cur += 260 if "CAD" in txt else 220

    sbs = np.vstack([banner, combined])
    _save_png_deterministic(sbs, sbs_path)

    return {
        "cad_overlay": cad_path.name,
        "real_overlay": real_path.name,
        "side_by_side": sbs_path.name,
    }


def write_inspection_outputs(
    bundle: CaseBundle,
    real_image_path: Path,
    alignment: AlignmentResult,
    results: list[PartInspectionResult],
    artifacts: dict[str, str],
    config: InspectConfig,
    out_dir: Path,
) -> InspectionReport:
    """Write deterministic `report.json`, `summary.csv`, and timestamped `run_meta.json`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.json"
    summary_path = out_dir / "summary.csv"
    meta_path = out_dir / "run_meta.json"

    counts = {v: 0 for v in ("PRESENT", "ABSENT", "UNCERTAIN", "NOT_VISIBLE_IN_CAD")}
    for r in results:
        counts[r.verdict] = counts.get(r.verdict, 0) + 1

    all_artifacts = {
        **artifacts,
        "report_json": report_path.name,
        "summary_csv": summary_path.name,
        "run_meta_json": meta_path.name,
    }

    report = InspectionReport(
        case_id=bundle.case_id,
        real_image=real_image_path.name,
        alignment=alignment,
        parts=results,
        summary=counts,
        artifacts=all_artifacts,
        config_snapshot=config.model_dump(),
    )
    report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    fieldnames = [
        "part_id",
        "name",
        "verdict",
        "score",
        "confidence",
        "S_edge",
        "S_struct",
        "S_content",
        "S_emb",
        "null_percentile",
        "null_z",
        "sibling_group",
        "sibling_z",
        "refine_offset_px",
        "refine_residual",
        "flags",
        "reason",
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(
                {
                    "part_id": r.part_id,
                    "name": r.name,
                    "verdict": r.verdict,
                    "score": f"{r.score:.4f}" if r.score is not None else "",
                    "confidence": f"{r.confidence:.4f}",
                    "S_edge": f"{r.sub_scores['S_edge']:.4f}" if "S_edge" in r.sub_scores else "",
                    "S_struct": f"{r.sub_scores['S_struct']:.4f}" if "S_struct" in r.sub_scores else "",
                    "S_content": f"{r.sub_scores['S_content']:.4f}" if "S_content" in r.sub_scores else "",
                    "S_emb": f"{r.sub_scores['S_emb']:.4f}" if "S_emb" in r.sub_scores else "",
                    "null_percentile": f"{r.null_percentile:.2f}" if r.null_percentile is not None else "",
                    "null_z": f"{r.null_z:.3f}" if r.null_z is not None else "",
                    "sibling_group": r.sibling_group or "",
                    "sibling_z": f"{r.sibling_z:.3f}" if r.sibling_z is not None else "",
                    "refine_offset_px": f"({r.refine_offset_px[0]:.1f}, {r.refine_offset_px[1]:.1f})",
                    "refine_residual": f"{r.refine_residual:.4f}" if r.refine_residual is not None else "",
                    "flags": ";".join(r.flags),
                    "reason": r.reason,
                }
            )

    import json

    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "opencv_version": cv2.__version__,
        "case_id": bundle.case_id,
        "real_image": str(real_image_path),
        "warnings": bundle.warnings,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return report
