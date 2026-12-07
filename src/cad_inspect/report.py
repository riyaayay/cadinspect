"""Report generation: overlays, side-by-side, debug/alignment.png, JSON, CSV (S5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cad_inspect.refine import RefinedPartState
from cad_inspect.schemas import AlignmentResult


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

    # Panel 1: CAD scoring region + bottom exclusion zone + coherent CAD edges
    p1 = cad_bgr.copy()
    scoring_mask = cad_maps["scoring_mask"] > 0
    cad_edges = cad_maps["cad_edges"] > 0
    tint = np.zeros_like(p1)
    tint[scoring_mask] = (0, 180, 0)
    p1 = cv2.addWeighted(p1, 0.75, tint, 0.25, 0)
    y_excl = alignment.exclusion_zone.y_min
    cv2.line(p1, (0, y_excl), (w - 1, y_excl), (0, 0, 255), max(2, w // 500))
    p1[cad_edges] = (0, 255, 255)

    # Panel 2: Real image with warped CAD edges + refined anchor boxes
    p2 = real_bgr.copy()
    warped_edges = cv2.warpPerspective(cad_maps["cad_edges"], H, (w, h), flags=cv2.INTER_NEAREST) > 0
    p2[warped_edges] = (0, 255, 255)
    if refined_states:
        for st in refined_states.values():
            if not st.anchor_used or st.refined_anchor_bbox is None:
                continue
            rx, ry, rw, rh = st.refined_anchor_bbox
            cv2.rectangle(p2, (rx, ry), (rx + rw, ry + rh), (255, 180, 0), max(2, w // 800))

    # Downsample display panels cleanly for fast deterministic PNG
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

    fig.savefig(out_path, bbox_inches="tight", dpi=120)
    plt.close(fig)
