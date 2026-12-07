"""Unit tests for refine.py and alignment debug panel (M3)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from cad_inspect.config import InspectConfig
from cad_inspect.mask_utils import analyze_part_masks
from cad_inspect.preprocess import compute_real_maps
from cad_inspect.refine import refine_parts
from cad_inspect.report import render_alignment_debug_panel
from cad_inspect.register import register_case
from cad_inspect.schemas import AlignmentResult, CandidateScore, ExclusionZone, PartSpec


def test_refine_recovers_local_parallax_offset() -> None:
    cfg = InspectConfig(r_merge_ref_width=256, r_merge_px=4, anchor_min_visible=100, anchor_min_tiny=20)
    h, w = 256, 256
    id_map = np.zeros((h, w), dtype=np.uint16)
    id_map[30:220, 30:220] = 1
    cv2.circle(id_map, (120, 110), 16, 2, -1)

    parts = analyze_part_masks(
        id_map,
        [PartSpec(part_id=1, name="box"), PartSpec(part_id=2, name="bolt_1")],
        cfg,
    )

    # Real image: box stays at identity, bolt_1 has +7 px x, -5 px y parallax shift
    real_bgr = np.full((h, w, 3), 150, dtype=np.uint8)
    cv2.rectangle(real_bgr, (30, 30), (220, 220), (110, 110, 110), -1)
    cv2.rectangle(real_bgr, (30, 30), (220, 220), (60, 60, 60), 2)
    cv2.circle(real_bgr, (127, 105), 16, (220, 220, 220), -1)
    cv2.circle(real_bgr, (127, 105), 16, (40, 40, 40), 2)

    real_maps = compute_real_maps(real_bgr, cfg)
    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    align = AlignmentResult(
        candidates=[CandidateScore(name="identity", chamfer_px=1.5, grad_ncc=0.6, h_plausible=True, selected=True, H=eye)],
        selected="identity",
        H=eye,
        status="OK",
        confidence=0.9,
        tiers_tried=["identity"],
        exclusion_zone=ExclusionZone(bottom_frac=0.18, y_min=186, y_max=220),
        band_frac=0.03,
    )

    warped_id, states = refine_parts(id_map, parts, align, real_maps, cfg)
    assert set(np.unique(warped_id).tolist()) == {0, 1, 2}
    st_bolt = states[2]
    assert st_bolt.anchor_used is True
    assert abs(st_bolt.refine_offset_px[0] - 7.0) <= 2.0
    assert abs(st_bolt.refine_offset_px[1] - (-5.0)) <= 2.0


def test_refine_uses_anchor_not_fragmented_bbox() -> None:
    cfg = InspectConfig(r_merge_ref_width=256, r_merge_px=6, anchor_min_visible=100, anchor_min_tiny=20)
    h, w = 256, 256
    id_map = np.zeros((h, w), dtype=np.uint16)
    # Dense cluster at (80, 80) + 1 tiny speckle pixel far away at (220, 220)
    id_map[72:88, 72:88] = 5  # 256 px
    id_map[220:222, 220:222] = 5  # 4 px outlier

    parts = analyze_part_masks(id_map, [PartSpec(part_id=5, name="nut_frag")], cfg)
    assert parts[0].visibility_class == "VISIBLE"

    real_bgr = np.full((h, w, 3), 120, dtype=np.uint8)
    cv2.rectangle(real_bgr, (76, 74), (92, 90), (220, 220, 220), -1)  # shifted (+4, +2)
    real_maps = compute_real_maps(real_bgr, cfg)
    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    align = AlignmentResult(
        candidates=[CandidateScore(name="identity", chamfer_px=1.0, grad_ncc=0.7, h_plausible=True, selected=True, H=eye)],
        selected="identity",
        H=eye,
        status="OK",
        confidence=0.9,
        tiers_tried=["identity"],
        exclusion_zone=ExclusionZone(bottom_frac=0.18, y_min=210, y_max=256),
        band_frac=0.03,
    )

    _, states = refine_parts(id_map, parts, align, real_maps, cfg)
    st = states[5]
    # refined_anchor_bbox must stay localized around (76, 74, 16, 16), NOT (72..222)
    assert st.refined_anchor_bbox is not None
    assert st.refined_anchor_bbox[2] < 40 and st.refined_anchor_bbox[3] < 40


def test_alignment_debug_panel_rendered(tmp_path: Path) -> None:
    cfg = InspectConfig()
    cad = np.zeros((160, 160, 3), dtype=np.uint8)
    id_map = np.zeros((160, 160), dtype=np.uint16)
    cv2.rectangle(cad, (30, 30), (130, 130), (130, 100, 40), -1)
    id_map[30:130, 30:130] = 1
    parts = analyze_part_masks(id_map, [PartSpec(part_id=1, name="box")], cfg)
    real = np.full((160, 160, 3), 180, dtype=np.uint8)
    cv2.rectangle(real, (32, 32), (132, 132), (110, 110, 110), -1)

    align, cad_maps, real_maps = register_case(cad, id_map, parts, real, cfg)
    _, states = refine_parts(id_map, parts, align, real_maps, cfg)
    out_png = tmp_path / "debug" / "alignment.png"
    render_alignment_debug_panel(cad, real, cad_maps, align, states, out_png)
    assert out_png.is_file()
    assert out_png.stat().st_size > 1000
