"""Unit tests for verify.py, pipeline FAILED path, and sibling MAD (M4)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from cad_inspect.config import InspectConfig
from cad_inspect.mask_utils import analyze_part_masks
from cad_inspect.pipeline import run_case
from cad_inspect.preprocess import compute_cad_maps, compute_real_maps
from cad_inspect.refine import refine_parts
from cad_inspect.register import register_case
from cad_inspect.schemas import PartSpec
from cad_inspect.verify import verify_parts


def _make_multi_bolt_scene(
    remove_part_id: int | None = None,
    swap_part_id: int | None = None,
    remove_all_group: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[PartSpec], np.ndarray]:
    h, w = 320, 320
    cad = np.zeros((h, w, 3), dtype=np.uint8)
    id_map = np.zeros((h, w), dtype=np.uint16)

    # Parent box [30:290, 30:290]
    cv2.rectangle(cad, (30, 30), (290, 290), (130, 100, 40), -1)
    cv2.rectangle(cad, (30, 30), (290, 290), (190, 160, 90), 2)
    id_map[30:290, 30:290] = 1

    # 4 identical bolts (ids 2..5) + 1 tiny nut (id 6)
    bolt_centers = [(90, 90), (230, 90), (90, 230), (230, 230)]
    for idx, (cx, cy) in enumerate(bolt_centers, start=2):
        cv2.circle(cad, (cx, cy), 18, (40, 40, 40), -1)
        cv2.line(cad, (cx - 10, cy), (cx + 10, cy), (80, 80, 80), 3)
        cv2.circle(id_map, (cx, cy), 18, idx, -1)

    # TINY part (area ~ 49 px)
    cv2.rectangle(cad, (156, 156), (164, 164), (30, 30, 30), -1)
    id_map[156:164, 156:164] = 6

    cfg = InspectConfig(r_merge_ref_width=320, r_merge_px=6, anchor_min_visible=150, anchor_min_tiny=30)
    raw_parts = [
        PartSpec(part_id=1, name="box"),
        PartSpec(part_id=2, name="bolt_1"),
        PartSpec(part_id=3, name="bolt_2"),
        PartSpec(part_id=4, name="bolt_3"),
        PartSpec(part_id=5, name="bolt_4"),
        PartSpec(part_id=6, name="tiny_nut"),
    ]
    parts = analyze_part_masks(id_map, raw_parts, cfg)

    # Real photo: grey box + silver bolts
    real = np.full((h, w, 3), 180, dtype=np.uint8)
    cv2.rectangle(real, (30, 30), (290, 290), (115, 115, 115), -1)
    cv2.rectangle(real, (30, 30), (290, 290), (60, 60, 60), 2)
    for idx, (cx, cy) in enumerate(bolt_centers, start=2):
        if remove_all_group or idx == remove_part_id:
            continue
        if idx == swap_part_id:
            # Swapped fastener: distinct cross/square pattern with strong edges
            cv2.rectangle(real, (cx - 17, cy - 17), (cx + 17, cy + 17), (220, 220, 220), -1)
            cv2.rectangle(real, (cx - 17, cy - 17), (cx + 17, cy + 17), (30, 30, 30), 2)
            cv2.line(real, (cx, cy - 14), (cx, cy + 14), (40, 40, 40), 3)
        else:
            cv2.circle(real, (cx, cy), 18, (215, 215, 215), -1)
            cv2.circle(real, (cx, cy), 18, (40, 40, 40), 2)
            cv2.line(real, (cx - 10, cy), (cx + 10, cy), (50, 50, 50), 3)

    cv2.rectangle(real, (156, 156), (164, 164), (230, 230, 230), -1)
    cv2.rectangle(real, (156, 156), (164, 164), (40, 40, 40), 1)
    return cad, id_map, parts, real


def test_verify_present_absent_and_tiny_flag() -> None:
    cfg = InspectConfig(r_merge_ref_width=320, r_merge_px=6, anchor_min_visible=150, anchor_min_tiny=30)
    cad, id_map, parts, real = _make_multi_bolt_scene(remove_part_id=3)
    align, cad_maps, real_maps = register_case(cad, id_map, parts, real, cfg)
    warped, states = refine_parts(id_map, parts, align, real_maps, cfg)
    results = verify_parts(cad, real, parts, align, warped, states, cad_maps, real_maps, cfg)
    by_id = {r.part_id: r for r in results}

    assert by_id[2].verdict == "PRESENT"
    assert by_id[2].null_z is not None and by_id[2].null_z > cfg.null_z_present
    assert by_id[4].verdict == "PRESENT"
    assert by_id[5].verdict == "PRESENT"
    assert by_id[3].verdict == "ABSENT"
    assert "TINY" in by_id[6].flags


def test_sibling_mad_for_5_and_split_for_4_and_whole_group_missing() -> None:
    cfg = InspectConfig(r_merge_ref_width=320, r_merge_px=6, anchor_min_visible=150, anchor_min_tiny=30)

    # 1. Group of 5 (>= 5): 4 identical + 1 swapped outlier -> MAD outlier flagged POSSIBLE_SWAP
    h, w = 320, 320
    cad5 = np.zeros((h, w, 3), dtype=np.uint8)
    id5 = np.zeros((h, w), dtype=np.uint16)
    cv2.rectangle(cad5, (20, 20), (300, 300), (130, 100, 40), -1)
    id5[20:300, 20:300] = 1
    centers5 = [(70, 70), (250, 70), (70, 250), (250, 250), (160, 160)]
    for idx, (cx, cy) in enumerate(centers5, start=2):
        cv2.circle(cad5, (cx, cy), 16, (40, 40, 40), -1)
        cv2.line(cad5, (cx - 10, cy), (cx + 10, cy), (80, 80, 80), 3)
        cv2.circle(id5, (cx, cy), 16, idx, -1)
    parts5 = analyze_part_masks(
        id5,
        [PartSpec(part_id=1, name="box"), *[PartSpec(part_id=i, name=f"bolt_{i}") for i in range(2, 7)]],
        cfg,
    )
    real5 = np.full((h, w, 3), 180, dtype=np.uint8)
    cv2.rectangle(real5, (20, 20), (300, 300), (115, 115, 115), -1)
    cv2.rectangle(real5, (20, 20), (300, 300), (60, 60, 60), 2)
    for idx, (cx, cy) in enumerate(centers5, start=2):
        if idx == 4:
            # Distinct dark hollow square / rotated cross swap
            cv2.rectangle(real5, (cx - 14, cy - 14), (cx + 14, cy + 14), (60, 60, 60), -1)
            cv2.rectangle(real5, (cx - 8, cy - 8), (cx + 8, cy + 8), (200, 200, 200), 2)
        else:
            cv2.circle(real5, (cx, cy), 16, (215, 215, 215), -1)
            cv2.circle(real5, (cx, cy), 16, (40, 40, 40), 2)
            cv2.line(real5, (cx - 10, cy), (cx + 10, cy), (50, 50, 50), 3)

    from cad_inspect.preprocess import compute_cad_maps, compute_real_maps
    from cad_inspect.schemas import AlignmentResult, CandidateScore, ExclusionZone

    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    align5 = AlignmentResult(
        candidates=[CandidateScore(name="identity", chamfer_px=1.0, grad_ncc=0.9, h_plausible=True, selected=True, H=eye)],
        selected="identity",
        H=eye,
        status="OK",
        confidence=0.95,
        tiers_tried=["identity"],
        exclusion_zone=ExclusionZone(bottom_frac=0.0, y_min=320, y_max=320),
        band_frac=0.03,
    )
    cm5 = compute_cad_maps(cad5, id5, parts5, cfg)
    rm5 = compute_real_maps(real5, cfg)
    w5, st5 = refine_parts(id5, parts5, align5, rm5, cfg)
    res5 = verify_parts(cad5, real5, parts5, align5, w5, st5, cm5, rm5, cfg)
    by5 = {r.part_id: r for r in res5}
    assert by5[4].sibling_z is not None and abs(by5[4].sibling_z) > cfg.sibling_z_thresh
    assert by5[4].verdict in ("UNCERTAIN", "ABSENT")

    # 2. Group of 4 with 2-vs-2 split (2 intact bolts vs 2 faint inner-rim empty holes) -> SIBLING_SPLIT
    cad4, id4, parts4, real4 = _make_multi_bolt_scene()
    # Replace bolts 4 & 5 with smaller faint circles (empty holes)
    for cx, cy in [(90, 230), (230, 230)]:
        cv2.circle(real4, (cx, cy), 22, (115, 115, 115), -1)
        cv2.circle(real4, (cx, cy), 8, (80, 80, 80), 1)
    align4, cm4, rm4 = register_case(cad4, id4, parts4, real4, cfg)
    w4, st4 = refine_parts(id4, parts4, align4, rm4, cfg)
    res4 = verify_parts(cad4, real4, parts4, align4, w4, st4, cm4, rm4, cfg)
    by4 = {r.part_id: r for r in res4}
    assert by4[2].verdict == "PRESENT"
    assert by4[3].verdict == "PRESENT"
    assert "SIBLING_SPLIT" in by4[4].flags and by4[4].verdict != "PRESENT"
    assert "SIBLING_SPLIT" in by4[5].flags and by4[5].verdict != "PRESENT"

    # 3. Whole group missing -> Test A catches all 4 as ABSENT
    cad2, id_map2, parts2, real_all_gone = _make_multi_bolt_scene(remove_all_group=True)
    align2, cad_maps2, real_maps2 = register_case(cad2, id_map2, parts2, real_all_gone, cfg)
    warped2, states2 = refine_parts(id_map2, parts2, align2, real_maps2, cfg)
    res_gone = verify_parts(cad2, real_all_gone, parts2, align2, warped2, states2, cad_maps2, real_maps2, cfg)
    by_id_gone = {r.part_id: r for r in res_gone}
    for pid in (2, 3, 4, 5):
        assert by_id_gone[pid].verdict == "ABSENT"


def test_tiny_absent_strict_area_coherence_bar() -> None:
    cfg = InspectConfig(r_merge_ref_width=320, r_merge_px=6, anchor_min_visible=150, anchor_min_tiny=30)
    h, w = 240, 240
    cad = np.zeros((h, w, 3), dtype=np.uint8)
    id_map = np.zeros((h, w), dtype=np.uint16)
    cv2.rectangle(cad, (20, 20), (220, 220), (130, 100, 40), -1)
    id_map[20:220, 20:220] = 1
    # 36 px TINY part (< tiny_absent_min_anchor_area=60)
    id_map[100:106, 100:106] = 6
    parts = analyze_part_masks(id_map, [PartSpec(part_id=1, name="box"), PartSpec(part_id=6, name="tiny_36")], cfg)
    assert parts[1].visibility_class == "TINY"

    real = np.full((h, w, 3), 180, dtype=np.uint8)
    cv2.rectangle(real, (20, 20), (220, 220), (115, 115, 115), -1)
    cv2.rectangle(real, (20, 20), (220, 220), (60, 60, 60), 2)
    align, cm, rm = register_case(cad, id_map, parts, real, cfg)
    warped, st = refine_parts(id_map, parts, align, rm, cfg)
    res = verify_parts(cad, real, parts, align, warped, st, cm, rm, cfg)
    by_id = {r.part_id: r for r in res}
    assert by_id[6].verdict == "UNCERTAIN"
    assert "TINY" in by_id[6].flags


def test_sibling_group_under_3_skips_test_b_and_size_3_weak_group() -> None:
    cfg = InspectConfig(r_merge_ref_width=320, r_merge_px=6, anchor_min_visible=150, anchor_min_tiny=30)
    cad, id_map, parts, real = _make_multi_bolt_scene()

    # Keep only 2 bolts -> group size 2 -> Test B skipped (sibling_z is None)
    parts_2 = [p for p in parts if p.part_id in (1, 2, 3)]
    align, cad_maps, real_maps = register_case(cad, id_map, parts_2, real, cfg)
    warped, states = refine_parts(id_map, parts_2, align, real_maps, cfg)
    res2 = verify_parts(cad, real, parts_2, align, warped, states, cad_maps, real_maps, cfg)
    assert all(r.sibling_z is None for r in res2 if r.part_id in (2, 3))

    # Keep 3 bolts -> WEAK_GROUP flag, no POSSIBLE_SWAP override
    parts_3 = [p for p in parts if p.part_id in (1, 2, 3, 4)]
    align3, cad_maps3, real_maps3 = register_case(cad, id_map, parts_3, real, cfg)
    warped3, states3 = refine_parts(id_map, parts_3, align3, real_maps3, cfg)
    res3 = verify_parts(cad, real, parts_3, align3, warped3, states3, cad_maps3, real_maps3, cfg)
    for r in res3:
        if r.part_id in (2, 3, 4):
            assert "WEAK_GROUP" in r.flags
            assert "POSSIBLE_SWAP" not in r.flags


def test_pipeline_unrelated_image_caps_verdicts_and_exits_2(tmp_path: Path) -> None:
    case_dir = tmp_path / "case"
    out_dir = tmp_path / "out"
    case_dir.mkdir()
    cad, id_map, _, _ = _make_multi_bolt_scene()
    cv2.imwrite(str(case_dir / "FG_00.png"), cad)
    mask_rgb = np.zeros((*id_map.shape, 3), dtype=np.uint8)
    mask_rgb[:, :, 2] = id_map.astype(np.uint8)
    cv2.imwrite(str(case_dir / "Mask_00_00.bmp"), mask_rgb)
    payload = {
        "Mask_00_00.bmp": [
            {"NodeId": 0, "Name": "box", "StencilValue": 1},
            {"NodeId": 0, "Name": "bolt_1", "StencilValue": 2},
        ]
    }
    (case_dir / "0000.json").write_text(json.dumps(payload), encoding="utf-8")

    rng = np.random.default_rng(99)
    noise_real = rng.integers(0, 255, size=cad.shape, dtype=np.uint8)
    cv2.imwrite(str(case_dir / "BG_00.png"), noise_real)

    code = run_case(case_dir, out_dir, InspectConfig(), case_id="case")
    assert code == 2
    rep = json.loads((out_dir / "case" / "BG_00" / "report.json").read_text(encoding="utf-8"))
    assert rep["alignment"]["status"] == "FAILED"
    for p in rep["parts"]:
        assert p["verdict"] == "UNCERTAIN"


def test_area_bucket_stratification_and_content_mismatch() -> None:
    from cad_inspect.verify import _area_bucket_thresholds

    cfg = InspectConfig(r_merge_ref_width=320, r_merge_px=6, anchor_min_visible=150, anchor_min_tiny=30)
    bkt_s, z_s, e_s = _area_bucket_thresholds(400, 1000, 1000, cfg)
    bkt_m, z_m, e_m = _area_bucket_thresholds(5000, 1000, 1000, cfg)
    bkt_l, z_l, e_l = _area_bucket_thresholds(30000, 1000, 1000, cfg)
    assert (bkt_s, z_s, e_s) == ("small", cfg.null_z_present_small, cfg.min_edge_abs_small)
    assert (bkt_m, z_m, e_m) == ("medium", cfg.null_z_present_medium, cfg.min_edge_abs_medium)
    assert (bkt_l, z_l, e_l) == ("large", cfg.null_z_present_large, cfg.min_edge_abs_large)

    # Strong rotated mismatch inside CAD bbox (different orientation -> low S_content -> CONTENT_MISMATCH)
    cad, id_map, parts, real = _make_multi_bolt_scene()
    # Paint diagonal bar on real bolt 4 that breaks rotational/content HOG vs CAD circle-on-bg
    cv2.circle(real, (90, 230), 22, (120, 120, 120), -1)
    cv2.line(real, (74, 214), (106, 246), (255, 255, 255), 5)
    align, cm, rm = register_case(cad, id_map, parts, real, cfg)
    warped, st = refine_parts(id_map, parts, align, rm, cfg)
    res = verify_parts(cad, real, parts, align, warped, st, cm, rm, cfg)
    by_id = {r.part_id: r for r in res}
    assert by_id[2].verdict == "PRESENT"
    assert "S_content" in by_id[2].sub_scores
    assert by_id[4].verdict in ("UNCERTAIN", "ABSENT")


def test_use_dino_flag_mocked_outlier_and_onesided_check(monkeypatch) -> None:
    import cad_inspect.verify as vmod

    cfg = InspectConfig(
        r_merge_ref_width=320,
        r_merge_px=6,
        anchor_min_visible=150,
        anchor_min_tiny=30,
        use_dino=True,
    )
    cad, id_map, parts, real = _make_multi_bolt_scene()
    align, cm, rm = register_case(cad, id_map, parts, real, cfg)
    warped, st = refine_parts(id_map, parts, align, rm, cfg)

    # Return orthogonal DINO embedding ONLY for real bolt 4 (cx~90, cy~230); others share unit[0]
    def _fake_dino(img, bbox, _cfg):
        bx, by, bw, bh = bbox
        cx, cy = bx + bw / 2.0, by + bh / 2.0
        vec = np.zeros(8, dtype=np.float64)
        if img is real and abs(cx - 90.0) < 30.0 and abs(cy - 230.0) < 30.0:
            vec[1] = 1.0
        else:
            vec[0] = 1.0
        return vec

    monkeypatch.setattr(vmod, "_dino_embedding", _fake_dino)
    res = vmod.verify_parts(cad, real, parts, align, warped, st, cm, rm, cfg)
    by_id = {r.part_id: r for r in res}
    assert by_id[2].sub_scores.get("S_emb") == 1.0
    assert by_id[2].verdict == "PRESENT"
    assert by_id[4].sub_scores.get("S_emb") == 0.5
    assert "DINO_OUTLIER" in by_id[4].flags
    assert by_id[4].verdict in ("UNCERTAIN", "ABSENT")
