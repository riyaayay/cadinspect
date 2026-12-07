"""M0 smoke tests for schemas, config, CLI parser, and dataset audit."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from cad_inspect.cli import build_parser
from cad_inspect.config import InspectConfig
from cad_inspect.schemas import (
    AlignmentResult,
    CandidateScore,
    CaseBundle,
    ExclusionZone,
    InspectionReport,
    PartInspectionResult,
    PartSpec,
)
from scripts.audit_dataset import audit_case


def test_config_defaults_present() -> None:
    cfg = InspectConfig()
    assert cfg.seed == 42
    assert cfg.r_merge_px == 8
    assert cfg.coherence_min == 0.6
    assert cfg.anchor_min_visible == 150
    assert cfg.anchor_min_tiny == 30
    assert cfg.exclude_bottom_frac == 0.18
    assert cfg.band_frac == 0.03
    assert cfg.null_decoy_count >= 200
    assert cfg.sibling_z_thresh == 3.5
    assert cfg.use_loftr is False
    assert cfg.use_dino is False


def test_schemas_roundtrip() -> None:
    part = PartSpec(part_id=1, name="bolt_1", pixel_area=200, largest_cc_area=180, n_components=2, coherence=0.9, visibility_class="VISIBLE")
    bundle = CaseBundle(
        case_id="root",
        cad_path="FG_00.png",
        mask_path="Mask_00_00.bmp",
        json_path="0000.json",
        real_paths=["BG_00.png"],
        image_size=(640, 480),
        naming_scheme="drive",
        parts=[part],
    )
    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    cand = CandidateScore(name="identity", chamfer_px=1.2, grad_ncc=0.5, h_plausible=True, selected=True, H=eye)
    align = AlignmentResult(
        candidates=[cand],
        selected="identity",
        H=eye,
        status="OK",
        confidence=0.9,
        tiers_tried=["identity"],
        exclusion_zone=ExclusionZone(bottom_frac=0.18, y_min=394, y_max=480),
        band_frac=0.03,
    )
    pir = PartInspectionResult(part_id=1, name="bolt_1", verdict="PRESENT", score=0.8, confidence=0.9)
    report = InspectionReport(
        case_id=bundle.case_id,
        real_image="BG_00.png",
        alignment=align,
        parts=[pir],
        summary={"PRESENT": 1, "ABSENT": 0, "UNCERTAIN": 0, "NOT_VISIBLE_IN_CAD": 0},
        artifacts={"report_json": "report.json"},
        config_snapshot=InspectConfig().model_dump(),
    )
    restored = InspectionReport.model_validate_json(report.model_dump_json())
    assert restored.case_id == "root"
    assert restored.parts[0].verdict == "PRESENT"


def test_duplicate_part_id_rejected() -> None:
    p1 = PartSpec(part_id=5, name="a")
    p2 = PartSpec(part_id=5, name="b")
    with pytest.raises(ValueError, match="Duplicate part_id"):
        CaseBundle(
            case_id="c",
            cad_path="cad.png",
            mask_path="mask.bmp",
            json_path="p.json",
            real_paths=["r.png"],
            image_size=(100, 100),
            naming_scheme="drive",
            parts=[p1, p2],
        )


def test_cli_parser_flags() -> None:
    parser = build_parser()
    args = parser.parse_args(["run-all", "--data", "AI_sample_CAD", "--out", "outputs", "--speckle-policy", "uncertain"])
    assert args.command == "run-all"
    assert args.speckle_policy == "uncertain"


def test_audit_synthetic_case(tmp_path: Path) -> None:
    cad = np.zeros((64, 64, 4), dtype=np.uint8)
    cad[:, :, 3] = 255
    cad[10, 10, 3] = 200
    cv2.imwrite(str(tmp_path / "FG_00.png"), cad)
    cv2.imwrite(str(tmp_path / "BG_00.png"), cad)

    # 24-bit BGR with StencilValue in R channel (BGR index 2)
    mask = np.zeros((64, 64, 3), dtype=np.uint8)
    mask[10:30, 10:30, 2] = 1
    mask[40:42, 40:42, 2] = 2
    mask[45:47, 45:47, 2] = 2
    cv2.imwrite(str(tmp_path / "Mask_00_00.bmp"), mask)

    payload = {
        "0000_00.bmp": [
            {"NodeId": 0, "Name": "part_a", "StencilValue": 1},
            {"NodeId": 0, "Name": "part_b", "StencilValue": 2},
            {"NodeId": 0, "Name": "part_c", "StencilValue": 3},
        ]
    }
    (tmp_path / "0000.json").write_text(json.dumps(payload), encoding="utf-8-sig")

    res = audit_case(tmp_path, "synthetic")
    assert res["mask"]["encoding"] == "rgb_r_channel_only"
    assert res["json_top_key_matches_mask"] is False
    assert res["n_parts_in_json"] == 3
    assert res["n_visible_parts"] == 2
    assert res["n_absent_parts"] == 1
    assert any(p["alpha_lt_255"] == 1 for p in res["pngs"])
