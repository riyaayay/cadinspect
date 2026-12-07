"""Determinism tests: repeated runs produce byte-identical report JSON and PNGs (M5)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from cad_inspect.config import InspectConfig
from cad_inspect.pipeline import run_case


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_determinism_identical_json_and_png_hashes(tmp_path: Path) -> None:
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    h, w = 200, 200
    cad = np.zeros((h, w, 3), dtype=np.uint8)
    id_map = np.zeros((h, w), dtype=np.uint16)
    cv2.rectangle(cad, (30, 30), (170, 170), (130, 100, 40), -1)
    cv2.circle(cad, (100, 100), 16, (40, 40, 40), -1)
    id_map[30:170, 30:170] = 1
    cv2.circle(id_map, (100, 100), 16, 2, -1)

    cv2.imwrite(str(case_dir / "FG_00.png"), cad)
    mask = np.zeros((h, w, 3), dtype=np.uint8)
    mask[:, :, 2] = id_map.astype(np.uint8)
    cv2.imwrite(str(case_dir / "Mask_00_00.bmp"), mask)
    payload = {
        "Mask_00_00.bmp": [
            {"NodeId": 0, "Name": "box", "StencilValue": 1},
            {"NodeId": 0, "Name": "bolt_1", "StencilValue": 2},
        ]
    }
    (case_dir / "0000.json").write_text(json.dumps(payload), encoding="utf-8")

    real = np.full((h, w, 3), 180, dtype=np.uint8)
    cv2.rectangle(real, (31, 30), (171, 170), (115, 115, 115), -1)
    cv2.circle(real, (101, 100), 16, (215, 215, 215), -1)
    cv2.imwrite(str(case_dir / "BG_00.png"), real)

    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    cfg = InspectConfig()

    assert run_case(case_dir, out1, cfg, case_id="det") == 0
    assert run_case(case_dir, out2, cfg, case_id="det") == 0

    rel_files = [
        "BG_00/report.json",
        "BG_00/summary.csv",
        "BG_00/real_overlay.png",
        "BG_00/cad_overlay.png",
        "BG_00/side_by_side.png",
        "BG_00/debug/alignment.png",
        "part_audit.csv",
    ]
    for rf in rel_files:
        p1 = out1 / "det" / rf
        p2 = out2 / "det" / rf
        assert p1.is_file() and p2.is_file()
        assert _sha256(p1) == _sha256(p2), f"Mismatch in {rf}"

    # Timestamps belong strictly in run_meta.json, never in report.json
    rep_text = (out1 / "det" / "BG_00" / "report.json").read_text(encoding="utf-8")
    meta_data = json.loads((out1 / "det" / "BG_00" / "run_meta.json").read_text(encoding="utf-8"))
    assert "timestamp_utc" in meta_data
    assert "timestamp_utc" not in rep_text
