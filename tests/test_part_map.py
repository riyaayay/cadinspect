"""Unit tests for part_map.py (M1)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cad_inspect.config import InspectConfig
from cad_inspect.part_map import assign_sibling_groups, load_part_map, normalize_part_name
from cad_inspect.schemas import PartSpec


def test_part_map_int_keys_and_wrong_top_key(tmp_path: Path) -> None:
    payload = {
        "0000_00.bmp": [
            {"NodeId": 0, "Name": "M10_nuts_1", "StencilValue": 1},
            {"NodeId": 0, "Name": "M10_nuts_2", "StencilValue": 2},
        ]
    }
    p = tmp_path / "0000.json"
    p.write_text(json.dumps(payload), encoding="utf-8")

    parts, palette, warnings = load_part_map(p, expected_mask_name="Mask_00_00.bmp")
    assert len(parts) == 2
    assert parts[0].part_id == 1
    assert palette == {}
    assert any("does not match" in w for w in warnings)


def test_part_map_bom_and_crlf(tmp_path: Path) -> None:
    text = (
        '{\r\n  "Mask_00_00.bmp": [\r\n'
        '    {"NodeId": 0, "Name": "bolt_1", "StencilValue": 3}\r\n'
        "  ]\r\n}\r\n"
    )
    p = tmp_path / "bom.json"
    p.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))

    parts, _, warnings = load_part_map(p, expected_mask_name="Mask_00_00.bmp")
    assert len(parts) == 1
    assert parts[0].part_id == 3
    assert warnings == []


def test_part_map_hex_and_rgb_keys(tmp_path: Path) -> None:
    payload = {
        "#FF0000": {"Name": "washer_1", "StencilValue": 10},
        "[0, 255, 128]": {"Name": "nut_1", "StencilValue": 11},
        "12": "plate",
    }
    p = tmp_path / "palette.json"
    p.write_text(json.dumps(payload), encoding="utf-8")

    parts, palette, _ = load_part_map(p)
    assert [pt.part_id for pt in parts] == [10, 11, 12]
    assert palette[(255, 0, 0)] == 10
    assert palette[(0, 255, 128)] == 11


def test_part_map_duplicate_ids_rejected(tmp_path: Path) -> None:
    payload = {
        "Mask_00_00.bmp": [
            {"NodeId": 0, "Name": "a", "StencilValue": 7},
            {"NodeId": 0, "Name": "b", "StencilValue": 7},
        ]
    }
    p = tmp_path / "dup.json"
    p.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate"):
        load_part_map(p)


def test_normalize_and_sibling_groups() -> None:
    assert normalize_part_name("M10_nuts_5") == "m10nuts"
    assert normalize_part_name("Bolts_M8_4") == "boltsm8"
    assert normalize_part_name("Bolts_M10_5") == "boltsm10"
    assert normalize_part_name("hex nut style 1 gradeab_iso-7_BRep_1.019") == "hexnutstyle1gradeabiso7brep"
    assert normalize_part_name("Large_washer-2") == "largewasher"

    cfg = InspectConfig()
    parts = [
        PartSpec(part_id=1, name="hex nut style 1 gradeab_iso-7_BRep_1.019", anchor_area=20258),
        PartSpec(part_id=2, name="hex nut style 1 gradeab_iso-7_BRep_1.020", anchor_area=24811),
        PartSpec(part_id=3, name="hex nut style 1 gradeab_iso-7_BRep_1.003", anchor_area=3107),
    ]
    grouped = assign_sibling_groups(parts, cfg)
    assert grouped[0].sibling_group == grouped[1].sibling_group
    assert grouped[2].sibling_group != grouped[0].sibling_group
