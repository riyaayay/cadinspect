"""Unit tests for loader.py (M1): discovery modes, overrides, warnings, errors."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from cad_inspect.config import InspectConfig
from cad_inspect.loader import load_case_bundle, write_part_audit_csv


def _make_case(
    root: Path,
    cad_name: str,
    mask_name: str,
    json_name: str,
    real_names: list[str],
    size_wh: tuple[int, int] = (64, 64),
    alpha_drop_pixels: int = 0,
) -> None:
    w, h = size_wh
    cad = np.zeros((h, w, 4), dtype=np.uint8)
    cad[:, :, 3] = 255
    cv2.imwrite(str(root / cad_name), cad)

    mask = np.zeros((h, w, 3), dtype=np.uint8)
    mask[10:30, 10:30, 2] = 1
    cv2.imwrite(str(root / mask_name), mask)

    payload = {mask_name: [{"NodeId": 0, "Name": "box", "StencilValue": 1}]}
    (root / json_name).write_text(json.dumps(payload), encoding="utf-8")

    for rname in real_names:
        real = np.zeros((h, w, 4), dtype=np.uint8)
        real[:, :, 3] = 255
        if alpha_drop_pixels > 0:
            real[0, :alpha_drop_pixels, 3] = 128
        cv2.imwrite(str(root / rname), real)


def test_loader_drive_and_alpha_warning(tmp_path: Path) -> None:
    _make_case(
        tmp_path,
        cad_name="FG_00.png",
        mask_name="Mask_00_00.bmp",
        json_name="0000.json",
        real_names=["BG_00.png", "BG_00_TestImage2.png"],
        alpha_drop_pixels=5,
    )
    bundle, cad_bgr, id_map, _ = load_case_bundle(tmp_path, InspectConfig())
    assert bundle.naming_scheme == "drive"
    assert cad_bgr.shape == (64, 64, 3)
    assert id_map.shape == (64, 64)
    assert len(bundle.real_paths) == 2
    assert any("alpha < 255" in w for w in bundle.warnings)

    audit_csv = tmp_path / "part_audit.csv"
    write_part_audit_csv(bundle, audit_csv)
    assert audit_csv.is_file()
    assert "visibility_class" in audit_csv.read_text(encoding="utf-8")


def test_loader_generic_and_explicit_override(tmp_path: Path) -> None:
    _make_case(
        tmp_path,
        cad_name="scene_CAD.png",
        mask_name="scene_Mask.bmp",
        json_name="parts.json",
        real_names=["scene_Real.png"],
    )
    bundle, _, _, _ = load_case_bundle(tmp_path, InspectConfig())
    assert bundle.naming_scheme == "generic"

    alt_real = tmp_path / "custom_photo.png"
    cv2.imwrite(str(alt_real), np.zeros((64, 64, 3), dtype=np.uint8))
    bundle2, _, _, _ = load_case_bundle(
        tmp_path,
        InspectConfig(),
        real_paths=[alt_real],
    )
    assert bundle2.naming_scheme == "explicit"
    assert bundle2.real_paths == [str(alt_real)]


def test_loader_missing_real_ambiguous_mask_and_size_mismatch(tmp_path: Path) -> None:
    # Missing real image
    d1 = tmp_path / "no_real"
    d1.mkdir()
    _make_case(d1, "FG_00.png", "Mask_00_00.bmp", "0000.json", real_names=[])
    with pytest.raises(FileNotFoundError, match="No real images"):
        load_case_bundle(d1, InspectConfig())

    # Ambiguous masks in generic mode
    d2 = tmp_path / "ambig_mask"
    d2.mkdir()
    _make_case(d2, "a_CAD.png", "a_Mask.bmp", "p.json", real_names=["a_Real.png"])
    cv2.imwrite(str(d2 / "b_Mask.bmp"), np.zeros((64, 64, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="Ambiguous mask"):
        load_case_bundle(d2, InspectConfig())

    # CAD / mask size mismatch
    d3 = tmp_path / "size_mismatch"
    d3.mkdir()
    _make_case(d3, "FG_00.png", "Mask_00_00.bmp", "0000.json", real_names=["BG_00.png"], size_wh=(64, 64))
    cv2.imwrite(str(d3 / "Mask_00_00.bmp"), np.zeros((32, 32, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="does not match mask size"):
        load_case_bundle(d3, InspectConfig())
