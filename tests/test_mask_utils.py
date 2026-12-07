"""Unit tests for mask_utils.py (M1): decoding, BGR pitfall, and safe warping."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from cad_inspect.config import InspectConfig
from cad_inspect.mask_utils import decode_id_mask, warp_id_mask
from cad_inspect.schemas import PartSpec


def test_decode_r_only_rgb_and_bgr_pitfall(tmp_path: Path) -> None:
    # Create RGB image where R=42, G=0, B=0 using Pillow (RGB order)
    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    rgb[5:15, 5:15, 0] = 42  # R channel in RGB
    p = tmp_path / "r_only.bmp"
    Image.fromarray(rgb, mode="RGB").save(p)

    # Confirm raw OpenCV channel 0 is B (=0) and channel 2 is R (=42)
    raw_cv = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    assert int(raw_cv[10, 10, 0]) == 0
    assert int(raw_cv[10, 10, 2]) == 42

    id_map, enc, warnings = decode_id_mask(p)
    assert enc == "rgb_r_channel_only"
    assert warnings == []
    assert int(id_map[10, 10]) == 42
    assert int(id_map[0, 0]) == 0


def test_decode_grayscale_and_16bit(tmp_path: Path) -> None:
    gray = np.zeros((24, 24), dtype=np.uint8)
    gray[4:8, 4:8] = 9
    p8 = tmp_path / "gray8.png"
    cv2.imwrite(str(p8), gray)
    id8, enc8, _ = decode_id_mask(p8)
    assert enc8 == "grayscale_uint8"
    assert id8.dtype == np.uint16
    assert int(id8[5, 5]) == 9

    gray16 = np.zeros((24, 24), dtype=np.uint16)
    gray16[4:8, 4:8] = 300
    p16 = tmp_path / "gray16.png"
    cv2.imwrite(str(p16), gray16)
    id16, enc16, _ = decode_id_mask(p16)
    assert enc16 == "grayscale_uint16"
    assert int(id16[5, 5]) == 300


def test_decode_palette_rgb(tmp_path: Path) -> None:
    rgb = np.zeros((20, 20, 3), dtype=np.uint8)
    rgb[2:8, 2:8] = (255, 0, 128)
    rgb[10:15, 10:15] = (10, 200, 30)
    p = tmp_path / "pal.png"
    Image.fromarray(rgb, mode="RGB").save(p)

    palette = {(255, 0, 128): 5, (10, 200, 30): 12}
    id_map, enc, warnings = decode_id_mask(p, palette_map=palette)
    assert enc == "rgb_palette"
    assert warnings == []
    assert set(np.unique(id_map).tolist()) == {0, 5, 12}


def test_nearest_warp_creates_no_new_ids_bilinear_fails() -> None:
    id_map = np.zeros((64, 64), dtype=np.uint16)
    id_map[16:48, 16:48] = 10
    H = np.array([[1.0, 0.05, 1.3], [-0.03, 1.0, 0.7], [0.0, 0.0, 1.0]], dtype=np.float64)
    parts = [PartSpec(part_id=10, name="box", visibility_class="VISIBLE", pixel_area=1024)]

    warped_nearest = warp_id_mask(id_map, H, (64, 64), parts, InspectConfig())
    assert set(np.unique(warped_nearest).tolist()).issubset({0, 10})

    # Control: bilinear interpolation fabricates intermediate IDs (1..9)
    warped_linear = cv2.warpPerspective(id_map, H, (64, 64), flags=cv2.INTER_LINEAR)
    assert not set(np.unique(warped_linear).tolist()).issubset({0, 10})


def test_tiny_part_survives_contour_warp() -> None:
    id_map = np.zeros((100, 100), dtype=np.uint16)
    # 5x7 = 35 px tiny part (TINY class: >= 30, < 150)
    id_map[40:47, 50:55] = 28
    # Scale down by 0.5x + subpixel shift; contour path ensures it survives cleanly
    H = np.array([[0.5, 0.0, 10.3], [0.0, 0.5, 12.4], [0.0, 0.0, 1.0]], dtype=np.float64)
    parts = [PartSpec(part_id=28, name="tiny_nut", visibility_class="TINY", pixel_area=35)]

    warped = warp_id_mask(id_map, H, (100, 100), parts, InspectConfig())
    assert int(np.count_nonzero(warped == 28)) > 0
