"""Synthetic ablation & LOCO protocol unit tests (M8 C6)."""

from __future__ import annotations

import cv2
import numpy as np

from cad_inspect.config import InspectConfig
from cad_inspect.mask_utils import analyze_part_masks
from cad_inspect.refine import refine_parts
from cad_inspect.register import register_case
from cad_inspect.schemas import PartSpec
from cad_inspect.verify import verify_parts


def _make_clean_panel():
    h, w = 280, 280
    cad = np.zeros((h, w, 3), dtype=np.uint8)
    id_map = np.zeros((h, w), dtype=np.uint16)
    cv2.rectangle(cad, (25, 25), (255, 255), (130, 100, 40), -1)
    cv2.rectangle(cad, (25, 25), (255, 255), (190, 160, 90), 2)
    id_map[25:255, 25:255] = 1
    centers = [(80, 80), (200, 80), (80, 200), (200, 200)]
    for pid, (cx, cy) in enumerate(centers, start=2):
        cv2.circle(cad, (cx, cy), 16, (40, 40, 40), -1)
        cv2.line(cad, (cx - 10, cy), (cx + 10, cy), (80, 80, 80), 3)
        cv2.circle(id_map, (cx, cy), 16, pid, -1)

    cfg = InspectConfig(r_merge_ref_width=280, r_merge_px=6, anchor_min_visible=120, anchor_min_tiny=25)
    parts = analyze_part_masks(
        id_map,
        [PartSpec(part_id=1, name="box"), *[PartSpec(part_id=i, name=f"bolt_{i}") for i in range(2, 6)]],
        cfg,
    )
    real = np.full((h, w, 3), 185, dtype=np.uint8)
    cv2.rectangle(real, (25, 25), (255, 255), (115, 115, 115), -1)
    cv2.rectangle(real, (25, 25), (255, 255), (60, 60, 60), 2)
    for cx, cy in centers:
        cv2.circle(real, (cx, cy), 16, (215, 215, 215), -1)
        cv2.circle(real, (cx, cy), 16, (40, 40, 40), 2)
        cv2.line(real, (cx - 10, cy), (cx + 10, cy), (50, 50, 50), 3)
    return cad, id_map, parts, real, cfg, centers


def test_synthetic_ablations_paint_swap_blur() -> None:
    cad, id_map, parts, real_clean, cfg, centers = _make_clean_panel()

    def _eval(img: np.ndarray) -> dict[int, str]:
        al, cm, rm = register_case(cad, id_map, parts, img, cfg)
        wa, st = refine_parts(id_map, parts, al, rm, cfg)
        res = verify_parts(cad, img, parts, al, wa, st, cm, rm, cfg)
        return {r.part_id: r.verdict for r in res}

    base = _eval(real_clean)
    assert all(base[i] == "PRESENT" for i in (1, 2, 3, 4, 5))

    # Paint-over on bolt 3 -> ABSENT, 0 false absent among others
    img_paint = real_clean.copy()
    cv2.circle(img_paint, centers[1], 22, (115, 115, 115), -1)
    v_paint = _eval(img_paint)
    assert v_paint[3] in ("ABSENT", "UNCERTAIN")
    assert all(v_paint[i] != "ABSENT" for i in (1, 2, 4, 5))

    # Sibling swap on bolt 4 -> non-PRESENT, 0 false absent among others
    img_swap = real_clean.copy()
    cx, cy = centers[2]
    cv2.circle(img_swap, (cx, cy), 22, (115, 115, 115), -1)
    cv2.rectangle(img_swap, (cx - 8, cy - 8), (cx + 8, cy + 8), (70, 70, 70), 2)
    v_swap = _eval(img_swap)
    assert v_swap[4] in ("ABSENT", "UNCERTAIN")
    assert all(v_swap[i] != "ABSENT" for i in (1, 2, 3, 5))

    # Local blur on bolt 5 -> non-PRESENT, 0 false absent among others
    img_blur = real_clean.copy()
    bx, by = centers[3]
    img_blur[by - 22 : by + 22, bx - 22 : bx + 22] = cv2.GaussianBlur(
        img_blur[by - 22 : by + 22, bx - 22 : bx + 22], (0, 0), sigmaX=9.0
    )
    v_blur = _eval(img_blur)
    assert v_blur[5] in ("ABSENT", "UNCERTAIN")
    assert all(v_blur[i] != "ABSENT" for i in (1, 2, 3, 4))
