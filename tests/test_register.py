"""Unit tests for preprocess.py and register.py (M2)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from cad_inspect.config import InspectConfig
from cad_inspect.preprocess import compute_cad_maps
from cad_inspect.register import _trimmed_chamfer, h_plausible, register_case
from cad_inspect.schemas import PartSpec


def _make_synthetic_scene(
    shift_xy: tuple[float, float] = (12.0, -8.0),
    rot_deg: float = 2.0,
    scale: float = 1.03,
) -> tuple[np.ndarray, np.ndarray, list[PartSpec], np.ndarray, np.ndarray]:
    w, h = 256, 256
    cad = np.zeros((h, w, 3), dtype=np.uint8)
    id_map = np.zeros((h, w), dtype=np.uint16)

    # Teal CAD box + dark bolt
    cv2.rectangle(cad, (50, 40), (200, 190), (130, 100, 40), -1)
    cv2.rectangle(cad, (50, 40), (200, 190), (180, 140, 70), 2)
    cv2.circle(cad, (95, 85), 14, (45, 45, 45), -1)
    cv2.circle(cad, (155, 85), 14, (45, 45, 45), -1)
    cv2.rectangle(cad, (85, 130), (165, 165), (90, 60, 140), -1)

    id_map[40:191, 50:201] = 1
    cv2.circle(id_map, (95, 85), 14, 2, -1)
    cv2.circle(id_map, (155, 85), 14, 3, -1)
    id_map[130:166, 85:166] = 4

    parts = [
        PartSpec(part_id=1, name="box", pixel_area=20000, anchor_area=20000, coherence=1.0, visibility_class="VISIBLE"),
        PartSpec(part_id=2, name="bolt_1", pixel_area=600, anchor_area=600, coherence=1.0, visibility_class="VISIBLE"),
        PartSpec(part_id=3, name="bolt_2", pixel_area=600, anchor_area=600, coherence=1.0, visibility_class="VISIBLE"),
        PartSpec(part_id=4, name="plate", pixel_area=2800, anchor_area=2800, coherence=1.0, visibility_class="VISIBLE"),
    ]

    # Create domain-shifted real scene (grey box, silver bolts, textured background)
    real_base = np.full((h, w, 3), 180, dtype=np.uint8)
    for y in range(0, h, 16):
        cv2.line(real_base, (0, y), (w, y), (160, 165, 170), 1)
    cv2.rectangle(real_base, (50, 40), (200, 190), (115, 115, 115), -1)
    cv2.rectangle(real_base, (50, 40), (200, 190), (80, 80, 80), 2)
    cv2.circle(real_base, (95, 85), 14, (200, 200, 200), -1)
    cv2.circle(real_base, (155, 85), 14, (200, 200, 200), -1)
    cv2.rectangle(real_base, (85, 130), (165, 165), (125, 125, 125), -1)

    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -rot_deg, scale)
    M[0, 2] += shift_xy[0]
    M[1, 2] += shift_xy[1]
    H_true = np.vstack([M, [0.0, 0.0, 1.0]])
    real = cv2.warpPerspective(real_base, H_true, (w, h), flags=cv2.INTER_LINEAR, borderValue=(180, 180, 180))
    return cad, id_map, parts, real, H_true


def test_ecc_input_mask_semantics() -> None:
    """Verify OpenCV findTransformECC inputMask ignores clutter outside warped band."""
    rng = np.random.default_rng(7)
    tpl = cv2.GaussianBlur(rng.random((160, 160), dtype=np.float32), (0, 0), 3.0)
    H_true = np.array([[1.0, 0.0, 18.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    inp = cv2.warpPerspective(tpl, H_true, (160, 160), flags=cv2.INTER_LINEAR)

    # Mask in inputImage coordinates covering the shifted template region [40:120, 58:138]
    band_cad = np.zeros((160, 160), dtype=np.uint8)
    band_cad[40:120, 40:120] = 255
    H_init = np.array([[1.0, 0.0, 17.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    mask_inp = cv2.warpPerspective(band_cad, H_init, (160, 160), flags=cv2.INTER_NEAREST)

    inp_clutter = inp.copy()
    inp_clutter[10:25, 10:25] = 50.0  # outside mask_inp -> must be ignored
    W_init = H_init[:2, :].astype(np.float32)
    cc, W_out = cv2.findTransformECC(
        tpl,
        inp_clutter,
        W_init,
        cv2.MOTION_AFFINE,
        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6),
        mask_inp,
    )
    assert cc > 0.99
    assert abs(float(W_out[0, 2]) - 18.0) < 0.2


def test_known_h_recovery_with_color_shift() -> None:
    cfg = InspectConfig(ecc_scales=[0.5, 1.0], ecc_cc_min=0.15, delta_chamfer_min=0.2)
    cad, id_map, parts, real, H_true = _make_synthetic_scene(shift_xy=(8.0, -5.0), rot_deg=1.5, scale=1.02)
    res, _, _ = register_case(cad, id_map, parts, real, cfg)
    assert res.status == "OK"
    assert res.selected in ("ecc_tight", "silhouette_init+ecc")

    H_est = np.asarray(res.H, dtype=np.float64)
    pt = np.array([125.0, 115.0, 1.0])
    p_true = H_true @ pt
    p_est = H_est @ pt
    err = float(np.linalg.norm((p_true[:2] / p_true[2]) - (p_est[:2] / p_est[2])))
    assert err < 3.0


def test_identity_kept_when_scene_already_aligned() -> None:
    cfg = InspectConfig()
    cad, id_map, parts, real, _ = _make_synthetic_scene(shift_xy=(0.0, 0.0), rot_deg=0.0, scale=1.0)
    res, _, _ = register_case(cad, id_map, parts, real, cfg)
    assert res.status == "OK"
    assert res.selected == "identity"


def test_h_plausible_rejects_absurd_warps() -> None:
    cfg = InspectConfig()
    sil = np.zeros((200, 200), dtype=np.uint8)
    sil[40:160, 40:160] = 1

    # Huge scale (3x)
    assert not h_plausible(np.diag([3.0, 3.0, 1.0]), sil, (200, 200), cfg)
    # 45 deg rotation (> 15 deg)
    M45 = cv2.getRotationMatrix2D((100.0, 100.0), 45.0, 1.0)
    assert not h_plausible(np.vstack([M45, [0.0, 0.0, 1.0]]), sil, (200, 200), cfg)
    # Huge translation (> 10% for T1)
    assert not h_plausible(np.array([[1.0, 0.0, 80.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), sil, (200, 200), cfg)
    # Extreme perspective
    assert not h_plausible(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.01, 0.0, 1.0]]), sil, (200, 200), cfg)


def test_unrelated_image_gives_failed_status() -> None:
    cfg = InspectConfig()
    cad, id_map, parts, _, _ = _make_synthetic_scene()
    rng = np.random.default_rng(123)
    noise_real = rng.integers(0, 255, size=cad.shape, dtype=np.uint8)
    res, _, _ = register_case(cad, id_map, parts, noise_real, cfg)
    assert res.status == "FAILED"
    assert res.selected == "none"
    assert res.confidence == 0.0


def test_manual_rescue_init_h(tmp_path: Path) -> None:
    cfg = InspectConfig()
    cad, id_map, parts, real, H_true = _make_synthetic_scene(shift_xy=(16.0, 10.0), rot_deg=0.0, scale=1.0)
    # Force T1/T2 not to win by raising ecc_cc_min impossibly high, then rescue via --init-H
    cfg_hard = cfg.model_copy(update={"ecc_cc_min": 0.9999})
    h_file = tmp_path / "init_h.json"
    h_file.write_text(json.dumps({"H": H_true.tolist()}), encoding="utf-8")
    res, _, _ = register_case(cad, id_map, parts, real, cfg_hard, init_h_path=h_file)
    assert res.status == "OK"
    assert res.selected == "manual_rescue"


def test_speckle_excluded_from_cad_maps() -> None:
    cfg = InspectConfig()
    cad, id_map, parts, _, _ = _make_synthetic_scene()
    id_map[10:15, 10:15] = 99
    parts_with_speckle = [*parts, PartSpec(part_id=99, name="speckle", visibility_class="SPECKLE", pixel_area=25)]
    maps = compute_cad_maps(cad, id_map, parts_with_speckle, cfg)
    assert int(maps["scoring_mask"][12, 12]) == 0


def test_exclude_bottom_default_off_and_optional_override() -> None:
    cad, id_map, parts, _, _ = _make_synthetic_scene()
    cfg_default = InspectConfig()
    assert cfg_default.exclude_bottom_frac == 0.0
    maps_def = compute_cad_maps(cad, id_map, parts, cfg_default)
    assert maps_def["exclusion_zone"].bottom_frac == 0.0
    assert int(maps_def["scoring_mask"][185, 125]) > 0

    cfg_excl = InspectConfig(exclude_bottom_frac=0.25)
    maps_excl = compute_cad_maps(cad, id_map, parts, cfg_excl)
    assert maps_excl["exclusion_zone"].bottom_frac == 0.25
    assert int(maps_excl["scoring_mask"][185, 125]) == 0


def test_trimmed_chamfer_ignores_outliers() -> None:
    dists = np.array([1.0, 2.0, 2.0, 3.0, 100.0], dtype=np.float32)
    trimmed = _trimmed_chamfer(dists, 80.0)
    assert trimmed <= 2.5


def test_far_off_viewpoint_returns_failed() -> None:
    cfg = InspectConfig()
    cad, id_map, parts, real, _ = _make_synthetic_scene(shift_xy=(0.0, 0.0), rot_deg=45.0, scale=1.0)
    res, _, _ = register_case(cad, id_map, parts, real, cfg)
    assert res.status == "FAILED"
    assert res.selected == "none"
