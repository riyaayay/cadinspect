"""Unit tests for S1 Fragmented-Mask Guard (M1)."""

from __future__ import annotations

import numpy as np

from cad_inspect.cli import build_parser
from cad_inspect.config import InspectConfig
from cad_inspect.mask_utils import analyze_part_masks
from cad_inspect.schemas import PartSpec


def test_fragment_guard_compact_vs_scattered_and_m10_nuts_2_shape() -> None:
    cfg = InspectConfig(r_merge_ref_width=400, r_merge_px=8)
    id_map = np.zeros((400, 400), dtype=np.uint16)

    # Part 1: compact VISIBLE block (20x20 = 400 px)
    id_map[20:40, 20:40] = 1

    # Part 2: M10_nuts_2-like cluster: many tiny 2x2 islands (=4 px each) separated by 3 px gaps
    # Total area ~ 14 * 4 = 56 px in one dense region + 16 px far away -> largest_cc = 4 px,
    # but r_merge=8 anchor cluster recovers 56/72 = 0.778 coherence (>= 0.6) -> TINY!
    for idx in range(14):
        r = 100 + (idx // 4) * 5
        c = 100 + (idx % 4) * 5
        id_map[r : r + 2, c : c + 2] = 2
    # Far outlier fragments (4 islands * 4 px = 16 px)
    for idx in range(4):
        id_map[320 + idx * 15 : 322 + idx * 15, 320:322] = 2

    # Part 3: widely scattered SPECKLE (10 isolated 2x2 dots 40 px apart = 40 px, coherence = 0.1)
    for idx in range(10):
        id_map[10 + idx * 35 : 12 + idx * 35, 360:362] = 3

    # Part 4: NOT_VISIBLE (0 px)
    parts = [
        PartSpec(part_id=1, name="compact_part"),
        PartSpec(part_id=2, name="M10_nuts_2"),
        PartSpec(part_id=3, name="speckle_part"),
        PartSpec(part_id=4, name="missing_part"),
    ]
    res = analyze_part_masks(id_map, parts, cfg)

    p1, p2, p3, p4 = res
    assert p1.visibility_class == "VISIBLE"
    assert p1.coherence == 1.0

    # largest_cc_only would see 4 px (< 30 -> SPECKLE/useless), whereas anchor_cluster recovers 56 px!
    assert p2.largest_cc_area == 4
    assert p2.anchor_area == 56
    assert p2.coherence >= cfg.coherence_min
    assert p2.visibility_class == "TINY"
    assert p2.anchor_centroid is not None
    assert 95 <= p2.anchor_centroid[0] <= 125 and 95 <= p2.anchor_centroid[1] <= 125

    assert p3.visibility_class == "SPECKLE"
    assert p3.coherence < cfg.coherence_min

    assert p4.visibility_class == "NOT_VISIBLE"
    assert p4.pixel_area == 0


def test_speckle_policy_flag_in_cli_and_config() -> None:
    parser = build_parser()
    args = parser.parse_args(["run-all", "--data", "AI_sample_CAD", "--speckle-policy", "uncertain"])
    assert args.speckle_policy == "uncertain"
    cfg = InspectConfig(speckle_policy=args.speckle_policy)
    assert cfg.speckle_policy == "uncertain"
