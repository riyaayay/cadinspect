"""Centralized configuration for VizExperts CAD Inspect (Pydantic v2).

Every threshold, radius, weight, and starting value from the plan lives here.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class InspectConfig(BaseModel):
    """All tunable parameters and starting values for S0-S5."""

    # Determinism
    seed: int = 42

    # S1: Fragmented-Mask Guard
    r_merge_ref_width: int = 4032
    r_merge_px: int = 8
    coherence_min: float = 0.6
    anchor_min_visible: int = 150
    anchor_min_tiny: int = 30
    speckle_policy: Literal["not_visible", "uncertain"] = "not_visible"
    sibling_area_bucket_width: float = 1.0

    # S2: Preprocessing & Registration Cascade (C5)
    band_frac: float = 0.03
    exclude_bottom_frac: float = 0.0
    chamfer_trim_percentile: float = 80.0
    grad_sigma: float = 1.5
    sobel_ksize: int = 3
    canny_low: int = 50
    canny_high: int = 150
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: int = 8

    ecc_scales: list[float] = Field(default_factory=lambda: [0.25, 0.5, 1.0])
    ecc_affine_max_scale: float = 0.5
    reg_max_long_side: int = 1024
    ecc_max_iters: int = 150
    ecc_eps: float = 1e-5
    ecc_cc_min: float = 0.25
    delta_chamfer_min: float = 0.05
    grad_ncc_min_delta: float = 0.0
    identity_max_chamfer_px: float = 15.0
    identity_min_grad_ncc: float = 0.15
    align_abs_max_chamfer_px: float = 25.0
    align_abs_min_grad_ncc: float = 0.15
    align_edge_inlier_tol_px: float = 15.0
    align_abs_min_edge_inlier_frac: float = 0.25
    tier2_mode: Literal["auto", "silhouette", "multistart"] = "auto"

    large_shift_px: float = 50.0
    large_rot_deg: float = 5.0

    # Tier 2 silhouette / multi-start fallback
    grabcut_iters: int = 5
    grabcut_margin_px: int = 12
    multistart_scale: float = 0.125
    multistart_angles_deg: list[float] = Field(default_factory=lambda: [-10.0, -5.0, 0.0, 5.0, 10.0])
    multistart_shift_fracs: list[float] = Field(default_factory=lambda: [-0.08, 0.0, 0.08])

    # h_plausible gates
    h_scale_min: float = 0.7
    h_scale_max: float = 1.4
    h_rot_max_deg: float = 15.0
    h_shear_max: float = 0.25
    h_persp_max: float = 0.25
    h_cond_max: float = 10.0
    h_trans_max_frac_t1: float = 0.10
    h_trans_max_frac_t2: float = 0.25
    h_in_frame_min: float = 0.95
    alignment_confidence_floor: float = 0.30

    # S3: Warp & Per-Part Refinement
    refine_r_min_px: int = 8
    refine_r_max_px: int = 40
    refine_d_factor: float = 0.5
    refine_step_px: int = 4
    refine_fine_step_px: int = 1
    refine_max_pts: int = 240
    refine_edge_weight: float = 0.75
    refine_grad_weight: float = 0.25
    refine_offset_penalty: float = 1e-4
    erode_px: int = 2

    # S4: Presence Engine (C1-C4 + M9 stratification & content-match)
    weight_edge: float = 0.45
    weight_struct: float = 0.20
    weight_content: float = 0.25
    weight_emb: float = 0.30
    edge_tol_px: float = 4.0
    edge_sigma_px: float = 2.5
    edge_tol_ref_long_side: int = 2902
    edge_orient_cos_min: float = 0.5
    content_hog_size: int = 32
    content_hog_bins: int = 8
    min_content_abs: float = 0.25
    content_rel_floor: float = 0.50
    dino_crop_scale: float = 1.3
    dino_input_size: int = 224
    dino_min_sim: float = 0.65
    dino_sibling_mad_floor: float = 0.04
    dino_sibling_z_thresh: float = 3.0

    bucket_small_max_frac: float = 0.001
    bucket_medium_max_frac: float = 0.02
    null_z_present_small: float = 1.2
    null_z_present_medium: float = 1.5
    null_z_present_large: float = 2.0
    min_edge_abs_small: float = 0.08
    min_edge_abs_medium: float = 0.05
    min_edge_abs_large: float = 0.05

    null_decoy_count: int = 200
    null_decoy_hard_frac: float = 0.25
    null_decoy_dilate_px: int = 10
    null_decoy_max_attempts: int = 2000
    null_std_floor: float = 0.01

    sibling_mad_min_group_size: int = 5
    sibling_weak_group_size: int = 3
    sibling_split_min_group_size: int = 3
    sibling_split_max_group_size: int = 4
    sibling_split_min_ref_edge: float = 0.10
    sibling_split_rel_gap: float = 0.35
    sibling_split_abs_gap: float = 0.08
    sibling_rel_edge_floor: float = 0.35
    sibling_hog_size: int = 32
    sibling_hog_bins: int = 8
    sibling_hog_weight: float = 0.70
    sibling_gray_weight: float = 0.30
    sibling_gray_size: int = 16
    sibling_mad_floor: float = 0.05
    sibling_z_thresh: float = 2.2

    edge_zero_floor: float = 0.01
    struct_zero_floor: float = 0.15
    min_edge_abs: float = 0.05
    max_present_residual_frac: float = 0.015
    null_z_present: float = 1.2
    null_z_absent: float = 0.25
    null_z_margin_scale: float = 2.5
    null_pct_present: float = 75.0
    null_pct_marginal_low: float = 35.0
    null_pct_absent_high: float = 20.0
    tiny_z_present: float = 2.0
    tiny_z_absent: float = 0.0
    tiny_absent_min_anchor_area: int = 60
    tiny_absent_min_coherence: float = 0.85
    tiny_pct_present: float = 90.0
    tiny_pct_absent: float = 5.0
    conf_weight_null: float = 0.40
    conf_weight_sibling: float = 0.30
    conf_weight_align: float = 0.30

    # Optional flags (never imported unless True)
    use_loftr: bool = False
    use_dino: bool = False
