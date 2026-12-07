# VizExperts CAD Inspect

Automated CAD-to-real hardware presence inspection (Problem 1 implementation) and dimensional metrology design ([ARCHITECTURE.md](ARCHITECTURE.md), Problem 2).

## Stack & Installation

Core runtime is **strictly torch-free** (Python 3.11+, OpenCV headless, NumPy, SciPy, Pydantic v2, Pillow, Matplotlib, pytest).

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e . --no-deps --no-build-isolation
```

*(Alternatively, run with `PYTHONPATH=src` instead of `pip install -e .`.)*

Optional deep-learning extras (loaded **only** when `--use-loftr` or `--use-dino` is explicitly passed):

```bash
pip install -r requirements-extra.txt
```

## One-Command Execution

Run all discovered cases and real images under `AI_sample_CAD`:

```bash
python -m cad_inspect run-all --data AI_sample_CAD --out outputs
```

Run a single case (supports `drive`, `generic`, or explicit CLI overrides):

```bash
python -m cad_inspect run --data AI_sample_CAD --out outputs
python -m cad_inspect run --data path/to/case --cad cad.png --mask mask.bmp --json parts.json --real photo.png --out outputs
```

Useful flags:
- `--exclude-bottom FRAC`: optional bottom silhouette exclusion fraction (default **`0.0` / OFF**, since trimmed chamfer handles isolated outliers without scene-specific cropping).
- `--speckle-policy {not_visible,uncertain}`: report `SPECKLE` parts as `NOT_VISIBLE_IN_CAD` (default) or `UNCERTAIN`.
- `--init-H FILE.json` / `--anchors FILE.json`: Tier 3 manual homography or `>=4` point-pair rescue.
- `--use-loftr` / `--use-dino`: optional Tier 2b LoFTR seed / DINOv2 embedding sub-score (`requirements-extra.txt`).

## Outputs

Per case (`outputs/<case>/`):
- `part_audit.csv`: S1 Fragmented-Mask Guard diagnostics (`pixel_area`, `largest_cc_area`, `n_components`, `anchor_area`, `anchor_centroid`, `coherence`, `visibility_class`, `sibling_group`) for all 32 parts.

Per real image (`outputs/<case>/<real_image>/`):
- `real_overlay.png`: real photo with `PRESENT` (green), `ABSENT` (red), and `UNCERTAIN` (amber) contours, fills, and score labels.
- `cad_overlay.png`: matching verdict overlay on the CAD render.
- `side_by_side.png`: CAD (left) and real (right) comparison with verdict legend.
- `debug/alignment.png`: CAD scoring band, aligned overlay, and candidate table.
- `report.json`: deterministic inspection report listing **all 32 parts** with verdicts, sub-scores, `null_percentile`, effect size `null_z`, `sibling_z`, `refine_offset_px`, `refine_residual`, flags, and reasons (no timestamps).
- `summary.csv`: tabular per-part summary.
- `run_meta.json`: execution timestamp, environment versions, and loader warnings (e.g., `alpha < 255` dropped).

## Pipeline Summary (S0–S5, v2.1)

1. **S0 Loader & Part Map:** Discovers inputs (`explicit > drive > generic`), drops PNG alpha (warning if any pixel `< 255`), decodes 24-bit R-channel-only BMP / grayscale / RGB palette / 16-bit masks, and normalizes flexible JSON schemas regardless of mismatched top-level keys.
2. **S1 Fragmented-Mask Guard:** Dilates each stencil ID by width-scaled ellipse `r_merge` (8 px at 4032 wide), weights clusters by original pixels, extracts a stable anchor cluster, and classifies parts into `VISIBLE`, `TINY`, `SPECKLE`, or `NOT_VISIBLE`.
3. **S2 Gated Registration Cascade:** Evaluates `identity` → `ecc_tight` (coarse working-scale `1024 px` Sobel pyramid `0.25 -> 0.5 -> 1.0` inside the silhouette band minus `SPECKLE` pixels, scored with **80%-trimmed chamfer** and working-scale `grad_ncc`) → `silhouette_init+ecc` (GrabCut or multi-start ECC contingency) → manual rescue. Enforces absolute quality gates (`align_abs_max_chamfer_px = 25.0`, `align_abs_min_grad_ncc = 0.15`, `align_abs_min_edge_inlier_frac = 0.25`) so unrelated or far-off viewpoints return `FAILED` (`exit code 2`, all `VISIBLE`/`TINY` verdicts capped to `UNCERTAIN`).
4. **S3 Native Warp & Anchored Refinement:** Warps the ID mask at native resolution with `INTER_NEAREST` (plus contour-based `perspectiveTransform` + `fillPoly` for `TINY` parts), searches local offset `t_k in [-r_k, r_k]^2` around each part's anchor centroid, and logs per-part post-refinement residual (`refine_residual`).
5. **S4 Presence Engine (v2.1 C1–C4):**
   - **Hard-negative decoys (`K >= 200`):** Samples bare-surface and interior-structure decoys (excluding positive fasteners) with the **exact same `[-r_k, r_k]^2` refinement budget** as real parts, reporting both `null_percentile` and effect size `null_z = (S - mean_null) / std_null`.
   - **Sibling scoring:** Keeps MAD z-score (`|z| > 3.5`) for groups of `>= 5`; adds a relative-deficit + two-cluster `S_edge` gap test (`SIBLING_SPLIT`) for groups of `3–4`.
   - **Verdict & confidence:** `PRESENT` requires both `null_z >= 1.2`, absolute `S_edge >= 0.05` (plus `>= 0.35` of strongest sibling), and `refine_residual <= 0.015 * long_side`. Confidence combines null margin (`0.40`), sibling agreement (`0.30`), and alignment confidence (`0.30`). `TINY` parts require `anchor_area >= 60` and `coherence >= 0.85` to be marked `ABSENT` (otherwise `UNCERTAIN`).
6. **S5 Deterministic Reports:** Fixed seeds (`seed = 42`), `cv2.setNumThreads(1)`, and `cv2.setUseOptimized(False)` ensure `report.json`, `summary.csv`, and all PNGs are byte-identical across repeated runs.

## Registration Benchmark (v2.1 C5, `exclude_bottom_frac = 0.0`)

Reproducible via:

```bash
python scripts/benchmark_registration.py --data AI_sample_CAD --out outputs/benchmark
```

| Case / Image | Selected | Identity (Trimmed Chamfer / GradNCC) | `ecc_tight` (Trimmed Chamfer / GradNCC / ECC_CC) | GrabCut+ECC (Chamfer / ECC_CC) | Multistart+ECC (Chamfer / ECC_CC) | SIFT Diag Inliers |
| --- | --- | --- | --- | --- | --- | --- |
| `root / BG_00.png` | `ecc_tight` | 5.89 px / 0.288 | 5.78 px / 0.408 / 0.441 | 5.72 px / 0.432 | 5.78 px / 0.441 | 4 (`h_plausible=False`) |
| `root / BG_00_TestImage.png` | `ecc_tight` | 6.39 px / 0.277 | 6.01 px / 0.389 / 0.419 | 6.18 px / 0.428 | 6.01 px / 0.419 | 0 |
| `root / BG_00_TestImage2.png` | `ecc_tight` | 6.10 px / 0.285 | 5.85 px / 0.407 / 0.439 | 5.62 px / 0.430 | 5.85 px / 0.439 | 4 (`h_plausible=False`) |
| `root / BG_00_TestImage3.png` | `ecc_tight` | 5.91 px / 0.287 | 5.83 px / 0.407 / 0.440 | 5.81 px / 0.440 | 5.83 px / 0.440 | 4 (`h_plausible=False`) |
| `TestCase2 / BG_00.png` | `ecc_tight` | 6.43 px / 0.345 | 1.88 px / 0.618 / 0.629 | 1.88 px / 0.628 | 1.88 px / 0.629 | 0 |

*Note:* All 5 images are near-identity in viewpoint, so `grabcut_sil+ecc` and `multistart+ecc` converge to the same `ecc_tight` optimum; Tier 2 recovery under large shifts has been exercised on synthetic tests, not on a real large-shift photo.

## Observed Verdicts Across All 5 Real Images (In-Sample)

| Case / Image | Summary (`P / A / U / NV`) | Alignment (`conf`, `med_res`) | Key Verdicts |
| --- | --- | --- | --- |
| `root / BG_00.png` | `10 / 0 / 6 / 16` | `ecc_tight` (`0.70`, `16.49 px`) | `0` `ABSENT` among `VISIBLE`; `10/14` `VISIBLE` `PRESENT`, `4` `UNCERTAIN` (`large_washer_3`, `M8_nuts_3`, `hex ...019`, `hex ...018`) |
| `root / BG_00_TestImage.png` | `11 / 2 / 3 / 16` | `ecc_tight` (`0.68`, `17.34 px`) | Top-right `large_washer_1` (`10`) & `hex nut ...021` (`24`) **`ABSENT`** |
| `root / BG_00_TestImage2.png` | `10 / 0 / 6 / 16` | `ecc_tight` (`0.70`, `16.63 px`) | `hex nut ...021` (`24`) **`PRESENT`**; `large_washer_1` (`10`) **`UNCERTAIN [POSSIBLE_SWAP]`** |
| `root / BG_00_TestImage3.png` | `9 / 0 / 7 / 16` | `ecc_tight` (`0.70`, `21.02 px`) | Top-left `large_washer_4` (`7`) & `hex nut ...017` (`25`) **`UNCERTAIN [HIGH_RESIDUAL]`** (never `PRESENT`) |
| `TestCase2 / BG_00.png` | `6 / 1 / 4 / 21` | `ecc_tight` (`0.91`, `5.78 px`) | `Bolts_M8_4` (`28`), `Bolts_M8_3` (`29`) **`PRESENT`**; `Bolts_M8_2` (`30`) **`UNCERTAIN [SIBLING_SPLIT]`**, `Bolts_M8_1` (`31`) **`ABSENT [SIBLING_SPLIT]`**; `Large_washer-4` (`5`) **`UNCERTAIN [TINY]`** |

## Validation Protocol (C6: Leave-One-Case-Out & Synthetic Ablations)

Reproducible via `python scripts/validate_loco.py`:
- **LOCO Fold A** (parameters calibrated on `root/BG_00.png`, evaluated read-only on `TestCase2/BG_00.png`): `root` `10/14` `VISIBLE` `PRESENT` (`0` `ABSENT`); `TestCase2` `28=PRESENT`, `29=PRESENT`, `30=UNCERTAIN [SIBLING_SPLIT]`, `31=ABSENT [SIBLING_SPLIT]`.
- **LOCO Fold B** (`null_z_present = 2.0` derived from `TestCase2` clean fitted bolts, evaluated on `root/BG_00.png`): `4/14` `PRESENT`, **`0` `ABSENT`**, `10` `UNCERTAIN`.
- **Synthetic ablations on clean images** (`root/BG_00.png` `pid=23, 24, 25` and `TestCase2/BG_00.png` `pid=28, 29`):
  - `paint_over`: `4/5` detected (`1` `ABSENT`, `3` `UNCERTAIN`; `1` `PRESENT` on `root pid=24` where painting only the nut left the underlying washer ring intact); `0` untouched false-absents.
  - `local_blur`: `5/5` (`100%`) detected (`4` `ABSENT`, `1` `UNCERTAIN`); `3/147` (`2.04%`) untouched false-absents strictly on the co-located `large_washer` overlapping the blur window.
  - `sibling_swap` (synthetic high-contrast square disc): `0/5` detected by the torch-free edge/HOG baseline.
  - Overall non-`PRESENT` recall: `9/15` (`60.0%`), untouched false-absent rate: `3/147` (`2.04%`).

## Viewpoint Assumption, Calibration Disclosure & Limits (Section 14.3)

1. **Viewpoint assumption:** S2 fits a 2D homography (`h_plausible` + absolute gates) and assumes the photo is taken from roughly the CAD render viewpoint. All 5 dataset images satisfy this; an arbitrary-viewpoint photo is designed to terminate in `FAILED` (`exit code 2`) rather than emit confident verdicts.
2. **In-sample calibration:** `root/BG_00.png` was used for initial calibration (so its `0` `ABSENT` pass is an in-sample calibration result, not held-out validation). The v2.1 corrections (C1–C5) were shaped by observations on `TestCase2/BG_00.png` and `BG_00_TestImage3.png`, and `BG_00_TestImage.png` reproduces the M4 paint-over ablation—so all 5 dataset results are **in-sample**. Real generalization validation requires **2–3 unseen assemblies**.
3. **Optional `exclude_bottom_frac`:** Disabled by default (`0.0`); the previous `0.18` setting was specific to the base block/cushion in these two scenes.
4. **Parent-surface decoy assumption:** Hard-negative and bare-surface decoys assume a large coherent parent surface exists; assemblies with small or heavily textured parent surfaces may exhibit higher `null_z` variance.
5. **Speckle guard & sample size:** `S1` marks `16/32` (`root`) and `21/32` (`TestCase2`) parts non-visible using thresholds derived from these 2 cases (`part_audit.csv`), leaving `< 15` scored parts per image.
6. **Semantic swap blind spot without `--use-dino`:** As shown by the synthetic `sibling_swap` ablation (`0/5` recall), replacing a bolt with a different high-contrast fastener of similar size and edge density requires semantic appearance cues (`--use-dino`) or 3D geometry.

## Tests

```bash
pytest -v
```
