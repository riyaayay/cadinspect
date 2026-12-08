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
5. **S4 Presence Engine (v2.1 C1–C4 + M9 Stratification & Content-Match):**
   - **Resolution-scaled tolerance & area-stratified thresholds:** `edge_tol_px` and `edge_sigma_px` scale with `max(W, H) / 2902` (`4.0 px` at `2902`, `5.56 px` at `4032`), and `null_z_present` / `min_edge_abs` stratify by anchor-area fraction into `small` (`< 0.001`, `z >= 1.2`), `medium` (`< 0.02`, `z >= 1.5`), and `large` (`>= 0.02`, `z >= 2.0`).
   - **Hard-negative decoys (`K >= 200`):** Samples bare-surface and interior-structure decoys (excluding positive fasteners) with the **exact same `[-r_k, r_k]^2` refinement budget** as real parts, evaluating `S_edge`, `S_struct`, and CAD-vs-Real 4x4 HOG `S_content` (`0.45 / 0.20 / 0.25`) identically for real parts and decoys.
   - **Sibling & swap scoring:** Uses one-sided MAD z-score (`z > 2.2`, preventing tighter-than-median clean parts from tripping) for groups of `>= 5`; uses a relative-deficit + two-cluster `S_edge` gap test (`SIBLING_SPLIT`) for groups of `3–4`; checks `S_content` (`< 0.25` abs or `< 0.50` of sibling max) and optional DINOv2 cosine similarity + one-sided sibling MAD (`--use-dino`).
   - **Verdict & confidence:** `PRESENT` requires area-stratified `null_z`, `min_edge_abs`, `rel_edge >= 0.35`, `S_content`, non-outlier sibling z, and `refine_residual <= 0.015 * long_side`. Confidence combines null margin (`0.40`), sibling agreement (`0.30`), and alignment confidence (`0.30`). `TINY` parts require `anchor_area >= 60` and `coherence >= 0.85` to be marked `ABSENT` (otherwise `UNCERTAIN`).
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

## Observed Verdicts Across All 5 Real Images

*Decisive coverage = `(PRESENT + ABSENT) / VISIBLE` across `VISIBLE` parts (`14` in `root`, `8` in `TestCase2`).*

| Case / Image | Calibration Status | Summary (`P / A / U / NV`) | `VISIBLE` (`P / A / U`) | Decisive Coverage (`VISIBLE`) | Key Verdicts |
| --- | --- | --- | --- | --- | --- |
| `root / BG_00.png` | **in-sample** | `13 / 0 / 3 / 16` | `13 / 0 / 1` (of `14`) | `13/14` (**92.9%**) | `0` false `ABSENT`; `M8_nuts_3` (`16`) & `TINY` (`14, 19`) `UNCERTAIN` |
| `root / BG_00_TestImage.png` | **in-sample** | `11 / 2 / 3 / 16` | `10 / 2 / 2` (of `14`) | `12/14` (`85.7%`) | `large_washer_1` (`10`) & `hex nut ...021` (`24`) **`ABSENT`**; `8`, `22` `UNCERTAIN [POSSIBLE_SWAP]` |
| `root / BG_00_TestImage2.png` | **in-sample** | `12 / 0 / 4 / 16` | `12 / 0 / 2` (of `14`) | `12/14` (`85.7%`) | `hex nut ...021` (`24`) **`PRESENT`**; `large_washer_1` (`10`) **`UNCERTAIN [CONTENT_MISMATCH, POSSIBLE_SWAP]`** |
| `root / BG_00_TestImage3.png` | **in-sample** | `11 / 0 / 5 / 16` | `11 / 0 / 3` (of `14`) | `11/14` (`78.6%`) | `large_washer_4` (`7`) & `hex nut ...017` (`25`) **`UNCERTAIN [HIGH_RESIDUAL]`** (*caught by `HIGH_RESIDUAL`, not by swap detection*) |
| `TestCase2 / BG_00.png` | **LOCO Fold A / in-sample struct** | `6 / 0 / 5 / 21` | `6 / 0 / 2` (of `8`) | `6/8` (`75.0%`) | `28, 29` **`PRESENT`**; `30, 31` **`UNCERTAIN [SIBLING_SPLIT]`**; `TINY` (`5, 7, 14`) `UNCERTAIN` |

## Validation Protocol (C6 & M9: LOCO Transfers & Synthetic Ablations)

Reproducible via `python scripts/validate_loco.py`:

### LOCO Fold A & Fold B (`VISIBLE` parts, `0` false `ABSENT`)
- **LOCO Fold A** (`root`-calibrated defaults evaluated read-only on `TestCase2/BG_00.png`, **LOCO**): `6/8 PRESENT`, `0 ABSENT`, `2 UNCERTAIN` (`30, 31` flagged `SIBLING_SPLIT`), `coverage = 75.0%` (`root` baseline: `13/14 PRESENT`, `0 ABSENT`, `1 UNCERTAIN`, `92.9%`, **in-sample**).
- **LOCO Fold B** (`TestCase2`-derived area-stratified `null_z_present = {small: 1.69, medium: 2.20, large: 2.20}` evaluated on `root/BG_00.png`, **LOCO**): **`10/14 PRESENT`**, `0 ABSENT`, `4 UNCERTAIN`, `coverage = 71.4%` (up from `4/14` in M8).

### Negative-Control Sensitivity Trade-off (`root/BG_00.png`, in-sample)
| `(z_small, z_med, z_large, content_rel)` | `VISIBLE` (`P / A / U`) | Coverage |
| --- | --- | --- |
| `(1.0, 1.2, 1.5, 0.45)` | `13 / 0 / 1` | `92.9%` |
| `(1.2, 1.5, 2.0, 0.50)` (**default**) | `13 / 0 / 1` | `92.9%` |
| `(1.5, 2.0, 2.0, 0.50)` | `11 / 0 / 3` | `78.6%` |
| `(2.0, 2.0, 2.0, 0.65)` | `10 / 0 / 4` | `71.4%` |

### Synthetic Ablations on Clean Images (`root/BG_00` `23, 24, 25`; `TestCase2/BG_00` `28, 29`)
| Ablation | Torch-Free Recall (non-`PRESENT`) | `--use-dino` Recall (`sibling_swap` rerun) | Untouched False-`ABSENT` |
| --- | --- | --- | --- |
| `paint_over` | `4/5` (`1` `ABSENT`, `3` `UNCERTAIN`) | — | `0/49` |
| `local_blur` | `5/5` (`4` `ABSENT`, `1` `UNCERTAIN`) | — | `2/49` (adjacent blurred ring) |
| `sibling_swap` | **`4/5`** (`80.0%`: `3` `POSSIBLE_SWAP` + `1` `CONTENT_MISMATCH`) | **`4/5`** (`80.0%`: `3` `DINO_OUTLIER + POSSIBLE_SWAP` + `1` `CONTENT_MISMATCH`) | `0/49` (both) |
| **Total (Torch-Free)** | **`13/15` (`86.7%`)** | — | **`2/147` (`1.36%`)** |

*Note:* With `--use-dino` (`vit_small_patch14_dinov2.lvd142m`), clean `root/BG_00.png` also reaches `14/14` (`100.0%`) `VISIBLE PRESENT` (`0` `ABSENT`, `0` `UNCERTAIN`), and clean `TestCase2/BG_00.png` gives `5/8` `PRESENT`, `0` `ABSENT`, `3` `UNCERTAIN`.

## Viewpoint Assumption, Calibration Disclosure & Limits (Section 14.3)

1. **Viewpoint assumption:** S2 fits a 2D homography (`h_plausible` + absolute gates) and assumes the photo is taken from roughly the CAD render viewpoint. All 5 dataset images satisfy this; an arbitrary-viewpoint photo is designed to terminate in `FAILED` (`exit code 2`) rather than emit confident verdicts.
2. **In-sample vs. LOCO disclosure:** `root/BG_00.png` was used for M4/M9 calibration (so all `root/BG_00*` metrics—including `92.9%` coverage on `root/BG_00.png`, `TestImage`, `TestImage2`, and `TestImage3`—are **in-sample**). On `TestImage3`, swapped/mismatched fasteners (`7, 25`) are **caught by `HIGH_RESIDUAL`, not by swap detection**. `TestCase2/BG_00.png` (`6/8 PRESENT`, `2/2` empty holes flagged `SIBLING_SPLIT`) is evaluated under frozen `root`-derived defaults (**LOCO Fold A**), though its structural layout also informed C1–C5 in v2.1; **LOCO Fold B** (`10/14` on `root`) tests independent `TestCase2`-derived stratified `null_z` floors. True out-of-distribution validation requires **2–3 unseen assemblies**.
3. **Optional `exclude_bottom_frac`:** Disabled by default (`0.0`); the previous `0.18` setting was specific to the base block/cushion in these two scenes.
4. **Parent-surface decoy assumption:** Hard-negative and bare-surface decoys assume a large coherent parent surface exists; assemblies with small or heavily textured parent surfaces may exhibit higher `null_z` variance.
5. **Speckle guard & sample size:** `S1` marks `16/32` (`root`) and `21/32` (`TestCase2`) parts non-visible using thresholds derived from these 2 cases (`part_audit.csv`), leaving `< 15` scored parts per image.
6. **Swap blind spot in 2-populated-member groups (`Bolts_M8` `pid=28`):** On `TestCase2` (`Bolts_M8` has `2` empty holes and only `2` fitted bolts), replacing `pid=28` with a synthetic square disc evaded both torch-free and `--use-dino` swap checks (`4/5` total) because only 1 other fitted bolt remained to anchor the group median.

## Tests

```bash
pytest -v
```
