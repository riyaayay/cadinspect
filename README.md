# VizExperts CAD Inspect

> **Deterministic CAD-to-Real Hardware Presence Inspection (Problem 1) & Sub-Millimeter Metrology Architecture (Problem 2)**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](#installation--quickstart)
[![Core Runtime](https://img.shields.io/badge/Core-Torch--Free-2EA44F)](#installation--quickstart)
[![Tests](https://img.shields.io/badge/pytest-42%20passed-2EA44F)](#tests--diagnostics)
[![Architecture](https://img.shields.io/badge/Problem%202-ARCHITECTURE.md-0969DA)](ARCHITECTURE.md)

VizExperts CAD Inspect aligns CAD renders and instance stencil masks to real inspection photos and classifies every part in the assembly BOM into a **4-way auditable verdict** (`PRESENT`, `ABSENT`, `UNCERTAIN`, `NOT_VISIBLE_IN_CAD`) with byte-identical outputs across repeated runs. For sub-millimeter dimensional inspection design, see [ARCHITECTURE.md](ARCHITECTURE.md).

---

## Contents

- [Key Capabilities](#key-capabilities)
- [Pipeline Architecture (S0–S5)](#pipeline-architecture-s0s5)
- [Installation & Quickstart](#installation--quickstart)
- [CLI Reference](#cli-reference)
- [Generated Outputs](#generated-outputs)
- [Benchmark & Validation Results](#benchmark--validation-results)
- [Assumptions, Calibration Disclosure & Limits](#assumptions-calibration-disclosure--limits)
- [Repository Structure](#repository-structure)
- [Tests & Diagnostics](#tests--diagnostics)

---

## Key Capabilities

- **Zero silent part drops:** Every `report.json` emits all **32 parts** per case with explicit verdict, sub-scores, effect size `null_z`, `null_percentile`, `sibling_z`, post-refinement residual, flags, and human-readable reasons.
- **Strictly torch-free core:** Built on OpenCV headless, NumPy, SciPy, Pydantic v2, Pillow, and Matplotlib (`requirements.txt`). Optional deep-learning extras (`--use-dino`, `--use-loftr`) live solely in [requirements-extra.txt](requirements-extra.txt) and are lazy-imported only when explicitly enabled.
- **No SIFT/ORB in the inspection pipeline:** Alignment relies on gated coarse-to-fine ECC and silhouette cues (`src/cad_inspect/register.py`); SIFT appears only as a diagnostic column inside `scripts/benchmark_registration.py`.
- **Byte-identical determinism:** Fixed seed (`seed = 42`), `cv2.setNumThreads(1)`, and `cv2.setUseOptimized(False)` guarantee identical `report.json`, `summary.csv`, and PNG hashes across runs; timestamps live exclusively in `run_meta.json`.

---

## Pipeline Architecture (S0–S5)

```mermaid
flowchart LR
    S0["S0 Loader & Part Map<br/>(Explicit > Drive > Generic)"] --> S1["S1 Fragmented-Mask Guard<br/>(Anchor Cluster & Visibility)"]
    S1 --> S2["S2 Gated Registration<br/>(Identity -> ECC -> Sil -> Rescue)"]
    S2 --> S3["S3 Native Warp & Refinement<br/>(INTER_NEAREST + TINY Contour)"]
    S3 --> S4["S4 Presence Engine<br/>(K=200 Decoys, Content & Sibling)"]
    S4 --> S5["S5 Deterministic Reports<br/>(JSON, CSV & Visual Overlays)"]
```

| Stage | Module | Summary of Responsibilities |
| --- | --- | --- |
| **S0** | `loader.py`, `part_map.py` | Discovers inputs (`explicit > drive > generic`), drops PNG alpha (emitting a warning if any pixel `< 255`), decodes 24-bit R-channel BMP / grayscale / RGB palette / 16-bit masks, and normalizes flexible JSON schemas by `StencilValue`. |
| **S1** | `mask_utils.py` | Dilates each stencil ID by width-scaled ellipse `r_merge` (`8 px` at `4032 px` wide), selects the heaviest pixel-weighted anchor cluster, computes `coherence = anchor_area / pixel_area`, and classifies parts into `VISIBLE`, `TINY`, `SPECKLE`, or `NOT_VISIBLE` alongside log-area `sibling_group` buckets. |
| **S2** | `register.py`, `preprocess.py` | Executes the gated cascade `identity` → `ecc_tight` (working-scale `1024 px` Sobel pyramid `0.25 -> 0.5 -> 1.0`, excluding `SPECKLE` pixels, scored with **80%-trimmed chamfer** and `grad_ncc`) → `silhouette_init+ecc` (GrabCut or multi-start ECC) → manual rescue (`--init-H` / `--anchors`). Enforces absolute gates (`align_abs_max_chamfer_px = 25.0`, `align_abs_min_grad_ncc = 0.15`, `align_abs_min_edge_inlier_frac = 0.25`); returns **exit code `2`** and caps all `VISIBLE`/`TINY` verdicts to `UNCERTAIN` on `FAILED`. |
| **S3** | `refine.py`, `mask_utils.py` | Warps masks at native resolution via `cv2.INTER_NEAREST` (plus `perspectiveTransform` + `fillPoly` contour warping for `TINY` parts), searches local shift `t_k in [-r_k, r_k]^2` around each anchor centroid, and logs per-part post-refinement residual (`refine_residual`). |
| **S4** | `verify.py` | Evaluates resolution-scaled `S_edge`, interior gradient correlation `S_struct`, and CAD-vs-Real 4x4 Sobel HOG `S_content` (`0.45 / 0.20 / 0.25`) on both real parts and `K >= 200` refined bare-surface + hard-negative decoys; applies area-stratified `null_z_present` / `min_edge_abs` buckets (`small` `< 0.001`: `1.2 / 0.08`, `medium` `< 0.02`: `1.5 / 0.05`, `large`: `2.0 / 0.05`), one-sided MAD (`z > 2.2`, group `>= 5`) and `SIBLING_SPLIT` (group `3–4`), `TINY` strict `ABSENT` guard (`anchor_area >= 60`, `coherence >= 0.85`), and multi-factor confidence (`0.40` null + `0.30` sibling + `0.30` align). |
| **S5** | `report.py`, `pipeline.py` | Renders `real_overlay.png`, `cad_overlay.png`, `side_by_side.png`, and `debug/alignment.png`, and writes deterministic `report.json`, `summary.csv`, `part_audit.csv`, and `run_meta.json`. |

---

## Installation & Quickstart

### 1. Core Environment (Torch-Free)

**Windows PowerShell:**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e . --no-deps --no-build-isolation
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps --no-build-isolation
```

*(Alternatively, run with `PYTHONPATH=src` instead of `pip install -e .`.)*

### 2. Optional Deep-Learning Extras

Loaded **only** when `--use-loftr` or `--use-dino` is explicitly passed:

```bash
pip install -r requirements-extra.txt
```

### 3. Run Inspection

Run all discovered cases and photos under `AI_sample_CAD`:

```bash
python -m cad_inspect run-all --data AI_sample_CAD --out outputs
```

Run a single case (`drive` naming, `generic` naming, or explicit file overrides):

```bash
python -m cad_inspect run --data AI_sample_CAD --out outputs
python -m cad_inspect run --data path/to/case --cad cad.png --mask mask.bmp --json parts.json --real photo.png --out outputs
```

---

## CLI Reference

| Command / Flag | Default | Description |
| --- | --- | --- |
| `run` / `run-all` | *(required)* | Inspect a single case (`run`) or discover all cases under `--data` (`run-all`). |
| `--data PATH` | *(required)* | Dataset or case root directory. |
| `--out PATH` | `outputs` | Output directory root. |
| `--cad`, `--mask`, `--json`, `--real` | `None` | Explicit input overrides for `run` (`explicit > drive > generic`). |
| `--exclude-bottom FRAC` | `0.0` (OFF) | Optional bottom silhouette exclusion fraction (disabled by default; trimmed chamfer handles isolated outliers). |
| `--speckle-policy {not_visible,uncertain}` | `not_visible` | Verdict assigned to `SPECKLE` stencil-bleed parts. |
| `--init-H FILE.json` / `--anchors FILE.json` | `None` | Tier 3 manual 3x3 homography or `>= 4` correspondence points rescue. |
| `--use-loftr` | `False` | Enable optional Tier 2b LoFTR seed (requires `requirements-extra.txt`). |
| `--use-dino` | `False` | Enable optional DINOv2 (`vit_small_patch14_dinov2.lvd142m`) embedding score & one-sided sibling outlier check (requires `requirements-extra.txt`). |

---

## Generated Outputs

```text
outputs/
└── <case>/
    ├── part_audit.csv                 # S1 Fragmented-Mask Guard diagnostics for all 32 parts
    └── <real_image>/
        ├── real_overlay.png           # PRESENT (green), ABSENT (red), UNCERTAIN (amber) overlays
        ├── cad_overlay.png            # Matching verdict overlay on CAD render
        ├── side_by_side.png           # CAD (left) vs Real (right) visual comparison + legend
        ├── report.json                # Deterministic report (all 32 parts, no timestamps)
        ├── summary.csv                # Tabular per-part summary (scores, z, residual, flags)
        ├── run_meta.json              # Execution timestamp, environment versions & loader warnings
        └── debug/
            └── alignment.png          # CAD scoring band, aligned overlay & candidate metrics
```

---

## Benchmark & Validation Results

### 1. Registration Benchmark (C5, `exclude_bottom_frac = 0.0`)

Reproducible via `python scripts/benchmark_registration.py --data AI_sample_CAD --out outputs/benchmark`:

| Case / Image | Selected | Identity (`Chamfer / GradNCC`) | `ecc_tight` (`Chamfer / GradNCC / ECC_CC`) | GrabCut+ECC (`Chamfer / ECC_CC`) | Multistart+ECC (`Chamfer / ECC_CC`) | SIFT Diag Inliers |
| --- | --- | --- | --- | --- | --- | --- |
| `root / BG_00.png` | `ecc_tight` | `5.89 px` / `0.288` | `5.78 px` / `0.408` / `0.441` | `5.72 px` / `0.432` | `5.78 px` / `0.441` | `4` (`h_plausible=False`) |
| `root / BG_00_TestImage.png` | `ecc_tight` | `6.39 px` / `0.277` | `6.01 px` / `0.389` / `0.419` | `6.18 px` / `0.428` | `6.01 px` / `0.419` | `0` |
| `root / BG_00_TestImage2.png` | `ecc_tight` | `6.10 px` / `0.285` | `5.85 px` / `0.407` / `0.439` | `5.62 px` / `0.430` | `5.85 px` / `0.439` | `4` (`h_plausible=False`) |
| `root / BG_00_TestImage3.png` | `ecc_tight` | `5.91 px` / `0.287` | `5.83 px` / `0.407` / `0.440` | `5.81 px` / `0.440` | `5.83 px` / `0.440` | `4` (`h_plausible=False`) |
| `TestCase2 / BG_00.png` | `ecc_tight` | `6.43 px` / `0.345` | `1.88 px` / `0.618` / `0.629` | `1.88 px` / `0.628` | `1.88 px` / `0.629` | `0` |

> [!NOTE]
> All 5 dataset photos are near-identity in viewpoint, so `grabcut_sil+ecc` and `multistart+ecc` converge to the same `ecc_tight` optimum; Tier 2 recovery under large shifts is verified in synthetic unit tests (`tests/test_register.py`).

### 2. Observed Verdicts Across All 5 Real Images

*Decisive coverage = `(PRESENT + ABSENT) / VISIBLE` across `VISIBLE` parts (`14` in `root`, `8` in `TestCase2`).*

| Case / Image | Calibration Status | Summary (`P / A / U / NV`) | `VISIBLE` (`P / A / U`) | Decisive Coverage | Key Verdicts |
| --- | --- | --- | --- | --- | --- |
| `root / BG_00.png` | **in-sample** | `13 / 0 / 3 / 16` | `13 / 0 / 1` (of `14`) | `13/14` (**92.9%**) | `0` false `ABSENT`; `M8_nuts_3` (`16`) & `TINY` (`14, 19`) `UNCERTAIN` |
| `root / BG_00_TestImage.png` | **in-sample** | `11 / 2 / 3 / 16` | `10 / 2 / 2` (of `14`) | `12/14` (`85.7%`) | `large_washer_1` (`10`) & `hex nut ...021` (`24`) **`ABSENT`**; `8`, `22` `UNCERTAIN [POSSIBLE_SWAP]` |
| `root / BG_00_TestImage2.png` | **in-sample** | `12 / 0 / 4 / 16` | `12 / 0 / 2` (of `14`) | `12/14` (`85.7%`) | `hex nut ...021` (`24`) **`PRESENT`**; `large_washer_1` (`10`) **`UNCERTAIN [CONTENT_MISMATCH, POSSIBLE_SWAP]`** |
| `root / BG_00_TestImage3.png` | **in-sample** | `11 / 0 / 5 / 16` | `11 / 0 / 3` (of `14`) | `11/14` (`78.6%`) | `large_washer_4` (`7`) & `hex nut ...017` (`25`) **`UNCERTAIN [HIGH_RESIDUAL]`** (*caught by `HIGH_RESIDUAL`, not by swap detection*) |
| `TestCase2 / BG_00.png` | **LOCO Fold A / in-sample struct** | `6 / 0 / 5 / 21` | `6 / 0 / 2` (of `8`) | `6/8` (`75.0%`) | `28, 29` **`PRESENT`**; `30, 31` **`UNCERTAIN [SIBLING_SPLIT]`**; `TINY` (`5, 7, 14`) `UNCERTAIN` |

### 3. Leave-One-Case-Out (LOCO) & Sensitivity Trade-off

Reproducible via `python scripts/validate_loco.py`:

| Fold | Calibration Source | Evaluation Target (Status) | `VISIBLE` (`P / A / U`) | Decisive Coverage |
| --- | --- | --- | --- | --- |
| **LOCO Fold A** | `root/BG_00.png` defaults (`1.2 / 1.5 / 2.0`) | `TestCase2/BG_00.png` (**LOCO**) | `6 / 0 / 2` (of `8`) | `75.0%` (`0` false `ABSENT`; `30, 31` `SIBLING_SPLIT`) |
| **LOCO Fold B** | `TestCase2` clean fitted bolts (`small: 1.69, med: 2.20, large: 2.20`) | `root/BG_00.png` (**LOCO**) | **`10 / 0 / 4`** (of `14`) | `71.4%` *(up from `4/14` in M8; `0` false `ABSENT`)* |

**Negative-Control Sensitivity Trade-off (`root/BG_00.png`, in-sample):**

| `(z_small, z_med, z_large, content_rel)` | `VISIBLE` (`P / A / U`) | Decisive Coverage |
| --- | --- | --- |
| `(1.0, 1.2, 1.5, 0.45)` | `13 / 0 / 1` | `92.9%` |
| `(1.2, 1.5, 2.0, 0.50)` (**default**) | `13 / 0 / 1` | `92.9%` |
| `(1.5, 2.0, 2.0, 0.50)` | `11 / 0 / 3` | `78.6%` |
| `(2.0, 2.0, 2.0, 0.65)` | `10 / 0 / 4` | `71.4%` |

### 4. Synthetic Ablations on Clean Images (`root/BG_00` `23, 24, 25`; `TestCase2/BG_00` `28, 29`)

| Ablation | Torch-Free Recall (non-`PRESENT`) | `--use-dino` Recall (`sibling_swap` rerun) | Untouched False-`ABSENT` |
| --- | --- | --- | --- |
| `paint_over` | `4/5` (`1` `ABSENT`, `3` `UNCERTAIN`) | — | `0/49` |
| `local_blur` | `5/5` (`4` `ABSENT`, `1` `UNCERTAIN`) | — | `2/49` (adjacent blurred ring) |
| `sibling_swap` | **`4/5`** (`80.0%`: `3` `POSSIBLE_SWAP` + `1` `CONTENT_MISMATCH`) | **`4/5`** (`80.0%`: `3` `DINO_OUTLIER + POSSIBLE_SWAP` + `1` `CONTENT_MISMATCH`) | `0/49` (both) |
| **Total (Torch-Free)** | **`13/15` (`86.7%`)** | **`4/5` (`80.0%` swap-only)** | **`2/147` (`1.36%`)** |

> [!TIP]
> With `--use-dino` (`vit_small_patch14_dinov2.lvd142m`), clean `root/BG_00.png` reaches **`14/14` (`100.0%`)** `VISIBLE` `PRESENT` (`0` `ABSENT`, `0` `UNCERTAIN`), and clean `TestCase2/BG_00.png` yields `5/8` `PRESENT`, `0` `ABSENT`, `3` `UNCERTAIN`.

---

## Assumptions, Calibration Disclosure & Limits

> [!IMPORTANT]
> Read these calibration boundaries before generalizing metrics to new assemblies.

1. **Viewpoint assumption:** S2 fits a 2D homography (`h_plausible` + absolute quality gates) and assumes the inspection photo is captured from approximately the CAD render viewpoint. All 5 dataset images satisfy this; an arbitrary-viewpoint photo terminates with `FAILED` (`exit code 2`) rather than emitting confident verdicts.
2. **In-sample vs. LOCO disclosure:** `root/BG_00.png` and its synthetic ablations were used for M4/M9 calibration (so `root/BG_00.png` `92.9%` coverage, `TestImage`, `TestImage2`, and `TestImage3` metrics are **in-sample**). On `TestImage3`, swapped/mismatched fasteners (`7, 25`) are **caught by `HIGH_RESIDUAL`, not by swap detection**. `TestCase2/BG_00.png` (`6/8` `PRESENT`, `2/2` empty holes flagged `SIBLING_SPLIT`) is evaluated under frozen `root`-derived defaults (**LOCO Fold A**), though its structural layout also informed C1–C5 in v2.1; **LOCO Fold B** (`10/14` on `root`) tests independent `TestCase2`-derived stratified `null_z` floors. True out-of-distribution generalization requires **2–3 unseen assemblies**.
3. **Optional `exclude_bottom_frac`:** Disabled by default (`0.0`); the earlier `0.18` setting was specific to the base block/cushion in these two scenes.
4. **Parent-surface decoy assumption:** Hard-negative and bare-surface decoy sampling assumes a large coherent parent surface exists; assemblies with small or heavily textured parent surfaces may exhibit higher `null_z` variance.
5. **Speckle guard & small sample size:** `S1` marks `16/32` (`root`) and `21/32` (`TestCase2`) parts non-visible using thresholds calibrated from these two cases (`part_audit.csv`), leaving `< 15` scored parts per image.
6. **Swap blind spot in 2-populated-member groups (`Bolts_M8` `pid=28`):** On `TestCase2` (`Bolts_M8` has `2` empty holes and only `2` fitted bolts), replacing `pid=28` with a synthetic square disc evaded both torch-free and `--use-dino` swap checks (`4/5` total) because only 1 other fitted bolt remained to anchor the group median.

---

## Repository Structure

```text
.
├── ARCHITECTURE.md                  # Problem 2: 4-stage sub-mm CAD metrology architecture
├── README.md                        # Project overview, benchmarks & calibration disclosure
├── pyproject.toml                   # Package configuration & pytest settings
├── requirements.txt                 # Exact torch-free pinned core dependencies
├── requirements-extra.txt           # Optional deep-learning extras (LoFTR / DINOv2)
├── docs/
│   └── decisions.md                 # Concise engineering decision log
├── scripts/
│   ├── audit_dataset.py             # M0 dataset audit utility
│   ├── benchmark_registration.py    # Registration cascade & SIFT diagnostic benchmark
│   └── validate_loco.py             # LOCO Fold A/B & synthetic ablation suite
├── src/cad_inspect/
│   ├── __main__.py / cli.py         # CLI entry point (run, run-all)
│   ├── config.py                    # Centralized Pydantic v2 InspectConfig (no magic numbers)
│   ├── schemas.py                   # Strict Pydantic data & report schemas
│   ├── loader.py / part_map.py      # S0 case discovery, alpha guard & JSON normalization
│   ├── mask_utils.py                # Mask decoding, S1 fragmented-mask guard & contour warps
│   ├── preprocess.py                # Gradient maps & resolution-scaled edge tolerance/sigma
│   ├── register.py                  # S2 gated registration cascade & absolute quality gates
│   ├── refine.py                    # S3 native-resolution anchored local offset refinement
│   ├── verify.py                    # S4 decoy null, S_content, sibling split/MAD & DINOv2
│   ├── report.py                    # S5 overlay rendering, JSON/CSV serialization
│   └── pipeline.py                  # End-to-end deterministic orchestration & error isolation
└── tests/                           # 42-test unit & determinism suite
```

---

## Tests & Diagnostics

```bash
# Run full unit, pipeline & determinism test suite (42 passed)
pytest -v

# Run registration cascade benchmark across all 5 images
python scripts/benchmark_registration.py --data AI_sample_CAD --out outputs/benchmark

# Run LOCO validation, trade-off sweep & 15 synthetic ablations
python scripts/validate_loco.py --out-json outputs/validate_loco_torch_free.json
```
