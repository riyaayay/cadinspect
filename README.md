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
- `--exclude-bottom FRAC`: override bottom silhouette exclusion fraction (default `0.18`).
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
- `debug/alignment.png`: CAD scoring band, exclusion line, aligned overlay, and candidate table.
- `report.json`: deterministic inspection report listing **all 32 parts** with verdicts, sub-scores, null percentiles, sibling z-scores, flags, and reasons (no timestamps).
- `summary.csv`: tabular per-part summary.
- `run_meta.json`: execution timestamp, environment versions, and loader warnings (e.g., `alpha < 255` dropped).

## Pipeline Summary (S0–S5)

1. **S0 Loader & Part Map:** Discovers inputs (`explicit > drive > generic`), drops PNG alpha (warning if any pixel `< 255`), decodes 24-bit R-channel-only BMP / grayscale / RGB palette / 16-bit masks, and normalizes flexible JSON schemas regardless of mismatched top-level keys.
2. **S1 Fragmented-Mask Guard:** Dilates each stencil ID by width-scaled ellipse `r_merge` (8 px at 4032 wide), weights clusters by original pixels, extracts a stable anchor cluster, and classifies parts into `VISIBLE`, `TINY`, `SPECKLE`, or `NOT_VISIBLE`.
3. **S2 Gated Registration Cascade:** Evaluates `identity` → `ecc_tight` (coarse working-scale `1024 px` Sobel pyramid `0.25 -> 0.5 -> 1.0` inside the silhouette band minus bottom exclusion zone and `SPECKLE` pixels) → `silhouette_init+ecc` (GrabCut or multi-start ECC contingency) → manual rescue. Fails safely (`exit code 2`, all `VISIBLE`/`TINY` verdicts capped to `UNCERTAIN`) if no candidate passes `h_plausible` and improvement gates.
4. **S3 Native Warp & Anchored Refinement:** Warps the ID mask at native resolution with `INTER_NEAREST` (plus contour-based `perspectiveTransform` + `fillPoly` for `TINY` parts) and searches local offset `t_k in [-r_k, r_k]^2` around each part's anchor centroid.
5. **S4 Presence Engine:** Scores `S_edge` and `S_struct` (+ optional `S_emb`) on the part's visible region, calibrates against `K = 32` bare-surface null decoys (Test A), and evaluates sibling-group modified MAD z-scores (Test B; rank-only `WEAK_GROUP` for size 3).
6. **S5 Deterministic Reports:** Uses fixed seeds and single-threaded OpenCV reductions so `report.json`, `summary.csv`, and all PNGs are byte-identical across runs.

## Tier 2 Registration Experiment & Benchmark

Reproducible via:

```bash
python scripts/benchmark_registration.py --data AI_sample_CAD --out outputs/benchmark
```

| Case / Image | Selected | Identity (Chamfer / GradNCC) | `ecc_tight` (Chamfer / GradNCC / ECC_CC) | GrabCut+ECC (Chamfer / ECC_CC) | Multistart+ECC (Chamfer / ECC_CC) | SIFT Diag Inliers |
| --- | --- | --- | --- | --- | --- | --- |
| `root / BG_00.png` | `ecc_tight` | 11.47 px / 0.300 | 10.41 px / 0.423 / 0.457 | 10.44 px / 0.448 | 10.41 px / 0.457 | 4 (`h_plausible=False`) |
| `root / BG_00_TestImage.png` | `ecc_tight` | 21.76 px / 0.289 | 19.74 px / 0.413 / 0.445 | 19.74 px / 0.445 | 19.74 px / 0.445 | 0 |
| `root / BG_00_TestImage2.png` | `ecc_tight` | 11.52 px / 0.296 | 11.01 px / 0.423 / 0.456 | 11.08 px / 0.445 | 11.01 px / 0.456 | 4 (`h_plausible=False`) |
| `root / BG_00_TestImage3.png` | `ecc_tight` | 16.64 px / 0.299 | 15.33 px / 0.423 / 0.457 | 15.33 px / 0.453 | 15.33 px / 0.457 | 4 (`h_plausible=False`) |
| `TestCase2 / BG_00.png` | `ecc_tight` | 12.13 px / 0.359 | 7.01 px / 0.685 / 0.704 | 7.01 px / 0.703 | 7.01 px / 0.704 | 0 |

**Tier 2 decision:** Both GrabCut silhouette-moments initialization and multi-start ECC (`0.125` scale grid) converge cleanly when seeded at working scale (`1024 px`). `register.py` defaults to `tier2_mode="auto"`, trying GrabCut first and falling back to multi-start ECC if foreground segmentation fails on cluttered backgrounds such as the patterned bedspread.

## Results Summary & Known Limits

- **Negative control (`root / BG_00.png`):** `14 / 14` (`100.0%`) `VISIBLE` parts classified `PRESENT`, `0` `ABSENT` (`15` total `PRESENT` including `TINY` `M10_nuts_2`, `1` `UNCERTAIN` `TINY` `M8_nuts_4`, `16` `NOT_VISIBLE_IN_CAD`).
- **`root / BG_00_TestImage.png`:** Retouched top-right fastener (`large_washer_1` id `10`, `hex nut ...021` id `24`) detected as **`ABSENT`** (`2` `ABSENT`, `12` `PRESENT`, `2` `UNCERTAIN`, `16` `NOT_VISIBLE_IN_CAD`).
- **`root / BG_00_TestImage2.png`:** Re-composited top-right fastener detected as **`PRESENT`** (`15` `PRESENT`, `0` `ABSENT`, `1` `UNCERTAIN`, `16` `NOT_VISIBLE_IN_CAD`).

**Known limits (torch-free 2D edge/gradient baseline, thresholds frozen on `BG_00.png` + synthetic ablations without tuning on test images):**
1. **Empty threaded holes (`TestCase2/BG_00.png`):** When a bolt is missing and leaves an open circular hole (`Bolts_M8_1`, `Bolts_M8_2`), the hole's sharp rim produces partial boundary overlap against bare-plate decoys (`S_edge` ~ `0.17–0.18` vs `0.37–0.39` for fitted bolts), and because 2 of 4 bolts in `boltsm8_b0` are empty, the sibling median sits midway between fitted and empty (`|z| <= 1.44`), so `Bolts_M8_1/2` still score above bare metal in Test A. Detecting empty holes vs fitted 3D bolt heads reliably requires semantic embeddings (`--use-dino`) or depth/3D cues (Problem 2).
2. **High-contrast scribbled patches (`BG_00_TestImage3.png`):** Replacing a fastener with a circular textured/scribbled patch of similar radius creates synthetic edges near the CAD contour (`S_edge` ~ `0.13`), which is not flagged as missing by edge/gradient density alone.
3. **`SPECKLE` thresholds:** `coherence_min = 0.6`, `anchor_min_tiny = 30`, and `anchor_min_visible = 150` were set from the two-case `part_audit.csv` review; inspect `part_audit.csv` before applying unchanged to new CAD assemblies.
4. **No test-set ground-truth labels:** Only visual human expectations (`tests/expected/`) and the negative control (`BG_00.png`) exist; precision/recall percentages are not claimed beyond the observed counts and confidences.

## Tests

```bash
pytest -v
```
