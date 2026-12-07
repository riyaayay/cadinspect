# Design & Implementation Decisions

- Added `pyproject.toml` with `src` layout and `pytest.ini_options` (`pythonpath = ["src"]`) so `python -m cad_inspect` and `pytest` work cleanly after `pip install -r requirements.txt`.
- Represented `AlignmentResult.exclusion_zone` as a typed `ExclusionZone(bottom_frac, y_min, y_max)` dict/model in `schemas.py` so both the configured fraction and pixel bounds are auditable.
- Added `scripts/audit_dataset.py` as the M0 dataset audit script referenced in Section 0 and Section 12 of the plan.
- Clustered sibling groups per normalized name using adjacent sorted `log2(anchor_area)` gaps <= `sibling_area_bucket_width` (1.0), keeping natural groups like `large_washer_1..5` together while separating smaller occluded fasteners (`3107`/`5565` px vs `20k–31k` px).
- Normalized part names by stripping repeated separator-prefixed trailing numeric suffixes (`[\s._-]+\d+$`, e.g. `_1.019`, `_5`) before lowercasing and removing separators, so CAD export names like `hex nut style 1 gradeab_iso-7_BRep_1.019` group cleanly without stripping size tokens like `M8`/`M10`.
- Downscaled registration inputs in S2 (`register.py`) to `reg_max_long_side=1024` before running pyramid ECC (`0.25 -> 0.5 -> 1.0`) and GrabCut/multi-start seeding, then rescaled `H` back to native coordinates (`S_inv @ H_work @ S`) per Section 3 ("register coarse, verify at native resolution"); smoothed Sobel gradients for ECC/NCC use `grad_sigma=1.5` at that working scale while `chamfer_px` is evaluated at native resolution.
