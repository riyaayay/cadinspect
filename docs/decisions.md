# Design & Implementation Decisions

- Added `pyproject.toml` with `src` layout and `pytest.ini_options` (`pythonpath = ["src"]`) so `python -m cad_inspect` and `pytest` work cleanly after `pip install -r requirements.txt`.
- Represented `AlignmentResult.exclusion_zone` as a typed `ExclusionZone(bottom_frac, y_min, y_max)` dict/model in `schemas.py` so both the configured fraction and pixel bounds are auditable.
- Added `scripts/audit_dataset.py` as the M0 dataset audit script referenced in Section 0 and Section 12 of the plan.
