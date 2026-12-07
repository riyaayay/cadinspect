"""Pipeline orchestration (implemented progressively across M1-M5)."""

from __future__ import annotations

from pathlib import Path

from cad_inspect.config import InspectConfig


def run_case(
    data_dir: Path,
    out_dir: Path,
    config: InspectConfig,
    cad_path: Path | None = None,
    mask_path: Path | None = None,
    json_path: Path | None = None,
    real_paths: list[Path] | None = None,
    init_h_path: Path | None = None,
    anchors_path: Path | None = None,
) -> int:
    """Run inspection on a single CAD case."""
    raise NotImplementedError("run_case is implemented in M4/M5.")


def run_all(
    data_dir: Path,
    out_dir: Path,
    config: InspectConfig,
    init_h_path: Path | None = None,
    anchors_path: Path | None = None,
) -> int:
    """Run inspection across all discovered cases in data_dir."""
    raise NotImplementedError("run_all is implemented in M4/M5.")
