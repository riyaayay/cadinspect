"""CLI entry point for VizExperts CAD Inspect."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cad_inspect.config import InspectConfig


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for `cad_inspect`."""
    parser = argparse.ArgumentParser(
        prog="cad_inspect",
        description="VizExperts CAD Inspect: CAD-to-real hardware presence inspection",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_common_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument("--data", type=Path, required=True, help="Dataset or case directory")
        p.add_argument("--out", type=Path, default=Path("outputs"), help="Output directory")
        p.add_argument("--exclude-bottom", type=float, default=None, help="Override bottom exclusion fraction")
        p.add_argument(
            "--speckle-policy",
            choices=["not_visible", "uncertain"],
            default=None,
            help="Policy for SPECKLE visibility class",
        )
        p.add_argument("--init-H", type=Path, default=None, help="Manual 3x3 homography JSON file")
        p.add_argument("--anchors", type=Path, default=None, help="Manual anchor point pairs JSON file")
        p.add_argument("--use-loftr", action="store_true", help="Enable optional LoFTR registration (requires extras)")
        p.add_argument("--use-dino", action="store_true", help="Enable optional DINOv2 embedding score (requires extras)")

    p_run = sub.add_parser("run", help="Run inspection on a single case")
    _add_common_flags(p_run)
    p_run.add_argument("--cad", type=Path, default=None, help="Explicit CAD image path")
    p_run.add_argument("--mask", type=Path, default=None, help="Explicit mask image path")
    p_run.add_argument("--json", type=Path, default=None, dest="json_path", help="Explicit JSON part map path")
    p_run.add_argument("--real", type=Path, nargs="+", default=None, help="Explicit real image path(s)")

    p_all = sub.add_parser("run-all", help="Discover and run inspection on all cases and real images")
    _add_common_flags(p_all)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and dispatch command."""
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = InspectConfig()
    if args.exclude_bottom is not None:
        cfg = cfg.model_copy(update={"exclude_bottom_frac": args.exclude_bottom})
    if args.speckle_policy is not None:
        cfg = cfg.model_copy(update={"speckle_policy": args.speckle_policy})
    if args.use_loftr:
        cfg = cfg.model_copy(update={"use_loftr": True})
    if args.use_dino:
        cfg = cfg.model_copy(update={"use_dino": True})

    from cad_inspect.pipeline import run_all, run_case

    if args.command == "run":
        return run_case(
            data_dir=args.data,
            out_dir=args.out,
            config=cfg,
            cad_path=args.cad,
            mask_path=args.mask,
            json_path=args.json_path,
            real_paths=args.real,
            init_h_path=args.init_H,
            anchors_path=args.anchors,
        )
    if args.command == "run-all":
        return run_all(
            data_dir=args.data,
            out_dir=args.out,
            config=cfg,
            init_h_path=args.init_H,
            anchors_path=args.anchors,
        )
    return 1


if __name__ == "__main__":
    sys.exit(main())
