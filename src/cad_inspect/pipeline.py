"""Pipeline orchestration with per-image error isolation (S0-S5)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from cad_inspect.config import InspectConfig
from cad_inspect.loader import discover_all_cases, load_bgr_drop_alpha, load_case_bundle, write_part_audit_csv
from cad_inspect.refine import refine_parts
from cad_inspect.register import register_case
from cad_inspect.report import (
    render_alignment_debug_panel,
    render_overlays_and_side_by_side,
    write_inspection_outputs,
)
from cad_inspect.schemas import InspectionReport
from cad_inspect.verify import verify_parts


def _run_single_image(
    bundle,
    cad_bgr,
    id_map,
    real_path: Path,
    out_dir: Path,
    config: InspectConfig,
    init_h_path: Path | None = None,
    anchors_path: Path | None = None,
) -> tuple[InspectionReport, int]:
    real_bgr, _ = load_bgr_drop_alpha(real_path)
    alignment, cad_maps, real_maps = register_case(
        cad_bgr=cad_bgr,
        id_map=id_map,
        parts=bundle.parts,
        real_bgr=real_bgr,
        config=config,
        init_h_path=init_h_path,
        anchors_path=anchors_path,
    )
    warped_id_map, refined_states = refine_parts(
        id_map=id_map,
        parts=bundle.parts,
        alignment=alignment,
        real_maps=real_maps,
        config=config,
    )
    results = verify_parts(
        cad_bgr=cad_bgr,
        real_bgr=real_bgr,
        parts=bundle.parts,
        alignment=alignment,
        warped_id_map=warped_id_map,
        refined_states=refined_states,
        cad_maps=cad_maps,
        real_maps=real_maps,
        config=config,
    )
    img_out_dir = out_dir / bundle.case_id / real_path.stem
    debug_path = img_out_dir / "debug" / "alignment.png"
    render_alignment_debug_panel(
        cad_bgr=cad_bgr,
        real_bgr=real_bgr,
        cad_maps=cad_maps,
        alignment=alignment,
        refined_states=refined_states,
        out_path=debug_path,
    )
    vis_artifacts = render_overlays_and_side_by_side(
        cad_bgr=cad_bgr,
        real_bgr=real_bgr,
        id_map=id_map,
        warped_id_map=warped_id_map,
        parts=bundle.parts,
        results=results,
        refined_states=refined_states,
        out_dir=img_out_dir,
    )
    vis_artifacts["alignment_debug"] = "debug/alignment.png"
    report = write_inspection_outputs(
        bundle=bundle,
        real_image_path=real_path,
        alignment=alignment,
        results=results,
        artifacts=vis_artifacts,
        config=config,
        out_dir=img_out_dir,
    )
    exit_code = 2 if alignment.status == "FAILED" else 0
    return report, exit_code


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
    case_id: str | None = None,
) -> int:
    """Run inspection on a single CAD case."""
    cv2.setRNGSeed(config.seed)
    cv2.setNumThreads(1)
    cv2.setUseOptimized(False)
    bundle, cad_bgr, id_map, _ = load_case_bundle(
        data_dir=data_dir,
        config=config,
        cad_path=cad_path,
        mask_path=mask_path,
        json_path=json_path,
        real_paths=real_paths,
        case_id=case_id,
    )
    write_part_audit_csv(bundle, out_dir / bundle.case_id / "part_audit.csv")

    worst_code = 0
    for rp_str in bundle.real_paths:
        rp = Path(rp_str)
        try:
            report, code = _run_single_image(
                bundle=bundle,
                cad_bgr=cad_bgr,
                id_map=id_map,
                real_path=rp,
                out_dir=out_dir,
                config=config,
                init_h_path=init_h_path,
                anchors_path=anchors_path,
            )
            residuals = [p.refine_residual for p in report.parts if p.refine_residual is not None]
            med_res = f"{float(np.median(residuals)):.2f}px" if residuals else "-"
            print(
                f"[{bundle.case_id}/{rp.name}] align={report.alignment.selected} "
                f"({report.alignment.status}, conf={report.alignment.confidence:.2f}, med_res={med_res}) "
                f"summary={report.summary}",
                flush=True,
            )
            if code == 2:
                worst_code = 2
        except Exception as exc:
            print(f"[ERROR] {bundle.case_id}/{rp.name}: {exc}", flush=True)
            if worst_code == 0:
                worst_code = 1
    return worst_code


def run_all(
    data_dir: Path,
    out_dir: Path,
    config: InspectConfig,
    init_h_path: Path | None = None,
    anchors_path: Path | None = None,
) -> int:
    """Run inspection across all discovered cases in data_dir."""
    cases = discover_all_cases(data_dir)
    worst_code = 0
    for cid, cdir in cases:
        code = run_case(
            data_dir=cdir,
            out_dir=out_dir,
            config=config,
            init_h_path=init_h_path,
            anchors_path=anchors_path,
            case_id=cid,
        )
        if code == 2:
            worst_code = 2
        elif code != 0 and worst_code == 0:
            worst_code = code
    return worst_code
