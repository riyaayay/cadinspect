"""Case discovery, file reading, RGBA alpha drop, and CaseBundle validation (S0/S1)."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from cad_inspect.config import InspectConfig
from cad_inspect.mask_utils import analyze_part_masks, decode_id_mask
from cad_inspect.part_map import load_part_map
from cad_inspect.schemas import CaseBundle, NamingScheme

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load_bgr_drop_alpha(img_path: Path) -> tuple[np.ndarray, str | None]:
    """Read image as BGR uint8, dropping alpha channel and warning if any pixel has alpha < 255."""
    raw = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")
    warning: str | None = None
    if raw.ndim == 2:
        return cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR), None
    if raw.shape[2] == 4:
        alpha = raw[:, :, 3]
        n_transparent = int(np.count_nonzero(alpha < 255))
        if n_transparent > 0:
            warning = (
                f"{img_path.name} has {n_transparent} pixel(s) with alpha < 255; "
                "alpha channel dropped on load."
            )
        return raw[:, :, :3].copy(), warning
    return raw[:, :, :3].copy(), None


def _is_image_file(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in _IMAGE_EXTS


def discover_case_files(
    data_dir: Path,
    cad_path: Path | None = None,
    mask_path: Path | None = None,
    json_path: Path | None = None,
    real_paths: list[Path] | None = None,
) -> tuple[Path, Path, Path, list[Path], NamingScheme]:
    """Discover CAD, mask, JSON, and real images using explicit -> drive -> generic priority."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Case directory does not exist: {data_dir}")

    all_files = sorted(p for p in data_dir.iterdir() if p.is_file())
    images = [p for p in all_files if _is_image_file(p)]

    explicit_all = all(x is not None for x in (cad_path, mask_path, json_path, real_paths))
    explicit_any = any(x is not None for x in (cad_path, mask_path, json_path, real_paths))

    drive_cad = data_dir / "FG_00.png"
    drive_mask = data_dir / "Mask_00_00.bmp"
    is_drive = drive_cad.is_file() or drive_mask.is_file()

    if explicit_all:
        scheme: NamingScheme = "explicit"
    elif is_drive:
        scheme = "explicit" if explicit_any else "drive"
    else:
        scheme = "explicit" if explicit_any else "generic"

    if cad_path is None:
        if drive_cad.is_file():
            cad_path = drive_cad
        else:
            cands = [p for p in images if "_cad" in p.stem.lower() or p.stem.lower().startswith("cad")]
            if len(cands) != 1:
                raise FileNotFoundError(
                    f"Expected exactly 1 CAD image in {data_dir}, found {len(cands)}: {[c.name for c in cands]}"
                )
            cad_path = cands[0]

    if mask_path is None:
        if drive_mask.is_file():
            mask_path = drive_mask
        else:
            cands = [p for p in images if "_mask" in p.stem.lower() or p.stem.lower().startswith("mask")]
            if len(cands) > 1:
                raise ValueError(
                    f"Ambiguous mask files in {data_dir}: {[c.name for c in cands]}"
                )
            if len(cands) == 0:
                raise FileNotFoundError(f"No mask image found in {data_dir}")
            mask_path = cands[0]

    if json_path is None:
        drive_json = data_dir / "0000.json"
        if drive_json.is_file():
            json_path = drive_json
        else:
            jsons = [p for p in all_files if p.suffix.lower() == ".json"]
            if len(jsons) != 1:
                raise FileNotFoundError(
                    f"Expected exactly 1 JSON part map in {data_dir}, found {len(jsons)}"
                )
            json_path = jsons[0]

    if real_paths is None:
        if is_drive:
            reals = sorted(
                p for p in images if p.stem.startswith("BG_00") and p.resolve() != cad_path.resolve()
            )
        else:
            reals = sorted(
                p
                for p in images
                if ("_real" in p.stem.lower() or p.stem.lower().startswith("real"))
                and p.resolve() != cad_path.resolve()
                and p.resolve() != mask_path.resolve()
            )
        if not reals:
            raise FileNotFoundError(f"No real images found in {data_dir}")
        real_paths = reals

    for req in [cad_path, mask_path, json_path, *real_paths]:
        if not req.is_file():
            raise FileNotFoundError(f"Required input file does not exist: {req}")

    return cad_path, mask_path, json_path, list(real_paths), scheme


def load_case_bundle(
    data_dir: Path,
    config: InspectConfig,
    cad_path: Path | None = None,
    mask_path: Path | None = None,
    json_path: Path | None = None,
    real_paths: list[Path] | None = None,
    case_id: str | None = None,
) -> tuple[CaseBundle, np.ndarray, np.ndarray, dict[tuple[int, int, int], int]]:
    """Load and validate a CaseBundle plus CAD BGR image and uint16 ID map."""
    cad_p, mask_p, json_p, real_ps, scheme = discover_case_files(
        data_dir=data_dir,
        cad_path=cad_path,
        mask_path=mask_path,
        json_path=json_path,
        real_paths=real_paths,
    )
    warnings: list[str] = []

    cad_bgr, cad_warn = load_bgr_drop_alpha(cad_p)
    if cad_warn:
        warnings.append(cad_warn)

    for rp in real_ps:
        _, real_warn = load_bgr_drop_alpha(rp)
        if real_warn:
            warnings.append(real_warn)

    parts, palette_map, json_warnings = load_part_map(json_p, expected_mask_name=mask_p.name)
    warnings.extend(json_warnings)

    id_map, _, mask_warnings = decode_id_mask(mask_p, palette_map=palette_map)
    warnings.extend(mask_warnings)

    cad_h, cad_w = cad_bgr.shape[:2]
    mask_h, mask_w = id_map.shape[:2]
    if (cad_w, cad_h) != (mask_w, mask_h):
        raise ValueError(
            f"CAD image size {(cad_w, cad_h)} does not match mask size {(mask_w, mask_h)}."
        )

    known_ids = {p.part_id for p in parts} | {0}
    present_ids = {int(v) for v in np.unique(id_map)}
    unmapped = sorted(present_ids - known_ids)
    if unmapped:
        warnings.append(f"Mask contains unmapped StencilValue IDs not in JSON: {unmapped}")

    analyzed_parts = analyze_part_masks(id_map, parts, config)
    resolved_case_id = case_id or ("root" if data_dir.name == "AI_sample_CAD" else data_dir.name)

    bundle = CaseBundle(
        case_id=resolved_case_id,
        cad_path=str(cad_p),
        mask_path=str(mask_p),
        json_path=str(json_p),
        real_paths=[str(p) for p in real_ps],
        image_size=(cad_w, cad_h),
        naming_scheme=scheme,
        parts=analyzed_parts,
        warnings=warnings,
    )
    return bundle, cad_bgr, id_map, palette_map


def discover_all_cases(data_dir: Path) -> list[tuple[str, Path]]:
    """Find root case and any immediate child subdirectories containing a case."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")

    cases: list[tuple[str, Path]] = []
    try:
        discover_case_files(data_dir)
        cases.append(("root", data_dir))
    except FileNotFoundError:
        pass

    for sub in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        try:
            discover_case_files(sub)
            cases.append((sub.name, sub))
        except FileNotFoundError:
            continue

    if not cases:
        raise FileNotFoundError(f"No valid CAD cases discovered under {data_dir}")
    return cases


def write_part_audit_csv(bundle: CaseBundle, out_path: Path) -> None:
    """Emit S1 `part_audit.csv` with every PartSpec field for human review."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "part_id",
        "name",
        "node_id",
        "pixel_area",
        "largest_cc_area",
        "n_components",
        "bbox_full",
        "anchor_area",
        "anchor_centroid",
        "anchor_bbox",
        "coherence",
        "visibility_class",
        "sibling_group",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for p in bundle.parts:
            writer.writerow(
                {
                    "part_id": p.part_id,
                    "name": p.name,
                    "node_id": p.node_id,
                    "pixel_area": p.pixel_area,
                    "largest_cc_area": p.largest_cc_area,
                    "n_components": p.n_components,
                    "bbox_full": p.bbox_full,
                    "anchor_area": p.anchor_area,
                    "anchor_centroid": (
                        f"({p.anchor_centroid[0]:.1f}, {p.anchor_centroid[1]:.1f})"
                        if p.anchor_centroid is not None
                        else None
                    ),
                    "anchor_bbox": p.anchor_bbox,
                    "coherence": f"{p.coherence:.4f}",
                    "visibility_class": p.visibility_class,
                    "sibling_group": p.sibling_group,
                }
            )
