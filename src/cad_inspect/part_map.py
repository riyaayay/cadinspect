"""Flexible JSON part map parser and sibling-group normalizer (S0/S1)."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from cad_inspect.config import InspectConfig
from cad_inspect.schemas import PartSpec

_TRAILING_DIGITS_RE = re.compile(r"[\s._-]+\d+$")
_SEPARATORS_RE = re.compile(r"[\s._-]+")


def normalize_part_name(name: str) -> str:
    """Normalize part name: lowercase, strip trailing index digits and separators."""
    s = name.strip()
    while True:
        new_s = _TRAILING_DIGITS_RE.sub("", s)
        if new_s == s or not new_s:
            break
        s = new_s
    return _SEPARATORS_RE.sub("", s.lower())


def _parse_rgb_key(key: str) -> tuple[int, int, int] | None:
    """Parse hex (`#RRGGBB`, `0xRRGGBB`) or RGB triplet (`[R,G,B]`, `R,G,B`) key."""
    s = key.strip()
    if s.startswith("#") and len(s) == 7:
        try:
            return (int(s[1:3], 16), int(s[3:5], 16), int(s[5:7], 16))
        except ValueError:
            return None
    if s.lower().startswith("0x") and len(s) == 8:
        try:
            return (int(s[2:4], 16), int(s[4:6], 16), int(s[6:8], 16))
        except ValueError:
            return None
    cleaned = s.lstrip("[(").rstrip("])")
    parts = [p.strip() for p in cleaned.split(",")]
    if len(parts) == 3 and all(p.isdigit() for p in parts):
        rgb = (int(parts[0]), int(parts[1]), int(parts[2]))
        if all(0 <= c <= 255 for c in rgb):
            return rgb
    return None


def _extract_rgb_from_entry(entry: dict[str, Any]) -> tuple[int, int, int] | None:
    """Extract optional RGB palette triplet from a part entry dict."""
    for field in ("Color", "color", "RGB", "rgb", "Hex", "hex"):
        if field not in entry:
            continue
        val = entry[field]
        if isinstance(val, (list, tuple)) and len(val) == 3:
            return (int(val[0]), int(val[1]), int(val[2]))
        if isinstance(val, str):
            parsed = _parse_rgb_key(val)
            if parsed is not None:
                return parsed
    return None


def _select_payload(data: Any, expected_mask_name: str | None) -> tuple[Any, list[str]]:
    """Select the part mapping payload from top-level JSON, handling wrong top keys."""
    warnings: list[str] = []
    if isinstance(data, list):
        return data, warnings
    if not isinstance(data, dict) or not data:
        raise ValueError("Part map JSON must be a non-empty object or list.")

    sample_val = next(iter(data.values()))
    if not isinstance(sample_val, list):
        return data, warnings

    if expected_mask_name and expected_mask_name in data:
        return data[expected_mask_name], warnings

    first_key = next(iter(data.keys()))
    if expected_mask_name and first_key != expected_mask_name:
        warnings.append(
            f"JSON top key '{first_key}' does not match mask filename '{expected_mask_name}'; "
            "mapping parts by StencilValue."
        )
    return data[first_key], warnings


def load_part_map(
    json_path: Path,
    expected_mask_name: str | None = None,
) -> tuple[list[PartSpec], dict[tuple[int, int, int], int], list[str]]:
    """Parse part map JSON (UTF-8 BOM / CRLF safe) into PartSpec list and RGB palette map."""
    raw_text = json_path.read_text(encoding="utf-8-sig")
    data = json.loads(raw_text)
    payload, warnings = _select_payload(data, expected_mask_name)

    parts: list[PartSpec] = []
    palette_map: dict[tuple[int, int, int], int] = {}
    seen_ids: set[int] = set()

    if isinstance(payload, list):
        for idx, item in enumerate(payload):
            if not isinstance(item, dict):
                raise ValueError(f"Expected dict entry at index {idx} in {json_path}")
            if "StencilValue" in item:
                pid = int(item["StencilValue"])
            elif "part_id" in item:
                pid = int(item["part_id"])
            elif "id" in item:
                pid = int(item["id"])
            else:
                raise ValueError(f"Missing StencilValue/part_id in entry {item}")
            if pid in seen_ids:
                raise ValueError(f"Duplicate StencilValue/part_id {pid} in {json_path}")
            seen_ids.add(pid)
            name = str(item.get("Name") or item.get("name") or f"part_{pid}")
            node_id = int(item.get("NodeId", item.get("node_id", 0)))
            rgb = _extract_rgb_from_entry(item)
            if rgb is not None:
                palette_map[rgb] = pid
            parts.append(PartSpec(part_id=pid, name=name, node_id=node_id))
    elif isinstance(payload, dict):
        next_auto_id = 1
        for raw_key, val in payload.items():
            key_str = str(raw_key).strip()
            rgb = _parse_rgb_key(key_str)
            if isinstance(val, dict):
                name = str(val.get("Name") or val.get("name") or key_str)
                node_id = int(val.get("NodeId", val.get("node_id", 0)))
                if "StencilValue" in val:
                    pid = int(val["StencilValue"])
                elif "part_id" in val:
                    pid = int(val["part_id"])
                elif key_str.lstrip("-").isdigit():
                    pid = int(key_str)
                else:
                    while next_auto_id in seen_ids:
                        next_auto_id += 1
                    pid = next_auto_id
                    next_auto_id += 1
                if rgb is None:
                    rgb = _extract_rgb_from_entry(val)
            else:
                name = str(val)
                node_id = 0
                if key_str.lstrip("-").isdigit():
                    pid = int(key_str)
                else:
                    while next_auto_id in seen_ids:
                        next_auto_id += 1
                    pid = next_auto_id
                    next_auto_id += 1
            if pid in seen_ids:
                raise ValueError(f"Duplicate StencilValue/part_id {pid} in {json_path}")
            seen_ids.add(pid)
            if rgb is not None:
                palette_map[rgb] = pid
            parts.append(PartSpec(part_id=pid, name=name, node_id=node_id))
    else:
        raise ValueError(f"Unsupported JSON payload structure in {json_path}")

    return parts, palette_map, warnings


def assign_sibling_groups(parts: list[PartSpec], config: InspectConfig) -> list[PartSpec]:
    """Assign `sibling_group` keys by normalized name + log2 anchor-area clustering."""
    by_norm: dict[str, list[tuple[int, float]]] = {}
    for idx, p in enumerate(parts):
        if p.anchor_area <= 0:
            continue
        norm = normalize_part_name(p.name)
        by_norm.setdefault(norm, []).append((idx, math.log2(float(p.anchor_area))))

    group_by_idx: dict[int, str] = {}
    tol = config.sibling_area_bucket_width
    for norm, items in by_norm.items():
        items_sorted = sorted(items, key=lambda t: t[1])
        cluster_id = 0
        prev_log = items_sorted[0][1]
        for idx, log_a in items_sorted:
            if (log_a - prev_log) > tol:
                cluster_id += 1
            group_by_idx[idx] = f"{norm}_b{cluster_id}"
            prev_log = log_a

    return [
        p.model_copy(update={"sibling_group": group_by_idx.get(idx)})
        for idx, p in enumerate(parts)
    ]
