"""Pydantic v2 data contracts for VizExperts CAD Inspect (Section 10)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

VisibilityClass = Literal["VISIBLE", "TINY", "SPECKLE", "NOT_VISIBLE"]
Verdict = Literal["PRESENT", "ABSENT", "UNCERTAIN", "NOT_VISIBLE_IN_CAD"]
AlignmentStatus = Literal["OK", "DEGRADED", "FAILED"]
NamingScheme = Literal["drive", "generic", "explicit"]


class PartSpec(BaseModel):
    """Per-part geometry, anchor cluster, and visibility metadata from S0/S1."""

    part_id: int
    name: str
    node_id: int = 0
    pixel_area: int = 0
    largest_cc_area: int = 0
    n_components: int = 0
    bbox_full: tuple[int, int, int, int] | None = None
    anchor_area: int = 0
    anchor_centroid: tuple[float, float] | None = None
    anchor_bbox: tuple[int, int, int, int] | None = None
    coherence: float = 0.0
    visibility_class: VisibilityClass = "NOT_VISIBLE"
    sibling_group: str | None = None


class CaseBundle(BaseModel):
    """Validated bundle of inputs and S0/S1 part specifications for one CAD case."""

    case_id: str
    cad_path: str
    mask_path: str
    json_path: str
    real_paths: list[str]
    image_size: tuple[int, int]  # (width, height)
    naming_scheme: NamingScheme
    parts: list[PartSpec]
    warnings: list[str] = Field(default_factory=list)

    @field_validator("real_paths")
    @classmethod
    def _require_real_paths(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("CaseBundle requires at least one real image path.")
        return v

    @field_validator("image_size")
    @classmethod
    def _validate_image_size(cls, v: tuple[int, int]) -> tuple[int, int]:
        if v[0] <= 0 or v[1] <= 0:
            raise ValueError(f"Invalid image_size {v}; width and height must be positive.")
        return v

    @model_validator(mode="after")
    def _validate_unique_part_ids(self) -> CaseBundle:
        seen: set[int] = set()
        dups: list[int] = []
        for p in self.parts:
            if p.part_id in seen:
                dups.append(p.part_id)
            seen.add(p.part_id)
        if dups:
            raise ValueError(f"Duplicate part_id values in CaseBundle: {sorted(set(dups))}")
        return self


class CandidateScore(BaseModel):
    """Scoring record for a single registration candidate in S2."""

    name: str
    chamfer_px: float
    grad_ncc: float
    ecc_cc: float | None = None
    h_plausible: bool
    selected: bool = False
    H: list[list[float]]

    @field_validator("H")
    @classmethod
    def _validate_h_shape(cls, v: list[list[float]]) -> list[list[float]]:
        if len(v) != 3 or any(len(row) != 3 for row in v):
            raise ValueError("Homography matrix H must be 3x3.")
        return v


class ExclusionZone(BaseModel):
    """Bottom outlier exclusion zone within the CAD silhouette bounding box."""

    bottom_frac: float
    y_min: int
    y_max: int


class AlignmentResult(BaseModel):
    """Result of the S2 gated registration cascade."""

    candidates: list[CandidateScore]
    selected: str
    H: list[list[float]]
    status: AlignmentStatus
    confidence: float
    tiers_tried: list[str]
    exclusion_zone: ExclusionZone
    band_frac: float

    @field_validator("H")
    @classmethod
    def _validate_h_shape(cls, v: list[list[float]]) -> list[list[float]]:
        if len(v) != 3 or any(len(row) != 3 for row in v):
            raise ValueError("Homography matrix H must be 3x3.")
        return v


class PartInspectionResult(BaseModel):
    """Per-part inspection verdict, scores, and diagnostics from S3/S4."""

    part_id: int
    name: str
    verdict: Verdict
    score: float | None = None
    confidence: float
    sub_scores: dict[str, float] = Field(default_factory=dict)
    null_percentile: float | None = None
    null_z: float | None = None
    sibling_group: str | None = None
    sibling_z: float | None = None
    anchor_used: bool = False
    refine_offset_px: tuple[float, float] = (0.0, 0.0)
    refine_residual: float | None = None
    area_cad_px: int = 0
    area_real_px: int = 0
    bbox_real: tuple[int, int, int, int] | None = None
    flags: list[str] = Field(default_factory=list)
    reason: str = ""


class InspectionReport(BaseModel):
    """Top-level deterministic inspection report for one real image (S5)."""

    schema_version: str = "1.0.0"
    case_id: str
    real_image: str
    alignment: AlignmentResult
    parts: list[PartInspectionResult]
    summary: dict[str, int]
    artifacts: dict[str, str]
    config_snapshot: dict[str, Any]
