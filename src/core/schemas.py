"""Shared, serializable contracts used by every pipeline stage.

The contracts deliberately carry the data-source and fallback state so that a
synthetic result or an optional-dependency fallback cannot be mistaken for a
validated clinical result.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

DataSource = Literal["SYNTHETIC_PHANTOM", "REAL_SCAN"]
StageStatus = Literal["pending", "running", "succeeded", "failed", "skipped"]


class ImageMetadata(BaseModel):
    """Spatial metadata required to interpret a 3-D image volume."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    shape: tuple[PositiveInt, PositiveInt, PositiveInt]
    spacing_mm: tuple[PositiveFloat, PositiveFloat, PositiveFloat]
    origin_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    direction: tuple[float, float, float, float, float, float, float, float, float] = (
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
    )
    coordinate_system: str = "LPS"
    modality: str | None = None
    sequence: str | None = None
    source_path: str | None = None


class ArtifactRef(BaseModel):
    """Reference to an artifact persisted in a case workspace."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    path: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    sha256: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class StageResult(BaseModel):
    """Stable result envelope returned by every processing stage."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    stage_name: str = Field(min_length=1)
    status: StageStatus = "pending"
    data_source: DataSource
    fallback_used: bool = False
    fallback_reason: str | None = None
    parameter_hash: str | None = None
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    finished_at: datetime | None = None
    artifacts: list[ArtifactRef] = Field(default_factory=list)
    metrics: dict[str, float | int | str | bool | None] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None

    @model_validator(mode="after")
    def validate_fallback_and_status(self) -> StageResult:
        if self.fallback_used and not self.fallback_reason:
            raise ValueError("fallback_reason is required when fallback_used is true")
        if self.status == "failed" and not self.error:
            raise ValueError("error is required when status is failed")
        if self.status == "succeeded" and self.error:
            raise ValueError("succeeded stages cannot contain an error")
        return self

    def complete(self, *, status: StageStatus = "succeeded") -> StageResult:
        """Return a completed copy with a UTC finish time."""

        return self.model_copy(update={"status": status, "finished_at": datetime.now(UTC)})
