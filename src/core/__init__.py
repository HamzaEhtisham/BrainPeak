"""Shared contracts and storage primitives for the pipeline."""

from .schemas import (
    ArtifactRef,
    DataSource,
    ImageMetadata,
    StageResult,
    StageStatus,
)

__all__ = [
    "ArtifactRef",
    "DataSource",
    "ImageMetadata",
    "StageResult",
    "StageStatus",
]
