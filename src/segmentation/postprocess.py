"""Connected-component cleanup and label-integrity checks."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from src.core.schemas import DataSource, StageResult
from src.segmentation.label_schema import TumorLabel


@dataclass(frozen=True, slots=True)
class PostprocessConfig:
    min_component_voxels: int = 10
    closing_radius_voxels: int = 1
    connectivity: int = 26

    def __post_init__(self) -> None:
        if self.min_component_voxels < 1:
            raise ValueError("min_component_voxels must be positive")
        if self.closing_radius_voxels < 0:
            raise ValueError("closing_radius_voxels cannot be negative")
        if self.connectivity not in {6, 18, 26}:
            raise ValueError("connectivity must be 6, 18, or 26")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, object]) -> PostprocessConfig:
        return cls(
            min_component_voxels=_as_int(mapping.get("min_component_voxels", 10)),
            closing_radius_voxels=_as_int(mapping.get("closing_radius_voxels", 1)),
            connectivity=_as_int(mapping.get("connectivity", 26)),
        )


@dataclass(slots=True)
class PostprocessResult:
    labels: np.ndarray
    label_counts: dict[int, int]
    stage_result: StageResult


def _as_int(value: object) -> int:
    if not isinstance(value, (str, int, float)):
        raise TypeError(f"expected an integer-compatible value, received {type(value).__name__}")
    return int(value)


def _structure(connectivity: int) -> np.ndarray:
    return ndimage.generate_binary_structure(3, {6: 1, 18: 2, 26: 3}[connectivity])


def _sphere(radius: int) -> np.ndarray:
    if radius == 0:
        return np.ones((1, 1, 1), dtype=bool)
    coordinates = np.arange(-radius, radius + 1)
    zz, yy, xx = np.meshgrid(coordinates, coordinates, coordinates, indexing="ij")
    return (xx * xx + yy * yy + zz * zz <= radius * radius).astype(bool)


def postprocess_labels(
    labels: np.ndarray,
    brain_mask: np.ndarray,
    config: PostprocessConfig,
    *,
    data_source: DataSource,
) -> PostprocessResult:
    """Clean labels 1/2/3 while preserving exclusive labels inside the brain."""

    input_labels = np.asarray(labels)
    brain = np.asarray(brain_mask, dtype=bool)
    if input_labels.ndim != 3:
        raise ValueError("post-processing requires a 3-D label map")
    if input_labels.shape != brain.shape:
        raise ValueError("brain_mask shape must match label map shape")
    if not np.issubdtype(input_labels.dtype, np.integer):
        raise TypeError("post-processing requires an integer label map")
    if np.any(~np.isin(input_labels, tuple(int(label) for label in TumorLabel))):
        raise ValueError("label map contains unsupported IDs; expected only 0, 1, 2, or 3")

    structure = _structure(config.connectivity)
    footprint = _sphere(config.closing_radius_voxels)
    cleaned = np.zeros(input_labels.shape, dtype=np.uint8)
    removed_components = 0
    for label_value in (
            int(TumorLabel.ENHANCING_TUMOR),
            int(TumorLabel.NON_ENHANCING_CORE),
            int(TumorLabel.EDEMA),
        ):
        region = (input_labels == label_value) & brain
        if config.closing_radius_voxels:
            region = ndimage.binary_closing(region, structure=footprint, iterations=1)
            region &= brain
        component_labels, component_count = ndimage.label(region, structure=structure)
        sizes = np.bincount(component_labels.ravel(), minlength=component_count + 1)
        keep = sizes >= config.min_component_voxels
        keep[0] = False
        removed_components += int(component_count - np.count_nonzero(keep))
        cleaned[keep[component_labels] & (cleaned == 0)] = label_value

    if np.any(cleaned[~brain] != 0):
        raise ValueError("post-processing produced labels outside the brain mask")
    label_counts = {
        label_value: int(np.count_nonzero(cleaned == label_value))
        for label_value in (
            int(TumorLabel.EDEMA),
            int(TumorLabel.NON_ENHANCING_CORE),
            int(TumorLabel.ENHANCING_TUMOR),
        )
    }
    stage_result = StageResult(
        stage_name="postprocess",
        status="succeeded",
        data_source=data_source,
        metrics={
            "edema_voxel_count": label_counts[1],
            "core_voxel_count": label_counts[2],
            "enhancing_voxel_count": label_counts[3],
            "removed_component_count": removed_components,
            "label_integrity_ok": True,
        },
        warnings=[],
    ).complete()
    return PostprocessResult(
        labels=cleaned,
        label_counts=label_counts,
        stage_result=stage_result,
    )
