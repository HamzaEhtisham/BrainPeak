"""Classical 3-D brain-mask extraction."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


import numpy as np
from scipy import ndimage

from src.core.io_utils import ImageVolume
from src.core.schemas import DataSource, StageResult


@dataclass(frozen=True, slots=True)
class SkullStripConfig:
    method: str = "classical_watershed"
    brain_threshold_quantile: float = 0.10
    connectivity: int = 26
    closing_iterations: int = 1
    opening_iterations: int = 1
    minimum_component_voxels: int = 100

    def __post_init__(self) -> None:
        if not self.method:
            raise ValueError("skull-strip method cannot be empty")
        if not 0.0 <= self.brain_threshold_quantile <= 1.0:
            raise ValueError("brain_threshold_quantile must be between zero and one")
        if self.connectivity not in {6, 18, 26}:
            raise ValueError("connectivity must be 6, 18, or 26")
        if self.closing_iterations < 0 or self.opening_iterations < 0:
            raise ValueError("morphology iteration counts cannot be negative")
        if self.minimum_component_voxels < 1:
            raise ValueError("minimum_component_voxels must be positive")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, object]) -> SkullStripConfig:
        return cls(
            method=_as_string(mapping.get("method", "classical_watershed")),
            brain_threshold_quantile=_as_float(mapping.get("brain_threshold_quantile", 0.10)),
            connectivity=_as_int(mapping.get("connectivity", 26)),
            closing_iterations=_as_int(mapping.get("closing_iterations", 1)),
            opening_iterations=_as_int(mapping.get("opening_iterations", 1)),
            minimum_component_voxels=_as_int(mapping.get("minimum_component_voxels", 100)),
        )


@dataclass(slots=True)
class SkullStripResult:
    brain_mask: np.ndarray
    stripped_volume: ImageVolume
    stage_result: StageResult


def _as_string(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"expected a string value, received {type(value).__name__}")
    return value


def _as_int(value: object) -> int:
    if not isinstance(value, (str, int, float)):
        raise TypeError(f"expected an integer-compatible value, received {type(value).__name__}")
    return int(value)


def _as_float(value: object) -> float:
    if not isinstance(value, (str, int, float)):
        raise TypeError(f"expected a numeric value, received {type(value).__name__}")
    return float(value)


def _structure(connectivity: int) -> np.ndarray:
    rank = 3
    connectivity_to_order = {6: 1, 18: 2, 26: 3}
    return ndimage.generate_binary_structure(rank, connectivity_to_order[connectivity])


def _classical_brain_mask(image: np.ndarray, config: SkullStripConfig) -> np.ndarray:
    threshold = float(np.quantile(image, config.brain_threshold_quantile))
    candidate = image > threshold
    structure = _structure(config.connectivity)
    labeled, component_count = ndimage.label(candidate, structure=structure)
    if component_count == 0:
        raise ValueError("classical skull stripping found no non-background component")
    component_sizes = np.bincount(labeled.ravel())
    component_sizes[0] = 0
    largest_label = int(np.argmax(component_sizes))
    if component_sizes[largest_label] < config.minimum_component_voxels:
        raise ValueError(
            "largest classical skull-strip component is smaller than minimum_component_voxels"
        )
    mask = labeled == largest_label
    if config.closing_iterations:
        mask = ndimage.binary_closing(mask, structure=structure, iterations=config.closing_iterations)
    if config.opening_iterations:
        mask = ndimage.binary_opening(mask, structure=structure, iterations=config.opening_iterations)
    mask = ndimage.binary_fill_holes(mask)
    if not np.any(mask):
        raise ValueError("morphological skull-strip cleanup removed the entire brain mask")
    return mask.astype(bool, copy=False)


def run_skull_strip(
    volume: ImageVolume,
    config: SkullStripConfig,
    *,
    data_source: DataSource,
) -> SkullStripResult:
    """Extract a brain mask using the configured classical morphology."""

    image = np.asarray(volume.array, dtype=np.float32)
    if not np.isfinite(image).all():
        raise ValueError("skull stripping requires finite image values")

    brain_mask = _classical_brain_mask(image, config)
    stripped = np.where(brain_mask, image, 0.0).astype(np.float32, copy=False)
    stage_result = StageResult(
        stage_name="skull_strip",
        status="succeeded",
        data_source=data_source,
        fallback_used=False,
        fallback_reason=None,
        metrics={
            "mask_voxel_count": int(np.count_nonzero(brain_mask)),
            "mask_fraction": float(np.count_nonzero(brain_mask) / brain_mask.size),
            "method_used": "classical_morphology",
        },
        warnings=[],
    ).complete()
    return SkullStripResult(
        brain_mask=brain_mask,
        stripped_volume=ImageVolume(array=stripped, metadata=volume.metadata),
        stage_result=stage_result,
    )
