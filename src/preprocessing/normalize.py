"""Brain-mask z-score normalization and configurable isotropic resampling."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from src.core.io_utils import ImageVolume
from src.core.schemas import DataSource, StageResult


@dataclass(frozen=True, slots=True)
class NormalizeConfig:
    method: str = "zscore_inside_brain_mask"
    target_spacing_mm: tuple[float, float, float] = (1.0, 1.0, 1.0)
    interpolation_order: int = 1
    minimum_standard_deviation: float = 1.0e-6

    def __post_init__(self) -> None:
        if self.method != "zscore_inside_brain_mask":
            raise ValueError("only zscore_inside_brain_mask is supported in Phase 3")
        if len(self.target_spacing_mm) != 3 or any(
            not math.isfinite(spacing) or spacing <= 0 for spacing in self.target_spacing_mm
        ):
            raise ValueError("target_spacing_mm must contain three positive finite values")
        if self.interpolation_order not in {0, 1, 3}:
            raise ValueError("interpolation_order must be 0, 1, or 3")
        if not math.isfinite(self.minimum_standard_deviation) or self.minimum_standard_deviation <= 0:
            raise ValueError("minimum_standard_deviation must be finite and greater than zero")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, object]) -> NormalizeConfig:
        spacing = mapping.get("target_spacing_mm", (1.0, 1.0, 1.0))
        if not isinstance(spacing, (list, tuple)) or len(spacing) != 3:
            raise TypeError("target_spacing_mm must be a three-item list or tuple")
        spacing_values = tuple(_as_float(value) for value in spacing)
        return cls(
            method=_as_string(mapping.get("method", "zscore_inside_brain_mask")),
            target_spacing_mm=(spacing_values[0], spacing_values[1], spacing_values[2]),
            interpolation_order=_as_int(mapping.get("interpolation_order", 1)),
            minimum_standard_deviation=_as_float(
                mapping.get("minimum_standard_deviation", 1.0e-6)
            ),
        )


@dataclass(slots=True)
class NormalizeResult:
    normalized_volume: ImageVolume
    resampled_brain_mask: np.ndarray
    mean_inside_mask: float
    standard_deviation_inside_mask: float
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


def normalize_volume(
    volume: ImageVolume,
    brain_mask: np.ndarray,
    config: NormalizeConfig,
    *,
    data_source: DataSource,
) -> NormalizeResult:
    """Normalize inside a mask and resample image/mask to target spacing."""

    image = np.asarray(volume.array, dtype=np.float32)
    mask = np.asarray(brain_mask, dtype=bool)
    if image.shape != mask.shape:
        raise ValueError("brain_mask shape must match volume shape")
    if not np.isfinite(image).all():
        raise ValueError("normalization requires finite image values")
    if not np.any(mask):
        raise ValueError("normalization requires a non-empty brain mask")

    inside_values = image[mask]
    mean_inside_mask = float(np.mean(inside_values))
    standard_deviation_inside_mask = float(np.std(inside_values))
    fallback_used = standard_deviation_inside_mask < config.minimum_standard_deviation
    fallback_reason = None
    divisor = standard_deviation_inside_mask
    if fallback_used:
        divisor = 1.0
        fallback_reason = (
            "Masked intensity standard deviation was below minimum_standard_deviation; "
            "unit divisor was used to avoid unstable normalization."
        )
    normalized = np.zeros_like(image, dtype=np.float32)
    normalized[mask] = (inside_values - mean_inside_mask) / divisor

    source_spacing = np.asarray(volume.metadata.spacing_mm, dtype=np.float64)
    target_spacing = np.asarray(config.target_spacing_mm, dtype=np.float64)
    source_shape = np.asarray(image.shape, dtype=np.int64)
    target_shape = np.where(
        source_shape > 1,
        np.rint((source_shape - 1) * source_spacing / target_spacing).astype(np.int64) + 1,
        1,
    )
    zoom_factors = target_shape / source_shape
    if np.array_equal(source_shape, target_shape):
        resampled_image = normalized
        resampled_mask = mask.copy()
    else:
        resampled_image = ndimage.zoom(
            normalized,
            zoom=tuple(float(value) for value in zoom_factors),
            order=config.interpolation_order,
            mode="nearest",
            prefilter=config.interpolation_order > 1,
        ).astype(np.float32, copy=False)
        resampled_mask = ndimage.zoom(
            mask.astype(np.uint8),
            zoom=tuple(float(value) for value in zoom_factors),
            order=0,
            mode="nearest",
            prefilter=False,
        ).astype(bool, copy=False)

    actual_shape = np.asarray(resampled_image.shape, dtype=np.int64)
    effective_spacing = source_spacing.copy()
    for axis in range(3):
        if source_shape[axis] > 1 and actual_shape[axis] > 1:
            effective_spacing[axis] = (
                source_spacing[axis]
                * (source_shape[axis] - 1)
                / (actual_shape[axis] - 1)
            )
    updated_metadata = volume.metadata.model_copy(
        update={
            "shape": tuple(int(value) for value in resampled_image.shape),
            "spacing_mm": tuple(float(value) for value in effective_spacing),
        }
    )
    stage_result = StageResult(
        stage_name="normalize",
        status="succeeded",
        data_source=data_source,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        metrics={
            "mean_inside_mask": mean_inside_mask,
            "standard_deviation_inside_mask": standard_deviation_inside_mask,
            "output_rows": int(resampled_image.shape[0]),
            "output_columns": int(resampled_image.shape[1]),
            "output_slices": int(resampled_image.shape[2]),
        },
        warnings=[],
    ).complete()
    return NormalizeResult(
        normalized_volume=ImageVolume(array=resampled_image, metadata=updated_metadata),
        resampled_brain_mask=resampled_mask,
        mean_inside_mask=mean_inside_mask,
        standard_deviation_inside_mask=standard_deviation_inside_mask,
        stage_result=stage_result,
    )
