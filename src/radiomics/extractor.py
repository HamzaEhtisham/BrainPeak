"""Radiomics extraction with a transparent local IBSI-style fallback.

PyRadiomics is not installed in the verified environment. The fallback below
computes deterministic shape, first-order, and compact texture descriptors and
marks the result as a fallback; it is not presented as a complete PyRadiomics
replacement or a clinical IBSI certification.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from collections.abc import Mapping

import numpy as np
from scipy import ndimage

from src.core.schemas import DataSource, StageResult


@dataclass(frozen=True, slots=True)
class RadiomicsConfig:
    bin_width: float = 25.0
    label: int = 1
    max_gray_levels: int = 64

    def __post_init__(self) -> None:
        if not math.isfinite(self.bin_width) or self.bin_width <= 0:
            raise ValueError("bin_width must be finite and greater than zero")
        if self.label < 1:
            raise ValueError("label must be positive")
        if self.max_gray_levels < 2:
            raise ValueError("max_gray_levels must be at least two")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, object]) -> RadiomicsConfig:
        return cls(
            bin_width=_as_float(mapping.get("bin_width", 25.0)),
            label=_as_int(mapping.get("label", 1)),
            max_gray_levels=_as_int(mapping.get("max_gray_levels", 64)),
        )


@dataclass(slots=True)
class RadiomicsResult:
    features: dict[str, float]
    stage_result: StageResult


def _as_float(value: object) -> float:
    if not isinstance(value, (str, int, float)):
        raise TypeError(f"expected a numeric value, received {type(value).__name__}")
    return float(value)


def _as_int(value: object) -> int:
    if not isinstance(value, (str, int, float)):
        raise TypeError(f"expected an integer-compatible value, received {type(value).__name__}")
    return int(value)


def _quantize(values: np.ndarray, config: RadiomicsConfig) -> tuple[np.ndarray, int]:
    minimum = float(np.min(values))
    levels = np.floor((values - minimum) / config.bin_width).astype(np.int32) + 1
    maximum_level = int(np.max(levels))
    if maximum_level > config.max_gray_levels:
        scale = config.max_gray_levels / maximum_level
        levels = np.floor((levels - 1) * scale).astype(np.int32) + 1
        maximum_level = config.max_gray_levels
    return levels, maximum_level


def _glcm_features(levels: np.ndarray, maximum_level: int, mask: np.ndarray) -> dict[str, float]:
    matrix = np.zeros((maximum_level, maximum_level), dtype=np.float64)
    for axis in range(3):
        source_slices = [slice(None)] * 3
        target_slices = [slice(None)] * 3
        source_slices[axis] = slice(None, -1)
        target_slices[axis] = slice(1, None)
        source_mask = mask[tuple(source_slices)]
        target_mask = mask[tuple(target_slices)]
        valid = source_mask & target_mask
        source = levels[tuple(source_slices)][valid] - 1
        target = levels[tuple(target_slices)][valid] - 1
        for source_level, target_level in zip(source, target):
            matrix[int(source_level), int(target_level)] += 1.0
            matrix[int(target_level), int(source_level)] += 1.0
    total = float(np.sum(matrix))
    if total == 0.0:
        return {"glcm_Contrast": 0.0, "glcm_Homogeneity": 0.0, "glcm_Energy": 0.0}
    probability = matrix / total
    indices = np.arange(maximum_level, dtype=np.float64)
    difference = indices[:, None] - indices[None, :]
    return {
        "glcm_Contrast": float(np.sum((difference**2) * probability)),
        "glcm_Homogeneity": float(np.sum(probability / (1.0 + np.abs(difference)))),
        "glcm_Energy": float(np.sum(probability**2)),
    }


def _run_lengths(levels: np.ndarray, mask: np.ndarray) -> list[int]:
    runs: list[int] = []
    level_rows = levels.reshape(-1, levels.shape[-1])
    mask_rows = mask.reshape(-1, mask.shape[-1])
    for row, row_mask in zip(level_rows, mask_rows):
        current = 0
        previous = None
        for value, included in zip(row, row_mask):
            if not included:
                if current:
                    runs.append(current)
                current = 0
                previous = None
                continue
            if value == previous:
                current += 1
            else:
                if current:
                    runs.append(current)
                previous = value
                current = 1
        if current:
            runs.append(current)
    return runs


def _texture_fallback(values: np.ndarray, levels: np.ndarray, maximum_level: int, mask: np.ndarray) -> dict[str, float]:
    features = _glcm_features(levels, maximum_level, mask)
    runs = _run_lengths(levels, mask)
    if runs:
        run_array = np.asarray(runs, dtype=np.float64)
        features["glrlm_ShortRunEmphasis"] = float(np.mean(1.0 / (run_array**2)))
        features["glrlm_LongRunEmphasis"] = float(np.mean(run_array**2))
    else:
        features["glrlm_ShortRunEmphasis"] = 0.0
        features["glrlm_LongRunEmphasis"] = 0.0
    structure = ndimage.generate_binary_structure(3, 1)
    zone_sizes: list[int] = []
    for level in range(1, maximum_level + 1):
        labeled, count = ndimage.label((levels == level) & mask, structure=structure)
        if count:
            zone_sizes.extend(int(size) for size in np.bincount(labeled.ravel())[1:])
    if zone_sizes:
        zones = np.asarray(zone_sizes, dtype=np.float64)
        features["glszm_ZoneCount"] = float(zones.size)
        features["glszm_ZoneSizeNonUniformity"] = float(np.sum(zones**2) / np.sum(zones))
    else:
        features["glszm_ZoneCount"] = 0.0
        features["glszm_ZoneSizeNonUniformity"] = 0.0
    padded = np.pad(levels.astype(np.float32), 1, mode="edge")
    neighbor_sum = np.zeros_like(levels, dtype=np.float32)
    neighbor_count = np.zeros_like(levels, dtype=np.float32)
    for z_offset in (-1, 0, 1):
        for y_offset in (-1, 0, 1):
            for x_offset in (-1, 0, 1):
                if (z_offset, y_offset, x_offset) == (0, 0, 0):
                    continue
                neighbor = padded[
                    1 + z_offset : 1 + z_offset + levels.shape[0],
                    1 + y_offset : 1 + y_offset + levels.shape[1],
                    1 + x_offset : 1 + x_offset + levels.shape[2],
                ]
                neighbor_sum += neighbor
                neighbor_count += 1.0
    local_difference = np.abs(levels - neighbor_sum / neighbor_count)
    features["ngtdm_Coarseness"] = float(1.0 / max(float(np.mean(local_difference[mask])), np.finfo(float).eps))
    dependence = np.zeros_like(levels, dtype=np.float32)
    for z_offset in (-1, 0, 1):
        for y_offset in (-1, 0, 1):
            for x_offset in (-1, 0, 1):
                if (z_offset, y_offset, x_offset) == (0, 0, 0):
                    continue
                neighbor = padded[
                    1 + z_offset : 1 + z_offset + levels.shape[0],
                    1 + y_offset : 1 + y_offset + levels.shape[1],
                    1 + x_offset : 1 + x_offset + levels.shape[2],
                ]
                dependence += (np.abs(levels - neighbor) <= 1).astype(np.float32)
    features["gldm_DependenceNonUniformity"] = float(np.mean(dependence[mask]))
    return features


def extract_radiomics(
    image: np.ndarray,
    mask: np.ndarray,
    spacing_mm: tuple[float, float, float],
    config: RadiomicsConfig,
    *,
    data_source: DataSource,
) -> RadiomicsResult:
    """Extract deterministic fallback features for one ROI."""

    image_array = np.asarray(image, dtype=np.float32)
    mask_array = np.asarray(mask)
    if image_array.ndim != 3 or mask_array.shape != image_array.shape:
        raise ValueError("radiomics image and mask must be matching 3-D arrays")
    if mask_array.dtype == np.bool_:
        roi = mask_array
    elif np.issubdtype(mask_array.dtype, np.integer):
        roi = mask_array == config.label
    else:
        raise TypeError("mask must be boolean or an integer label map; use config.label to select the ROI")
    if not np.any(roi):
        raise ValueError("radiomics requires a non-empty ROI")
    if len(spacing_mm) != 3 or any(value <= 0 for value in spacing_mm):
        raise ValueError("spacing_mm must contain three positive values")
    values = image_array[roi].astype(np.float64)
    voxel_volume_mm3 = float(np.prod(spacing_mm))
    features = {
        "shape_VoxelVolume_cm3": float(values.size * voxel_volume_mm3 / 1000.0),
        "shape_BoundingBoxVoxels": float(np.prod(np.ptp(np.argwhere(roi), axis=0) + 1)),
        "firstorder_Mean": float(np.mean(values)),
        "firstorder_Std": float(np.std(values)),
        "firstorder_Minimum": float(np.min(values)),
        "firstorder_Maximum": float(np.max(values)),
        "firstorder_Median": float(np.median(values)),
        "firstorder_Energy": float(np.sum(values**2)),
    }
    probabilities, counts = np.unique(values, return_counts=True)
    del probabilities
    probabilities = counts.astype(np.float64) / values.size
    features["firstorder_Entropy"] = float(-np.sum(probabilities * np.log2(probabilities)))
    boundary = roi & ~ndimage.binary_erosion(roi, structure=ndimage.generate_binary_structure(3, 1))
    face_area = (
        spacing_mm[1] * spacing_mm[2]
        + spacing_mm[0] * spacing_mm[2]
        + spacing_mm[0] * spacing_mm[1]
    ) / 3.0
    features["shape_SurfaceArea_mm2"] = float(np.count_nonzero(boundary) * face_area)
    levels, maximum_level = _quantize(values, config)
    quantized = np.zeros(image_array.shape, dtype=np.int32)
    quantized[roi] = levels
    features.update(_texture_fallback(values, quantized, maximum_level, roi))
    stage_result = StageResult(
        stage_name="radiomics_extractor",
        status="succeeded",
        data_source=data_source,
        fallback_used=True,
        fallback_reason=(
            "PyRadiomics is not installed; deterministic local features were extracted. "
            "They are not claimed to be a complete IBSI/PyRadiomics replacement."
        ),
        metrics={"feature_count": len(features), "roi_voxel_count": int(values.size)},
        warnings=["Install and verify PyRadiomics before using these features for clinical modeling."],
    ).complete()
    return RadiomicsResult(features=features, stage_result=stage_result)
