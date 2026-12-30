"""Marker-controlled 3-D watershed using local NumPy/SciPy primitives."""

from __future__ import annotations

import heapq
import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from src.core.schemas import DataSource, StageResult


@dataclass(frozen=True, slots=True)
class WatershedConfig:
    compactness: float = 0.0
    distance_minimum: float = 2.0
    intensity_threshold: float = 0.0
    connectivity: int = 26
    minimum_marker_voxels: int = 5

    def __post_init__(self) -> None:
        if not math.isfinite(self.compactness) or self.compactness < 0:
            raise ValueError("compactness must be finite and non-negative")
        if not math.isfinite(self.distance_minimum) or self.distance_minimum <= 0:
            raise ValueError("distance_minimum must be finite and greater than zero")
        if not math.isfinite(self.intensity_threshold):
            raise ValueError("intensity_threshold must be finite")
        if self.connectivity not in {6, 18, 26}:
            raise ValueError("connectivity must be 6, 18, or 26")
        if self.minimum_marker_voxels < 1:
            raise ValueError("minimum_marker_voxels must be positive")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, object]) -> WatershedConfig:
        return cls(
            compactness=_as_float(mapping.get("compactness", 0.0)),
            distance_minimum=_as_float(mapping.get("distance_minimum", 2.0)),
            intensity_threshold=_as_float(mapping.get("intensity_threshold", 0.0)),
            connectivity=_as_int(mapping.get("connectivity", 26)),
            minimum_marker_voxels=_as_int(mapping.get("minimum_marker_voxels", 5)),
        )


@dataclass(slots=True)
class WatershedResult:
    labels: np.ndarray
    candidate_mask: np.ndarray
    marker_mask: np.ndarray
    stage_result: StageResult


def _as_int(value: object) -> int:
    if not isinstance(value, (str, int, float)):
        raise TypeError(f"expected an integer-compatible value, received {type(value).__name__}")
    return int(value)


def _as_float(value: object) -> float:
    if not isinstance(value, (str, int, float)):
        raise TypeError(f"expected a numeric value, received {type(value).__name__}")
    return float(value)


def _structure(connectivity: int) -> np.ndarray:
    return ndimage.generate_binary_structure(3, {6: 1, 18: 2, 26: 3}[connectivity])


def _neighbor_offsets(connectivity: int) -> tuple[tuple[int, int, int], ...]:
    offsets = [
        (z_offset, y_offset, x_offset)
        for z_offset in (-1, 0, 1)
        for y_offset in (-1, 0, 1)
        for x_offset in (-1, 0, 1)
        if (z_offset, y_offset, x_offset) != (0, 0, 0)
    ]
    if connectivity == 6:
        offsets = [offset for offset in offsets if sum(abs(value) for value in offset) == 1]
    elif connectivity == 18:
        offsets = [offset for offset in offsets if sum(abs(value) for value in offset) <= 2]
    return tuple(offsets)


def _distance_markers(
    candidate: np.ndarray,
    config: WatershedConfig,
    seed_voxels: tuple[tuple[int, int, int], ...] | None = None,
) -> tuple[np.ndarray, bool]:
    if seed_voxels:
        marker_mask = np.zeros(candidate.shape, dtype=bool)
        for seed in seed_voxels:
            if len(seed) != 3 or any(index < 0 or index >= candidate.shape[axis] for axis, index in enumerate(seed)):
                raise ValueError(f"seed voxel is outside candidate volume: {seed}")
            if not candidate[seed]:
                raise ValueError(f"seed voxel is outside the thresholded brain candidate: {seed}")
            marker_mask[seed] = True
        return marker_mask, False

    distance = ndimage.distance_transform_edt(candidate)
    window_radius = max(1, math.ceil(config.distance_minimum))
    local_maxima = distance == ndimage.maximum_filter(
        distance,
        size=2 * window_radius + 1,
        mode="constant",
        cval=0.0,
    )
    raw_labels, component_count = ndimage.label(
        local_maxima & candidate,
        structure=_structure(config.connectivity),
    )
    marker_mask = np.zeros(candidate.shape, dtype=bool)
    for component_index in range(1, component_count + 1):
        component = raw_labels == component_index
        if int(np.count_nonzero(component)) >= config.minimum_marker_voxels:
            marker_mask |= component
    used_component_fallback = False
    if not np.any(marker_mask):
        fallback_labels, fallback_count = ndimage.label(
            candidate,
            structure=_structure(config.connectivity),
        )
        for component_index in range(1, fallback_count + 1):
            component = fallback_labels == component_index
            if int(np.count_nonzero(component)) >= config.minimum_marker_voxels:
                marker_mask |= component
        used_component_fallback = True
    return marker_mask, used_component_fallback


def _flood_markers(
    elevation: np.ndarray,
    candidate: np.ndarray,
    marker_mask: np.ndarray,
    config: WatershedConfig,
) -> np.ndarray:
    marker_components, _marker_count = ndimage.label(
        marker_mask,
        structure=_structure(config.connectivity),
    )
    labels = np.zeros(candidate.shape, dtype=np.int32)
    labels[~candidate] = 1
    marker_labels = marker_components.astype(np.int32, copy=False) + 1
    marker_labels[marker_components == 0] = 0
    labels[marker_mask] = marker_labels[marker_mask]
    fixed_markers = marker_mask.copy()
    best_cost = np.full(candidate.shape, np.inf, dtype=np.float64)

    queue: list[tuple[float, int, int, int, int, int]] = []
    counter = itertools.count()
    for z_index, y_index, x_index in np.argwhere(marker_components > 0):
        label_value = int(marker_labels[z_index, y_index, x_index])
        seed_cost = float(elevation[z_index, y_index, x_index])
        best_cost[z_index, y_index, x_index] = seed_cost
        heapq.heappush(
            queue,
            (seed_cost, next(counter), int(z_index), int(y_index), int(x_index), label_value),
        )

    offsets = _neighbor_offsets(config.connectivity)
    shape = candidate.shape
    watershed_line = np.zeros(candidate.shape, dtype=bool)
    tolerance = np.finfo(np.float64).eps * 16
    while queue:
        current_cost, _, z_index, y_index, x_index, current_label = heapq.heappop(queue)
        if current_cost > best_cost[z_index, y_index, x_index] + tolerance:
            continue
        if labels[z_index, y_index, x_index] != current_label:
            continue
        for z_offset, y_offset, x_offset in offsets:
            neighbor = (z_index + z_offset, y_index + y_offset, x_index + x_offset)
            if not all(0 <= coordinate < limit for coordinate, limit in zip(neighbor, shape)):
                continue
            nz, ny, nx = neighbor
            if not candidate[nz, ny, nx]:
                continue
            neighbor_label = int(labels[nz, ny, nx])
            if fixed_markers[nz, ny, nx] and neighbor_label != current_label:
                continue
            edge_cost = (
                1.0
                + max(0.0, float(elevation[nz, ny, nx] - elevation[z_index, y_index, x_index]))
                + config.compactness
            )
            new_cost = current_cost + edge_cost
            if new_cost < best_cost[nz, ny, nx] - tolerance:
                best_cost[nz, ny, nx] = new_cost
                labels[nz, ny, nx] = current_label
                watershed_line[nz, ny, nx] = False
                heapq.heappush(queue, (new_cost, next(counter), nz, ny, nx, current_label))
            elif (
                abs(new_cost - best_cost[nz, ny, nx]) <= tolerance
                and neighbor_label > 1
                and neighbor_label != current_label
                and not fixed_markers[nz, ny, nx]
            ):
                watershed_line[nz, ny, nx] = True

    labels[watershed_line] = 0
    return labels


def run_marker_controlled_watershed(
    image: np.ndarray,
    brain_mask: np.ndarray,
    config: WatershedConfig,
    *,
    data_source: DataSource,
    seed_voxels: tuple[tuple[int, int, int], ...] | None = None,
) -> WatershedResult:
    """Segment bright candidate regions inside a supplied brain mask."""

    image_array = np.asarray(image, dtype=np.float32)
    brain = np.asarray(brain_mask, dtype=bool)
    if image_array.ndim != 3:
        raise ValueError("marker-controlled watershed requires a 3-D image")
    if image_array.shape != brain.shape:
        raise ValueError("brain_mask shape must match image shape")
    if not np.isfinite(image_array).all():
        raise ValueError("marker-controlled watershed requires finite image values")
    candidate = brain & (image_array > config.intensity_threshold)
    if not np.any(candidate):
        raise ValueError("watershed intensity threshold produced no candidate voxels")

    marker_mask, used_component_fallback = _distance_markers(candidate, config, seed_voxels)
    if not np.any(marker_mask):
        raise ValueError("watershed could not create a valid marker")
    candidate_values = image_array[candidate]
    minimum_value = float(np.min(candidate_values))
    maximum_value = float(np.max(candidate_values))
    value_range = max(maximum_value - minimum_value, np.finfo(np.float32).eps)
    normalized_intensity = (image_array - minimum_value) / value_range
    elevation = 1.0 - normalized_intensity
    labels = _flood_markers(elevation, candidate, marker_mask, config)
    labels = np.where(labels > 1, labels, 0).astype(np.int32, copy=False)
    warnings = [
        "Watershed was implemented with local SciPy/NumPy primitives because scikit-image is not installed.",
    ]
    if used_component_fallback:
        warnings.append("No distance-transform marker met minimum_marker_voxels; connected components were used.")
    stage_result = StageResult(
        stage_name="watershed_mc",
        status="succeeded",
        data_source=data_source,
        metrics={
            "candidate_voxel_count": int(np.count_nonzero(candidate)),
            "marker_voxel_count": int(np.count_nonzero(marker_mask)),
            "label_count": int(np.max(labels, initial=0)),
            "segmented_voxel_count": int(np.count_nonzero(labels)),
        },
        warnings=warnings,
    ).complete()
    return WatershedResult(
        labels=labels,
        candidate_mask=candidate,
        marker_mask=marker_mask,
        stage_result=stage_result,
    )
