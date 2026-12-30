"""RANO-oriented volume and orthogonal-diameter calculations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from src.core.schemas import DataSource, StageResult


@dataclass(frozen=True, slots=True)
class OrthogonalMeasurement:
    diameter_a_mm: float
    diameter_b_mm: float
    product_mm2: float
    measurable: bool
    slice_index: int | None = None


@dataclass(slots=True)
class RanoDeltaResult:
    baseline_volume_cm3: float
    followup_volume_cm3: float
    delta_volume_cm3: float
    delta_percent: float | None
    baseline_measurement: OrthogonalMeasurement
    followup_measurement: OrthogonalMeasurement
    stage_result: StageResult


def _tumor_union(mask: np.ndarray) -> np.ndarray:
    array = np.asarray(mask)
    if array.ndim != 3:
        raise ValueError("RANO volume calculations require a 3-D mask or label map")
    if array.dtype == np.bool_:
        return array
    if not np.issubdtype(array.dtype, np.integer):
        raise TypeError("RANO mask must be boolean or an integer label map")
    return array > 0


def volume_cm3(mask: np.ndarray, spacing_mm: tuple[float, float, float]) -> float:
    binary = _tumor_union(mask)
    if len(spacing_mm) != 3 or any(not np.isfinite(value) or value <= 0 for value in spacing_mm):
        raise ValueError("spacing_mm must contain three positive finite values")
    return float(np.count_nonzero(binary) * np.prod(spacing_mm) / 1000.0)


def orthogonal_diameters(
    mask: np.ndarray,
    spacing_mm: tuple[float, float, float],
    *,
    minimum_diameter_mm: float = 10.0,
) -> OrthogonalMeasurement:
    binary = _tumor_union(mask)
    if len(spacing_mm) != 3 or any(not np.isfinite(value) or value <= 0 for value in spacing_mm):
        raise ValueError("spacing_mm must contain three positive finite values")
    if not np.isfinite(minimum_diameter_mm) or minimum_diameter_mm <= 0:
        raise ValueError("minimum_diameter_mm must be finite and positive")
    if not np.any(binary):
        return OrthogonalMeasurement(0.0, 0.0, 0.0, False, None)

    # RANO-style bidimensional measurements are estimated on the largest axial
    # cross-section, rather than from 3-D bounding-box extents.
    slice_counts = np.count_nonzero(binary, axis=(1, 2))
    slice_index = int(np.argmax(slice_counts))
    coordinates_yx = np.argwhere(binary[slice_index])
    points_xy_mm = coordinates_yx[:, ::-1].astype(np.float64)
    points_xy_mm *= np.asarray((spacing_mm[2], spacing_mm[1]), dtype=np.float64)
    if points_xy_mm.shape[0] >= 3:
        try:
            points_xy_mm = points_xy_mm[ConvexHull(points_xy_mm).vertices]
        except QhullError:
            points_xy_mm = np.unique(points_xy_mm, axis=0)
    pairwise = points_xy_mm[:, None, :] - points_xy_mm[None, :, :]
    squared_distances = np.sum(pairwise**2, axis=2)
    first, second = np.unravel_index(int(np.argmax(squared_distances)), squared_distances.shape)
    vector = points_xy_mm[second] - points_xy_mm[first]
    diameter_a = float(np.linalg.norm(vector))
    if diameter_a == 0.0:
        diameter_b = 0.0
    else:
        perpendicular = np.asarray((-vector[1], vector[0]), dtype=np.float64) / diameter_a
        projections = points_xy_mm @ perpendicular
        diameter_b = float(np.max(projections) - np.min(projections))
    return OrthogonalMeasurement(
        diameter_a_mm=diameter_a,
        diameter_b_mm=diameter_b,
        product_mm2=float(diameter_a * diameter_b),
        measurable=diameter_a >= minimum_diameter_mm and diameter_b >= minimum_diameter_mm,
        slice_index=slice_index,
    )


def calculate_rano_delta(
    baseline_mask: np.ndarray,
    followup_mask: np.ndarray,
    baseline_spacing_mm: tuple[float, float, float],
    followup_spacing_mm: tuple[float, float, float],
    *,
    minimum_diameter_mm: float = 10.0,
    data_source: DataSource,
) -> RanoDeltaResult:
    baseline_volume = volume_cm3(baseline_mask, baseline_spacing_mm)
    followup_volume = volume_cm3(followup_mask, followup_spacing_mm)
    delta_volume = followup_volume - baseline_volume
    delta_percent = None if baseline_volume == 0.0 else float(100.0 * delta_volume / baseline_volume)
    baseline_measurement = orthogonal_diameters(
        baseline_mask,
        baseline_spacing_mm,
        minimum_diameter_mm=minimum_diameter_mm,
    )
    followup_measurement = orthogonal_diameters(
        followup_mask,
        followup_spacing_mm,
        minimum_diameter_mm=minimum_diameter_mm,
    )
    stage_result = StageResult(
        stage_name="rano_delta",
        status="succeeded",
        data_source=data_source,
        metrics={
            "baseline_volume_cm3": baseline_volume,
            "followup_volume_cm3": followup_volume,
            "delta_volume_cm3": delta_volume,
            "delta_percent": delta_percent,
            "baseline_measurable": baseline_measurement.measurable,
            "followup_measurable": followup_measurement.measurable,
        },
        warnings=[
            "Orthogonal diameters are axis-aligned bounding extents; confirm clinical measurability in the viewer.",
            "This calculation is not a clinical RANO adjudication.",
        ],
    ).complete()
    return RanoDeltaResult(
        baseline_volume_cm3=baseline_volume,
        followup_volume_cm3=followup_volume,
        delta_volume_cm3=delta_volume,
        delta_percent=delta_percent,
        baseline_measurement=baseline_measurement,
        followup_measurement=followup_measurement,
        stage_result=stage_result,
    )
