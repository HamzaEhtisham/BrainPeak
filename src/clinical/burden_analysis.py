"""Image-derived area and volume burden metrics from saved binary masks.

These measurements are descriptive segmentation statistics, not clinical stages.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


_LEVELS = {
    0: ("No Tumor Detected", "#64748b"),
    1: ("Low (Mild Burden)", "#16a34a"),
    2: ("Moderate Burden", "#f59e0b"),
    3: ("High (Severe Burden)", "#dc2626"),
}


def _thresholds(moderate_pct: float, severe_pct: float) -> tuple[float, float]:
    try:
        moderate = float(moderate_pct)
        severe = float(severe_pct)
    except (TypeError, ValueError):
        return 5.0, 15.0
    if not math.isfinite(moderate) or not math.isfinite(severe) or moderate <= 0 or severe <= moderate:
        return 5.0, 15.0
    return moderate, severe


def _tier(ratio_pct: float, has_tumor: bool, moderate_pct: float, severe_pct: float) -> int:
    if not has_tumor:
        return 0
    if ratio_pct < moderate_pct:
        return 1
    if ratio_pct < severe_pct:
        return 2
    return 3


def compute_burden_metrics(
    head_mask: np.ndarray,
    tumor_mask: np.ndarray,
    *,
    spacing_mm: tuple[float, ...] | None = None,
    moderate_pct: float = 5.0,
    severe_pct: float = 15.0,
    pseudo_3d: bool = False,
) -> dict[str, Any]:
    """Calculate mask-normalized area/volume ratios and a non-clinical burden tier.

    The denominator is always the supplied head/brain mask. Tumor pixels outside
    it are ignored. 3D area fields refer only to the slice with the most tumor
    pixels; the separate volume ratio covers the complete volume. 2D inputs
    without spacing use px². Pseudo-3D visualizations never receive a tumor tier.
    """

    head = np.asarray(head_mask, dtype=bool)
    tumor = np.asarray(tumor_mask, dtype=bool)
    if head.shape != tumor.shape:
        raise ValueError("head and tumor masks must have identical shapes")
    if head.ndim not in (2, 3):
        raise ValueError("burden analysis requires a 2D slice or 3D volume")

    moderate, severe = _thresholds(moderate_pct, severe_pct)
    head_voxels = int(np.count_nonzero(head))
    tumor_inside = tumor & head
    tumor_voxels = int(np.count_nonzero(tumor_inside))
    result: dict[str, Any] = {
        "status": "unavailable",
        "basis": "saved_brain_mask",
        "head_count": head_voxels,
        "tumor_count": tumor_voxels,
        "count_unit": "pixels" if head.ndim == 2 else "voxels",
        "head_area": 0.0,
        "tumor_area": 0.0,
        "healthy_area": 0.0,
        "area_unit": "px²",
        "area_basis": "peak_tumor_slice" if head.ndim == 3 else "single_2d_slice",
        "peak_slice_index": None,
        "peak_slice_head_area": None,
        "peak_slice_tumor_area": None,
        "peak_slice_ratio_pct": None,
        "volume_ratio_pct": None,
        "severity_level": None,
        "severity_label": None,
        "severity_color": None,
        "thresholds": {"moderate_pct": moderate, "severe_pct": severe},
    }

    if pseudo_3d:
        result.update(
            status="visualization_only",
            message="A generated bright-region visualization is not a tumor mask; no burden tier is assigned.",
        )
        return result

    if spacing_mm is None:
        pixel_area = 1.0
        result["area_unit"] = "px²"
    else:
        spacing = tuple(float(value) for value in spacing_mm)
        expected = 2 if head.ndim == 2 else 3
        if len(spacing) != expected or any(not math.isfinite(value) or value <= 0 for value in spacing):
            raise ValueError("spacing must contain finite positive values for each image dimension")
        pixel_area = spacing[-2] * spacing[-1]
        result["area_unit"] = "mm²"

    if head_voxels == 0:
        result["message"] = "No saved brain-mask pixels are available for normalization."
        return result

    if head.ndim == 3:
        head_per_slice = np.count_nonzero(head, axis=(1, 2))
        tumor_per_slice = np.count_nonzero(tumor_inside, axis=(1, 2))
        peak_index = int(np.argmax(tumor_per_slice)) if tumor_voxels else None
        brain_voxels = head_voxels
        result["volume_ratio_pct"] = float(100.0 * tumor_voxels / brain_voxels)

    else:
        head_per_slice = np.asarray([head_voxels])
        tumor_per_slice = np.asarray([tumor_voxels])
        peak_index = 0 if tumor_voxels else None

    if peak_index is None:
        peak_ratio = 0.0
        peak_head_area = 0.0
        peak_tumor_area = 0.0
    else:
        peak_head_area = float(head_per_slice[peak_index] * pixel_area)
        peak_tumor_area = float(tumor_per_slice[peak_index] * pixel_area)
        peak_ratio = 100.0 * peak_tumor_area / peak_head_area if peak_head_area else 0.0

    result.update(
        head_area=peak_head_area,
        tumor_area=peak_tumor_area,
        healthy_area=max(0.0, peak_head_area - peak_tumor_area),
    )
    level = _tier(peak_ratio, tumor_voxels > 0, moderate, severe)
    label_text, color = _LEVELS[level]
    result.update(
        status="ok",
        peak_slice_index=peak_index,
        peak_slice_head_area=peak_head_area,
        peak_slice_tumor_area=peak_tumor_area,
        peak_slice_ratio_pct=float(peak_ratio),
        severity_level=level,
        severity_label=label_text,
        severity_color=color,
        message="Image-derived spatial burden tier only; it is not cancer stage, tumor grade, or a clinical diagnosis.",
    )
    return result
