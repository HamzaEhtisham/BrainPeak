"""Segmentation metrics and local runtime measurement."""

from __future__ import annotations

from dataclasses import dataclass
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy import ndimage


def dice_score(prediction: np.ndarray, reference: np.ndarray) -> float:
    pred = np.asarray(prediction, dtype=bool)
    ref = np.asarray(reference, dtype=bool)
    if pred.shape != ref.shape:
        raise ValueError("prediction and reference shapes must match")
    pred_count = int(np.count_nonzero(pred))
    ref_count = int(np.count_nonzero(ref))
    if pred_count + ref_count == 0:
        return 1.0
    return float(2.0 * np.count_nonzero(pred & ref) / (pred_count + ref_count))


def iou_score(prediction: np.ndarray, reference: np.ndarray) -> float:
    pred = np.asarray(prediction, dtype=bool)
    ref = np.asarray(reference, dtype=bool)
    if pred.shape != ref.shape:
        raise ValueError("prediction and reference shapes must match")
    union = int(np.count_nonzero(pred | ref))
    return 1.0 if union == 0 else float(np.count_nonzero(pred & ref) / union)


def hausdorff95_mm(
    prediction: np.ndarray,
    reference: np.ndarray,
    spacing_mm: tuple[float, float, float],
) -> float:
    pred = np.asarray(prediction, dtype=bool)
    ref = np.asarray(reference, dtype=bool)
    if pred.shape != ref.shape:
        raise ValueError("prediction and reference shapes must match")
    if len(spacing_mm) != 3 or any(value <= 0 for value in spacing_mm):
        raise ValueError("spacing_mm must contain three positive values")
    if not np.any(pred) and not np.any(ref):
        return 0.0
    if not np.any(pred) or not np.any(ref):
        return float("inf")
    structure = ndimage.generate_binary_structure(3, 1)
    pred_surface = pred ^ ndimage.binary_erosion(pred, structure=structure)
    ref_surface = ref ^ ndimage.binary_erosion(ref, structure=structure)
    distance_from_ref = ndimage.distance_transform_edt(~ref_surface, sampling=spacing_mm)
    distance_from_pred = ndimage.distance_transform_edt(~pred_surface, sampling=spacing_mm)
    distances = np.concatenate((distance_from_ref[pred_surface], distance_from_pred[ref_surface]))
    return float(np.percentile(distances, 95.0))


def lesion_wise_dice(
    prediction: np.ndarray,
    reference: np.ndarray,
    *,
    connectivity: int = 26,
) -> float:
    pred = np.asarray(prediction, dtype=bool)
    ref = np.asarray(reference, dtype=bool)
    if pred.shape != ref.shape:
        raise ValueError("prediction and reference shapes must match")
    structure = ndimage.generate_binary_structure(3, {6: 1, 18: 2, 26: 3}[connectivity])
    reference_labels, reference_count = ndimage.label(ref, structure=structure)
    prediction_labels, prediction_count = ndimage.label(pred, structure=structure)
    if reference_count == 0 and prediction_count == 0:
        return 1.0
    if reference_count == 0 or prediction_count == 0:
        return 0.0
    scores: list[float] = []
    for reference_index in range(1, reference_count + 1):
        reference_component = reference_labels == reference_index
        overlaps = np.unique(prediction_labels[reference_component])
        overlaps = overlaps[overlaps > 0]
        if overlaps.size == 0:
            scores.append(0.0)
            continue
        scores.append(
            max(
                dice_score(reference_component, prediction_labels == prediction_index)
                for prediction_index in overlaps
            )
        )
    return float(np.mean(scores))


@dataclass(slots=True)
class RuntimeResult:
    value: Any
    elapsed_seconds: float


def benchmark_callable(function: Callable[..., Any], *args: Any, **kwargs: Any) -> RuntimeResult:
    started = time.perf_counter()
    value = function(*args, **kwargs)
    return RuntimeResult(value=value, elapsed_seconds=float(time.perf_counter() - started))
