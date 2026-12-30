"""Faithful, configurable 2-D implementation of the 2012 baseline.

Reference:
    Mustaqeem, A., Javed, A., & Fatima, T. (2012). An Efficient Brain Tumor
    Detection Algorithm Using Watershed & Thresholding Based Segmentation,
    IJIGSP 4(10), 34-39. DOI: 10.5815/ijigsp.2012.10.05.

The paper explicitly describes this sequence:
median denoising -> Gaussian high-pass sharpening added to the image ->
threshold segmentation -> watershed segmentation -> erosion -> dilation.
It does not publish the threshold value, filter kernel sizes, or automatic
marker construction. Those choices are therefore configuration parameters and
are reported with the stage result instead of being presented as paper facts.
"""

from __future__ import annotations

import heapq
import itertools
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Literal, cast

import numpy as np
from scipy import ndimage

from src.core.schemas import DataSource, StageResult
from src.core.storage import parameter_hash


ThresholdMode = Literal["absolute", "quantile"]
WatershedConnectivity = Literal[4, 8]
MorphologyStructuringElement = Literal["disk"]


@dataclass(frozen=True, slots=True)
class Mustaqeem2012Config:
    """Parameters for the paper's 2-D baseline sequence."""

    median_filter_size: int = 3
    gaussian_sigma: float = 1.0
    threshold_mode: ThresholdMode = "absolute"
    threshold_value: float = 128.0
    watershed_connectivity: WatershedConnectivity = 8
    watershed_gradient_sigma: float = 1.0
    foreground_seed_erosion_iterations: int = 1
    morphology_structuring_element: MorphologyStructuringElement = "disk"
    morphology_radius: int = 1
    morphology_erosion_iterations: int = 1
    morphology_dilation_iterations: int = 1

    def __post_init__(self) -> None:
        if self.median_filter_size < 1 or self.median_filter_size % 2 == 0:
            raise ValueError("median_filter_size must be a positive odd integer")
        if not math.isfinite(self.gaussian_sigma) or self.gaussian_sigma <= 0:
            raise ValueError("gaussian_sigma must be finite and greater than zero")
        if self.threshold_mode not in {"absolute", "quantile"}:
            raise ValueError("threshold_mode must be 'absolute' or 'quantile'")
        if not math.isfinite(self.threshold_value):
            raise ValueError("threshold_value must be finite")
        if self.threshold_mode == "quantile" and not 0.0 <= self.threshold_value <= 1.0:
            raise ValueError("quantile threshold_value must be between zero and one")
        if self.watershed_connectivity not in {4, 8}:
            raise ValueError("watershed_connectivity must be 4 or 8")
        if not math.isfinite(self.watershed_gradient_sigma) or self.watershed_gradient_sigma <= 0:
            raise ValueError("watershed_gradient_sigma must be finite and greater than zero")
        if self.foreground_seed_erosion_iterations < 0:
            raise ValueError("foreground_seed_erosion_iterations cannot be negative")
        if self.morphology_structuring_element != "disk":
            raise ValueError("only the paper's disk structuring element is supported")
        if self.morphology_radius < 0:
            raise ValueError("morphology_radius cannot be negative")
        if self.morphology_erosion_iterations < 0 or self.morphology_dilation_iterations < 0:
            raise ValueError("morphology iteration counts cannot be negative")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, object]) -> Mustaqeem2012Config:
        """Build the baseline config from the nested YAML section."""

        watershed = _mapping_section(mapping, "watershed")
        morphology = _mapping_section(mapping, "morphology")
        threshold_mode_value = _as_string(mapping.get("threshold_mode", "absolute"))
        if threshold_mode_value not in {"absolute", "quantile"}:
            raise ValueError("threshold_mode must be 'absolute' or 'quantile'")
        connectivity_value = _as_int(watershed.get("connectivity", 8))
        if connectivity_value not in {4, 8}:
            raise ValueError("watershed connectivity must be 4 or 8")
        structuring_element_value = _as_string(morphology.get("structuring_element", "disk"))
        if structuring_element_value != "disk":
            raise ValueError("only the paper's disk structuring element is supported")
        return cls(
            median_filter_size=_as_int(mapping.get("median_filter_size", 3)),
            gaussian_sigma=_as_float(mapping.get("gaussian_sigma", 1.0)),
            threshold_mode=cast(ThresholdMode, threshold_mode_value),
            threshold_value=_as_float(mapping.get("threshold_value", 128.0)),
            watershed_connectivity=cast(WatershedConnectivity, connectivity_value),
            watershed_gradient_sigma=_as_float(watershed.get("gradient_sigma", 1.0)),
            foreground_seed_erosion_iterations=_as_int(
                watershed.get("foreground_seed_erosion_iterations", 1)
            ),
            morphology_structuring_element=cast(
                MorphologyStructuringElement, structuring_element_value
            ),
            morphology_radius=_as_int(morphology.get("radius", 1)),
            morphology_erosion_iterations=_as_int(morphology.get("erosion_iterations", 1)),
            morphology_dilation_iterations=_as_int(morphology.get("dilation_iterations", 1)),
        )

    def as_mapping(self) -> dict[str, object]:
        """Return a JSON-compatible parameter mapping for cache identity."""

        return asdict(self)


@dataclass(slots=True)
class Mustaqeem2012Result:
    """Intermediate and final outputs of the 2-D baseline."""

    denoised: np.ndarray
    high_pass: np.ndarray
    enhanced: np.ndarray
    threshold_mask: np.ndarray
    watershed_labels: np.ndarray
    watershed_mask: np.ndarray
    tumor_mask: np.ndarray
    threshold_used: float
    stage_result: StageResult


def _mapping_section(mapping: Mapping[str, object], name: str) -> Mapping[str, object]:
    value = mapping.get(name, {})
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return value


def _as_int(value: object) -> int:
    if not isinstance(value, (str, int, float)):
        raise TypeError(f"expected an integer-compatible value, received {type(value).__name__}")
    return int(value)


def _as_float(value: object) -> float:
    if not isinstance(value, (str, int, float)):
        raise TypeError(f"expected a float-compatible value, received {type(value).__name__}")
    return float(value)


def _as_string(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"expected a string value, received {type(value).__name__}")
    return value


def _disk_footprint(radius: int) -> np.ndarray:
    coordinates = np.arange(-radius, radius + 1)
    yy, xx = np.meshgrid(coordinates, coordinates, indexing="ij")
    return (xx * xx + yy * yy <= radius * radius).astype(bool)


def _neighbor_offsets(connectivity: int) -> tuple[tuple[int, int], ...]:
    offsets = [
        (row_offset, column_offset)
        for row_offset in (-1, 0, 1)
        for column_offset in (-1, 0, 1)
        if (row_offset, column_offset) != (0, 0)
    ]
    if connectivity == 4:
        offsets = [offset for offset in offsets if sum(abs(value) for value in offset) == 1]
    return tuple(offsets)


def _gradient_magnitude(image: np.ndarray, sigma: float) -> np.ndarray:
    smoothed = ndimage.gaussian_filter(image, sigma=sigma, mode="reflect")
    if min(image.shape) < 2:
        return np.zeros_like(image, dtype=np.float32)
    row_gradient, column_gradient = np.gradient(smoothed)
    return np.hypot(row_gradient, column_gradient).astype(np.float32, copy=False)


def _build_markers(
    threshold_mask: np.ndarray,
    footprint: np.ndarray,
    connectivity: int,
    erosion_iterations: int,
) -> np.ndarray:
    """Create explicit background and foreground markers for flooding.

    The paper says markers may be explicit or determined by morphological tools
    but does not define an automatic rule. Here foreground markers are connected
    components of the threshold mask after configurable erosion, while image
    border pixels are background markers.
    """

    structure = ndimage.generate_binary_structure(2, 2 if connectivity == 8 else 1)
    foreground = threshold_mask
    if erosion_iterations:
        foreground = ndimage.binary_erosion(
            foreground,
            structure=footprint,
            iterations=erosion_iterations,
            border_value=0,
        )
    if not np.any(foreground) and np.any(threshold_mask):
        foreground = threshold_mask.copy()

    connected, component_count = ndimage.label(foreground, structure=structure)
    markers = np.zeros(threshold_mask.shape, dtype=np.int32)
    markers[0, :] = 1
    markers[-1, :] = 1
    markers[:, 0] = 1
    markers[:, -1] = 1
    for component_index in range(1, component_count + 1):
        markers[connected == component_index] = component_index + 1
    return markers


def _marker_controlled_watershed(
    gradient: np.ndarray,
    markers: np.ndarray,
    connectivity: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Flood a gradient from markers and record one-pixel watershed boundaries."""

    labels = markers.copy()
    watershed_lines = np.zeros(labels.shape, dtype=bool)
    offsets = _neighbor_offsets(connectivity)
    queue: list[tuple[float, int, int, int, int]] = []
    counter = itertools.count()

    for row, column in np.argwhere(markers > 0):
        label = int(markers[row, column])
        heapq.heappush(
            queue,
            (float(gradient[row, column]), next(counter), int(row), int(column), label),
        )

    while queue:
        _, _, row, column, current_label = heapq.heappop(queue)
        if labels[row, column] != current_label:
            continue
        for row_offset, column_offset in offsets:
            neighbor_row = row + row_offset
            neighbor_column = column + column_offset
            if not (0 <= neighbor_row < labels.shape[0] and 0 <= neighbor_column < labels.shape[1]):
                continue
            neighbor_label = int(labels[neighbor_row, neighbor_column])
            if neighbor_label == 0:
                labels[neighbor_row, neighbor_column] = current_label
                heapq.heappush(
                    queue,
                    (
                        float(gradient[neighbor_row, neighbor_column]),
                        next(counter),
                        neighbor_row,
                        neighbor_column,
                        current_label,
                    ),
                )
            elif neighbor_label != current_label:
                watershed_lines[row, column] = True
                watershed_lines[neighbor_row, neighbor_column] = True

    return labels, watershed_lines


def run_mustaqeem_2012(
    image: np.ndarray,
    config: Mustaqeem2012Config,
    *,
    data_source: DataSource,
) -> Mustaqeem2012Result:
    """Run the paper's 2-D sequence on one grayscale image.

    ``data_source`` is mandatory so callers cannot accidentally omit the
    synthetic-versus-real provenance tag from the stage result.
    """

    input_image = np.asarray(image)
    if input_image.ndim != 2:
        raise ValueError(f"Mustaqeem 2012 baseline requires a 2-D image; received ndim={input_image.ndim}")
    if input_image.size == 0:
        raise ValueError("Mustaqeem 2012 baseline requires a non-empty image")
    if not np.issubdtype(input_image.dtype, np.number):
        raise TypeError(f"Mustaqeem 2012 baseline requires numeric pixels; received {input_image.dtype}")
    if not np.isfinite(input_image).all():
        raise ValueError("Mustaqeem 2012 baseline does not accept NaN or infinite pixels")

    working_image = input_image.astype(np.float32, copy=False)
    denoised = ndimage.median_filter(
        working_image,
        size=config.median_filter_size,
        mode="reflect",
    ).astype(np.float32, copy=False)
    low_pass = ndimage.gaussian_filter(denoised, sigma=config.gaussian_sigma, mode="reflect")
    high_pass = denoised - low_pass
    enhanced = denoised + high_pass

    if config.threshold_mode == "absolute":
        threshold_used = config.threshold_value
    else:
        threshold_used = float(np.quantile(enhanced, config.threshold_value))
    threshold_mask = enhanced >= threshold_used

    footprint = _disk_footprint(config.morphology_radius)
    gradient = _gradient_magnitude(enhanced, config.watershed_gradient_sigma)
    markers = _build_markers(
        threshold_mask,
        footprint,
        config.watershed_connectivity,
        config.foreground_seed_erosion_iterations,
    )
    watershed_labels, watershed_lines = _marker_controlled_watershed(
        gradient,
        markers,
        config.watershed_connectivity,
    )
    watershed_mask = (watershed_labels > 1) & threshold_mask & ~watershed_lines
    eroded = ndimage.binary_erosion(
        watershed_mask,
        structure=footprint,
        iterations=config.morphology_erosion_iterations,
        border_value=0,
    )
    tumor_mask = ndimage.binary_dilation(
        eroded,
        structure=footprint,
        iterations=config.morphology_dilation_iterations,
        border_value=0,
    ).astype(bool, copy=False)

    parameters = config.as_mapping()
    warnings = [
        "Paper does not publish a numeric threshold or automatic marker rule; both are configuration-driven.",
        "This implementation is a 2-D classical baseline and has no clinical validation metrics.",
    ]
    stage_result = StageResult(
        stage_name="mustaqeem_2012_2d",
        status="succeeded",
        data_source=data_source,
        parameter_hash=parameter_hash(parameters),
        metrics={
            "input_rows": int(input_image.shape[0]),
            "input_columns": int(input_image.shape[1]),
            "threshold_used": float(threshold_used),
            "threshold_pixel_count": int(np.count_nonzero(threshold_mask)),
            "watershed_pixel_count": int(np.count_nonzero(watershed_mask)),
            "tumor_pixel_count": int(np.count_nonzero(tumor_mask)),
        },
        warnings=warnings,
    ).complete()
    return Mustaqeem2012Result(
        denoised=denoised,
        high_pass=high_pass.astype(np.float32, copy=False),
        enhanced=enhanced.astype(np.float32, copy=False),
        threshold_mask=threshold_mask,
        watershed_labels=watershed_labels,
        watershed_mask=watershed_mask,
        tumor_mask=tumor_mask,
        threshold_used=float(threshold_used),
        stage_result=stage_result,
    )
