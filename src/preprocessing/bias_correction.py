"""Bias-field correction with an explicit offline fallback."""

from __future__ import annotations

import importlib.util
import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from src.core.io_utils import ImageVolume
from src.core.schemas import DataSource, StageResult


@dataclass(frozen=True, slots=True)
class BiasCorrectionConfig:
    """N4 settings plus the deterministic local fallback settings."""

    method: str = "n4"
    shrink_factor: int = 2
    number_of_iterations: tuple[int, ...] = (50, 50, 30, 20)
    fallback_gaussian_sigma: float = 8.0
    minimum_intensity: float = 1.0e-6

    def __post_init__(self) -> None:
        if not self.method:
            raise ValueError("bias-correction method cannot be empty")
        if self.shrink_factor < 1:
            raise ValueError("shrink_factor must be positive")
        if not self.number_of_iterations or any(iteration < 1 for iteration in self.number_of_iterations):
            raise ValueError("number_of_iterations must contain positive values")
        if not math.isfinite(self.fallback_gaussian_sigma) or self.fallback_gaussian_sigma <= 0:
            raise ValueError("fallback_gaussian_sigma must be finite and greater than zero")
        if not math.isfinite(self.minimum_intensity) or self.minimum_intensity <= 0:
            raise ValueError("minimum_intensity must be finite and greater than zero")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, object]) -> BiasCorrectionConfig:
        iterations = mapping.get("number_of_iterations", (50, 50, 30, 20))
        if not isinstance(iterations, (list, tuple)):
            raise TypeError("number_of_iterations must be a list or tuple")
        return cls(
            method=_as_string(mapping.get("method", "n4")),
            shrink_factor=_as_int(mapping.get("shrink_factor", 2)),
            number_of_iterations=tuple(_as_int(value) for value in iterations),
            fallback_gaussian_sigma=_as_float(mapping.get("fallback_gaussian_sigma", 8.0)),
            minimum_intensity=_as_float(mapping.get("minimum_intensity", 1.0e-6)),
        )


@dataclass(slots=True)
class BiasCorrectionResult:
    corrected_volume: ImageVolume
    estimated_bias_field: np.ndarray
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


def _classical_bias_fallback(image: np.ndarray, config: BiasCorrectionConfig) -> tuple[np.ndarray, np.ndarray]:
    signal_mask = image > config.minimum_intensity
    smooth_mask = ndimage.gaussian_filter(
        signal_mask.astype(np.float32),
        sigma=config.fallback_gaussian_sigma,
        mode="nearest",
    )
    smooth_image = ndimage.gaussian_filter(
        np.where(signal_mask, image, 0.0),
        sigma=config.fallback_gaussian_sigma,
        mode="nearest",
    )
    estimated_field = np.divide(
        smooth_image,
        smooth_mask,
        out=np.ones_like(image, dtype=np.float32),
        where=smooth_mask > config.minimum_intensity,
    )
    valid_field = estimated_field[signal_mask]
    if valid_field.size == 0:
        return image.astype(np.float32, copy=True), estimated_field
    normalizer = float(np.median(valid_field))
    normalized_field = np.divide(
        estimated_field,
        max(normalizer, config.minimum_intensity),
        out=np.ones_like(estimated_field),
        where=estimated_field > config.minimum_intensity,
    )
    corrected = np.where(
        signal_mask,
        image / np.maximum(normalized_field, config.minimum_intensity),
        0.0,
    ).astype(np.float32, copy=False)
    return corrected, normalized_field.astype(np.float32, copy=False)


def _simpleitk_image(volume: ImageVolume, image_array: np.ndarray) -> object:
    import SimpleITK as sitk

    if volume.metadata.coordinate_system.upper() != "LPS":
        raise ValueError("SimpleITK N4 currently requires image metadata in LPS coordinates")
    image = sitk.GetImageFromArray(image_array)
    direction_zyx = np.asarray(volume.metadata.direction, dtype=np.float64).reshape((3, 3))
    image.SetSpacing(tuple(float(value) for value in volume.metadata.spacing_mm[::-1]))
    image.SetOrigin(tuple(float(value) for value in volume.metadata.origin_mm))
    image.SetDirection(tuple(float(value) for value in direction_zyx[:, ::-1].ravel()))
    return image


def _run_n4(volume: ImageVolume, image: np.ndarray, config: BiasCorrectionConfig) -> tuple[np.ndarray, np.ndarray]:
    import SimpleITK as sitk

    signal_mask = (image > config.minimum_intensity).astype(np.uint8)
    if not np.any(signal_mask):
        raise ValueError("N4 bias correction requires nonzero signal voxels")
    itk_image = _simpleitk_image(volume, image)
    itk_mask = sitk.GetImageFromArray(signal_mask)
    itk_mask.CopyInformation(itk_image)
    factors_zyx = [
        min(config.shrink_factor, max(1, int(axis_size) // 2))
        for axis_size in image.shape
    ]
    factors_xyz = factors_zyx[::-1]
    if any(factor > 1 for factor in factors_xyz):
        fitting_image = sitk.Shrink(itk_image, factors_xyz)
        fitting_mask = sitk.Shrink(itk_mask, factors_xyz)
    else:
        fitting_image = itk_image
        fitting_mask = itk_mask
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations(list(config.number_of_iterations))
    corrector.Execute(fitting_image, fitting_mask)
    log_field = sitk.GetArrayFromImage(corrector.GetLogBiasFieldAsImage(itk_image)).astype(np.float32)
    estimated_field = np.exp(log_field).astype(np.float32)
    corrected = np.divide(
        image,
        estimated_field,
        out=np.zeros_like(image, dtype=np.float32),
        where=estimated_field > config.minimum_intensity,
    )
    corrected[signal_mask == 0] = 0.0
    return corrected, estimated_field


def run_bias_correction(
    volume: ImageVolume,
    config: BiasCorrectionConfig,
    *,
    data_source: DataSource,
) -> BiasCorrectionResult:
    """Run local SimpleITK N4 when requested, otherwise use the configured classical method."""

    image = np.asarray(volume.array, dtype=np.float32)
    if not np.isfinite(image).all():
        raise ValueError("bias correction requires finite image values")
    requested_n4 = config.method.lower() == "n4"
    fallback_used = False
    fallback_reason = None
    warnings: list[str] = []
    if requested_n4 and importlib.util.find_spec("SimpleITK") is not None:
        corrected, estimated_field = _run_n4(volume, image, config)
        method_used = "SimpleITK N4"
    else:
        corrected, estimated_field = _classical_bias_fallback(image, config)
        method_used = "classical_smooth_multiplicative_field"
        if requested_n4:
            fallback_used = True
            fallback_reason = (
                "SimpleITK is not installed; classical smooth multiplicative-field correction was used."
            )
            warnings.append("N4 was requested but unavailable; no external call or model download was attempted.")
    stage_result = StageResult(
        stage_name="bias_correction",
        status="succeeded",
        data_source=data_source,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        metrics={
            "method_requested": config.method,
            "method_used": method_used,
            "signal_voxel_count": int(np.count_nonzero(image > config.minimum_intensity)),
        },
        warnings=warnings,
    ).complete()
    return BiasCorrectionResult(
        corrected_volume=ImageVolume(array=corrected, metadata=volume.metadata),
        estimated_bias_field=estimated_field,
        stage_result=stage_result,
    )
