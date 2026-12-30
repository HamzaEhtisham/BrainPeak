"""Rigid-registration boundary with a translation-only local fallback."""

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
class RegistrationConfig:
    transform: str = "rigid_affine"
    reference_sequence: str = "t2_flair"
    fallback_max_translation_voxels: float = 32.0
    interpolation_order: int = 1
    metric_histogram_bins: int = 50
    optimizer_learning_rate: float = 1.0
    optimizer_iterations: int = 100
    shrink_factors: tuple[int, ...] = (4, 2, 1)
    smoothing_sigmas_mm: tuple[float, ...] = (2.0, 1.0, 0.0)

    def __post_init__(self) -> None:
        if not self.transform:
            raise ValueError("registration transform cannot be empty")
        if not self.reference_sequence:
            raise ValueError("reference_sequence cannot be empty")
        if (
            not math.isfinite(self.fallback_max_translation_voxels)
            or self.fallback_max_translation_voxels <= 0
        ):
            raise ValueError("fallback_max_translation_voxels must be finite and greater than zero")
        if self.interpolation_order not in {0, 1, 3}:
            raise ValueError("interpolation_order must be 0, 1, or 3")
        if self.transform not in {"rigid", "rigid_affine", "translation"}:
            raise ValueError("transform must be rigid, rigid_affine, or translation")
        if self.metric_histogram_bins < 2 or self.optimizer_iterations < 1:
            raise ValueError("registration bins and optimizer_iterations must be positive")
        if not math.isfinite(self.optimizer_learning_rate) or self.optimizer_learning_rate <= 0:
            raise ValueError("optimizer_learning_rate must be finite and positive")
        if (
            not self.shrink_factors
            or len(self.shrink_factors) != len(self.smoothing_sigmas_mm)
            or any(factor < 1 for factor in self.shrink_factors)
            or any(not math.isfinite(sigma) or sigma < 0 for sigma in self.smoothing_sigmas_mm)
        ):
            raise ValueError("registration pyramid factors and smoothing sigmas must be valid and equal-length")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, object]) -> RegistrationConfig:
        shrink_factors = mapping.get("shrink_factors", (4, 2, 1))
        smoothing_sigmas = mapping.get("smoothing_sigmas_mm", (2.0, 1.0, 0.0))
        if not isinstance(shrink_factors, (tuple, list)) or not isinstance(smoothing_sigmas, (tuple, list)):
            raise TypeError("registration pyramid settings must be lists or tuples")
        return cls(
            transform=_as_string(mapping.get("transform", "rigid_affine")),
            reference_sequence=_as_string(mapping.get("reference_sequence", "t2_flair")),
            fallback_max_translation_voxels=_as_float(
                mapping.get("fallback_max_translation_voxels", 32.0)
            ),
            interpolation_order=_as_int(mapping.get("interpolation_order", 1)),
            metric_histogram_bins=_as_int(mapping.get("metric_histogram_bins", 50)),
            optimizer_learning_rate=_as_float(mapping.get("optimizer_learning_rate", 1.0)),
            optimizer_iterations=_as_int(mapping.get("optimizer_iterations", 100)),
            shrink_factors=tuple(_as_int(value) for value in shrink_factors),
            smoothing_sigmas_mm=tuple(_as_float(value) for value in smoothing_sigmas),
        )


@dataclass(slots=True)
class RegistrationResult:
    registered_volume: ImageVolume
    shift_voxels: tuple[float, float, float]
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


def _phase_correlation_shift(reference: np.ndarray, moving: np.ndarray) -> np.ndarray:
    reference_centered = reference.astype(np.float32, copy=False) - float(np.mean(reference))
    moving_centered = moving.astype(np.float32, copy=False) - float(np.mean(moving))
    reference_spectrum = np.fft.fftn(reference_centered)
    moving_spectrum = np.fft.fftn(moving_centered)
    cross_power = reference_spectrum * np.conjugate(moving_spectrum)
    magnitude = np.abs(cross_power)
    normalized = np.divide(cross_power, magnitude, out=np.zeros_like(cross_power), where=magnitude > 0)
    correlation = np.fft.ifftn(normalized).real
    peak = np.asarray(np.unravel_index(int(np.argmax(correlation)), correlation.shape), dtype=np.float32)
    shape = np.asarray(reference.shape, dtype=np.float32)
    peak[peak > shape / 2.0] -= shape[peak > shape / 2.0]
    return peak


def _to_sitk_image(volume: ImageVolume) -> object:
    import SimpleITK as sitk

    if volume.metadata.coordinate_system.upper() != "LPS":
        raise ValueError("SimpleITK registration currently requires LPS coordinates")
    itk_image = sitk.GetImageFromArray(np.asarray(volume.array, dtype=np.float32))
    direction_zyx = np.asarray(volume.metadata.direction, dtype=np.float64).reshape((3, 3))
    itk_image.SetSpacing(tuple(float(value) for value in volume.metadata.spacing_mm[::-1]))
    itk_image.SetOrigin(tuple(float(value) for value in volume.metadata.origin_mm))
    itk_image.SetDirection(tuple(float(value) for value in direction_zyx[:, ::-1].ravel()))
    return itk_image


def _register_simpleitk(
    reference: ImageVolume,
    moving: ImageVolume,
    config: RegistrationConfig,
) -> tuple[np.ndarray, tuple[float, float, float], str]:
    import SimpleITK as sitk

    fixed_image = _to_sitk_image(reference)
    moving_image = _to_sitk_image(moving)
    transform = sitk.Euler3DTransform() if config.transform == "rigid" else sitk.AffineTransform(3)
    initial_transform = sitk.CenteredTransformInitializer(
        fixed_image,
        moving_image,
        transform,
        sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )
    registration = sitk.ImageRegistrationMethod()
    registration.SetMetricAsMattesMutualInformation(config.metric_histogram_bins)
    registration.SetMetricSamplingStrategy(registration.NONE)
    registration.SetInterpolator(sitk.sitkLinear)
    registration.SetOptimizerAsGradientDescent(
        config.optimizer_learning_rate,
        config.optimizer_iterations,
    )
    registration.SetOptimizerScalesFromPhysicalShift()
    registration.SetShrinkFactorsPerLevel(list(config.shrink_factors))
    registration.SetSmoothingSigmasPerLevel(list(config.smoothing_sigmas_mm))
    registration.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    registration.SetInitialTransform(initial_transform, inPlace=True)
    final_transform = registration.Execute(fixed_image, moving_image)
    interpolators = {0: sitk.sitkNearestNeighbor, 1: sitk.sitkLinear, 3: sitk.sitkBSpline}
    resampled = sitk.Resample(
        moving_image,
        fixed_image,
        final_transform,
        interpolators[config.interpolation_order],
        float(np.min(moving.array)),
        sitk.sitkFloat32,
    )
    registered_array = sitk.GetArrayFromImage(resampled).astype(np.float32, copy=False)
    translation_xyz = np.asarray(final_transform.GetTranslation(), dtype=np.float64)
    spacing_xyz = np.asarray(reference.metadata.spacing_mm, dtype=np.float64)[::-1]
    shift_zyx = tuple(float(value) for value in (translation_xyz / spacing_xyz)[::-1])
    stop_condition = registration.GetOptimizerStopConditionDescription()
    return registered_array, shift_zyx, stop_condition


def register_to_reference(
    reference: ImageVolume,
    moving: ImageVolume,
    config: RegistrationConfig,
    *,
    data_source: DataSource,
) -> RegistrationResult:
    """Register a moving volume to the reference with a local affine or explicit translation fallback."""

    if not np.isfinite(reference.array).all() or not np.isfinite(moving.array).all():
        raise ValueError("registration requires finite reference and moving volumes")

    if config.transform != "translation" and importlib.util.find_spec("SimpleITK") is not None:
        registered, shift_zyx, stop_condition = _register_simpleitk(reference, moving, config)
        stage_result = StageResult(
            stage_name="registration",
            status="succeeded",
            data_source=data_source,
            metrics={
                "method_used": f"SimpleITK {config.transform}",
                "shift_row_voxels": shift_zyx[0],
                "shift_column_voxels": shift_zyx[1],
                "shift_depth_voxels": shift_zyx[2],
                "optimizer_stop_condition": stop_condition,
            },
            warnings=[],
        ).complete()
        return RegistrationResult(
            registered_volume=ImageVolume(array=registered, metadata=reference.metadata),
            shift_voxels=shift_zyx,
            stage_result=stage_result,
        )

    if reference.array.shape != moving.array.shape:
        raise ValueError("translation fallback requires identical reference and moving shapes")
    if reference.metadata.spacing_mm != moving.metadata.spacing_mm:
        raise ValueError("translation fallback requires identical voxel spacing")
    estimated_shift = _phase_correlation_shift(reference.array, moving.array)
    clipped_shift = np.clip(
        estimated_shift,
        -config.fallback_max_translation_voxels,
        config.fallback_max_translation_voxels,
    )
    fill_value = float(np.min(moving.array))
    registered = ndimage.shift(
        moving.array.astype(np.float32, copy=False),
        shift=tuple(float(value) for value in clipped_shift),
        order=config.interpolation_order,
        mode="constant",
        cval=fill_value,
        prefilter=config.interpolation_order > 1,
    ).astype(np.float32, copy=False)
    warnings = [
        "Translation-only FFT phase-correlation fallback used; rotation and affine terms were not estimated.",
    ]
    if config.transform != "translation":
        warnings.append("SimpleITK is unavailable; the configured translation fallback was used.")
    stage_result = StageResult(
        stage_name="registration",
        status="succeeded",
        data_source=data_source,
        fallback_used=True,
        fallback_reason=(
            f"Requested '{config.transform}' registration is unavailable; translation-only phase correlation was used."
        ),
        metrics={
            "method_used": "scipy_fft_translation",
            "shift_row_voxels": float(clipped_shift[0]),
            "shift_column_voxels": float(clipped_shift[1]),
            "shift_depth_voxels": float(clipped_shift[2]),
            "shift_was_clipped": bool(not np.allclose(estimated_shift, clipped_shift)),
        },
        warnings=warnings,
    ).complete()
    clipped_shift_tuple = (
        float(clipped_shift[0]),
        float(clipped_shift[1]),
        float(clipped_shift[2]),
    )
    return RegistrationResult(
        registered_volume=ImageVolume(array=registered, metadata=reference.metadata),
        shift_voxels=clipped_shift_tuple,
        stage_result=stage_result,
    )
