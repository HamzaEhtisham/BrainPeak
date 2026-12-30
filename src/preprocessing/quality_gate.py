"""Quality checks for local MRI volumes before preprocessing."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from src.core.io_utils import ImageVolume
from src.core.schemas import DataSource, StageResult


@dataclass(frozen=True, slots=True)
class QualityGateConfig:
    """Configurable quality thresholds; values are not clinical defaults."""

    min_snr_db: float = 10.0
    max_laplacian_variance: float = 1_000_000.0
    max_clipped_voxel_fraction: float = 0.01
    clipping_lower_bound: float | None = None
    clipping_upper_bound: float | None = None
    background_quantile: float = 0.10
    signal_quantile: float = 0.90
    require_expected_sequences: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.min_snr_db):
            raise ValueError("min_snr_db must be finite")
        if not math.isfinite(self.max_laplacian_variance) or self.max_laplacian_variance < 0:
            raise ValueError("max_laplacian_variance must be finite and non-negative")
        if not 0.0 <= self.max_clipped_voxel_fraction <= 1.0:
            raise ValueError("max_clipped_voxel_fraction must be between zero and one")
        if self.clipping_lower_bound is not None and not math.isfinite(self.clipping_lower_bound):
            raise ValueError("clipping_lower_bound must be finite when provided")
        if self.clipping_upper_bound is not None and not math.isfinite(self.clipping_upper_bound):
            raise ValueError("clipping_upper_bound must be finite when provided")
        if (
            self.clipping_lower_bound is not None
            and self.clipping_upper_bound is not None
            and self.clipping_lower_bound >= self.clipping_upper_bound
        ):
            raise ValueError("clipping_lower_bound must be below clipping_upper_bound")
        if not 0.0 <= self.background_quantile <= 1.0:
            raise ValueError("background_quantile must be between zero and one")
        if not 0.0 <= self.signal_quantile <= 1.0:
            raise ValueError("signal_quantile must be between zero and one")
        if self.background_quantile >= self.signal_quantile:
            raise ValueError("background_quantile must be below signal_quantile")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, object]) -> QualityGateConfig:
        return cls(
            min_snr_db=_as_float(mapping.get("min_snr_db", 10.0)),
            max_laplacian_variance=_as_float(mapping.get("max_laplacian_variance", 1_000_000.0)),
            max_clipped_voxel_fraction=_as_float(mapping.get("max_clipped_voxel_fraction", 0.01)),
            clipping_lower_bound=_optional_float(mapping.get("clipping_lower_bound")),
            clipping_upper_bound=_optional_float(mapping.get("clipping_upper_bound")),
            background_quantile=_as_float(mapping.get("background_quantile", 0.10)),
            signal_quantile=_as_float(mapping.get("signal_quantile", 0.90)),
            require_expected_sequences=bool(mapping.get("require_expected_sequences", False)),
        )


@dataclass(slots=True)
class QualityGateResult:
    """Measured quality values and the stage envelope."""

    passed: bool
    snr_db: float
    laplacian_variance: float
    clipped_voxel_fraction: float
    sequence_ok: bool
    checks: dict[str, bool]
    stage_result: StageResult


def _as_float(value: object) -> float:
    if not isinstance(value, (str, int, float)):
        raise TypeError(f"expected a numeric value, received {type(value).__name__}")
    return float(value)


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    return _as_float(value)


def _snr_db(image: np.ndarray, config: QualityGateConfig) -> float:
    values = image[np.isfinite(image)]
    if values.size == 0:
        return float("-inf")
    background_cutoff = float(np.quantile(values, config.background_quantile))
    signal_cutoff = float(np.quantile(values, config.signal_quantile))
    background = values[values <= background_cutoff]
    signal = values[values >= signal_cutoff]
    if background.size == 0 or signal.size == 0:
        return float("-inf")
    noise_std = float(np.std(background))
    signal_mean = abs(float(np.mean(signal)))
    if noise_std == 0.0:
        return float("inf") if signal_mean > 0.0 else float("-inf")
    if signal_mean == 0.0:
        return float("-inf")
    return float(20.0 * np.log10(signal_mean / noise_std))


def _clipped_fraction(image: np.ndarray, config: QualityGateConfig) -> float:
    clipped = np.zeros(image.shape, dtype=bool)
    if config.clipping_lower_bound is not None:
        clipped |= image <= config.clipping_lower_bound
    if config.clipping_upper_bound is not None:
        clipped |= image >= config.clipping_upper_bound
    return float(np.count_nonzero(clipped) / image.size)


def run_quality_gate(
    volume: ImageVolume,
    config: QualityGateConfig,
    *,
    data_source: DataSource,
    expected_sequences: Sequence[str] | None = None,
) -> QualityGateResult:
    """Evaluate sequence, SNR, blur, and clipping checks for one volume."""

    image = np.asarray(volume.array, dtype=np.float32)
    if not np.isfinite(image).all():
        raise ValueError("quality gate requires finite image values")

    expected = tuple(expected_sequences or ())
    sequence_ok = True
    if config.require_expected_sequences:
        sequence_ok = bool(expected) and volume.metadata.sequence in expected
    snr_db = _snr_db(image, config)
    laplacian_variance = float(np.var(ndimage.laplace(image)))
    clipped_fraction = _clipped_fraction(image, config)
    checks = {
        "sequence": sequence_ok,
        "snr": snr_db >= config.min_snr_db,
        "blur": laplacian_variance <= config.max_laplacian_variance,
        "clipping": clipped_fraction <= config.max_clipped_voxel_fraction,
    }
    passed = all(checks.values())
    warnings: list[str] = []
    if config.clipping_lower_bound is None and config.clipping_upper_bound is None:
        warnings.append("Clipping bounds were not configured; clipping check is structurally inactive.")
    if not sequence_ok:
        warnings.append("Expected sequence check failed or no expected sequence list was supplied.")
    if not passed:
        warnings.append("Quality gate rejected the volume; downstream processing should stop or be reviewed.")

    stage_result = StageResult(
        stage_name="quality_gate",
        status="succeeded",
        data_source=data_source,
        metrics={
            "quality_passed": passed,
            "snr_db": snr_db,
            "laplacian_variance": laplacian_variance,
            "clipped_voxel_fraction": clipped_fraction,
            "sequence_ok": sequence_ok,
        },
        warnings=warnings,
    ).complete()
    return QualityGateResult(
        passed=passed,
        snr_db=snr_db,
        laplacian_variance=laplacian_variance,
        clipped_voxel_fraction=clipped_fraction,
        sequence_ok=sequence_ok,
        checks=checks,
        stage_result=stage_result,
    )
