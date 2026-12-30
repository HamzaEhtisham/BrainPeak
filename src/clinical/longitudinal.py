"""Longitudinal timepoint alignment using the verified local registration path."""

from __future__ import annotations

from dataclasses import dataclass

from src.core.io_utils import ImageVolume
from src.core.schemas import DataSource, StageResult
from src.preprocessing.registration import RegistrationConfig, register_to_reference


@dataclass(slots=True)
class LongitudinalRegistrationResult:
    baseline: ImageVolume
    registered_followup: ImageVolume
    shift_voxels: tuple[float, float, float]
    stage_result: StageResult


def register_followup_to_baseline(
    baseline: ImageVolume,
    followup: ImageVolume,
    config: RegistrationConfig,
    *,
    data_source: DataSource,
) -> LongitudinalRegistrationResult:
    result = register_to_reference(
        baseline,
        followup,
        config,
        data_source=data_source,
    )
    stage_result = result.stage_result.model_copy(
        update={
            "stage_name": "longitudinal_registration",
            "warnings": [
                *result.stage_result.warnings,
                "Timepoint-2 was aligned into the baseline frame using the local registration path.",
            ],
        }
    )
    return LongitudinalRegistrationResult(
        baseline=baseline,
        registered_followup=result.registered_volume,
        shift_voxels=result.shift_voxels,
        stage_result=stage_result,
    )
