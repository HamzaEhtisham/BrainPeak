"""Preprocessing stages for quality control and volume preparation."""

from .bias_correction import BiasCorrectionConfig, BiasCorrectionResult, run_bias_correction
from .normalize import NormalizeConfig, NormalizeResult, normalize_volume
from .quality_gate import QualityGateConfig, QualityGateResult, run_quality_gate
from .registration import RegistrationConfig, RegistrationResult, register_to_reference
from .skull_strip import SkullStripConfig, SkullStripResult, run_skull_strip

__all__ = [
    "BiasCorrectionConfig",
    "BiasCorrectionResult",
    "NormalizeConfig",
    "NormalizeResult",
    "QualityGateConfig",
    "QualityGateResult",
    "RegistrationConfig",
    "RegistrationResult",
    "SkullStripConfig",
    "SkullStripResult",
    "normalize_volume",
    "register_to_reference",
    "run_bias_correction",
    "run_quality_gate",
    "run_skull_strip",
]
