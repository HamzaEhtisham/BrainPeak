"""Synthetic-only Phase 3 preprocessing tests."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

import numpy as np
import yaml

from src.core.io_utils import ImageVolume
from src.core.schemas import ImageMetadata
from src.preprocessing.bias_correction import BiasCorrectionConfig, run_bias_correction
from src.preprocessing.normalize import NormalizeConfig, normalize_volume
from src.preprocessing.quality_gate import QualityGateConfig, run_quality_gate
from src.preprocessing.registration import RegistrationConfig, register_to_reference
from src.preprocessing.skull_strip import SkullStripConfig, run_skull_strip


def synthetic_volume() -> tuple[ImageVolume, np.ndarray]:
    shape = (21, 25, 27)
    z, y, x = np.indices(shape, dtype=np.float32)
    center = (np.asarray(shape, dtype=np.float32) - 1.0) / 2.0
    brain = (((z - center[0]) / 8.0) ** 2
             + ((y - center[1]) / 9.0) ** 2
             + ((x - center[2]) / 10.0) ** 2) <= 1.0
    tumor = (((z - 11.0) / 3.0) ** 2
             + ((y - 14.0) / 4.0) ** 2
             + ((x - 16.0) / 4.0) ** 2) <= 1.0
    image = np.zeros(shape, dtype=np.float32)
    image[brain] = 100.0
    image[tumor] = 220.0
    metadata = ImageMetadata(
        shape=shape,
        spacing_mm=(2.0, 1.5, 1.0),
        origin_mm=(-12.0, 3.0, 5.0),
        sequence="t2_flair",
        source_path="synthetic://phase3-ellipsoid",
    )
    return ImageVolume(array=image, metadata=metadata), brain


class PreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "pipeline.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        preprocessing = config["preprocessing"]
        cls.quality_config = QualityGateConfig.from_mapping(config["quality_gate"])
        cls.bias_config = BiasCorrectionConfig.from_mapping(preprocessing["bias_correction"])
        cls.registration_config = RegistrationConfig.from_mapping(preprocessing["registration"])
        cls.skull_config = SkullStripConfig.from_mapping(preprocessing["skull_strip"])
        cls.normalize_config = NormalizeConfig.from_mapping(preprocessing["normalize"])

    def test_quality_gate_passes_synthetic_volume_with_provenance(self) -> None:
        volume, _ = synthetic_volume()
        result = run_quality_gate(
            volume,
            self.quality_config,
            data_source="SYNTHETIC_PHANTOM",
            expected_sequences=("t2_flair",),
        )
        self.assertTrue(result.passed)
        self.assertTrue(all(result.checks.values()))
        self.assertEqual(result.stage_result.data_source, "SYNTHETIC_PHANTOM")
        self.assertFalse(result.stage_result.fallback_used)

    def test_bias_correction_runs_n4_or_reports_explicit_fallback(self) -> None:
        volume, _ = synthetic_volume()
        result = run_bias_correction(
            volume,
            self.bias_config,
            data_source="SYNTHETIC_PHANTOM",
        )
        if importlib.util.find_spec("SimpleITK") is not None:
            self.assertFalse(result.stage_result.fallback_used)
            self.assertEqual(result.stage_result.metrics["method_used"], "SimpleITK N4")
        else:
            self.assertTrue(result.stage_result.fallback_used)
            self.assertIsNotNone(result.stage_result.fallback_reason)
            self.assertEqual(
                result.stage_result.metrics["method_used"],
                "classical_smooth_multiplicative_field",
            )
        self.assertEqual(result.corrected_volume.metadata, volume.metadata)
        self.assertTrue(np.isfinite(result.corrected_volume.array).all())
        self.assertEqual(result.estimated_bias_field.shape, volume.array.shape)

    def test_registration_recovers_translation_only_fallback(self) -> None:
        reference, _ = synthetic_volume()
        moving_array = np.roll(reference.array, shift=(2, -1, 0), axis=(0, 1, 2))
        moving_metadata = reference.metadata.model_copy(
            update={"origin_mm": (4.0, 5.0, 6.0), "sequence": "t1"}
        )
        moving = ImageVolume(array=moving_array, metadata=moving_metadata)
        result = register_to_reference(
            reference,
            moving,
            RegistrationConfig(
                transform="translation",
                reference_sequence=self.registration_config.reference_sequence,
                fallback_max_translation_voxels=self.registration_config.fallback_max_translation_voxels,
                interpolation_order=self.registration_config.interpolation_order,
            ),
            data_source="SYNTHETIC_PHANTOM",
        )
        self.assertTrue(result.stage_result.fallback_used)
        self.assertAlmostEqual(result.shift_voxels[0], -2.0, delta=0.1)
        self.assertAlmostEqual(result.shift_voxels[1], 1.0, delta=0.1)
        self.assertEqual(result.registered_volume.metadata, reference.metadata)

    def test_registration_runs_local_simpleitk_affine_when_available(self) -> None:
        reference, _ = synthetic_volume()
        result = register_to_reference(
            reference,
            reference,
            RegistrationConfig(
                transform="rigid_affine",
                metric_histogram_bins=16,
                optimizer_learning_rate=0.25,
                optimizer_iterations=3,
                shrink_factors=(1,),
                smoothing_sigmas_mm=(0.0,),
            ),
            data_source="SYNTHETIC_PHANTOM",
        )
        self.assertEqual(result.registered_volume.metadata, reference.metadata)
        if importlib.util.find_spec("SimpleITK") is not None:
            self.assertFalse(result.stage_result.fallback_used)
            self.assertEqual(result.stage_result.metrics["method_used"], "SimpleITK rigid_affine")
        else:
            self.assertTrue(result.stage_result.fallback_used)

    def test_skull_strip_uses_classical_morphology(self) -> None:
        volume, brain_reference = synthetic_volume()
        result = run_skull_strip(
            volume,
            self.skull_config,
            data_source="SYNTHETIC_PHANTOM",
        )
        self.assertFalse(result.stage_result.fallback_used)
        self.assertGreater(np.count_nonzero(result.brain_mask & brain_reference), 0)
        self.assertEqual(result.stripped_volume.metadata, volume.metadata)
        self.assertEqual(result.stage_result.metrics["method_used"], "classical_morphology")

    def test_normalization_preserves_metadata_contract_and_resamples_spacing(self) -> None:
        volume, brain_reference = synthetic_volume()
        result = normalize_volume(
            volume,
            brain_reference,
            self.normalize_config,
            data_source="SYNTHETIC_PHANTOM",
        )
        self.assertEqual(result.normalized_volume.metadata.spacing_mm, (1.0, 1.0, 1.0))
        source_extent = np.asarray(volume.array.shape) - 1
        output_extent = np.asarray(result.normalized_volume.array.shape) - 1
        source_physical_extent = source_extent * np.asarray(volume.metadata.spacing_mm)
        output_physical_extent = output_extent * np.asarray(result.normalized_volume.metadata.spacing_mm)
        np.testing.assert_allclose(output_physical_extent, source_physical_extent)
        self.assertEqual(result.resampled_brain_mask.dtype, np.bool_)
        self.assertEqual(result.normalized_volume.metadata.origin_mm, volume.metadata.origin_mm)
        self.assertEqual(result.normalized_volume.metadata.direction, volume.metadata.direction)
        self.assertEqual(result.normalized_volume.array.shape, result.normalized_volume.metadata.shape)
        self.assertEqual(result.resampled_brain_mask.shape, result.normalized_volume.array.shape)
        self.assertEqual(result.stage_result.data_source, "SYNTHETIC_PHANTOM")
        self.assertTrue(np.isfinite(result.normalized_volume.array).all())
        inside = result.normalized_volume.array[result.resampled_brain_mask]
        self.assertAlmostEqual(float(np.mean(inside)), 0.0, delta=0.1)
        self.assertAlmostEqual(float(np.std(inside)), 1.0, delta=0.1)


if __name__ == "__main__":
    unittest.main()
