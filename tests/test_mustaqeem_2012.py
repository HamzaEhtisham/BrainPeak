"""Synthetic-only tests for the verified Mustaqeem 2012 2-D sequence."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import yaml

from src.baselines.mustaqeem_2012 import Mustaqeem2012Config, run_mustaqeem_2012


def synthetic_brain_slice(shape: tuple[int, int] = (65, 65)) -> tuple[np.ndarray, np.ndarray]:
    """Return a deterministic grayscale brain/tumor phantom and its tumor mask."""

    row, column = np.indices(shape, dtype=np.float32)
    center_row = (shape[0] - 1) / 2.0
    center_column = (shape[1] - 1) / 2.0
    brain = ((row - center_row) ** 2 + (column - center_column) ** 2) <= 26.0**2
    tumor = ((row - 36.0) / 9.0) ** 2 + ((column - 30.0) / 7.0) ** 2 <= 1.0
    image = np.zeros(shape, dtype=np.float32)
    image[brain] = 40.0
    image[tumor] = 220.0
    image[12, 12] = 255.0  # deterministic impulse noise for median-filter coverage
    return image, tumor


class Mustaqeem2012Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "pipeline.yaml"
        pipeline_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        cls.config = Mustaqeem2012Config.from_mapping(
            pipeline_config["baseline"]["mustaqeem_2012"]
        )

    def test_config_matches_documented_paper_sequence(self) -> None:
        self.assertEqual(self.config.median_filter_size, 3)
        self.assertEqual(self.config.threshold_mode, "absolute")
        self.assertEqual(self.config.morphology_structuring_element, "disk")
        self.assertEqual(self.config.morphology_radius, 1)

    def test_synthetic_tumor_is_detected_and_provenance_is_tagged(self) -> None:
        image, reference_tumor = synthetic_brain_slice()
        result = run_mustaqeem_2012(
            image,
            self.config,
            data_source="SYNTHETIC_PHANTOM",
        )

        self.assertEqual(result.stage_result.data_source, "SYNTHETIC_PHANTOM")
        self.assertEqual(result.stage_result.status, "succeeded")
        self.assertFalse(result.stage_result.fallback_used)
        self.assertEqual(result.tumor_mask.dtype, np.bool_)
        self.assertEqual(result.tumor_mask.shape, image.shape)
        self.assertGreater(np.count_nonzero(result.tumor_mask), 0)
        intersection = np.count_nonzero(result.tumor_mask & reference_tumor)
        self.assertGreater(intersection, 0)
        self.assertFalse(np.any(result.tumor_mask[[0, -1], :]))
        self.assertFalse(np.any(result.tumor_mask[:, [0, -1]]))

    def test_threshold_is_configuration_driven(self) -> None:
        image, _ = synthetic_brain_slice()
        lower_threshold = Mustaqeem2012Config(threshold_value=100.0)
        higher_threshold = Mustaqeem2012Config(threshold_value=230.0)
        lower_result = run_mustaqeem_2012(
            image,
            lower_threshold,
            data_source="SYNTHETIC_PHANTOM",
        )
        higher_result = run_mustaqeem_2012(
            image,
            higher_threshold,
            data_source="SYNTHETIC_PHANTOM",
        )
        self.assertGreater(
            lower_result.stage_result.metrics["threshold_pixel_count"],
            higher_result.stage_result.metrics["threshold_pixel_count"],
        )

    def test_invalid_input_and_parameters_fail_loudly(self) -> None:
        with self.assertRaises(ValueError):
            Mustaqeem2012Config(median_filter_size=2)
        with self.assertRaises(ValueError):
            Mustaqeem2012Config(threshold_mode="quantile", threshold_value=2.0)
        with self.assertRaises(ValueError):
            run_mustaqeem_2012(
                np.zeros((2, 2, 2), dtype=np.float32),
                self.config,
                data_source="SYNTHETIC_PHANTOM",
            )


if __name__ == "__main__":
    unittest.main()
