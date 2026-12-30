"""Synthetic-only tests for local BraTS label discovery and benchmarking."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from scripts import run_benchmark
from src.core.brats import inspect_label_ids, load_brats_case
from src.core.io_utils import ImageVolume, save_volume
from src.core.schemas import ImageMetadata


class BratsIngestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.array = np.zeros((6, 7, 8), dtype=np.uint8)
        self.array[1:3, 2:5, 3:6] = 7
        self.array[3:5, 3:6, 4:7] = 12
        self.metadata = ImageMetadata(
            shape=self.array.shape,
            spacing_mm=(1.1, 1.2, 1.3),
            origin_mm=(4.0, -5.0, 6.0),
            direction=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        )

    def test_local_case_discovers_one_configured_segmentation_and_observed_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            raw_root = Path(directory) / "raw"
            case_directory = raw_root / "phantom_case"
            case_directory.mkdir(parents=True)
            path = case_directory / "phantom_seg.nii.gz"
            save_volume(path, ImageVolume(self.array, self.metadata))

            case = load_brats_case(
                raw_root,
                "phantom_case",
                segmentation_pattern="*seg.nii.gz",
            )

        self.assertEqual(case.unique_label_ids, (0, 7, 12))
        self.assertEqual(case.segmentation_path.name, "phantom_seg.nii.gz")
        np.testing.assert_array_equal(case.volume.array, self.array)
        np.testing.assert_allclose(
            case.volume.metadata.spacing_mm,
            self.metadata.spacing_mm,
            atol=1e-6,
        )

    def test_case_discovery_rejects_missing_or_ambiguous_segmentation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            case_directory = Path(directory) / "case"
            case_directory.mkdir()
            with self.assertRaisesRegex(FileNotFoundError, "found 0"):
                load_brats_case(directory, "case", segmentation_pattern="*seg.nii.gz")
            save_volume(
                case_directory / "first_seg.nii.gz",
                ImageVolume(self.array, self.metadata),
            )
            save_volume(
                case_directory / "second_seg.nii.gz",
                ImageVolume(self.array, self.metadata),
            )
            with self.assertRaisesRegex(FileNotFoundError, "found 2"):
                load_brats_case(directory, "case", segmentation_pattern="*seg.nii.gz")

    def test_label_validation_rejects_fractional_nonfinite_and_negative_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "integers"):
            inspect_label_ids(np.array([0.0, 1.5]))
        with self.assertRaisesRegex(ValueError, "finite"):
            inspect_label_ids(np.array([0.0, np.nan]))
        with self.assertRaisesRegex(ValueError, "non-negative"):
            inspect_label_ids(np.array([0, -1]))

    def test_brats_benchmark_prints_and_records_real_observed_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw_case = root / "data" / "raw" / "phantom_case"
            raw_case.mkdir(parents=True)
            reference_path = raw_case / "phantom_seg.nii.gz"
            prediction_path = root / "prediction.nii.gz"
            output_path = root / "reports" / "metrics.json"
            prediction = (self.array == 7).astype(np.uint8)
            save_volume(reference_path, ImageVolume(self.array, self.metadata))
            save_volume(prediction_path, ImageVolume(prediction, self.metadata))
            (root / "configs").mkdir()
            (root / "configs" / "pipeline.yaml").write_text(
                yaml.safe_dump(
                    {
                        "paths": {"raw_data": "data/raw"},
                        "brats": {"segmentation_pattern": "*seg.nii.gz"},
                    }
                ),
                encoding="utf-8",
            )
            output = io.StringIO()
            with patch.object(run_benchmark, "PROJECT_ROOT", root), contextlib.redirect_stdout(output):
                status = run_benchmark.main(
                    [
                        "--prediction",
                        str(prediction_path),
                        "--brats-case-id",
                        "phantom_case",
                        "--label-id",
                        "7",
                        "--output",
                        str(output_path),
                    ]
                )

            report = json.loads(output_path.read_text(encoding="utf-8"))
            printed = output.getvalue()

        self.assertEqual(status, 0)
        self.assertIn("Observed reference label IDs: [0, 7, 12]", printed)
        self.assertIn("Prediction unique label IDs: [0, 1]", printed)
        self.assertIn("Reference unique label IDs: [0, 7, 12]", printed)
        self.assertEqual(report["data_source"], "REAL_SCAN")
        self.assertEqual(report["selected_reference_label_ids"], [7])
        self.assertEqual(report["reference_unique_label_ids"], [0, 7, 12])
        self.assertEqual(report["dice"], 1.0)

    def test_benchmark_requires_explicit_multiclass_label_and_rejects_absent_id(self) -> None:
        reference = ImageVolume(self.array, self.metadata)
        prediction = ImageVolume((self.array == 7).astype(np.uint8), self.metadata)
        with self.assertRaisesRegex(ValueError, "provide one or more --label-id"):
            run_benchmark.compute_metrics(
                prediction,
                reference,
                data_source="SYNTHETIC_PHANTOM",
            )
        with self.assertRaisesRegex(ValueError, "label ID 99 is absent"):
            run_benchmark.compute_metrics(
                prediction,
                reference,
                selected_reference_label_ids=[99],
                data_source="SYNTHETIC_PHANTOM",
            )


if __name__ == "__main__":
    unittest.main()
