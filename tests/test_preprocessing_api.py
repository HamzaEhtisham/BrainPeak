"""Preprocess-route integration tests with explicit synthetic sequences."""

from __future__ import annotations

import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import yaml
from fastapi.testclient import TestClient

from src.api.app import _quality_gate_rejection_details, app
from src.core.io_utils import ImageVolume, load_npz_volume, save_volume
from src.core.schemas import ImageMetadata
from src.preprocessing.quality_gate import QualityGateConfig, run_quality_gate


class PreprocessApiTests(unittest.TestCase):
    def test_quality_gate_rejection_includes_failed_check_and_measured_values(self) -> None:
        config = QualityGateConfig(min_snr_db=1_000_000.0)
        array = np.arange(64, dtype=np.float32).reshape((4, 4, 4))
        volume = ImageVolume(
            array,
            ImageMetadata(shape=array.shape, spacing_mm=(1.0, 1.0, 1.0), sequence="t1ce"),
        )
        result = run_quality_gate(
            volume,
            config,
            data_source="SYNTHETIC_PHANTOM",
            expected_sequences=("t1ce",),
        )

        self.assertFalse(result.passed)
        details = _quality_gate_rejection_details({"t1ce": result}, config)
        self.assertIn("t1ce failed checks [snr]", details)
        self.assertIn("SNR=", details)
        self.assertIn("Laplacian variance=", details)
        self.assertIn("minimum 1e+06", details)

    def test_converted_anisotropic_inputs_preprocess_on_source_grid_and_view(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            project_root = Path(directory)
            raw_root = project_root / "data" / "raw"
            input_root = raw_root / "phantom_case"
            input_root.mkdir(parents=True)
            config = {
                "project": {"data_source": "SYNTHETIC_PHANTOM"},
                "paths": {"raw_data": "data/raw"},
                "quality_gate": {
                    "min_snr_db": -100.0,
                    "max_laplacian_variance": 1.0e9,
                    "max_clipped_voxel_fraction": 1.0,
                    "clipping_lower_bound": None,
                    "clipping_upper_bound": None,
                    "background_quantile": 0.1,
                    "signal_quantile": 0.9,
                    "require_expected_sequences": False,
                },
                "preprocessing": {
                    "bias_correction": {
                        "method": "n4",
                        "shrink_factor": 1,
                        "number_of_iterations": [2],
                        "fallback_gaussian_sigma": 2.0,
                        "minimum_intensity": 1.0e-6,
                    },
                    "registration": {
                        "enabled": True,
                        "transform": "rigid_affine",
                        "reference_sequence": "t2_flair",
                        "fallback_max_translation_voxels": 32.0,
                        "interpolation_order": 1,
                        "metric_histogram_bins": 16,
                        "optimizer_learning_rate": 0.25,
                        "optimizer_iterations": 2,
                        "shrink_factors": [1],
                        "smoothing_sigmas_mm": [0.0],
                    },
                    "skull_strip": {
                        "method": "classical_watershed",
                        "brain_threshold_quantile": 0.1,
                        "connectivity": 26,
                        "closing_iterations": 0,
                        "opening_iterations": 0,
                        "minimum_component_voxels": 10,
                    },
                    "normalize": {
                        "method": "zscore_inside_brain_mask",
                        "target_spacing_mm": [1.0, 1.0, 1.0],
                        "interpolation_order": 1,
                        "minimum_standard_deviation": 1.0e-6,
                    },
                },
            }
            config_directory = project_root / "configs"
            config_directory.mkdir()
            (config_directory / "pipeline.yaml").write_text(
                yaml.safe_dump(config),
                encoding="utf-8",
            )
            shape = (15, 17, 19)
            z, y, x = np.indices(shape, dtype=np.float32)
            brain = (((z - 7.0) / 6.0) ** 2 + ((y - 8.0) / 7.0) ** 2 + ((x - 9.0) / 8.0) ** 2) <= 1.0
            image = np.where(brain, 100.0, 0.0).astype(np.float32)
            metadata = ImageMetadata(
                shape=shape,
                spacing_mm=(1.0, 3.0, 3.0),
                origin_mm=(10.0, -5.0, 2.0),
                sequence="synthetic_phantom",
            )
            request_payload = {"data_source": "SYNTHETIC_PHANTOM"}
            for sequence in ("t1", "t1ce", "t2", "t2_flair"):
                relative_path = f"phantom_case/{sequence}.nii.gz"
                save_volume(input_root / f"{sequence}.nii.gz", ImageVolume(image.copy(), metadata))
                request_payload[f"{sequence}_path"] = f" {relative_path} "

            workspace_root = project_root / "data" / "workspace"
            case_workspace = workspace_root / "phantom_case"
            case_workspace.mkdir(parents=True)
            (case_workspace / "input_manifest.json").write_text(
                '{"source_kind":"pseudo_3d_from_2d",'
                '"is_pseudo_3d":true,"single_channel_replicated":true,'
                '"exclude_from_clinical_benchmarks":true}',
                encoding="utf-8",
            )
            with (
                patch("src.api.app.PROJECT_ROOT", project_root),
                patch("src.api.app.WORKSPACE_ROOT", workspace_root),
            ):
                client = TestClient(app)

                def submit_and_read() -> dict[str, object]:
                    response = client.post("/api/cases/phantom_case/preprocess", json=request_payload)
                    self.assertEqual(response.status_code, 202)
                    return client.get(response.json()["status_url"]).json()

                first_job = submit_and_read()
                second_job = submit_and_read()
                preprocessing_root = case_workspace / "preprocessing"
                brain_mask = load_npz_volume(next(preprocessing_root.glob("*/brain_mask.npz")))
                normalized_flair = load_npz_volume(
                    next(preprocessing_root.glob("*/t2_flair_normalized.npz"))
                )
                self.assertEqual(brain_mask.array.shape, normalized_flair.array.shape)
                self.assertEqual(brain_mask.metadata, normalized_flair.metadata)
                self.assertEqual(brain_mask.array.shape, shape)
                self.assertEqual(brain_mask.metadata.spacing_mm, metadata.spacing_mm)
                self.assertEqual(
                    client.get("/api/cases/phantom_case/slice?index=7").status_code,
                    200,
                )
                mesh_response = client.get("/api/cases/phantom_case/mesh3d?include_gt=false")
                self.assertEqual(mesh_response.status_code, 200)
                self.assertTrue(mesh_response.json()["available"])
                self.assertTrue(mesh_response.json()["is_pseudo_3d"])
                self.assertTrue(mesh_response.json()["exclude_from_clinical_benchmarks"])

        self.assertEqual(first_job["status"], "succeeded", first_job.get("traceback"))
        self.assertFalse(first_job["cache_hit"])
        self.assertEqual(first_job["data_source"], "SYNTHETIC_PHANTOM")
        self.assertEqual(first_job["stage_result"]["metrics"]["n4_sequence_count"], 4)
        self.assertEqual(first_job["stage_result"]["metrics"]["simpleitk_registration_count"], 3)
        self.assertEqual(len(first_job["artifacts"]), 5)
        self.assertEqual(second_job["status"], "succeeded", second_job.get("traceback"))
        self.assertTrue(second_job["cache_hit"])

    def test_preprocess_request_requires_all_four_explicit_sequences(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with patch("src.api.app.WORKSPACE_ROOT", Path(directory)):
                response = TestClient(app).post(
                    "/api/cases/case/preprocess",
                    json={"t1_path": "case/t1.nii.gz"},
                )
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
