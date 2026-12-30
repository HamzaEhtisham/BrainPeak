"""Synthetic-only Phase 5 integration tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from src.api.app import app
from src.clinical.metrics import dice_score, hausdorff95_mm, iou_score, lesion_wise_dice
from src.clinical.rano_metrics import calculate_rano_delta
from src.clinical.report_pdf import export_clinical_summary_pdf
from src.core.io_utils import ImageVolume, load_npz_volume, save_npz_volume
from src.core.schemas import ImageMetadata, StageResult
from src.pipeline.orchestrator import PipelineOrchestrator
from src.radiomics.extractor import RadiomicsConfig, extract_radiomics


class Phase5Tests(unittest.TestCase):

    def test_radiomics_fallback_returns_named_features(self) -> None:
        image = np.zeros((11, 13, 15), dtype=np.float32)
        mask = np.zeros(image.shape, dtype=bool)
        mask[3:8, 4:10, 5:11] = True
        image[mask] = np.linspace(10.0, 100.0, int(np.count_nonzero(mask)))
        result = extract_radiomics(
            image,
            mask,
            (1.0, 1.0, 1.0),
            RadiomicsConfig(bin_width=10.0),
            data_source="SYNTHETIC_PHANTOM",
        )
        self.assertTrue(result.stage_result.fallback_used)
        self.assertIn("shape_VoxelVolume_cm3", result.features)
        self.assertIn("glcm_Contrast", result.features)
        self.assertIn("glrlm_LongRunEmphasis", result.features)
        self.assertIn("glszm_ZoneCount", result.features)
        self.assertIn("ngtdm_Coarseness", result.features)
        self.assertIn("gldm_DependenceNonUniformity", result.features)

    def test_radiomics_uses_configured_integer_label_id(self) -> None:
        image = np.arange(7 * 7 * 7, dtype=np.float32).reshape((7, 7, 7))
        labels = np.zeros(image.shape, dtype=np.uint8)
        labels[1:4, 1:4, 1:4] = 1
        labels[4:6, 4:6, 4:6] = 2
        result = extract_radiomics(
            image,
            labels,
            (1.0, 1.0, 1.0),
            RadiomicsConfig(label=2, bin_width=10.0),
            data_source="SYNTHETIC_PHANTOM",
        )
        self.assertEqual(result.stage_result.metrics["roi_voxel_count"], 8)


    def test_clinical_metrics_rano_pdf_and_api(self) -> None:
        reference = np.zeros((15, 15, 15), dtype=bool)
        prediction = np.zeros_like(reference)
        reference[4:10, 4:10, 4:10] = True
        prediction[5:11, 4:10, 4:10] = True
        self.assertGreater(dice_score(prediction, reference), 0.0)
        self.assertGreater(iou_score(prediction, reference), 0.0)
        self.assertGreater(lesion_wise_dice(prediction, reference), 0.0)
        self.assertGreaterEqual(hausdorff95_mm(prediction, reference, (1.0, 1.0, 1.0)), 0.0)
        rano = calculate_rano_delta(
            reference,
            prediction,
            (1.0, 1.0, 1.0),
            (1.0, 1.0, 1.0),
            data_source="SYNTHETIC_PHANTOM",
        )
        self.assertAlmostEqual(rano.baseline_volume_cm3, 0.216)
        self.assertIsNotNone(rano.delta_percent)
        with tempfile.TemporaryDirectory() as directory:
            report = export_clinical_summary_pdf(
                Path(directory) / "summary.pdf",
                {"delta_volume_cm3": rano.delta_volume_cm3},
                data_source="SYNTHETIC_PHANTOM",
            )
            self.assertTrue(report.output_path.read_bytes().startswith(b"%PDF-1.4"))
            self.assertFalse(report.stage_result.fallback_used)
            self.assertEqual(report.stage_result.metrics["generator"], "reportlab")
        client = TestClient(app)
        self.assertTrue(any(route.path == "/api/health" for route in app.routes))
        config_response = client.get("/api/config")
        self.assertEqual(config_response.status_code, 200)
        self.assertNotIn("ai_hybrid", config_response.json())

    def test_prompt_edits_persist_as_background_jobs_and_are_parameter_cached(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "src.api.app.WORKSPACE_ROOT", Path(directory)
        ):
            client = TestClient(app)
            first_response = client.post(
                "/api/cases/synthetic_case/interactive/prompt",
                json={"marker_voxels_zyx": [[1, 2, 3]]},
            )
            second_response = client.post(
                "/api/cases/synthetic_case/interactive/prompt",
                json={"marker_voxels_zyx": [[4, 5, 6]]},
            )
            self.assertEqual(first_response.status_code, 202)
            self.assertEqual(second_response.status_code, 202)
            first_job = client.get(first_response.json()["status_url"]).json()
            second_job = client.get(second_response.json()["status_url"]).json()
            self.assertEqual(first_job["status"], "succeeded")
            self.assertEqual(second_job["status"], "succeeded")
            self.assertFalse(first_job["cache_hit"])
            self.assertFalse(second_job["cache_hit"])
            self.assertEqual(first_job["prompt"]["marker_voxels_zyx"], [[1, 2, 3]])
            self.assertEqual(second_job["prompt"]["marker_voxels_zyx"], [[4, 5, 6]])
            self.assertTrue(first_job["stage_result"]["artifacts"])
            self.assertTrue(second_job["stage_result"]["artifacts"])
            self.assertEqual(
                second_job["upstream_stage_disposition"]["bias_correction"],
                "not_run_for_interactive_seed_edit",
            )
            self.assertEqual(
                second_job["upstream_stage_disposition"]["registration"],
                "not_run_for_interactive_seed_edit",
            )

    def test_seeded_watershed_api_caches_by_seed_and_preserves_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            case_root = workspace / "seed_case"
            inputs = case_root / "inputs"
            inputs.mkdir(parents=True)
            image = np.zeros((9, 9, 9), dtype=np.float32)
            brain_mask = np.zeros(image.shape, dtype=np.uint8)
            image[1:8, 1:8, 1:8] = np.linspace(1.0, 5.0, 7 * 7 * 7).reshape((7, 7, 7))
            brain_mask[1:8, 1:8, 1:8] = 1
            metadata = ImageMetadata(
                shape=image.shape,
                spacing_mm=(1.2, 1.3, 1.4),
                origin_mm=(12.0, -7.0, 3.5),
                direction=(0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0),
            )
            save_npz_volume(inputs / "fusion.npz", ImageVolume(image, metadata))
            save_npz_volume(inputs / "brain.npz", ImageVolume(brain_mask, metadata))
            request_body = {
                "fusion_score_artifact": "inputs/fusion.npz",
                "brain_mask_artifact": "inputs/brain.npz",
            }
            with patch("src.api.app.WORKSPACE_ROOT", workspace):
                client = TestClient(app)

                def run_edit(seeds: list[list[int]]) -> dict[str, Any]:
                    response = client.post(
                        "/api/cases/seed_case/interactive/prompt",
                        json={**request_body, "marker_voxels_zyx": seeds},
                    )
                    self.assertEqual(response.status_code, 202)
                    job = client.get(response.json()["status_url"]).json()
                    self.assertEqual(job["status"], "succeeded", job.get("traceback"))
                    return job

                first = run_edit([[2, 2, 2], [6, 6, 6]])
                changed = run_edit([[2, 6, 2], [6, 2, 6]])
                repeated = run_edit([[2, 2, 2], [6, 6, 6]])
                failed_response = client.post(
                    "/api/cases/seed_case/interactive/prompt",
                    json={**request_body, "marker_voxels_zyx": [[0, 0, 0]]},
                )
                failed_job = client.get(failed_response.json()["status_url"]).json()

                self.assertEqual(failed_job["status"], "failed")
                self.assertIn("ValueError", failed_job["error"])
                self.assertIn("Traceback", failed_job["traceback"])
                self.assertFalse(first["stage_cache_hits"]["interactive_seeded_watershed"])
                self.assertFalse(changed["stage_cache_hits"]["interactive_seeded_watershed"])
                self.assertTrue(repeated["stage_cache_hits"]["interactive_seeded_watershed"])
                self.assertNotEqual(first["segmentation_artifact"], changed["segmentation_artifact"])
                self.assertEqual(first["segmentation_artifact"], repeated["segmentation_artifact"])
                self.assertEqual(first["upstream_stage_disposition"]["bias_correction"], "not_run_for_interactive_seed_edit")
                self.assertEqual(first["upstream_stage_disposition"]["registration"], "not_run_for_interactive_seed_edit")
                first_volume = load_npz_volume(case_root / first["segmentation_artifact"])
                changed_volume = load_npz_volume(case_root / changed["segmentation_artifact"])
                self.assertEqual(first_volume.metadata.model_dump(), metadata.model_dump())
                self.assertEqual(changed_volume.metadata.model_dump(), metadata.model_dump())
                self.assertFalse(np.array_equal(first_volume.array, changed_volume.array))
                self.assertEqual(first["data_source"], "SYNTHETIC_PHANTOM")

    def test_prompt_request_rejects_incomplete_seeded_watershed_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch(
            "src.api.app.WORKSPACE_ROOT", Path(directory)
        ):
            response = TestClient(app).post(
                "/api/cases/case/interactive/prompt",
                json={
                    "marker_voxels_zyx": [[1, 1, 1]],
                    "fusion_score_artifact": "inputs/fusion.npz",
                },
            )
        self.assertEqual(response.status_code, 422)

    def test_prompt_job_inherits_existing_real_scan_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            case_root = Path(directory) / "case_real"
            stage_file = case_root / "stages" / "input" / "result.json"
            stage_file.parent.mkdir(parents=True)
            stage_file.write_text(
                StageResult(
                    stage_name="input",
                    status="succeeded",
                    data_source="REAL_SCAN",
                ).model_dump_json(),
                encoding="utf-8",
            )
            with patch("src.api.app.WORKSPACE_ROOT", Path(directory)):
                client = TestClient(app)
                response = client.post(
                    "/api/cases/case_real/interactive/prompt",
                    json={"marker_voxels_zyx": [[2, 3, 4]]},
                )
                job = client.get(response.json()["status_url"]).json()
        self.assertEqual(job["data_source"], "REAL_SCAN")
        self.assertEqual(job["stage_result"]["data_source"], "REAL_SCAN")

    def test_orchestrator_reuses_parameter_hash_cache(self) -> None:
        calls = {"count": 0}

        def operation() -> StageResult:
            calls["count"] += 1
            return StageResult(
                stage_name="synthetic_stage",
                status="succeeded",
                data_source="SYNTHETIC_PHANTOM",
                metrics={"calls": calls["count"]},
            )

        with tempfile.TemporaryDirectory() as directory:
            orchestrator = PipelineOrchestrator(
                directory,
                "synthetic_case",
                data_source="SYNTHETIC_PHANTOM",
            )
            first = orchestrator.run_stage("synthetic_stage", {"threshold": 1.0}, operation)
            second = orchestrator.run_stage("synthetic_stage", {"threshold": 1.0}, operation)
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        self.assertEqual(calls["count"], 1)




if __name__ == "__main__":
    unittest.main()
