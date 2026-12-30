"""Temporary synthetic BraTS fixtures; no real scans or project data are used."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from scripts.run_brats_batch import run_brats_batch
from src.core.brats_batch import discover_brats_cases, filter_ineligible_provenance

app_module = importlib.import_module("src.api.app")
brats_batch_module = importlib.import_module("scripts.run_brats_batch")
from src.core.io_utils import ImageVolume, load_volume, save_volume
from src.core.schemas import ImageMetadata


def _metadata(shape: tuple[int, int, int]) -> ImageMetadata:
    return ImageMetadata(
        shape=shape,
        spacing_mm=(1.0, 1.0, 1.0),
        origin_mm=(0.0, 0.0, 0.0),
        direction=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        coordinate_system="LPS",
    )


def _make_case(root: Path, patient_id: str, *, missing: set[str] | None = None, segm_name: bool = False) -> Path:
    missing = missing or set()
    case_dir = root / patient_id
    case_dir.mkdir(parents=True, exist_ok=True)
    shape = (8, 8, 8)
    metadata = _metadata(shape)
    z, y, x = np.indices(shape)
    label_map = np.zeros(shape, dtype=np.uint8)
    label_map[1:3, 1:3, 1:3] = 1
    label_map[3:5, 3:5, 3:5] = 2
    label_map[5:7, 5:7, 5:7] = 4
    patient_seed = sum(ord(character) for character in patient_id) % 10
    for index, (modality, multiplier) in enumerate(
        (("t1", 1.0), ("t1ce", 1.4), ("t2", 1.8), ("flair", 2.2))
    ):
        if modality in missing:
            continue
        image = np.zeros(shape, dtype=np.float32)
        inside = label_map > 0
        image[inside] = (
            10.0
            + multiplier * (z[inside] + 2 * y[inside] + x[inside])
            + (index + patient_seed) * 0.1
        )
        path = case_dir / f"{patient_id}_{modality}.nii.gz"
        save_volume(path, ImageVolume(image, metadata))
    if "seg" not in missing:
        suffix = "Segm" if segm_name else "seg"
        save_volume(
            case_dir / f"{patient_id}_{suffix}.nii.gz",
            ImageVolume(label_map, metadata),
        )
    return case_dir


@pytest.fixture()
def synthetic_training_root(tmp_path: Path) -> Path:
    root = tmp_path / "MICCAI_BraTS2020_TrainingData"
    root.mkdir()
    for index in range(6):
        _make_case(root, f"BraTS20_Training_{index:03d}", segm_name=index == 0)
    _make_case(root, "BraTS20_Training_incomplete", missing={"flair"})
    validation = root / "Validation"
    validation.mkdir()
    _make_case(validation, "BraTS20_Validation_007", missing={"seg"})

    return root


@pytest.fixture()
def test_config() -> dict:
    source = Path(__file__).resolve().parents[1] / "configs" / "pipeline.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["quality_gate"].update(
        {
            "min_snr_db": -100.0,
            "max_laplacian_variance": 1_000_000_000.0,
            "max_clipped_voxel_fraction": 1.0,
        }
    )
    config["segmentation"]["fusion"].update(
        {"edema_threshold": 0.0, "core_threshold": 0.5, "enhancing_threshold": 0.7}
    )
    config["segmentation"]["postprocess"].update(
        {"min_component_voxels": 1, "closing_radius_voxels": 0}
    )
    config["baseline"]["mustaqeem_2012"].update(
        {"threshold_mode": "quantile", "threshold_value": 0.6}
    )
    return config


def test_dry_run_discovers_labels_and_skips_incomplete_without_writing(
    synthetic_training_root: Path, tmp_path: Path, test_config: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    discovery = discover_brats_cases(synthetic_training_root)
    assert len(discovery.valid_cases) == 6
    assert all(case.seg_unique_labels == (1, 2, 4) for case in discovery.valid_cases)
    skipped_reasons = {item["case_id"]: item["reason"] for item in discovery.skipped_cases}
    assert skipped_reasons["BraTS20_Training_incomplete"] == "missing_required_modality:flair"
    assert skipped_reasons["BraTS20_Validation_007"] == "missing_seg_mask"

    raw_root = tmp_path / "raw"
    workspace_root = tmp_path / "workspace"
    report_root = tmp_path / "reports"
    result = run_brats_batch(
        synthetic_training_root,
        config=test_config,
        raw_root=raw_root,
        workspace_root=workspace_root,
        output_dir=report_root,
        limit=3,
        dry_run=True,
        data_source="SYNTHETIC_PHANTOM",
    )
    output = capsys.readouterr().out
    assert "seg label IDs=[1, 2, 4]" in output
    assert result["files_written"] is False
    assert result["data_source"] == "SYNTHETIC_PHANTOM"
    assert result["cases_selected"] == 3
    assert not raw_root.exists()
    assert not workspace_root.exists()
    assert not report_root.exists()


def test_batch_runner_writes_real_metrics_and_provenance_only_to_temp_dirs(
    synthetic_training_root: Path, tmp_path: Path, test_config: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_baseline_inputs: list[np.ndarray] = []
    original_baseline = brats_batch_module.run_mustaqeem_2012

    def capture_baseline_input(image_slice: np.ndarray, *args, **kwargs):
        captured_baseline_inputs.append(np.asarray(image_slice).copy())
        return original_baseline(image_slice, *args, **kwargs)

    monkeypatch.setattr(brats_batch_module, "run_mustaqeem_2012", capture_baseline_input)
    output_dir = tmp_path / "reports"
    raw_root = tmp_path / "data" / "raw"
    workspace_root = tmp_path / "data" / "workspace"
    report = run_brats_batch(
        synthetic_training_root,
        config=test_config,
        raw_root=raw_root,
        workspace_root=workspace_root,
        output_dir=output_dir,
        limit=2,
        run_preprocess=True,
        run_benchmark=True,
        data_source="SYNTHETIC_PHANTOM",
    )
    assert report["data_source"] == "SYNTHETIC_PHANTOM"
    assert report["provenance"]["cases_completed"] == 2
    assert report["provenance"]["brats_prealigned"] is True
    assert report["provenance"]["pyradiomics_used"] is False
    assert "medsam2_used" not in report["provenance"]
    assert (output_dir / "brats_benchmark_summary.json").is_file()
    assert (output_dir / "brats_benchmark_summary.csv").is_file()
    assert len(list(raw_root.iterdir())) == 2
    selected_cases = discover_brats_cases(synthetic_training_root).valid_cases[:2]
    assert len(captured_baseline_inputs) == 2
    for case, observed_slice in zip(selected_cases, captured_baseline_inputs, strict=True):
        raw_flair = load_volume(case.files["flair"])
        expected_slice = raw_flair.array[raw_flair.array.shape[0] // 2]
        np.testing.assert_array_equal(observed_slice, expected_slice)
    for record in report["case_results"]:
        assert record["status"] == "completed"
        assert record["data_source"] == "SYNTHETIC_PHANTOM"
        assert record["source_kind"] == "synthetic_fixture"
        assert record["is_pseudo_3d"] is False
        assert record["exclude_from_clinical_benchmarks"] is True
        assert "one raw-intensity FLAIR slice" in record["central_slice_comparison"]["mustaqeem_2012"]["adaptation"]
        manifest = json.loads((workspace_root / record["case_id"] / "input_manifest.json").read_text(encoding="utf-8"))
        assert manifest["data_source"] == "SYNTHETIC_PHANTOM"
        assert manifest["source_kind"] == "synthetic_fixture"
        assert manifest["exclude_from_clinical_benchmarks"] is True
        assert manifest["seg_unique_labels"] == [1, 2, 4]
        assert any("pre-skull-stripped" in warning for warning in manifest["warnings"])
        assert (workspace_root / record["case_id"] / "artifacts" / "brats_batch_upgraded_labels.nii.gz").is_file()
    dsc_stats = report["aggregate"]["upgraded_pipeline_3d_macro"]["dice"]
    assert dsc_stats["count"] > 0
    assert np.isfinite(dsc_stats["mean"])
    csv_text = (output_dir / "brats_benchmark_summary.csv").read_text(encoding="utf-8")
    assert "central_slice_mustaqeem_dice" in csv_text
    assert "SYNTHETIC_PHANTOM" in csv_text


def test_batch_resume_reuses_completed_case_checkpoint(
    synthetic_training_root: Path,
    tmp_path: Path,
    test_config: dict,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    selected_ids = ["BraTS20_Training_000", "BraTS20_Training_001"]
    raw_root = tmp_path / "raw"
    workspace_root = tmp_path / "workspace"
    report_root = tmp_path / "reports"
    calls: list[str] = []
    original_process = brats_batch_module._preprocess_and_segment
    original_checkpoint_write = brats_batch_module._atomic_json_write
    interrupted = False

    def capture_process(case, *args, **kwargs):
        calls.append(case.case_id)
        return original_process(case, *args, **kwargs)

    def interrupt_after_first_checkpoint(path: Path, payload: dict):
        nonlocal interrupted
        original_checkpoint_write(path, payload)
        if path.name == ".brats_benchmark_checkpoint.json" and len(payload["completed_cases"]) == 1 and not interrupted:
            interrupted = True
            raise KeyboardInterrupt

    monkeypatch.setattr(brats_batch_module, "_preprocess_and_segment", capture_process)
    monkeypatch.setattr(brats_batch_module, "_atomic_json_write", interrupt_after_first_checkpoint)
    with pytest.raises(KeyboardInterrupt):
        run_brats_batch(
            synthetic_training_root,
            config=test_config,
            raw_root=raw_root,
            workspace_root=workspace_root,
            output_dir=report_root,
            limit=2,
            case_ids=selected_ids,
            data_source="SYNTHETIC_PHANTOM",
        )
    assert (report_root / ".brats_benchmark_checkpoint.json").is_file()
    assert calls == [selected_ids[0]]

    monkeypatch.setattr(brats_batch_module, "_atomic_json_write", original_checkpoint_write)
    report = run_brats_batch(
        synthetic_training_root,
        config=test_config,
        raw_root=raw_root,
        workspace_root=workspace_root,
        output_dir=report_root,
        limit=2,
        case_ids=selected_ids,
        data_source="SYNTHETIC_PHANTOM",
        resume=True,
    )
    assert report["provenance"]["cases_completed"] == 2
    assert calls == selected_ids
    assert not (report_root / ".brats_benchmark_checkpoint.json").exists()
    output = capsys.readouterr().out
    assert "Resuming benchmark: reusing 1 completed case results." in output


def test_provenance_filter_excludes_pseudo_3d_cases(synthetic_training_root: Path) -> None:
    discovery = discover_brats_cases(synthetic_training_root)
    case = discovery.valid_cases[0]
    (case.case_directory / "input_manifest.json").write_text(
        json.dumps(
            {
                "source_kind": "pseudo_3d_from_2d",
                "is_pseudo_3d": True,
                "exclude_from_clinical_benchmarks": True,
            }
        ),
        encoding="utf-8",
    )
    eligible, skipped = filter_ineligible_provenance(list(discovery.valid_cases))
    assert case.case_id not in {item.case_id for item in eligible}
    assert any(item["case_id"] == case.case_id and item["reason"] == "excluded_by_provenance" for item in skipped)










def test_read_only_reports_endpoint_handles_absent_and_valid_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app_module, "REPORTS_ROOT", tmp_path)
    client = TestClient(app_module.app)
    absent = client.get("/api/reports/brats")
    assert absent.status_code == 200
    assert absent.json()["benchmark"]["available"] is False
    assert "training" not in absent.json()

    (tmp_path / "brats_benchmark_summary.json").write_text(
        json.dumps({"status": "completed", "aggregate": {"test": 1.0}}), encoding="utf-8"
    )
    present = client.get("/api/reports/brats")
    assert present.status_code == 200
    payload = present.json()
    assert payload["benchmark"]["available"] is True
    assert payload["benchmark"]["report"]["aggregate"]["test"] == 1.0
    assert "training" not in payload
