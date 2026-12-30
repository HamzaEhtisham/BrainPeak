from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.core.io_utils import ImageVolume, save_npz_volume
from src.core.schemas import ImageMetadata

app_module = importlib.import_module("src.api.app")


def _metadata(shape: tuple[int, int, int]) -> ImageMetadata:
    return ImageMetadata(
        shape=shape,
        spacing_mm=(2.0, 1.0, 1.0),
        origin_mm=(10.0, -20.0, 30.0),
        direction=(0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0),
        coordinate_system="LPS",
    )


def _write_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case_id: str,
    *,
    pseudo: bool = False,
    region: bool = True,
    template_guided: bool = False,
) -> tuple[Path, Path]:
    shape = (32, 40, 44)
    metadata = _metadata(shape)
    workspace = tmp_path / "workspace"
    raw_root = tmp_path / "raw"
    case_root = workspace / case_id
    raw_case = raw_root / case_id
    prep = case_root / "preprocessing" / "test-run"
    prep.mkdir(parents=True)
    raw_case.mkdir(parents=True)
    monkeypatch.setattr(app_module, "WORKSPACE_ROOT", workspace)
    monkeypatch.setattr(app_module, "REPORTS_ROOT", tmp_path / "reports")
    monkeypatch.setenv("BRAIN_TUMOR_DIP_RAW_DATA", str(raw_root))
    monkeypatch.setattr(app_module, "_case_data_source", lambda _: "REAL_SCAN")

    z, y, x = np.ogrid[: shape[0], : shape[1], : shape[2]]
    brain = (
        ((z - 15.5) / 11.0) ** 2
        + ((y - 19.5) / 15.0) ** 2
        + ((x - 21.5) / 17.0) ** 2
    ) <= 1.0
    save_npz_volume(prep / "brain_mask.npz", ImageVolume(brain.astype(np.uint8), metadata))
    for index, name in enumerate(("t1", "t1ce", "t2", "t2_flair")):
        values = np.indices(shape, dtype=np.float32)[2] + float(index)
        save_npz_volume(prep / f"{name}_normalized.npz", ImageVolume(values, metadata))

    manifest: dict[str, Any] = {
        "case_id": case_id,
        "segmentation_schema": "brats_2020" if not pseudo else "generic",
        "source_kind": "pseudo_3d_from_2d" if pseudo else "real_3d",
        "is_pseudo_3d": pseudo,
        "single_channel_replicated": pseudo,
        "exclude_from_clinical_benchmarks": pseudo,
        "paths": {},
    }
    if region and pseudo:
        manifest.update(
            {
                "template_guided": template_guided,
                "template_artifact": "pseudo3d/reference_brain_mask.npz" if template_guided else None,
                "silhouette_iou": 0.82 if template_guided else None,
                "pseudo3d_visualization": {
                    "available": True,
                    "method": "compact_local_ellipsoid_visualization_only",
                    "artifact": "pseudo3d/bright_region_preview.npz",
                },
            }
        )
        preview = np.zeros(shape, dtype=np.uint8)
        preview[13:17, 18:23, 20:25] = 1
        preview_dir = case_root / "pseudo3d"
        preview_dir.mkdir()
        save_npz_volume(preview_dir / "bright_region_preview.npz", ImageVolume(preview, metadata))
        if template_guided:
            save_npz_volume(preview_dir / "reference_brain_mask.npz", ImageVolume(brain.astype(np.uint8), metadata))
    elif region and not pseudo:
        labels = np.zeros(shape, dtype=np.uint8)
        labels[10:13, 15:19, 20:24] = 1
        labels[13:15, 19:21, 24:26] = 4
        seg_path = raw_case / "segmentation.npz"
        save_npz_volume(seg_path, ImageVolume(labels, metadata))
        relative = f"{case_id}/segmentation.npz"
        manifest["paths"] = {"seg": relative}
        manifest["seg_path"] = relative
    (case_root / "input_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return case_root, raw_root


def _client() -> TestClient:
    return TestClient(app_module.app)


def test_real_tumor_details_measure_saved_ground_truth_without_grade_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case_id = "BraTS20_Training_Example"
    case_root, _ = _write_case(tmp_path, monkeypatch, case_id)

    response = _client().get(f"/api/cases/{case_id}/tumor-details")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["mode"] == "real_3d_mri"
    assert body["region_present"] is True
    assert body["dimensions"]["voxel_count"] == 56
    assert body["dimensions"]["width_mm"] == 6.0
    assert body["dimensions"]["height_mm"] == 6.0
    assert body["dimensions"]["depth_mm"] == 10.0
    assert body["dimensions"]["measurement_basis"]["depth"] == "measured_mri_mm"
    assert body["dimensions"]["volume_cm3"]["basis"] == "measured"
    assert body["composition_or_contrast"]["roi_source"] == "ground_truth_seg"
    assert {item["label_id"] for item in body["composition_or_contrast"]["subregions"]} == {1, 4}
    burden = body["burden_analysis"]
    assert burden["status"] == "ok"
    assert burden["area_unit"] == "mm²"
    assert burden["tumor_count"] == 56
    assert burden["count_unit"] == "voxels"
    assert burden["peak_slice_index"] is not None
    assert burden["volume_ratio_pct"] == pytest.approx(body["dimensions"]["brain_volume_share_pct"])
    assert burden["peak_slice_index"] == 10
    assert burden["peak_slice_tumor_area"] == 16.0
    assert "grade_estimate" not in body
    assert "grade_display" not in body
    json.dumps(body, allow_nan=False)
    assert "case_id" not in body
    assert str(case_root) not in json.dumps(body)


def test_predicted_tumor_burden_excludes_edema_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case_id = "predicted_core_only"
    case_root, _ = _write_case(tmp_path, monkeypatch, case_id)
    shape = (32, 40, 44)
    labels = np.zeros(shape, dtype=np.uint8)
    labels[10:13, 15:19, 20:24] = 1  # Predicted edema.
    labels[13:15, 19:21, 24:26] = 2  # Predicted non-enhancing tumor core.
    prediction_dir = case_root / "interactive" / "segmentations"
    prediction_dir.mkdir(parents=True)
    save_npz_volume(
        prediction_dir / "prediction.npz",
        ImageVolume(labels, _metadata(shape)),
    )

    response = _client().get(f"/api/cases/{case_id}/tumor-details?selection=saved")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["dimensions"]["voxel_count"] == 56
    burden = body["burden_analysis"]
    assert burden["tumor_count"] == 8
    assert burden["region_definition"] == "Tumor core and enhancing tumor; edema excluded."
    assert burden["peak_slice_tumor_area"] == 4.0


def test_pseudo3d_details_tag_estimates_without_model_predictions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_case(tmp_path, monkeypatch, "pseudo_details", pseudo=True, template_guided=True)
    response = _client().get("/api/cases/pseudo_details/tumor-details")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["mode"] == "pseudo_3d_from_2d"
    assert body["is_pseudo_3d"] is True
    assert body["template_guided"] is True
    assert body["region_present"] is True
    assert body["region_name"] == "Bright-region visualization (estimated depth)"
    assert body["dimensions"]["measurement_basis"]["depth"] == "estimated_depth"
    assert body["dimensions"]["measurement_basis"]["width"] == "pixels"
    assert body["dimensions"]["width_px"] == 5
    assert body["dimensions"]["width_mm"] is None
    assert body["dimensions"]["volume_cm3"] == {"basis": "uncalibrated", "value": None}
    assert body["location_and_shape"]["outer_shape"] == "Reference 3D brain template"
    assert body["composition_or_contrast"]["silhouette_iou"] == pytest.approx(0.82)
    assert "grade_estimate" not in body
    assert "grade_display" not in body
    assert body["burden_analysis"]["status"] == "visualization_only"
    assert body["burden_analysis"]["severity_level"] is None
    assert "not a tumor segmentation" in body["plain_summary"]
    json.dumps(body, allow_nan=False)


def test_pseudo3d_without_bright_region_returns_clean_empty_region(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_case(tmp_path, monkeypatch, "pseudo_empty", pseudo=True, region=False)
    response = _client().get("/api/cases/pseudo_empty/tumor-details")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["region_present"] is False
    assert body["dimensions"]["voxel_count"] == 0
    assert body["dimensions"]["width_mm"] is None
    assert "grade_estimate" not in body
    assert "No distinct bright-region" in body["plain_summary"]










def test_image_stack_has_pixel_measurements_only(tmp_path, monkeypatch):
    root, _ = _write_case(tmp_path, monkeypatch, "converted_stack")
    path = root / "input_manifest.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "source_kind": "converted_2d_stack"}))
    body = _client().get("/api/cases/converted_stack/tumor-details").json()
    assert body["mode"] == "converted_2d_stack"
    assert body["dimensions"]["volume_cm3"]["value"] is None
    assert body["dimensions"]["width_px"] == 6
    assert body["location_and_shape"]["centroid_mm_lps_xyz"] is None
    assert body["burden_analysis"]["area_unit"].startswith("px")
    assert all(row["volume_cm3"] is None for row in body["composition_or_contrast"]["subregions"])
