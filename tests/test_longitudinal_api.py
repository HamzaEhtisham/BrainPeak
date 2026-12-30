"""Synthetic API tests for local longitudinal scan comparison."""

from __future__ import annotations

import importlib

import numpy as np
from fastapi.testclient import TestClient

from src.core.io_utils import ImageVolume, save_npz_volume
from src.core.schemas import ImageMetadata

app_module = importlib.import_module("src.api.app")


def _write_case(workspace, case_id: str, labels: np.ndarray | None = None) -> None:
    shape = (5, 5, 5)
    case_root = workspace / case_id
    brain_path = case_root / "preprocessing" / "test" / "brain_mask.npz"
    metadata = ImageMetadata(shape=shape, spacing_mm=(1.0, 1.0, 1.0), sequence="t2_flair")
    save_npz_volume(brain_path, ImageVolume(np.ones(shape, dtype=np.uint8), metadata))
    if labels is not None:
        label_path = case_root / "interactive" / "segmentations" / "labels.npz"
        save_npz_volume(label_path, ImageVolume(labels.astype(np.uint8), metadata))


def test_missing_longitudinal_report_is_a_calm_empty_state(tmp_path, monkeypatch) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(app_module, "WORKSPACE_ROOT", workspace)
    monkeypatch.setattr(app_module, "REPORTS_ROOT", tmp_path / "reports")

    response = TestClient(app_module.app).get("/api/longitudinal/CaseA")

    assert response.status_code == 200
    assert response.json() == {
        "case_id": "CaseA",
        "available": False,
        "status": "not_available",
        "report": None,
    }


def test_longitudinal_compare_uses_saved_masks_and_handles_missing_labels(tmp_path, monkeypatch) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(app_module, "WORKSPACE_ROOT", workspace)
    baseline = np.zeros((5, 5, 5), dtype=np.uint8)
    baseline[1, 1, 1:3] = 1
    followup = np.zeros_like(baseline)
    followup[1, 1, 2:4] = 2
    _write_case(workspace, "Baseline", baseline)
    _write_case(workspace, "Followup", followup)
    _write_case(workspace, "NeedsMask")
    client = TestClient(app_module.app)

    listed = client.get("/api/longitudinal/cases")
    assert listed.status_code == 200
    assert listed.json()["cases"] == [
        {"case_id": "Baseline", "has_tumor_labels": True},
        {"case_id": "Followup", "has_tumor_labels": True},
        {"case_id": "NeedsMask", "has_tumor_labels": False},
    ]

    response = client.post(
        "/api/longitudinal/compare",
        json={"baseline_case_id": "Baseline", "followup_case_id": "Followup"},
    )
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["status"] == "completed"
    assert report["same_case"] is False
    assert report["volume_change"]["baseline_cm3"] == 0.002
    assert report["volume_change"]["followup_cm3"] == 0.002
    assert report["volume_change"]["delta_cm3"] == 0.0
    assert report["overlap"]["dice"] == 0.5
    assert report["overlap"]["iou"] == 1.0 / 3.0
    assert report["overlap"]["changed_voxels"] == 2
    assert any("different case IDs" in warning for warning in report["warnings"])

    missing = client.post(
        "/api/longitudinal/compare",
        json={"baseline_case_id": "Baseline", "followup_case_id": "NeedsMask"},
    )
    assert missing.status_code == 409
    assert "No saved tumor segmentation" in missing.json()["detail"]
