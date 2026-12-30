"""Recovery tests for cases missing their input manifest."""

from __future__ import annotations

import importlib
from pathlib import Path

from fastapi.testclient import TestClient

app_module = importlib.import_module("src.api.app")


def test_manifest_endpoint_recovers_paths_and_provenance_from_saved_job(
    tmp_path: Path,
    monkeypatch,
) -> None:
    workspace = tmp_path / "workspace"
    case_root = workspace / "SCAN_1"
    case_root.mkdir(parents=True)
    monkeypatch.setattr(app_module, "WORKSPACE_ROOT", workspace)
    app_module._write_job(
        case_root,
        "preprocess-1",
        {
            "job_id": "preprocess-1",
            "job_type": "case_preprocessing",
            "status": "succeeded",
            "inputs": {
                "t1_path": "SCAN_1/t1.nii.gz",
                "t1ce_path": "SCAN_1/t1ce.nii.gz",
                "t2_path": "SCAN_1/t2.nii.gz",
                "t2_flair_path": "SCAN_1/flair.nii.gz",
            },
            "provenance": {
                "source_kind": "pseudo_3d_from_2d",
                "is_pseudo_3d": True,
                "single_channel_replicated": True,
                "exclude_from_clinical_benchmarks": True,
            },
        },
    )

    client = TestClient(app_module.app)
    response = client.get("/api/cases/SCAN_1/manifest")
    assert response.status_code == 200, response.text
    manifest = response.json()["manifest"]
    assert manifest["manifest_recovered"] is True
    assert manifest["paths"]["flair"] == "SCAN_1/flair.nii.gz"
    assert manifest["source_kind"] == "pseudo_3d_from_2d"
    assert manifest["is_pseudo_3d"] is True
    assert manifest["exclude_from_clinical_benchmarks"] is True
    assert manifest["warnings"]

    record = client.get("/api/cases").json()["cases"][0]
    assert record["case_id"] == "SCAN_1"
    assert record["source_kind"] == "pseudo_3d_from_2d"
