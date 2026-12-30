from __future__ import annotations

import copy

from pathlib import Path
from unittest.mock import patch

import nibabel
import nrrd
import numpy as np
from fastapi.testclient import TestClient
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid
import pytest
import yaml

from src.api.app import app
from src.core.io_utils import ImageVolume, save_volume
from src.core.schemas import ImageMetadata


def phantom_array() -> np.ndarray:
    array = np.zeros((4, 8, 8), dtype=np.uint8)
    array[1, 2:5, 3:6] = 1
    array[2, 3:6, 2:5] = 2
    array[3, 4:6, 4:7] = 4
    return array


def volume_payload(tmp_path: Path, filename: str, *, format_name: str = "nifti", array: np.ndarray | None = None) -> bytes:
    values = phantom_array() if array is None else array
    metadata = ImageMetadata(
        shape=values.shape,
        spacing_mm=(1.0, 1.1, 1.2),
        origin_mm=(3.0, -2.0, 5.0),
        coordinate_system="LPS",
    )
    volume = ImageVolume(values, metadata)
    path = tmp_path / filename
    if format_name == "nrrd":
        save_volume(path, volume)
    else:
        save_volume(path, volume)
    return path.read_bytes()


@pytest.fixture
def case_client(tmp_path: Path):
    raw_root = tmp_path / "raw"
    workspace_root = tmp_path / "workspace"
    with (
        patch("src.api.app._raw_data_root", return_value=raw_root),
        patch("src.api.app.WORKSPACE_ROOT", workspace_root),
    ):
        yield TestClient(app), raw_root, workspace_root


def nifti_files(tmp_path: Path, *, with_seg: bool = False) -> dict[str, tuple[str, bytes, str]]:
    payload = volume_payload(tmp_path, "source.nii.gz")
    files = {
        modality: (f"case_{modality}.nii.gz", payload, "application/octet-stream")
        for modality in ("t1", "t1ce", "t2", "flair")
    }
    if with_seg:
        labels = phantom_array()
        files["seg"] = ("case_seg.nii.gz", volume_payload(tmp_path, "labels.nii.gz", array=labels), "application/octet-stream")
    return files


def dicom_slice(
    tmp_path: Path,
    name: str,
    *,
    series_uid: str | None = None,
    value: int = 100,
    frame_count: int = 1,
) -> bytes:
    instance_uid = generate_uid()
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = MRImageStorage
    file_meta.MediaStorageSOPInstanceUID = instance_uid
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    path = tmp_path / name
    dataset = FileDataset(
        str(path), {}, file_meta=file_meta, preamble=b"\0" * 128, is_implicit_VR=False, is_little_endian=True
    )
    dataset.SOPClassUID = MRImageStorage
    dataset.SOPInstanceUID = instance_uid
    dataset.StudyInstanceUID = generate_uid()
    dataset.SeriesInstanceUID = series_uid or generate_uid()
    dataset.Modality = "MR"
    dataset.SeriesDescription = "synthetic_phantom"
    dataset.ImagePositionPatient = ["0", "0", "0"]
    dataset.ImageOrientationPatient = ["1", "0", "0", "0", "1", "0"]
    dataset.PixelSpacing = ["1", "1"]
    dataset.SliceThickness = "1"
    dataset.Rows = 8
    dataset.Columns = 8
    if frame_count != 1:
        dataset.NumberOfFrames = frame_count
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.BitsAllocated = 16
    dataset.BitsStored = 16
    dataset.HighBit = 15
    dataset.PixelRepresentation = 0
    dataset.PixelData = np.full((8, 8), value, dtype="<u2").tobytes()
    dataset.save_as(path, enforce_file_format=True)
    return path.read_bytes()


def test_nifti_case_upload_manifest_labels_and_delete(case_client, tmp_path: Path):
    client, raw_root, workspace_root = case_client
    response = client.post(
        "/api/cases/upload",
        data={"case_id": "phantom_case_01", "scan_format": "nifti"},
        files=nifti_files(tmp_path, with_seg=True),
    )
    assert response.status_code == 201, response.text
    body = response.json()
    manifest = body["manifest"]
    assert body["source_kind"] == "real_3d"
    assert body["is_pseudo_3d"] is False
    assert manifest["seg_unique_labels"] == [1, 2, 4]
    assert manifest["paths"]["flair"].startswith("phantom_case_01/")
    assert manifest["volume_shape_zyx"] == [4, 8, 8]
    assert (raw_root / "phantom_case_01").is_dir()
    assert (workspace_root / "phantom_case_01" / "input_manifest.json").is_file()
    assert nibabel.load(str(raw_root / "phantom_case_01" / "t1" / "case_t1.nii.gz")).shape == (8, 8, 4)
    assert client.get("/api/cases/phantom_case_01/manifest").json()["manifest"]["seg_unique_labels"] == [1, 2, 4]
    listed_case = client.get("/api/cases").json()["cases"][0]
    assert listed_case["source_kind"] == "real_3d"
    assert listed_case["exclude_from_clinical_benchmarks"] is False
    assert client.delete("/api/cases/phantom_case_01").status_code == 400
    deleted = client.delete("/api/cases/phantom_case_01?confirm=true")
    assert deleted.status_code == 200
    assert not (raw_root / "phantom_case_01").exists()
    assert not (workspace_root / "phantom_case_01").exists()


def test_nrrd_upload_accepts_lps_mm_and_rejects_missing_units(case_client, tmp_path: Path):
    client, raw_root, workspace_root = case_client
    valid_payload = volume_payload(tmp_path, "valid.nrrd", format_name="nrrd")
    files = {key: (f"{key}.nrrd", valid_payload, "application/octet-stream") for key in ("t1", "t1ce", "t2", "flair")}
    valid = client.post("/api/cases/upload", data={"case_id": "nrrd_ok", "scan_format": "nrrd"}, files=files)
    assert valid.status_code == 201, valid.text
    assert valid.json()["manifest"]["orientation_summary"]["flair"]["coordinate_system"] == "LPS"

    missing_units = tmp_path / "missing-units.nrrd"
    nrrd.write(
        str(missing_units),
        phantom_array().transpose(2, 1, 0),
        {
            "space": "left-posterior-superior",
            "space directions": np.eye(3),
            "space origin": np.zeros(3),
        },
        index_order="F",
    )
    broken_files = {key: (f"{key}.nrrd", missing_units.read_bytes(), "application/octet-stream") for key in ("t1", "t1ce", "t2", "flair")}
    invalid = client.post("/api/cases/upload", data={"case_id": "nrrd_bad", "scan_format": "nrrd"}, files=broken_files)
    assert invalid.status_code == 400
    assert "space units" in invalid.json()["detail"]
    assert not (raw_root / "nrrd_bad").exists()
    assert not (workspace_root / "nrrd_bad").exists()
    assert not list(raw_root.glob(".staging_*"))
    assert not list(workspace_root.glob(".staging_*"))


def test_single_series_uncompressed_dicom_upload_and_mixed_series_rejection(case_client, tmp_path: Path):
    client, raw_root, workspace_root = case_client
    files = []
    for modality in ("t1", "t1ce", "t2", "flair"):
        series_uid = generate_uid()
        files.append((f"{modality}_files", ("slice-1.dcm", dicom_slice(tmp_path, f"{modality}-valid.dcm", series_uid=series_uid), "application/dicom")))
    valid = client.post("/api/cases/upload", data={"case_id": "dicom_ok", "scan_format": "dicom"}, files=files)
    assert valid.status_code == 201, valid.text
    assert valid.json()["manifest"]["format"] == "dicom"

    mixed_files = []
    for modality in ("t1", "t1ce", "t2", "flair"):
        uid_a, uid_b = generate_uid(), generate_uid()
        modality_files = [
            (f"{modality}_files", ("slice-1.dcm", dicom_slice(tmp_path, f"{modality}-a.dcm", series_uid=uid_a), "application/dicom")),
            (f"{modality}_files", ("slice-2.dcm", dicom_slice(tmp_path, f"{modality}-b.dcm", series_uid=uid_b), "application/dicom")),
        ]
        mixed_files.extend(modality_files if modality == "t1" else modality_files[:1])
    invalid = client.post("/api/cases/upload", data={"case_id": "dicom_mixed", "scan_format": "dicom"}, files=mixed_files)
    assert invalid.status_code == 400
    assert "multiple SeriesInstanceUID" in invalid.json()["detail"]
    assert not (raw_root / "dicom_mixed").exists()
    assert not (workspace_root / "dicom_mixed").exists()
    assert not list(raw_root.glob(".staging_*"))


def test_invalid_case_missing_sequence_corrupt_nifti_duplicate_and_oversize(case_client, tmp_path: Path):
    client, raw_root, workspace_root = case_client
    invalid_id = client.post("/api/cases/upload", data={"case_id": "../escape", "scan_format": "nifti"})
    assert invalid_id.status_code == 400

    missing = client.post(
        "/api/cases/upload",
        data={"case_id": "missing_seq", "scan_format": "nifti"},
        files={"t1": ("t1.nii.gz", volume_payload(tmp_path, "t1.nii.gz"), "application/octet-stream")},
    )
    assert missing.status_code == 400
    assert "missing required sequence" in missing.json()["detail"]

    corrupted_files = nifti_files(tmp_path)
    corrupted_files["t1"] = ("broken.nii.gz", b"not a NIfTI file", "application/octet-stream")
    corrupted = client.post("/api/cases/upload", data={"case_id": "corrupt", "scan_format": "nifti"}, files=corrupted_files)
    assert corrupted.status_code == 400

    first = client.post(
        "/api/cases/upload",
        data={"case_id": "duplicate_case", "scan_format": "nifti"},
        files=nifti_files(tmp_path),
    )
    second = client.post(
        "/api/cases/upload",
        data={"case_id": "duplicate_case", "scan_format": "nifti"},
        files=nifti_files(tmp_path),
    )
    assert first.status_code == 201
    assert second.status_code == 409

    config = yaml.safe_load((Path(__file__).parents[1] / "configs" / "pipeline.yaml").read_text(encoding="utf-8"))
    small_config = copy.deepcopy(config)
    small_config["upload_3d"]["max_file_mb"] = 0.0001
    with patch("src.api.app._load_pipeline_config", return_value=small_config):
        oversized = client.post(
            "/api/cases/upload",
            data={"case_id": "too_large", "scan_format": "nifti"},
            files=nifti_files(tmp_path),
        )
    assert oversized.status_code == 413
    assert not (raw_root / "too_large").exists()
    assert not (workspace_root / "too_large").exists()
    assert not list(raw_root.glob(".staging_*"))
    assert not list(workspace_root.glob(".staging_*"))


def test_dicom_rejects_multiframe_and_compressed_transfer_syntax(case_client, tmp_path: Path):
    client, raw_root, workspace_root = case_client
    from pydicom import dcmread
    from pydicom.encaps import encapsulate

    multiframe_files = []
    for modality in ("t1", "t1ce", "t2", "flair"):
        data = dicom_slice(tmp_path, f"{modality}-multiframe.dcm", frame_count=2 if modality == "t1" else 1)
        multiframe_files.append((f"{modality}_files", (f"{modality}.dcm", data, "application/dicom")))
    multiframe = client.post(
        "/api/cases/upload", data={"case_id": "multiframe", "scan_format": "dicom"}, files=multiframe_files
    )
    assert multiframe.status_code == 400
    assert "NumberOfFrames=2" in multiframe.json()["detail"]
    assert not (raw_root / "multiframe").exists()

    compressed_files = []
    for modality in ("t1", "t1ce", "t2", "flair"):
        data = dicom_slice(tmp_path, f"{modality}-compressed.dcm")
        if modality == "t1":
            dataset_path = tmp_path / "mutate.dcm"
            dataset_path.write_bytes(data)
            dataset = dcmread(dataset_path)
            dataset.file_meta.TransferSyntaxUID = "1.2.840.10008.1.2.4.90"
            dataset.PixelData = encapsulate([dataset.PixelData])
            dataset["PixelData"].is_undefined_length = True
            dataset.save_as(dataset_path, enforce_file_format=True)
            data = dataset_path.read_bytes()
        compressed_files.append((f"{modality}_files", (f"{modality}.dcm", data, "application/dicom")))
    compressed = client.post(
        "/api/cases/upload", data={"case_id": "compressed", "scan_format": "dicom"}, files=compressed_files
    )
    assert compressed.status_code == 400
    assert "compressed transfer syntax" in compressed.json()["detail"]
    assert not (raw_root / "compressed").exists()
    assert not (workspace_root / "compressed").exists()


def test_cases_endpoint_omits_interrupted_upload_staging_directories(case_client):
    client, _, workspace_root = case_client
    (workspace_root / ".staging_87b54674b4794b74ba8c0fe22b1ac3f9").mkdir(parents=True)
    (workspace_root / "valid_case_01").mkdir()

    response = client.get("/api/cases")

    assert response.status_code == 200
    assert response.json()["cases"] == ["valid_case_01"]


def test_explicit_brats_schema_validates_uploaded_labels(case_client, tmp_path):
    client, _, workspace = case_client
    data = {"case_id": "schema_test", "scan_format": "nifti", "segmentation_schema": "brats_2020"}
    files = nifti_files(tmp_path, with_seg=True)
    result = client.post("/api/cases/upload", data=data, files=files)
    assert result.status_code == 201
    import json
    assert json.loads((workspace / "schema_test/input_manifest.json").read_text())["segmentation_schema"] == "brats_2020"
    data["case_id"] = "wrong_schema"
    bad = phantom_array()
    bad[0, 0, 0] = 3
    files["seg"] = ("seg.nii.gz", volume_payload(tmp_path, "bad.nii.gz", array=bad), "application/octet-stream")
    assert client.post("/api/cases/upload", data=data, files=files).status_code == 400
    assert not (workspace / "wrong_schema").exists()
