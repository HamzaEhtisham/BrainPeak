"""Validated, atomic ingestion of local 3-D MRI cases.

Uploads are staged under the configured raw-data root, inspected through the
project's volume reader, and committed only after every required sequence has
passed validation. This module performs no cloud requests or model downloads.
"""

from __future__ import annotations

import json
import math
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath
from typing import BinaryIO, Any
from uuid import uuid4

import numpy as np

from src.core.brats import inspect_label_ids
from src.core.io_utils import ImageVolume, load_volume

_UPLOAD_CHUNK_BYTES = 1024 * 1024
_CASE_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
_MODALITIES = ("t1", "t1ce", "t2", "flair")


class CaseUploadError(ValueError):
    """A user-correctable case ingestion error with an HTTP status code."""

    def __init__(self, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class IncomingFile:
    """An untrusted upload filename and its already-open binary stream."""

    filename: str | None
    stream: BinaryIO


def validate_case_id(case_id: str) -> str:
    """Require a single conservative identifier usable in both storage roots."""

    if not _CASE_ID_PATTERN.fullmatch(case_id):
        raise CaseUploadError(
            "case_id must match ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$",
            status_code=400,
        )
    return case_id


def safe_upload_filename(filename: str | None) -> str:
    """Strip client path prefixes and restrict the stored basename."""

    if not filename:
        raise CaseUploadError("uploaded file is missing a filename")
    basename = PureWindowsPath(filename).name
    basename = Path(basename).name
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", basename).strip("._-")[:180]
    if not safe_name or safe_name in {".", ".."}:
        raise CaseUploadError("uploaded filename has no safe basename")
    return safe_name


def stream_upload_file(
    source: BinaryIO,
    destination: Path,
    *,
    max_file_bytes: int,
    remaining_case_bytes: int,
) -> int:
    """Copy an upload in bounded chunks and enforce file and case byte limits."""

    if max_file_bytes < 1:
        raise CaseUploadError("configured per-file upload byte limit must be positive", status_code=500)
    if remaining_case_bytes < 1:
        raise CaseUploadError("uploaded case exceeds the configured aggregate byte limit", status_code=413)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        source.seek(0)
    except (AttributeError, OSError):
        # Non-seekable uploads are consumed from their current position.
        pass
    written = 0
    try:
        with destination.open("xb") as output:
            while True:
                chunk = source.read(_UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                if not isinstance(chunk, (bytes, bytearray)):
                    raise CaseUploadError("uploaded content is not a binary stream")
                next_size = written + len(chunk)
                if next_size > max_file_bytes:
                    raise CaseUploadError(
                        f"uploaded file exceeds the configured {max_file_bytes} byte per-file limit",
                        status_code=413,
                    )
                if next_size > remaining_case_bytes:
                    raise CaseUploadError(
                        "uploaded case exceeds the configured aggregate byte limit",
                        status_code=413,
                    )
                output.write(chunk)
                written = next_size
    except CaseUploadError:
        raise
    except OSError as exc:
        raise CaseUploadError(f"could not stage uploaded file: {exc}") from exc
    if written == 0:
        raise CaseUploadError("uploaded file is empty")
    return written


def _check_extension(filename: str, scan_format: str, modality: str) -> None:
    normalized = filename.lower()
    valid = (
        normalized.endswith((".nii", ".nii.gz"))
        if scan_format == "nifti"
        else normalized.endswith(".nrrd")
        if scan_format == "nrrd"
        else normalized.endswith(".dcm")
    )
    if not valid:
        allowed = {"nifti": ".nii or .nii.gz", "nrrd": ".nrrd", "dicom": ".dcm"}[scan_format]
        raise CaseUploadError(f"{modality} file {filename!r} must use {allowed}")


def _check_nrrd_header(path: Path, modality: str, max_voxels: int) -> None:
    try:
        import nrrd

        header = nrrd.read_header(str(path))
    except Exception as exc:
        raise CaseUploadError(f"{modality} NRRD header could not be read: {exc}") from exc
    for field in ("space", "space directions", "space origin", "space units"):
        if field not in header:
            raise CaseUploadError(f"{modality} NRRD header is missing required field '{field}'")
    units = header["space units"]
    if not isinstance(units, (tuple, list)) or len(units) != 3:
        raise CaseUploadError(f"{modality} NRRD header field 'space units' must declare three axes in mm")
    if any(str(unit).strip().lower() != "mm" for unit in units):
        raise CaseUploadError(f"{modality} NRRD header field 'space units' must be ['mm', 'mm', 'mm']")
    coordinate_space = str(header["space"]).strip().lower()
    if coordinate_space not in {
        "lps",
        "left-posterior-superior",
        "ras",
        "right-anterior-superior",
    }:
        raise CaseUploadError(
            f"{modality} NRRD header field 'space' must declare LPS or RAS; received {header['space']!r}"
        )
    directions = np.asarray(header["space directions"], dtype=np.float64)
    origin = np.asarray(header["space origin"], dtype=np.float64)
    if directions.shape != (3, 3) or origin.shape != (3,):
        raise CaseUploadError(f"{modality} NRRD spatial fields must describe exactly three axes")
    if not np.isfinite(directions).all() or not np.isfinite(origin).all():
        raise CaseUploadError(f"{modality} NRRD spatial fields must contain only finite values")
    sizes = np.asarray(header.get("sizes"))
    if sizes.shape != (3,):
        raise CaseUploadError(f"{modality} NRRD header field 'sizes' must contain three dimensions")
    voxel_count = math.prod(int(size) for size in sizes)
    if voxel_count <= 0:
        raise CaseUploadError(f"{modality} NRRD header has invalid dimensions")
    if voxel_count > max_voxels:
        raise CaseUploadError(
            f"{modality} volume has {voxel_count} voxels, exceeding configured limit {max_voxels}",
            status_code=413,
        )


def _check_nifti_header(path: Path, modality: str, max_voxels: int) -> None:
    try:
        import nibabel as nib

        image = nib.load(str(path), mmap=True)
        shape = tuple(int(size) for size in image.shape)
    except Exception as exc:
        raise CaseUploadError(f"{modality} NIfTI header could not be read: {exc}") from exc
    if len(shape) != 3:
        raise CaseUploadError(f"{modality} NIfTI volume must be 3-D; received shape={shape}")
    if any(size <= 0 for size in shape):
        raise CaseUploadError(f"{modality} NIfTI header has invalid dimensions {shape}")
    voxel_count = math.prod(shape)
    if voxel_count > max_voxels:
        raise CaseUploadError(
            f"{modality} volume has {voxel_count} voxels, exceeding configured limit {max_voxels}",
            status_code=413,
        )


def _check_dicom_series(path: Path, modality: str, max_file_count: int, max_voxels: int) -> None:
    try:
        import pydicom
        from pydicom.uid import UID
    except ImportError as exc:
        raise CaseUploadError("DICOM upload requires the installed local pydicom package", status_code=500) from exc

    files = sorted(item for item in path.iterdir() if item.is_file())
    if not files:
        raise CaseUploadError(f"{modality} DICOM sequence is empty")
    if len(files) > max_file_count:
        raise CaseUploadError(
            f"{modality} DICOM sequence contains {len(files)} files; maximum is {max_file_count}",
            status_code=413,
        )
    series_uids: set[str] = set()
    voxel_count = 0
    for file_path in files:
        try:
            dataset = pydicom.dcmread(str(file_path), stop_before_pixels=True, force=False)
        except Exception as exc:
            raise CaseUploadError(f"{modality} DICOM file {file_path.name!r} is invalid: {exc}") from exc
        series_uid = getattr(dataset, "SeriesInstanceUID", None)
        if not series_uid:
            raise CaseUploadError(f"{modality} DICOM file {file_path.name!r} is missing SeriesInstanceUID")
        series_uids.add(str(series_uid))
        frame_count = int(getattr(dataset, "NumberOfFrames", 1))
        if frame_count != 1:
            raise CaseUploadError(
                f"{modality} DICOM file {file_path.name!r} has NumberOfFrames={frame_count}; only single-frame DICOM is supported"
            )
        transfer_syntax = getattr(getattr(dataset, "file_meta", None), "TransferSyntaxUID", None)
        if transfer_syntax is None:
            raise CaseUploadError(f"{modality} DICOM file {file_path.name!r} is missing TransferSyntaxUID")
        if UID(str(transfer_syntax)).is_compressed:
            raise CaseUploadError(
                f"{modality} DICOM file {file_path.name!r} uses compressed transfer syntax {transfer_syntax}; only uncompressed DICOM is supported"
            )
        try:
            rows = int(dataset.Rows)
            columns = int(dataset.Columns)
        except (AttributeError, TypeError, ValueError) as exc:
            raise CaseUploadError(f"{modality} DICOM file {file_path.name!r} is missing valid Rows/Columns") from exc
        if rows <= 0 or columns <= 0:
            raise CaseUploadError(f"{modality} DICOM file {file_path.name!r} has invalid Rows/Columns")
        voxel_count += rows * columns
        if voxel_count > max_voxels:
            raise CaseUploadError(
                f"{modality} DICOM series exceeds configured voxel limit {max_voxels}",
                status_code=413,
            )
    if len(series_uids) != 1:
        raise CaseUploadError(
            f"{modality} DICOM sequence contains multiple SeriesInstanceUID values; upload one series per sequence"
        )


def _load_validated_volume(
    path: Path,
    *,
    scan_format: str,
    modality: str,
    max_voxels: int,
    max_dicom_files: int,
) -> ImageVolume:
    if scan_format == "nifti":
        _check_nifti_header(path, modality, max_voxels)
    elif scan_format == "nrrd":
        _check_nrrd_header(path, modality, max_voxels)
    else:
        _check_dicom_series(path, modality, max_dicom_files, max_voxels)
    try:
        volume = load_volume(path)
    except Exception as exc:
        raise CaseUploadError(f"{modality} {scan_format.upper()} volume could not be loaded: {exc}") from exc
    if volume.array.ndim != 3:
        raise CaseUploadError(f"{modality} volume must be 3-D; received shape={volume.array.shape}")
    if not np.isfinite(volume.array).all():
        raise CaseUploadError(f"{modality} volume contains non-finite voxel values")
    if len(volume.metadata.spacing_mm) != 3 or any(
        not math.isfinite(float(spacing)) or float(spacing) <= 0 for spacing in volume.metadata.spacing_mm
    ):
        raise CaseUploadError(f"{modality} volume has invalid physical spacing")
    return volume


def _volume_summary(volume: ImageVolume) -> dict[str, object]:
    return {
        "shape_zyx": [int(value) for value in volume.metadata.shape],
        "spacing_mm_zyx": [float(value) for value in volume.metadata.spacing_mm],
        "origin_mm_lps": [float(value) for value in volume.metadata.origin_mm],
        "direction_zyx": [float(value) for value in volume.metadata.direction],
        "coordinate_system": volume.metadata.coordinate_system,
    }


def _resolved_case_path(root: Path, case_id: str) -> Path:
    candidate = (root / case_id).resolve()
    if candidate.parent != root:
        raise CaseUploadError("case path escapes its configured storage root", status_code=400)
    return candidate


def ingest_case(
    case_id: str,
    scan_format: str,
    files_by_slot: Mapping[str, Sequence[IncomingFile]],
    *,
    raw_root: str | Path,
    workspace_root: str | Path,
    limits: Mapping[str, Any],
    segmentation_schema: str = "generic",
) -> dict[str, Any]:
    """Validate and atomically commit a four-sequence 3-D case."""

    validate_case_id(case_id)
    scan_format = str(scan_format).strip().lower()
    if scan_format not in {"nifti", "nrrd", "dicom"}:
        raise CaseUploadError("scan_format must be one of: nifti, nrrd, dicom")
    if scan_format == "dicom" and files_by_slot.get("seg"):
        raise CaseUploadError("optional seg upload is supported only for NIfTI or NRRD; DICOM seg upload is unsupported")
    allowed_slots = set(_MODALITIES) | {"seg"}
    unknown_slots = set(files_by_slot) - allowed_slots
    if unknown_slots:
        raise CaseUploadError(f"unknown upload slot(s): {sorted(unknown_slots)}")
    for modality in _MODALITIES:
        slot_files = tuple(files_by_slot.get(modality, ()))
        if not slot_files:
            raise CaseUploadError(f"missing required sequence: {modality}")
        if scan_format != "dicom" and len(slot_files) != 1:
            raise CaseUploadError(f"{modality} requires exactly one {scan_format.upper()} volume")
    if files_by_slot.get("seg") and len(files_by_slot["seg"]) != 1:
        raise CaseUploadError("seg requires exactly one NIfTI or NRRD label volume")

    try:
        max_file_bytes = int(float(limits["max_file_mb"]) * 1024 * 1024)
        max_total_bytes = int(float(limits["max_case_total_mb"]) * 1024 * 1024)
        max_dicom_files = int(limits["max_dicom_files_per_sequence"])
        max_voxels = int(limits["max_volume_voxels"])
    except (KeyError, TypeError, ValueError) as exc:
        raise CaseUploadError("3D upload configuration is incomplete or invalid", status_code=500) from exc
    if min(max_file_bytes, max_total_bytes, max_dicom_files, max_voxels) < 1:
        raise CaseUploadError("3D upload configuration limits must be positive", status_code=500)

    raw_root_path = Path(raw_root).resolve()
    workspace_root_path = Path(workspace_root).resolve()
    raw_root_path.mkdir(parents=True, exist_ok=True)
    workspace_root_path.mkdir(parents=True, exist_ok=True)
    raw_case = _resolved_case_path(raw_root_path, case_id)
    workspace_case = _resolved_case_path(workspace_root_path, case_id)
    if raw_case.exists() or workspace_case.exists():
        raise CaseUploadError(f"case_id {case_id!r} already exists in raw data or workspace", status_code=409)

    staging_id = uuid4().hex
    raw_stage = raw_root_path / f".staging_{staging_id}"
    workspace_stage = workspace_root_path / f".staging_{staging_id}"
    raw_committed = False
    workspace_committed = False
    total_bytes = 0
    try:
        raw_stage.mkdir()
        workspace_stage.mkdir()
        paths: dict[str, str | None] = {name: None for name in (*_MODALITIES, "seg")}
        summaries: dict[str, dict[str, object]] = {}
        volumes: dict[str, ImageVolume] = {}
        for modality in (*_MODALITIES, *(('seg',) if files_by_slot.get("seg") else ())):
            slot_files = tuple(files_by_slot[modality])
            if scan_format == "dicom":
                modality_directory = raw_stage / modality
                modality_directory.mkdir()
                stored_names: set[str] = set()
                for index, upload in enumerate(slot_files, start=1):
                    safe_name = safe_upload_filename(upload.filename)
                    _check_extension(safe_name, scan_format, modality)
                    candidate_name = safe_name
                    if candidate_name in stored_names:
                        candidate_name = f"{index:04d}_{safe_name}"
                    stored_names.add(candidate_name)
                    destination = modality_directory / candidate_name
                    remaining = max_total_bytes - total_bytes
                    total_bytes += stream_upload_file(
                        upload.stream,
                        destination,
                        max_file_bytes=max_file_bytes,
                        remaining_case_bytes=remaining,
                    )
                input_path = modality_directory
                relative_path = f"{case_id}/{modality}"
            else:
                upload = slot_files[0]
                safe_name = safe_upload_filename(upload.filename)
                _check_extension(safe_name, scan_format, modality)
                destination = raw_stage / modality / safe_name
                remaining = max_total_bytes - total_bytes
                total_bytes += stream_upload_file(
                    upload.stream,
                    destination,
                    max_file_bytes=max_file_bytes,
                    remaining_case_bytes=remaining,
                )
                input_path = destination
                relative_path = f"{case_id}/{modality}/{safe_name}"

            if modality == "seg" and scan_format not in {"nifti", "nrrd"}:
                raise CaseUploadError("segmentation labels are supported only for NIfTI or NRRD")
            volume = _load_validated_volume(
                input_path,
                scan_format=scan_format,
                modality=modality,
                max_voxels=max_voxels,
                max_dicom_files=max_dicom_files,
            )
            summaries[modality] = _volume_summary(volume)
            volumes[modality] = volume
            paths[modality] = relative_path

        reference_shape = tuple(volumes["flair"].array.shape)
        seg_unique_labels: list[int] | None = None
        if "seg" in volumes:
            seg_volume = volumes["seg"]
            if tuple(seg_volume.array.shape) != reference_shape:
                raise CaseUploadError(
                    f"segmentation spatial shape {tuple(seg_volume.array.shape)} does not match T2-FLAIR reference shape {reference_shape}"
                )
            try:
                seg_unique_labels = [label for label in inspect_label_ids(seg_volume.array) if label != 0]
            except ValueError as exc:
                raise CaseUploadError(f"segmentation label validation failed: {exc}") from exc

        if segmentation_schema not in {"generic", "brats_2020"}:
            raise CaseUploadError("Unsupported segmentation schema")
        if segmentation_schema == "brats_2020" and (
            seg_unique_labels is None or not set(seg_unique_labels) <= {1, 2, 4}
        ):
            raise CaseUploadError("BraTS 2020 requires a mask with labels from 0, 1, 2 and 4")
        manifest: dict[str, Any] = {
            "segmentation_schema": segmentation_schema,
            "case_id": case_id,
            "format": scan_format,
            "source_kind": "real_3d",
            "is_pseudo_3d": False,
            "exclude_from_clinical_benchmarks": False,
            "single_channel_replicated": False,
            "created_at": datetime.now(UTC).isoformat(),
            "paths": paths,
            "sequence_paths": {key: value for key, value in paths.items() if key != "seg"},
            "t1_path": paths["t1"],
            "t1ce_path": paths["t1ce"],
            "t2_path": paths["t2"],
            "t2_flair_path": paths["flair"],
            "seg_path": paths["seg"],
            "volume_shape_zyx": list(reference_shape),
            "spacing_mm_zyx": summaries["flair"]["spacing_mm_zyx"],
            "orientation_summary": summaries,
            "seg_unique_labels": seg_unique_labels,
            "upload_total_bytes": total_bytes,
            "warnings": (
                ["DICOM input was validated as one single-series, single-frame, uncompressed sequence per modality."]
                if scan_format == "dicom"
                else []
            ),
        }
        (workspace_stage / "input_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        if raw_case.exists() or workspace_case.exists():
            raise CaseUploadError(f"case_id {case_id!r} already exists in raw data or workspace", status_code=409)
        raw_stage.rename(raw_case)
        raw_committed = True
        try:
            workspace_stage.rename(workspace_case)
            workspace_committed = True
        except Exception:
            shutil.rmtree(raw_case, ignore_errors=True)
            raw_committed = False
            raise
        return manifest
    except CaseUploadError:
        if raw_committed:
            shutil.rmtree(raw_case, ignore_errors=True)
        if workspace_committed:
            shutil.rmtree(workspace_case, ignore_errors=True)
        shutil.rmtree(raw_stage, ignore_errors=True)
        shutil.rmtree(workspace_stage, ignore_errors=True)
        raise
    except Exception as exc:
        if raw_committed:
            shutil.rmtree(raw_case, ignore_errors=True)
        if workspace_committed:
            shutil.rmtree(workspace_case, ignore_errors=True)
        shutil.rmtree(raw_stage, ignore_errors=True)
        shutil.rmtree(workspace_stage, ignore_errors=True)
        raise CaseUploadError(f"case upload failed before commit: {type(exc).__name__}: {exc}") from exc
