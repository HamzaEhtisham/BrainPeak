"""Read-only discovery and validation for locally supplied BraTS-style cases.

This module never downloads, copies, or modifies input data. It validates each
case through the project's metadata-preserving volume reader and reports
observed segmentation IDs without normalizing unknown labels.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.core.brats import inspect_label_ids
from src.core.io_utils import load_volume

_REQUIRED_MODALITIES = ("t1", "t1ce", "t2", "flair", "seg")
_MODALITY_PATTERN = re.compile(
    r"(?:^|[^a-z0-9])(t1ce|t1c|t1gd|flair|t2f|t1|t2|segm|seg)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)
_ALIAS_TO_MODALITY = {
    "t1": "t1",
    "t1ce": "t1ce",
    "t1c": "t1ce",
    "t1gd": "t1ce",
    "t2": "t2",
    "flair": "flair",
    "t2f": "flair",
    "seg": "seg",
    "segm": "seg",
}


@dataclass(frozen=True, slots=True)
class BratsCaseFiles:
    case_id: str
    case_directory: Path
    files: dict[str, Path]
    shape_zyx: tuple[int, int, int]
    spacing_zyx_mm: tuple[float, float, float]
    origin_mm: tuple[float, float, float]
    direction: tuple[float, ...]
    coordinate_system: str
    seg_unique_labels: tuple[int, ...]
    upload_total_bytes: int
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DiscoveryResult:
    dataset_root: Path
    case_directories_examined: int
    valid_cases: tuple[BratsCaseFiles, ...]
    skipped_cases: tuple[dict[str, str], ...]


def natural_sort_key(value: str) -> tuple[object, ...]:
    """Sort patient IDs numerically where digits occur."""

    return tuple(
        int(part) if part.isdigit() else part.casefold()
        for part in re.split(r"(\d+)", value)
    )


def _nifti_stem(path: Path) -> str | None:
    name = path.name
    lower = name.casefold()
    if lower.endswith(".nii.gz"):
        return name[:-7]
    if lower.endswith(".nii"):
        return name[:-4]
    return None


def modality_for_filename(path: Path) -> str | None:
    """Map a NIfTI filename to a known modality using delimited suffix tokens."""

    stem = _nifti_stem(path)
    if stem is None:
        return None
    matches = list(_MODALITY_PATTERN.finditer(stem))
    if not matches:
        return None
    # BraTS modality tokens conventionally occur at the end. Select only a
    # terminal token, avoiding incidental occurrences in patient identifiers.
    terminal = [match for match in matches if not stem[match.end() :].strip("_- .")]
    if len(terminal) != 1:
        return None
    return _ALIAS_TO_MODALITY[terminal[0].group(1).casefold()]


def _case_file_matches(case_directory: Path) -> dict[str, list[Path]]:
    matches = {name: [] for name in _REQUIRED_MODALITIES}
    try:
        entries = sorted(case_directory.iterdir(), key=lambda path: natural_sort_key(path.name))
    except OSError:
        return matches
    for path in entries:
        if path.is_file():
            modality = modality_for_filename(path)
            if modality is not None:
                matches[modality].append(path)
    return matches


def _candidate_containers(root: Path) -> list[Path]:
    containers = [root]
    try:
        children = list(root.iterdir())
    except OSError:
        return containers
    for child in children:
        if not child.is_dir():
            continue
        name = child.name.casefold()
        if "training" in name or "validation" in name or name in {"train", "val"}:
            containers.append(child)
        try:
            grandchildren = list(child.iterdir())
        except OSError:
            continue
        for grandchild in grandchildren:
            if grandchild.is_dir() and (
                "training" in grandchild.name.casefold()
                or "validation" in grandchild.name.casefold()
                or grandchild.name.casefold() in {"train", "val"}
            ):
                containers.append(grandchild)
    return list(dict.fromkeys(path.resolve() for path in containers))


def _candidate_case_directories(root: Path) -> list[Path]:
    if any(_case_file_matches(root).values()):
        return [root]
    candidates: dict[Path, None] = {}
    for container in _candidate_containers(root):
        try:
            children = list(container.iterdir())
        except OSError:
            continue
        for child in children:
            if child.is_dir() and any(_case_file_matches(child).values()):
                candidates[child.resolve()] = None
    return sorted(candidates, key=lambda path: natural_sort_key(path.name))


def _validate_case(case_directory: Path, matches: dict[str, list[Path]]) -> BratsCaseFiles:
    for modality in _REQUIRED_MODALITIES:
        paths = matches[modality]
        if not paths:
            raise ValueError(f"missing_required_modality:{modality}")
        if len(paths) > 1:
            raise ValueError(
                f"ambiguous_modality:{modality}; matched {[path.name for path in paths]}"
            )

    selected = {modality: matches[modality][0] for modality in _REQUIRED_MODALITIES}
    reference_metadata: Any = None
    shape: tuple[int, int, int] | None = None
    seg_unique_labels: tuple[int, ...] = ()
    for modality in ("t1", "t1ce", "t2", "flair", "seg"):
        volume = load_volume(selected[modality])
        if not np.isfinite(volume.array).all():
            raise ValueError(f"non_finite_voxels:{modality}")
        metadata = volume.metadata
        if modality == "seg":
            try:
                labels = inspect_label_ids(volume.array)
            except ValueError as exc:
                raise ValueError(f"invalid_segmentation:{exc}") from exc
            nonzero_labels = tuple(value for value in labels if value != 0)
        else:
            nonzero_labels = ()
        if reference_metadata is None:
            reference_metadata = metadata
            shape = (
                int(volume.array.shape[0]),
                int(volume.array.shape[1]),
                int(volume.array.shape[2]),
            )
        else:
            if tuple(volume.array.shape) != shape:
                raise ValueError(
                    f"spatial_shape_mismatch:{modality}={tuple(volume.array.shape)}; reference={shape}"
                )
            for field in ("spacing_mm", "origin_mm", "direction"):
                if not np.allclose(
                    getattr(metadata, field),
                    getattr(reference_metadata, field),
                    rtol=0.0,
                    atol=1e-5,
                ):
                    raise ValueError(f"spatial_metadata_mismatch:{modality}.{field}")
            if metadata.coordinate_system.upper() != reference_metadata.coordinate_system.upper():
                raise ValueError(f"spatial_metadata_mismatch:{modality}.coordinate_system")
        if modality == "seg":
            seg_unique_labels = nonzero_labels
        del volume

    assert reference_metadata is not None and shape is not None
    expected_brats_labels = {1, 2, 4}
    unknown_labels = sorted(set(seg_unique_labels) - expected_brats_labels)
    warnings = [
        "BraTS 2020 scans are pre-skull-stripped, co-registered, and resampled to 1 mm³.",
        "N4 bias correction, registration, and skull stripping were not repeated because this dataset is pre-aligned.",
    ]
    if unknown_labels:
        warnings.append(
            f"Segmentation contains non-standard label IDs {unknown_labels}; they were preserved and are not mapped automatically."
        )
    return BratsCaseFiles(
        case_id=case_directory.name,
        case_directory=case_directory.resolve(),
        files=selected,
        shape_zyx=shape,
        spacing_zyx_mm=(
            float(reference_metadata.spacing_mm[0]),
            float(reference_metadata.spacing_mm[1]),
            float(reference_metadata.spacing_mm[2]),
        ),
        origin_mm=(
            float(reference_metadata.origin_mm[0]),
            float(reference_metadata.origin_mm[1]),
            float(reference_metadata.origin_mm[2]),
        ),
        direction=tuple(float(value) for value in reference_metadata.direction),
        coordinate_system=reference_metadata.coordinate_system,
        seg_unique_labels=tuple(seg_unique_labels),
        upload_total_bytes=sum(path.stat().st_size for path in selected.values()),
        warnings=tuple(warnings),
    )


def discover_brats_cases(dataset_root: str | Path) -> DiscoveryResult:
    """Discover and fully validate local BraTS-style cases without writing files."""

    root = Path(dataset_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"dataset root is not a directory: {root}")
    directories = _candidate_case_directories(root)
    valid: list[BratsCaseFiles] = []
    skipped: list[dict[str, str]] = []
    for directory in directories:
        case_id = directory.name
        matches = _case_file_matches(directory)
        try:
            valid.append(_validate_case(directory, matches))
        except Exception as exc:
            reason = str(exc)
            if not matches["seg"] and (
                "validation" in directory.as_posix().casefold()
                or "missing_required_modality:seg" in reason
            ):
                reason = "missing_seg_mask"
            skipped.append({"case_id": case_id, "path": str(directory), "reason": reason})
    valid.sort(key=lambda case: natural_sort_key(case.case_id))
    skipped.sort(key=lambda case: natural_sort_key(case["case_id"]))
    return DiscoveryResult(
        dataset_root=root,
        case_directories_examined=len(directories),
        valid_cases=tuple(valid),
        skipped_cases=tuple(skipped),
    )


def filter_ineligible_provenance(
    cases: list[BratsCaseFiles] | tuple[BratsCaseFiles, ...],
    *,
    workspace_root: str | Path | None = None,
    raw_root: str | Path | None = None,
) -> tuple[list[BratsCaseFiles], list[dict[str, str]]]:
    """Exclude locally manifested pseudo-3D or non-real cases from real-data runs."""

    workspace = Path(workspace_root).expanduser().resolve() if workspace_root is not None else None
    raw = Path(raw_root).expanduser().resolve() if raw_root is not None else None
    eligible: list[BratsCaseFiles] = []
    skipped: list[dict[str, str]] = []
    for case in cases:
        candidates = [case.case_directory / "input_manifest.json"]
        if workspace is not None and raw is not None:
            try:
                case.case_directory.resolve().relative_to(raw)
            except ValueError:
                pass
            else:
                candidates.append(workspace / case.case_id / "input_manifest.json")
        manifests: list[dict[str, Any]] = []
        manifest_error: str | None = None
        for path in dict.fromkeys(candidates):
            if not path.is_file():
                continue
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                manifest_error = f"invalid_provenance_manifest:{type(exc).__name__}:{exc}"
                break
            if not isinstance(value, dict):
                manifest_error = "invalid_provenance_manifest:root must be a JSON object"
                break
            manifests.append(value)
        if manifest_error is not None:
            skipped.append({"case_id": case.case_id, "path": str(case.case_directory), "reason": manifest_error})
            continue
        excluded = False
        for manifest in manifests:
            if (
                manifest.get("is_pseudo_3d") is True
                or manifest.get("exclude_from_clinical_benchmarks") is True
                or manifest.get("data_source") == "SYNTHETIC_PHANTOM"
                or (manifest.get("source_kind") is not None and manifest.get("source_kind") != "real_3d")
            ):
                excluded = True
                break
        if excluded:
            skipped.append({"case_id": case.case_id, "path": str(case.case_directory), "reason": "excluded_by_provenance"})
            continue
        eligible.append(case)
    return eligible, skipped
