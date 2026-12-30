"""Run a local CPU-safe BraTS 2020 discovery, preprocessing, and benchmark batch.

No dataset is downloaded. BraTS inputs are read from the supplied path, and
only selected cases are copied into the local workspace for UI ingestion.
The Mustaqeem 2012 baseline is explicitly evaluated on one central 2-D slice;
it is not represented as a 3-D method.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import re
import shutil
import sys
import tempfile
import time
import traceback
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_benchmark import compute_metrics
from src.baselines.mustaqeem_2012 import Mustaqeem2012Config, run_mustaqeem_2012
from src.core.brats_batch import BratsCaseFiles, discover_brats_cases, filter_ineligible_provenance
from src.core.io_utils import ImageVolume, load_volume, save_volume
from src.core.schemas import DataSource, ImageMetadata
from src.preprocessing.normalize import NormalizeConfig, normalize_volume
from src.preprocessing.quality_gate import QualityGateConfig, run_quality_gate
from src.segmentation.multimodal_fusion import FusionConfig, fuse_multimodal_tumor_regions
from src.segmentation.postprocess import PostprocessConfig, postprocess_labels

CASE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
BRATS_PREALIGNED_CAVEAT = (
    "BraTS 2020 scans are pre-skull-stripped, co-registered, and resampled to 1 mm³."
)


def _resolved_path(value: str | Path, root: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _load_config(config_path: Path) -> dict[str, Any]:
    value = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"pipeline configuration must be a mapping: {config_path}")
    return value


def _assert_case_id(case_id: str) -> None:
    if not CASE_ID_PATTERN.fullmatch(case_id):
        raise ValueError(f"unsafe case_id {case_id!r}; expected ^[A-Za-z0-9][A-Za-z0-9_-]{{0,63}}$")


def _space_signature(volume: ImageVolume) -> tuple[Any, ...]:
    metadata = volume.metadata
    return (
        tuple(volume.array.shape),
        tuple(metadata.spacing_mm),
        tuple(metadata.origin_mm),
        tuple(metadata.direction),
        metadata.coordinate_system.upper(),
    )


def _assert_matching_geometry(volumes: dict[str, ImageVolume]) -> None:
    reference = volumes["flair"]
    ref_signature = _space_signature(reference)
    for modality, volume in volumes.items():
        if tuple(volume.array.shape) != ref_signature[0]:
            raise ValueError(f"{modality} shape does not match FLAIR reference")
        for field in ("spacing_mm", "origin_mm", "direction"):
            if not np.allclose(
                getattr(volume.metadata, field),
                getattr(reference.metadata, field),
                rtol=0.0,
                atol=1e-5,
            ):
                raise ValueError(f"{modality} {field} does not match FLAIR reference")
        if volume.metadata.coordinate_system.upper() != reference.metadata.coordinate_system.upper():
            raise ValueError(f"{modality} coordinate system does not match FLAIR reference")


def _safe_metric(value: Any) -> float | int | None:
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    return None


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def _atomic_json_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            stream.write(json.dumps(_json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _benchmark_checkpoint_signature(
    selected: Sequence[BratsCaseFiles],
    *,
    config: dict[str, Any],
    run_preprocess: bool,
    run_benchmark: bool,
    run_baseline: bool,
    data_source: DataSource,
) -> str:
    inputs = []
    for case in selected:
        files = {}
        for modality, path in case.files.items():
            resolved = path.resolve()
            stat = resolved.stat()
            files[modality] = {"path": str(resolved), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        inputs.append({"case_id": case.case_id, "files": files})
    identity = {
        "schema_version": 1,
        "cases": inputs,
        "config": config,
        "run_preprocess": run_preprocess,
        "run_benchmark": run_benchmark,
        "run_baseline": run_baseline,
        "data_source": data_source,
    }
    serialized = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _binary_metrics(
    prediction: np.ndarray,
    reference: np.ndarray,
    metadata: ImageMetadata,
    *,
    data_source: DataSource,
) -> dict[str, Any]:
    pred = ImageVolume(np.asarray(prediction, dtype=np.uint8), metadata)
    ref = ImageVolume(np.asarray(reference, dtype=np.uint8), metadata)
    raw = compute_metrics(pred, ref, data_source=data_source)
    result: dict[str, Any] = {
        name: _safe_metric(raw.get(name))
        for name in ("dice", "iou", "lesion_wise_dice", "hd95_mm")
    }
    if result["hd95_mm"] is None:
        result["hd95_undefined_reason"] = "HD95 is undefined when exactly one of prediction or reference is empty."
    return result


def _central_slice_metadata(metadata: ImageMetadata, z_index: int) -> ImageMetadata:
    direction = np.asarray(metadata.direction, dtype=np.float64).reshape(3, 3)
    displacement = direction[:, 0] * float(metadata.spacing_mm[0]) * z_index
    origin = np.asarray(metadata.origin_mm, dtype=np.float64) + displacement
    return metadata.model_copy(
        update={
            "shape": (1, int(metadata.shape[1]), int(metadata.shape[2])),
            "origin_mm": tuple(float(value) for value in origin),
        }
    )


def _run_baseline_slice(
    image_slice: np.ndarray,
    reference_mask: np.ndarray,
    slice_metadata: ImageMetadata,
    config: dict[str, Any],
    *,
    data_source: DataSource,
    enabled: bool,
) -> dict[str, Any]:
    adaptation = "Existing Mustaqeem 2012 implementation applied to one raw-intensity FLAIR slice."
    if not enabled:
        return {
            "status": "disabled_by_configuration",
            "metrics": {},
            "runtime_ms": None,
            "adaptation": adaptation,
        }
    baseline_section = config.get("baseline", {}).get("mustaqeem_2012", {})
    baseline_config = Mustaqeem2012Config.from_mapping(baseline_section)
    started = time.perf_counter()
    baseline = run_mustaqeem_2012(
        np.asarray(image_slice),
        baseline_config,
        data_source=data_source,
    )
    runtime_ms = (time.perf_counter() - started) * 1000.0
    metrics = _binary_metrics(
        baseline.tumor_mask[np.newaxis, ...],
        np.asarray(reference_mask, dtype=bool)[np.newaxis, ...],
        slice_metadata,
        data_source=data_source,
    )
    return {
        "status": "completed",
        "metrics": metrics,
        "runtime_ms": runtime_ms,
        "adaptation": adaptation,
    }


def _preprocess_and_segment(
    case: BratsCaseFiles,
    config: dict[str, Any],
    *,
    run_benchmark: bool,
    data_source: DataSource,
) -> tuple[dict[str, ImageVolume], ImageVolume | None, dict[str, Any]]:
    volumes: dict[str, ImageVolume] = {}
    try:
        for modality in ("t1", "t1ce", "t2", "flair", "seg"):
            volume = load_volume(case.files[modality])
            volume.metadata = volume.metadata.model_copy(update={"sequence": modality})
            volumes[modality] = volume
        _assert_matching_geometry(volumes)
        quality_config = QualityGateConfig.from_mapping(config.get("quality_gate", {}))
        quality_results: dict[str, Any] = {}
        for modality in ("t1", "t1ce", "t2", "flair"):
            result = run_quality_gate(
                volumes[modality],
                quality_config,
                data_source=data_source,
                expected_sequences=(modality,),
            )
            quality_results[modality] = result
            if not result.passed:
                failed_checks = [name for name, passed in result.checks.items() if not passed]
                raise ValueError(f"quality_gate_rejected:{modality}:{','.join(failed_checks)}")

        # BraTS is already skull-stripped, registered, and nominally isotropic.
        # Keep source geometry unchanged; do not repeat N4, registration, or skull stripping.
        brain_mask = np.logical_or.reduce(
            [np.asarray(volumes[name].array) != 0 for name in ("t1", "t1ce", "t2", "flair")]
        )
        if not np.any(brain_mask):
            raise ValueError("prealigned foreground mask is empty across all four modalities")
        normalize_section = dict(config.get("preprocessing", {}).get("normalize", {}))
        source_spacing = tuple(float(value) for value in volumes["flair"].metadata.spacing_mm)
        normalize_section["target_spacing_mm"] = list(source_spacing)
        normalize_config = NormalizeConfig.from_mapping(normalize_section)
        normalized: dict[str, ImageVolume] = {}
        for modality in ("t1", "t1ce", "t2", "flair"):
            normalized[modality] = normalize_volume(
                volumes[modality],
                brain_mask,
                normalize_config,
                data_source=data_source,
            ).normalized_volume

        stage_metadata: dict[str, Any] = {
            "quality_gate": {
                modality: result.stage_result.metrics for modality, result in quality_results.items()
            },
            "stages_skipped": {
                "n4_bias_correction": "BraTS 2020 is supplied pre-aligned; N4 was not repeated.",
                "registration": "BraTS 2020 is supplied co-registered; registration was not repeated.",
                "skull_stripping": "BraTS 2020 is supplied skull-stripped; skull stripping was not repeated.",
            },
            "brats_prealigned_caveat": BRATS_PREALIGNED_CAVEAT,
        }
        if not run_benchmark:
            return normalized, None, stage_metadata

        fusion = fuse_multimodal_tumor_regions(
            normalized["flair"].array,
            normalized["t1ce"].array,
            brain_mask,
            FusionConfig.from_mapping(config.get("segmentation", {}).get("fusion", {})),
            data_source=data_source,
            structural_t2=normalized["t2"].array if (
                data_source == "REAL_SCAN" and config["segmentation"]["fusion"].get("use_t2_context", False)
            ) else None,
        )
        postprocessed = postprocess_labels(
            fusion.labels,
            brain_mask,
            PostprocessConfig.from_mapping(config.get("segmentation", {}).get("postprocess", {})),
            data_source=data_source,
        )
        prediction = ImageVolume(postprocessed.labels, volumes["flair"].metadata)
        stage_metadata["segmentation"] = {
            "fusion": fusion.stage_result.metrics,
            "postprocess": postprocessed.stage_result.metrics,
        }
        return normalized, prediction, stage_metadata
    finally:
        # The returned normalized volumes and prediction remain live; release source arrays.
        for modality in list(volumes):
            if modality != "seg":
                del volumes[modality]
        gc.collect()


def _benchmark_case(
    case: BratsCaseFiles,
    prediction: ImageVolume,
    normalized: dict[str, ImageVolume],
    config: dict[str, Any],
    *,
    data_source: DataSource,
    run_baseline: bool,
) -> dict[str, Any]:
    reference_volume = load_volume(case.files["seg"])
    if _space_signature(prediction) != _space_signature(reference_volume):
        raise ValueError("upgraded prediction geometry differs from BraTS segmentation geometry")

    label_mapping = {
        int(source): int(target)
        for source, target in config.get("brats", {}).get("label_mapping", {}).items()
    }
    present_labels = set(case.seg_unique_labels)
    mapped = [
        (source_id, pipeline_id)
        for source_id, pipeline_id in sorted(label_mapping.items())
        if source_id in present_labels
    ]
    unknown_ids = sorted(present_labels - set(label_mapping))
    region_results: dict[str, Any] = {}
    for source_id, pipeline_id in mapped:
        region_results[str(source_id)] = {
            "reference_label_id": source_id,
            "pipeline_label_id": pipeline_id,
            "metrics": _binary_metrics(
                prediction.array == pipeline_id,
                reference_volume.array == source_id,
                reference_volume.metadata,
                data_source=data_source,
            ),
        }

    center_z = int(reference_volume.array.shape[0] // 2)
    slice_metadata = _central_slice_metadata(reference_volume.metadata, center_z)
    reference_center = reference_volume.array[center_z] > 0
    upgraded_center_metrics = _binary_metrics(
        (prediction.array[center_z] > 0)[np.newaxis, ...],
        reference_center[np.newaxis, ...],
        slice_metadata,
        data_source=data_source,
    )
    baseline_slice = None
    if run_baseline:
        raw_flair = load_volume(case.files["flair"])
        _assert_matching_geometry({"flair": raw_flair, "seg": reference_volume})
        baseline_slice = np.asarray(raw_flair.array[center_z])
        del raw_flair

    per_region_values = [entry["metrics"] for entry in region_results.values()]
    macro_metrics: dict[str, float | None] = {}
    for metric_name in ("dice", "iou", "lesion_wise_dice", "hd95_mm"):
        values = [
            float(item[metric_name])
            for item in per_region_values
            if isinstance(item.get(metric_name), (float, int)) and math.isfinite(float(item[metric_name]))
        ]
        macro_metrics[metric_name] = float(np.mean(values)) if values else None

    return {
        "upgraded_pipeline": {
            "scope": "3-D per observed BraTS label, using only the explicit configured label mapping.",
            "per_region": region_results,
            "macro_metrics": macro_metrics,
            "runtime_ms": None,
            "unknown_reference_label_ids": unknown_ids,
        },
        "central_slice_comparison": {
            "slice_axis": "axial",
            "slice_index_zyx": center_z,
            "slice_count": 1,
            "scope": "2-D central axial slice only; the Mustaqeem 2012 implementation is not a 3-D method.",
            "reference_mask": "binary union of all nonzero observed BraTS labels",
            "upgraded_pipeline": upgraded_center_metrics,
            "mustaqeem_2012": _run_baseline_slice(
                baseline_slice,
                reference_center,
                slice_metadata,
                config,
                data_source=data_source,
                enabled=run_baseline,
            ),
        },
    }


def _manifest_for_case(
    case: BratsCaseFiles,
    case_id: str,
    raw_directory: Path,
    *,
    data_source: DataSource,
) -> dict[str, Any]:
    is_real_scan = data_source == "REAL_SCAN"
    raw_paths = {
        modality: f"{case_id}/{case.files[modality].name}"
        for modality in ("t1", "t1ce", "t2", "flair", "seg")
    }
    return {
        "case_id": case_id,
        "format": "nifti",
        "source_kind": "real_3d" if is_real_scan else "synthetic_fixture",
        "data_source": data_source,
        "is_pseudo_3d": False,
        "exclude_from_clinical_benchmarks": not is_real_scan,
        "single_channel_replicated": False,
        "dataset": "BraTS2020_Training" if is_real_scan else "SYNTHETIC_BraTS_FORMATTED_FIXTURE",
        "brats_prealigned": True,
        "created_at": datetime.now(UTC).isoformat(),
        "relative_paths": raw_paths,
        "paths": raw_paths,
        "volume_shape_zyx": list(case.shape_zyx),
        "spacing_mm_zyx": list(case.spacing_zyx_mm),
        "origin_mm": list(case.origin_mm),
        "direction": list(case.direction),
        "coordinate_system": case.coordinate_system,
        "seg_unique_labels": list(case.seg_unique_labels),
        "upload_total_bytes": case.upload_total_bytes,
        "warnings": list(case.warnings),
        "preprocessing_policy": {
            "quality_gate": "run on all four MRI sequences",
            "normalization": "z-score inside the supplied nonzero foreground mask; source spacing preserved",
            "n4_bias_correction": "skipped: BraTS 2020 is pre-aligned",
            "registration": "skipped: BraTS 2020 is co-registered",
            "skull_stripping": "skipped: BraTS 2020 is skull-stripped",
        },
    }


def _commit_case(
    case: BratsCaseFiles,
    raw_root: Path,
    workspace_root: Path,
    *,
    overwrite: bool,
    ingest_mode: str,
    data_source: DataSource,
) -> tuple[Path, Path]:
    _assert_case_id(case.case_id)
    raw_root.mkdir(parents=True, exist_ok=True)
    workspace_root.mkdir(parents=True, exist_ok=True)
    raw_target = raw_root / case.case_id
    workspace_target = workspace_root / case.case_id
    if (raw_target.exists() or workspace_target.exists()) and not overwrite:
        raise FileExistsError(f"case already exists in data/raw or data/workspace: {case.case_id}")
    if ingest_mode not in {"copy", "symlink"}:
        raise ValueError(f"unsupported ingest mode: {ingest_mode}")

    staging_id = uuid4().hex
    staged_raw = raw_root / f".staging_{staging_id}"
    staged_workspace = workspace_root / f".staging_{staging_id}"
    backup_raw = raw_root / f".backup_{staging_id}"
    backup_workspace = workspace_root / f".backup_{staging_id}"
    moved_old_raw = moved_old_workspace = committed_raw = committed_workspace = False
    try:
        staged_raw.mkdir()
        staged_workspace.mkdir()
        for modality, source in case.files.items():
            destination = staged_raw / source.name
            if ingest_mode == "copy":
                shutil.copy2(source, destination)
            else:
                resolved_source = source.resolve(strict=True)
                try:
                    resolved_source.relative_to(raw_root.resolve())
                except ValueError as exc:
                    raise ValueError(
                        "external symlink ingestion is refused: API path checks resolve symlinks "
                        "and require inputs to remain inside data/raw; use --ingest-mode copy or "
                        "benchmark directly from --dataset-root"
                    ) from exc
                destination.symlink_to(resolved_source)
        staged_case = BratsCaseFiles(
            case_id=case.case_id,
            case_directory=staged_raw,
            files={name: staged_raw / path.name for name, path in case.files.items()},
            shape_zyx=case.shape_zyx,
            spacing_zyx_mm=case.spacing_zyx_mm,
            origin_mm=case.origin_mm,
            direction=case.direction,
            coordinate_system=case.coordinate_system,
            seg_unique_labels=case.seg_unique_labels,
            upload_total_bytes=case.upload_total_bytes,
            warnings=case.warnings,
        )
        manifest = _manifest_for_case(staged_case, case.case_id, raw_target, data_source=data_source)
        manifest_path = staged_workspace / "input_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        if raw_target.exists():
            raw_target.rename(backup_raw)
            moved_old_raw = True
        if workspace_target.exists():
            workspace_target.rename(backup_workspace)
            moved_old_workspace = True
        staged_raw.rename(raw_target)
        committed_raw = True
        staged_workspace.rename(workspace_target)
        committed_workspace = True
        if moved_old_raw:
            shutil.rmtree(backup_raw, ignore_errors=True)
        if moved_old_workspace:
            shutil.rmtree(backup_workspace, ignore_errors=True)
        return raw_target, workspace_target
    except Exception:
        if committed_workspace:
            shutil.rmtree(workspace_target, ignore_errors=True)
        if committed_raw:
            shutil.rmtree(raw_target, ignore_errors=True)
        if moved_old_raw and backup_raw.exists():
            backup_raw.rename(raw_target)
        if moved_old_workspace and backup_workspace.exists():
            backup_workspace.rename(workspace_target)
        raise
    finally:
        shutil.rmtree(staged_raw, ignore_errors=True)
        shutil.rmtree(staged_workspace, ignore_errors=True)


def _aggregate(records: list[dict[str, Any]], method_key: str, metric_path: tuple[str, ...]) -> dict[str, Any]:
    values: list[float] = []
    for record in records:
        value: Any = record
        for key in metric_path:
            if not isinstance(value, dict):
                value = None
                break
            value = value.get(key)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            values.append(float(value))
    if not values:
        return {"mean": None, "median": None, "std": None, "min": None, "max": None, "count": 0}
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "std": float(np.std(array)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "count": int(array.size),
    }


def _write_summary_csv(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "data_source",
        "case_id",
        "status",
        "upgraded_dice_macro",
        "upgraded_iou_macro",
        "upgraded_lesion_wise_dice_macro",
        "upgraded_hd95_mm_macro",
        "upgraded_runtime_ms",
        "central_slice_upgraded_dice",
        "central_slice_mustaqeem_dice",
        "central_slice_upgraded_iou",
        "central_slice_mustaqeem_iou",
        "central_slice_mustaqeem_hd95_mm",
        "central_slice_mustaqeem_runtime_ms",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            row: dict[str, Any] = {name: "" for name in fieldnames}
            row["data_source"] = record.get("data_source", "REAL_SCAN")
            row["case_id"] = record["case_id"]
            row["status"] = record["status"]
            upgraded = record.get("upgraded_pipeline", {})
            for metric in ("dice", "iou", "lesion_wise_dice", "hd95_mm"):
                row[f"upgraded_{metric}_macro"] = upgraded.get("macro_metrics", {}).get(metric, "")
            row["upgraded_runtime_ms"] = upgraded.get("runtime_ms", "")
            center = record.get("central_slice_comparison", {})
            up = center.get("upgraded_pipeline", {})
            base = center.get("mustaqeem_2012", {}).get("metrics", {})
            for metric in ("dice", "iou"):
                row[f"central_slice_upgraded_{metric}"] = up.get(metric, "")
                row[f"central_slice_mustaqeem_{metric}"] = base.get(metric, "")
            row["central_slice_mustaqeem_hd95_mm"] = base.get("hd95_mm", "")
            row["central_slice_mustaqeem_runtime_ms"] = center.get("mustaqeem_2012", {}).get("runtime_ms", "")
            writer.writerow(row)


def run_brats_batch(
    dataset_root: str | Path,
    *,
    config: dict[str, Any],
    raw_root: str | Path,
    workspace_root: str | Path,
    output_dir: str | Path,
    limit: int = 5,
    case_ids: Sequence[str] | None = None,
    dry_run: bool = False,
    ingest_mode: str = "copy",
    overwrite: bool = False,
    run_preprocess: bool = True,
    run_benchmark: bool = True,
    run_baseline: bool = True,
    data_source: DataSource = "REAL_SCAN",
    resume: bool = False,
) -> dict[str, Any]:
    if data_source not in {"REAL_SCAN", "SYNTHETIC_PHANTOM"}:
        raise ValueError("data_source must be REAL_SCAN or SYNTHETIC_PHANTOM")
    if limit < 0:
        raise ValueError("limit must be zero (all valid cases) or a positive integer")
    run_baseline = bool(
        run_baseline
        and config.get("brats_batch", {}).get("baseline_enabled", True)
        and config.get("baseline", {}).get("mustaqeem_2012", {}).get("enabled", True)
    )
    discovery = discover_brats_cases(dataset_root)
    raw_path = Path(raw_root).resolve()
    workspace_path = Path(workspace_root).resolve()
    available, provenance_skipped = filter_ineligible_provenance(
        list(discovery.valid_cases), workspace_root=workspace_path, raw_root=raw_path
    )
    effective_skipped = [dict(item) for item in discovery.skipped_cases] + provenance_skipped
    requested_ids = set(case_ids or ())
    if requested_ids:
        matched = [case for case in available if case.case_id in requested_ids]
        missing = sorted(requested_ids - {case.case_id for case in matched})
        if missing:
            raise ValueError(f"requested case IDs were not valid/discovered: {missing}")
        available = matched
    selected = available if limit == 0 else available[:limit]
    selected_bytes = sum(case.upload_total_bytes for case in selected)
    estimated_copy_mb = selected_bytes / (1024.0 * 1024.0) if ingest_mode == "copy" else 0.0

    print(f"data_source={data_source}")
    print(f"Dataset root: {discovery.dataset_root}")
    print(f"Candidate case directories examined: {discovery.case_directories_examined}")
    print(f"Valid cases discovered: {len(discovery.valid_cases)}")
    for case in available:
        print(f"VALID {case.case_id}: seg label IDs={list(case.seg_unique_labels)} shape_zyx={case.shape_zyx}")
    for case in effective_skipped:
        print(f"SKIP {case['case_id']}: {case['reason']}")
    print(f"Selected cases: {len(selected)}; estimated copy size: {estimated_copy_mb:.3f} MB")
    print(f"BraTS pre-aligned check: {BRATS_PREALIGNED_CAVEAT}")

    if dry_run:
        return {
            "status": "dry_run",
            "data_source": data_source,
            "cases_discovered": len(discovery.valid_cases),
            "cases_selected": len(selected),
            "cases_skipped": len(effective_skipped),
            "estimated_copy_mb": estimated_copy_mb,
            "valid_cases": [
                {
                    "case_id": case.case_id,
                    "seg_unique_labels": list(case.seg_unique_labels),
                    "shape_zyx": list(case.shape_zyx),
                    "upload_total_bytes": case.upload_total_bytes,
                }
                for case in selected
            ],
            "skipped_cases": effective_skipped,
            "files_written": False,
        }

    report_root = Path(output_dir).resolve()
    report_root.mkdir(parents=True, exist_ok=True)
    checkpoint_path = report_root / ".brats_benchmark_checkpoint.json"
    signature = _benchmark_checkpoint_signature(
        selected,
        config=config,
        run_preprocess=run_preprocess,
        run_benchmark=run_benchmark,
        run_baseline=run_baseline,
        data_source=data_source,
    )
    completed: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    skipped = list(effective_skipped)
    if resume and checkpoint_path.is_file():
        try:
            checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            if checkpoint.get("signature") != signature:
                print("Benchmark checkpoint signature changed; starting a fresh batch.", flush=True)
            else:
                selected_by_id = {case.case_id: case for case in selected}
                for record in checkpoint.get("completed_cases", []):
                    case_id = str(record.get("case_id", ""))
                    case_workspace = workspace_path / case_id
                    artifacts = record.get("artifacts", [])
                    artifacts_exist = all((case_workspace / str(item)).is_file() for item in artifacts)
                    if case_id in selected_by_id and record.get("status") in {"completed", "preprocessed"} and artifacts_exist:
                        completed.append(record)
                print(f"Resuming benchmark: reusing {len(completed)} completed case results.", flush=True)
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            print(f"Benchmark checkpoint unreadable; starting fresh: {type(exc).__name__}: {exc}", flush=True)

    batch_started = time.perf_counter()

    def save_progress(
        case_index: int,
        case_id: str,
        status: str,
        case_elapsed: float | None = None,
    ) -> None:
        elapsed = time.perf_counter() - batch_started
        eta = elapsed / max(case_index, 1) * max(len(selected) - case_index, 0)
        case_time = f" | case={case_elapsed:.1f}s" if case_elapsed is not None else ""
        print(
            f"[{case_index}/{len(selected)}] {case_id} | {status}{case_time} "
            f"| elapsed={elapsed / 60:.1f}m ETA={eta / 60:.1f}m",
            flush=True,
        )
        _atomic_json_write(
            checkpoint_path,
            {
                "schema_version": 1,
                "signature": signature,
                "completed_cases": completed,
                "failed_cases": failed,
                "skipped_cases": skipped,
                "updated_at": datetime.now(UTC).isoformat(),
            },
        )

    completed_ids = {str(record.get("case_id")) for record in completed}
    for case_index, case in enumerate(selected, start=1):
        if case.case_id in completed_ids:
            save_progress(case_index, case.case_id, "checkpoint-reused")
            continue
        _assert_case_id(case.case_id)
        case_started = time.perf_counter()
        case_root = raw_path / case.case_id
        case_workspace = workspace_path / case.case_id
        if (case_root.exists() or case_workspace.exists()) and not overwrite:
            skipped.append({"case_id": case.case_id, "path": str(case.case_directory), "reason": "already_ingested"})
            save_progress(case_index, case.case_id, "skipped-already-ingested", time.perf_counter() - case_started)
            continue
        try:
            _commit_case(
                case,
                raw_path,
                workspace_path,
                overwrite=overwrite,
                ingest_mode=ingest_mode,
                data_source=data_source,
            )
            manifest_path = case_workspace / "input_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not run_preprocess:
                completed.append(
                    {
                        "case_id": case.case_id,
                        "status": "preprocessing_skipped",
                        "data_source": data_source,
                        "reason": "preprocessing was disabled; segmentation and benchmark metrics were not computed",
                        "source_kind": manifest["source_kind"],
                        "is_pseudo_3d": manifest["is_pseudo_3d"],
                        "exclude_from_clinical_benchmarks": manifest["exclude_from_clinical_benchmarks"],
                    }
                )
                save_progress(case_index, case.case_id, "preprocessing-skipped", time.perf_counter() - case_started)
                continue

            started = time.perf_counter()
            normalized, prediction, stage_metadata = _preprocess_and_segment(
                case,
                config,
                run_benchmark=run_benchmark,
                data_source=data_source,
            )
            runtime_ms = (time.perf_counter() - started) * 1000.0
            record: dict[str, Any] = {
                "case_id": case.case_id,
                "status": "preprocessed" if not run_benchmark else "completed",
                "data_source": data_source,
                "source_kind": "real_3d" if data_source == "REAL_SCAN" else "synthetic_fixture",
                "is_pseudo_3d": False,
                "exclude_from_clinical_benchmarks": data_source != "REAL_SCAN",
                "seg_unique_labels": list(case.seg_unique_labels),
                "stage_metadata": stage_metadata,
            }
            if prediction is not None:
                prediction_path = case_workspace / "artifacts" / "brats_batch_upgraded_labels.nii.gz"
                save_volume(prediction_path, prediction)
                benchmark_result = _benchmark_case(
                    case,
                    prediction,
                    normalized,
                    config,
                    data_source=data_source,
                    run_baseline=run_baseline,
                )
                benchmark_result["upgraded_pipeline"]["runtime_ms"] = runtime_ms
                record.update(benchmark_result)
                record["artifacts"] = [str(prediction_path.relative_to(case_workspace)).replace("\\", "/")]
            completed.append(record)
            completed_ids.add(case.case_id)
            print(f"DONE {case.case_id}: status={record['status']} labels={list(case.seg_unique_labels)}")
            del normalized, prediction
            gc.collect()
            save_progress(case_index, case.case_id, "completed", time.perf_counter() - case_started)
        except Exception as exc:
            trace = traceback.format_exc()
            failed.append(
                {
                    "case_id": case.case_id,
                    "path": str(case.case_directory),
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": trace,
                }
            )
            print(f"FAIL {case.case_id}: {type(exc).__name__}: {exc}\\n{trace}", file=sys.stderr)
            gc.collect()
            save_progress(case_index, case.case_id, f"failed-{type(exc).__name__}", time.perf_counter() - case_started)

    successful_benchmarks = [record for record in completed if record.get("status") == "completed"]
    methods = {
        "upgraded_pipeline_3d_macro": {
            metric: _aggregate(
                successful_benchmarks,
                "upgraded_pipeline",
                ("upgraded_pipeline", "macro_metrics", metric),
            )
            for metric in ("dice", "iou", "lesion_wise_dice", "hd95_mm")
        },
        "upgraded_pipeline_central_slice": {
            metric: _aggregate(
                successful_benchmarks,
                "central_slice_comparison",
                ("central_slice_comparison", "upgraded_pipeline", metric),
            )
            for metric in ("dice", "iou", "lesion_wise_dice", "hd95_mm")
        },
        "mustaqeem_2012_central_slice": {
            metric: _aggregate(
                successful_benchmarks,
                "central_slice_comparison",
                ("central_slice_comparison", "mustaqeem_2012", "metrics", metric),
            )
            for metric in ("dice", "iou", "lesion_wise_dice", "hd95_mm")
        },
    }
    report_status = "completed" if not failed and not skipped else "partial" if successful_benchmarks else "insufficient_data"
    report: dict[str, Any] = {
        "schema_version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "status": report_status,
        "data_source": data_source,
        "dataset": "BraTS2020_Training" if data_source == "REAL_SCAN" else "SYNTHETIC_BraTS_FORMATTED_FIXTURE",
        "provenance": {
            "dataset": "BraTS2020_Training" if data_source == "REAL_SCAN" else "SYNTHETIC_BraTS_FORMATTED_FIXTURE",
            "data_source": data_source,
            "cases_discovered": len(discovery.valid_cases),
            "cases_selected": len(selected),
            "cases_completed": len(successful_benchmarks),
            "cases_preprocessed_without_benchmark": sum(item.get("status") == "preprocessed" for item in completed),
            "cases_skipped": len(skipped),
            "cases_failed": len(failed),
            "brats_prealigned": True,
            "pyradiomics_used": False,
            "ibsi_certified": False,
            "mustaqeem_2012_enabled": run_baseline,
            "clinical_validation": False,
            "baseline_scope": "Mustaqeem 2012 is compared on one central axial 2-D slice only; no 3-D adaptation is claimed.",
        },
        "aggregate": methods,
        "case_results": completed,
        "skipped_cases": skipped,
        "failed_cases": failed,
        "warnings": [
            BRATS_PREALIGNED_CAVEAT,
            "Preprocessing uses QC and masked z-score normalization; N4, registration, and skull stripping were skipped.",
            "Mustaqeem 2012 is the existing 2-D baseline and is reported only on a central axial slice.",
            "Metrics are dataset-specific; synthetic tests do not establish real patient accuracy or clinical validity.",
        ],
    }
    report = _json_safe(report)
    report_root.mkdir(parents=True, exist_ok=True)
    summary_path = report_root / "brats_benchmark_summary.json"
    _atomic_json_write(summary_path, report)
    _write_summary_csv(report_root / "brats_benchmark_summary.csv", completed)
    if not failed and len(successful_benchmarks) == len(selected):
        checkpoint_path.unlink(missing_ok=True)
    print(f"Wrote {summary_path}")
    print(f"Summary status: {report_status}; completed={len(successful_benchmarks)} skipped={len(skipped)} failed={len(failed)}")
    return report


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=None, help="0 means all validated cases; default comes from pipeline.yaml")
    parser.add_argument("--case-ids", help="Comma-separated patient folder IDs")
    parser.add_argument("--dry-run", action="store_true", help="Validate and estimate copy size without writing files")
    parser.add_argument("--ingest-mode", choices=("copy", "symlink"), default=None)
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing local case only after a new staging copy validates")
    parser.add_argument("--resume", action="store_true", help="Resume completed cases from a compatible per-case checkpoint")
    parser.add_argument("--no-preprocess", action="store_true", help="Ingest only; do not run QC/normalization or segmentation")
    parser.add_argument("--no-benchmark", action="store_true", help="Run QC/normalization only; no segmentation metrics")
    parser.add_argument("--no-baseline", action="store_true", help="Skip the central-slice Mustaqeem 2012 comparison")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--data-source", choices=("REAL_SCAN", "SYNTHETIC_PHANTOM"), default="REAL_SCAN")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "pipeline.yaml")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    config_path = args.config.resolve()
    config = _load_config(config_path)
    paths = config.get("paths", {})
    limit = args.limit if args.limit is not None else int(config.get("brats_batch", {}).get("default_limit", 5))
    ingest_mode = args.ingest_mode or str(config.get("brats_batch", {}).get("ingest_mode", "copy"))
    raw_root = _resolved_path(paths.get("raw_data", "data/raw"), PROJECT_ROOT)
    workspace_root = _resolved_path(paths.get("workspace", "data/workspace"), PROJECT_ROOT)
    output_dir = args.output_dir or _resolved_path(paths.get("reports", "data/reports"), PROJECT_ROOT)
    case_ids = [item.strip() for item in args.case_ids.split(",") if item.strip()] if args.case_ids else None
    run_benchmark = not args.no_benchmark
    run_baseline = bool(config.get("brats_batch", {}).get("baseline_enabled", True)) and not args.no_baseline
    if args.dry_run:
        run_preprocess = True
    else:
        run_preprocess = not args.no_preprocess
    report = run_brats_batch(
        args.dataset_root,
        config=config,
        raw_root=raw_root,
        workspace_root=workspace_root,
        output_dir=output_dir,
        limit=limit,
        case_ids=case_ids,
        dry_run=args.dry_run,
        ingest_mode=ingest_mode,
        overwrite=args.overwrite,
        resume=args.resume,
        run_preprocess=run_preprocess,
        run_benchmark=run_benchmark,
        run_baseline=run_baseline,
        data_source=args.data_source,
    )
    return 0 if report["status"] in {"dry_run", "completed", "partial", "insufficient_data"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
