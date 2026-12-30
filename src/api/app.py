"""Local FastAPI surface with persisted background jobs and stage results."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
import traceback
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path, PureWindowsPath
from typing import Any, cast
from uuid import uuid4

import numpy as np
import yaml
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from scipy import ndimage
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from PIL import Image
from pydantic import BaseModel, Field, model_validator

from src.clinical.metrics import dice_score, iou_score
from src.clinical.rano_metrics import calculate_rano_delta
from src.core.case_upload import CaseUploadError, IncomingFile, ingest_case, validate_case_id
from src.core.convert_2d_to_3d import convert_case
from src.core.image_2d_pipeline import (
    TWO_D_DISCLAIMER,
    TWO_D_MODE,
    Image2DConfig,
    Invalid2DImage,
    process_2d_upload,
    validate_display_filename,
)
from src.core.io_utils import ImageVolume, load_npz_volume, load_volume, save_npz_volume
from src.core.schemas import ArtifactRef, DataSource, StageResult
from src.core.storage import parameter_hash, sha256_file
from src.core.surface_3d import SurfaceMeshError, mesh_binary_mask
from src.core.tumor_details import compute_tumor_details
from src.pipeline.orchestrator import PipelineOrchestrator
from src.preprocessing.bias_correction import BiasCorrectionConfig, run_bias_correction
from src.preprocessing.normalize import NormalizeConfig, normalize_volume
from src.preprocessing.quality_gate import QualityGateConfig, run_quality_gate
from src.preprocessing.registration import RegistrationConfig, register_to_reference
from src.preprocessing.skull_strip import SkullStripConfig, run_skull_strip
from src.segmentation.label_schema import TUMOR_LABELS
from src.segmentation.watershed_mc import WatershedConfig, run_marker_controlled_watershed

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = Path(os.environ.get("BRAIN_TUMOR_DIP_WORKSPACE", str(PROJECT_ROOT / "data/workspace")))
REPORTS_ROOT = Path(os.environ.get("BRAIN_TUMOR_DIP_REPORTS", str(PROJECT_ROOT / "data/reports")))
TWO_D_UPLOADS_ROOT = Path(
    os.environ.get("BRAIN_TUMOR_DIP_UPLOADS_2D", str(PROJECT_ROOT / "data/uploads_2d"))
)
TWO_D_ARTIFACTS = {
    "original",
    "preprocessed",
    "baseline_mask",
    "upgraded_mask",
    "overlay",
    "relief_preview",
}
app = FastAPI(
    title="BrainPeak Offline API",
    version="0.2.0",
    description="Local-only API; no cloud calls, telemetry, or external medical services.",
)


class PreprocessRequest(BaseModel):
    """Explicit modality mapping; each path is relative to configured data/raw."""

    t1_path: str = Field(min_length=1, description="Path relative to configured data/raw root for T1 volume or DICOM series")
    t1ce_path: str = Field(min_length=1, description="Path relative to configured data/raw root for T1ce volume or DICOM series")
    t2_path: str = Field(min_length=1, description="Path relative to configured data/raw root for T2 volume or DICOM series")
    t2_flair_path: str = Field(min_length=1, description="Path relative to configured data/raw root for T2-FLAIR volume or DICOM series")
    data_source: DataSource = "REAL_SCAN"


class LongitudinalCompareRequest(BaseModel):
    baseline_case_id: str = Field(min_length=1)
    followup_case_id: str = Field(min_length=1)


class PromptRequest(BaseModel):
    bounding_box_zyx: tuple[int, int, int, int, int, int] | None = None
    centroid_zyx: tuple[float, float, float] | None = None
    marker_voxels_zyx: list[tuple[int, int, int]] = Field(default_factory=list)
    fusion_score_artifact: str | None = None
    brain_mask_artifact: str | None = None

    @model_validator(mode="after")
    def validate_seeded_watershed_inputs(self) -> PromptRequest:
        if (self.fusion_score_artifact is None) != (self.brain_mask_artifact is None):
            raise ValueError("fusion_score_artifact and brain_mask_artifact must be provided together")
        if (self.fusion_score_artifact or self.brain_mask_artifact) and not self.marker_voxels_zyx:
            raise ValueError("marker_voxels_zyx must contain at least one seed when watershed inputs are provided")
        return self


def _safe_case_root(case_id: str) -> Path:
    if not case_id or Path(case_id).name != case_id or case_id in {".", ".."}:
        raise HTTPException(status_code=400, detail="invalid case_id")
    root = (WORKSPACE_ROOT / case_id).resolve()
    workspace = WORKSPACE_ROOT.resolve()
    if root == workspace or workspace not in root.parents:
        raise HTTPException(status_code=400, detail="case path escapes the workspace")
    return root


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="artifact not found") from exc
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail="artifact is not valid JSON") from exc


def _write_job(case_root: Path, job_id: str, payload: dict[str, Any]) -> None:
    job_path = case_root / "jobs" / f"{job_id}.json"
    job_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = job_path.with_name(f".{job_path.name}.{uuid4().hex}.tmp")
    try:
        temporary_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_path, job_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _load_pipeline_config() -> dict[str, Any]:
    return yaml.safe_load((PROJECT_ROOT / "configs" / "pipeline.yaml").read_text(encoding="utf-8"))


def _raw_data_root() -> Path:
    config = _load_pipeline_config()
    configured_path = Path(config["paths"]["raw_data"])
    if not configured_path.is_absolute():
        configured_path = PROJECT_ROOT / configured_path
    return Path(os.environ.get("BRAIN_TUMOR_DIP_RAW_DATA", str(configured_path))).resolve()


def _recover_case_manifest(case_root: Path) -> dict[str, Any] | None:
    jobs_root = case_root / "jobs"
    if not jobs_root.is_dir():
        return None
    job_paths = sorted(
        jobs_root.glob("*.json"),
        key=lambda path: (path.stat().st_mtime_ns, str(path)),
        reverse=True,
    )
    input_keys = {
        "t1": "t1_path",
        "t1ce": "t1ce_path",
        "t2": "t2_path",
        "flair": "t2_flair_path",
    }
    for job_path in job_paths:
        try:
            job = json.loads(job_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(job, dict) or job.get("job_type") != "case_preprocessing":
            continue
        inputs = job.get("inputs")
        if not isinstance(inputs, dict):
            continue
        paths = {
            sequence: inputs.get(input_key, "").strip()
            for sequence, input_key in input_keys.items()
            if isinstance(inputs.get(input_key), str) and inputs[input_key].strip()
        }
        if len(paths) != len(input_keys):
            continue
        provenance = job.get("provenance")
        provenance = provenance if isinstance(provenance, dict) else {}
        is_pseudo_3d = provenance.get("is_pseudo_3d")
        source_kind = provenance.get("source_kind") or (
            "pseudo_3d_from_2d" if is_pseudo_3d is True else "unknown"
        )
        warnings = provenance.get("warnings")
        warnings = list(warnings) if isinstance(warnings, list) else []
        warnings.append(
            "Recovered sequence paths from a saved preprocessing job because input_manifest.json is missing. "
            "Verify the paths and provenance before reuse."
        )
        return {
            "case_id": case_root.name,
            "paths": paths,
            "source_kind": source_kind,
            "is_pseudo_3d": is_pseudo_3d,
            "single_channel_replicated": provenance.get("single_channel_replicated"),
            "exclude_from_clinical_benchmarks": provenance.get(
                "exclude_from_clinical_benchmarks", True
            ),
            "warnings": warnings,
            "manifest_recovered": True,
        }
    return None


def _case_manifest(case_id: str) -> dict[str, Any] | None:
    case_root = _safe_case_root(case_id)
    manifest_path = case_root / "input_manifest.json"
    if not manifest_path.is_file():
        return _recover_case_manifest(case_root)
    payload = _read_json(manifest_path)
    if not isinstance(payload, dict):
        raise HTTPException(status_code=500, detail="case input manifest must contain a JSON object")
    return payload


def _manifest_provenance(manifest: dict[str, Any] | None) -> dict[str, Any]:
    if not manifest:
        return {}
    return {
        key: manifest.get(key)
        for key in (
            "source_kind",
            "is_pseudo_3d",
            "single_channel_replicated",
            "exclude_from_clinical_benchmarks",
            "warnings",
        )
        if key in manifest
    }


def _raw_input_path(relative_path: str) -> Path:
    relative_path = relative_path.strip()
    if not relative_path:
        raise ValueError("preprocessing input path must not be empty")
    provided_path = Path(relative_path)
    if provided_path.is_absolute() or PureWindowsPath(relative_path).is_absolute():
        raise ValueError("preprocessing inputs must be relative to the configured data/raw directory")
    root = _raw_data_root()
    candidate = (root / provided_path).resolve()
    if candidate == root or root not in candidate.parents:
        raise ValueError("preprocessing input path escapes the configured data/raw directory")
    if not candidate.exists() or not (candidate.is_file() or candidate.is_dir()):
        raise FileNotFoundError(f"preprocessing input does not exist: {relative_path}")
    return candidate


def _input_sha256(path: Path) -> str:
    if path.is_file():
        return sha256_file(path)
    digest = hashlib.sha256()
    for child in sorted(item for item in path.rglob("*") if item.is_file()):
        digest.update(child.relative_to(path).as_posix().encode("utf-8"))
        digest.update(sha256_file(child).encode("ascii"))
    return digest.hexdigest()


def _case_artifact_path(case_root: Path, relative_path: str) -> Path:
    candidate = (case_root / relative_path).resolve()
    resolved_root = case_root.resolve()
    if resolved_root not in candidate.parents or not candidate.is_file():
        raise ValueError("input artifact must be an existing file inside the case workspace")
    if candidate.suffix.lower() != ".npz":
        raise ValueError("interactive watershed inputs must be .npz volumes")
    return candidate


def _metadata_signature(metadata: Any) -> tuple[Any, ...]:
    return (
        tuple(metadata.shape),
        tuple(metadata.spacing_mm),
        tuple(metadata.origin_mm),
        tuple(metadata.direction),
        metadata.coordinate_system,
    )


def _case_data_source(case_root: Path) -> DataSource:
    for result_path in sorted((case_root / "stages").glob("*/result.json")):
        try:
            value = _read_json(result_path).get("data_source")
        except HTTPException:
            continue
        if value in {"SYNTHETIC_PHANTOM", "REAL_SCAN"}:
            return value
    config = yaml.safe_load((PROJECT_ROOT / "configs" / "pipeline.yaml").read_text(encoding="utf-8"))
    return config["project"]["data_source"]


def _run_prompt_job(case_id: str, job_id: str, prompt: dict[str, Any], data_source: DataSource) -> None:
    case_root = _safe_case_root(case_id)
    job_path = case_root / "jobs" / f"{job_id}.json"
    job = _read_json(job_path)
    job.update({"status": "running", "started_at": datetime.now(UTC).isoformat()})
    _write_job(case_root, job_id, job)
    try:
        orchestrator = PipelineOrchestrator(
            str(WORKSPACE_ROOT),
            case_id,
            data_source=data_source,
        )
        parameters = {"prompt": prompt}

        def persist_prompt() -> StageResult:
            relative_path = f"interactive/prompts/{job_id}.json"
            orchestrator.store.write_json(relative_path, prompt)
            return StageResult(
                stage_name="interactive_prompt",
                status="succeeded",
                data_source=data_source,
                artifacts=[
                    ArtifactRef(
                        name=f"prompt-{job_id}",
                        path=relative_path,
                        kind="interactive_prompt",
                    )
                ],
                metrics={"marker_count": len(prompt.get("marker_voxels_zyx", []))},
                warnings=(
                    ["Prompt geometry is persisted separately before the requested seeded-watershed stage runs."]
                    if prompt.get("fusion_score_artifact") and prompt.get("brain_mask_artifact")
                    else ["No segmentation was executed because no fusion-score and brain-mask artifacts were supplied."]
                ),
            ).complete()

        execution = orchestrator.run_stage("interactive_prompt", parameters, persist_prompt)
        stage_cache_hits = {"interactive_prompt": execution.cache_hit}
        stage_results = [execution.result.model_dump(mode="json")]
        segmentation_artifact = None
        if prompt.get("fusion_score_artifact") and prompt.get("brain_mask_artifact"):
            case_root = _safe_case_root(case_id)
            fusion_path = _case_artifact_path(case_root, prompt["fusion_score_artifact"])
            brain_path = _case_artifact_path(case_root, prompt["brain_mask_artifact"])
            fusion_volume = load_npz_volume(fusion_path)
            brain_volume = load_npz_volume(brain_path)
            if _metadata_signature(fusion_volume.metadata) != _metadata_signature(brain_volume.metadata):
                raise ValueError("fusion score and brain mask shape/spatial metadata must match exactly")
            if not np.isfinite(fusion_volume.array).all():
                raise ValueError("fusion score volume must contain only finite values")
            if not np.isin(brain_volume.array, (0, 1, False, True)).all():
                raise ValueError("brain mask volume must contain only binary 0/1 values")

            config = yaml.safe_load((PROJECT_ROOT / "configs" / "pipeline.yaml").read_text(encoding="utf-8"))
            watershed_config = WatershedConfig.from_mapping(config["segmentation"]["watershed"])
            seeds = tuple(
                cast(tuple[int, int, int], tuple(int(coordinate) for coordinate in seed))
                for seed in prompt["marker_voxels_zyx"]
            )
            watershed_parameters = {
                "fusion_score_sha256": sha256_file(fusion_path),
                "brain_mask_sha256": sha256_file(brain_path),
                "seed_voxels_zyx": seeds,
                "watershed_config": config["segmentation"]["watershed"],
            }
            cache_key = parameter_hash({"data_source": data_source, **watershed_parameters})
            relative_output_path = f"interactive/segmentations/{cache_key}.npz"

            def run_seeded_watershed() -> StageResult:
                watershed = run_marker_controlled_watershed(
                    fusion_volume.array,
                    brain_volume.array.astype(bool),
                    watershed_config,
                    data_source=data_source,
                    seed_voxels=seeds,
                )
                artifact_path = orchestrator.store.artifact_path(relative_output_path)
                save_npz_volume(
                    artifact_path,
                    ImageVolume(array=watershed.labels, metadata=fusion_volume.metadata),
                )
                result = watershed.stage_result.model_copy(
                    update={
                        "stage_name": "interactive_seeded_watershed",
                        "artifacts": [
                            ArtifactRef(
                                name="seeded-watershed-labels",
                                path=relative_output_path,
                                kind="label_volume",
                                metadata={
                                    "shape": list(fusion_volume.metadata.shape),
                                    "spacing_mm": list(fusion_volume.metadata.spacing_mm),
                                    "origin_mm": list(fusion_volume.metadata.origin_mm),
                                    "direction": list(fusion_volume.metadata.direction),
                                    "coordinate_system": fusion_volume.metadata.coordinate_system,
                                },
                            )
                        ],
                    }
                )
                return result

            watershed_execution = orchestrator.run_stage(
                "interactive_seeded_watershed",
                watershed_parameters,
                run_seeded_watershed,
            )
            artifact_path = orchestrator.store.artifact_path(relative_output_path)
            if not artifact_path.is_file():
                raise FileNotFoundError("cached seeded-watershed result references a missing label artifact")
            stage_cache_hits["interactive_seeded_watershed"] = watershed_execution.cache_hit
            stage_results.append(watershed_execution.result.model_dump(mode="json"))
            segmentation_artifact = relative_output_path

        job.update(
            {
                "status": "succeeded",
                "finished_at": datetime.now(UTC).isoformat(),
                "cache_hit": all(stage_cache_hits.values()),
                "stage_cache_hits": stage_cache_hits,
                "stage_result": stage_results[-1],
                "stage_results": stage_results,
                "segmentation_artifact": segmentation_artifact,
                "upstream_stage_disposition": {
                    "bias_correction": "not_run_for_interactive_seed_edit",
                    "registration": "not_run_for_interactive_seed_edit",
                },
                "error": None,
                "traceback": None,
            }
        )
    except Exception as exc:
        job.update(
            {
                "status": "failed",
                "finished_at": datetime.now(UTC).isoformat(),
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        )
    _write_job(case_root, job_id, job)


def _quality_gate_rejection_details(
    quality_results: dict[str, Any],
    config: QualityGateConfig,
) -> str:
    details = []
    for sequence, result in quality_results.items():
        if result.passed:
            continue
        failed_checks = [name for name, passed in result.checks.items() if not passed]
        metrics = result.stage_result.metrics
        details.append(
            f"{sequence} failed checks [{', '.join(failed_checks)}]: "
            f"SNR={metrics['snr_db']:.3g} dB (minimum {config.min_snr_db:.3g}); "
            f"Laplacian variance={metrics['laplacian_variance']:.3g} "
            f"(maximum {config.max_laplacian_variance:.3g}); "
            f"clipped fraction={metrics['clipped_voxel_fraction']:.3g} "
            f"(maximum {config.max_clipped_voxel_fraction:.3g})"
        )
    return '; '.join(details)


def _run_preprocess_job(
    case_id: str,
    job_id: str,
    request_payload: dict[str, Any],
) -> None:
    case_root = _safe_case_root(case_id)
    job = _read_json(case_root / "jobs" / f"{job_id}.json")
    data_source: DataSource = request_payload["data_source"]
    job.update({"status": "running", "started_at": datetime.now(UTC).isoformat()})
    _write_job(case_root, job_id, job)
    provenance: dict[str, Any] = {}
    try:
        manifest = _case_manifest(case_id)
        supplied_provenance = request_payload.get("provenance")
        provenance = supplied_provenance if isinstance(supplied_provenance, dict) else _manifest_provenance(manifest)
        if provenance.get("is_pseudo_3d") is True:
            data_source = "SYNTHETIC_PHANTOM"
        job.update({"data_source": data_source, "provenance": provenance})
        config = _load_pipeline_config()
        sequence_paths = {
            "t1": _raw_input_path(request_payload["t1_path"]),
            "t1ce": _raw_input_path(request_payload["t1ce_path"]),
            "t2": _raw_input_path(request_payload["t2_path"]),
            "t2_flair": _raw_input_path(request_payload["t2_flair_path"]),
        }
        input_hashes = {
            sequence: _input_sha256(path)
            for sequence, path in sequence_paths.items()
        }
        quality_parameters = config["quality_gate"]
        preprocessing_parameters = dict(config["preprocessing"])
        if provenance.get("source_kind") in {"pseudo_3d_from_2d", "converted_2d_stack"}:
            reference_spacing = load_volume(sequence_paths["t2_flair"]).metadata.spacing_mm
            preprocessing_parameters["normalize"] = {
                **preprocessing_parameters["normalize"],
                "target_spacing_mm": list(reference_spacing),
            }
        parameters = {
            "provenance": provenance,
            "inputs": {
                sequence: {
                    "path": request_payload[f"{sequence}_path"],
                    "sha256": input_hashes[sequence],
                }
                for sequence in sequence_paths
            },
            "quality_gate": quality_parameters,
            "preprocessing": preprocessing_parameters,
        }
        orchestrator = PipelineOrchestrator(str(WORKSPACE_ROOT), case_id, data_source=data_source)
        output_id = parameter_hash({"data_source": data_source, **parameters})
        output_directory = f"preprocessing/{output_id}"

        def execute_preprocessing() -> StageResult:
            volumes = {}
            for sequence, path in sequence_paths.items():
                volume = load_volume(path)
                volume.metadata = volume.metadata.model_copy(
                    update={
                        "sequence": sequence,
                        "source_path": request_payload[f"{sequence}_path"],
                    }
                )
                if volume.metadata.coordinate_system.upper() != "LPS":
                    raise ValueError(f"{sequence} input did not normalize into LPS coordinates")
                volumes[sequence] = volume

            quality_config = QualityGateConfig.from_mapping(quality_parameters)
            quality_results = {
                sequence: run_quality_gate(
                    volume,
                    quality_config,
                    data_source=data_source,
                    expected_sequences=(sequence,),
                )
                for sequence, volume in volumes.items()
            }
            rejected = [sequence for sequence, result in quality_results.items() if not result.passed]
            if rejected:
                details = _quality_gate_rejection_details(quality_results, quality_config)
                raise ValueError(f"quality gate rejected input sequences: {details}")

            bias_config = BiasCorrectionConfig.from_mapping(preprocessing_parameters["bias_correction"])
            bias_results = {
                sequence: run_bias_correction(volume, bias_config, data_source=data_source)
                for sequence, volume in volumes.items()
            }
            reference_volume = bias_results["t2_flair"].corrected_volume
            registration_config = RegistrationConfig.from_mapping(preprocessing_parameters["registration"])
            registration_results = {
                sequence: register_to_reference(
                    reference_volume,
                    bias_results[sequence].corrected_volume,
                    registration_config,
                    data_source=data_source,
                )
                for sequence in ("t1", "t1ce", "t2")
            }
            registered_volumes = {
                **{
                    sequence: result.registered_volume
                    for sequence, result in registration_results.items()
                },
                "t2_flair": reference_volume,
            }
            skull_config = SkullStripConfig.from_mapping(preprocessing_parameters["skull_strip"])
            skull_result = run_skull_strip(
                reference_volume,
                skull_config,
                data_source=data_source,
            )
            normalize_config = NormalizeConfig.from_mapping(preprocessing_parameters["normalize"])
            normalize_results = {
                sequence: normalize_volume(
                    volume,
                    skull_result.brain_mask,
                    normalize_config,
                    data_source=data_source,
                )
                for sequence, volume in registered_volumes.items()
            }

            artifacts: list[ArtifactRef] = []
            output_volumes = {
                f"{sequence}_normalized": result.normalized_volume
                for sequence, result in normalize_results.items()
            }
            normalized_flair = normalize_results["t2_flair"].normalized_volume
            output_volumes["brain_mask"] = ImageVolume(
                normalize_results["t2_flair"].resampled_brain_mask.astype(np.uint8),
                normalized_flair.metadata,
            )
            for name, output_volume in output_volumes.items():
                relative_path = f"{output_directory}/{name}.npz"
                output_path = orchestrator.store.artifact_path(relative_path)
                save_npz_volume(output_path, output_volume)
                artifacts.append(
                    ArtifactRef(
                        name=name,
                        path=relative_path,
                        kind="brain_mask" if name == "brain_mask" else "normalized_volume",
                        sha256=sha256_file(output_path),
                        metadata={
                            "shape": list(output_volume.metadata.shape),
                            "spacing_mm": list(output_volume.metadata.spacing_mm),
                            "origin_mm": list(output_volume.metadata.origin_mm),
                            "direction": list(output_volume.metadata.direction),
                            "coordinate_system": output_volume.metadata.coordinate_system,
                            "sequence": output_volume.metadata.sequence,
                            "provenance": provenance,
                        },
                    )
                )
            stage_results = [
                *(result.stage_result for result in quality_results.values()),
                *(result.stage_result for result in bias_results.values()),
                *(result.stage_result for result in registration_results.values()),
                skull_result.stage_result,
                *(result.stage_result for result in normalize_results.values()),
            ]
            fallback_stages = [result for result in stage_results if result.fallback_used]
            fallback_reasons = [
                f"{result.stage_name}: {result.fallback_reason}"
                for result in fallback_stages
                if result.fallback_reason
            ]
            warnings = [
                f"{result.stage_name}: {warning}"
                for result in stage_results
                for warning in result.warnings
            ]
            return StageResult(
                stage_name="preprocess",
                status="succeeded",
                data_source=data_source,
                fallback_used=bool(fallback_stages),
                fallback_reason="; ".join(fallback_reasons) if fallback_reasons else None,
                artifacts=artifacts,
                metrics={
                    "input_sequence_count": len(volumes),
                    "quality_gate_passed_count": len(quality_results),
                    "n4_sequence_count": sum(
                        result.stage_result.metrics.get("method_used") == "SimpleITK N4"
                        for result in bias_results.values()
                    ),
                    "registered_sequence_count": len(registration_results),
                    "simpleitk_registration_count": sum(
                        str(result.stage_result.metrics.get("method_used", "")).startswith("SimpleITK")
                        for result in registration_results.values()
                    ),
                    "fallback_stage_count": len(fallback_stages),
                    "source_kind": provenance.get("source_kind"),
                    "is_pseudo_3d": provenance.get("is_pseudo_3d"),
                    "single_channel_replicated": provenance.get("single_channel_replicated"),
                    "exclude_from_clinical_benchmarks": provenance.get("exclude_from_clinical_benchmarks"),
                },
                warnings=[
                    *warnings,
                    *(
                        [str(item) for item in provenance.get("warnings", [])]
                        if isinstance(provenance.get("warnings"), list)
                        else []
                    ),
                ],
            ).complete()

        execution = orchestrator.run_stage("preprocess", parameters, execute_preprocessing)
        missing_outputs = [
            artifact.path
            for artifact in execution.result.artifacts
            if not orchestrator.store.artifact_path(artifact.path).is_file()
        ]
        if missing_outputs:
            raise FileNotFoundError(f"cached preprocess artifacts are missing: {missing_outputs}")
        job.update(
            {
                "status": "succeeded",
                "finished_at": datetime.now(UTC).isoformat(),
                "cache_hit": execution.cache_hit,
                "stage_result": execution.result.model_dump(mode="json"),
                "provenance": provenance,
                "artifacts": [artifact.model_dump(mode="json") for artifact in execution.result.artifacts],
                "error": None,
                "traceback": None,
            }
        )
    except Exception as exc:
        job.update(
            {
                "status": "failed",
                "finished_at": datetime.now(UTC).isoformat(),
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        )
    _write_job(case_root, job_id, job)


@app.get("/api/health")
def health() -> dict[str, object]:
    return {"status": "ok", "offline_only": True, "workspace": str(WORKSPACE_ROOT)}


@app.get("/api/labels")
def labels() -> dict[str, object]:
    return {"labels": TUMOR_LABELS}


@app.get("/api/config")
def pipeline_config() -> dict[str, object]:
    config = _load_pipeline_config()
    return {
        "data_source": config["project"]["data_source"],
        "offline_only": config["project"]["offline_only"],
        "label_ids": config["segmentation"]["labels"],
        "image_2d": {
            "max_upload_size_mb": config["image_2d"]["max_upload_size_mb"],
            "max_input_pixels": config["image_2d"]["max_input_pixels"],
            "max_working_side_px": config["image_2d"]["max_working_side_px"],
        },
        "upload_3d": config["upload_3d"],
        "convert_2d_to_3d": config["convert_2d_to_3d"],
    }


@app.post("/api/cases/upload", status_code=201)
async def upload_case(
    background_tasks: BackgroundTasks,
    case_id: str = Form(...),
    scan_format: str = Form(...),
    segmentation_schema: str = Form("generic"),
    auto_preprocess: bool = Form(False),
    t1: UploadFile | None = File(None),
    t1ce: UploadFile | None = File(None),
    t2: UploadFile | None = File(None),
    flair: UploadFile | None = File(None),
    seg: UploadFile | None = File(None),
    t1_files: list[UploadFile] | None = File(None),
    t1ce_files: list[UploadFile] | None = File(None),
    t2_files: list[UploadFile] | None = File(None),
    flair_files: list[UploadFile] | None = File(None),
) -> dict[str, Any]:
    scalar_uploads = {"t1": t1, "t1ce": t1ce, "t2": t2, "flair": flair, "seg": seg}
    series_uploads = {
        "t1": t1_files or [],
        "t1ce": t1ce_files or [],
        "t2": t2_files or [],
        "flair": flair_files or [],
    }
    all_uploads = [item for item in scalar_uploads.values() if item is not None]
    all_uploads.extend(item for group in series_uploads.values() for item in group)
    try:
        normalized_format = scan_format.strip().lower()
        if normalized_format not in {"nifti", "nrrd", "dicom"}:
            raise HTTPException(status_code=400, detail="scan_format must be one of: nifti, nrrd, dicom")
        if normalized_format == "dicom":
            if any(item is not None for item in scalar_uploads.values()):
                raise HTTPException(status_code=400, detail="DICOM inputs must be submitted with modality *_files fields")
            files_by_slot = {
                key: [IncomingFile(item.filename, item.file) for item in group]
                for key, group in series_uploads.items()
            }
        else:
            if any(series_uploads.values()):
                raise HTTPException(status_code=400, detail=f"{normalized_format.upper()} inputs use one file per modality, not *_files fields")
            files_by_slot = {
                key: [IncomingFile(item.filename, item.file)]
                for key, item in scalar_uploads.items()
                if item is not None
            }
        config = _load_pipeline_config()
        manifest = await run_in_threadpool(
            ingest_case,
            case_id,
            normalized_format,
            files_by_slot,
            raw_root=_raw_data_root(),
            workspace_root=WORKSPACE_ROOT,
            limits=config["upload_3d"],
            segmentation_schema=segmentation_schema,
        )
    except CaseUploadError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    finally:
        for item in all_uploads:
            await item.close()

    preprocessing_job = None
    if auto_preprocess:
        data_source: DataSource = "SYNTHETIC_PHANTOM" if manifest["is_pseudo_3d"] else "REAL_SCAN"
        preprocessing_job = _enqueue_preprocessing_job(
            case_id,
            {key: manifest["paths"][key] for key in ("t1", "t1ce", "t2", "flair")},
            data_source=data_source,
            background_tasks=background_tasks,
            provenance=_manifest_provenance(manifest),
        )

    benchmark_command_template = None
    if normalized_format == "nifti" and manifest.get("seg_path") and manifest.get("seg_unique_labels"):
        labels = [int(label) for label in manifest["seg_unique_labels"]]
        label_arguments = " ".join(f"--label-id {label}" for label in labels)
        prediction_arguments = " ".join(f"--prediction-label-id {label}" for label in labels) if len(labels) > 1 else ""
        reference_path = f"data/raw/{manifest['seg_path']}"
        benchmark_command_template = (
            ".venv/bin/python scripts/run_benchmark.py --prediction /path/to/prediction.nii.gz "
            f"--reference {reference_path} {label_arguments} {prediction_arguments} "
            f"--data-source REAL_SCAN --output data/reports/benchmarks/{case_id}_metrics.json"
        ).replace("  ", " ").strip()

    return {
        "case_id": case_id,
        "format": normalized_format,
        "source_kind": manifest["source_kind"],
        "is_pseudo_3d": manifest["is_pseudo_3d"],
        "exclude_from_clinical_benchmarks": manifest["exclude_from_clinical_benchmarks"],
        "seg_unique_labels": manifest["seg_unique_labels"],
        "manifest": manifest,
        "auto_preprocess_job": preprocessing_job,
        "benchmark_command_template": benchmark_command_template,
    }


@app.post("/api/cases/convert-2d-to-3d", status_code=201)
async def convert_case_upload(
    background_tasks: BackgroundTasks,
    case_id: str = Form(...),
    conversion_mode: str = Form(...),
    spacing_x_mm: float | None = Form(None),
    spacing_y_mm: float | None = Form(None),
    spacing_z_mm: float | None = Form(None),
    depth_slices: int | None = Form(None),
    extrusion_mode: str | None = Form(None),
    depth_mode: str = Form("manual"),
    auto_preprocess: bool = Form(False),
    image: UploadFile | None = File(None),
    slices: list[UploadFile] | None = File(None),
    t1: UploadFile | None = File(None),
    t1ce: UploadFile | None = File(None),
    t2: UploadFile | None = File(None),
    flair: UploadFile | None = File(None),
) -> dict[str, Any]:
    modality_uploads = {"t1": t1, "t1ce": t1ce, "t2": t2, "flair": flair}
    slice_uploads = slices or []
    all_uploads = [item for item in [image, *modality_uploads.values(), *slice_uploads] if item is not None]
    try:
        pipeline_config = _load_pipeline_config()
        manifest = await run_in_threadpool(
            convert_case,
            case_id,
            conversion_mode,
            image=IncomingFile(image.filename, image.file) if image is not None else None,
            slices=[IncomingFile(item.filename, item.file) for item in slice_uploads],
            modality_images={
                key: IncomingFile(item.filename, item.file) if item is not None else None
                for key, item in modality_uploads.items()
            },
            spacing_x_mm=spacing_x_mm,
            spacing_y_mm=spacing_y_mm,
            spacing_z_mm=spacing_z_mm,
            depth_slices=depth_slices,
            extrusion_mode=extrusion_mode,
            depth_mode=depth_mode,
            raw_root=_raw_data_root(),
            workspace_root=WORKSPACE_ROOT,
            config=pipeline_config["convert_2d_to_3d"],
            max_case_total_mb=int(pipeline_config["convert_2d_to_3d"]["max_case_total_mb"]),
        )
    except CaseUploadError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    finally:
        for item in all_uploads:
            await item.close()

    preprocessing_job = None
    if auto_preprocess:
        data_source: DataSource = "SYNTHETIC_PHANTOM" if manifest["is_pseudo_3d"] else "REAL_SCAN"
        preprocessing_job = _enqueue_preprocessing_job(
            case_id,
            {key: manifest["paths"][key] for key in ("t1", "t1ce", "t2", "flair")},
            data_source=data_source,
            background_tasks=background_tasks,
            provenance=_manifest_provenance(manifest),
        )
    return {
        "case_id": case_id,
        "format": manifest["format"],
        "source_kind": manifest["source_kind"],
        "is_pseudo_3d": manifest["is_pseudo_3d"],
        "exclude_from_clinical_benchmarks": manifest["exclude_from_clinical_benchmarks"],
        "manifest": manifest,
        "auto_preprocess_job": preprocessing_job,
    }


@app.get("/api/cases")
def cases() -> dict[str, object]:
    if not WORKSPACE_ROOT.is_dir():
        return {"cases": []}
    records: list[str | dict[str, Any]] = []
    for case_directory in sorted(path for path in WORKSPACE_ROOT.iterdir() if path.is_dir()):
        try:
            validate_case_id(case_directory.name)
        except CaseUploadError:
            # Ignore interrupted upload staging directories and any other
            # non-case entries; they are not addressable through case routes.
            continue
        manifest_path = case_directory / "input_manifest.json"
        if not manifest_path.is_file():
            manifest = _recover_case_manifest(case_directory)
            if manifest is None:
                records.append(case_directory.name)
                continue
        else:
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                records.append({"case_id": case_directory.name, "manifest_error": "input_manifest.json is unreadable"})
                continue
        records.append(
            {
                "case_id": case_directory.name,
                "viewer_ready": (case_directory / "preprocessing").is_dir()
                and _latest_brain_mask(case_directory) is not None
                and _latest_view_volume(case_directory, (
                    "preprocessing/*/t2_flair_normalized.npz", "preprocessing/*/t2_flair_normalized.nii",
                    "preprocessing/*/t2_flair_normalized.nii.gz", "preprocessing/*/flair_normalized.npz",
                )) is not None,
                "has_context_mask": (case_directory / "artifacts/t2_context_labels.npz").is_file(),
                "source_kind": manifest.get("source_kind"),
                "is_pseudo_3d": manifest.get("is_pseudo_3d"),
                "format": manifest.get("format"),
                "exclude_from_clinical_benchmarks": manifest.get("exclude_from_clinical_benchmarks"),
                "single_channel_replicated": manifest.get("single_channel_replicated"),
                "volume_shape_zyx": manifest.get("volume_shape_zyx"),
                "spacing_mm_zyx": manifest.get("spacing_mm_zyx"),
                "warnings": manifest.get("warnings", []),
            }
        )
    return {"cases": records}


@app.get("/api/cases/{case_id}/manifest")
def case_manifest(case_id: str) -> dict[str, object]:
    try:
        validate_case_id(case_id)
    except CaseUploadError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    manifest = _case_manifest(case_id)
    if manifest is None:
        raise HTTPException(status_code=404, detail="case input manifest not found")
    return {"case_id": case_id, "manifest": manifest}


def _viewer_case_root(case_id: str) -> Path:
    try:
        validate_case_id(case_id)
    except CaseUploadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    case_root = _safe_case_root(case_id)
    if not case_root.is_dir():
        raise HTTPException(status_code=404, detail="case not found")
    return case_root


def _safe_workspace_volumes(case_root: Path, patterns: tuple[str, ...]) -> list[Path]:
    resolved_root = case_root.resolve()
    candidates: set[Path] = set()
    for pattern in patterns:
        for candidate in case_root.glob(pattern):
            try:
                resolved = candidate.resolve(strict=True)
            except OSError:
                continue
            if resolved_root in resolved.parents and resolved.is_file():
                candidates.add(resolved)
    return sorted(candidates, key=lambda item: (item.stat().st_mtime_ns, str(item)), reverse=True)


def _latest_view_volume(case_root: Path, patterns: tuple[str, ...]) -> Path | None:
    candidates = _safe_workspace_volumes(case_root, patterns)
    return candidates[0] if candidates else None


def _latest_brain_mask(case_root: Path) -> Path | None:
    return _latest_view_volume(
        case_root,
        (
            "preprocessing/*/brain_mask.npz",
            "preprocessing/*/brain_mask.nii",
            "preprocessing/*/brain_mask.nii.gz",
            "preprocessing/*/brain_mask.nrrd",
        ),
    )


def _latest_tumor_labels(case_root: Path) -> Path | None:
    return _latest_view_volume(
        case_root,
        (
            "interactive/segmentations/*.npz",
            "artifacts/brats_batch_upgraded_labels.nii.gz",
            "artifacts/brats_batch_upgraded_labels.nii",
            "segmentations/*.npz",
        ),
    )


def _read_view_volume(path: Path, description: str) -> ImageVolume:
    try:
        return load_npz_volume(path) if path.suffix.lower() == ".npz" else load_volume(path)
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Could not read {description} volume {path.name}: {type(exc).__name__}: {exc}",
        ) from exc


def _assert_view_geometry(reference: ImageVolume, candidate: ImageVolume, description: str) -> None:
    if _metadata_signature(reference.metadata) != _metadata_signature(candidate.metadata):
        raise HTTPException(status_code=422, detail=f"{description} shape or physical metadata does not match the preprocessed brain mask")


def _assert_pseudo_visualization_geometry(reference: ImageVolume, candidate: ImageVolume) -> None:
    reference_metadata = reference.metadata
    candidate_metadata = candidate.metadata
    matches = (
        tuple(reference_metadata.shape) == tuple(candidate_metadata.shape)
        and reference_metadata.coordinate_system == candidate_metadata.coordinate_system
        and np.allclose(reference_metadata.spacing_mm, candidate_metadata.spacing_mm, rtol=0.0, atol=1e-5)
        and np.allclose(reference_metadata.origin_mm, candidate_metadata.origin_mm, rtol=0.0, atol=1e-5)
        and np.allclose(reference_metadata.direction, candidate_metadata.direction, rtol=0.0, atol=1e-6)
    )
    if not matches:
        raise HTTPException(
            status_code=422,
            detail="pseudo-3D bright-region visualization shape or physical metadata does not match the preprocessed brain mask",
        )


def _read_bright_preview(case_root: Path, manifest: dict[str, Any], brain_volume: ImageVolume) -> ImageVolume | None:
    preview = manifest.get("pseudo3d_visualization") if isinstance(manifest, dict) else None
    preview_path = case_root / "pseudo3d" / "bright_region_preview.npz"
    preview_is_allowed = (
        isinstance(preview, dict)
        and preview.get("available") is True
        and preview.get("method") == "compact_local_ellipsoid_visualization_only"
        and preview.get("artifact") == "pseudo3d/bright_region_preview.npz"
        and preview_path.is_file()
    )
    if preview_is_allowed:
        preview_volume = _read_view_volume(preview_path, "pseudo-3D bright-region visualization")
        _assert_pseudo_visualization_geometry(brain_volume, preview_volume)
        if not np.isin(preview_volume.array, (0, 1, False, True)).all():
            raise HTTPException(status_code=422, detail="pseudo-3D bright-region visualization must contain only binary 0/1 values")
        return preview_volume
    return None


def _smooth_pseudo_mesh_grid(
    mask: np.ndarray,
    spacing_zyx: tuple[float, float, float] | list[float],
    center_zyx: tuple[float, float, float],
    *,
    max_side: int = 144,
) -> tuple[np.ndarray, tuple[float, float, float], tuple[float, float, float]]:
    """Resample a pseudo-3D mask to a smooth, near-isotropic preview grid."""

    source = np.asarray(mask, dtype=np.float32)
    shape = np.asarray(source.shape, dtype=np.int64)
    spacing = np.asarray(spacing_zyx, dtype=np.float64)
    if source.ndim != 3 or spacing.shape != (3,) or np.any(shape < 2):
        raise HTTPException(status_code=422, detail="pseudo-3D mesh requires a valid 3-D mask and spacing")
    if not np.isfinite(spacing).all() or np.any(spacing <= 0.0):
        raise HTTPException(status_code=422, detail="pseudo-3D mesh spacing must be finite and positive")

    physical_extent = (shape - 1) * spacing
    target_spacing = max(float(np.max(spacing[1:])), float(np.max(physical_extent)) / (max_side - 1))
    target_shape = np.maximum(2, np.rint(physical_extent / target_spacing).astype(np.int64) + 1)
    scale = (target_shape - 1) / (shape - 1)
    output_spacing = physical_extent / (target_shape - 1)
    resampled = ndimage.affine_transform(
        source,
        matrix=np.diag(1.0 / scale),
        offset=np.zeros(3, dtype=np.float64),
        output_shape=tuple(int(value) for value in target_shape),
        order=1,
        mode="nearest",
        prefilter=False,
    )
    smoothed = ndimage.gaussian_filter(resampled, sigma=1.15, mode="nearest") >= 0.5
    smooth_center = np.asarray(center_zyx, dtype=np.float64) * scale
    return (
        smoothed,
        tuple(float(value) for value in output_spacing),
        tuple(float(value) for value in smooth_center),
    )


def _binary_mask_center(mask: np.ndarray) -> tuple[float, float, float] | None:
    if mask.ndim != 3 or not np.any(mask):
        return None
    center: list[float] = []
    for axis in range(3):
        projection_axes = tuple(index for index in range(3) if index != axis)
        occupied = np.flatnonzero(np.any(mask, axis=projection_axes))
        center.append((float(occupied[0]) + float(occupied[-1])) / 2.0)
    return center[0], center[1], center[2]


def _ellipsoidal_pseudo_surface_mask(
    shape: tuple[int, int, int],
    manifest: dict[str, Any] | None,
) -> np.ndarray | None:
    if not manifest or manifest.get("source_kind") != "pseudo_3d_from_2d":
        return None
    if manifest.get("extrusion_mode") != "ellipsoidal_prior":
        return None
    centroid = manifest.get("foreground_centroid_px")
    radii = manifest.get("foreground_radii_px")
    source_shape = manifest.get("volume_shape_zyx")
    if not isinstance(centroid, dict) or not isinstance(radii, dict):
        return None
    try:
        center_x = float(centroid["x"])
        center_y = float(centroid["y"])
        radius_x = float(radii["x"])
        radius_y = float(radii["y"])
        if isinstance(source_shape, (list, tuple)) and len(source_shape) == 3:
            source_height, source_width = float(source_shape[1]), float(source_shape[2])
            if source_height > 0 and source_width > 0:
                center_y *= shape[1] / source_height
                radius_y *= shape[1] / source_height
                center_x *= shape[2] / source_width
                radius_x *= shape[2] / source_width
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    geometry = np.asarray([center_x, center_y, radius_x, radius_y], dtype=np.float64)
    if not np.isfinite(geometry).all() or radius_x <= 0.0 or radius_y <= 0.0:
        return None

    depth, height, width = shape
    center_z = (depth - 1) / 2.0
    half_depth = center_z + 0.5
    y, x = np.ogrid[:height, :width]
    mask = np.zeros(shape, dtype=bool)
    for z_index in range(depth):
        scale = float(np.sqrt(max(0.0, 1.0 - ((z_index - center_z) / half_depth) ** 2)))
        if scale < 0.05:
            continue
        scaled_radius_y = radius_y * scale
        scaled_radius_x = radius_x * scale
        mask[z_index] = (
            ((y - center_y) / scaled_radius_y) ** 2
            + ((x - center_x) / scaled_radius_x) ** 2
        ) <= 1.0
    return mask if np.any(mask) else None


def _integer_label_ids(array: np.ndarray, description: str) -> list[int]:
    values = np.asarray(array)
    if not np.isfinite(values).all():
        raise HTTPException(status_code=422, detail=f"{description} contains non-finite label values")
    rounded = np.rint(values)
    if not np.allclose(values, rounded, rtol=0.0, atol=1e-6):
        raise HTTPException(status_code=422, detail=f"{description} must contain integer label IDs")
    return sorted(int(value) for value in np.unique(rounded) if int(value) != 0)


def _manifest_seg_path(case_id: str, manifest: dict[str, Any] | None) -> Path | None:
    if not manifest:
        return None
    relative: Any = manifest.get("seg_path")
    for key in ("paths", "relative_paths"):
        paths = manifest.get(key)
        if relative is None and isinstance(paths, dict):
            relative = paths.get("seg")
    if not isinstance(relative, str) or not relative.strip():
        return None
    relative_path = Path(relative)
    if relative_path.is_absolute() or PureWindowsPath(relative).is_absolute():
        raise HTTPException(status_code=400, detail="manifest segmentation path must be relative to data/raw")
    raw_root = _raw_data_root().resolve()
    candidate = (raw_root / relative_path).resolve()
    if candidate == raw_root or raw_root not in candidate.parents:
        raise HTTPException(status_code=400, detail="manifest segmentation path escapes data/raw")
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="manifest segmentation volume is missing from data/raw")
    return candidate


def _viewer_mask(case_id: str, root: Path, manifest: dict[str, Any] | None,
                 brain: ImageVolume, selection: str) -> tuple[str, ImageVolume | None]:
    """Resolve one whole-volume mask for slices, relief, mesh and measurements."""
    if selection not in {"auto", "reference", "saved", "preview", "context"}:
        raise HTTPException(status_code=400, detail="Invalid viewer mask selection")
    info = manifest or {}
    if info.get("is_pseudo_3d") or info.get("source_kind") == "pseudo_3d_from_2d":
        if selection not in {"auto", "preview"}:
            return "none", None
        if (info.get("is_pseudo_3d") is True and info.get("source_kind") == "pseudo_3d_from_2d"
                and info.get("exclude_from_clinical_benchmarks") is True
                and info.get("extrusion_mode") in {None, "ellipsoidal_prior", "template_brain", "gaussian_taper", "constant_slab"}):
            preview = _read_bright_preview(root, info, brain)
            if preview is not None:
                return "preview", preview
        return "none", None
    if selection == "preview":
        return "none", None
    path = None
    source = "ground_truth"
    if selection in {"auto", "reference"}:
        try:
            path = _manifest_seg_path(case_id, info)
        except HTTPException as exc:
            if exc.status_code != 404:
                raise
    if path is None and selection != "reference":
        source = "prediction"
        path = (_latest_view_volume(root, ("artifacts/t2_context_labels.npz",))
                if selection == "context" else _latest_tumor_labels(root))
    if path is None:
        return "none", None
    volume = _read_view_volume(path, source)
    _assert_view_geometry(brain, volume, source)
    if any(label < 0 for label in _integer_label_ids(volume.array, source)):
        raise HTTPException(status_code=422, detail="Negative region label")
    return source, volume


def _brats_reference(info: dict[str, Any]) -> bool:
    return (info.get("segmentation_schema") == "brats_2020"
            or str(info.get("dataset", "")).lower().startswith("brats"))


def _viewer_regions(source: str, volume: ImageVolume, manifest: dict[str, Any] | None) -> tuple[list[dict[str, Any]], str]:
    """Keep region identities, colors and measurements identical across the viewer."""
    values = volume.array
    ids, counts = np.unique(values, return_counts=True)
    sizes = {int(k): int(n) for k, n in zip(ids, counts) if k > 0}
    info = manifest or {}
    brats = _brats_reference(info)
    binary = (source == "preview" or values.dtype == np.bool_
              or str(volume.metadata.sequence or "").lower() in {"binary", "tumor", "tumor_mask"}
              or (set(sizes) == {1} and not brats))
    enhancing = ("Enhancing tumor", TUMOR_LABELS[3]["color"], 0.94)
    core = ("Non-enhancing / necrotic core", TUMOR_LABELS[2]["color"], 0.82)
    edema = ("Edema", TUMOR_LABELS[1]["color"], 0.36)
    palette = {}
    if not binary and source == "ground_truth" and brats:
        palette = {1: core, 2: edema, 4: enhancing}
    elif not binary and source == "prediction" and set(sizes) <= {1, 2, 3}:
        palette = {1: edema, 2: core, 3: enhancing}
    total = sum(sizes.values())
    measured = info.get("source_kind") == "real_3d" and source != "preview"
    regions = []
    for k, n in sizes.items():
        fallback = "Bright region" if source == "preview" else "Whole mask" if binary else f"Label {k}"
        name, color, opacity = palette.get(k, (fallback, "#fb7185" if binary else f"#{(0xb478ed + k * 0x325749) % 0xffffff:06x}", 0.85))
        regions.append({
            "label_id": k, "name": name, "color": color, "opacity": opacity,
            "voxel_count": n, "share_pct": 100 * n / total,
            "volume_cm3": float(n * np.prod(volume.metadata.spacing_mm) / 1000) if measured else None,
        })
    regions.sort(key=lambda item: -item["opacity"])
    # Include label assignments, not just the union of all positive voxels.
    version = hashlib.sha256(np.ascontiguousarray(values)).hexdigest()
    return regions, source + "-" + version


def _safe_surface_mesh(mask: np.ndarray, **options: Any) -> dict[str, Any]:
    try:
        return mesh_binary_mask(mask, **options)
    except SurfaceMeshError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _mesh_label_entries(
    volume: ImageVolume,
    *,
    role: str,
    center_zyx: tuple[float, float, float],
    detail: str,
) -> list[dict[str, Any]]:
    labels = _integer_label_ids(volume.array, role)
    binary_marker = str(volume.metadata.sequence or "").lower() in {"binary", "tumor", "tumor_mask"}
    binary_prediction = role == "prediction" and (np.issubdtype(volume.array.dtype, np.bool_) or binary_marker)
    if binary_prediction:
        label_masks = [(None, "Tumor", "#fb7185", volume.array != 0)]
    else:
        if role == "ground_truth":
            palette = {k: TUMOR_LABELS[v]["color"] for k, v in ((1, 2), (2, 1), (4, 3))}
            label_masks = [
                (label_id, f"Ground truth label {label_id}", palette.get(label_id, "#c084fc"), volume.array == label_id)
                for label_id in labels
            ]
        else:
            label_masks = [
                (
                    label_id,
                    TUMOR_LABELS.get(label_id, {}).get("name", f"Label {label_id}"),
                    TUMOR_LABELS.get(label_id, {}).get("color", "#c084fc"),
                    volume.array == label_id,
                )
                for label_id in labels
            ]
    entries: list[dict[str, Any]] = []
    for label_id, name, color, label_mask in label_masks:
        if not np.any(label_mask):
            continue
        mesh = _safe_surface_mesh(
            label_mask,
            spacing_mm_zyx=volume.metadata.spacing_mm,
            origin_mm=volume.metadata.origin_mm,
            direction=volume.metadata.direction,
            center_zyx=center_zyx,
            detail=detail,
        )
        entries.append({"label_id": label_id, "name": name, "color": color, "mesh": mesh})
    return entries


@app.get("/api/cases/{case_id:path}/mesh3d")
def case_mesh3d(case_id: str, detail: str = "medium", include_gt: bool | None = None, selection: str | None = None) -> dict[str, Any]:
    # Explicit include_gt requests the legacy comparison payload with both masks.
    if include_gt is None and selection is None:
        selection = "auto"
    if detail not in {"low", "medium", "high"}:
        raise HTTPException(status_code=400, detail="detail must be one of: low, medium, high")
    case_root = _viewer_case_root(case_id)
    manifest = _case_manifest(case_id)
    provenance = _manifest_provenance(manifest)
    brain_path = _latest_view_volume(
        case_root,
        (
            "preprocessing/*/brain_mask.npz",
            "preprocessing/*/brain_mask.nii",
            "preprocessing/*/brain_mask.nii.gz",
            "preprocessing/*/brain_mask.nrrd",
        ),
    )
    if brain_path is None:
        return {
            "available": False,
            "message": "Run preprocessing first to generate 3D brain and tumor masks.",
            "case_id": case_id,
            **provenance,
        }

    started = time.perf_counter()
    brain_volume = _read_view_volume(brain_path, "brain mask")
    if not np.isin(brain_volume.array, (0, 1, False, True)).all():
        raise HTTPException(status_code=422, detail="saved preprocessed brain mask must contain only binary 0/1 values")
    brain_mask = np.asarray(brain_volume.array, dtype=bool)
    brain_shell_role = "preprocessed_brain_mask"
    if isinstance(manifest, dict) and manifest.get("template_guided") is True:
        template_artifact = manifest.get("template_artifact")
        if template_artifact != "pseudo3d/reference_brain_mask.npz":
            raise HTTPException(status_code=422, detail="template-guided brain shell artifact is missing or invalid")
        template_volume = _read_view_volume(case_root / template_artifact, "template-guided brain shell")
        _assert_pseudo_visualization_geometry(brain_volume, template_volume)
        if not np.isin(template_volume.array, (0, 1, False, True)).all():
            raise HTTPException(status_code=422, detail="template-guided brain shell must contain only binary 0/1 values")
        brain_mask = np.asarray(template_volume.array, dtype=bool)
        brain_shell_role = "template_guided_reference_envelope"
    else:
        pseudo_surface = _ellipsoidal_pseudo_surface_mask(brain_volume.array.shape, manifest)
        if pseudo_surface is not None:
            brain_mask = pseudo_surface
            brain_shell_role = "assumed_ellipsoid_envelope"
    center_zyx = _binary_mask_center(brain_mask)
    if center_zyx is None:
        raise HTTPException(status_code=422, detail="saved preprocessed brain mask is empty")
    spacing = brain_volume.metadata.spacing_mm
    shape = brain_volume.array.shape
    direction = np.asarray(brain_volume.metadata.direction, dtype=np.float64).reshape(3, 3)
    pseudo_preview_case = (
        provenance.get("source_kind") == "pseudo_3d_from_2d"
        and provenance.get("is_pseudo_3d") is True
        and provenance.get("single_channel_replicated") is True
        and provenance.get("exclude_from_clinical_benchmarks") is True
    )
    mesh_brain_mask = brain_mask
    mesh_spacing = spacing
    mesh_center = center_zyx
    template_guided_case = isinstance(manifest, dict) and manifest.get("template_guided") is True
    surface_detail = "high" if template_guided_case else detail
    if pseudo_preview_case:
        mesh_brain_mask, mesh_spacing, mesh_center = _smooth_pseudo_mesh_grid(
            brain_mask,
            spacing,
            center_zyx,
            max_side=192 if template_guided_case else 144,
        )
    brain_mesh = _safe_surface_mesh(
        mesh_brain_mask,
        spacing_mm_zyx=mesh_spacing,
        origin_mm=brain_volume.metadata.origin_mm,
        direction=brain_volume.metadata.direction,
        center_zyx=mesh_center,
        detail=surface_detail,
    )

    prediction_path = _latest_tumor_labels(case_root) if selection is None else None
    viewer_regions = []
    mask_source = "none"
    mask_version = "none"
    if selection is not None:
        mask_source, selected = _viewer_mask(case_id, case_root, manifest, brain_volume, selection)
        if selected is not None:
            regions, mask_version = _viewer_regions(mask_source, selected, manifest)
            for region in regions:
                viewer_regions.append({
                    **region,
                    "mesh": _safe_surface_mesh(
                        selected.array == region["label_id"], spacing_mm_zyx=spacing,
                        origin_mm=brain_volume.metadata.origin_mm, direction=brain_volume.metadata.direction,
                        center_zyx=center_zyx, detail=surface_detail,
                    ),
                })
    predicted_tumors: list[dict[str, Any]] = []
    visualization_regions: list[dict[str, Any]] = []
    prediction_label_ids: list[int] = []
    message = "No saved predicted tumor mask is available for this case."
    pseudo_visualization_mode = (
        pseudo_preview_case
        and isinstance(manifest, dict)
        and manifest.get("extrusion_mode") in {"ellipsoidal_prior", "template_brain"}
    )
    if pseudo_visualization_mode:
        message = "No distinct bright region was found; no visualization was created."
    preview_volume = _read_bright_preview(case_root, manifest, brain_volume) if pseudo_visualization_mode and selection is None else None
    if preview_volume is not None:
        preview_mask = np.asarray(preview_volume.array, dtype=bool)
        if np.any(preview_mask):
            smooth_preview, preview_spacing, preview_center = _smooth_pseudo_mesh_grid(
                preview_mask,
                preview_volume.metadata.spacing_mm,
                center_zyx,
            )
            preview_mesh = _safe_surface_mesh(
                smooth_preview,
                spacing_mm_zyx=preview_spacing,
                origin_mm=preview_volume.metadata.origin_mm,
                direction=preview_volume.metadata.direction,
                center_zyx=preview_center,
                detail=surface_detail,
            )
            preview_centroid = np.mean(np.argwhere(preview_mask), axis=0)
            visualization_regions.append({
                "label_id": "bright_region",
                "name": (
                    "Bright-region visualization (estimated depth)"
                    if isinstance(manifest, dict) and manifest.get("template_guided") is True
                    else "Bright-region visualization"
                ),
                "color": "#fb7185",
                "centroid_voxel_zyx": [float(value) for value in preview_centroid],
                "mesh": preview_mesh,
            })
            message = "Bright-region visualization only — it is not a tumor prediction or clinical result."
    if prediction_path is not None:
        prediction_volume = _read_view_volume(prediction_path, "predicted segmentation")
        _assert_view_geometry(brain_volume, prediction_volume, "predicted segmentation")
        prediction_label_ids = _integer_label_ids(prediction_volume.array, "prediction")
        predicted_tumors = _mesh_label_entries(
            prediction_volume,
            role="prediction",
            center_zyx=center_zyx,
            detail=detail,
        )
        message = "" if predicted_tumors else "No tumor region detected in the saved prediction."

    ground_truth: list[dict[str, Any]] = []
    ground_truth_label_ids: list[int] = []
    if include_gt and selection is None:
        seg_path = _manifest_seg_path(case_id, manifest)
        if seg_path is not None:
            ground_truth_volume = _read_view_volume(seg_path, "ground-truth segmentation")
            _assert_view_geometry(brain_volume, ground_truth_volume, "ground-truth segmentation")
            ground_truth_label_ids = _integer_label_ids(ground_truth_volume.array, "ground truth")
            ground_truth = _mesh_label_entries(
                ground_truth_volume,
                role="ground_truth",
                center_zyx=center_zyx,
                detail=detail,
            )

    if selection is not None:
        message = "" if viewer_regions else "No highlighted region in the selected mask."
    z_spacing = float(spacing[0])
    center_z = center_zyx[0]
    volume_center_zyx = (np.asarray(shape, dtype=np.float64) - 1.0) / 2.0
    volume_center_offset_xyz = direction @ ((volume_center_zyx - np.asarray(center_zyx)) * np.asarray(spacing))
    z_min_mm = (0.0 - center_z) * z_spacing
    z_max_mm = (float(shape[0] - 1) - center_z) * z_spacing
    active_slice = {
        "z_min_mm": z_min_mm,
        "z_max_mm": z_max_mm,
        "total_slices": int(shape[0]),
        "spacing_z_mm": z_spacing,
        "center_z_voxel": center_z,
        "volume_center_z_voxel": float(volume_center_zyx[0]),
        "volume_center_offset_xyz": [float(value) for value in volume_center_offset_xyz],
        "axis_xyz": [float(value) for value in direction[:, 0]],
        "y_axis_xyz": [float(value) for value in direction[:, 1]],
        "x_axis_xyz": [float(value) for value in direction[:, 2]],
        "y_extent_mm": float(max(0, shape[1] - 1) * spacing[1]),
        "x_extent_mm": float(max(0, shape[2] - 1) * spacing[2]),
    }
    provenance.setdefault("source_kind", "unknown")
    provenance.setdefault("is_pseudo_3d", False)
    provenance.setdefault("single_channel_replicated", False)
    provenance.setdefault("exclude_from_clinical_benchmarks", False)
    provenance.setdefault("warnings", [])
    physical_size_xyz = np.abs(direction) @ ((np.asarray(shape, dtype=np.float64) - 1.0) * np.asarray(spacing))
    return {
        "available": True,
        "case_id": case_id,
        "detail": detail,
        "meshing_method": "numpy_exposed_faces_smoothed",
        "brain_shell": brain_mesh,
        "brain_shell_role": brain_shell_role,
        "viewer_regions": viewer_regions,
        "mask_source": mask_source,
        "mask_version": mask_version,
        "predicted_tumors": predicted_tumors,
        "visualization_regions": visualization_regions,
        "pseudo3d_visualization_only": bool(visualization_regions),
        "pseudo3d_visualization_mode": bool(pseudo_visualization_mode),
        "ground_truth": ground_truth,
        "observed_prediction_label_ids": prediction_label_ids,
        "observed_ground_truth_label_ids": ground_truth_label_ids,
        "volume_shape_zyx": [int(value) for value in shape],
        "spacing_mm_zyx": [float(value) for value in spacing],
        "physical_size_mm_xyz": [float(value) for value in physical_size_xyz],
        "active_slice_z_mm": active_slice,
        "runtime_ms": (time.perf_counter() - started) * 1000.0,
        "message": message,
        "template_guided": bool(manifest.get("template_guided")) if isinstance(manifest, dict) else False,
        "template_source": manifest.get("template_source") if isinstance(manifest, dict) else None,
        "template_method": manifest.get("template_method") if isinstance(manifest, dict) else None,
        "matched_slice_index": manifest.get("matched_slice_index") if isinstance(manifest, dict) else None,
        "silhouette_iou": manifest.get("silhouette_iou") if isinstance(manifest, dict) else None,
        "bright_region_detected": manifest.get("bright_region_detected") if isinstance(manifest, dict) else False,
        "component_stats": manifest.get("component_stats") if isinstance(manifest, dict) else [],
        **provenance,
    }


def _latest_detail_modalities(case_root: Path, reference: ImageVolume, *, pseudo_3d: bool) -> dict[str, ImageVolume]:
    sequence_patterns = {
        "t1": ("t1_normalized",),
        "t1ce": ("t1ce_normalized",),
        "t2": ("t2_normalized",),
        "flair": ("t2_flair_normalized", "flair_normalized"),
    }
    selected = {"flair": sequence_patterns["flair"]} if pseudo_3d else sequence_patterns
    modalities: dict[str, ImageVolume] = {}
    for modality, stems in selected.items():
        patterns = tuple(
            f"preprocessing/*/{stem}.{extension}"
            for stem in stems
            for extension in ("npz", "nii", "nii.gz", "nrrd")
        )
        path = _latest_view_volume(case_root, patterns)
        if path is None:
            continue
        volume = _read_view_volume(path, f"normalized {modality}")
        _assert_view_geometry(reference, volume, f"normalized {modality}")
        modalities[modality] = volume
    return modalities


def _compute_case_tumor_details(case_id: str, selection: str = "auto") -> dict[str, Any]:
    case_root = _viewer_case_root(case_id)
    manifest = _case_manifest(case_id) or {}
    is_pseudo_3d = (
        manifest.get("is_pseudo_3d") is True
        or manifest.get("source_kind") == "pseudo_3d_from_2d"
    )
    template_guided = manifest.get("template_guided") is True
    brain_path = _latest_brain_mask(case_root)
    if brain_path is None:
        raise HTTPException(status_code=409, detail="Run preprocessing first to create the local brain mask.")
    brain_volume = _read_view_volume(brain_path, "brain mask")
    if not np.isin(brain_volume.array, (0, 1, False, True)).all():
        raise HTTPException(status_code=422, detail="saved preprocessed brain mask must contain only binary 0/1 values")
    brain_mask = np.asarray(brain_volume.array, dtype=bool)
    if not np.any(brain_mask):
        raise HTTPException(status_code=422, detail="saved preprocessed brain mask is empty")

    if template_guided:
        if manifest.get("template_artifact") != "pseudo3d/reference_brain_mask.npz":
            raise HTTPException(status_code=422, detail="template-guided brain shell artifact is missing or invalid")
        template_volume = _read_view_volume(case_root / "pseudo3d/reference_brain_mask.npz", "template-guided brain shell")
        _assert_pseudo_visualization_geometry(brain_volume, template_volume)
        if not np.isin(template_volume.array, (0, 1, False, True)).all():
            raise HTTPException(status_code=422, detail="template-guided brain shell must contain only binary 0/1 values")
        brain_mask = np.asarray(template_volume.array, dtype=bool)

    region_mask = np.zeros(brain_volume.array.shape, dtype=bool)
    region_labels: np.ndarray | None = None
    region_source: str | None = None
    region_labels_are_binary = False
    selected_source, selected = _viewer_mask(case_id, case_root, manifest, brain_volume, selection)
    if selected is not None:
        region_mask = selected.array > 0
        region_source = {"preview": "bright_region_visualization", "ground_truth": "ground_truth_seg",
                         "prediction": "predicted_mask"}[selected_source]
        if selected_source != "preview":
            region_labels = selected.array
            ids = set(_integer_label_ids(selected.array, selected_source))
            region_labels_are_binary = (
                (selected_source == "ground_truth" and not _brats_reference(manifest))
                or (selected_source == "prediction" and not ids <= {1, 2, 3})
                or (ids == {1} and not _brats_reference(manifest))
                or np.issubdtype(selected.array.dtype, np.bool_)
                or str(selected.metadata.sequence or "").lower() in {"binary", "tumor", "tumor_mask"}
            )
    modalities = _latest_detail_modalities(case_root, brain_volume, pseudo_3d=is_pseudo_3d)

    try:
        return compute_tumor_details(
            volume=brain_volume,
            brain_mask=brain_mask,
            region_mask=region_mask,
            region_labels=region_labels,
            region_source=region_source,
            region_labels_are_binary=region_labels_are_binary,
            modalities=modalities,
            config=_load_pipeline_config(),
            is_pseudo_3d=is_pseudo_3d,
            converted_stack=manifest.get("source_kind") == "converted_2d_stack",
            template_guided=template_guided,
            silhouette_iou=manifest.get("silhouette_iou") if template_guided else None,
        )
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Saved tumor-detail artifacts have incompatible geometry or labels.") from exc


@app.get("/api/cases/{case_id:path}/tumor-details")
def case_tumor_details(case_id: str, selection: str = "auto") -> dict[str, Any]:
    return _compute_case_tumor_details(case_id, selection)



@app.get("/api/cases/{case_id:path}/slice")
def case_axial_slice(
    case_id: str,
    index: int = 0,
    view: str = "overlay",
    source: str | None = None,
    selection: str | None = None,
) -> Response:
    if index < 0:
        raise HTTPException(status_code=400, detail="slice index must be non-negative")
    if view not in {"overlay", "intensity", "mask", "brain_mask"}:
        raise HTTPException(status_code=400, detail="view must be overlay, intensity, mask, or brain_mask")
    if source is not None:
        aliases = {"ground_truth": "reference", "prediction": "saved", "preview": "preview"}
        if source not in aliases or selection is not None:
            raise HTTPException(status_code=400, detail="Specify either selection or a valid mask source")
        selection = aliases[source]
    selection = selection or "auto"
    case_root = _viewer_case_root(case_id)
    brain_path = _latest_view_volume(
        case_root,
        (
            "preprocessing/*/brain_mask.npz",
            "preprocessing/*/brain_mask.nii",
            "preprocessing/*/brain_mask.nii.gz",
            "preprocessing/*/brain_mask.nrrd",
        ),
    )
    flair_path = _latest_view_volume(
        case_root,
        (
            "preprocessing/*/t2_flair_normalized.npz",
            "preprocessing/*/t2_flair_normalized.nii",
            "preprocessing/*/t2_flair_normalized.nii.gz",
            "preprocessing/*/flair_normalized.npz",
        ),
    )
    if brain_path is None or flair_path is None:
        raise HTTPException(status_code=404, detail="Run preprocessing first to create the brain mask and normalized T2-FLAIR volume.")
    brain_volume = _read_view_volume(brain_path, "brain mask")
    flair_volume = _read_view_volume(flair_path, "normalized T2-FLAIR")
    _assert_view_geometry(brain_volume, flair_volume, "normalized T2-FLAIR")
    if index >= flair_volume.array.shape[0]:
        raise HTTPException(status_code=400, detail=f"slice index must be less than {flair_volume.array.shape[0]}")

    if view == "brain_mask":
        manifest = _case_manifest(case_id)
        if isinstance(manifest, dict) and manifest.get("template_guided") is True:
            if manifest.get("template_artifact") != "pseudo3d/reference_brain_mask.npz":
                raise HTTPException(status_code=422, detail="template-guided brain shell artifact is missing or invalid")
            brain_mask_volume = _read_view_volume(case_root / "pseudo3d/reference_brain_mask.npz", "template-guided brain shell")
            _assert_pseudo_visualization_geometry(flair_volume, brain_mask_volume)
        else:
            brain_mask_volume = brain_volume
        slice_values = np.asarray(brain_mask_volume.array[index], dtype=np.float32)
        gray = (np.asarray(slice_values > 0.5, dtype=np.uint8) * 255)
    else:
        slice_values = np.asarray(flair_volume.array[index], dtype=np.float32)
        finite = np.isfinite(slice_values)
        if not np.any(finite):
            gray = np.zeros(slice_values.shape, dtype=np.uint8)
        else:
            low, high = np.percentile(slice_values[finite], (1.0, 99.0))
            if high <= low:
                low = float(np.min(slice_values[finite]))
                high = float(np.max(slice_values[finite]))
            if high <= low:
                gray = np.zeros(slice_values.shape, dtype=np.uint8)
            else:
                gray = (np.clip((slice_values - low) / (high - low), 0.0, 1.0) * 255.0).astype(np.uint8)
    rgb = np.repeat(gray[:, :, None], 3, axis=2).astype(np.float32)
    if view == "mask":
        rgb.fill(0.0)
    mask_available = False
    mask_pixel_count = 0
    selected_source = "none"
    mask_version = "none"
    regions = []
    peak_slice = -1
    manifest = _case_manifest(case_id) or {}
    calibrated = not manifest.get("is_pseudo_3d") and manifest.get("source_kind") not in {"converted_2d_stack", "pseudo_3d_from_2d"}
    if view in {"overlay", "mask"}:
        selected_source, volume = _viewer_mask(case_id, case_root, manifest, brain_volume, selection)
        if volume is not None:
            active = volume.array > 0
            regions, mask_version = _viewer_regions(selected_source, volume, manifest)
            counts = np.count_nonzero(active, axis=(1, 2))
            if counts.any():
                peak_slice = len(counts) // 2 if selected_source == "preview" else int(counts.argmax())
            mask_pixel_count = int(counts[index])
            mask_available = mask_pixel_count > 0
            for region in regions:
                pixels = volume.array[index] == region["label_id"]
                region["slice_pixels"] = int(np.count_nonzero(pixels))
                color = np.asarray(list(bytes.fromhex(region["color"][1:])), dtype=np.float32)
                alpha = region["opacity"]
                rgb[pixels] = color if view == "mask" else rgb[pixels] * (1 - alpha) + color * alpha
    buffer = BytesIO()
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(buffer, format="PNG")
    return Response(
        content=buffer.getvalue(),
        media_type="image/png",
        headers={
            "X-Total-Slices": str(flair_volume.array.shape[0]),
            "X-Slice-Index": str(index),
            "X-Spacing-Z-Mm": str(flair_volume.metadata.spacing_mm[0]),
            "X-Slice-View": view,
            "X-Mask-Source": selected_source,
            "X-Mask-Version": mask_version,
            "X-Viewer-Regions": json.dumps(regions, separators=(",", ":")),
            "X-Peak-Slice": str(peak_slice),
            "X-Mask-Region": (
                "whole_tumor_including_edema"
                if selected_source in {"ground_truth", "prediction"}
                else "bright_region_visualization"
                if selected_source == "preview"
                else "none"
            ),
            "X-Mask-Pixel-Count": str(mask_pixel_count),
            "X-Spacing-Basis": "measured" if calibrated else "assumed",
            **({"X-Mask-Area-Mm2": f"{mask_pixel_count * float(flair_volume.metadata.spacing_mm[1]) * float(flair_volume.metadata.spacing_mm[2]):.6g}"} if calibrated else {}),
            "X-Mask-Available": str(mask_available).lower(),
        },
    )


@app.delete("/api/cases/{case_id}")
def delete_case(case_id: str, confirm: bool = False) -> dict[str, object]:
    if not confirm:
        raise HTTPException(status_code=400, detail="deletion requires confirm=true")
    try:
        validate_case_id(case_id)
    except CaseUploadError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    workspace_root = WORKSPACE_ROOT.resolve()
    raw_root = _raw_data_root()
    raw_case = (raw_root / case_id).resolve()
    workspace_case = (workspace_root / case_id).resolve()
    if raw_case.parent != raw_root or workspace_case.parent != workspace_root:
        raise HTTPException(status_code=400, detail="case path escapes its configured storage root")
    if not raw_case.is_dir() and not workspace_case.is_dir():
        raise HTTPException(status_code=404, detail="case not found")
    if raw_case.is_dir():
        shutil.rmtree(raw_case)
    if workspace_case.is_dir():
        shutil.rmtree(workspace_case)
    return {"deleted": True, "case_id": case_id, "removed_raw": not raw_case.exists(), "removed_workspace": not workspace_case.exists()}


@app.get("/api/cases/{case_id}/stages")
def case_stages(case_id: str) -> dict[str, object]:
    case_root = _safe_case_root(case_id)
    stages_root = case_root / "stages"
    if not stages_root.is_dir():
        return {"case_id": case_id, "stages": []}
    return {
        "case_id": case_id,
        "stages": [_read_json(path) for path in sorted(stages_root.glob("*/result.json"))],
    }


@app.get("/api/cases/{case_id}/jobs")
def case_jobs(case_id: str) -> dict[str, object]:
    case_root = _safe_case_root(case_id)
    jobs_root = case_root / "jobs"
    if not jobs_root.is_dir():
        return {"case_id": case_id, "jobs": []}
    return {
        "case_id": case_id,
        "jobs": [_read_json(path) for path in sorted(jobs_root.glob("*.json"))],
    }


@app.get("/api/cases/{case_id}/jobs/{job_id}")
def case_job(case_id: str, job_id: str) -> dict[str, object]:
    if not job_id or Path(job_id).name != job_id:
        raise HTTPException(status_code=400, detail="invalid job_id")
    return _read_json(_safe_case_root(case_id) / "jobs" / f"{job_id}.json")


@app.get("/api/cases/{case_id}/artifacts/{artifact_path:path}")
def artifact(case_id: str, artifact_path: str) -> FileResponse:
    case_root = _safe_case_root(case_id)
    candidate = (case_root / artifact_path).resolve()
    if case_root not in candidate.parents or not candidate.is_file():
        raise HTTPException(status_code=404, detail="artifact not found")
    return FileResponse(candidate)


def _enqueue_preprocessing_job(
    case_id: str,
    sequence_paths: dict[str, str],
    *,
    data_source: DataSource,
    background_tasks: BackgroundTasks,
    provenance: dict[str, Any] | None = None,
) -> dict[str, object]:
    case_root = _safe_case_root(case_id)
    required = {"t1", "t1ce", "t2", "flair"}
    if set(sequence_paths) != required or any(not sequence_paths[name] for name in required):
        raise HTTPException(status_code=400, detail="preprocessing requires paths for T1, T1ce, T2, and T2-FLAIR")
    job_id = uuid4().hex
    now = datetime.now(UTC).isoformat()
    request_payload = {
        "t1_path": sequence_paths["t1"],
        "t1ce_path": sequence_paths["t1ce"],
        "t2_path": sequence_paths["t2"],
        "t2_flair_path": sequence_paths["flair"],
        "data_source": data_source,
        "provenance": provenance or {},
    }
    job = {
        "job_id": job_id,
        "case_id": case_id,
        "job_type": "case_preprocessing",
        "status": "queued",
        "data_source": data_source,
        "created_at": now,
        "inputs": {
            "t1_path": sequence_paths["t1"],
            "t1ce_path": sequence_paths["t1ce"],
            "t2_path": sequence_paths["t2"],
            "t2_flair_path": sequence_paths["flair"],
        },
        "provenance": provenance or {},
        "error": None,
        "traceback": None,
    }
    _write_job(case_root, job_id, job)
    background_tasks.add_task(_run_preprocess_job, case_id, job_id, request_payload)
    return {"job_id": job_id, "case_id": case_id, "status": "queued", "status_url": f"/api/cases/{case_id}/jobs/{job_id}"}


@app.post("/api/cases/{case_id}/interactive/prompt", status_code=202)
def interactive_prompt(
    case_id: str,
    request: PromptRequest,
    background_tasks: BackgroundTasks,
) -> dict[str, object]:
    case_root = _safe_case_root(case_id)
    job_id = uuid4().hex
    prompt = request.model_dump(mode="json")
    now = datetime.now(UTC).isoformat()
    data_source = _case_data_source(case_root)
    _write_job(
        case_root,
        job_id,
        {
            "job_id": job_id,
            "case_id": case_id,
            "job_type": "interactive_prompt_edit",
            "status": "queued",
            "data_source": data_source,
            "created_at": now,
            "prompt": prompt,
            "error": None,
            "traceback": None,
        },
    )
    background_tasks.add_task(_run_prompt_job, case_id, job_id, prompt, data_source)
    return {"job_id": job_id, "case_id": case_id, "status": "queued", "status_url": f"/api/cases/{case_id}/jobs/{job_id}"}


@app.post("/api/cases/{case_id}/preprocess", status_code=202)
def preprocess_case(
    case_id: str,
    request: PreprocessRequest,
    background_tasks: BackgroundTasks,
) -> dict[str, object]:
    _safe_case_root(case_id)
    manifest = _case_manifest(case_id)
    provenance = _manifest_provenance(manifest)
    data_source: DataSource = "SYNTHETIC_PHANTOM" if provenance.get("is_pseudo_3d") is True else request.data_source
    return _enqueue_preprocessing_job(
        case_id,
        {
            "t1": request.t1_path,
            "t1ce": request.t1ce_path,
            "t2": request.t2_path,
            "flair": request.t2_flair_path,
        },
        data_source=data_source,
        background_tasks=background_tasks,
        provenance=provenance,
    )


@app.get("/api/benchmarks")
def benchmarks() -> dict[str, object]:
    root = REPORTS_ROOT / "benchmarks"
    if not root.is_dir():
        return {"benchmarks": []}
    return {"benchmarks": [_read_json(path) for path in sorted(root.glob("*.json"))]}


@app.get("/api/reports/brats")
def brats_reports() -> dict[str, object]:
    """Return saved local BraTS reports without triggering any computation."""

    def read_report(filename: str) -> dict[str, object]:
        path = REPORTS_ROOT / filename
        if not path.is_file():
            return {"available": False, "status": "not_available", "report": None}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return {
                "available": False,
                "status": "unreadable",
                "report": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
        if not isinstance(payload, dict):
            return {
                "available": False,
                "status": "unreadable",
                "report": None,
                "error": "report root must be a JSON object",
            }
        return {"available": True, "status": payload.get("status", "available"), "report": payload}

    return {"benchmark": read_report("brats_benchmark_summary.json")}


@app.get("/api/longitudinal/cases")
def longitudinal_cases() -> dict[str, object]:
    """List locally preprocessed cases and whether saved tumor labels are available."""
    records: list[dict[str, object]] = []
    if not WORKSPACE_ROOT.is_dir():
        return {"cases": records}
    for case_root in sorted(path for path in WORKSPACE_ROOT.iterdir() if path.is_dir()):
        try:
            validate_case_id(case_root.name)
        except CaseUploadError:
            continue
        if _latest_brain_mask(case_root) is None:
            continue
        records.append(
            {
                "case_id": case_root.name,
                "has_tumor_labels": _latest_tumor_labels(case_root) is not None,
            }
        )
    return {"cases": records}


@app.post("/api/longitudinal/compare")
def compare_longitudinal_scans(payload: LongitudinalCompareRequest) -> dict[str, object]:
    """Compare saved tumor label volumes; this is a technical, non-clinical summary."""

    loaded: dict[str, tuple[ImageVolume, ImageVolume, Path]] = {}
    for role, case_id in (
        ("baseline", payload.baseline_case_id),
        ("follow-up", payload.followup_case_id),
    ):
        case_root = _safe_case_root(case_id)
        if not case_root.is_dir():
            raise HTTPException(
                status_code=409,
                detail=f"{role.title()} case {case_id} was not found. Upload or select a local case first.",
            )
        brain_path = _latest_brain_mask(case_root)
        if brain_path is None:
            raise HTTPException(
                status_code=409,
                detail=f"Preprocess the {role} case {case_id} first.",
            )
        labels_path = _latest_tumor_labels(case_root)
        if labels_path is None:
            raise HTTPException(
                status_code=409,
                detail=f"No saved tumor segmentation exists for the {role} case {case_id}. Create one before comparing.",
            )
        brain_volume = _read_view_volume(brain_path, f"{role} brain mask")
        if not np.isin(brain_volume.array, (0, 1, False, True)).all():
            raise HTTPException(status_code=422, detail=f"{role.title()} brain mask must contain only binary 0/1 values")
        labels_volume = _read_view_volume(labels_path, f"{role} tumor labels")
        _integer_label_ids(labels_volume.array, f"{role.title()} tumor labels")
        _assert_view_geometry(brain_volume, labels_volume, f"{role.title()} tumor labels")
        loaded[role] = (brain_volume, labels_volume, labels_path)

    baseline_volume = loaded["baseline"][1]
    followup_volume = loaded["follow-up"][1]
    baseline_mask = np.asarray(baseline_volume.array > 0, dtype=bool)
    followup_mask = np.asarray(followup_volume.array > 0, dtype=bool)
    baseline_root = _safe_case_root(payload.baseline_case_id)
    followup_root = _safe_case_root(payload.followup_case_id)
    data_sources = {_case_data_source(baseline_root), _case_data_source(followup_root)}
    data_source: DataSource = "SYNTHETIC_PHANTOM" if "SYNTHETIC_PHANTOM" in data_sources else "REAL_SCAN"
    delta = calculate_rano_delta(
        baseline_mask,
        followup_mask,
        baseline_volume.metadata.spacing_mm,
        followup_volume.metadata.spacing_mm,
        data_source=data_source,
    )
    same_grid = _metadata_signature(baseline_volume.metadata) == _metadata_signature(followup_volume.metadata)
    overlap: dict[str, object] | None = None
    if same_grid:
        changed_voxels = int(np.count_nonzero(baseline_mask ^ followup_mask))
        union_voxels = int(np.count_nonzero(baseline_mask | followup_mask))
        overlap = {
            "dice": dice_score(baseline_mask, followup_mask),
            "iou": iou_score(baseline_mask, followup_mask),
            "intersection_voxels": int(np.count_nonzero(baseline_mask & followup_mask)),
            "union_voxels": union_voxels,
            "changed_voxels": changed_voxels,
            "changed_percent_of_union": 0.0 if union_voxels == 0 else 100.0 * changed_voxels / union_voxels,
        }

    warnings = ["Technical comparison of saved label masks only; this is not a clinical RANO assessment."]
    if payload.baseline_case_id != payload.followup_case_id:
        warnings.append(
            "Two different case IDs were selected; this does not establish that they are the same patient's timepoints."
        )
    if not same_grid:
        warnings.append("Overlap and voxel-difference metrics are unavailable because the saved mask grids differ.")
    if delta.delta_percent is None:
        warnings.append("Percentage volume change is unavailable because the baseline mask has zero labeled volume.")
    return {
        "status": "completed",
        "baseline_case_id": payload.baseline_case_id,
        "followup_case_id": payload.followup_case_id,
        "same_case": payload.baseline_case_id == payload.followup_case_id,
        "volume_change": {
            "baseline_cm3": delta.baseline_volume_cm3,
            "followup_cm3": delta.followup_volume_cm3,
            "delta_cm3": delta.delta_volume_cm3,
            "delta_percent": delta.delta_percent,
        },
        "overlap": overlap,
        "overlap_unavailable_reason": None if same_grid else "Mask shape or physical grid differs.",
        "warnings": warnings,
    }


@app.get("/api/longitudinal/{case_id}")
def longitudinal(case_id: str) -> dict[str, object]:
    _safe_case_root(case_id)
    path = REPORTS_ROOT / "longitudinal" / f"{case_id}.json"
    if not path.is_file():
        return {"case_id": case_id, "available": False, "status": "not_available", "report": None}
    return {"case_id": case_id, "available": True, "report": _read_json(path)}


def _two_d_directory(upload_id: str) -> Path:
    if re.fullmatch(r"[a-f0-9]{32}", upload_id) is None:
        raise HTTPException(status_code=400, detail="invalid 2D upload_id")
    root = TWO_D_UPLOADS_ROOT.resolve()
    candidate = (root / upload_id).resolve()
    if candidate.parent != root:
        raise HTTPException(status_code=400, detail="2D upload path escapes its storage root")
    return candidate


def _two_d_config() -> tuple[Image2DConfig, dict[str, Any]]:
    config = yaml.safe_load((PROJECT_ROOT / "configs" / "pipeline.yaml").read_text(encoding="utf-8"))
    return Image2DConfig.from_mapping(config["image_2d"]), config["baseline"]["mustaqeem_2012"]


@app.post("/api/2d/upload", status_code=200)
async def upload_2d_image(
    file: UploadFile = File(...),
    run_baseline: bool = Form(True),
    generate_relief: bool = Form(False),
) -> dict[str, object]:
    image_config, baseline_config = _two_d_config()
    preview_config = _load_pipeline_config()["convert_2d_to_3d"]
    try:
        display_filename = validate_display_filename(file.filename)
    except Invalid2DImage as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        payload = await file.read(image_config.maximum_upload_bytes + 1)
        if len(payload) > image_config.maximum_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"upload exceeds the configured {image_config.max_upload_size_mb} MB limit",
            )
        if run_baseline and not baseline_config.get("enabled", False):
            run_baseline = False
        upload_id = uuid4().hex
        try:
            return await run_in_threadpool(
                process_2d_upload,
                payload,
                display_filename,
                upload_id,
                TWO_D_UPLOADS_ROOT,
                image_config,
                run_baseline=run_baseline,
                generate_relief=generate_relief,
                baseline_mapping=baseline_config,
                preview_min_dimension=int(preview_config["min_dimension_px"]),
                preview_max_side=int(preview_config["max_working_side_px"]),
            )
        except OverflowError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except Invalid2DImage as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await file.close()


@app.get("/api/2d/uploads")
def list_2d_uploads() -> dict[str, object]:
    summaries: list[dict[str, object]] = []
    if TWO_D_UPLOADS_ROOT.is_dir():
        directories = [
            path for path in TWO_D_UPLOADS_ROOT.iterdir()
            if path.is_dir() and re.fullmatch(r"[a-f0-9]{32}", path.name)
        ]
        for directory in directories:
            result_path = directory / "result.json"
            if not result_path.is_file():
                continue
            try:
                result = json.loads(result_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise HTTPException(status_code=500, detail=f"invalid persisted 2D result for {directory.name}") from exc
            summaries.append(
                {
                    "upload_id": result["upload_id"],
                    "created_at": result["created_at"],
                    "original_filename": result["original_filename"],
                    "dimensions": result["dimensions"],
                    "original_dimensions": result.get("original_dimensions"),
                    "downsampled_for_cpu": result.get("downsampled_for_cpu", False),
                    "methods": result["methods"],
                    "mode": TWO_D_MODE,
                    "volumetric_reconstruction": False,
                    "disclaimer": TWO_D_DISCLAIMER,
                }
            )
    summaries.sort(key=lambda item: str(item["created_at"]), reverse=True)
    return {
        "mode": TWO_D_MODE,
        "volumetric_reconstruction": False,
        "disclaimer": TWO_D_DISCLAIMER,
        "uploads": summaries,
    }


@app.get("/api/2d/uploads/{upload_id}")
def get_2d_upload(upload_id: str) -> dict[str, object]:
    directory = _two_d_directory(upload_id)
    try:
        return json.loads((directory / "result.json").read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="2D upload not found") from exc
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=500, detail="persisted 2D result is invalid JSON") from exc


@app.get("/api/2d/uploads/{upload_id}/artifacts/{artifact_name}")
def get_2d_artifact(upload_id: str, artifact_name: str) -> FileResponse:
    if artifact_name not in TWO_D_ARTIFACTS:
        raise HTTPException(status_code=404, detail="2D artifact not found")
    directory = _two_d_directory(upload_id)
    candidate = directory / f"{artifact_name}.png"
    if not candidate.is_file() or directory.resolve() not in candidate.resolve().parents:
        raise HTTPException(status_code=404, detail="2D artifact not found")
    return FileResponse(candidate, media_type="image/png")


@app.delete("/api/2d/uploads/{upload_id}")
def delete_2d_upload(upload_id: str) -> dict[str, object]:
    directory = _two_d_directory(upload_id)
    if not directory.is_dir():
        raise HTTPException(status_code=404, detail="2D upload not found")
    shutil.rmtree(directory)
    return {
        "deleted": True,
        "upload_id": upload_id,
        "mode": TWO_D_MODE,
        "volumetric_reconstruction": False,
        "disclaimer": TWO_D_DISCLAIMER,
    }
