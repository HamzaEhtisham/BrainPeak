"""Compute local segmentation metrics with explicit categorical-label handling."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.clinical.metrics import dice_score, hausdorff95_mm, iou_score, lesion_wise_dice
from src.core.brats import inspect_label_ids, load_brats_case
from src.core.io_utils import ImageVolume, load_volume



def _check_spatial_metadata(prediction: ImageVolume, reference: ImageVolume) -> None:
    if prediction.array.shape != reference.array.shape:
        raise ValueError("prediction and reference shapes must match")
    if prediction.metadata.coordinate_system != reference.metadata.coordinate_system:
        raise ValueError("prediction and reference coordinate systems must match")
    for field in ("spacing_mm", "origin_mm", "direction"):
        if not np.allclose(
            getattr(prediction.metadata, field),
            getattr(reference.metadata, field),
            rtol=0.0,
            atol=1e-5,
        ):
            raise ValueError(f"prediction and reference {field} must match")


def compute_metrics(
    prediction: ImageVolume,
    reference: ImageVolume,
    *,
    selected_reference_label_ids: Sequence[int] | None = None,
    selected_prediction_label_ids: Sequence[int] | None = None,
    data_source: str,
) -> dict[str, object]:
    """Compute binary or explicitly selected per-label metrics."""

    _check_spatial_metadata(prediction, reference)
    prediction_ids = inspect_label_ids(prediction.array)
    reference_ids = inspect_label_ids(reference.array)
    reference_label_ids = (
        tuple(selected_reference_label_ids)
        if selected_reference_label_ids is not None
        else None
    )
    prediction_label_ids = (
        tuple(selected_prediction_label_ids)
        if selected_prediction_label_ids is not None
        else None
    )
    if reference_label_ids is None:
        if set(reference_ids) - {0, 1}:
            raise ValueError(
                "reference contains multiple/non-binary labels; provide one or more --label-id values"
            )
        reference_label_ids = (None,)
    elif not reference_label_ids:
        raise ValueError("at least one --label-id must be selected")
    elif len(set(reference_label_ids)) != len(reference_label_ids):
        raise ValueError("reference label IDs must be unique")

    if prediction_label_ids is not None and len(prediction_label_ids) != len(reference_label_ids):
        raise ValueError("provide one --prediction-label-id per selected --label-id")
    if len(reference_label_ids) > 1 and prediction_label_ids is None:
        raise ValueError(
            "multiclass metrics require one --prediction-label-id per selected --label-id"
        )

    per_label: dict[str, dict[str, float]] = {}
    for index, reference_label_id in enumerate(reference_label_ids):
        if reference_label_id is None:
            reference_mask = reference.array != 0
            prediction_mask = prediction.array != 0
            result_key = "foreground"
        else:
            if reference_label_id not in reference_ids:
                raise ValueError(
                    f"requested reference label ID {reference_label_id} is absent; "
                    f"observed IDs: {list(reference_ids)}"
                )
            reference_mask = reference.array == reference_label_id
            prediction_label_id = (
                prediction_label_ids[index] if prediction_label_ids is not None else None
            )
            if prediction_label_id is None:
                prediction_mask = prediction.array != 0
            else:
                if prediction_label_id not in prediction_ids:
                    raise ValueError(
                        f"requested prediction label ID {prediction_label_id} is absent; "
                        f"observed IDs: {list(prediction_ids)}"
                    )
                prediction_mask = prediction.array == prediction_label_id
            result_key = str(reference_label_id)
        per_label[result_key] = {
            "dice": dice_score(prediction_mask, reference_mask),
            "iou": iou_score(prediction_mask, reference_mask),
            "lesion_wise_dice": lesion_wise_dice(prediction_mask, reference_mask),
            "hd95_mm": hausdorff95_mm(
                prediction_mask,
                reference_mask,
                prediction.metadata.spacing_mm,
            ),
        }

    metrics: dict[str, object] = {
        "data_source": data_source,
        "prediction_unique_label_ids": list(prediction_ids),
        "reference_unique_label_ids": list(reference_ids),
        "selected_reference_label_ids": [
            "foreground" if label_id is None else label_id for label_id in reference_label_ids
        ],
        "selected_prediction_label_ids": (
            list(prediction_label_ids) if prediction_label_ids is not None else None
        ),
        "per_label": per_label,
    }
    if len(per_label) == 1:
        metrics.update(next(iter(per_label.values())))
    return metrics


def _manifest_for_reference(
    *,
    reference_path: Path,
    raw_root: Path,
    workspace_root: Path,
    case_id: str | None = None,
) -> dict[str, object] | None:
    """Find matching local case provenance without guessing outside data/raw."""

    if case_id is None:
        resolved_reference = reference_path.resolve()
        resolved_raw_root = raw_root.resolve()
        try:
            relative = resolved_reference.relative_to(resolved_raw_root)
        except ValueError:
            return None
        if not relative.parts:
            return None
        case_id = relative.parts[0]
    manifest_path = workspace_root.resolve() / case_id / "input_manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"case provenance manifest is unreadable: {manifest_path}") from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"case provenance manifest must be a JSON object: {manifest_path}")
    return manifest


def _assert_benchmark_eligible(manifest: dict[str, object] | None) -> None:
    if manifest is not None and manifest.get("exclude_from_clinical_benchmarks") is True:
        raise ValueError(
            f"case {manifest.get('case_id', 'unknown')!r} is marked exclude_from_clinical_benchmarks=true; benchmark execution is refused"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", required=True, type=Path)
    reference_group = parser.add_mutually_exclusive_group(required=True)
    reference_group.add_argument("--reference", type=Path)
    reference_group.add_argument("--brats-case-id")
    parser.add_argument("--raw-root", type=Path, help="Override configured paths.raw_data")
    parser.add_argument("--label-id", action="append", type=int, default=None)
    parser.add_argument("--prediction-label-id", action="append", type=int, default=None)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--data-source", choices=("SYNTHETIC_PHANTOM", "REAL_SCAN"), default=None
    )
    args = parser.parse_args(argv)

    pipeline_config = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "pipeline.yaml").read_text(encoding="utf-8")
    )
    prediction = load_volume(args.prediction)
    configured_root = args.raw_root or Path(pipeline_config["paths"]["raw_data"])
    raw_root = configured_root if configured_root.is_absolute() else PROJECT_ROOT / configured_root
    configured_workspace = Path(pipeline_config.get("paths", {}).get("workspace", "data/workspace"))
    workspace_root = configured_workspace if configured_workspace.is_absolute() else PROJECT_ROOT / configured_workspace
    if args.brats_case_id is not None:
        brats_case = load_brats_case(
            raw_root,
            args.brats_case_id,
            segmentation_pattern=pipeline_config["brats"]["segmentation_pattern"],
        )
        reference = brats_case.volume
        case_manifest = _manifest_for_reference(
            reference_path=brats_case.segmentation_path,
            raw_root=raw_root,
            workspace_root=workspace_root,
            case_id=args.brats_case_id,
        )
        print(
            f"BraTS case {brats_case.case_id} segmentation: {brats_case.segmentation_path}\n"
            f"Observed reference label IDs: {list(brats_case.unique_label_ids)}"
        )
        if args.label_id is None:
            raise ValueError(
                "BraTS benchmarking requires explicit --label-id values; "
                f"observed IDs: {list(brats_case.unique_label_ids)}"
            )
        if args.data_source not in (None, "REAL_SCAN"):
            raise ValueError("BraTS case inputs must be tagged data_source=REAL_SCAN")
        data_source = "REAL_SCAN"
    else:
        reference = load_volume(args.reference)
        data_source = args.data_source or "SYNTHETIC_PHANTOM"
        case_manifest = _manifest_for_reference(
            reference_path=args.reference,
            raw_root=raw_root,
            workspace_root=workspace_root,
        )

    provenance = {
        key: case_manifest[key]
        for key in (
            "source_kind",
            "is_pseudo_3d",
            "single_channel_replicated",
            "exclude_from_clinical_benchmarks",
            "warnings",
        )
        if case_manifest is not None and key in case_manifest
    }
    _assert_benchmark_eligible(case_manifest)
    if provenance:
        print(f"Input provenance: {json.dumps(provenance, sort_keys=True)}")
    prediction_ids = inspect_label_ids(prediction.array)
    reference_ids = inspect_label_ids(reference.array)
    print(f"Prediction unique label IDs: {list(prediction_ids)}")
    print(f"Reference unique label IDs: {list(reference_ids)}")
    metrics = compute_metrics(
        prediction,
        reference,
        selected_reference_label_ids=args.label_id,
        selected_prediction_label_ids=args.prediction_label_id,
        data_source=data_source,
    )
    metrics.update(provenance)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
