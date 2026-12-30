"""Explicit local BraTS segmentation discovery and label validation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.core.io_utils import ImageVolume, load_volume


@dataclass(frozen=True, slots=True)
class BraTSCase:
    """A locally provided case segmentation and its observed integer labels."""

    case_id: str
    segmentation_path: Path
    volume: ImageVolume
    unique_label_ids: tuple[int, ...]


def inspect_label_ids(array: np.ndarray) -> tuple[int, ...]:
    """Return observed labels after validating a categorical segmentation."""

    values = np.asarray(array)
    if values.size == 0:
        raise ValueError("segmentation volume is empty")
    if not np.issubdtype(values.dtype, np.number):
        raise ValueError(f"segmentation labels must be numeric; received {values.dtype}")
    if not np.all(np.isfinite(values)):
        raise ValueError("segmentation labels must be finite")
    if not np.all(values == np.floor(values)):
        raise ValueError("segmentation labels must be integers")
    if np.any(values < 0):
        raise ValueError("segmentation labels must be non-negative")
    return tuple(int(value) for value in np.unique(values))


def load_brats_case(
    raw_root: str | Path,
    case_id: str,
    *,
    segmentation_pattern: str,
) -> BraTSCase:
    """Load one user-placed case segmentation without guessing its filename.

    The configured glob is applied only within ``raw_root/case_id``. Exactly one
    file must match; missing and ambiguous matches are reported instead of
    silently choosing a candidate. No dataset or model files are downloaded.
    """

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", case_id) or case_id in {".", ".."}:
        raise ValueError("case_id must be a single safe directory name")
    pattern_path = Path(segmentation_pattern)
    if pattern_path.is_absolute() or ".." in pattern_path.parts:
        raise ValueError("segmentation_pattern must be a relative glob inside the case directory")
    if not segmentation_pattern:
        raise ValueError("segmentation_pattern must not be empty")

    case_directory = Path(raw_root).resolve() / case_id
    if not case_directory.is_dir():
        raise FileNotFoundError(f"BraTS case directory does not exist: {case_directory}")
    matches = sorted(path for path in case_directory.glob(segmentation_pattern) if path.is_file())
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one segmentation matching {segmentation_pattern!r} in "
            f"{case_directory}; found {len(matches)}: {[str(path) for path in matches]}"
        )

    segmentation_path = matches[0]
    volume = load_volume(segmentation_path)
    label_ids = inspect_label_ids(volume.array)
    return BraTSCase(
        case_id=case_id,
        segmentation_path=segmentation_path,
        volume=volume,
        unique_label_ids=label_ids,
    )
