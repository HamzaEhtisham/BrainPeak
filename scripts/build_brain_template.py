"""Build a local mirrored, tumor-free BraTS brain-shape reference template.

Only a binary envelope and non-sensitive provenance metadata are saved. Source
NIfTI volumes and tumor labels are read-only and are never copied to the output.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "DataSet" / "BraTS2020_TrainingData" / "MICCAI_BraTS2020_TrainingData"
OUTPUT_ROOT = PROJECT_ROOT / "data" / "templates"
TEMPLATE_PATH = OUTPUT_ROOT / "reference_brain_template.npz"
METADATA_PATH = OUTPUT_ROOT / "reference_brain_template_meta.json"
MAX_GRID_SIDE = 128
MIN_MIDLINE_MARGIN_MM = 10.0


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz.tmp", delete=False) as handle:
        temporary = Path(handle.name)
        np.savez_compressed(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _atomic_json(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, suffix=".json.tmp", delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _candidate(case_dir: Path) -> tuple[np.ndarray, tuple[float, float, float], dict[str, object]] | None:
    case_id = case_dir.name
    paths = {key: case_dir / f"{case_id}_{key}.nii" for key in ("t1", "t1ce", "t2", "flair", "seg")}
    if not all(path.is_file() for path in paths.values()):
        return None
    images = {key: nib.load(str(path)) for key, path in paths.items()}
    reference = images["t1"]
    affine = np.asarray(reference.affine, dtype=np.float64)
    if affine.shape != (4, 4) or not np.isfinite(affine).all() or abs(float(np.linalg.det(affine[:3, :3]))) < 1e-8:
        return None
    shape = tuple(int(value) for value in reference.shape)
    if len(shape) != 3 or any(tuple(int(value) for value in image.shape) != shape for image in images.values()):
        return None
    for image in images.values():
        other = np.asarray(image.affine, dtype=np.float64)
        if not np.isfinite(other).all() or not np.allclose(affine, other, atol=1e-4, rtol=0.0):
            return None
    spacing_xyz = np.linalg.norm(affine[:3, :3], axis=0)
    directions = affine[:3, :3] / spacing_xyz[None, :]
    if not np.allclose(directions.T @ directions, np.eye(3), atol=1e-3, rtol=0.0):
        return None
    lr_axis = int(np.argmax(np.abs(affine[0, :3])))
    if abs(float(affine[0, lr_axis])) / float(spacing_xyz[lr_axis]) < 0.95:
        return None

    t1 = np.asanyarray(reference.dataobj)
    seg = np.asanyarray(images["seg"].dataobj)
    if not np.isfinite(t1).all() or not np.isfinite(seg).all():
        return None
    brain = t1 > 0
    occupied_lr = np.flatnonzero(np.any(brain, axis=tuple(axis for axis in range(3) if axis != lr_axis)))
    if occupied_lr.size < 20:
        return None
    midline_voxel = (float(occupied_lr[0]) + float(occupied_lr[-1])) / 2.0
    tumor_voxels = np.argwhere(seg > 0)
    if not tumor_voxels.size:
        return None
    tumor_lr_indices = tumor_voxels[:, lr_axis]
    distance_mm = np.abs(tumor_lr_indices - midline_voxel) * float(spacing_xyz[lr_axis])
    if float(distance_mm.min()) < MIN_MIDLINE_MARGIN_MM:
        return None
    low_index_tumor_count = int(np.count_nonzero(tumor_lr_indices < midline_voxel))
    high_index_tumor_count = int(np.count_nonzero(tumor_lr_indices > midline_voxel))
    if low_index_tumor_count == 0:
        healthy_side = "low_index"
    elif high_index_tumor_count == 0:
        healthy_side = "high_index"
    else:
        return None

    # Convert source voxel order (x,y,z) to the runtime volume convention (z,y,x).
    brain_zyx = brain.transpose(2, 1, 0)
    lr_zyx_axis = 2 - lr_axis
    if lr_zyx_axis != 2:
        return None
    split_low = int(np.floor(midline_voxel))
    split_high = int(np.ceil(midline_voxel))
    if healthy_side == "low_index":
        half = brain_zyx[..., : split_low + 1][..., ::-1]
    else:
        half = brain_zyx[..., split_high:]
    if not np.any(half):
        return None

    # Keep a small exterior crop margin while preserving the exact medial cut.
    coordinates = np.argwhere(half)
    z0, y0 = np.maximum(coordinates.min(axis=0)[:2] - 4, 0)
    z1, y1 = np.minimum(coordinates.max(axis=0)[:2] + 5, np.asarray(half.shape[:2]))
    x1 = min(int(coordinates[:, 2].max()) + 5, half.shape[2])
    half = half[int(z0):int(z1), int(y0):int(y1), :x1]
    source_spacing_zyx = (float(spacing_xyz[2]), float(spacing_xyz[1]), float(spacing_xyz[0]))
    full_extent = np.asarray(half.shape, dtype=np.float64) * np.asarray(source_spacing_zyx)
    full_extent[2] *= 2.0
    target_spacing = max(1.5, float(np.max(full_extent)) / MAX_GRID_SIDE)
    zoom = np.asarray(source_spacing_zyx, dtype=np.float64) / target_spacing
    half_resampled = ndimage.zoom(half.astype(np.uint8), zoom, order=0, mode="constant", cval=0, prefilter=False) > 0
    if min(half_resampled.shape) < 2:
        return None
    mirrored = np.concatenate((half_resampled[..., ::-1], half_resampled), axis=2)
    mirrored = ndimage.binary_closing(mirrored, structure=ndimage.generate_binary_structure(3, 1), iterations=1)
    mirrored = ndimage.binary_fill_holes(mirrored)
    mirrored &= mirrored[..., ::-1]
    labeled, component_count = ndimage.label(mirrored, structure=ndimage.generate_binary_structure(3, 3))
    if component_count != 1:
        sizes = np.bincount(labeled.ravel())
        sizes[0] = 0
        mirrored = labeled == int(np.argmax(sizes))
        mirrored &= mirrored[..., ::-1]
        mirrored = ndimage.binary_fill_holes(mirrored)
        mirrored &= mirrored[..., ::-1]
        labeled, component_count = ndimage.label(mirrored, structure=ndimage.generate_binary_structure(3, 3))
    if component_count != 1 or not np.any(mirrored):
        return None
    hole_count = int(np.count_nonzero(ndimage.binary_fill_holes(mirrored) & ~mirrored))
    if hole_count:
        return None
    symmetry_intersection = int(np.count_nonzero(mirrored & mirrored[..., ::-1]))
    symmetry_union = int(np.count_nonzero(mirrored | mirrored[..., ::-1]))
    symmetry_iou = symmetry_intersection / max(symmetry_union, 1)
    if symmetry_iou < 0.999:
        return None
    spacing_zyx = (target_spacing, target_spacing, target_spacing)
    verification = {
        "source_case_id": case_id,
        "healthy_hemisphere": healthy_side,
        "source_nifti_shape_xyz": list(shape),
        "source_affine": affine.tolist(),
        "source_spacing_mm_xyz": [float(value) for value in spacing_xyz],
        "midline_voxel_index": midline_voxel,
        "midline_axis_voxel_xyz": lr_axis,
        "minimum_tumor_distance_from_midline_mm": float(distance_mm.min()),
        "tumor_voxels_in_healthy_hemisphere": 0,
        "tumor_voxels_within_midline_margin": 0,
        "tumor_voxels_total": int(tumor_voxels.shape[0]),
        "symmetry_iou": symmetry_iou,
        "connected_components": int(component_count),
        "interior_holes_after_fill": hole_count,
        "template_grid_shape_zyx": [int(value) for value in mirrored.shape],
        "template_spacing_mm_zyx": list(spacing_zyx),
        "template_voxels": int(np.count_nonzero(mirrored)),
        "bounding_box_voxels_zyx": [int(value) for value in (np.argwhere(mirrored).max(axis=0) - np.argwhere(mirrored).min(axis=0) + 1)],
    }
    return mirrored.astype(np.uint8), spacing_zyx, verification


def main() -> None:
    if not DATASET_ROOT.is_dir():
        raise SystemExit(f"BraTS training directory not found: {DATASET_ROOT}")
    selected = None
    for case_dir in sorted(DATASET_ROOT.glob("BraTS20_Training_*")):
        result = _candidate(case_dir)
        if result is not None:
            selected = result
            break
    if selected is None:
        raise SystemExit("No case met the strict geometry, unilateral tumor, and 10 mm midline-margin checks; no template was written.")
    mask, spacing, verification = selected
    metadata: dict[str, object] = {
        "template_guided": True,
        "template_source": (
            f"{verification['source_case_id']}; mirrored {verification['healthy_hemisphere']} healthy hemisphere"
        ),
        "template_method": "binary T1 nonzero envelope from a seg-verified tumor-free hemisphere, mirrored across the midsagittal plane and resampled to isotropic spacing",
        "source_case_verification": verification,
        "disclaimer": "Mirrored healthy-hemisphere shape template derived locally from BraTS 2020; not clinical atlas data and not any patient's tumor anatomy. No patient intensities or tumor labels are stored.",
        "mask_encoding": "binary",
        "mask_shape_zyx": [int(value) for value in mask.shape],
        "spacing_mm_zyx": list(spacing),
    }
    _atomic_npz(TEMPLATE_PATH, mask_zyx=mask, spacing_mm_zyx=np.asarray(spacing, dtype=np.float32))
    _atomic_json(METADATA_PATH, metadata)
    print(json.dumps({"template_path": str(TEMPLATE_PATH), "metadata_path": str(METADATA_PATH), "template_size_bytes": TEMPLATE_PATH.stat().st_size, **verification}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
