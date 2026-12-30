"""Local volume I/O with preserved spatial metadata and explicit boundaries.

Internal arrays use ``(z, y, x)`` order and spatial metadata uses millimeters,
origin coordinates, and a row-major direction matrix whose columns follow that
same ``(z, y, x)`` voxel-axis order. NIfTI and NRRD are converted to LPS on
load; DICOM is already expressed in LPS. DICOM writing is intentionally not
implemented because a safe series writer needs acquisition-specific policy.
"""

from __future__ import annotations

import importlib.util
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .schemas import ImageMetadata


class ImageIOError(RuntimeError):
    """Base error for image I/O failures."""


class MissingOptionalDependencyError(ImageIOError):
    """Raised when a clinical format needs a package not installed locally."""


class UnsupportedImageFormatError(ImageIOError):
    """Raised for formats not supported by the local adapter."""


@dataclass(slots=True)
class ImageVolume:
    """A 3-D NumPy image and the metadata needed to interpret it."""

    array: np.ndarray
    metadata: ImageMetadata

    def __post_init__(self) -> None:
        if self.array.ndim != 3:
            raise ValueError(f"ImageVolume requires a 3-D array; received ndim={self.array.ndim}")
        if tuple(self.array.shape) != tuple(self.metadata.shape):
            raise ValueError(
                "Image shape does not match metadata shape: "
                f"{tuple(self.array.shape)} != {tuple(self.metadata.shape)}"
            )
        if not np.issubdtype(self.array.dtype, np.number):
            raise TypeError(f"ImageVolume requires a numeric array; received dtype={self.array.dtype}")


def save_npz_volume(path: str | Path, volume: ImageVolume) -> Path:
    """Persist a volume and its spatial metadata in a compressed NPZ file."""

    destination = Path(path)
    if destination.suffix.lower() != ".npz":
        raise ValueError("save_npz_volume requires a destination ending in .npz")
    destination.parent.mkdir(parents=True, exist_ok=True)
    metadata_json = json.dumps(volume.metadata.model_dump(mode="json"), sort_keys=True)
    np.savez_compressed(destination, image=volume.array, metadata_json=np.array(metadata_json))
    return destination


def load_npz_volume(path: str | Path) -> ImageVolume:
    """Load a Phase 1 NPZ artifact and verify its metadata integrity."""

    source = Path(path)
    if source.suffix.lower() != ".npz":
        raise ValueError("load_npz_volume requires a source ending in .npz")
    if not source.is_file():
        raise FileNotFoundError(source)
    with np.load(source, allow_pickle=False) as archive:
        if "image" not in archive or "metadata_json" not in archive:
            raise ImageIOError("NPZ volume must contain image and metadata_json arrays")
        array = np.asarray(archive["image"])
        raw_metadata = archive["metadata_json"].item()
        if not isinstance(raw_metadata, str):
            raise ImageIOError("metadata_json must contain a JSON string")
        metadata = ImageMetadata.model_validate(json.loads(raw_metadata))
    return ImageVolume(array=array, metadata=metadata)


def _missing_dependency_message(format_name: str, package: str) -> str:
    return (
        f"{format_name} input requires the optional local package '{package}'. "
        f"Install it with: python -m pip install {package}. "
        "No cloud call or model download was attempted."
    )


def _require_package(module_name: str, format_name: str, package_name: str) -> None:
    if importlib.util.find_spec(module_name) is None:
        raise MissingOptionalDependencyError(_missing_dependency_message(format_name, package_name))


def _lps_to_ras() -> np.ndarray:
    return np.diag((-1.0, -1.0, 1.0))


def _nifti_affine_lps(affine_ras: np.ndarray) -> np.ndarray:
    affine = np.asarray(affine_ras, dtype=np.float64)
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ImageIOError("NIfTI affine must be a finite 4x4 matrix")
    return _lps_to_ras() @ affine[:3, :]


def _load_nifti(source: Path) -> ImageVolume:
    _require_package("nibabel", "NIfTI", "nibabel")
    import nibabel as nib

    image = nib.load(str(source), mmap=False)
    if len(image.shape) != 3:
        raise ImageIOError(f"NIfTI volume must be 3-D; received shape={image.shape}")
    affine_lps = _nifti_affine_lps(image.affine)
    affine_axes = affine_lps[:3, :3][:, (2, 1, 0)]
    spacing_zyx = np.linalg.norm(affine_axes, axis=0)
    if not np.isfinite(spacing_zyx).all() or np.any(spacing_zyx <= 0):
        raise ImageIOError("NIfTI affine contains an invalid voxel spacing")
    directions_zyx = affine_axes / spacing_zyx
    array_zyx = np.asarray(image.get_fdata(dtype=np.float32)).transpose(2, 1, 0)
    metadata = ImageMetadata(
        shape=array_zyx.shape,
        spacing_mm=tuple(float(value) for value in spacing_zyx),
        origin_mm=tuple(float(value) for value in affine_lps[:3, 3]),
        direction=tuple(float(value) for value in directions_zyx.ravel()),
        coordinate_system="LPS",
        source_path=str(source.resolve()),
    )
    return ImageVolume(array=array_zyx, metadata=metadata)


def _metadata_lps(metadata: ImageMetadata) -> tuple[np.ndarray, np.ndarray]:
    direction = np.asarray(metadata.direction, dtype=np.float64).reshape((3, 3))
    origin = np.asarray(metadata.origin_mm, dtype=np.float64)
    if metadata.coordinate_system.upper() == "LPS":
        return direction, origin
    if metadata.coordinate_system.upper() == "RAS":
        converter = _lps_to_ras()
        return converter @ direction, converter @ origin
    raise ImageIOError(
        f"Cannot convert coordinate system {metadata.coordinate_system!r}; expected LPS or RAS"
    )


def _save_nifti(destination: Path, volume: ImageVolume) -> Path:
    _require_package("nibabel", "NIfTI", "nibabel")
    import nibabel as nib

    direction_lps, origin_lps = _metadata_lps(volume.metadata)
    spacing_xyz = np.asarray(volume.metadata.spacing_mm, dtype=np.float64)[::-1]
    direction_xyz = direction_lps[:, ::-1]
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = _lps_to_ras() @ direction_xyz @ np.diag(spacing_xyz)
    affine[:3, 3] = _lps_to_ras() @ origin_lps
    array_xyz = volume.array.transpose(2, 1, 0)
    destination.parent.mkdir(parents=True, exist_ok=True)
    nifti = nib.Nifti1Image(array_xyz, affine)
    nifti.header.set_xyzt_units(xyz="mm")
    nib.save(nifti, str(destination))
    return destination


def _nrrd_coordinate_converter(space: str) -> tuple[str, np.ndarray]:
    normalized = space.strip().lower()
    if normalized in {"left-posterior-superior", "lps"}:
        return "LPS", np.eye(3, dtype=np.float64)
    if normalized in {"right-anterior-superior", "ras"}:
        return "LPS", _lps_to_ras()
    raise ImageIOError(
        f"NRRD space {space!r} is unsupported; only LPS and RAS physical spaces are accepted"
    )


def _unit_to_mm(unit: str) -> float:
    normalized = unit.strip().lower()
    factors = {"mm": 1.0, "millimeter": 1.0, "millimeters": 1.0, "cm": 10.0, "m": 1000.0}
    try:
        return factors[normalized]
    except KeyError as exc:
        raise ImageIOError(f"NRRD spatial unit {unit!r} is not a supported physical length unit") from exc


def _load_nrrd(source: Path) -> ImageVolume:
    _require_package("nrrd", "NRRD", "pynrrd")
    import nrrd

    array_xyz, header = nrrd.read(str(source), index_order="F")
    if array_xyz.ndim != 3:
        raise ImageIOError(f"NRRD volume must be 3-D; received ndim={array_xyz.ndim}")
    if "space directions" not in header or "space origin" not in header or "space" not in header:
        raise ImageIOError("NRRD header must declare space, space directions, and space origin")
    directions_by_axis = np.asarray(header["space directions"], dtype=np.float64)
    origin = np.asarray(header["space origin"], dtype=np.float64)
    if directions_by_axis.shape != (3, 3) or origin.shape != (3,):
        raise ImageIOError("NRRD spatial vectors must describe exactly three axes")
    if not np.isfinite(directions_by_axis).all() or not np.isfinite(origin).all():
        raise ImageIOError("NRRD spatial metadata must be finite")
    units = header.get("space units")
    if not isinstance(units, (tuple, list)) or len(units) != 3:
        raise ImageIOError("NRRD space units must be declared for all three spatial axes")
    unit_factors = np.asarray([_unit_to_mm(str(unit)) for unit in units], dtype=np.float64)
    directions_by_axis *= unit_factors[None, :]
    origin *= unit_factors
    spacing_xyz = np.linalg.norm(directions_by_axis, axis=1)
    if np.any(spacing_xyz <= 0):
        raise ImageIOError("NRRD space directions contain a zero-length voxel axis")
    coordinate_system, converter = _nrrd_coordinate_converter(str(header["space"]))
    direction_xyz = converter @ (directions_by_axis.T / spacing_xyz)
    origin_lps = converter @ origin
    array_zyx = np.asarray(array_xyz).transpose(2, 1, 0)
    metadata = ImageMetadata(
        shape=array_zyx.shape,
        spacing_mm=tuple(float(value) for value in spacing_xyz[::-1]),
        origin_mm=tuple(float(value) for value in origin_lps),
        direction=tuple(float(value) for value in direction_xyz[:, ::-1].ravel()),
        coordinate_system=coordinate_system,
        source_path=str(source.resolve()),
    )
    return ImageVolume(array=array_zyx, metadata=metadata)


def _save_nrrd(destination: Path, volume: ImageVolume) -> Path:
    _require_package("nrrd", "NRRD", "pynrrd")
    import nrrd

    direction_lps, origin_lps = _metadata_lps(volume.metadata)
    spacing_xyz = np.asarray(volume.metadata.spacing_mm, dtype=np.float64)[::-1]
    directions_by_axis = (direction_lps[:, ::-1] @ np.diag(spacing_xyz)).T
    header = {
        "space": "left-posterior-superior",
        "space directions": directions_by_axis,
        "space origin": origin_lps,
        "space units": ["mm", "mm", "mm"],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    nrrd.write(str(destination), volume.array.transpose(2, 1, 0), header, index_order="F")
    return destination


def _read_dicom_dataset(path: Path) -> Any:
    _require_package("pydicom", "DICOM", "pydicom")
    import pydicom

    return pydicom.dcmread(str(path), force=False)


def _load_dicom_series(source: Path) -> ImageVolume:
    _require_package("pydicom", "DICOM", "pydicom")
    from pydicom.errors import InvalidDicomError
    from pydicom.misc import is_dicom

    if source.is_file():
        candidates = [path for path in source.parent.iterdir() if path.is_file()]
        target_dataset = _read_dicom_dataset(source)
        series_uid = getattr(target_dataset, "SeriesInstanceUID", None)
        if series_uid is None:
            raise ImageIOError("DICOM input is missing SeriesInstanceUID")
    else:
        candidates = [path for path in source.rglob("*") if path.is_file() and is_dicom(path)]
        series_uid = None
    datasets = []
    for path in candidates:
        try:
            dataset = _read_dicom_dataset(path)
        except (InvalidDicomError, OSError):
            continue
        if not hasattr(dataset, "PixelData") or not hasattr(dataset, "ImagePositionPatient"):
            continue
        if series_uid is not None and getattr(dataset, "SeriesInstanceUID", None) != series_uid:
            continue
        datasets.append((path, dataset))
    if not datasets:
        raise ImageIOError(f"No readable image slices found in DICOM source: {source}")
    series_uids = {str(getattr(dataset, "SeriesInstanceUID", "")) for _, dataset in datasets}
    if len(series_uids) != 1:
        raise ImageIOError("DICOM directory contains multiple series; select a single-series directory")

    first = datasets[0][1]
    if not all(hasattr(first, attribute) for attribute in ("ImageOrientationPatient", "PixelSpacing")):
        raise ImageIOError("DICOM series must declare ImageOrientationPatient and PixelSpacing")
    orientation = np.asarray(first.ImageOrientationPatient, dtype=np.float64)
    if orientation.shape != (6,) or not np.isfinite(orientation).all():
        raise ImageIOError("DICOM ImageOrientationPatient must contain six finite values")
    column_direction = orientation[:3]
    row_direction = orientation[3:]
    normal = np.cross(column_direction, row_direction)
    normal_length = float(np.linalg.norm(normal))
    if not math.isclose(normal_length, 1.0, rel_tol=1e-4, abs_tol=1e-4):
        raise ImageIOError("DICOM orientation vectors must be orthonormal")
    normal /= normal_length
    pixel_spacing = np.asarray(first.PixelSpacing, dtype=np.float64)
    if pixel_spacing.shape != (2,) or not np.isfinite(pixel_spacing).all() or np.any(pixel_spacing <= 0):
        raise ImageIOError("DICOM PixelSpacing must contain two positive finite values")

    ordered: list[tuple[float, Any]] = []
    reference_shape = tuple(int(value) for value in first.pixel_array.shape)
    for _, dataset in datasets:
        if not np.allclose(dataset.ImageOrientationPatient, orientation, atol=1e-5):
            raise ImageIOError("DICOM series has inconsistent slice orientations")
        if not np.allclose(dataset.PixelSpacing, pixel_spacing, rtol=1e-5, atol=1e-5):
            raise ImageIOError("DICOM series has inconsistent in-plane spacing")
        pixels = np.asarray(dataset.pixel_array)
        if pixels.ndim != 2 or tuple(pixels.shape) != reference_shape:
            raise ImageIOError("Only single-frame, equally-sized 2-D DICOM slices are supported")
        position = np.asarray(dataset.ImagePositionPatient, dtype=np.float64)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ImageIOError("DICOM ImagePositionPatient must contain three finite values")
        ordered.append((float(np.dot(position, normal)), dataset))

    ordered.sort(key=lambda item: item[0])
    projected_positions = np.asarray([item[0] for item in ordered], dtype=np.float64)
    if projected_positions.size > 1:
        slice_steps = np.diff(projected_positions)
        if np.any(slice_steps <= 0):
            raise ImageIOError("DICOM series contains duplicate or reversed slice positions")
        slice_spacing = float(np.median(slice_steps))
        if not np.allclose(slice_steps, slice_spacing, rtol=1e-3, atol=1e-3):
            raise ImageIOError("DICOM series has irregular slice spacing")
    else:
        slice_spacing = float(
            getattr(ordered[0][1], "SpacingBetweenSlices", getattr(ordered[0][1], "SliceThickness", 0.0))
        )
        if not math.isfinite(slice_spacing) or slice_spacing <= 0:
            raise ImageIOError("Single-slice DICOM input must declare positive SliceThickness or SpacingBetweenSlices")

    slices = []
    for _, dataset in ordered:
        pixels = np.asarray(dataset.pixel_array, dtype=np.float32)
        slope = float(getattr(dataset, "RescaleSlope", 1.0))
        intercept = float(getattr(dataset, "RescaleIntercept", 0.0))
        slices.append(pixels * slope + intercept)
    array_zyx = np.stack(slices, axis=0)
    origin_lps = np.asarray(ordered[0][1].ImagePositionPatient, dtype=np.float64)
    direction_zyx = np.column_stack((normal, row_direction, column_direction))
    metadata = ImageMetadata(
        shape=array_zyx.shape,
        spacing_mm=(slice_spacing, float(pixel_spacing[0]), float(pixel_spacing[1])),
        origin_mm=tuple(float(value) for value in origin_lps),
        direction=tuple(float(value) for value in direction_zyx.ravel()),
        coordinate_system="LPS",
        modality=str(getattr(first, "Modality", "MR")),
        sequence=str(getattr(first, "SeriesDescription", "")) or None,
        source_path=str(source.resolve()),
    )
    return ImageVolume(array=array_zyx, metadata=metadata)


def load_volume(path: str | Path) -> ImageVolume:
    """Load a local NPZ, NIfTI, NRRD, or single-series DICOM volume."""

    source = Path(path)
    if source.suffix.lower() == ".npz":
        return load_npz_volume(source)
    suffixes = [suffix.lower() for suffix in source.suffixes]
    if ".nii" in suffixes:
        return _load_nifti(source)
    if source.suffix.lower() in {".nrrd", ".nhdr"}:
        return _load_nrrd(source)
    if source.is_dir() or source.suffix.lower() in {".dcm", ".dicom"}:
        return _load_dicom_series(source)
    raise UnsupportedImageFormatError(f"Unsupported image format: {source}")


def save_volume(path: str | Path, volume: ImageVolume) -> Path:
    """Save NPZ, NIfTI, or NRRD data while retaining spatial metadata."""

    destination = Path(path)
    suffixes = [suffix.lower() for suffix in destination.suffixes]
    if destination.suffix.lower() == ".npz":
        return save_npz_volume(destination, volume)
    if ".nii" in suffixes:
        return _save_nifti(destination, volume)
    if destination.suffix.lower() in {".nrrd", ".nhdr"}:
        return _save_nrrd(destination, volume)
    raise UnsupportedImageFormatError(
        "Supported output formats are .npz, .nii/.nii.gz, and .nrrd/.nhdr; DICOM series writing is not enabled."
    )
