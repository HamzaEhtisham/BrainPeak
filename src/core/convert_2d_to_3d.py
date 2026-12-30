"""Deterministic conversion of 2-D images into explicitly tagged NIfTI cases.

A single-image conversion is synthetic pseudo-3D and must not be interpreted as
real anatomy. Multi-slice image stacks remain distinguishable by provenance and
carry assumed-spacing warnings. All output is written and verified through the
project's local NIfTI I/O adapter.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import warnings
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import numpy as np
from PIL import Image, UnidentifiedImageError
from scipy import ndimage

from src.core.case_upload import (
    CaseUploadError,
    IncomingFile,
    safe_upload_filename,
    stream_upload_file,
    validate_case_id,
)
from src.core.io_utils import ImageVolume, load_volume, save_npz_volume, save_volume
from src.core.schemas import ImageMetadata

_MODALITIES = ("t1", "t1ce", "t2", "flair")
_ALLOWED_IMAGE_FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}
_PSEUDO_3D_WARNING = (
    "SYNTHETIC PSEUDO-3D VOLUME generated from a single 2D image for pipeline "
    "testing/demo only. Z-axis depth, cm³ volume, and RANO 2.0 mm metrics are "
    "NOT real patient anatomy and MUST NOT be used for clinical validation or diagnosis."
)
_STACK_WARNING = (
    "CONVERTED FROM 2D IMAGE STACK. User-assumed spacing and image bit-depth "
    "caveats apply; confirm the source stack and spacing before interpretation."
)
_ELLIPSOIDAL_WARNING = (
    "SYNTHETIC PSEUDO-3D VOLUME (Ellipsoidal Symmetry Prior) from a single 2D image. "
    "Z-axis depth is geometrically assumed from the 2D contour — NOT measured MRI "
    "anatomy, volume (cm³), or RANO 2.0 clinical data."
)
_ELLIPSOIDAL_MODALITIES_WARNING = (
    "SYNTHETIC PSEUDO-3D VOLUME (Ellipsoidal Symmetry Prior) from four separate 2D modality images. "
    "Each modality receives an independent contour-derived Z prior; none contains measured MRI depth. "
    "The output must not be treated as real anatomy, clinical volume, or RANO 2.0 data."
)


def _natural_sort_key(value: str) -> tuple[object, ...]:
    return tuple(int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", value))


def _validate_image_extension(filename: str) -> None:
    suffix = ".jpeg" if filename.lower().endswith(".jpeg") else Path(filename).suffix.lower()
    if suffix not in _ALLOWED_IMAGE_FORMATS:
        raise CaseUploadError(f"image {filename!r} must use .jpg, .jpeg, or .png")


def _png_bit_depth(path: Path) -> int:
    try:
        with path.open("rb") as source:
            header = source.read(26)
    except OSError as exc:
        raise CaseUploadError(f"could not read image header: {exc}") from exc
    if header.startswith(b"\x89PNG\r\n\x1a\n") and len(header) >= 26:
        return int(header[24])
    return 8


def _preview_grid(grayscale: np.ndarray, min_dimension: int, max_working_side_px: int) -> np.ndarray:
    height, width = grayscale.shape
    working = grayscale.astype(np.float32, copy=False)
    scale = min(1.0, max_working_side_px / max(width, height))
    if scale < 1.0 and min(width, height) * scale >= min_dimension:
        working_width = max(min_dimension, round(width * scale))
        working_height = max(min_dimension, round(height * scale))
        working = np.asarray(
            Image.fromarray(working, mode="F").resize(
                (working_width, working_height), Image.Resampling.LANCZOS
            ),
            dtype=np.float32,
        ).copy()

    return working


def image_preview_masks(image: np.ndarray, output_shape: tuple[int, int], min_dimension: int,
                        max_side: int) -> tuple[np.ndarray, np.ndarray]:
    """Locate the same bright region before projecting to either display resolution."""
    grid = _preview_grid(image, min_dimension, max_side)
    foreground, _, _, _ = _foreground_contour(grid)
    region = _prominent_bright_region(grid, foreground)

    def project(mask: np.ndarray) -> np.ndarray:
        if mask.shape == output_shape:
            return mask
        return np.asarray(Image.fromarray(mask).resize(output_shape[::-1], Image.Resampling.NEAREST), dtype=bool)

    return project(foreground), project(region)


def _decode_image(
    path: Path,
    filename: str,
    *,
    min_dimension: int,
    max_pixels: int,
    max_working_side_px: int,
) -> tuple[np.ndarray, dict[str, object]]:
    _validate_image_extension(filename)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as probe:
                image_format = probe.format
                color_mode = probe.mode
                width, height = probe.size
                if width < min_dimension or height < min_dimension:
                    raise CaseUploadError(
                        f"image {filename!r} is {width}x{height}px; both dimensions must be at least {min_dimension}px"
                    )
                if width * height > max_pixels:
                    raise CaseUploadError(
                        f"image {filename!r} contains {width * height} pixels, exceeding configured limit {max_pixels}",
                        status_code=400,
                    )
                probe.verify()
            with Image.open(path) as image:
                image.load()
                if image_format not in {"JPEG", "PNG"}:
                    raise CaseUploadError(f"{filename!r} does not contain a JPEG or PNG image")
                expected_format = _ALLOWED_IMAGE_FORMATS[
                    ".jpeg" if filename.lower().endswith(".jpeg") else Path(filename).suffix.lower()
                ]
                if image_format != expected_format:
                    raise CaseUploadError(
                        f"image extension/content mismatch for {filename!r}: extension expects {expected_format}, decoded {image_format}"
                    )
                bit_depth = _png_bit_depth(path) if image_format == "PNG" else 8
                if image_format == "PNG" and bit_depth == 16 and color_mode in {"I", "I;16", "I;16B", "I;16L"}:
                    grayscale = np.asarray(image, dtype=np.float32)
                elif image_format == "PNG" and bit_depth == 16 and color_mode in {"RGB", "RGBA"}:
                    raise CaseUploadError(
                        f"16-bit color PNG {filename!r} cannot be losslessly converted to grayscale by the installed Pillow decoder; export a 16-bit grayscale PNG or 8-bit RGB/RGBA image"
                    )
                elif color_mode in {"RGBA", "LA"} or "transparency" in image.info:
                    rgba = image.convert("RGBA")
                    black_background = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
                    grayscale = np.asarray(Image.alpha_composite(black_background, rgba).convert("L"), dtype=np.float32)
                else:
                    grayscale = np.asarray(image.convert("L"), dtype=np.float32)
    except CaseUploadError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise CaseUploadError(f"image {filename!r} is corrupt or unsafe: {exc}") from exc
    if grayscale.ndim != 2 or grayscale.size == 0 or not np.isfinite(grayscale).all():
        raise CaseUploadError(f"image {filename!r} did not decode to a finite grayscale 2-D array")

    working = _preview_grid(grayscale, min_dimension, max_working_side_px)
    return working, {
        "width_px": int(width),
        "height_px": int(height),
        "original_dimensions_px": {"width_px": int(width), "height_px": int(height)},
        "working_width_px": int(working.shape[1]),
        "working_height_px": int(working.shape[0]),
        "working_dimensions_px": {"width_px": int(working.shape[1]), "height_px": int(working.shape[0])},
        "auto_downsampled": bool(working.shape != grayscale.shape),
        "downsampled_for_cpu": bool(working.shape != grayscale.shape),
        "original_format": image_format,
        "original_color_mode": color_mode,
        "original_bit_depth": int(bit_depth),
    }


def _spacing_tuple(
    spacing_x_mm: float | None,
    spacing_y_mm: float | None,
    spacing_z_mm: float | None,
    config: Mapping[str, Any],
) -> tuple[float, float, float]:
    defaults = config["default_spacing_mm"]
    if not isinstance(defaults, (tuple, list)) or len(defaults) != 3:
        raise CaseUploadError("convert_2d_to_3d.default_spacing_mm must contain [dx, dy, dz]", status_code=500)
    spacing = (
        float(defaults[0] if spacing_x_mm is None else spacing_x_mm),
        float(defaults[1] if spacing_y_mm is None else spacing_y_mm),
        float(defaults[2] if spacing_z_mm is None else spacing_z_mm),
    )
    try:
        lower = float(config["min_spacing_mm"])
        upper = float(config["max_spacing_mm"])
    except (KeyError, TypeError, ValueError) as exc:
        raise CaseUploadError("conversion spacing configuration is invalid", status_code=500) from exc
    if not all(math.isfinite(value) and lower <= value <= upper for value in spacing):
        raise CaseUploadError(f"spacing [dx, dy, dz] must be finite and within {lower}–{upper} mm")
    return spacing


def _pseudo_volume(image: np.ndarray, depth: int, extrusion_mode: str, sigma_fraction: float) -> np.ndarray:
    if extrusion_mode == "constant_slab":
        result = np.zeros((depth, *image.shape), dtype=np.float32)
        result[1:-1] = image
        result[depth // 2] = image
        return result
    if extrusion_mode != "gaussian_taper":
        raise CaseUploadError("extrusion_mode must be gaussian_taper or constant_slab")
    sigma = max(depth * sigma_fraction, np.finfo(np.float32).eps)
    z = np.arange(depth, dtype=np.float32)
    center = depth // 2
    weights = np.exp(-((z - center) ** 2) / (2.0 * sigma**2)).astype(np.float32)
    result = weights[:, None, None] * image[None, :, :]
    result[center] = image
    return result.astype(np.float32, copy=False)


def _otsu_normalized_threshold(values: np.ndarray) -> float:
    histogram, edges = np.histogram(values, bins=256, range=(0.0, 1.0))
    histogram = histogram.astype(np.float64)
    total = histogram.sum()
    if total <= 0:
        return 1.0
    probabilities = histogram / total
    means = (edges[:-1] + edges[1:]) / 2.0
    cumulative_probability = np.cumsum(probabilities)
    cumulative_mean = np.cumsum(probabilities * means)
    global_mean = cumulative_mean[-1]
    denominator = cumulative_probability * (1.0 - cumulative_probability)
    scores = np.zeros_like(denominator)
    valid = denominator > 0
    scores[valid] = (global_mean * cumulative_probability[valid] - cumulative_mean[valid]) ** 2 / denominator[valid]
    return float(edges[int(np.argmax(scores)) + 1])


def _fallback_foreground(height: int, width: int) -> np.ndarray:
    center_y = (height - 1) / 2.0
    center_x = (width - 1) / 2.0
    radius = max(1.0, min(height, width) * 0.38)
    y, x = np.ogrid[:height, :width]
    return ((y - center_y) / radius) ** 2 + ((x - center_x) / radius) ** 2 <= 1.0


def _foreground_contour(image: np.ndarray) -> tuple[np.ndarray, dict[str, float], dict[str, float], bool]:
    """Estimate a broad foreground contour for a geometric prior, not a tumor mask."""

    values = np.asarray(image, dtype=np.float32)
    height, width = values.shape
    low = float(np.min(values))
    high = float(np.max(values))
    fallback_used = not math.isfinite(high - low) or high - low <= np.finfo(np.float32).eps
    if fallback_used:
        foreground = _fallback_foreground(height, width)
    else:
        normalized = np.clip((values - low) / (high - low), 0.0, 1.0)
        normalized = ndimage.gaussian_filter(normalized, sigma=0.8, mode="nearest")
        threshold = max(_otsu_normalized_threshold(normalized), 1.0 / 255.0)
        structure = np.ones((3, 3), dtype=bool)
        foreground = normalized > threshold
        foreground = ndimage.binary_fill_holes(foreground)
        foreground = ndimage.binary_opening(foreground, structure=structure, iterations=1)
        foreground = ndimage.binary_closing(foreground, structure=structure, iterations=1)
        labels, component_count = ndimage.label(foreground, structure=structure)
        if component_count:
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0
            foreground = labels == int(np.argmax(sizes))
        else:
            foreground = np.zeros((height, width), dtype=bool)
        if not np.any(foreground) or np.count_nonzero(foreground) < 0.02 * foreground.size:
            foreground = _fallback_foreground(height, width)
            fallback_used = True
        else:
            signed_distance = ndimage.distance_transform_edt(foreground) - ndimage.distance_transform_edt(~foreground)
            foreground = ndimage.gaussian_filter(signed_distance, sigma=1.0) >= 0.0

    ys, xs = np.nonzero(foreground)
    if not ys.size or not xs.size:
        foreground = _fallback_foreground(height, width)
        ys, xs = np.nonzero(foreground)
        fallback_used = True
    center_y = float(np.median(ys))
    center_x = float(np.median(xs))
    low_y, high_y = np.percentile(ys, (0.5, 99.5))
    low_x, high_x = np.percentile(xs, (0.5, 99.5))
    radius_y = max(1.0, float((high_y - low_y) / 2.0))
    radius_x = max(1.0, float((high_x - low_x) / 2.0))
    return (
        foreground.astype(bool, copy=False),
        {"x": center_x, "y": center_y},
        {"x": radius_x, "y": radius_y},
        fallback_used,
    )


def _prominent_bright_region(image: np.ndarray, foreground: np.ndarray) -> np.ndarray:
    """Extract a compact, locally brighter 2-D region for pseudo-3D display only."""

    values = np.asarray(image, dtype=np.float32)
    inside = np.asarray(foreground, dtype=bool)
    if values.ndim != 2 or values.shape != inside.shape or not np.any(inside):
        return np.zeros(values.shape, dtype=bool)
    finite = inside & np.isfinite(values)
    distance = ndimage.distance_transform_edt(inside)
    # A narrow exclusion avoids scalp-edge artifacts without discarding lateral
    # cortical regions as the earlier 4%-of-image margin did.
    eligible = finite & (distance >= 1.5)
    samples = values[eligible]
    if samples.size < 16 or float(np.ptp(samples)) <= np.finfo(np.float32).eps:
        return np.zeros(values.shape, dtype=bool)
    median = float(np.median(samples))
    mad = float(np.median(np.abs(samples - median)))
    robust_scale = 1.4826 * mad
    upper_quantile = float(np.quantile(samples, 0.985))
    dynamic_range = float(np.quantile(samples, 0.99) - np.quantile(samples, 0.10))
    if dynamic_range <= np.finfo(np.float32).eps:
        return np.zeros(values.shape, dtype=bool)
    local_background = ndimage.gaussian_filter(np.where(finite, values, median), sigma=4.0, mode="nearest")
    local_contrast = values - local_background
    contrast_floor = max(0.06 * dynamic_range, 2.0 * robust_scale)
    bright_threshold = max(median + 3.0 * robust_scale, upper_quantile)
    saturated_threshold = float(np.max(samples)) - 0.025 * dynamic_range
    candidates = eligible & (
        (values > bright_threshold)
        | ((values >= saturated_threshold) & (local_contrast >= contrast_floor))
    )
    # Keep the strong peaks as seeds, but include their connected, less
    # bright surroundings before opening so textured regions stay intact.
    support_threshold = max(median + 1.25 * robust_scale, float(np.quantile(samples, 0.97)))
    support = eligible & (values >= support_threshold) & (values > median)
    candidates = ndimage.binary_propagation(candidates, mask=support | candidates)
    candidates = ndimage.binary_opening(candidates, structure=np.ones((3, 3), dtype=bool))
    labeled, component_count = ndimage.label(candidates, structure=np.ones((3, 3), dtype=bool))
    if component_count == 0:
        return np.zeros(values.shape, dtype=bool)
    brain_area = int(np.count_nonzero(inside))
    minimum_size = max(8, int(round(brain_area * 0.0025)))
    maximum_size = max(minimum_size, int(round(brain_area * 0.25)))
    selected = np.zeros(values.shape, dtype=bool)
    structure = np.ones((5, 5), dtype=bool)
    for component_index in range(1, component_count + 1):
        region = labeled == component_index
        area = int(np.count_nonzero(region))
        if area < minimum_size or area > maximum_size:
            continue
        ys, xs = np.nonzero(region)
        bounding_area = max(1, (int(ys.max()) - int(ys.min()) + 1) * (int(xs.max()) - int(xs.min()) + 1))
        fill_fraction = area / bounding_area
        if fill_fraction < 0.30 or float(np.max(ndimage.distance_transform_edt(region))) < 1.5:
            continue
        ring = ndimage.binary_dilation(region, structure=structure) & eligible & ~region
        if not np.any(ring):
            continue
        ring_contrast = float(np.mean(values[region]) - np.mean(values[ring]))
        if ring_contrast < contrast_floor:
            continue
        # Retain every independent candidate passing the same contrast and shape gates.
        selected |= region
    if not np.any(selected):
        return selected
    signed_distance = ndimage.distance_transform_edt(selected) - ndimage.distance_transform_edt(~selected)
    return (ndimage.gaussian_filter(signed_distance, sigma=0.7) >= 0.0) & inside


def _load_reference_brain_template(path: Path | None = None) -> tuple[np.ndarray, dict[str, Any]] | None:
    template_path = path or Path(__file__).resolve().parents[2] / "data" / "templates" / "reference_brain_template.npz"
    metadata_path = template_path.with_name("reference_brain_template_meta.json")
    try:
        with np.load(template_path, allow_pickle=False) as archive:
            mask = np.asarray(archive["mask_zyx"], dtype=np.uint8)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, KeyError, ValueError, json.JSONDecodeError):
        return None
    if mask.ndim != 3 or min(mask.shape) < 2 or not np.isin(mask, (0, 1)).all() or not np.any(mask):
        return None
    spacing = metadata.get("spacing_mm_zyx")
    if not isinstance(spacing, list) or len(spacing) != 3:
        return None
    if not np.isfinite(np.asarray(spacing, dtype=np.float64)).all() or np.any(np.asarray(spacing, dtype=np.float64) <= 0):
        return None
    return mask.astype(bool), metadata


def _align_reference_template(
    foreground: np.ndarray,
    template: np.ndarray,
    depth: int,
) -> tuple[np.ndarray, dict[str, object]] | None:
    """Fit template axial slices to a 2-D silhouette and warp the 3-D envelope."""

    target = np.asarray(foreground, dtype=bool)
    source = np.asarray(template, dtype=bool)
    if target.ndim != 2 or source.ndim != 3 or depth < 2 or not np.any(target):
        return None
    target_y, target_x = np.nonzero(target)
    ty0, ty1 = int(target_y.min()), int(target_y.max()) + 1
    tx0, tx1 = int(target_x.min()), int(target_x.max()) + 1
    target_height, target_width = ty1 - ty0, tx1 - tx0
    source_z, source_y, source_x = np.nonzero(source)
    if not source_z.size or min(target_height, target_width) < 2:
        return None
    z_min, z_max = int(source_z.min()), int(source_z.max())
    band_start = z_min + int(round((z_max - z_min) * 0.30))
    band_end = z_min + int(round((z_max - z_min) * 0.78))
    candidate_indices = [index for index in range(band_start, band_end + 1) if np.any(source[index])]
    if not candidate_indices:
        candidate_indices = [index for index in range(z_min, z_max + 1) if np.any(source[index])]
    target_crop = target[ty0:ty1, tx0:tx1]
    scored: list[tuple[float, float, int, np.ndarray, tuple[int, int, int, int]]] = []
    template_center_z = (z_min + z_max) / 2.0
    for index in candidate_indices:
        ys, xs = np.nonzero(source[index])
        sy0, sy1 = int(ys.min()), int(ys.max()) + 1
        sx0, sx1 = int(xs.min()), int(xs.max()) + 1
        cropped = Image.fromarray(source[index, sy0:sy1, sx0:sx1].astype(np.uint8) * 255)
        resized = np.asarray(cropped.resize((target_width, target_height), Image.Resampling.NEAREST)) > 0
        intersection = int(np.count_nonzero(resized & target_crop))
        union = int(np.count_nonzero(resized | target_crop))
        iou = intersection / max(union, 1)
        scored.append((iou, -abs(index - template_center_z), index, resized, (sy0, sy1, sx0, sx1)))
    best_iou = max(item[0] for item in scored)
    # Prefer a central anatomical slice when its fit is effectively tied.
    eligible_scores = [item for item in scored if item[0] >= best_iou - 0.015]
    best = max(eligible_scores, key=lambda item: (item[1], item[0]))
    matched_z, source_bbox = best[2], best[4]
    sy0, sy1, sx0, sx1 = source_bbox
    half_span = min(matched_z - z_min, z_max - matched_z)
    if half_span < 1:
        return None
    center_out = (depth - 1) / 2.0
    z_scale = (2.0 * half_span) / max(depth - 1, 1)
    y_scale = target_height / max(sy1 - sy0, 1)
    x_scale = target_width / max(sx1 - sx0, 1)
    source_center_y = (sy0 + sy1 - 1) / 2.0
    source_center_x = (sx0 + sx1 - 1) / 2.0
    target_center_y = (ty0 + ty1 - 1) / 2.0
    target_center_x = (tx0 + tx1 - 1) / 2.0
    matrix = np.diag((z_scale, 1.0 / y_scale, 1.0 / x_scale))
    offset = np.asarray((matched_z - center_out * z_scale,
                         source_center_y - target_center_y / y_scale,
                         source_center_x - target_center_x / x_scale), dtype=np.float64)
    aligned = ndimage.affine_transform(
        source.astype(np.float32), matrix=matrix, offset=offset,
        output_shape=(depth, *target.shape), order=1, mode="constant", cval=0.0, prefilter=False,
    ) >= 0.5
    center_index = int(round(center_out))
    aligned[center_index] = target
    if not np.any(aligned):
        return None
    return aligned, {
        "matched_slice_index": int(matched_z),
        "silhouette_iou": float(best[0]),
        "target_foreground_bbox_yx": [ty0, ty1, tx0, tx1],
        "aligned_center_slice_iou": float(np.count_nonzero(aligned[center_index] & target) / max(np.count_nonzero(aligned[center_index] | target), 1)),
        "template_z_extent_slices": int(2 * half_span + 1),
        "template_target_depth_slices": int(depth),
    }


def _compact_bright_region_volume(
    bright_region: np.ndarray,
    brain_foreground: np.ndarray,
    depth: int,
    spacing_zyx: tuple[float, float, float],
    body_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, object] | None]:
    """Build local 3-D ellipsoids around real 2-D bright components for display only."""

    region = np.asarray(bright_region, dtype=bool)
    foreground = np.asarray(brain_foreground, dtype=bool)
    if region.ndim != 2 or region.shape != foreground.shape or not np.any(region & foreground):
        return np.zeros((depth, *region.shape), dtype=np.uint8), None

    labels, component_count = ndimage.label(region & foreground, structure=np.ones((3, 3), dtype=bool))
    minimum_area = max(8, int(round(np.count_nonzero(foreground) * 0.0002)))
    dz, dy, dx = (float(value) for value in spacing_zyx)
    brain_half_depth_mm = ((depth - 1) / 2.0) * dz
    center_z = (depth - 1) / 2.0
    body = (
        np.asarray(body_mask, dtype=bool)
        if body_mask is not None
        else _ellipsoidal_volume(foreground.astype(np.float32), depth, _foreground_center(foreground)) >= 0.5
    )
    if body.shape != (depth, *region.shape):
        raise CaseUploadError("template body mask does not match the pseudo-3D preview grid", status_code=500)
    output = np.zeros((depth, *region.shape), dtype=bool)
    retained: list[dict[str, object]] = []

    for component_id in range(1, component_count + 1):
        component = labels == component_id
        area = int(np.count_nonzero(component))
        if area < minimum_area:
            continue
        ys, xs = np.nonzero(component)
        centroid_y = float(np.mean(ys))
        centroid_x = float(np.mean(xs))
        equivalent_radius_mm = math.sqrt(area * dy * dx / math.pi)
        half_depth_mm = min(equivalent_radius_mm, 0.45 * brain_half_depth_mm)
        if not math.isfinite(half_depth_mm) or half_depth_mm <= 0.0:
            continue

        component_volume = np.zeros((depth, *region.shape), dtype=bool)
        for z_index in range(depth):
            distance_mm = abs((z_index - center_z) * dz)
            if distance_mm >= half_depth_mm:
                continue
            scale = math.sqrt(max(0.0, 1.0 - (distance_mm / half_depth_mm) ** 2))
            if scale <= 0.0:
                continue
            inverse_scale = 1.0 / scale
            scaled = ndimage.affine_transform(
                component.astype(np.uint8),
                matrix=np.eye(2, dtype=np.float64) * inverse_scale,
                offset=np.asarray((centroid_y, centroid_x)) * (1.0 - inverse_scale),
                output_shape=region.shape,
                order=0,
                mode="constant",
                cval=0,
                prefilter=False,
            ) > 0
            component_volume[z_index] = scaled & body[z_index]
        if np.any(component_volume):
            output |= component_volume
            occupied_z = np.flatnonzero(np.any(component_volume, axis=(1, 2)))
            retained.append(
                {
                    "centroid_yx_px": [centroid_y, centroid_x],
                    "equivalent_radius_mm": equivalent_radius_mm,
                    "half_depth_mm": half_depth_mm,
                    "z_extent_slices": int(occupied_z.size),
                    "component_voxels_2d": area,
                }
            )

    if not retained:
        return output.astype(np.uint8), None
    return output.astype(np.uint8), {
        "center_z_voxel": center_z,
        "brain_half_depth_mm": brain_half_depth_mm,
        "components": retained,
        "method": "compact_local_ellipsoid_visualization_only",
    }


def _foreground_center(foreground: np.ndarray) -> dict[str, float]:
    ys, xs = np.nonzero(foreground)
    if not ys.size:
        height, width = foreground.shape
        return {"x": (width - 1) / 2.0, "y": (height - 1) / 2.0}
    return {"x": float(np.mean(xs)), "y": float(np.mean(ys))}


def _nearest_odd_depth(target: float, minimum: int, maximum: int) -> int:
    allowed = [value for value in range(minimum, maximum + 1) if value % 2 == 1]
    if not allowed:
        raise CaseUploadError("configured pseudo-depth range must include at least one odd value", status_code=500)
    return min(allowed, key=lambda value: (abs(value - target), value))


def _ellipsoidal_volume(image: np.ndarray, depth: int, centroid_xy: Mapping[str, float]) -> np.ndarray:
    """Scale a single image radially by an ellipsoidal symmetry prior across Z."""

    center_y = float(centroid_xy["y"])
    center_x = float(centroid_xy["x"])
    center_z = (depth - 1) / 2.0
    half_depth = center_z
    result = np.zeros((depth, *image.shape), dtype=np.float32)
    for z_index in range(depth):
        if z_index == center_z:
            result[z_index] = image
            continue
        u = (z_index - center_z) / half_depth
        scale = math.sqrt(max(0.0, 1.0 - u * u))
        if scale < 0.05:
            continue
        inverse_scale = 1.0 / scale
        plane = ndimage.affine_transform(
            np.asarray(image, dtype=np.float32),
            matrix=np.eye(2, dtype=np.float64) * inverse_scale,
            offset=np.asarray((center_y, center_x), dtype=np.float64) * (1.0 - inverse_scale),
            output_shape=image.shape,
            order=1,
            mode="constant",
            cval=0.0,
            prefilter=False,
        )
        plane = ndimage.gaussian_filter(plane, sigma=0.45, mode="constant")
        result[z_index] = plane * (0.72 + 0.28 * scale)
    if not np.isfinite(result).all():
        raise CaseUploadError("ellipsoidal pseudo-volume contains non-finite intensity values")
    return result


_PSEUDO_3D_DIRECTION = (0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0)


def _metadata_for(
    array: np.ndarray,
    spacing_xyz: tuple[float, float, float],
    *,
    direction: tuple[float, ...] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
) -> ImageMetadata:
    dx, dy, dz = spacing_xyz
    return ImageMetadata(
        shape=array.shape,
        spacing_mm=(dz, dy, dx),
        origin_mm=(0.0, 0.0, 0.0),
        direction=direction,
        coordinate_system="LPS",
    )


def _volume_summary(volume: ImageVolume) -> dict[str, object]:
    return {
        "shape_zyx": [int(value) for value in volume.metadata.shape],
        "spacing_mm_zyx": [float(value) for value in volume.metadata.spacing_mm],
        "origin_mm_lps": [float(value) for value in volume.metadata.origin_mm],
        "direction_zyx": [float(value) for value in volume.metadata.direction],
        "coordinate_system": volume.metadata.coordinate_system,
    }


def convert_case(
    case_id: str,
    conversion_mode: str,
    *,
    image: IncomingFile | None,
    slices: Sequence[IncomingFile],
    modality_images: Mapping[str, IncomingFile | None],
    spacing_x_mm: float | None,
    spacing_y_mm: float | None,
    spacing_z_mm: float | None,
    depth_slices: int | None,
    extrusion_mode: str | None,
    depth_mode: str = "manual",
    raw_root: str | Path,
    workspace_root: str | Path,
    config: Mapping[str, Any],
    max_case_total_mb: int,
) -> dict[str, Any]:
    """Create four self-verified NIfTI modalities and commit provenance."""

    validate_case_id(case_id)
    if conversion_mode not in {"single_image_pseudo_3d", "multi_slice_stack"}:
        raise CaseUploadError("conversion_mode must be single_image_pseudo_3d or multi_slice_stack")
    try:
        max_image_bytes = int(float(config["max_image_mb"]) * 1024 * 1024)
        max_total_bytes = int(float(max_case_total_mb) * 1024 * 1024)
        minimum_dimension = int(config["min_dimension_px"])
        max_pixels = int(config["max_pixels"])
        max_working_side_px = int(config.get("max_working_side_px", 256))
        auto_isotropic_working_side_px = int(config.get("auto_isotropic_working_side_px", 256))
        depth_min = int(config["min_depth_slices"])
        depth_max = int(config["max_depth_slices"])
        default_depth = int(config["default_depth_slices"])
        sigma_fraction = float(config["gaussian_sigma_fraction"])
    except (KeyError, TypeError, ValueError) as exc:
        raise CaseUploadError("2D-to-3D conversion configuration is incomplete or invalid", status_code=500) from exc
    if min(
        max_image_bytes,
        max_total_bytes,
        minimum_dimension,
        max_pixels,
        max_working_side_px,
        auto_isotropic_working_side_px,
        depth_min,
        depth_max,
    ) < 1:
        raise CaseUploadError("2D-to-3D conversion limits must be positive", status_code=500)

    raw_root_path = Path(raw_root).resolve()
    workspace_root_path = Path(workspace_root).resolve()
    raw_root_path.mkdir(parents=True, exist_ok=True)
    workspace_root_path.mkdir(parents=True, exist_ok=True)
    raw_case = (raw_root_path / case_id).resolve()
    workspace_case = (workspace_root_path / case_id).resolve()
    if raw_case.parent != raw_root_path or workspace_case.parent != workspace_root_path:
        raise CaseUploadError("case path escapes its configured storage root", status_code=400)
    if raw_case.exists() or workspace_case.exists():
        raise CaseUploadError(f"case_id {case_id!r} already exists in raw data or workspace", status_code=409)

    spacing_xyz = _spacing_tuple(spacing_x_mm, spacing_y_mm, spacing_z_mm, config)
    mode = str(extrusion_mode or config.get("default_extrusion_mode", "ellipsoidal_prior"))
    allowed_modes = {"ellipsoidal_prior", "template_brain", "gaussian_taper", "constant_slab"}
    if mode not in allowed_modes:
        raise CaseUploadError(f"extrusion_mode must be one of: {', '.join(sorted(allowed_modes))}")
    if depth_mode not in {"manual", "auto_isotropic"}:
        raise CaseUploadError("depth_mode must be manual or auto_isotropic")
    if mode not in {"ellipsoidal_prior", "template_brain"} and depth_mode != "manual":
        raise CaseUploadError("depth_mode=auto_isotropic is supported only with ellipsoidal_prior or template_brain")

    selected_modalities = {key: value for key, value in modality_images.items() if value is not None}
    pseudo_depth: int | None = None
    if set(selected_modalities) - set(_MODALITIES):
        raise CaseUploadError(f"unknown modality image slot(s): {sorted(set(selected_modalities) - set(_MODALITIES))}")
    if conversion_mode == "single_image_pseudo_3d":
        if slices:
            raise CaseUploadError("slices are accepted only for multi_slice_stack conversion")
        if image is not None and selected_modalities:
            raise CaseUploadError("provide either one image or all four modality images, not both")
        if image is None and set(selected_modalities) != set(_MODALITIES):
            raise CaseUploadError("single-image mode requires image or all of t1, t1ce, t2, and flair")
        pseudo_depth = default_depth if depth_slices is None else depth_slices
        if depth_mode == "manual" and (pseudo_depth < depth_min or pseudo_depth > depth_max or pseudo_depth % 2 != 1):
            raise CaseUploadError(f"depth_slices must be odd and between {depth_min} and {depth_max}")
        if image is None:
            input_files: list[tuple[str, IncomingFile]] = [(key, selected_modalities[key]) for key in _MODALITIES]
            single_channel_replicated = False
        else:
            input_files = [("image", image)]
            single_channel_replicated = True
    else:
        if image is not None or selected_modalities:
            raise CaseUploadError("multi_slice_stack mode accepts only the slices file list")
        if len(slices) < int(config["min_stack_slices"]) or len(slices) > int(config["max_stack_slices"]):
            raise CaseUploadError(
                f"multi_slice_stack requires {config['min_stack_slices']} to {config['max_stack_slices']} images"
            )
        input_files = [("slices", item) for item in slices]
        single_channel_replicated = True

    effective_working_side_px = max_working_side_px
    if (
        conversion_mode == "single_image_pseudo_3d"
        and single_channel_replicated
        and mode in {"ellipsoidal_prior", "template_brain"}
        and depth_mode == "auto_isotropic"
    ):
        effective_working_side_px = min(max_working_side_px, auto_isotropic_working_side_px)

    staging_id = uuid4().hex
    raw_stage = raw_root_path / f".staging_{staging_id}"
    workspace_stage = workspace_root_path / f".staging_{staging_id}"
    raw_committed = False
    workspace_committed = False
    total_bytes = 0
    try:
        raw_stage.mkdir()
        workspace_stage.mkdir()
        input_directory = raw_stage / "source_images"
        input_directory.mkdir()
        staged_inputs: list[tuple[str, Path, str]] = []
        used_names: dict[str, set[str]] = {}
        for index, (slot, incoming) in enumerate(input_files, start=1):
            filename = safe_upload_filename(incoming.filename)
            _validate_image_extension(filename)
            names_for_slot = used_names.setdefault(slot, set())
            stored_name = filename
            if stored_name in names_for_slot:
                stored_name = f"{index:04d}_{filename}"
            names_for_slot.add(stored_name)
            destination = input_directory / slot / stored_name
            total_bytes += stream_upload_file(
                incoming.stream,
                destination,
                max_file_bytes=max_image_bytes,
                remaining_case_bytes=max_total_bytes - total_bytes,
            )
            staged_inputs.append((slot, destination, filename))

        decoded: list[tuple[str, np.ndarray, dict[str, object], str]] = []
        for slot, path, display_name in staged_inputs:
            array, image_metadata = _decode_image(
                path,
                display_name,
                min_dimension=minimum_dimension,
                max_pixels=max_pixels,
                max_working_side_px=effective_working_side_px,
            )
            decoded.append((slot, array, image_metadata, display_name))

        original_dimensions = {
            (cast(int, item[2]["width_px"]), cast(int, item[2]["height_px"]))
            for item in decoded
        }
        if len(original_dimensions) > 1:
            dimension_summary = {
                name: [metadata["width_px"], metadata["height_px"]]
                for _, _, metadata, name in decoded
            }
            kind = "2D stack" if conversion_mode == "multi_slice_stack" else "single-image modality"
            raise CaseUploadError(f"{kind} images have mismatched dimensions: {dimension_summary}")

        requested_spacing_xyz = spacing_xyz
        first_metadata = decoded[0][2]
        original_width = cast(int, first_metadata["width_px"])
        original_height = cast(int, first_metadata["height_px"])
        working_width = cast(int, first_metadata["working_width_px"])
        working_height = cast(int, first_metadata["working_height_px"])
        spacing_xyz = (
            requested_spacing_xyz[0] * original_width / working_width,
            requested_spacing_xyz[1] * original_height / working_height,
            requested_spacing_xyz[2],
        )
        was_downsampled = any(bool(item[2]["downsampled_for_cpu"]) for item in decoded)

        ellipsoidal_geometry: dict[str, dict[str, object]] = {}
        ellipsoidal_fallback_used = False
        auto_depth_target: float | None = None
        auto_isotropic_spacing_z_mm: float | None = None
        template_loaded: tuple[np.ndarray, dict[str, Any]] | None = None
        template_mask: np.ndarray | None = None
        template_alignment: dict[str, object] | None = None
        template_fallback_used = False
        if mode == "template_brain" and conversion_mode == "single_image_pseudo_3d" and not single_channel_replicated:
            raise CaseUploadError("template_brain requires one 2D image; choose an existing shape mode for four modality images")
        if conversion_mode == "single_image_pseudo_3d" and mode in {"ellipsoidal_prior", "template_brain"}:
            for slot, array, _, _ in decoded:
                _, centroid, radii, fallback_used = _foreground_contour(array)
                ellipsoidal_geometry[slot] = {
                    "centroid": centroid,
                    "radii": radii,
                    "fallback_used": fallback_used,
                }
                ellipsoidal_fallback_used = ellipsoidal_fallback_used or fallback_used
            if mode == "template_brain":
                template_loaded = _load_reference_brain_template()
                if template_loaded is None:
                    template_fallback_used = True
                else:
                    template_result = _align_reference_template(
                        _foreground_contour(decoded[0][1])[0], template_loaded[0], cast(int, pseudo_depth)
                    )
                    if template_result is None:
                        template_fallback_used = True
                    else:
                        template_mask, template_alignment = template_result
            if depth_mode == "auto_isotropic":
                first_slot = decoded[0][0]
                radii = cast(dict[str, float], ellipsoidal_geometry[first_slot]["radii"])
                radius_x_mm = radii["x"] * spacing_xyz[0]
                radius_y_mm = radii["y"] * spacing_xyz[1]
                if mode == "template_brain" and template_loaded is not None and template_alignment is not None:
                    template_bounds = np.argwhere(template_loaded[0])
                    template_extent = template_bounds.max(axis=0) - template_bounds.min(axis=0) + 1
                    lateral_template_extent = max(int(template_extent[1]), int(template_extent[2]))
                    depth_ratio = float(template_extent[0]) / max(lateral_template_extent, 1)
                    lateral_image_extent_mm = 2.0 * max(radius_x_mm, radius_y_mm)
                    desired_depth_mm = max(spacing_xyz[2], lateral_image_extent_mm * depth_ratio)
                    auto_depth_target = desired_depth_mm / spacing_xyz[2] + 1.0
                    pseudo_depth = _nearest_odd_depth(auto_depth_target, depth_min, depth_max)
                    auto_isotropic_spacing_z_mm = desired_depth_mm / (pseudo_depth - 1)
                else:
                    equivalent_radius_mm = math.sqrt(radius_x_mm * radius_y_mm)
                    auto_depth_target = 2.0 * equivalent_radius_mm / spacing_xyz[2] + 1.0
                    pseudo_depth = _nearest_odd_depth(auto_depth_target, depth_min, depth_max)
                    auto_isotropic_spacing_z_mm = 2.0 * equivalent_radius_mm / (pseudo_depth - 1)
                spacing_xyz = (spacing_xyz[0], spacing_xyz[1], auto_isotropic_spacing_z_mm)
                if mode == "template_brain" and template_loaded is not None and not template_fallback_used:
                    template_result = _align_reference_template(
                        _foreground_contour(decoded[0][1])[0], template_loaded[0], cast(int, pseudo_depth)
                    )
                    if template_result is None:
                        template_mask = None
                        template_alignment = None
                        template_fallback_used = True
                    else:
                        template_mask, template_alignment = template_result

        volume_arrays: dict[str, np.ndarray] = {}
        slice_order: list[str] | None = None
        source_kind: str
        is_pseudo_3d: bool
        exclude_from_benchmarks: bool
        if conversion_mode == "multi_slice_stack":
            decoded.sort(key=lambda item: _natural_sort_key(item[3]))
            shapes = {tuple(item[1].shape) for item in decoded}
            if len(shapes) != 1:
                detail = {name: list(array.shape) for _, array, _, name in decoded}
                raise CaseUploadError(f"2D stack images have mismatched dimensions: {detail}")
            shared_volume = np.stack([item[1] for item in decoded], axis=0).astype(np.float32, copy=False)
            volume_arrays = {modality: shared_volume for modality in _MODALITIES}
            slice_order = [item[3] for item in decoded]
            source_kind = "converted_2d_stack"
            is_pseudo_3d = False
            exclude_from_benchmarks = False
        else:
            shapes = {tuple(item[1].shape) for item in decoded}
            if len(shapes) != 1:
                detail = {name: list(array.shape) for _, array, _, name in decoded}
                raise CaseUploadError(f"single-image modality inputs have mismatched dimensions: {detail}")
            if pseudo_depth is None:
                raise CaseUploadError("pseudo-depth was not initialized for single-image conversion")
            if mode in {"ellipsoidal_prior", "template_brain"}:
                if single_channel_replicated:
                    slot, source_image, _, _ = decoded[0]
                    geometry = ellipsoidal_geometry[slot]
                    shared_volume = _ellipsoidal_volume(
                        source_image,
                        pseudo_depth,
                        cast(dict[str, float], geometry["centroid"]),
                    )
                    if template_mask is not None:
                        center_index = pseudo_depth // 2
                        outside_center = np.arange(pseudo_depth) != center_index
                        shared_volume[outside_center] *= template_mask[outside_center]
                    volume_arrays = {modality: shared_volume for modality in _MODALITIES}
                else:
                    for slot, array, _, _ in decoded:
                        geometry = ellipsoidal_geometry[slot]
                        volume_arrays[slot] = _ellipsoidal_volume(
                            array,
                            pseudo_depth,
                            cast(dict[str, float], geometry["centroid"]),
                        )
            elif single_channel_replicated:
                source_image = decoded[0][1]
                shared_volume = _pseudo_volume(source_image, pseudo_depth, mode, sigma_fraction)
                volume_arrays = {modality: shared_volume for modality in _MODALITIES}
            else:
                for slot, array, _, _ in decoded:
                    volume_arrays[slot] = _pseudo_volume(array, pseudo_depth, mode, sigma_fraction)
            source_kind = "pseudo_3d_from_2d"
            is_pseudo_3d = True
            exclude_from_benchmarks = True

        pseudo_preview: dict[str, object] = {"available": False, "method": None, "artifact": None}
        pseudo_direction = (
            _PSEUDO_3D_DIRECTION if is_pseudo_3d and single_channel_replicated else None
        )
        template_artifact: str | None = None
        if template_mask is not None and is_pseudo_3d:
            template_artifact = "pseudo3d/reference_brain_mask.npz"
            template_metadata = _metadata_for(
                template_mask.astype(np.uint8), spacing_xyz,
                direction=cast(tuple[float, ...], pseudo_direction),
            ).model_copy(update={"sequence": "pseudo3d_template_shell"})
            save_npz_volume(
                workspace_stage / template_artifact,
                ImageVolume(template_mask.astype(np.uint8), template_metadata),
            )
        if is_pseudo_3d:
            # The slice viewer displays FLAIR for four-image conversions.
            source_image = decoded[0][1] if single_channel_replicated else next(
                array for slot, array, _, _ in decoded if slot == "flair"
            )
            foreground, bright_region = image_preview_masks(
                source_image, source_image.shape, minimum_dimension, effective_working_side_px
            )
            if np.any(bright_region):
                preview_depth = cast(int, pseudo_depth)
                preview_mask, component_geometry = _compact_bright_region_volume(
                    bright_region,
                    foreground,
                    preview_depth,
                    (spacing_xyz[2], spacing_xyz[1], spacing_xyz[0]),
                    body_mask=template_mask,
                )
                if component_geometry is not None and np.any(preview_mask):
                    preview_path = "pseudo3d/bright_region_preview.npz"
                    preview_metadata = _metadata_for(
                        preview_mask,
                        spacing_xyz,
                        direction=pseudo_direction or (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
                    ).model_copy(update={"sequence": "pseudo3d_preview"})
                    save_npz_volume(
                        workspace_stage / preview_path,
                        ImageVolume(preview_mask, preview_metadata),
                    )
                    pseudo_preview = {
                        "available": True,
                        "method": "compact_local_ellipsoid_visualization_only",
                        "artifact": preview_path,
                        "voxel_count": int(np.count_nonzero(preview_mask)),
                        **component_geometry,
                    }

        summaries: dict[str, dict[str, object]] = {}
        for modality in _MODALITIES:
            output_path = raw_stage / f"{modality}.nii.gz"
            output_metadata = _metadata_for(
                volume_arrays[modality],
                spacing_xyz,
                direction=pseudo_direction or (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            )
            output_volume = ImageVolume(volume_arrays[modality], output_metadata)
            try:
                save_volume(output_path, output_volume)
                verified = load_volume(output_path)
            except Exception as exc:
                raise CaseUploadError(f"generated {modality}.nii.gz failed self-verification through io_utils: {exc}") from exc
            if tuple(verified.array.shape) != tuple(output_volume.array.shape):
                raise CaseUploadError(f"generated {modality}.nii.gz shape changed during NIfTI round-trip")
            if not np.allclose(verified.metadata.spacing_mm, output_volume.metadata.spacing_mm, rtol=0.0, atol=1e-5):
                raise CaseUploadError(f"generated {modality}.nii.gz spacing changed during NIfTI round-trip")
            if verified.metadata.coordinate_system != "LPS":
                raise CaseUploadError(f"generated {modality}.nii.gz did not round-trip in LPS coordinates")
            summaries[modality] = _volume_summary(verified)

        relative_paths = {modality: f"{case_id}/{modality}.nii.gz" for modality in _MODALITIES}
        unique_bit_depths = sorted({int(cast(int, item[2]["original_bit_depth"])) for item in decoded})
        original_bit_depth: int | dict[str, int]
        if len(unique_bit_depths) == 1:
            original_bit_depth = unique_bit_depths[0]
        else:
            original_bit_depth = {item[3]: int(cast(int, item[2]["original_bit_depth"])) for item in decoded}
        if is_pseudo_3d and mode == "ellipsoidal_prior":
            warnings_list = [
                _ELLIPSOIDAL_WARNING if single_channel_replicated else _ELLIPSOIDAL_MODALITIES_WARNING
            ]
        elif is_pseudo_3d and mode == "template_brain":
            warnings_list = [
                "Reference 3D brain shape aligned to the 2D image; depth is estimated, not real patient MRI anatomy. The bright-region display is illustrative only."
            ]
        else:
            warnings_list = [_PSEUDO_3D_WARNING] if is_pseudo_3d else [_STACK_WARNING]
        if template_fallback_used:
            warnings_list.append("The local reference brain template was unavailable or could not be aligned; ellipsoidal_prior was used instead.")
        warnings_list.append(
            "Spacing is user-supplied or default-assumed; the converter does not infer physical calibration from image pixels."
        )
        if was_downsampled:
            warnings_list.append(
                f"Source 2D images were downsampled to a maximum working side of {effective_working_side_px} pixels for CPU memory safety. Analysis uses the working grid; output X/Y spacing is scaled to preserve the user-assumed in-plane field of view, not a measured calibration."
            )
        if auto_isotropic_spacing_z_mm is not None:
            warnings_list.append(
                "The Z spacing is geometrically derived after the pseudo-depth clamp to keep the ellipsoidal prior rounded; it is not a measured scanner spacing."
            )
        if pseudo_preview["available"]:
            warnings_list.append(
                "A compact bright-region ellipsoid is saved for visualization only; it is not tumor detection, a clinical segmentation, or inferred anatomy."
            )
        if ellipsoidal_fallback_used:
            warnings_list.append(
                "A uniform, empty, or very small foreground could not support contour estimation; a centered circular geometric prior was used."
            )
        foreground_centroid_px: dict[str, Any] | None = None
        foreground_radii_px: dict[str, Any] | None = None
        foreground_fallbacks: dict[str, bool] | None = None
        if ellipsoidal_geometry:
            centroid_by_slot = {
                slot: cast(dict[str, float], geometry["centroid"])
                for slot, geometry in ellipsoidal_geometry.items()
            }
            radii_by_slot = {
                slot: cast(dict[str, float], geometry["radii"])
                for slot, geometry in ellipsoidal_geometry.items()
            }
            foreground_fallbacks = {
                slot: bool(geometry["fallback_used"])
                for slot, geometry in ellipsoidal_geometry.items()
            }
            if len(centroid_by_slot) == 1:
                foreground_centroid_px = next(iter(centroid_by_slot.values()))
                foreground_radii_px = next(iter(radii_by_slot.values()))
            else:
                foreground_centroid_px = centroid_by_slot
                foreground_radii_px = radii_by_slot
        manifest: dict[str, Any] = {
            "case_id": case_id,
            "format": "nifti",
            "source_kind": source_kind,
            "is_pseudo_3d": is_pseudo_3d,
            "exclude_from_clinical_benchmarks": exclude_from_benchmarks,
            "single_channel_replicated": single_channel_replicated,
            "created_at": datetime.now(UTC).isoformat(),
            "conversion_mode": conversion_mode,
            "extrusion_mode": mode if is_pseudo_3d else None,
            "depth_mode": depth_mode if is_pseudo_3d and mode == "ellipsoidal_prior" else None,
            "depth_slices": pseudo_depth if is_pseudo_3d else None,
            "auto_depth_target_slices": auto_depth_target,
            "foreground_centroid_px": foreground_centroid_px,
            "foreground_radii_px": foreground_radii_px,
            "foreground_contour_fallback": foreground_fallbacks,
            "pseudo3d_visualization": pseudo_preview,
            "template_guided": bool(template_mask is not None),
            "template_source": (
                template_loaded[1].get("template_source") if template_mask is not None and template_loaded is not None else None
            ),
            "template_method": (
                template_loaded[1].get("template_method") if template_mask is not None and template_loaded is not None else None
            ),
            "template_artifact": template_artifact,
            "matched_slice_index": template_alignment.get("matched_slice_index") if template_alignment else None,
            "silhouette_iou": template_alignment.get("silhouette_iou") if template_alignment else None,
            "bright_region_detected": bool(pseudo_preview.get("available")),
            "component_stats": pseudo_preview.get("components", []),
            "template_alignment": template_alignment,
            "auto_isotropic_spacing_z_mm": auto_isotropic_spacing_z_mm,
            "slice_count": len(decoded) if conversion_mode == "multi_slice_stack" else None,
            "slice_order": slice_order,
            "original_bit_depth": original_bit_depth,
            "source_images": [
                {"slot": slot, "filename": name, "metadata": metadata}
                for slot, _, metadata, name in decoded
            ],
            "paths": {**relative_paths, "seg": None},
            "sequence_paths": relative_paths,
            "t1_path": relative_paths["t1"],
            "t1ce_path": relative_paths["t1ce"],
            "t2_path": relative_paths["t2"],
            "t2_flair_path": relative_paths["flair"],
            "seg_path": None,
            "volume_shape_zyx": summaries["flair"]["shape_zyx"],
            "spacing_mm_zyx": summaries["flair"]["spacing_mm_zyx"],
            "assumed_spacing_mm_xyz": list(spacing_xyz),
            "requested_spacing_mm_xyz": list(requested_spacing_xyz),
            "max_working_side_px": effective_working_side_px,
            "original_dimensions_px": {"width_px": original_width, "height_px": original_height},
            "working_dimensions_px": {"width_px": working_width, "height_px": working_height},
            "auto_downsampled": was_downsampled,
            "downsampled_for_cpu": was_downsampled,
            "orientation_summary": summaries,
            "upload_total_bytes": total_bytes,
            "warnings": warnings_list,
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
        raise CaseUploadError(f"2D-to-3D conversion failed before commit: {type(exc).__name__}: {exc}") from exc
