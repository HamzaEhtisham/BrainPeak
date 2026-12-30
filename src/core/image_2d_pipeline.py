"""Safe, deterministic 2-D image-only DIP processing.

This module intentionally has no conversion path to the 3-D volume schemas.
All reported measurements are in pixels; the relief artifact is a 2-D visual
rendering only and is not a volumetric reconstruction.
"""

from __future__ import annotations

import io
import json
import re
import shutil
import time
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, UnidentifiedImageError
from scipy import ndimage

from src.core.convert_2d_to_3d import image_preview_masks
from src.baselines.mustaqeem_2012 import Mustaqeem2012Config, run_mustaqeem_2012

TWO_D_MODE = "2d_image_only"
TWO_D_DISCLAIMER = (
    "Single 2D image analysis only (pixel space). Physical voxel spacing (mm), "
    "3D volume (cm³), and RANO 2.0 measurements require multi-slice volumetric "
    "scans (NIfTI, NRRD, or DICOM)."
)
RELIEF_TITLE = (
    "Intensity Surface Visualization Only — NOT a 3D Volumetric Reconstruction"
)
_ALLOWED_FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}


class Invalid2DImage(ValueError):
    """Raised when uploaded bytes are not an acceptable 2-D image."""


def _config_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise TypeError(f"image_2d.{name} must be integer-compatible")
    return int(value)


def _config_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise TypeError(f"image_2d.{name} must be numeric")
    return float(value)


@dataclass(frozen=True, slots=True)
class Image2DConfig:
    max_upload_size_mb: int
    max_input_pixels: int
    max_pixels: int
    max_working_side_px: int
    minimum_dimension_px: int
    median_filter_size: int
    lower_contrast_percentile: float
    upper_contrast_percentile: float
    relief_maximum_dimension_px: int

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, object]) -> Image2DConfig:
        preprocessing = mapping["preprocessing"]
        relief = mapping["relief_preview"]
        if not isinstance(preprocessing, Mapping) or not isinstance(relief, Mapping):
            raise TypeError("image_2d preprocessing and relief_preview must be mappings")
        result = cls(
            max_upload_size_mb=_config_int(mapping["max_upload_size_mb"], "max_upload_size_mb"),
            max_input_pixels=_config_int(mapping["max_input_pixels"], "max_input_pixels"),
            max_pixels=_config_int(mapping["max_pixels"], "max_pixels"),
            max_working_side_px=_config_int(mapping["max_working_side_px"], "max_working_side_px"),
            minimum_dimension_px=_config_int(mapping["minimum_dimension_px"], "minimum_dimension_px"),
            median_filter_size=_config_int(preprocessing["median_filter_size"], "median_filter_size"),
            lower_contrast_percentile=_config_float(preprocessing["lower_contrast_percentile"], "lower_contrast_percentile"),
            upper_contrast_percentile=_config_float(preprocessing["upper_contrast_percentile"], "upper_contrast_percentile"),
            relief_maximum_dimension_px=_config_int(relief["maximum_dimension_px"], "maximum_dimension_px"),
        )
        if min(
            result.max_upload_size_mb,
            result.max_input_pixels,
            result.max_pixels,
            result.max_working_side_px,
            result.minimum_dimension_px,
        ) < 1:
            raise ValueError("2D upload limits must be positive")
        if result.median_filter_size < 1 or result.median_filter_size % 2 == 0:
            raise ValueError("2D median_filter_size must be a positive odd number")
        if not 0 <= result.lower_contrast_percentile < result.upper_contrast_percentile <= 100:
            raise ValueError("2D contrast percentiles must be ordered between 0 and 100")
        if result.relief_maximum_dimension_px < 32:
            raise ValueError("relief maximum dimension must be at least 32 pixels")
        return result

    @property
    def maximum_upload_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024


def validate_display_filename(filename: str | None) -> str:
    """Validate an extension and reject path-like names before metadata cleanup."""

    if not filename or "/" in filename or "\\" in filename:
        raise Invalid2DImage("filename must be a plain JPG, JPEG, or PNG filename without path components")
    suffix = Path(filename).suffix.lower()
    if suffix not in _ALLOWED_FORMATS:
        raise Invalid2DImage("only .jpg, .jpeg, and .png uploads are allowed")
    cleaned = re.sub(r"[^A-Za-z0-9._ -]", "_", filename).strip(" .")
    if not cleaned:
        raise Invalid2DImage("filename is empty after sanitization")
    return cleaned


def _decode_image(
    payload: bytes,
    filename: str,
    config: Image2DConfig,
) -> tuple[np.ndarray, Image.Image, str, str, dict[str, int | bool], np.ndarray]:
    suffix = Path(filename).suffix.lower()
    expected_format = _ALLOWED_FORMATS[suffix]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(payload)) as probe:
                image_format = probe.format
                width, height = probe.size
                source_mode = probe.mode
                if image_format != expected_format:
                    raise Invalid2DImage(
                        f"file extension {suffix} does not match decoded image format {image_format or 'unknown'}"
                    )
                if width < config.minimum_dimension_px or height < config.minimum_dimension_px:
                    raise Invalid2DImage(
                        f"image dimensions must each be at least {config.minimum_dimension_px} pixels"
                    )
                if width * height > config.max_input_pixels:
                    raise Invalid2DImage(
                        f"image has {width * height} pixels; maximum safe input is {config.max_input_pixels}"
                    )
                probe.verify()
            with Image.open(io.BytesIO(payload)) as decoded:
                decoded.load()
                if decoded.mode in {"I", "F", "I;16", "I;16B", "I;16L"}:
                    raw = np.asarray(decoded, dtype=np.float32)
                    if not np.isfinite(raw).all():
                        raise Invalid2DImage("image contains non-finite pixel values")
                    low, high = np.percentile(
                        raw,
                        (config.lower_contrast_percentile, config.upper_contrast_percentile),
                    )
                    if high <= low:
                        gray = np.zeros(raw.shape, dtype=np.uint8)
                    else:
                        gray = np.clip((raw - low) * (255.0 / (high - low)), 0, 255).astype(np.uint8)
                    display = Image.fromarray(gray, mode="L")
                else:
                    if decoded.mode in {"RGBA", "LA"} or "transparency" in decoded.info:
                        rgba = decoded.convert("RGBA")
                        background = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
                        display = Image.alpha_composite(background, rgba).convert("RGB")
                    elif decoded.mode in {"RGB", "CMYK", "YCbCr"}:
                        display = decoded.convert("RGB")
                    else:
                        display = decoded.convert("L")
                    gray = np.asarray(display.convert("L"), dtype=np.uint8)
                if gray.ndim != 2 or gray.size == 0:
                    raise Invalid2DImage("decoded image did not produce a usable 2-D grayscale array")
                preview_input = raw if decoded.mode in {"I", "F", "I;16", "I;16B", "I;16L"} else gray
                original_height, original_width = gray.shape
                scale = min(1.0, config.max_working_side_px / max(original_width, original_height))
                if scale < 1.0 and min(original_width, original_height) * scale >= config.minimum_dimension_px:
                    working_width = max(config.minimum_dimension_px, round(original_width * scale))
                    working_height = max(config.minimum_dimension_px, round(original_height * scale))
                    gray = np.asarray(
                        Image.fromarray(gray, mode="L").resize(
                            (working_width, working_height), Image.Resampling.LANCZOS
                        ),
                        dtype=np.uint8,
                    ).copy()
                if gray.size > config.max_pixels:
                    raise Invalid2DImage(
                        f"working image has {gray.size} pixels after resizing; configured processing limit is {config.max_pixels}"
                    )
                dimensions = {
                    "original_width_px": int(original_width),
                    "original_height_px": int(original_height),
                    "working_width_px": int(gray.shape[1]),
                    "working_height_px": int(gray.shape[0]),
                    "downsampled_for_cpu": bool(gray.shape != (original_height, original_width)),
                }
                return gray, display.copy(), str(image_format), source_mode, dimensions, preview_input
    except Invalid2DImage:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise Invalid2DImage(f"uploaded image is corrupt or unsafe: {exc}") from exc


def _preprocess(gray: np.ndarray, config: Image2DConfig) -> np.ndarray:
    denoised = ndimage.median_filter(gray, size=config.median_filter_size, mode="reflect")
    lower, upper = np.percentile(
        denoised,
        (config.lower_contrast_percentile, config.upper_contrast_percentile),
    )
    if upper <= lower:
        return np.zeros(gray.shape, dtype=np.uint8)
    return np.clip((denoised.astype(np.float32) - lower) * (255.0 / (upper - lower)), 0, 255).astype(np.uint8)


def _component_summary(mask: np.ndarray, foreground: np.ndarray, intensity: np.ndarray, runtime_ms: float) -> dict[str, object]:
    structure = ndimage.generate_binary_structure(2, 2)
    labels, count = ndimage.label(mask, structure=structure)
    area = int(np.count_nonzero(mask))
    foreground_area = int(np.count_nonzero(foreground))
    bbox: dict[str, int] | None = None
    centroid: dict[str, float] | None = None
    if count:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        largest_label = int(np.argmax(sizes))
        ys, xs = np.nonzero(labels == largest_label)
        bbox = {
            "x": int(xs.min()),
            "y": int(ys.min()),
            "w": int(xs.max() - xs.min() + 1),
            "h": int(ys.max() - ys.min() + 1),
        }
        centroid = {"cx": float(np.mean(xs)), "cy": float(np.mean(ys))}
    inside_values = intensity[mask].astype(np.float64)
    outside_values = intensity[~mask].astype(np.float64)

    def stats(values: np.ndarray) -> dict[str, float | None]:
        if values.size == 0:
            return {"mean": None, "std": None, "min": None, "max": None}
        return {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
        }

    return {
        "detected_region_count": int(count),
        "area_px": area,
        "image_area_pct": float(100.0 * area / mask.size),
        "foreground_area_pct": float(100.0 * area / foreground_area) if foreground_area else None,
        "largest_region_bbox_px": bbox,
        "largest_region_centroid_px": centroid,
        "intensity_inside_mask_0_255": stats(inside_values),
        "intensity_outside_mask_0_255": stats(outside_values),
        "runtime_ms": float(runtime_ms),
    }


def _save_gray(path: Path, array: np.ndarray) -> None:
    Image.fromarray(np.asarray(array, dtype=np.uint8), mode="L").save(path, format="PNG")


def _make_overlay(preprocessed: np.ndarray, upgraded: np.ndarray) -> np.ndarray:
    # Baseline stays available separately in Compare. Relief uses the upgraded mask.
    base = np.repeat(preprocessed[:, :, None], 3, axis=2).astype(np.float32)
    base[upgraded] = base[upgraded] * 0.35 + np.asarray((251, 113, 133), dtype=np.float32) * 0.65
    return np.clip(base, 0, 255).astype(np.uint8)


def _make_relief(preprocessed: np.ndarray, maximum_dimension: int) -> Image.Image:
    scale = min(1.0, maximum_dimension / max(preprocessed.shape))
    if scale < 1.0:
        new_width = max(1, round(preprocessed.shape[1] * scale))
        new_height = max(1, round(preprocessed.shape[0] * scale))
        height_image = Image.fromarray(preprocessed, mode="L").resize((new_width, new_height), Image.Resampling.BILINEAR)
        surface = np.asarray(height_image, dtype=np.float32) / 255.0
    else:
        surface = preprocessed.astype(np.float32) / 255.0
    dy, dx = np.gradient(surface)
    normal_length = np.sqrt(dx * dx + dy * dy + 1.0)
    light_x, light_y, light_z = -0.35, -0.45, 0.82
    shade = np.clip((-dx * light_x - dy * light_y + light_z) / normal_length, 0.0, 1.0)
    rendered = np.clip((0.18 + 0.82 * shade) * 255.0, 0, 255).astype(np.uint8)
    rgb = np.repeat(rendered[:, :, None], 3, axis=2)
    image = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(image)
    title_height = min(34, max(24, image.height // 8))
    draw.rectangle((0, 0, image.width, title_height), fill=(8, 17, 31))
    draw.text((5, 5), "INTENSITY VISUALIZATION ONLY - NOT A 3D VOLUME", fill=(255, 255, 255))
    return image


def process_2d_upload(
    payload: bytes,
    filename: str,
    upload_id: str,
    uploads_root: Path,
    config: Image2DConfig,
    *,
    run_baseline: bool,
    generate_relief: bool,
    baseline_mapping: Mapping[str, object],
    preview_min_dimension: int = 32,
    preview_max_side: int = 256,
) -> dict[str, object]:
    """Validate, analyze, and persist one 2-D image and its JSON/artifacts."""

    if len(payload) > config.maximum_upload_bytes:
        raise OverflowError(f"upload exceeds the configured {config.max_upload_size_mb} MB limit")
    display_filename = validate_display_filename(filename)
    started = time.perf_counter()
    gray, original_display, image_format, source_mode, input_dimensions, preview_input = _decode_image(payload, display_filename, config)
    upload_directory = (uploads_root / upload_id).resolve()
    root = uploads_root.resolve()
    if upload_directory.parent != root:
        raise ValueError("generated upload path escaped the configured 2D upload directory")
    upload_directory.mkdir(parents=True, exist_ok=False)
    try:
        original_path = upload_directory / "original.png"
        original_display.save(original_path, format="PNG")
        preprocessing_started = time.perf_counter()
        preprocessed = _preprocess(gray, config)
        preprocessing_runtime = (time.perf_counter() - preprocessing_started) * 1000.0
        _save_gray(upload_directory / "preprocessed.png", preprocessed)

        baseline_mask: np.ndarray | None = None
        baseline_result: dict[str, object] = {
            "available": False,
            "reason": "Baseline comparison was not requested.",
        }
        artifact_names = ["original", "preprocessed"]
        if run_baseline:
            baseline_config = Mustaqeem2012Config.from_mapping(baseline_mapping)
            baseline_started = time.perf_counter()
            baseline = run_mustaqeem_2012(preprocessed, baseline_config, data_source="REAL_SCAN")
            baseline_runtime = (time.perf_counter() - baseline_started) * 1000.0
            current_baseline_mask = baseline.tumor_mask.astype(bool, copy=False)
            baseline_mask = current_baseline_mask
            _save_gray(upload_directory / "baseline_mask.png", current_baseline_mask.astype(np.uint8) * 255)
            baseline_result = {
                "available": True,
                "parameters": baseline_config.as_mapping(),
                "threshold_used": baseline.threshold_used,
                **_component_summary(baseline_mask, gray > 0, preprocessed, baseline_runtime),
                "warnings": baseline.stage_result.warnings,
            }
            artifact_names.append("baseline_mask")

        upgraded_started = time.perf_counter()
        foreground, upgraded_mask = image_preview_masks(
            preview_input, preprocessed.shape, preview_min_dimension, preview_max_side
        )
        upgraded_runtime = (time.perf_counter() - upgraded_started) * 1000.0
        _save_gray(upload_directory / "upgraded_mask.png", upgraded_mask.astype(np.uint8) * 255)
        Image.fromarray(_make_overlay(preprocessed, upgraded_mask), mode="RGB").save(
            upload_directory / "overlay.png", format="PNG"
        )
        upgraded_result = {
            "available": True,
            "description": "Shared bright-region preview; not a tumor diagnosis.",
            **_component_summary(upgraded_mask, foreground, preprocessed, upgraded_runtime),
        }
        artifact_names.extend(["upgraded_mask", "overlay"])

        if generate_relief:
            _make_relief(preprocessed, config.relief_maximum_dimension_px).save(
                upload_directory / "relief_preview.png", format="PNG"
            )
            artifact_names.append("relief_preview")

        width, height = gray.shape[1], gray.shape[0]
        methods: dict[str, object] = {
            "baseline_2012": baseline_result,
            "upgraded_2d": upgraded_result,
        }
        created_at = datetime.now(UTC).isoformat()
        result: dict[str, object] = {
            "upload_id": upload_id,
            "created_at": created_at,
            "original_filename": display_filename,
            "mode": TWO_D_MODE,
            "volumetric_reconstruction": False,
            "disclaimer": TWO_D_DISCLAIMER,
            "volume_cm3": None,
            "rano_diameters_mm": None,
            "pyradiomics_used": False,
            "relief_preview_title": RELIEF_TITLE if generate_relief else None,
            "dimensions": {"width_px": int(width), "height_px": int(height)},
            "original_dimensions": {
                "width_px": input_dimensions["original_width_px"],
                "height_px": input_dimensions["original_height_px"],
            },
            "original_dimensions_px": {
                "width_px": input_dimensions["original_width_px"],
                "height_px": input_dimensions["original_height_px"],
            },
            "working_dimensions_px": {
                "width_px": input_dimensions["working_width_px"],
                "height_px": input_dimensions["working_height_px"],
            },
            "auto_downsampled": input_dimensions["downsampled_for_cpu"],
            "downsampled_for_cpu": input_dimensions["downsampled_for_cpu"],
            "max_working_side_px": config.max_working_side_px,
            "original_format": image_format,
            "original_color_mode": source_mode,
            "pixel_intensity_scale": "grayscale uint8, 0-255",
            "preprocessing_runtime_ms": float(preprocessing_runtime),
            "processing_runtime_ms": float((time.perf_counter() - started) * 1000.0),
            "methods": methods,
            "artifacts": {
                name: f"/api/2d/uploads/{upload_id}/artifacts/{name}"
                for name in artifact_names
            },
            "warnings": [
                "2D pixel-space candidate masks are not a clinical diagnosis.",
                "Physical spacing, 3D volume, RANO 2.0, and IBSI radiomics are not computed for this upload.",
                *([f"The original image was resized for CPU-safe pixel-space processing to at most {config.max_working_side_px} pixels per side; all reported pixel measurements use the working analysis grid, and no physical spacing is inferred."] if input_dimensions["downsampled_for_cpu"] else []),
                *([RELIEF_TITLE] if generate_relief else []),
            ],
        }
        result_path = upload_directory / "result.json"
        temporary_result_path = upload_directory / "result.json.tmp"
        temporary_result_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary_result_path.replace(result_path)
        return result
    except Exception:
        shutil.rmtree(upload_directory, ignore_errors=True)
        raise
