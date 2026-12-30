"""Computed, provenance-aware measurements for the local 3D viewer."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage

from src.clinical.burden_analysis import compute_burden_metrics
from src.core.io_utils import ImageVolume


_LABEL_NAMES_GROUND_TRUTH = {1: "NCR/NET", 2: "Edema", 4: "Enhancing tumor"}
_LABEL_NAMES_PREDICTED = {1: "Edema", 2: "NCR/NET", 3: "Enhancing tumor"}


def _safe_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _safe_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_json(item) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def _mask_bounds(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    indices = np.where(mask)
    if not indices or indices[0].size == 0:
        return None
    return (
        np.asarray([int(np.min(axis)) for axis in indices], dtype=np.int64),
        np.asarray([int(np.max(axis)) for axis in indices], dtype=np.int64),
    )


def _surface_area_mm2(mask: np.ndarray, spacing_zyx: np.ndarray) -> float:
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    core = padded[1:-1, 1:-1, 1:-1]
    exposed = []
    for axis in range(3):
        lower = [slice(1, -1)] * 3
        upper = [slice(1, -1)] * 3
        lower[axis] = slice(0, -2)
        upper[axis] = slice(2, None)
        exposed.append(
            int(np.count_nonzero(core & ~padded[tuple(lower)]))
            + int(np.count_nonzero(core & ~padded[tuple(upper)]))
        )
    face_areas = (
        spacing_zyx[1] * spacing_zyx[2],
        spacing_zyx[0] * spacing_zyx[2],
        spacing_zyx[0] * spacing_zyx[1],
    )
    return float(sum(count * area for count, area in zip(exposed, face_areas)))


def _region_measurements(
    region_mask: np.ndarray,
    brain_mask: np.ndarray,
    volume: ImageVolume,
    *,
    is_pseudo_3d: bool,
    template_guided: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    spacing = np.asarray(volume.metadata.spacing_mm, dtype=np.float64)
    dimensions: dict[str, Any] = {
        "width_mm": None,
        "height_mm": None,
        "depth_mm": None,
        "measurement_basis": {
            "width": "assumed_spacing_2d" if is_pseudo_3d else "measured_mri_mm",
            "height": "assumed_spacing_2d" if is_pseudo_3d else "measured_mri_mm",
            "depth": "estimated_depth" if is_pseudo_3d else "measured_mri_mm",
        },
        "volume_cm3": {"value": 0.0, "basis": "estimated" if is_pseudo_3d else "measured"},
        "voxel_count": 0,
        "slice_span": 0,
        "brain_volume_share_pct": 0.0,
    }
    if not np.any(region_mask):
        return dimensions, {
            "centroid_mm_lps_xyz": None,
            "relative_position_pct": None,
            "side": "Unavailable",
            "front_back": "Unavailable",
            "top_bottom": "Unavailable",
            "image_space_caveat": "Image-axis directions do not establish anatomical left/right or orientation.",
            "sphericity": None,
            "compactness": None,
            "shape_tag": "Unavailable",
            "outer_shape": "Reference 3D brain template" if template_guided else None,
        }

    bounds = _mask_bounds(region_mask)
    brain_bounds = _mask_bounds(brain_mask)
    assert bounds is not None and brain_bounds is not None
    low, high = bounds
    extents = (high - low + 1).astype(np.float64)
    dimensions.update(
        {
            "width_mm": float(extents[2] * spacing[2]),
            "height_mm": float(extents[1] * spacing[1]),
            "depth_mm": float(extents[0] * spacing[0]),
            "volume_cm3": {
                "value": float(np.count_nonzero(region_mask) * np.prod(spacing) / 1000.0),
                "basis": "estimated" if is_pseudo_3d else "measured",
            },
            "voxel_count": int(np.count_nonzero(region_mask)),
            "slice_span": int(extents[0]),
            "brain_volume_share_pct": float(
                100.0 * np.count_nonzero(region_mask) / max(1, np.count_nonzero(brain_mask))
            ),
        }
    )
    coordinates = np.argwhere(region_mask)
    centroid_zyx = np.mean(coordinates, axis=0, dtype=np.float64)
    spacing_array = np.asarray(volume.metadata.spacing_mm, dtype=np.float64)
    direction = np.asarray(volume.metadata.direction, dtype=np.float64).reshape(3, 3)
    origin = np.asarray(volume.metadata.origin_mm, dtype=np.float64)
    centroid_lps_xyz = origin + direction @ (centroid_zyx * spacing_array)
    brain_low, brain_high = brain_bounds
    denominators = np.maximum(brain_high - brain_low, 1)
    relative_zyx = np.clip((centroid_zyx - brain_low) / denominators, 0.0, 1.0)
    x_pct = float(relative_zyx[2] * 100.0)
    y_pct = float(relative_zyx[1] * 100.0)
    z_pct = float(relative_zyx[0] * 100.0)

    voxel_volume = float(np.prod(spacing_array))
    surface_area = _surface_area_mm2(region_mask, spacing_array)
    physical_volume = float(np.count_nonzero(region_mask) * voxel_volume)
    if surface_area > 0.0 and physical_volume > 0.0:
        sphericity = float(
            (math.pi ** (1.0 / 3.0)) * ((6.0 * physical_volume) ** (2.0 / 3.0)) / surface_area
        )
        sphericity = min(1.0, max(0.0, sphericity))
        compactness = float(sphericity**3)
    else:
        sphericity = None
        compactness = None
    if sphericity is None:
        shape_tag = "Unavailable"
    elif sphericity >= 0.82:
        shape_tag = "Roughly compact"
    elif sphericity >= 0.55:
        shape_tag = "Somewhat elongated or lobulated"
    else:
        shape_tag = "Irregular or elongated"

    location = {
        "centroid_mm_lps_xyz": [float(value) for value in centroid_lps_xyz],
        "centroid_voxel_zyx": [float(value) for value in centroid_zyx],
        "relative_position_pct": {"image_x": x_pct, "image_y": y_pct, "image_z": z_pct},
        "side": "image-space left" if x_pct < 50.0 else "image-space right",
        "front_back": "lower image-space Y" if y_pct < 50.0 else "upper image-space Y",
        "top_bottom": "lower image-space Z" if z_pct < 50.0 else "upper image-space Z",
        "image_space_caveat": "Image-axis directions do not establish anatomical left/right or orientation.",
        "sphericity": sphericity,
        "compactness": compactness,
        "shape_tag": shape_tag,
        "outer_shape": "Reference 3D brain template" if template_guided else None,
    }
    return dimensions, location


def _contrast_statistics(
    region_mask: np.ndarray,
    brain_mask: np.ndarray,
    modalities: dict[str, ImageVolume],
) -> dict[str, dict[str, float | None]]:
    if not np.any(region_mask):
        return {}
    expanded = ndimage.binary_dilation(region_mask, iterations=2)
    surrounding = expanded & brain_mask & ~region_mask
    results: dict[str, dict[str, float | None]] = {}
    for name, volume in modalities.items():
        values = np.asarray(volume.array, dtype=np.float64)
        region_values = values[region_mask & np.isfinite(values)]
        surround_values = values[surrounding & np.isfinite(values)]
        region_median = float(np.median(region_values)) if region_values.size else None
        surround_median = float(np.median(surround_values)) if surround_values.size else None
        delta = (
            float(region_median - surround_median)
            if region_median is not None and surround_median is not None
            else None
        )
        results[name] = {
            "region_median": region_median,
            "surrounding_median": surround_median,
            "median_difference": delta,
        }
    return results


def compute_tumor_details(
    *,
    volume: ImageVolume,
    brain_mask: np.ndarray,
    region_mask: np.ndarray,
    region_labels: np.ndarray | None,
    region_source: str | None,
    region_labels_are_binary: bool,
    modalities: dict[str, ImageVolume],
    config: dict[str, Any],
    is_pseudo_3d: bool,
    template_guided: bool,
    silhouette_iou: float | None,
    converted_stack: bool = False,
) -> dict[str, Any]:
    brain = np.asarray(brain_mask, dtype=bool)
    region = np.asarray(region_mask, dtype=bool)
    if brain.shape != volume.array.shape or region.shape != volume.array.shape:
        raise ValueError("tumor-details masks must match the loaded volume geometry")
    for image in modalities.values():
        if image.array.shape != volume.array.shape:
            raise ValueError("tumor-details modality geometry does not match the loaded volume")
    dimensions, location = _region_measurements(
        region,
        brain,
        volume,
        is_pseudo_3d=is_pseudo_3d,
        template_guided=template_guided,
    )
    present = bool(np.any(region))
    uncalibrated = is_pseudo_3d or converted_stack
    if uncalibrated:
        bounds = _mask_bounds(region) if present else None
        spans = (bounds[1] - bounds[0] + 1) if bounds is not None else (0, 0, 0)
        dimensions.update(
            width_px=int(spans[2]), height_px=int(spans[1]),
            width_mm=None, height_mm=None, depth_mm=None,
            volume_cm3={"value": None, "basis": "uncalibrated"},
            measurement_basis={"width": "pixels", "height": "pixels",
                               "depth": "estimated_depth" if is_pseudo_3d else "slice_count"},
        )
        location["centroid_mm_lps_xyz"] = None
        location.update(sphericity=None, compactness=None, shape_tag="Uncalibrated")

    contrast = _contrast_statistics(region, brain, modalities)
    burden_options = config.get("burden_analysis", {})
    burden_region = region
    if region_labels is not None and not region_labels_are_binary:
        labels = np.asarray(region_labels)
        if region_source == "ground_truth_seg":
            burden_region = np.isin(labels, (1, 4))
        elif region_source == "predicted_mask":
            burden_region = np.isin(labels, (2, 3))
    burden = compute_burden_metrics(
        brain,
        burden_region,
        spacing_mm=None if uncalibrated else tuple(volume.metadata.spacing_mm),
        moderate_pct=burden_options.get("moderate_threshold_pct", 5.0),
        severe_pct=burden_options.get("severe_threshold_pct", 15.0),
        pseudo_3d=is_pseudo_3d,
    )

    if is_pseudo_3d:
        composition: dict[str, Any] = {
            "kind": "bright_region_visualization",
            "intensity_contrast": contrast.get("flair", contrast.get("t2_flair", {})),
            "contrast_modality": "T2-FLAIR",
        }
        if template_guided:
            composition["silhouette_iou"] = silhouette_iou
        region_name = "Bright-region visualization (estimated depth)"
        limitations = [
            "Depth, volume, and outer shape are estimated from one 2D image and a reference/template prior.",
            "The bright region is a visualization only, not a tumor segmentation or diagnosis.",
            "Image-space position and assumed spacing are not patient-calibrated anatomy.",
        ]
    else:
        subregions = []
        if region_labels is not None and present and not region_labels_are_binary:
            labels = np.asarray(region_labels)
            label_names = _LABEL_NAMES_GROUND_TRUTH if region_source == "ground_truth_seg" else _LABEL_NAMES_PREDICTED
            for label_id, name in label_names.items():
                count = int(np.count_nonzero(labels == label_id))
                if count:
                    voxel_volume_cm3 = float(np.prod(volume.metadata.spacing_mm) / 1000.0)
                    subregions.append(
                        {
                            "label_id": label_id,
                            "name": name,
                            "voxel_count": count,
                            "share_pct": float(100.0 * count / max(1, dimensions["voxel_count"])),
                            "volume_cm3": None if converted_stack else float(count * voxel_volume_cm3),
                        }
                    )
        composition = {
            "kind": "saved_3d_segmentation",
            "roi_source": region_source,
            "subregions": subregions,
            "intensity_contrast": contrast,
        }

        region_name = "Saved predicted segmentation" if region_source == "predicted_mask" else "Ground-truth segmentation"
        if region_source in {"ground_truth_seg", "predicted_mask"}:
            burden["region_definition"] = (
                "Whole mask. Separate edema labels are unavailable."
                if region_labels_are_binary
                else "Tumor core and enhancing tumor; edema excluded."
            )
        limitations = [
            "Measurements describe the selected saved mask and depend on its segmentation quality.",
            "Image-space left/right labels depend on image orientation; they are not anatomical laterality claims.",
            "Burden tiers are image-derived measurements, not clinical stages or tumor grades.",
        ]

    if converted_stack:
        limitations.append("Stack spacing is assumed. Measurements are in pixels and slices.")
    if not present:
        plain_summary = (
            "No distinct bright-region visualization is available in this single-image conversion. "
            "No tumor type or grade is inferred."
            if is_pseudo_3d
            else "No non-empty saved segmentation region is available, so region measurements cannot be produced."
        )
    elif uncalibrated:
        plain_summary = (
            f"Region extent on the working grid: {dimensions['width_px']} x {dimensions['height_px']} pixels "
            f"across {dimensions['slice_span']} slices. Physical size is unavailable. "
            + ("Depth is simulated. This is not a tumor segmentation or diagnosis." if is_pseudo_3d
               else "The image stack has no verified physical spacing.")
        )
    else:
        dims = dimensions
        plain_summary = (
            f"The {region_name.lower()} contains {dims['voxel_count']} voxels, with measured extents "
            f"{dims['width_mm']:.1f} × {dims['height_mm']:.1f} × {dims['depth_mm']:.1f} mm "
            f"and volume {dims['volume_cm3']['value']:.3f} cm³. "
            "These are image-derived measurements, not a clinical diagnosis or tumor grade."
        )
        if burden["status"] == "ok":
            plain_summary += (
                f" Image-derived Tumor Burden Level: {burden['severity_label']} "
                f"({burden['peak_slice_ratio_pct']:.2f}% on the peak tumor slice); this is not a clinical stage."
            )


    return _safe_json(
        {
            "mode": "pseudo_3d_from_2d" if is_pseudo_3d else "converted_2d_stack" if converted_stack else "real_3d_mri",
            "is_pseudo_3d": bool(is_pseudo_3d),
            "template_guided": bool(template_guided),
            "region_present": present,
            "region_name": region_name,
            "dimensions": dimensions,
            "location_and_shape": location,
            "burden_analysis": burden,
            "composition_or_contrast": composition,
            "limitations": limitations,
            "plain_summary": plain_summary,
        }
    )


