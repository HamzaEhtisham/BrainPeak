from __future__ import annotations

import json

import numpy as np
import pytest

from src.clinical.burden_analysis import compute_burden_metrics


def test_2d_burden_uses_head_pixels_and_clips_tumor_outside_head() -> None:
    head = np.ones((10, 11), dtype=bool)
    head[:, -1] = False
    tumor = np.zeros_like(head)
    tumor.ravel()[:5] = True
    tumor[:, -1] = True

    result = compute_burden_metrics(head, tumor)

    assert result["status"] == "ok"
    assert result["area_unit"] == "px²"
    assert result["head_area"] == 100.0
    assert result["tumor_area"] == 5.0
    assert result["healthy_area"] == 95.0
    assert result["peak_slice_ratio_pct"] == 5.0
    assert result["severity_level"] == 2
    assert result["severity_label"] == "Moderate Burden"


def test_3d_burden_uses_physical_area_and_reports_peak_slice_and_volume_share() -> None:
    head = np.ones((4, 10, 10), dtype=bool)
    tumor = np.zeros_like(head)
    tumor[1, :4, :5] = True
    tumor[2, :5, :5] = True

    result = compute_burden_metrics(head, tumor, spacing_mm=(2.0, 0.5, 0.5))

    assert result["area_unit"] == "mm²"
    assert result["head_area"] == pytest.approx(25.0)
    assert result["tumor_area"] == pytest.approx(6.25)
    assert result["peak_slice_index"] == 2
    assert result["peak_slice_head_area"] == pytest.approx(25.0)
    assert result["peak_slice_tumor_area"] == pytest.approx(6.25)
    assert result["peak_slice_ratio_pct"] == pytest.approx(25.0)
    assert result["volume_ratio_pct"] == pytest.approx(11.25)
    assert result["severity_level"] == 3


def test_threshold_edges_and_no_tumor_tier() -> None:
    head = np.ones((10, 10), dtype=bool)
    for tumor_pixels, expected_level in ((0, 0), (4, 1), (5, 2), (14, 2), (15, 3)):
        tumor = np.zeros_like(head)
        tumor.ravel()[:tumor_pixels] = True
        result = compute_burden_metrics(head, tumor)
        assert result["severity_level"] == expected_level


def test_pseudo_3d_visualization_does_not_get_a_tumor_burden_tier() -> None:
    mask = np.ones((2, 4, 4), dtype=bool)
    result = compute_burden_metrics(mask, mask, pseudo_3d=True)

    assert result["status"] == "visualization_only"
    assert result["severity_level"] is None
    assert "not a tumor mask" in result["message"]
    json.dumps(result, allow_nan=False)


def test_empty_brain_mask_is_unavailable_and_finite() -> None:
    empty = np.zeros((2, 4, 4), dtype=bool)
    result = compute_burden_metrics(empty, empty, spacing_mm=(1.0, 1.0, 1.0))

    assert result["status"] == "unavailable"
    assert result["severity_level"] is None
    assert result["message"]
    json.dumps(result, allow_nan=False)


def test_invalid_geometry_and_spacing_are_rejected() -> None:
    with pytest.raises(ValueError, match="identical shapes"):
        compute_burden_metrics(np.ones((4, 4)), np.ones((3, 4)))
    with pytest.raises(ValueError, match="finite positive"):
        compute_burden_metrics(np.ones((4, 4), dtype=bool), np.ones((4, 4), dtype=bool), spacing_mm=(1.0, 0.0))
