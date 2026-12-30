"""Synthetic-only tests for the CPU surface mesh API and axial slice route."""

from __future__ import annotations

import base64
import importlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from src.core.io_utils import ImageVolume, save_npz_volume, save_volume
from src.core.schemas import ImageMetadata
from src.core.surface_3d import DETAIL_MAX_DIM, mesh_binary_mask

app_module = importlib.import_module("src.api.app")


def _metadata(
    shape: tuple[int, int, int],
    spacing_mm: tuple[float, float, float] = (2.0, 1.0, 1.0),
) -> ImageMetadata:
    return ImageMetadata(
        shape=shape,
        spacing_mm=spacing_mm,
        origin_mm=(10.0, -20.0, 30.0),
        # Internal z/y/x voxel axes mapped to physical x/y/z LPS coordinates.
        direction=(0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0),
        coordinate_system="LPS",
    )


def _ellipsoid(shape: tuple[int, int, int], radii: tuple[float, float, float]) -> np.ndarray:
    z, y, x = np.ogrid[: shape[0], : shape[1], : shape[2]]
    center = (np.asarray(shape, dtype=np.float64) - 1.0) / 2.0
    return (
        ((z - center[0]) / radii[0]) ** 2
        + ((y - center[1]) / radii[1]) ** 2
        + ((x - center[2]) / radii[2]) ** 2
    ) <= 1.0


def _case_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case_id: str = "viewer_case") -> tuple[Path, Path, Path]:
    workspace = tmp_path / "workspace"
    raw = tmp_path / "raw"
    case_root = workspace / case_id
    raw_case = raw / case_id
    case_root.mkdir(parents=True)
    raw_case.mkdir(parents=True)
    monkeypatch.setattr(app_module, "WORKSPACE_ROOT", workspace)
    monkeypatch.setenv("BRAIN_TUMOR_DIP_RAW_DATA", str(raw))
    return workspace, case_root, raw_case


def _write_case(
    case_root: Path,
    raw_case: Path,
    *,
    shape: tuple[int, int, int] = (32, 40, 44),
    prediction: bool = True,
    gt: bool = True,
    source_kind: str = "real_3d",
    spacing_mm: tuple[float, float, float] = (2.0, 1.0, 1.0),
    brain_radii: tuple[float, float, float] = (9.0, 14.0, 16.0),
) -> tuple[np.ndarray, np.ndarray, ImageMetadata]:
    metadata = _metadata(shape, spacing_mm)
    brain = _ellipsoid(shape, brain_radii).astype(np.uint8)
    labels = np.zeros(shape, dtype=np.uint8)
    labels[13:17, 17:21, 18:22] = 1
    labels[17:20, 22:25, 25:28] = 2
    labels[11:14, 25:28, 17:20] = 4
    labels[brain == 0] = 0
    prep = case_root / "preprocessing" / "synthetic-preprocess"
    prep.mkdir(parents=True)
    save_npz_volume(prep / "brain_mask.npz", ImageVolume(brain, metadata))
    flair = np.zeros(shape, dtype=np.float32)
    flair[brain > 0] = np.linspace(0.0, 1.0, int(np.count_nonzero(brain)))
    save_npz_volume(prep / "t2_flair_normalized.npz", ImageVolume(flair, metadata))
    if prediction:
        predicted = case_root / "interactive" / "segmentations"
        predicted.mkdir(parents=True)
        save_npz_volume(predicted / "prediction.npz", ImageVolume(labels, metadata))
    manifest: dict[str, object] = {
        "case_id": case_root.name,
        "source_kind": source_kind,
        "is_pseudo_3d": source_kind == "pseudo_3d_from_2d",
        "single_channel_replicated": source_kind == "pseudo_3d_from_2d",
        "exclude_from_clinical_benchmarks": source_kind == "pseudo_3d_from_2d",
        "warnings": ["Synthetic test provenance only."] if source_kind == "pseudo_3d_from_2d" else [],
        "paths": {},
    }
    if gt:
        seg_path = raw_case / "seg" / "segmentation.nii.gz"
        seg_path.parent.mkdir(parents=True)
        save_volume(seg_path, ImageVolume(labels, metadata))
        relative = f"{case_root.name}/seg/segmentation.nii.gz"
        manifest["paths"] = {"seg": relative}
        manifest["seg_path"] = relative
    (case_root / "input_manifest.json").write_text(__import__("json").dumps(manifest), encoding="utf-8")
    return brain, labels, metadata


def _decode(value: str, dtype: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(value), dtype=np.dtype(dtype))


def test_mesh_api_preserves_physical_spacing_normals_labels_and_center(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, case_root, raw_case = _case_roots(tmp_path, monkeypatch)
    _write_case(case_root, raw_case)
    response = TestClient(app_module.app).get("/api/cases/viewer_case/mesh3d?detail=medium&include_gt=true")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["available"] is True
    assert body["meshing_method"] == "numpy_exposed_faces_smoothed"
    assert body["observed_prediction_label_ids"] == [1, 2, 4]
    assert body["observed_ground_truth_label_ids"] == [1, 2, 4]
    assert [item["label_id"] for item in body["predicted_tumors"]] == [1, 2, 4]
    assert [item["label_id"] for item in body["ground_truth"]] == [1, 2, 4]
    assert all(item["mesh"]["center_mm"] == body["brain_shell"]["center_mm"] for item in body["ground_truth"])
    assert body["spacing_mm_zyx"] == [2.0, 1.0, 1.0]
    bounds = body["brain_shell"]["bounds_mm"]["size_xyz"]
    assert bounds[2] > bounds[0]
    assert body["active_slice_z_mm"]["total_slices"] == 32
    assert body["runtime_ms"] >= 0

    mesh = body["brain_shell"]
    vertices = _decode(mesh["positions_b64"], "<f4").reshape(-1, 3)
    normals = _decode(mesh["normals_b64"], "<f4").reshape(-1, 3)
    indices = _decode(mesh["indices_b64"], "<u4")
    assert vertices.shape[0] == mesh["vertex_count"]
    assert indices.size == mesh["triangle_count"] * 3
    assert indices.size % 3 == 0
    assert int(indices.max()) < vertices.shape[0]
    assert np.isfinite(vertices).all() and np.isfinite(normals).all()
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=2e-4)
    assert np.mean(np.einsum("ij,ij->i", vertices, normals) > 0.0) > 0.8


def test_healthy_brain_empty_prediction_and_pseudo3d_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, case_root, raw_case = _case_roots(tmp_path, monkeypatch, "pseudo_case")
    brain, _, metadata = _write_case(case_root, raw_case, prediction=False, gt=False, source_kind="pseudo_3d_from_2d")
    response = TestClient(app_module.app).get("/api/cases/pseudo_case/mesh3d")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["available"] is True
    assert body["brain_shell"]["triangle_count"] > 0
    assert body["predicted_tumors"] == []
    assert body["ground_truth"] == []
    assert body["mask_source"] == "none"
    assert body["viewer_regions"] == []
    assert body["is_pseudo_3d"] is True
    assert body["source_kind"] == "pseudo_3d_from_2d"
    assert body["warnings"] == ["Synthetic test provenance only."]

    prediction_dir = case_root / "interactive" / "segmentations"
    prediction_dir.mkdir(parents=True)
    save_npz_volume(prediction_dir / "empty_prediction.npz", ImageVolume(np.zeros_like(brain), metadata))
    healthy = TestClient(app_module.app).get("/api/cases/pseudo_case/mesh3d?include_gt=false").json()
    assert healthy["brain_shell"]["triangle_count"] > 0
    assert healthy["predicted_tumors"] == []
    assert healthy["message"] == "No tumor region detected in the saved prediction."


def test_pseudo3d_ellipsoidal_prior_uses_assumed_surface_envelope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, case_root, raw_case = _case_roots(tmp_path, monkeypatch, "ellipsoid_case")
    _write_case(case_root, raw_case, prediction=False, gt=False, source_kind="pseudo_3d_from_2d")
    manifest_path = case_root / "input_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(
        {
            "extrusion_mode": "ellipsoidal_prior",
            "foreground_centroid_px": {"x": 21.5, "y": 19.5},
            "foreground_radii_px": {"x": 13.0, "y": 10.0},
            "pseudo3d_visualization": {
                "available": True,
                "method": "compact_local_ellipsoid_visualization_only",
                "artifact": "pseudo3d/bright_region_preview.npz",
            },
        }
    )
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    preview_mask = np.zeros((32, 40, 44), dtype=np.uint8)
    preview_mask[13:17, 19:23, 20:24] = 1
    preview_path = case_root / "pseudo3d" / "bright_region_preview.npz"
    preview_path.parent.mkdir()
    preview_metadata = _metadata(preview_mask.shape).model_copy(
        update={"spacing_mm": (2.0000001, 1.0, 1.0)}
    )
    save_npz_volume(preview_path, ImageVolume(preview_mask, preview_metadata))

    client = TestClient(app_module.app)
    for view in ("overlay", "mask"):
        result = client.get(f"/api/cases/ellipsoid_case/slice?index=15&source=preview&view={view}")
        assert result.status_code == 200
        assert result.headers["X-Mask-Source"] == "preview"
        assert result.headers["X-Mask-Pixel-Count"] == "16"
    assert client.get("/api/cases/ellipsoid_case/slice?index=15&source=ground_truth").headers["X-Mask-Source"] == "none"
    response = client.get("/api/cases/ellipsoid_case/mesh3d?include_gt=false")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["available"] is True
    assert body["brain_shell_role"] == "assumed_ellipsoid_envelope"
    assert body["predicted_tumors"] == []
    assert body["pseudo3d_visualization_only"] is True
    assert body["visualization_regions"][0]["name"] == "Bright-region visualization"
    assert body["message"] == "Bright-region visualization only — it is not a tumor prediction or clinical result."
    assert body["visualization_regions"][0]["mesh"]["triangle_count"] > 0
    bounds = body["brain_shell"]["bounds_mm"]["size_xyz"]
    assert bounds[1] < bounds[0] < bounds[2]
    assert body["is_pseudo_3d"] is True
    assert body["exclude_from_clinical_benchmarks"] is True


def test_template_guided_mesh_uses_verified_shell_and_reports_visualization_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, case_root, raw_case = _case_roots(tmp_path, monkeypatch, "template_api_case")
    brain, labels, metadata = _write_case(
        case_root, raw_case, prediction=False, gt=False, source_kind="pseudo_3d_from_2d"
    )
    template_mask = _ellipsoid(brain.shape, (8.0, 12.0, 13.0)).astype(np.uint8)
    preview_mask = np.zeros(brain.shape, dtype=np.uint8)
    preview_mask[15:18, 18:22, 25:29] = 1
    template_dir = case_root / "pseudo3d"
    template_dir.mkdir()
    save_npz_volume(template_dir / "reference_brain_mask.npz", ImageVolume(template_mask, metadata))
    save_npz_volume(template_dir / "bright_region_preview.npz", ImageVolume(preview_mask, metadata))
    manifest_path = case_root / "input_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(
        {
            "extrusion_mode": "template_brain",
            "template_guided": True,
            "template_source": "synthetic test template",
            "template_method": "synthetic bilateral mask",
            "template_artifact": "pseudo3d/reference_brain_mask.npz",
            "matched_slice_index": 20,
            "silhouette_iou": 0.91,
            "bright_region_detected": True,
            "component_stats": [{"component_voxels_2d": 16}],
            "pseudo3d_visualization": {
                "available": True,
                "method": "compact_local_ellipsoid_visualization_only",
                "artifact": "pseudo3d/bright_region_preview.npz",
            },
        }
    )
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    prediction_dir = case_root / "interactive" / "segmentations"
    prediction_dir.mkdir(parents=True)
    save_npz_volume(prediction_dir / "prediction.npz", ImageVolume(labels, metadata))

    response = TestClient(app_module.app).get("/api/cases/template_api_case/mesh3d?include_gt=false")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["brain_shell_role"] == "template_guided_reference_envelope"
    assert body["template_guided"] is True
    assert body["predicted_tumors"]
    assert body["template_source"] == "synthetic test template"
    assert body["matched_slice_index"] == 20
    assert body["bright_region_detected"] is True
    assert body["visualization_regions"][0]["name"] == "Bright-region visualization (estimated depth)"
    assert body["visualization_regions"][0]["mesh"]["triangle_count"] > 0
    brain_texture_mask = TestClient(app_module.app).get(
        "/api/cases/template_api_case/slice?index=16&view=brain_mask"
    )
    assert brain_texture_mask.status_code == 200, brain_texture_mask.text
    brain_pixels = np.asarray(Image.open(BytesIO(brain_texture_mask.content)).convert("L"))
    assert brain_pixels[20, 22] == 255
    assert brain_pixels[0, 0] == 0


def test_pseudo_mesh_grid_is_near_isotropic_smooth_and_balanced() -> None:
    shape = (63, 256, 256)
    mask = _ellipsoid(shape, (31.0, 96.0, 106.0))
    smooth, spacing, center = app_module._smooth_pseudo_mesh_grid(
        mask,
        (8.041, 2.6, 2.4),
        (31.0, 127.5, 127.5),
    )
    assert max(smooth.shape) <= 144
    assert max(spacing) - min(spacing) < 0.1
    assert np.count_nonzero(smooth) > 0

    mesh = mesh_binary_mask(
        smooth,
        spacing_mm_zyx=spacing,
        origin_mm=(0.0, 0.0, 0.0),
        direction=_metadata(shape).direction,
        center_zyx=center,
        detail="low",
    )
    bounds = mesh["bounds_mm"]["size_xyz"]
    assert min(bounds) / max(bounds) > 0.85
    vertices = _decode(mesh["positions_b64"], "<f4")
    normals = _decode(mesh["normals_b64"], "<f4")
    assert mesh["triangle_count"] > 0
    assert np.isfinite(vertices).all() and np.isfinite(normals).all()


def test_pseudo_center_slice_texture_axes_align_with_compact_region_mesh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, case_root, raw_case = _case_roots(tmp_path, monkeypatch, "pseudo_alignment")
    shape = (63, 256, 256)
    spacing = (8.041, 2.6, 2.4)
    brain, _, metadata = _write_case(
        case_root,
        raw_case,
        shape=shape,
        prediction=False,
        gt=False,
        source_kind="pseudo_3d_from_2d",
        spacing_mm=spacing,
        brain_radii=(31.0, 96.0, 106.0),
    )
    manifest_path = case_root / "input_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(
        {
            "extrusion_mode": "ellipsoidal_prior",
            "volume_shape_zyx": list(shape),
            "foreground_centroid_px": {"x": 127.5, "y": 127.5},
            "foreground_radii_px": {"x": 106.0, "y": 96.0},
            "pseudo3d_visualization": {
                "available": True,
                "method": "compact_local_ellipsoid_visualization_only",
                "artifact": "pseudo3d/bright_region_preview.npz",
            },
        }
    )
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    z, y, x = np.ogrid[: shape[0], : shape[1], : shape[2]]
    preview = (
        ((z - 31.0) / 2.0) ** 2
        + ((y - 118.0) / 8.0) ** 2
        + ((x - 140.0) / 10.0) ** 2
    ) <= 1.0
    preview_path = case_root / "pseudo3d" / "bright_region_preview.npz"
    preview_path.parent.mkdir()
    save_npz_volume(preview_path, ImageVolume(preview.astype(np.uint8), metadata))

    response = TestClient(app_module.app).get("/api/cases/pseudo_alignment/mesh3d?include_gt=false")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["active_slice_z_mm"]["center_z_voxel"] == 31.0
    assert body["active_slice_z_mm"]["axis_xyz"] == [0.0, 0.0, 1.0]
    assert body["active_slice_z_mm"]["x_axis_xyz"] == [1.0, 0.0, 0.0]
    assert body["active_slice_z_mm"]["y_axis_xyz"] == [0.0, 1.0, 0.0]
    region = body["visualization_regions"][0]
    assert region["name"] == "Bright-region visualization"
    np.testing.assert_allclose(region["centroid_voxel_zyx"], [31.0, 118.0, 140.0], atol=0.2)
    vertices = _decode(region["mesh"]["positions_b64"], "<f4").reshape(-1, 3)
    brain_center = np.asarray([31.0, 127.5, 127.5])
    lesion_center = np.asarray([31.0, 118.0, 140.0])
    expected_xyz = np.asarray(metadata.direction).reshape(3, 3) @ ((lesion_center - brain_center) * np.asarray(spacing))
    np.testing.assert_allclose(np.mean(vertices, axis=0), expected_xyz, atol=6.0)
    assert np.all(preview <= brain.astype(bool))


def test_invalid_case_detail_missing_case_and_unprocessed_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace, _, _ = _case_roots(tmp_path, monkeypatch)
    client = TestClient(app_module.app)
    invalid_case = client.get("/api/cases/%2E%2E%252Fevil/mesh3d")
    assert invalid_case.status_code == 400
    with pytest.raises(HTTPException) as traversal_error:
        app_module._viewer_case_root("../evil")
    assert traversal_error.value.status_code == 400
    assert client.get("/api/cases/missing_case/mesh3d").status_code == 404
    assert client.get("/api/cases/viewer_case/mesh3d?detail=ultra").status_code == 400
    empty_case = workspace / "not_preprocessed"
    empty_case.mkdir()
    (empty_case / "input_manifest.json").write_text('{"source_kind":"real_3d"}', encoding="utf-8")
    body = client.get("/api/cases/not_preprocessed/mesh3d").json()
    assert body["available"] is False
    assert "Run preprocessing first" in body["message"]


def test_axial_slice_endpoint_returns_png_and_slice_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, case_root, raw_case = _case_roots(tmp_path, monkeypatch)
    _, labels, metadata = _write_case(case_root, raw_case)
    manifest_path = case_root / "input_manifest.json"
    manifest_path.write_text(json.dumps({**json.loads(manifest_path.read_text()), "segmentation_schema": "brats_2020"}))
    prediction_labels = np.zeros_like(labels)
    prediction_labels[14, 17:21, 18:22] = 2
    prediction_labels[14, 12:14, 12:15] = 1
    save_npz_volume(
        case_root / "interactive" / "segmentations" / "prediction.npz",
        ImageVolume(prediction_labels, metadata),
    )
    ground_truth_labels = labels.copy()
    ground_truth_labels[14, 15:18, 15:18] = 4
    ground_truth_labels[14, 10:12, 10:13] = 2
    save_volume(
        raw_case / "seg" / "segmentation.nii.gz",
        ImageVolume(ground_truth_labels, metadata),
    )
    client = TestClient(app_module.app)
    response = client.get("/api/cases/viewer_case/slice?index=7")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/png")
    assert response.headers["x-total-slices"] == "32"
    assert response.headers["x-slice-index"] == "7"
    assert response.content.startswith(b"\x89PNG\r\n\x1a\n")
    intensity = client.get("/api/cases/viewer_case/slice?index=14&view=intensity")
    default = client.get("/api/cases/viewer_case/slice?index=14&view=mask")
    assert default.headers["x-mask-source"] == "ground_truth"
    mesh = client.get("/api/cases/viewer_case/mesh3d").json()
    assert mesh["mask_version"] == default.headers["x-mask-version"]
    mask = client.get("/api/cases/viewer_case/slice?index=14&view=mask&selection=saved")
    ground_truth = client.get(
        "/api/cases/viewer_case/slice?index=14&view=mask&source=ground_truth"
    )
    intensity_pixels = np.asarray(Image.open(BytesIO(intensity.content)).convert("RGB"))
    mask_pixels = np.asarray(Image.open(BytesIO(mask.content)).convert("RGB"))
    ground_truth_pixels = np.asarray(Image.open(BytesIO(ground_truth.content)).convert("RGB"))
    assert mask.headers["x-mask-available"] == "true"
    assert mask.headers["x-mask-source"] == "prediction"
    assert mask.headers["x-mask-pixel-count"] == "22"
    assert mask.headers["x-mask-region"] == "whole_tumor_including_edema"
    assert np.array_equal(mask_pixels[12, 12], [52, 145, 255])
    assert ground_truth.headers["x-mask-source"] == "ground_truth"
    assert ground_truth.headers["x-mask-pixel-count"] == "31"
    assert ground_truth.headers["x-mask-area-mm2"] == "31"
    assert ground_truth.headers["x-mask-region"] == "whole_tumor_including_edema"
    brain_texture_mask = client.get("/api/cases/viewer_case/slice?index=14&view=brain_mask")
    brain_pixels = np.asarray(Image.open(BytesIO(brain_texture_mask.content)).convert("L"))
    assert brain_pixels[20, 22] == 255
    assert brain_pixels[0, 0] == 0
    assert np.array_equal(intensity_pixels[:, :, 0], intensity_pixels[:, :, 1])
    assert np.array_equal(intensity_pixels[:, :, 1], intensity_pixels[:, :, 2])
    assert np.any(mask_pixels[18, 18] > 0)
    assert not np.any(mask_pixels[0, 0])
    assert np.array_equal(ground_truth_pixels[15, 15], np.asarray([255, 65, 77]))
    assert np.array_equal(ground_truth_pixels[10, 10], np.asarray([52, 145, 255]))
    assert client.get("/api/cases/viewer_case/slice?index=14&view=unknown").status_code == 400
    assert client.get("/api/cases/viewer_case/slice?index=14&source=unknown").status_code == 400
    assert client.get("/api/cases/viewer_case/slice?index=32").status_code == 400


def test_axial_slice_without_ground_truth_keeps_mri_visible_without_fabricating_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, case_root, raw_case = _case_roots(tmp_path, monkeypatch, "no_reference_case")
    _write_case(case_root, raw_case, prediction=False, gt=False)

    response = TestClient(app_module.app).get(
        "/api/cases/no_reference_case/slice?index=14&source=ground_truth"
    )
    assert response.status_code == 200
    assert response.content.startswith(b"\x89PNG\r\n\x1a\n")
    assert response.headers["x-mask-source"] == "none"
    assert response.headers["x-mask-region"] == "none"
    assert response.headers["x-mask-pixel-count"] == "0"


def test_mesh_detail_presets_bound_grid_side_and_keep_small_components() -> None:
    shape = (103, 117, 131)
    mask = _ellipsoid(shape, (36.0, 42.0, 47.0))
    mask[5, 5, 5] = True
    direction = (0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0)
    for detail, limit in DETAIL_MAX_DIM.items():
        result = mesh_binary_mask(
            mask,
            spacing_mm_zyx=(2.0, 1.0, 1.0),
            origin_mm=(0.0, 0.0, 0.0),
            direction=direction,
            detail=detail,
        )
        assert max(result["meshed_shape"]) <= limit
        assert result["vertex_count"] > 0
        assert result["triangle_count"] > 0
        assert result["effective_spacing_mm"][0] * result["meshed_shape"][0] == pytest.approx(206.0)
    tiny = np.zeros(shape, dtype=bool)
    tiny[5, 5, 5] = True
    preserved = mesh_binary_mask(
        tiny,
        spacing_mm_zyx=(2.0, 1.0, 1.0),
        origin_mm=(0.0, 0.0, 0.0),
        direction=direction,
        detail="low",
    )
    assert preserved["triangle_count"] > 0


def test_anisotropic_spacing_scales_physical_mesh_axis_exactly() -> None:
    cube = np.ones((1, 1, 1), dtype=np.uint8)
    direction = (0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0)
    anisotropic = mesh_binary_mask(
        cube,
        spacing_mm_zyx=(2.0, 1.0, 1.0),
        origin_mm=(0.0, 0.0, 0.0),
        direction=direction,
    )
    isotropic = mesh_binary_mask(
        cube,
        spacing_mm_zyx=(1.0, 1.0, 1.0),
        origin_mm=(0.0, 0.0, 0.0),
        direction=direction,
    )
    assert anisotropic["bounds_mm"]["size_xyz"][2] == pytest.approx(
        isotropic["bounds_mm"]["size_xyz"][2] * 2.0,
        rel=1e-5,
    )


def test_empty_binary_mask_serializes_empty_mesh() -> None:
    result = mesh_binary_mask(
        np.zeros((8, 9, 10), dtype=np.uint8),
        spacing_mm_zyx=(2.0, 1.0, 1.0),
        origin_mm=(0.0, 0.0, 0.0),
        direction=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
    )
    assert result["vertex_count"] == 0
    assert result["triangle_count"] == 0
    assert result["message"] == "No surface voxels detected"
    assert _decode(result["indices_b64"], "<u4").size == 0

@pytest.mark.parametrize("kind,gt,selection,source", [
    ("real_3d", True, "auto", "ground_truth"),
    ("real_3d", True, "saved", "prediction"),
    ("real_3d", False, "auto", "prediction"),
    ("converted_2d_stack", False, "auto", "prediction"),
    ("converted_2d_stack", True, "auto", "ground_truth"),
    ("real_3d", False, "reference", "none"),
    ("pseudo_3d_from_2d", False, "auto", "preview"),
])
def test_shared_viewer_mask(tmp_path, monkeypatch, kind, gt, selection, source):
    _, root, raw = _case_roots(tmp_path, monkeypatch)
    brain, reference, meta = _write_case(root, raw, prediction=False, gt=gt, source_kind=kind)
    path = root / "input_manifest.json"
    if gt:
        path.write_text(json.dumps({**json.loads(path.read_text()), "dataset": "BraTS2020_Training"}))
    prediction = np.zeros_like(brain)
    prediction[12:16, 14:18, 13:17] = 1
    prediction[17:21, 12:15, 16:19] = 3
    prediction[10:12, 13:15, 18:21] = 2
    (root / "segmentations").mkdir()
    save_npz_volume(root / "segmentations/result.npz", ImageVolume(prediction, meta))
    preview = np.zeros_like(brain)
    preview[15:18, 21:24, 24:28] = 1
    if kind == "pseudo_3d_from_2d":
        path = root / "input_manifest.json"
        manifest = json.loads(path.read_text())
        artifact = "pseudo3d/bright_region_preview.npz"
        manifest.update(extrusion_mode="ellipsoidal_prior", pseudo3d_visualization={
            "available": True, "artifact": artifact, "method": "compact_local_ellipsoid_visualization_only"})
        path.write_text(json.dumps(manifest))
        (root / "pseudo3d").mkdir()
        save_npz_volume(root / artifact, ImageVolume(preview, meta))
    expected = {"ground_truth": reference, "prediction": prediction, "preview": preview,
                "none": np.zeros_like(brain)}[source]
    labels = expected
    expected = labels > 0
    captured = []
    original = app_module._safe_surface_mesh

    def capture(mask, **options):
        captured.append(mask.copy())
        return original(mask, **options)

    monkeypatch.setattr(app_module, "_safe_surface_mesh", capture)
    mesh = app_module.case_mesh3d(root.name, selection=selection)
    assert mesh["mask_source"] == source
    colors = {"ground_truth": {1: "#ffd43b", 2: "#3491ff", 4: "#ff414d"},
              "prediction": {1: "#3491ff", 2: "#ffd43b", 3: "#ff414d"},
              "preview": {1: "#fb7185"}, "none": {}}[source]
    regions = mesh["viewer_regions"]
    assert {r["label_id"]: r["color"] for r in regions} == colors
    for region, mask in zip(regions, captured[1:], strict=True):
        np.testing.assert_array_equal(mask, labels == region["label_id"])
        assert (region["volume_cm3"] is not None) == (kind == "real_3d")
    if regions:
        assert sum(r["share_pct"] for r in regions) == pytest.approx(100)
    for index in range(brain.shape[0]):
        response = app_module.case_axial_slice(root.name, index, "mask", selection=selection)
        assert response.headers["X-Mask-Version"] == mesh["mask_version"]
        rendered = np.asarray(Image.open(BytesIO(response.body)))
        np.testing.assert_array_equal(rendered.any(axis=2), expected[index])
        for label, color in colors.items():
            assert (rendered[labels[index] == label] == list(bytes.fromhex(color[1:]))).all()
