from __future__ import annotations

import base64
import copy
import io
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
import pytest
import yaml

from src.api.app import app
from src.clinical.report_pdf import export_clinical_summary_pdf
from src.core.io_utils import load_npz_volume, load_volume
from src.core.surface_3d import mesh_binary_mask
from scripts.run_benchmark import _assert_benchmark_eligible


def png_bytes(value: int = 120, *, size: tuple[int, int] = (64, 64), mode: str = "L") -> bytes:
    output = io.BytesIO()
    image = Image.new(mode, size, value)
    image.save(output, format="PNG")
    return output.getvalue()


def image_file(filename: str, value: int = 120, *, size: tuple[int, int] = (64, 64)):
    return filename, png_bytes(value, size=size), "image/png"


def oval_brain_png_bytes(size: tuple[int, int] = (96, 96)) -> bytes:
    height, width = size
    y, x = np.ogrid[:height, :width]
    center_y, center_x = (height - 1) / 2, (width - 1) / 2
    oval = ((y - center_y) / (height * 0.32)) ** 2 + ((x - center_x) / (width * 0.27)) ** 2 <= 1.0
    image = np.zeros((height, width), dtype=np.uint8)
    image[oval] = 180
    output = io.BytesIO()
    Image.fromarray(image, mode="L").save(output, format="PNG")
    return output.getvalue()


@pytest.fixture
def converter_client(tmp_path: Path):
    raw_root = tmp_path / "raw"
    workspace_root = tmp_path / "workspace"
    with (
        patch("src.api.app._raw_data_root", return_value=raw_root),
        patch("src.api.app.WORKSPACE_ROOT", workspace_root),
    ):
        yield TestClient(app), raw_root, workspace_root


def conversion_data(case_id: str, *, mode: str = "single_image_pseudo_3d", depth: int = 9, extrusion: str = "gaussian_taper"):
    return {
        "case_id": case_id,
        "conversion_mode": mode,
        "spacing_x_mm": "1.2",
        "spacing_y_mm": "1.3",
        "spacing_z_mm": "2.0",
        "depth_slices": str(depth),
        "extrusion_mode": extrusion,
    }


@pytest.mark.parametrize("extrusion", ["gaussian_taper", "constant_slab"])
def test_single_image_pseudo_3d_roundtrip_and_provenance(converter_client, tmp_path: Path, extrusion: str):
    client, raw_root, workspace_root = converter_client
    response = client.post(
        "/api/cases/convert-2d-to-3d",
        data=conversion_data(f"pseudo_{extrusion}", depth=9, extrusion=extrusion),
        files={"image": image_file("slice.png", 160)},
    )
    assert response.status_code == 201, response.text
    manifest = response.json()["manifest"]
    assert manifest["source_kind"] == "pseudo_3d_from_2d"
    assert manifest["is_pseudo_3d"] is True
    assert manifest["exclude_from_clinical_benchmarks"] is True
    assert manifest["single_channel_replicated"] is True
    assert manifest["depth_slices"] == 9
    assert manifest["extrusion_mode"] == extrusion
    assert manifest["original_bit_depth"] == 8
    assert manifest["assumed_spacing_mm_xyz"] == [1.2, 1.3, 2.0]
    assert any("MUST NOT be used for clinical validation or diagnosis" in item for item in manifest["warnings"])
    volume = load_volume(raw_root / f"pseudo_{extrusion}" / "t1.nii.gz")
    assert volume.array.shape == (9, 64, 64)
    assert volume.metadata.spacing_mm == pytest.approx((2.0, 1.3, 1.2))
    assert volume.metadata.coordinate_system == "LPS"
    np.testing.assert_array_equal(volume.array[4], np.full((64, 64), 160, dtype=np.float32))
    if extrusion == "constant_slab":
        assert np.count_nonzero(volume.array[0]) == 0
        assert np.count_nonzero(volume.array[-1]) == 0
    else:
        assert np.all(volume.array[1] < volume.array[4])
    assert (workspace_root / f"pseudo_{extrusion}" / "input_manifest.json").is_file()


def test_large_source_image_is_downsampled_and_preserves_assumed_field_of_view(converter_client, tmp_path: Path):
    client, raw_root, _ = converter_client
    response = client.post(
        "/api/cases/convert-2d-to-3d",
        data=conversion_data("resized_large_image", depth=9),
        files={"image": image_file("large.png", 160, size=(2048, 2048))},
    )
    assert response.status_code == 201, response.text
    manifest = response.json()["manifest"]
    source_metadata = manifest["source_images"][0]["metadata"]
    assert source_metadata["width_px"] == 2048
    assert source_metadata["height_px"] == 2048
    assert source_metadata["original_dimensions_px"] == {"width_px": 2048, "height_px": 2048}
    assert source_metadata["working_width_px"] == 1024
    assert source_metadata["working_height_px"] == 1024
    assert source_metadata["working_dimensions_px"] == {"width_px": 1024, "height_px": 1024}
    assert source_metadata["auto_downsampled"] is True
    assert source_metadata["downsampled_for_cpu"] is True
    assert manifest["original_dimensions_px"] == {"width_px": 2048, "height_px": 2048}
    assert manifest["working_dimensions_px"] == {"width_px": 1024, "height_px": 1024}
    assert manifest["auto_downsampled"] is True
    assert manifest["downsampled_for_cpu"] is True
    assert manifest["requested_spacing_mm_xyz"] == [1.2, 1.3, 2.0]
    assert manifest["assumed_spacing_mm_xyz"] == pytest.approx([2.4, 2.6, 2.0])
    assert any("Analysis uses the working grid" in item for item in manifest["warnings"])
    volume = load_volume(raw_root / "resized_large_image" / "t1.nii.gz")
    assert volume.array.shape == (9, 1024, 1024)
    assert volume.metadata.spacing_mm == pytest.approx((2.0, 2.6, 2.4))
    stored_original = raw_root / "resized_large_image" / "source_images" / "image" / "large.png"
    with Image.open(stored_original) as original:
        assert original.size == (2048, 2048)


def test_16bit_grayscale_png_preserves_source_range(converter_client):
    client, raw_root, _ = converter_client
    output = io.BytesIO()
    Image.fromarray(np.full((64, 64), 4096, dtype=np.uint16)).save(output, format="PNG")
    response = client.post(
        "/api/cases/convert-2d-to-3d",
        data=conversion_data("gray16_case", depth=9),
        files={"image": ("slice16.png", output.getvalue(), "image/png")},
    )
    assert response.status_code == 201, response.text
    assert response.json()["manifest"]["original_bit_depth"] == 16
    volume = load_volume(raw_root / "gray16_case" / "t1.nii.gz")
    assert float(volume.array[4, 0, 0]) == 4096.0


def test_multi_slice_stack_uses_shared_cpu_working_grid(converter_client):
    client, raw_root, _ = converter_client
    uploads = [("slices", image_file(f"slice_{index}.png", index * 10, size=(2048, 2048))) for index in range(1, 5)]
    response = client.post(
        "/api/cases/convert-2d-to-3d",
        data=conversion_data("large_stack", mode="multi_slice_stack"),
        files=uploads,
    )
    assert response.status_code == 201, response.text
    manifest = response.json()["manifest"]
    assert manifest["auto_downsampled"] is True
    assert manifest["original_dimensions_px"] == {"width_px": 2048, "height_px": 2048}
    assert manifest["working_dimensions_px"] == {"width_px": 1024, "height_px": 1024}
    assert all(item["metadata"]["working_dimensions_px"] == {"width_px": 1024, "height_px": 1024} for item in manifest["source_images"])
    volume = load_volume(raw_root / "large_stack" / "flair.nii.gz")
    assert volume.array.shape == (4, 1024, 1024)


def test_image_above_16mp_is_rejected_with_400(converter_client, monkeypatch):
    class OversizedProbe:
        size = (4097, 4097)
        mode = "L"
        format = "PNG"
        info = {}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def verify(self):
            raise AssertionError("pixel cap should reject before decoding")

    monkeypatch.setattr("src.core.convert_2d_to_3d.Image.open", lambda *_args, **_kwargs: OversizedProbe())
    client, raw_root, workspace_root = converter_client
    response = client.post(
        "/api/cases/convert-2d-to-3d",
        data=conversion_data("too_many_pixels"),
        files={"image": ("too_large.png", b"synthetic", "image/png")},
    )
    assert response.status_code == 400
    assert "16785409 pixels" in response.json()["detail"]
    assert not (raw_root / "too_many_pixels").exists()
    assert not (workspace_root / "too_many_pixels").exists()


def test_multi_slice_stack_natural_sort_and_spacing(converter_client):
    client, raw_root, _ = converter_client
    uploads = [("slices", image_file(f"slice_{index}.png", index * 10)) for index in range(1, 11)]
    response = client.post(
        "/api/cases/convert-2d-to-3d",
        data=conversion_data("stack_case", mode="multi_slice_stack", depth=21),
        files=uploads,
    )
    assert response.status_code == 201, response.text
    manifest = response.json()["manifest"]
    assert manifest["source_kind"] == "converted_2d_stack"
    assert manifest["is_pseudo_3d"] is False
    assert manifest["exclude_from_clinical_benchmarks"] is False
    assert manifest["single_channel_replicated"] is True
    assert manifest["slice_count"] == 10
    assert manifest["slice_order"] == [f"slice_{index}.png" for index in range(1, 11)]
    volume = load_volume(raw_root / "stack_case" / "flair.nii.gz")
    assert volume.array.shape == (10, 64, 64)
    assert volume.metadata.spacing_mm == pytest.approx((2.0, 1.3, 1.2))
    assert [int(value) for value in volume.array[:, 0, 0]] == [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]


def test_four_independent_images_are_not_marked_replicated(converter_client):
    client, raw_root, _ = converter_client
    files = {
        "t1": image_file("t1.png", 25),
        "t1ce": image_file("t1ce.png", 50),
        "t2": image_file("t2.png", 75),
        "flair": image_file("flair.png", 100),
    }
    response = client.post(
        "/api/cases/convert-2d-to-3d",
        data=conversion_data("four_modality_demo", depth=9),
        files=files,
    )
    assert response.status_code == 201, response.text
    manifest = response.json()["manifest"]
    assert manifest["single_channel_replicated"] is False
    volumes = [load_volume(raw_root / "four_modality_demo" / f"{name}.nii.gz") for name in ("t1", "t1ce", "t2", "flair")]
    assert len({int(volume.array[4, 0, 0]) for volume in volumes}) == 4
    assert all(volume.metadata.direction == (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0) for volume in volumes)


def test_stack_dimension_count_spoofed_image_and_case_errors_roll_back(converter_client):
    client, raw_root, workspace_root = converter_client

    mismatch = client.post(
        "/api/cases/convert-2d-to-3d",
        data=conversion_data("mismatch", mode="multi_slice_stack"),
        files=[("slices", image_file(f"slice_{index}.png", index, size=(64 if index != 4 else 48, 64))) for index in range(1, 5)],
    )
    assert mismatch.status_code == 400
    assert "mismatched dimensions" in mismatch.json()["detail"]

    too_few = client.post(
        "/api/cases/convert-2d-to-3d",
        data=conversion_data("too_few", mode="multi_slice_stack"),
        files=[("slices", image_file(f"slice_{index}.png", index)) for index in range(1, 4)],
    )
    assert too_few.status_code == 400

    spoof = client.post(
        "/api/cases/convert-2d-to-3d",
        data=conversion_data("spoof"),
        files={"image": ("fake.png", b"not a PNG", "image/png")},
    )
    assert spoof.status_code == 400

    invalid_id = client.post(
        "/api/cases/convert-2d-to-3d",
        data=conversion_data("../escape"),
        files={"image": image_file("slice.png")},
    )
    assert invalid_id.status_code == 400

    assert not any(path.is_dir() and not path.name.startswith(".staging_") for path in raw_root.iterdir())
    assert not any(path.is_dir() and not path.name.startswith(".staging_") for path in workspace_root.iterdir())
    assert not list(raw_root.glob(".staging_*"))
    assert not list(workspace_root.glob(".staging_*"))


def test_conversion_rejects_bad_depth_spacing_duplicate_and_oversized_files(converter_client, tmp_path: Path):
    client, raw_root, workspace_root = converter_client
    invalid_depth = client.post(
        "/api/cases/convert-2d-to-3d",
        data=conversion_data("bad_depth", depth=10),
        files={"image": image_file("slice.png")},
    )
    assert invalid_depth.status_code == 400
    assert "depth_slices must be odd" in invalid_depth.json()["detail"]

    invalid_spacing_data = conversion_data("bad_spacing")
    invalid_spacing_data["spacing_x_mm"] = "25"
    invalid_spacing = client.post(
        "/api/cases/convert-2d-to-3d",
        data=invalid_spacing_data,
        files={"image": image_file("slice.png")},
    )
    assert invalid_spacing.status_code == 400

    first = client.post(
        "/api/cases/convert-2d-to-3d",
        data=conversion_data("same_case"),
        files={"image": image_file("slice.png")},
    )
    duplicate = client.post(
        "/api/cases/convert-2d-to-3d",
        data=conversion_data("same_case"),
        files={"image": image_file("slice.png")},
    )
    assert first.status_code == 201
    assert duplicate.status_code == 409

    config = yaml.safe_load((Path(__file__).parents[1] / "configs" / "pipeline.yaml").read_text(encoding="utf-8"))
    small_config = copy.deepcopy(config)
    small_config["convert_2d_to_3d"]["max_image_mb"] = 0.00001
    with patch("src.api.app._load_pipeline_config", return_value=small_config):
        oversized = client.post(
            "/api/cases/convert-2d-to-3d",
            data=conversion_data("over_limit"),
            files={"image": image_file("slice.png")},
        )
    assert oversized.status_code == 413
    assert not (raw_root / "over_limit").exists()
    assert not (workspace_root / "over_limit").exists()
    assert not list(raw_root.glob(".staging_*"))
    assert not list(workspace_root.glob(".staging_*"))


def test_pseudo_3d_pdf_disclaimer_and_case_manifest_delete(converter_client, tmp_path: Path):
    client, raw_root, workspace_root = converter_client
    response = client.post(
        "/api/cases/convert-2d-to-3d",
        data=conversion_data("pdf_pseudo"),
        files={"image": image_file("slice.png")},
    )
    assert response.status_code == 201, response.text
    manifest_response = client.get("/api/cases/pdf_pseudo/manifest")
    assert manifest_response.status_code == 200
    assert manifest_response.json()["manifest"]["exclude_from_clinical_benchmarks"] is True
    with pytest.raises(ValueError, match="benchmark execution is refused"):
        _assert_benchmark_eligible(manifest_response.json()["manifest"])
    case_listing = client.get("/api/cases").json()["cases"]
    assert case_listing[0]["source_kind"] == "pseudo_3d_from_2d"
    assert case_listing[0]["exclude_from_clinical_benchmarks"] is True

    report = export_clinical_summary_pdf(
        tmp_path / "pseudo-report.pdf",
        {"source_kind": "pseudo_3d_from_2d", "is_pseudo_3d": True, "exclude_from_clinical_benchmarks": True},
        data_source="SYNTHETIC_PHANTOM",
    )
    pdf_bytes = report.output_path.read_bytes()
    assert b"SYNTHETIC PSEUDO-3D FROM SINGLE 2D IMAGE" in pdf_bytes
    assert b"NOT real 3D anatomy" in pdf_bytes
    assert report.stage_result.metrics["exclude_from_clinical_benchmarks"] is True

    deleted = client.delete("/api/cases/pdf_pseudo?confirm=true")
    assert deleted.status_code == 200
    assert not (raw_root / "pdf_pseudo").exists()
    assert not (workspace_root / "pdf_pseudo").exists()


def test_ellipsoidal_prior_produces_finite_rounded_volume_and_explicit_provenance(converter_client, tmp_path: Path):
    client, raw_root, workspace_root = converter_client
    response = client.post(
        "/api/cases/convert-2d-to-3d",
        data=conversion_data("ellipsoid_case", depth=21, extrusion="ellipsoidal_prior"),
        files={"image": ("oval.png", oval_brain_png_bytes(), "image/png")},
    )
    assert response.status_code == 201, response.text
    manifest = response.json()["manifest"]
    assert manifest["extrusion_mode"] == "ellipsoidal_prior"
    assert manifest["depth_mode"] == "manual"
    assert manifest["source_kind"] == "pseudo_3d_from_2d"
    assert manifest["is_pseudo_3d"] is True
    assert manifest["exclude_from_clinical_benchmarks"] is True
    assert manifest["single_channel_replicated"] is True
    assert manifest["foreground_centroid_px"] is not None
    assert manifest["foreground_radii_px"] is not None
    assert any("Ellipsoidal Symmetry Prior" in warning for warning in manifest["warnings"])

    original = np.asarray(Image.open(io.BytesIO(oval_brain_png_bytes())).convert("L"), dtype=np.float32)
    volume = load_volume(raw_root / "ellipsoid_case" / "t1.nii.gz")
    assert volume.array.shape == (21, 96, 96)
    assert np.isfinite(volume.array).all()
    center_index = volume.array.shape[0] // 2
    np.testing.assert_array_equal(volume.array[center_index], original)
    assert np.corrcoef(volume.array[center_index].ravel(), original.ravel())[0, 1] > 0.99
    center_area = int(np.count_nonzero(volume.array[center_index] > 1e-3))
    mid_area = int(np.count_nonzero(volume.array[center_index + 4] > 1e-3))
    end_area = int(np.count_nonzero(volume.array[0] > 1e-3))
    assert end_area < 0.55 * center_area
    assert end_area < mid_area < center_area
    assert (workspace_root / "ellipsoid_case" / "input_manifest.json").is_file()


def test_512px_ellipsoidal_auto_isotropic_builds_rounded_finite_mesh(converter_client):
    client, raw_root, workspace_root = converter_client
    size = 512
    y, x = np.ogrid[:size, :size]
    center = (size - 1) / 2.0
    brain = ((x - center) / 177.0) ** 2 + ((y - center) / 205.0) ** 2 <= 1.0
    lesion = ((x - (center + 26.0)) / 18.0) ** 2 + ((y - (center - 18.0)) / 15.0) ** 2 <= 1.0
    image = np.zeros((size, size), dtype=np.uint8)
    image[brain] = 72
    image[lesion] = 235
    output = io.BytesIO()
    Image.fromarray(image, mode="L").save(output, format="PNG")

    data = conversion_data("rounded_512", extrusion="ellipsoidal_prior")
    data.pop("depth_slices")
    data["depth_mode"] = "auto_isotropic"
    response = client.post(
        "/api/cases/convert-2d-to-3d",
        data=data,
        files={"image": ("brain.png", output.getvalue(), "image/png")},
    )
    assert response.status_code == 201, response.text
    manifest = response.json()["manifest"]
    assert manifest["is_pseudo_3d"] is True
    assert manifest["exclude_from_clinical_benchmarks"] is True
    assert manifest["single_channel_replicated"] is True
    assert manifest["source_kind"] == "pseudo_3d_from_2d"
    assert manifest["auto_downsampled"] is True
    assert manifest["pseudo3d_visualization"]["available"] is True
    assert manifest["pseudo3d_visualization"]["method"] == "compact_local_ellipsoid_visualization_only"

    volume = load_volume(raw_root / "rounded_512" / "t1.nii.gz")
    assert volume.metadata.direction == (0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0)
    preview = load_npz_volume(workspace_root / "rounded_512" / manifest["pseudo3d_visualization"]["artifact"])
    preview_mask = preview.array.astype(bool)
    preview_slices = np.flatnonzero(np.any(preview_mask, axis=(1, 2)))
    assert preview_slices.size == 7
    assert preview_slices.size < 0.50 * volume.array.shape[0]
    assert preview_slices.min() > 0 and preview_slices.max() < volume.array.shape[0] - 1
    assert np.all(preview_mask <= (volume.array > 0.5))
    center_preview = preview_mask[volume.array.shape[0] // 2]
    lesion_y, lesion_x = np.nonzero(center_preview)
    assert abs(float(np.mean(lesion_x)) - 140.5) < 2.0
    assert abs(float(np.mean(lesion_y)) - 118.5) < 2.0
    assert manifest["pseudo3d_visualization"]["components"][0]["z_extent_slices"] == preview_slices.size
    assert volume.array.shape[1:] == (256, 256)
    mask = volume.array > 0.5
    mesh = mesh_binary_mask(
        mask,
        spacing_mm_zyx=volume.metadata.spacing_mm,
        origin_mm=volume.metadata.origin_mm,
        direction=volume.metadata.direction,
        detail="low",
    )
    assert mesh["vertex_count"] > 0 and mesh["triangle_count"] > 0
    bounds = mesh["bounds_mm"]["size_xyz"]
    assert bounds[0] >= 0.55 * min(bounds[1], bounds[2])
    positions = np.frombuffer(base64.b64decode(mesh["positions_b64"]), dtype="<f4")
    normals = np.frombuffer(base64.b64decode(mesh["normals_b64"]), dtype="<f4")
    assert np.isfinite(positions).all() and np.isfinite(normals).all()
    assert (workspace_root / "rounded_512" / manifest["pseudo3d_visualization"]["artifact"]).is_file()


def test_ellipsoidal_prior_auto_isotropic_depth_config_pdf_and_benchmark_guard(converter_client, tmp_path: Path):
    client, raw_root, workspace_root = converter_client
    config = client.get("/api/config").json()["convert_2d_to_3d"]
    assert "ellipsoidal_prior" in config["available_extrusion_modes"]
    data = conversion_data("ellipsoid_auto", extrusion="ellipsoidal_prior")
    data.pop("depth_slices")
    data["depth_mode"] = "auto_isotropic"
    response = client.post(
        "/api/cases/convert-2d-to-3d",
        data=data,
        files={"image": ("oval.png", oval_brain_png_bytes(), "image/png")},
    )
    assert response.status_code == 201, response.text
    manifest = response.json()["manifest"]
    assert manifest["depth_mode"] == "auto_isotropic"
    assert 9 <= manifest["depth_slices"] <= 63
    assert manifest["depth_slices"] % 2 == 1
    assert manifest["foreground_centroid_px"]["x"] > 0
    assert manifest["foreground_centroid_px"]["y"] > 0
    assert manifest["foreground_radii_px"]["x"] > 0
    assert manifest["foreground_radii_px"]["y"] > 0
    assert manifest["auto_depth_target_slices"] is not None

    with pytest.raises(ValueError, match="benchmark execution is refused"):
        _assert_benchmark_eligible(manifest)
    pdf = export_clinical_summary_pdf(
        tmp_path / "ellipsoid-report.pdf",
        manifest,
        data_source="SYNTHETIC_PHANTOM",
    )
    pdf_content = pdf.output_path.read_bytes()
    assert b"Ellipsoidal Symmetry Prior" in pdf_content
    assert b"ellipsoidal_prior" in pdf_content
    assert (raw_root / "ellipsoid_auto" / "t1.nii.gz").is_file()
    assert (workspace_root / "ellipsoid_auto" / "input_manifest.json").is_file()


def test_ellipsoidal_prior_without_distinct_bright_region_does_not_create_preview(converter_client):
    client, _, _ = converter_client
    size = 256
    y, x = np.ogrid[:size, :size]
    center = (size - 1) / 2.0
    brain = ((x - center) / 88.0) ** 2 + ((y - center) / 101.0) ** 2 <= 1.0
    image = np.zeros((size, size), dtype=np.uint8)
    image[brain] = 80
    output = io.BytesIO()
    Image.fromarray(image, mode="L").save(output, format="PNG")
    data = conversion_data("plain_brain", extrusion="ellipsoidal_prior")
    data.pop("depth_slices")
    data["depth_mode"] = "auto_isotropic"
    response = client.post(
        "/api/cases/convert-2d-to-3d",
        data=data,
        files={"image": ("plain.png", output.getvalue(), "image/png")},
    )
    assert response.status_code == 201, response.text
    manifest = response.json()["manifest"]
    assert manifest["pseudo3d_visualization"]["available"] is False
    assert manifest["is_pseudo_3d"] is True
    assert manifest["exclude_from_clinical_benchmarks"] is True


def test_ellipsoidal_prior_uniform_and_blank_images_use_finite_fallback(converter_client):
    client, raw_root, _ = converter_client
    for case_id, intensity in (("uniform_prior", 120), ("blank_prior", 0)):
        response = client.post(
            "/api/cases/convert-2d-to-3d",
            data=conversion_data(case_id, depth=9, extrusion="ellipsoidal_prior"),
            files={"image": image_file(f"{case_id}.png", intensity)},
        )
        assert response.status_code == 201, response.text
        manifest = response.json()["manifest"]
        assert manifest["foreground_contour_fallback"]["image"] is True
        assert manifest["pseudo3d_visualization"]["available"] is False
        assert any("centered circular geometric prior" in warning for warning in manifest["warnings"])
        assert np.isfinite(load_volume(raw_root / case_id / "t1.nii.gz").array).all()


def _small_symmetric_template() -> np.ndarray:
    z, y, x = np.ogrid[:41, :45, :43]
    center_x = 21.0
    shape = (
        ((z - 20.0) / 18.0) ** 2
        + ((y - 22.0) / 20.0) ** 2
        + ((x - center_x) / 19.0) ** 2
    ) <= 1.0
    fissure = (np.abs(x - center_x) <= 1.0) & (z > 8) & (z < 34) & (y > 9) & (y < 36)
    shape &= ~fissure
    return shape & shape[..., ::-1]


def _t1_like_brain_image(size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    y, x = np.ogrid[:size, :size]
    center = (size - 1) / 2.0
    brain = ((x - center) / 47.0) ** 2 + ((y - center) / 54.0) ** 2 <= 1.0
    image = np.zeros((size, size), dtype=np.uint8)
    image[brain] = 194
    ventricles = ((x - center) / 9.0) ** 2 + ((y - center) / 6.0) ** 2 <= 1.0
    image[ventricles] = 60
    lesion = ((x - (center + 31.0)) / 7.0) ** 2 + ((y - center) / 6.0) ** 2 <= 1.0
    image[lesion] = 255
    return image, lesion


def test_template_brain_aligns_and_saves_localized_bright_region(converter_client, monkeypatch):
    client, raw_root, workspace_root = converter_client
    from src.core import convert_2d_to_3d as converter

    metadata = {
        "template_source": "synthetic test template",
        "template_method": "mirrored binary shape for test only",
    }
    monkeypatch.setattr(converter, "_load_reference_brain_template", lambda path=None: (_small_symmetric_template(), metadata))
    image, lesion = _t1_like_brain_image()
    output = io.BytesIO()
    Image.fromarray(image, mode="L").save(output, format="PNG")
    data = conversion_data("template_brain_case", extrusion="template_brain")
    data.pop("depth_slices")
    data["depth_mode"] = "auto_isotropic"
    response = client.post(
        "/api/cases/convert-2d-to-3d",
        data=data,
        files={"image": ("t1_like.png", output.getvalue(), "image/png")},
    )
    assert response.status_code == 201, response.text
    manifest = response.json()["manifest"]
    assert manifest["template_guided"] is True
    assert manifest["template_source"] == metadata["template_source"]
    assert manifest["matched_slice_index"] is not None
    assert manifest["silhouette_iou"] > 0.35
    assert manifest["source_kind"] == "pseudo_3d_from_2d"
    assert manifest["is_pseudo_3d"] is True
    assert manifest["exclude_from_clinical_benchmarks"] is True
    assert manifest["bright_region_detected"] is True
    assert manifest["component_stats"]

    volume = load_volume(raw_root / "template_brain_case" / "t1.nii.gz")
    assert volume.array.shape[0] == manifest["depth_slices"]
    np.testing.assert_array_equal(volume.array[volume.array.shape[0] // 2], image.astype(np.float32))
    shell = load_npz_volume(workspace_root / "template_brain_case" / manifest["template_artifact"])
    preview = load_npz_volume(workspace_root / "template_brain_case" / manifest["pseudo3d_visualization"]["artifact"])
    shell_mask = shell.array.astype(bool)
    preview_mask = preview.array.astype(bool)
    assert np.all(preview_mask <= shell_mask)
    occupied_z = np.flatnonzero(np.any(preview_mask, axis=(1, 2)))
    assert occupied_z.size < 0.5 * shell_mask.shape[0]
    assert abs(float(occupied_z.min() + occupied_z.max()) / 2.0 - (shell_mask.shape[0] - 1) / 2.0) <= 1.0
    center_preview = preview_mask[shell_mask.shape[0] // 2]
    ys, xs = np.nonzero(center_preview)
    assert center_preview.any()
    assert abs(float(xs.mean()) - float(np.nonzero(lesion)[1].mean())) < 2.0
    assert abs(float(ys.mean()) - float(np.nonzero(lesion)[0].mean())) < 2.0


def test_template_brain_falls_back_when_local_template_is_missing(converter_client, monkeypatch):
    client, _, _ = converter_client
    from src.core import convert_2d_to_3d as converter

    monkeypatch.setattr(converter, "_load_reference_brain_template", lambda path=None: None)
    response = client.post(
        "/api/cases/convert-2d-to-3d",
        data=conversion_data("template_fallback", depth=9, extrusion="template_brain"),
        files={"image": image_file("fallback.png", 160)},
    )
    assert response.status_code == 201, response.text
    manifest = response.json()["manifest"]
    assert manifest["template_guided"] is False
    assert manifest["template_artifact"] is None
    assert any("ellipsoidal_prior was used instead" in warning for warning in manifest["warnings"])
    assert manifest["is_pseudo_3d"] is True
    assert manifest["exclude_from_clinical_benchmarks"] is True


def test_t1_like_bright_region_detector_handles_saturation_without_uniform_false_positive():
    from src.core.convert_2d_to_3d import _prominent_bright_region

    image, lesion = _t1_like_brain_image()
    y, x = np.ogrid[: image.shape[0], : image.shape[1]]
    center = (image.shape[0] - 1) / 2.0
    foreground = ((x - center) / 47.0) ** 2 + ((y - center) / 54.0) ** 2 <= 1.0
    detected = _prominent_bright_region(image.astype(np.float32), foreground)
    assert detected.any()
    assert np.count_nonzero(detected & lesion) / np.count_nonzero(detected | lesion) > 0.8
    uniform = np.zeros_like(image, dtype=np.float32)
    uniform[foreground] = 194.0
    assert not _prominent_bright_region(uniform, foreground).any()


def test_local_brain_template_is_symmetric_and_has_verified_tumor_free_source():
    from src.core.convert_2d_to_3d import _load_reference_brain_template

    loaded = _load_reference_brain_template()
    if loaded is None:
        pytest.skip("Local BraTS reference template is not part of an isolated test checkout")
    mask, metadata = loaded
    verification = metadata["source_case_verification"]
    assert np.array_equal(mask, mask[..., ::-1])
    assert verification["tumor_voxels_in_healthy_hemisphere"] == 0
    assert verification["tumor_voxels_within_midline_margin"] == 0
    assert verification["symmetry_iou"] == 1.0
    assert verification["connected_components"] == 1
    assert "BraTS20_Training_" in metadata["template_source"]


def test_recommended_template_mode_uses_built_local_asset_when_available(converter_client):
    from src.core.convert_2d_to_3d import _load_reference_brain_template

    if _load_reference_brain_template() is None:
        pytest.skip("Local BraTS reference template is not part of an isolated test checkout")
    client, _, _ = converter_client
    data = conversion_data("built_template_case", extrusion="template_brain")
    data.pop("depth_slices")
    data["depth_mode"] = "auto_isotropic"
    response = client.post(
        "/api/cases/convert-2d-to-3d",
        data=data,
        files={"image": ("brain.png", oval_brain_png_bytes(), "image/png")},
    )
    assert response.status_code == 201, response.text
    manifest = response.json()["manifest"]
    assert manifest["template_guided"] is True
    assert manifest["template_source"].startswith("BraTS20_Training_")
    assert 0.0 <= manifest["silhouette_iou"] <= 1.0
    assert manifest["matched_slice_index"] is not None

@pytest.mark.parametrize("mode,four_images", [
    ("template_brain", False), ("ellipsoidal_prior", False),
    ("gaussian_taper", False), ("constant_slab", False), ("ellipsoidal_prior", True),
])
def test_same_upload_matches_3d_center(converter_client, tmp_path, mode, four_images):
    client, _, workspace = converter_client
    image, _ = _t1_like_brain_image()
    stream = io.BytesIO()
    Image.fromarray(image).save(stream, format="PNG")
    photo = ("slice.png", stream.getvalue(), "image/png")
    files = {"image": photo}
    if four_images:
        files = {key: image_file(f"{key}.png", 80, size=image.shape[::-1]) for key in ("t1", "t1ce", "t2")}
        files["flair"] = photo
    with patch("src.api.app.TWO_D_UPLOADS_ROOT", tmp_path / "uploads"):
        analysis = client.post("/api/2d/upload", files={"file": photo}, data={"run_baseline": "true"})
        assert analysis.status_code == 200, analysis.text
        def artifact(name):
            return np.array(Image.open(io.BytesIO(client.get(analysis.json()["artifacts"][name]).content)))
        mask = artifact("upgraded_mask") > 0
        assert mask.any()
        np.testing.assert_array_equal((artifact("overlay") != artifact("preprocessed")[:, :, None]).any(axis=2), mask)
    result = client.post("/api/cases/convert-2d-to-3d", files=files,
                         data=conversion_data("sync_case", extrusion=mode))
    assert result.status_code == 201, result.text
    preview = result.json()["manifest"]["pseudo3d_visualization"]
    volume = load_npz_volume(workspace / "sync_case" / preview["artifact"]).array
    np.testing.assert_array_equal(volume[len(volume) // 2] > 0, mask)


def test_disconnected_bright_regions_survive_in_both_views():
    from src.core.convert_2d_to_3d import _prominent_bright_region, _compact_bright_region_volume
    y, x = np.ogrid[:128, :128]
    brain = (x - 64)**2 + (y - 64)**2 < 56**2
    image = np.where(brain, 90, 0).astype(np.float32)
    for center in [40, 86]:
        image[(x - center)**2 + (y - 64)**2 < 8**2] = 225
    region = _prominent_bright_region(image, brain)
    assert region[64, 40] and region[64, 86] and not region[64, 64]
    mask, stats = _compact_bright_region_volume(region, brain, 21, (1, 1, 1))
    assert len(stats["components"]) == 2
    np.testing.assert_array_equal(mask[10] > 0, region)
