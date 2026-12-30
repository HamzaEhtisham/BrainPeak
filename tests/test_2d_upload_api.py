from __future__ import annotations

import importlib
import io
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
import pytest

from src.api.app import app

DISCLAIMER = (
    "Single 2D image analysis only (pixel space). Physical voxel spacing (mm), "
    "3D volume (cm³), and RANO 2.0 measurements require multi-slice volumetric "
    "scans (NIfTI, NRRD, or DICOM)."
)
MAX_UPLOAD_BYTES = 50 * 1024 * 1024


def synthetic_slice() -> np.ndarray:
    """Return a deterministic, synthetic 2D intensity phantom for tests only."""
    yy, xx = np.mgrid[:64, :64]
    head = ((xx - 32) / 25) ** 2 + ((yy - 32) / 29) ** 2 <= 1
    bright_region = ((xx - 39) / 7) ** 2 + ((yy - 30) / 9) ** 2 <= 1
    image = np.zeros((64, 64), dtype=np.uint8)
    image[head] = 75 + ((xx[head] + yy[head]) % 35).astype(np.uint8)
    image[bright_region] = 220
    return image


def encoded_image(format_name: str = "PNG", mode: str = "L") -> bytes:
    image = Image.fromarray(synthetic_slice(), mode="L")
    if mode == "RGB":
        image = image.convert("RGB")
    elif mode == "RGBA":
        image = image.convert("RGBA")
    elif mode == "I;16":
        image = Image.fromarray(synthetic_slice().astype(np.uint16) * 257)
    output = io.BytesIO()
    image.save(output, format=format_name)
    return output.getvalue()


@pytest.fixture

def local_client(tmp_path: Path):
    with patch("src.api.app.TWO_D_UPLOADS_ROOT", tmp_path):
        yield TestClient(app)


def test_config_exposes_upload_limits_without_model_configuration(local_client):
    response = local_client.get("/api/config")
    assert response.status_code == 200
    config = response.json()
    assert config["image_2d"]["max_upload_size_mb"] == 50
    assert config["image_2d"]["max_input_pixels"] == 16_777_216
    assert config["image_2d"]["max_working_side_px"] == 1024
    assert config["convert_2d_to_3d"]["max_image_mb"] == 50
    assert config["convert_2d_to_3d"]["max_case_total_mb"] == 2000
    assert config["convert_2d_to_3d"]["max_pixels"] == 16_777_216
    assert config["convert_2d_to_3d"]["max_working_side_px"] == 1024
    assert "ai_hybrid" not in config


def upload(client: TestClient, payload: bytes, filename: str, **fields: str):
    return client.post(
        "/api/2d/upload",
        files={"file": (filename, payload, "application/octet-stream")},
        data=fields,
    )


@pytest.mark.parametrize(("format_name", "filename"), [("PNG", "slice.png"), ("JPEG", "slice.jpg")])
def test_valid_upload_returns_pixel_only_results_and_png_artifacts(local_client, format_name, filename):
    response = upload(
        local_client,
        encoded_image(format_name),
        filename,
        run_baseline="true",
        generate_relief="true",
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["mode"] == "2d_image_only"
    assert result["volumetric_reconstruction"] is False
    assert result["disclaimer"] == DISCLAIMER
    assert result["volume_cm3"] is None
    assert result["rano_diameters_mm"] is None
    assert result["pyradiomics_used"] is False
    assert result["dimensions"] == {"width_px": 64, "height_px": 64}
    assert result["original_format"] == format_name
    assert result["methods"]["baseline_2012"]["available"] is True
    assert result["methods"]["upgraded_2d"]["available"] is True
    assert result["relief_preview_title"] == (
        "Intensity Surface Visualization Only — NOT a 3D Volumetric Reconstruction"
    )
    assert "relief_preview" in result["artifacts"]
    for artifact_url in result["artifacts"].values():
        artifact_response = local_client.get(artifact_url)
        assert artifact_response.status_code == 200
        assert artifact_response.headers["content-type"].startswith("image/png")
        assert artifact_response.content.startswith(b"\x89PNG\r\n\x1a\n")


def test_large_2d_photo_is_resized_for_analysis_but_original_is_preserved(local_client):
    source = io.BytesIO()
    Image.new("RGB", (2048, 2048), (80, 100, 120)).save(source, format="JPEG", quality=90)

    response = upload(local_client, source.getvalue(), "large_photo.jpg", run_baseline="false")

    assert response.status_code == 200, response.text
    result = response.json()
    assert result["mode"] == "2d_image_only"
    assert result["volumetric_reconstruction"] is False
    assert result["volume_cm3"] is None
    assert result["rano_diameters_mm"] is None
    assert result["original_dimensions"] == {"width_px": 2048, "height_px": 2048}
    assert result["original_dimensions_px"] == {"width_px": 2048, "height_px": 2048}
    assert result["working_dimensions_px"] == {"width_px": 1024, "height_px": 1024}
    assert result["dimensions"] == {"width_px": 1024, "height_px": 1024}
    assert result["auto_downsampled"] is True
    assert result["downsampled_for_cpu"] is True
    assert any("resized for CPU-safe pixel-space processing" in warning for warning in result["warnings"])

    original = local_client.get(result["artifacts"]["original"])
    analyzed = local_client.get(result["artifacts"]["preprocessed"])
    with Image.open(io.BytesIO(original.content)) as original_image:
        assert original_image.size == (2048, 2048)
    with Image.open(io.BytesIO(analyzed.content)) as analyzed_image:
        assert analyzed_image.size == (1024, 1024)


def test_rgba_and_16_bit_png_are_decoded_as_grayscale(local_client):
    for payload, filename in ((encoded_image("PNG", "RGBA"), "slice_rgba.png"), (encoded_image("PNG", "I;16"), "slice_16.png")):
        response = upload(local_client, payload, filename, run_baseline="false")
        assert response.status_code == 200, response.text
        assert response.json()["mode"] == "2d_image_only"
        assert response.json()["methods"]["upgraded_2d"]["available"] is True


def test_invalid_extension_spoofed_bytes_tiny_image_and_traversal_are_rejected(local_client):
    assert upload(local_client, encoded_image(), "scan.txt").status_code == 400
    assert upload(local_client, b"not an image", "spoof.png").status_code == 400
    assert upload(local_client, encoded_image(), "../../evil.png").status_code == 400
    tiny = io.BytesIO()
    Image.new("L", (16, 32), 90).save(tiny, format="PNG")
    assert upload(local_client, tiny.getvalue(), "tiny.png").status_code == 400


def test_oversized_upload_is_rejected_with_413(local_client, monkeypatch):
    from dataclasses import replace

    app_module = importlib.import_module("src.api.app")

    image_config, baseline_config = app_module._two_d_config()
    monkeypatch.setattr(
        app_module,
        "_two_d_config",
        lambda: (replace(image_config, max_upload_size_mb=1), baseline_config),
    )
    response = upload(local_client, b"x" * (1024 * 1024 + 1), "large.png")
    assert response.status_code == 413


def test_image_above_16mp_is_rejected_before_decode(local_client, monkeypatch):
    class OversizedProbe:
        size = (4097, 4097)
        mode = "L"
        format = "PNG"

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def verify(self):
            raise AssertionError("pixel cap should reject before decoding")

    monkeypatch.setattr("src.core.image_2d_pipeline.Image.open", lambda *_args, **_kwargs: OversizedProbe())
    response = upload(local_client, b"synthetic", "too_many_pixels.png", run_baseline="false")
    assert response.status_code == 400
    assert "16785409 pixels" in response.json()["detail"]


def test_artifact_allowlist_blocks_arbitrary_and_traversal_names(local_client):
    response = upload(local_client, encoded_image(), "allowlist.png", run_baseline="false")
    assert response.status_code == 200, response.text
    upload_id = response.json()["upload_id"]
    assert local_client.get(f"/api/2d/uploads/{upload_id}/artifacts/result").status_code == 404
    assert local_client.get(f"/api/2d/uploads/{upload_id}/artifacts/%2E%2E%2Fresult.json").status_code == 404
    assert local_client.get("/api/2d/uploads/../result").status_code in {400, 404}


def test_upload_list_detail_and_delete_lifecycle(local_client):
    response = upload(local_client, encoded_image(), "lifecycle.png", run_baseline="false")
    assert response.status_code == 200, response.text
    upload_id = response.json()["upload_id"]

    listing = local_client.get("/api/2d/uploads")
    assert listing.status_code == 200
    listing_body = listing.json()
    assert listing_body["mode"] == "2d_image_only"
    assert listing_body["volumetric_reconstruction"] is False
    assert listing_body["disclaimer"] == DISCLAIMER
    assert listing_body["uploads"][0]["upload_id"] == upload_id

    detail = local_client.get(f"/api/2d/uploads/{upload_id}")
    assert detail.status_code == 200
    assert detail.json()["upload_id"] == upload_id

    deleted = local_client.delete(f"/api/2d/uploads/{upload_id}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert local_client.get(f"/api/2d/uploads/{upload_id}").status_code == 404


def test_invalid_upload_id_is_rejected(local_client):
    assert local_client.get("/api/2d/uploads/not-a-valid-id").status_code == 400
