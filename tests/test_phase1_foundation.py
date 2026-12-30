"""Phase 1 contract tests using only a generated 3-D synthetic phantom."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml
from pydantic import ValidationError

from src.core.io_utils import ImageVolume, load_npz_volume, save_npz_volume
from src.core.schemas import ImageMetadata, StageResult
from src.core.storage import WorkspaceStore, parameter_hash, sha256_file


def ellipsoid_phantom(shape: tuple[int, int, int] = (17, 19, 21)) -> np.ndarray:
    """Create a deterministic ellipsoid with known support for local testing."""

    z, y, x = np.indices(shape, dtype=np.float32)
    center = (np.asarray(shape, dtype=np.float32) - 1.0) / 2.0
    radii = np.asarray((5.0, 6.0, 7.0), dtype=np.float32)
    ellipsoid = (((z - center[0]) / radii[0]) ** 2
                  + ((y - center[1]) / radii[1]) ** 2
                  + ((x - center[2]) / radii[2]) ** 2) <= 1.0
    return np.where(ellipsoid, 100.0, 0.0).astype(np.float32)


class Phase1FoundationTests(unittest.TestCase):
    def test_config_is_offline_and_synthetic_by_default(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "pipeline.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        self.assertTrue(config["project"]["offline_only"])
        self.assertEqual(config["project"]["data_source"], "SYNTHETIC_PHANTOM")
        self.assertEqual(config["io"]["preferred_artifact_format"], "npz")

    def test_metadata_and_volume_round_trip(self) -> None:
        array = ellipsoid_phantom()
        metadata = ImageMetadata(
            shape=array.shape,
            spacing_mm=(1.2, 1.3, 1.4),
            origin_mm=(-10.0, 2.5, 4.0),
            sequence="synthetic_t2_flair",
            source_path="synthetic://ellipsoid-phantom",
        )
        volume = ImageVolume(array=array, metadata=metadata)

        with tempfile.TemporaryDirectory() as temporary_directory:
            path = save_npz_volume(Path(temporary_directory) / "phantom.npz", volume)
            loaded = load_npz_volume(path)
            np.testing.assert_array_equal(loaded.array, array)
            self.assertEqual(loaded.metadata, metadata)
            self.assertEqual(sha256_file(path), sha256_file(path))

    def test_stage_result_requires_explicit_fallback_reason(self) -> None:
        with self.assertRaises(ValidationError):
            StageResult(
                stage_name="phase1_test",
                data_source="SYNTHETIC_PHANTOM",
                fallback_used=True,
            )

        result = StageResult(
            stage_name="phase1_test",
            status="succeeded",
            data_source="SYNTHETIC_PHANTOM",
            metrics={"voxel_count": int(np.count_nonzero(ellipsoid_phantom()))},
        )
        completed = result.complete()
        self.assertEqual(completed.status, "succeeded")
        self.assertIsNotNone(completed.finished_at)

    def test_workspace_cache_is_deterministic_and_case_scoped(self) -> None:
        parameters = {"threshold": 0.5, "spacing_mm": [1.0, 1.0, 1.0]}
        self.assertEqual(parameter_hash(parameters), parameter_hash({"spacing_mm": [1.0, 1.0, 1.0], "threshold": 0.5}))

        with tempfile.TemporaryDirectory() as temporary_directory:
            store = WorkspaceStore(temporary_directory, "synthetic_case_001")
            cache_path = store.write_cache_bytes("quality_gate", parameters, b"synthetic-result")
            self.assertTrue(store.has_cache("quality_gate", parameters, suffix=".bin"))
            self.assertEqual(
                store.read_cache_bytes("quality_gate", parameters, suffix=".bin"),
                b"synthetic-result",
            )
            self.assertTrue(cache_path.is_file())
            with self.assertRaises(ValueError):
                store.artifact_path("../../outside.json")

    def test_invalid_volume_shape_is_rejected(self) -> None:
        metadata = ImageMetadata(shape=(2, 2, 2), spacing_mm=(1.0, 1.0, 1.0))
        with self.assertRaises(ValueError):
            ImageVolume(array=np.zeros((2, 2), dtype=np.float32), metadata=metadata)


if __name__ == "__main__":
    unittest.main()
