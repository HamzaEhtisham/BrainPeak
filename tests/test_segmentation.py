"""Synthetic-only Phase 4 segmentation tests."""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np
import yaml

from src.segmentation.label_schema import TUMOR_LABELS, TumorLabel
from src.segmentation.multimodal_fusion import FusionConfig, fuse_multimodal_tumor_regions
from src.segmentation.postprocess import PostprocessConfig, postprocess_labels
from src.segmentation.watershed_mc import WatershedConfig, run_marker_controlled_watershed


def synthetic_multimodal_phantom() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    shape = (33, 35, 37)
    z, y, x = np.indices(shape, dtype=np.float32)
    center = (np.asarray(shape, dtype=np.float32) - 1.0) / 2.0
    brain = (((z - center[0]) / 14.0) ** 2
             + ((y - center[1]) / 15.0) ** 2
             + ((x - center[2]) / 16.0) ** 2) <= 1.0
    edema_region = (((z - center[0]) / 10.0) ** 2
                    + ((y - center[1]) / 11.0) ** 2
                    + ((x - center[2]) / 12.0) ** 2) <= 1.0
    core_region = (((z - center[0]) / 6.0) ** 2
                   + ((y - center[1]) / 7.0) ** 2
                   + ((x - center[2]) / 8.0) ** 2) <= 1.0
    enhancing_region = (((z - center[0]) / 3.0) ** 2
                        + ((y - center[1]) / 3.5) ** 2
                        + ((x - center[2]) / 4.0) ** 2) <= 1.0
    flair = np.zeros(shape, dtype=np.float32)
    t1ce = np.zeros(shape, dtype=np.float32)
    flair[brain] = 0.2
    flair[edema_region] = 3.0
    flair[core_region] = 3.0
    flair[enhancing_region] = 3.0
    t1ce[brain] = 0.1
    t1ce[edema_region] = 0.5
    t1ce[core_region] = 1.5
    t1ce[enhancing_region] = 2.5
    return flair, t1ce, brain


class SegmentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "pipeline.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        segmentation = config["segmentation"]
        cls.watershed_config = WatershedConfig.from_mapping(segmentation["watershed"])
        cls.fusion_config = FusionConfig.from_mapping(segmentation["fusion"])
        cls.postprocess_config = PostprocessConfig.from_mapping(segmentation["postprocess"])
        cls.label_config = segmentation["labels"]

    def test_config_and_code_share_label_ids_and_colors(self) -> None:
        configured = self.label_config
        self.assertEqual(configured["edema"], int(TumorLabel.EDEMA))
        self.assertEqual(configured["non_enhancing_core"], int(TumorLabel.NON_ENHANCING_CORE))
        self.assertEqual(configured["enhancing_tumor"], int(TumorLabel.ENHANCING_TUMOR))
        self.assertEqual(TUMOR_LABELS[int(TumorLabel.EDEMA)]["color"], configured["colors"]["edema"])
        self.assertEqual(TUMOR_LABELS[int(TumorLabel.NON_ENHANCING_CORE)]["color"], configured["colors"]["non_enhancing_core"])
        self.assertEqual(TUMOR_LABELS[int(TumorLabel.ENHANCING_TUMOR)]["color"], configured["colors"]["enhancing_tumor"])

    def test_multimodal_fusion_produces_three_exclusive_regions(self) -> None:
        flair, t1ce, brain = synthetic_multimodal_phantom()
        result = fuse_multimodal_tumor_regions(
            flair,
            t1ce,
            brain,
            self.fusion_config,
            data_source="SYNTHETIC_PHANTOM",
        )
        self.assertEqual(result.stage_result.data_source, "SYNTHETIC_PHANTOM")
        self.assertFalse(result.stage_result.fallback_used)
        self.assertTrue(np.all(np.isin(result.labels, (0, 1, 2, 3))))
        self.assertGreater(np.count_nonzero(result.labels == 1), 0)
        self.assertGreater(np.count_nonzero(result.labels == 2), 0)
        self.assertGreater(np.count_nonzero(result.labels == 3), 0)
        self.assertEqual(np.count_nonzero(result.labels[~brain]), 0)

    def test_marker_controlled_watershed_is_brain_constrained(self) -> None:
        flair, t1ce, brain = synthetic_multimodal_phantom()
        fusion = fuse_multimodal_tumor_regions(
            flair,
            t1ce,
            brain,
            self.fusion_config,
            data_source="SYNTHETIC_PHANTOM",
        )
        watershed_config = WatershedConfig(
            compactness=0.0,
            distance_minimum=2.0,
            intensity_threshold=1.5,
            connectivity=26,
            minimum_marker_voxels=1,
        )
        result = run_marker_controlled_watershed(
            fusion.fusion_score,
            brain,
            watershed_config,
            data_source="SYNTHETIC_PHANTOM",
        )
        self.assertEqual(result.labels.dtype, np.int32)
        self.assertEqual(result.labels.shape, brain.shape)
        self.assertGreater(np.count_nonzero(result.marker_mask), 0)
        self.assertGreater(np.count_nonzero(result.labels), 0)
        self.assertEqual(np.count_nonzero(result.labels[~brain]), 0)
        self.assertEqual(result.stage_result.data_source, "SYNTHETIC_PHANTOM")

    def test_postprocess_removes_small_components_and_preserves_label_integrity(self) -> None:
        _, _, brain = synthetic_multimodal_phantom()
        labels = np.zeros(brain.shape, dtype=np.uint8)
        labels[brain] = 1
        labels[16:23, 16:23, 16:23] = 2
        labels[0, 0, 0] = 3  # outside-brain noise must be discarded
        result = postprocess_labels(
            labels,
            brain,
            PostprocessConfig(min_component_voxels=10, closing_radius_voxels=1, connectivity=26),
            data_source="SYNTHETIC_PHANTOM",
        )
        self.assertTrue(np.all(np.isin(result.labels, (0, 1, 2, 3))))
        self.assertEqual(np.count_nonzero(result.labels[~brain]), 0)
        self.assertEqual(result.stage_result.metrics["label_integrity_ok"], True)
        self.assertEqual(result.stage_result.data_source, "SYNTHETIC_PHANTOM")

    def test_closing_does_not_restore_voxels_outside_brain_mask(self) -> None:
        brain = np.ones((9, 9, 9), dtype=bool)
        brain[4, 4, 4] = False
        labels = brain.astype(np.uint8)

        result = postprocess_labels(
            labels,
            brain,
            PostprocessConfig(min_component_voxels=1, closing_radius_voxels=1, connectivity=26),
            data_source="SYNTHETIC_PHANTOM",
        )

        self.assertEqual(np.count_nonzero(result.labels[~brain]), 0)
        self.assertTrue(result.stage_result.metrics["label_integrity_ok"])

    def test_unknown_label_ids_fail_loudly(self) -> None:
        _, _, brain = synthetic_multimodal_phantom()
        labels = np.zeros(brain.shape, dtype=np.uint8)
        labels[tuple(np.asarray(brain.shape) // 2)] = 9
        with self.assertRaises(ValueError):
            postprocess_labels(
                labels,
                brain,
                self.postprocess_config,
                data_source="SYNTHETIC_PHANTOM",
            )


if __name__ == "__main__":
    unittest.main()


def test_t2_context_suppresses_isolated_enhancement():
    flair, ce, brain = synthetic_multimodal_phantom()
    ce[3, 4, 5] = 4
    brain[3, 4, 5] = True
    result = fuse_multimodal_tumor_regions(flair, ce, brain, FusionConfig(),
                                           structural_t2=flair, data_source="SYNTHETIC_PHANTOM")
    assert result.labels[3, 4, 5] == 0
    assert result.labels[16, 17, 18] == 3
    assert np.any(result.labels == 1)
