"""Classical multimodal segmentation stages."""

from .multimodal_fusion import FusionConfig, FusionResult, fuse_multimodal_tumor_regions
from .postprocess import PostprocessConfig, PostprocessResult, postprocess_labels
from .watershed_mc import WatershedConfig, WatershedResult, run_marker_controlled_watershed

__all__ = [
    "FusionConfig",
    "FusionResult",
    "PostprocessConfig",
    "PostprocessResult",
    "WatershedConfig",
    "WatershedResult",
    "fuse_multimodal_tumor_regions",
    "postprocess_labels",
    "run_marker_controlled_watershed",
]
