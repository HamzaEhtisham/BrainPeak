"""Configurable T2-FLAIR/T1ce fusion into three tumor sub-regions."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from src.core.schemas import DataSource, StageResult
from src.segmentation.label_schema import TumorLabel


@dataclass(frozen=True, slots=True)
class FusionConfig:
    t2_flair_weight: float = 0.5
    t1ce_weight: float = 0.5
    edema_threshold: float = 1.5
    core_threshold: float = 2.0
    enhancing_threshold: float = 2.0

    def __post_init__(self) -> None:
        if self.t2_flair_weight < 0 or self.t1ce_weight < 0:
            raise ValueError("fusion weights must be non-negative")
        if self.t2_flair_weight + self.t1ce_weight <= 0:
            raise ValueError("at least one fusion weight must be positive")
        for name, value in (
            ("edema_threshold", self.edema_threshold),
            ("core_threshold", self.core_threshold),
            ("enhancing_threshold", self.enhancing_threshold),
        ):
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.core_threshold < self.edema_threshold:
            raise ValueError("core_threshold must be at least edema_threshold")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, object]) -> FusionConfig:
        return cls(
            t2_flair_weight=_as_float(mapping.get("t2_flair_weight", 0.5)),
            t1ce_weight=_as_float(mapping.get("t1ce_weight", 0.5)),
            edema_threshold=_as_float(mapping.get("edema_threshold", 1.5)),
            core_threshold=_as_float(mapping.get("core_threshold", 2.0)),
            enhancing_threshold=_as_float(mapping.get("enhancing_threshold", 2.0)),
        )


@dataclass(slots=True)
class FusionResult:
    labels: np.ndarray
    fusion_score: np.ndarray
    stage_result: StageResult


def _as_float(value: object) -> float:
    if not isinstance(value, (str, int, float)):
        raise TypeError(f"expected a numeric value, received {type(value).__name__}")
    return float(value)


def fuse_multimodal_tumor_regions(
    t2_flair: np.ndarray,
    t1ce: np.ndarray,
    brain_mask: np.ndarray,
    config: FusionConfig,
    *,
    data_source: DataSource,
    structural_t2: np.ndarray | None = None,
) -> FusionResult:
    """Return exclusive labels: 1 edema, 2 non-enhancing core, 3 enhancing."""

    flair = np.asarray(t2_flair, dtype=np.float32)
    ce = np.asarray(t1ce, dtype=np.float32)
    brain = np.asarray(brain_mask, dtype=bool)
    if flair.ndim != 3 or ce.ndim != 3:
        raise ValueError("multimodal fusion requires 3-D T2-FLAIR and T1ce volumes")
    if flair.shape != ce.shape or flair.shape != brain.shape:
        raise ValueError("T2-FLAIR, T1ce, and brain_mask shapes must match")
    if not np.isfinite(flair).all() or not np.isfinite(ce).all():
        raise ValueError("multimodal fusion requires finite input values")

    total_weight = config.t2_flair_weight + config.t1ce_weight
    fusion_score = (
        config.t2_flair_weight * flair + config.t1ce_weight * ce
    ) / total_weight
    enhancing = brain & (ce >= config.enhancing_threshold)
    core = brain & ~enhancing & (fusion_score >= config.core_threshold)
    edema = brain & ~enhancing & ~core & (fusion_score >= config.edema_threshold)
    if structural_t2 is not None:
        # For co-registered, z-normalized BraTS volumes, require local FLAIR/T2
        # support for contrast enhancement. Avoid isolated high T1ce voxels.
        t2 = np.asarray(structural_t2, dtype=np.float32)
        if t2.shape != brain.shape or not np.isfinite(t2).all():
            raise ValueError("T2 must be finite and match the brain grid")
        support = brain & (flair >= config.edema_threshold) & (t2 > 0)
        seeds = ndimage.binary_opening(support)
        groups, _ = ndimage.label(seeds)
        counts = np.bincount(groups.ravel())
        keep = counts >= max(32, int(brain.sum() * 0.0004))
        keep[0] = False
        neighborhood = ndimage.maximum_filter(keep[groups], size=9)
        enhancing = enhancing & neighborhood
        # Include low-contrast islands enclosed by a locally enhancing rim.
        rim = ndimage.binary_closing(enhancing, iterations=3)
        enclosed = ndimage.binary_fill_holes(rim)
        for z, plane in enumerate(rim):
            enclosed[z] |= ndimage.binary_fill_holes(plane)
        core = brain & ~enhancing & enclosed & (t2 > 0)
        edema = support & neighborhood & ~enhancing & ~core
    labels = np.zeros(flair.shape, dtype=np.uint8)
    labels[edema] = int(TumorLabel.EDEMA)
    labels[core] = int(TumorLabel.NON_ENHANCING_CORE)
    labels[enhancing] = int(TumorLabel.ENHANCING_TUMOR)
    warnings = [
        "Labels are exclusive and ordered by enhancing, non-enhancing core, then edema priority.",
        "Thresholds and modality weights require validation-data tuning; no clinical benchmark is inferred.",
    ]
    stage_result = StageResult(
        stage_name="multimodal_fusion",
        status="succeeded",
        data_source=data_source,
        metrics={
            "edema_voxel_count": int(np.count_nonzero(labels == int(TumorLabel.EDEMA))),
            "core_voxel_count": int(np.count_nonzero(labels == int(TumorLabel.NON_ENHANCING_CORE))),
            "enhancing_voxel_count": int(np.count_nonzero(labels == int(TumorLabel.ENHANCING_TUMOR))),
            "tumor_voxel_count": int(np.count_nonzero(labels > 0)),
        },
        warnings=warnings,
    ).complete()
    return FusionResult(labels=labels, fusion_score=fusion_score, stage_result=stage_result)
