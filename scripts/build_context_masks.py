"""Generate separate T2-assisted masks for preprocessed BraTS cases without replacing existing results."""
import json
from pathlib import Path
import yaml
from src.core.io_utils import ImageVolume, load_npz_volume, save_npz_volume
from src.segmentation.multimodal_fusion import FusionConfig, fuse_multimodal_tumor_regions
from src.segmentation.postprocess import PostprocessConfig, postprocess_labels


def main():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "configs/pipeline.yaml").read_text())["segmentation"]
    for folder in sorted((root / "data/workspace").glob("*/preprocessing")):
        case = folder.parent
        manifest = json.loads((case / "input_manifest.json").read_text())
        if not manifest.get("brats_prealigned") or manifest.get("source_kind") != "real_3d":
            continue
        target = case / "artifacts/t2_context_labels.npz"
        if target.exists():
            continue
        brain_file = max(folder.glob("*/brain_mask.npz"), key=lambda path: path.stat().st_mtime_ns, default=None)
        if not brain_file:
            continue
        brain = load_npz_volume(brain_file)
        arrays = {}
        for name in ("t2_flair", "t1ce", "t2"):
            volume = load_npz_volume(brain_file.with_name(name + "_normalized.npz"))
            for field in ("shape", "spacing_mm", "origin_mm", "direction", "coordinate_system"):
                if getattr(volume.metadata, field) != getattr(brain.metadata, field):
                    raise ValueError(f"{case.name}: {name} geometry mismatch")
            arrays[name] = volume.array
        fusion = fuse_multimodal_tumor_regions(
            arrays["t2_flair"], arrays["t1ce"], brain.array,
            FusionConfig.from_mapping(config["fusion"]), structural_t2=arrays["t2"], data_source="REAL_SCAN",
        )
        result = postprocess_labels(fusion.labels, brain.array, PostprocessConfig.from_mapping(config["postprocess"]),
                                    data_source="REAL_SCAN")
        save_npz_volume(target, ImageVolume(result.labels, brain.metadata.model_copy(update={"sequence": "t2_context"})))
        print(case.name, result.label_counts, flush=True)


if __name__ == "__main__":
    main()
