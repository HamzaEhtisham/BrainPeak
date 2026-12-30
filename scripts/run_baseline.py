"""Run the verified 2-D baseline on a local NPZ volume."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import yaml

from src.baselines.mustaqeem_2012 import Mustaqeem2012Config, run_mustaqeem_2012
from src.core.io_utils import load_npz_volume


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Local metadata-preserving .npz volume")
    parser.add_argument("--output", required=True, type=Path, help="JSON stage-result output")
    parser.add_argument("--slice-index", type=int, default=None)
    parser.add_argument("--data-source", choices=("SYNTHETIC_PHANTOM", "REAL_SCAN"), default="SYNTHETIC_PHANTOM")
    args = parser.parse_args()
    volume = load_npz_volume(args.input)
    slice_index = volume.array.shape[0] // 2 if args.slice_index is None else args.slice_index
    if not 0 <= slice_index < volume.array.shape[0]:
        raise ValueError("slice-index is outside the volume")
    pipeline_config = yaml.safe_load(Path("configs/pipeline.yaml").read_text(encoding="utf-8"))
    config = Mustaqeem2012Config.from_mapping(pipeline_config["baseline"]["mustaqeem_2012"])
    result = run_mustaqeem_2012(volume.array[slice_index], config, data_source=args.data_source)
    payload = {
        "data_source": args.data_source,
        "input": str(args.input),
        "slice_index": slice_index,
        "tumor_pixel_count": int(np.count_nonzero(result.tumor_mask)),
        "stage_result": result.stage_result.model_dump(mode="json"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
