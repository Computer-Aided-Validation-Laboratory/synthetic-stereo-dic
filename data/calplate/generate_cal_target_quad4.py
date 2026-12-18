# --------------------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# --------------------------------------------------------------------------------------

"""Write the centred metric Quad4 plate and material UVs for calibration art."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from targets_cal.cal_target_setup import (
    ROOT,
    TARGET_IDS,
    TARGET_PITCH_MM,
    describe_target,
    load_targets,
    maker_tag,
    target_leaf,
)

OUTPUT_DIR = ROOT / "data" / "calplate"


def generate(
    target: dict,
    pitch_mm: float,
    case_tag: str = "",
) -> Path:
    metadata = describe_target(target, pitch_mm)
    half_width, half_height = np.asarray(metadata["plate_size_mm"]) / 2000
    coords = [
        [-half_width, -half_height, 0],
        [half_width, -half_height, 0],
        [half_width, half_height, 0],
        [-half_width, half_height, 0],
    ]
    if case_tag:
        folder_name = f"{case_tag}_caltarg_{maker_tag(target)}"
    else:
        folder_name = target_leaf(target, pitch_mm)
    output = OUTPUT_DIR / folder_name
    output.mkdir(parents=True, exist_ok=True)
    np.savetxt(output / "coords.csv", coords, delimiter=",", fmt="%.17g")
    np.savetxt(output / "connect.csv", [[0, 1, 2, 3]], delimiter=",", fmt="%d")
    np.savetxt(
        output / "uvs.csv", [[0, 0], [1, 0], [1, 1], [0, 1]], delimiter=",", fmt="%d"
    )
    metadata["coordinate_units"] = "m"
    metadata["uv_origin"] = "bottom_left"
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="*")
    parser.add_argument("--pitch-mm", type=float, default=TARGET_PITCH_MM)
    parser.add_argument("--case", type=str, default="")
    args = parser.parse_args()
    for target in load_targets(tuple(args.tags) or TARGET_IDS):
        print(generate(target, args.pitch_mm, case_tag=args.case))


if __name__ == "__main__":
    main()
