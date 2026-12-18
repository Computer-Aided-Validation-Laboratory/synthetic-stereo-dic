# --------------------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# --------------------------------------------------------------------------------------

"""Rasterize target PDF or SVG artwork onto a Riley-compatible texel grid."""

import argparse
import subprocess
import sys
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from targets_cal.cal_target_setup import (
    MANIFEST,
    ROOT,
    TARGET_IDS,
    TARGET_IMAGE_HEIGHT_PX,
    TARGET_PITCH_MM,
    TEXTURE_OVERSAMPLING,
    describe_target,
    load_targets,
    target_leaf,
)

SOURCE_OVERSAMPLING = 2
TEXTURE_DIR = ROOT / "targets_cal" / "generated"


def rasterize(
    target: dict,
    pitch_mm: float,
    oversampling: int,
    image_height_px: int = TARGET_IMAGE_HEIGHT_PX,
) -> Path:
    info = describe_target(target, pitch_mm)
    width, height = info["plate_size_mm"]
    intervals_y = image_height_px * oversampling
    intervals_x = ceil(intervals_y * width / height)
    x0, y0, x1, y1 = info["crop_xyxy_pt"]
    dpi = ceil(
        72 * SOURCE_OVERSAMPLING * max(intervals_x / (x1 - x0), intervals_y / (y1 - y0))
    )
    source = MANIFEST.parent / info["source"]
    with TemporaryDirectory() as directory:
        work = Path(directory)
        if source.suffix.lower() == ".svg":
            pdf = work / "source.pdf"
            subprocess.run(
                [
                    "inkscape",
                    str(source),
                    "--export-area-page",
                    f"--export-filename={pdf}",
                ],
                check=True,
            )
        elif source.suffix.lower() == ".pdf":
            pdf = source
        else:
            raise ValueError(f"Unsupported target artwork format: {source}")
        page = str(info["page"])
        subprocess.run(
            [
                "pdftoppm",
                "-gray",
                "-r",
                str(dpi),
                "-f",
                page,
                "-l",
                page,
                "-singlefile",
                str(pdf),
                str(work / "source"),
            ],
            check=True,
        )
        with Image.open(work / "source.pgm") as image:
            raster = np.asarray(image, dtype=np.float32)

    # PDF raster indices refer to pixel centres. Riley uses u*(W-1), v*(H-1),
    # so the first and last texture centres must coincide with the plate edges.
    # Store row zero at the bottom of the plate (v=0).
    x = np.linspace(x0, x1, intervals_x + 1) * dpi / 72 - 0.5
    y = np.linspace(y1, y0, intervals_y + 1) * dpi / 72 - 0.5
    if (
        x.min() < 0
        or y.min() < 0
        or x.max() > raster.shape[1] - 1
        or y.max() > raster.shape[0] - 1
    ):
        raise ValueError("The target crop must lie inside the source artwork page")
    yy, xx = np.meshgrid(y, x, indexing="ij")
    sampled = map_coordinates(raster, (yy, xx), order=1)
    result = TEXTURE_DIR / f"{target_leaf(target, pitch_mm)}_t{oversampling}.tiff"
    result.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.rint(sampled).astype(np.uint8)).save(result)
    print(f"{result}: {intervals_x + 1} × {intervals_y + 1} texels", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="*")
    parser.add_argument("--pitch-mm", type=float, default=TARGET_PITCH_MM)
    parser.add_argument("--oversampling", type=int, default=TEXTURE_OVERSAMPLING)
    args = parser.parse_args()
    if args.oversampling < 1:
        parser.error("oversampling must be at least one")
    for target in load_targets(tuple(args.tags) or TARGET_IDS):
        rasterize(target, args.pitch_mm, args.oversampling)


if __name__ == "__main__":
    main()
