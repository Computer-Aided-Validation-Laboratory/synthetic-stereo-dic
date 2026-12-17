# --------------------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# --------------------------------------------------------------------------------------
"""Recover a Pyvale stereo calibration from one rendered dot-target case."""

import csv
import json
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from pyvale import calib

OUT_DIR = Path(__file__).resolve().parents[1] / "out"
CASE = "fs3d_render_calibration_correlated_solutions_faceon_left"
NUM_THREADS = 12
OPTIMIZE_DISTORTION = False  # The synthetic cameras are configured without distortion.
MAX_ITER = 40
PRECISION = 0.001
DOT_THRESHOLD = 80  # 8-bit grayscale threshold below the neutral renderer background.
MIN_DOT_AREA_PX2 = 20


def detect_grid(
    path: Path, columns: int, rows: int
) -> tuple[NDArray[np.float64], tuple[int, int]]:
    """Find dark dot silhouettes and order them from the bottom-left grid dot."""
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Could not read {path}")
    # External contours give the same treatment to filled and hollow dots.
    contours, _ = cv2.findContours(
        cv2.inRange(gray, 0, DOT_THRESHOLD - 1),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )
    centres = np.array(
        [
            cv2.fitEllipse(contour)[0]
            for contour in contours
            if len(contour) >= 5 and cv2.contourArea(contour) >= MIN_DOT_AREA_PX2
        ],
        dtype=np.float64,
    )
    if len(centres) != columns * rows:
        raise ValueError(f"{path}: found {len(centres)} of {columns * rows} dots")

    # The rendered poses keep the board near upright. The extreme dots
    # identify its corners even with tilt and perspective.
    x, y = centres.T
    corners = centres[
        [
            np.argmin(x - y),
            np.argmax(x + y),
            np.argmax(x - y),
            np.argmin(x + y),
        ]
    ].astype(np.float32)
    transform = cv2.getPerspectiveTransform(
        corners,
        np.array(
            [(0, 0), (columns - 1, 0), (columns - 1, rows - 1), (0, rows - 1)],
            dtype=np.float32,
        ),
    )
    rectified = cv2.perspectiveTransform(centres[None], transform)[0]
    indices = np.rint(rectified).astype(int)
    if (
        np.max(np.abs(rectified - indices)) > 0.25
        or np.any(indices < 0)
        or np.any(indices >= (columns, rows))
        or len(np.unique(indices, axis=0)) != columns * rows
    ):
        raise ValueError(f"{path}: could not index a complete dot grid")
    order = np.lexsort((indices[:, 0], indices[:, 1]))
    return centres[order], gray.shape[::-1]


def write_comparison(expected_path: Path, recovered_path: Path, output: Path) -> None:
    """Compare the native Pyvale fields, including their units and conventions."""
    with expected_path.open(newline="") as stream:
        expected = {name: float(value) for name, value in csv.reader(stream)}
    with recovered_path.open(newline="") as stream:
        recovered = {name: float(value) for name, value in csv.reader(stream)}
    if expected.keys() != recovered.keys():
        raise ValueError("Renderer and recovered calibration fields differ")

    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["parameter", "expected", "recovered", "difference", "percent_difference"]
        )
        print(
            f"{'parameter':<16} {'expected':>16} {'recovered':>16} {'difference':>16} {'diff (%)':>13}"
        )
        for name, truth in expected.items():
            actual = recovered[name]
            difference = actual - truth
            percent = difference / abs(truth) * 100 if abs(truth) > 1e-9 else None
            writer.writerow([name, truth, actual, difference, percent])
            percentage_text = "n/a" if percent is None else f"{percent:.6g}"
            print(
                f"{name:<16} {truth:>16.9g} {actual:>16.9g} {difference:>16.9g} {percentage_text:>13}"
            )


def run_case(case: str) -> Path:
    """Calibrate the case and write the DIC-ready file and truth comparison."""
    source = OUT_DIR / case
    metadata = json.loads((source / "calibration_target.json").read_text())
    columns, rows = metadata["grid_columns_rows"]
    pitch = metadata["dot_pitch_mm"]
    grid = np.zeros((rows * columns, 3))
    grid[:, 0] = np.tile(np.arange(columns), rows) * pitch
    grid[:, 1] = np.repeat(np.arange(rows), columns) * pitch

    frames0 = {path.stem[5:]: path for path in source.glob("cam0_frame*.tiff")}
    frames1 = {path.stem[5:]: path for path in source.glob("cam1_frame*.tiff")}
    if frames0.keys() != frames1.keys() or len(frames0) != metadata["pose_count"]:
        raise ValueError(
            f"{source}: expected {metadata['pose_count']} matched stereo frames"
        )
    print(f"Calibrating {case} from {len(frames0)} stereo poses", flush=True)
    cv2.setNumThreads(1)
    dots0, dots1, dimensions = [], [], set()
    for frame in sorted(frames0):
        points0, dims0 = detect_grid(frames0[frame], columns, rows)
        points1, dims1 = detect_grid(frames1[frame], columns, rows)
        dots0.append(points0)
        dots1.append(points1)
        dimensions.update((dims0, dims1))
    if len(dimensions) != 1:
        raise ValueError(f"{source}: inconsistent image dimensions {dimensions}")

    recovered, errors0, errors1 = calib.calibrate_stereo(
        dots_cam0=dots0,
        dots_cam1=dots1,
        grid=[grid] * len(dots0),
        img_dims=list(dimensions.pop()),
        optimize_distortion=OPTIMIZE_DISTORTION,
        precision=PRECISION,
        max_iter=MAX_ITER,
        num_threads=NUM_THREADS,
    )
    acquisition_path = source / metadata["camera_acquisition"]
    acquisition = json.loads(acquisition_path.read_text())
    (expected_filename,) = acquisition["pyvale_calibration_files"].values()
    output = OUT_DIR / f"pyvale_cal_{case}"
    output.mkdir(parents=True, exist_ok=True)
    recovered_path = output / "stereo_calibration.csv"
    calib.savetxt(recovered, recovered_path)
    write_comparison(
        acquisition_path.parent / expected_filename,
        recovered_path,
        output / "calibration_comparison.csv",
    )
    for camera, errors in enumerate((errors0, errors1)):
        rmse = np.sqrt(np.mean(np.square(errors)))
        print(f"Camera {camera} reprojection RMSE {rmse:.5f} px")
    print(f"Saved {output}")
    return output


if __name__ == "__main__":
    run_case(CASE)
