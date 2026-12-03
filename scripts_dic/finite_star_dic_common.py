# --------------------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# --------------------------------------------------------------------------------------

"""Pyvale correlation, ground truth and plots shared by the finite-star scripts."""

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from PIL import Image
from pyvale import calib, dic
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "finitestar"
OUT_DIR = ROOT / "out"
PAIRS = ("left", "right", "above", "below")
SYMMETRIC_PAIR = "symmetric"
ALL_PAIRS = (*PAIRS, SYMMETRIC_PAIR)
ROI_BORDER = 50
SUBSET_SIZE = 17
MAP_STEP = 1
THREADS = 12
TEMPORAL_SEARCH = 10
STEREO_SEARCH = 200
EPIPOLAR_SEARCH = 400
METRES_TO_MM = 1000.0
# Transform between the face-on OpenCV axes and the Riley world axes.
AXIS_FLIP = np.array([1.0, -1.0, -1.0])
ROTATE_CAMERA = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])


def load_case(tag: str) -> tuple[Path, dict]:
    """Find rendered images and their ground-truth metadata."""
    if not tag.startswith("fs3d_") or Path(tag).name != tag:
        raise ValueError(f"Invalid finite-star case tag {tag!r}")
    folder = OUT_DIR / tag
    metadata = json.loads((DATA_DIR / tag / "metadata.json").read_text())
    return folder, metadata


def add_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--subset-size", type=int, default=SUBSET_SIZE)
    parser.add_argument("--map-step", type=int, default=MAP_STEP)
    parser.add_argument("--threads", type=int, default=THREADS)


def run_stereo_cases(description: str, pairs: tuple[str, ...]) -> None:
    """Run a finite-star stereo workflow for one or more rendered cases."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "tags",
        nargs="*",
        metavar="CASE",
        help="defaults to all cases rendered for this setup",
    )
    add_options(parser)
    args = parser.parse_args()
    rendered = sorted(
        folder.name
        for folder in OUT_DIR.glob("fs3d_*")
        if all(
            (render_directory(folder, pair) / "acquisition.json").is_file()
            for pair in pairs
        )
    )
    tags = args.tags or rendered
    if not tags:
        parser.error(f"no matching finite-star renders found in {OUT_DIR}")
    missing = sorted(set(tags) - set(rendered))
    if missing:
        parser.error(f"cases without matching renders: {', '.join(missing)}")
    for tag in dict.fromkeys(tags):
        for pair in pairs:
            process(tag, args, pair)


def rotate_image(path: Path) -> NDArray[np.uint8]:
    """Read a TIFF and rotate it 90 degrees counterclockwise for correlation."""
    with Image.open(path) as image:
        return np.ascontiguousarray(np.rot90(np.asarray(image)))


def render_directory(folder: Path, pair: str) -> Path:
    name = "render_symmetric" if pair == SYMMETRIC_PAIR else f"render_faceon_{pair}"
    return folder / name


def load_acquisition(folder: Path, pair: str | None) -> tuple[Path, dict]:
    """Load the independent render folder for a stereo or monocular analysis."""
    if pair is None:
        # Each face-on pairing renders the same reference camera as camera 0.
        render = next(
            (
                render_directory(folder, label)
                for label in PAIRS
                if (render_directory(folder, label) / "acquisition.json").is_file()
            ),
            render_directory(folder, PAIRS[0]),
        )
    else:
        render = render_directory(folder, pair)
    path = render / "acquisition.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing render acquisition at {path}")
    return render, json.loads(path.read_text(encoding="utf-8"))


def world_rays(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    intrinsics: calib.CamIntrinsics,
    camera: dict,
) -> NDArray[np.float64]:
    """Return world ray directions at zero-based image pixel centres."""
    horizontal = (x - intrinsics.cx) / intrinsics.fx
    vertical = (intrinsics.cy - y) / intrinsics.fy
    local = np.stack(np.broadcast_arrays(horizontal, vertical, -1.0), axis=-1)
    basis = Rotation.from_euler("ZYX", camera["rotation_zyx_radians"]).as_matrix()
    return local @ basis.T


def calculate_expected(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    metadata: dict,
    face_depth: float,
    *,
    stereo: bool,
    world_xy: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
) -> NDArray[np.float64]:
    """Evaluate the analytical field at the reference subset centres."""
    bounds = np.asarray(metadata["roi_bounds"])
    pitch = metadata["pixel_pitch"]
    world_x = bounds[0, 0] + (x + 0.5) * pitch
    world_y = bounds[1, 1] - (y + 0.5) * pitch
    if world_xy is not None:
        world_x, world_y = world_xy
    wavelength = np.interp(world_x, bounds[0], metadata["wavelength_pixels"]) * pitch
    phase = 2 * np.pi * (world_y - bounds[1].mean()) / wavelength
    amplitudes = np.asarray(metadata["amplitudes_pixels"])[:, None, None]
    phases = np.deg2rad(metadata["phases_degrees"])[:, None, None]
    expected = amplitudes * np.cos(phase + phases)
    if stereo:
        return expected

    # Project the displaced surface onto camera 0, including perspective from Z.
    # Exact ROI framing gives one nominal object-space pitch per reference pixel.
    offset_px = (
        np.stack((world_x - bounds[0].mean(), bounds[1].mean() - world_y)) / pitch
    )
    depth_change = pitch * expected[2]
    planar = expected[:2] * AXIS_FLIP[:2, None, None]
    return (face_depth * planar + depth_change * offset_px) / (
        face_depth - depth_change
    )


def correlate(
    folder: Path,
    output: Path,
    pixels: tuple[int, int],
    args: argparse.Namespace,
    calibration: calib.Calib | None,
    camera_index: int,
    *,
    line: bool,
    rotated: bool,
    image_pattern: str,
    reference_support: NDArray[np.bool_] | None,
) -> dic.Results:
    """Correlate a rectangular grid or the central horizontal row at unit step."""
    reference = folder / image_pattern.format(camera=0, frame=0)
    deformed = folder / image_pattern.format(camera=0, frame=1)
    roi = dic.RegionOfInterest(reference)
    width, height = pixels
    radius = args.subset_size // 2
    edge = max(radius + 2, min(ROI_BORDER, min(pixels) // 5))
    centre = height // 2
    vertical_start = centre - radius if line else edge
    vertical_size = args.subset_size if line else height - 2 * edge
    horizontal_size = width - 2 * edge
    if min(horizontal_size, vertical_size) < args.subset_size:
        raise ValueError("Subset size is too large for the finite-star ROI")
    roi.rect_region(edge, vertical_start, horizontal_size, vertical_size)
    if reference_support is not None:
        roi.mask[~reference_support] = 0
    seed_x = width // 2 if calibration is not None else int(width * 0.8)
    seed = [seed_x, centre]
    options = {
        "roi_mask": roi.mask,
        "seed": seed,
        "subset_size": args.subset_size,
        "subset_step": 1 if line else args.map_step,
        "num_threads": args.threads,
        "output_basepath": output,
        "output_prefix": "centreline_dic_results_" if line else "field_dic_results_",
        "layout": "MATRIX",
        "image_filter_kernel": 1,
        "print_level": 0,
    }
    if calibration is None:
        return dic.calculate_2d(
            reference, deformed, max_displacement=TEMPORAL_SEARCH, **options
        )
    references = [
        reference,
        folder / image_pattern.format(camera=camera_index, frame=0),
    ]
    deformed_images = [
        deformed,
        folder / image_pattern.format(camera=camera_index, frame=1),
    ]
    if rotated:
        # Pyvale's FFT seed rotates the secondary epipolar strip but retains the
        # reference patch axes. Align the vertical baselines with image X.
        options["seed"] = [centre, width - 1 - seed_x]
        options["roi_mask"] = np.ascontiguousarray(np.rot90(roi.mask))
        references = [rotate_image(path) for path in references]
        deformed_images = [rotate_image(path) for path in deformed_images]
    return dic.calculate_3d(
        references,
        deformed_images,
        calibration=calibration,
        max_displacement=STEREO_SEARCH,
        epi_search_distance=EPIPOLAR_SEARCH,
        **options,
    )


def recover(
    result: dic.Results,
    metres_per_equivalent_pixel: float,
    *,
    stereo: bool,
    rotated: bool,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Recover final-frame displacement and select valid correlations."""
    valid = result.converged[-1].copy()
    if stereo:
        values = result.stereo
        valid &= values.converged[0] & values.converged[-1]
        valid &= np.isfinite(values.cost[0]) & np.isfinite(values.cost[-1])
        recovered = np.stack((values.u_mm[-1], values.v_mm[-1], values.w_mm[-1]))
        if rotated:
            recovered = np.einsum("ij,jyx->iyx", ROTATE_CAMERA.T, recovered)
        # Pyvale computes physical millimetres. Plots use equivalent pixels.
        recovered *= AXIS_FLIP[:, None, None] / (
            metres_per_equivalent_pixel * METRES_TO_MM
        )
    else:
        recovered = np.stack((result.u_px[-1], result.v_px[-1]))
    valid &= np.all(np.isfinite(recovered), axis=0)
    recovered[:, ~valid] = np.nan
    return recovered, valid


def save_maps(
    path: Path,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    expected: NDArray[np.float64],
    recovered: NDArray[np.float64],
    labels: tuple[str, ...],
) -> None:
    """Plot analytical, recovered and signed residual fields at subset centres."""
    residual = recovered - expected
    map_limit = max(
        np.max(np.abs(expected)), np.max(np.abs(recovered[np.isfinite(recovered)]))
    )
    residual_limit = np.max(np.abs(residual[np.isfinite(residual)]))
    fig, axes = plt.subplots(
        len(labels),
        3,
        figsize=(18, 2.6 * len(labels)),
        layout="constrained",
        sharex=True,
        sharey=True,
    )
    for row, label in enumerate(labels):
        for col, (title, values, limit) in enumerate(
            (
                ("Expected", expected, map_limit),
                ("DIC recovered", recovered, map_limit),
                ("Residual (DIC − expected)", residual, residual_limit),
            )
        ):
            axis = axes[row, col]
            image = axis.pcolormesh(
                x,
                y,
                values[row],
                shading="nearest",
                cmap="RdBu_r",
                vmin=-(limit or 1e-6),
                vmax=limit or 1e-6,
                rasterized=True,
            )
            if row == 0:
                axis.set_title(title)
            if col == 0:
                axis.set_ylabel(f"{label}\nImage Y (px)")
            if row == len(labels) - 1:
                axis.set_xlabel("Image X (px)")
            fig.colorbar(image, ax=axis, label="Displacement (px)")
    axes[0, 0].invert_yaxis()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_centreline(
    path: Path,
    x: NDArray[np.float64],
    row: int,
    expected: NDArray[np.float64],
    recovered: NDArray[np.float64],
    labels: tuple[str, ...],
    amplitudes: NDArray[np.float64] | None,
) -> None:
    """Plot the central horizontal displacement signal at unit pixel spacing."""
    fig, axes = plt.subplots(
        len(labels),
        1,
        figsize=(13, 2.6 * len(labels)),
        sharex=True,
        layout="constrained",
    )
    fig.suptitle(f"Central horizontal slice · image row {row}")
    for idx, (axis, label) in enumerate(zip(axes, labels)):
        axis.plot(x, expected[idx], "--", color="tab:red", label="Expected", lw=1.3)
        axis.plot(x, recovered[idx], color="tab:blue", label="DIC", lw=0.9)
        if amplitudes is not None and amplitudes[idx]:
            amp = abs(amplitudes[idx])
            axis.axhline(amp, color="0.5", ls=":", lw=0.8)
            axis.axhline(-amp, color="0.5", ls=":", lw=0.8)
        axis.set_ylabel(f"{label} (px)")
        axis.grid(alpha=0.25)
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("Subset X location (px)")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_centreline_residual(
    path: Path,
    x: NDArray[np.float64],
    row: int,
    residual: NDArray[np.float64],
    labels: tuple[str, ...],
) -> None:
    """Plot DIC minus expected displacement along the central image row."""
    fig, axes = plt.subplots(
        len(labels),
        1,
        figsize=(13, 2.6 * len(labels)),
        sharex=True,
        layout="constrained",
    )
    fig.suptitle(f"Centreline residual (DIC − expected) · image row {row}")
    for axis, label, values in zip(axes, labels, residual):
        axis.axhline(0, color="0.5", ls="--", lw=0.8)
        axis.plot(x, values, color="tab:blue", lw=0.9)
        axis.set_ylabel(f"{label} residual (px)")
        axis.grid(alpha=0.25)
    axes[-1].set_xlabel("Subset X location (px)")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def process(tag: str, args: argparse.Namespace, pair: str | None = None) -> None:
    """Run one case in 2D or for one selected stereo pair."""
    if args.subset_size < 5 or args.subset_size % 2 == 0:
        raise ValueError("Use an odd subset size of at least five pixels")
    if min(args.map_step, args.threads) < 1:
        raise ValueError("Map step and thread count must be positive")
    matplotlib.use("Agg")
    folder, metadata = load_case(tag)
    render, acquisition = load_acquisition(folder, pair)
    pixels = tuple(metadata["roi_pixels"])
    face_depth = next(
        cam["position"][2] for cam in acquisition["cameras"] if cam["index"] == 0
    )
    stereo = pair is not None
    rotated = pair in ("above", "below")
    symmetric = pair == SYMMETRIC_PAIR
    support = None
    if stereo:
        secondary_label = acquisition["cameras"][1]["label"]
        calibration_files = acquisition.get("pyvale_correlation_calibration_files")
        if calibration_files is None:
            raise ValueError(f"Regenerate the renderer's OpenCV calibration for {tag}")
        calibration_path = render / calibration_files[secondary_label]
        calibration = calib.loadtxt(calibration_path)
        camera_index = next(
            cam["index"]
            for cam in acquisition["cameras"]
            if cam["label"] == secondary_label
        )
        labels = ("World X", "World Y", "World Z")
        if symmetric:
            reference_camera = acquisition["cameras"][0]
            origin = np.asarray(reference_camera["position"])
            basis = Rotation.from_euler(
                "ZYX", reference_camera["rotation_zyx_radians"]
            ).as_matrix()
            grid_x, grid_y = np.meshgrid(np.arange(pixels[0]), np.arange(pixels[1]))
            rays = world_rays(grid_x, grid_y, calibration.cam0, reference_camera)
            plane = origin[:2] - origin[2] * rays[..., :2] / rays[..., 2, None]
            lower, upper = np.asarray(metadata["roi_bounds"]).T
            support = np.all((plane >= lower) & (plane <= upper), axis=-1)
    else:
        calibration = None
        camera_index = 0
        labels = ("Image U", "Image V")
    mode = "2d" if pair is None else f"stereo_{pair}"
    output = folder / f"dic_{mode}_subset{args.subset_size}_step{args.map_step}"
    output.mkdir(parents=True, exist_ok=True)
    print(f"{tag} {mode}", flush=True)
    stats = {
        "components": labels,
        "metres_per_equivalent_pixel": acquisition.get(
            "metres_per_equivalent_pixel", metadata["pixel_pitch"]
        ),
        "correlation_image_rotation_ccw_degrees": 90 if rotated else 0,
    }
    for line in (False, True):
        kind = "centreline" if line else "field"
        result = correlate(
            render,
            output,
            pixels,
            args,
            calibration,
            camera_index,
            line=line,
            rotated=rotated,
            image_pattern=acquisition["image_pattern"],
            reference_support=support,
        )
        x, y = result.ss_x, result.ss_y
        recovered, valid = recover(
            result,
            stats["metres_per_equivalent_pixel"],
            stereo=stereo,
            rotated=rotated,
        )
        if rotated:
            x, y = pixels[0] - 1 - np.rot90(y, -1), np.rot90(x, -1)
            recovered = np.rot90(recovered, -1, axes=(1, 2))
            valid = np.rot90(valid, -1)
        world_xy = None
        if symmetric:
            positions = plane[y.astype(int), x.astype(int)]
            world_xy = (positions[..., 0], positions[..., 1])
            recovered = np.einsum("ij,jyx->iyx", basis, recovered)
        expected = calculate_expected(
            x, y, metadata, face_depth, stereo=stereo, world_xy=world_xy
        )
        if not np.any(valid):
            raise RuntimeError(f"No valid {kind} correlations for {tag} {mode}")
        residual = recovered - expected
        stats[kind] = {
            "valid_subsets": int(valid.sum()),
            "total_subsets": valid.size,
            "rmse_px": np.sqrt(np.mean(residual[:, valid] ** 2, axis=1)).tolist(),
        }
        if line:
            if x.shape[0] != 1 or y[0, 0] != pixels[1] // 2:
                raise RuntimeError("Pyvale did not return the requested central row")
            amplitudes = np.asarray(metadata["amplitudes_pixels"])
            save_centreline(
                output / "centreline.png",
                x[0],
                int(y[0, 0]),
                expected[:, 0],
                recovered[:, 0],
                labels,
                amplitudes if stereo or not amplitudes[2] else None,
            )
            save_centreline_residual(
                output / "centreline_residual.png",
                x[0],
                int(y[0, 0]),
                residual[:, 0],
                labels,
            )
        else:
            save_maps(output / "fields.png", x, y, expected, recovered, labels)
    (output / "comparison.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(f"Saved {output}", flush=True)
