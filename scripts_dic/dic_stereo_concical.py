# --------------------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# --------------------------------------------------------------------------------------

"""Reconstruct the static conical frustum from one Pyvale stereo pair."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from finite_star_dic_common import (
    ALL_PAIRS,
    AXIS_FLIP,
    METRES_TO_MM,
    OUT_DIR,
    SYMMETRIC_PAIR,
    rotate_image,
    stereo_acquisition,
    world_rays,
)
from numpy.typing import NDArray
from pyvale import calib, dic
from scipy.spatial.transform import Rotation

# User-configurable constants.
CASE_TAG = "cf3d_r500-10_l4000_e200x256"
STEREO_PAIR = "left"
SUBSET_SIZE = 21
SUBSET_STEP = 1
SHAPE_FUNCTION = "QUAD"
THREADS = 4
SEED_FRACTION_XY = (0.5, 0.5)  # Fractions in the original face-on image.
TEMPORAL_SEARCH_PIXELS = 32
EPIPOLAR_SEARCH_PIXELS = 180
CORRELATION_THRESHOLD = 0.90
IMAGE_FILTER_KERNEL = 1
SECONDARY_FACING_COSINE_MIN = 0.10
PRINT_LEVEL = 0
ROTATED_PAIRS = ("above", "below")


@dataclass(frozen=True)
class StereoSettings:
    """Pyvale subset and seed parameters plus a secondary view ROI margin."""

    subset_size: int = SUBSET_SIZE
    subset_step: int = SUBSET_STEP
    shape_function: str = SHAPE_FUNCTION
    threads: int = THREADS
    seed_fraction: tuple[float, float] = SEED_FRACTION_XY
    temporal_search: int = TEMPORAL_SEARCH_PIXELS
    epipolar_search: int = EPIPOLAR_SEARCH_PIXELS
    threshold: float = CORRELATION_THRESHOLD
    image_filter_kernel: int = IMAGE_FILTER_KERNEL
    min_facing_cosine: float = SECONDARY_FACING_COSINE_MIN
    print_level: int = PRINT_LEVEL


def predict_points(
    radius: NDArray,
    axial: NDArray,
    camera: dict,
    intrinsics: calib.CamIntrinsics,
    pitch: float,
) -> NDArray:
    """Recover analytical XYZ in world coordinates from the render's ray map."""
    height, width = radius.shape
    basis = Rotation.from_euler("ZYX", camera["rotation_zyx_radians"]).as_matrix()
    centre = np.asarray(camera["position"])
    cols = (np.arange(width) - intrinsics.cx) / intrinsics.fx
    rows = (intrinsics.cy - np.arange(height)) / intrinsics.fy
    stand_off = np.linalg.norm(centre[1:])
    # For columns on the optical axis, take the front root of the hoop intersection.
    factor = 1 + rows[:, None] ** 2
    disc = factor * (pitch * radius) ** 2 - (stand_off * rows[:, None]) ** 2
    depth = (stand_off - np.sqrt(np.maximum(disc, 0))) / factor
    np.divide(centre[0] - pitch * axial, cols, out=depth, where=cols != 0)
    local = depth[..., None] * np.stack(
        np.broadcast_arrays(cols, rows[:, None], -1), axis=-1
    )
    return local @ basis.T + centre


def make_roi(
    truth: NDArray,
    secondary: dict,
    intrinsics: calib.CamIntrinsics,
    taper: float,
    settings: StereoSettings,
) -> NDArray:
    """Select face-on pixels with a front-facing point inside the secondary image."""
    centre = np.asarray(secondary["position"])
    rotation = Rotation.from_euler("ZYX", secondary["rotation_zyx_radians"]).as_matrix()
    local = (truth - centre) @ rotation
    with np.errstate(invalid="ignore", divide="ignore"):
        u = intrinsics.cx + intrinsics.fx * local[..., 0] / -local[..., 2]
        v = intrinsics.cy + intrinsics.fy * local[..., 1] / local[..., 2]
        transverse = truth[..., 1:] / np.linalg.norm(truth[..., 1:], axis=-1)[..., None]
        normal = np.concatenate((np.full((*u.shape, 1), taper), transverse), axis=-1)
        gaze = centre - truth
        facing = np.sum(normal * gaze, axis=-1) / (
            np.hypot(1, taper) * np.linalg.norm(gaze, axis=-1)
        )
    width, height = secondary["pixels"]
    margin = settings.subset_size // 2 + 2
    return (
        (u >= margin)
        & (u < width - margin)
        & (v >= margin)
        & (v < height - margin)
        & (local[..., 2] < 0)
        & (facing > settings.min_facing_cosine)
    )


def intersect_frustum(
    camera: dict, intrinsics: calib.CamIntrinsics, geometry: dict
) -> NDArray:
    """Select the closest forward ray hit inside the finite lateral surface."""
    width, height = camera["pixels"]
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    rays = world_rays(x, y, intrinsics, camera)
    origin = np.asarray(camera["position"])
    length, large, small = (
        geometry[key] for key in ("length", "large_radius", "small_radius")
    )
    taper = (large - small) / length
    rho = large - taper * origin[0]
    dr = -taper * rays[..., 0]
    a = np.sum(rays[..., 1:] ** 2, axis=-1) - dr**2
    b = rays[..., 1:] @ origin[1:] - rho * dr
    c = origin[1:] @ origin[1:] - rho**2
    discriminant = b**2 - a * c
    half_interval = np.sqrt(np.maximum(discriminant, 0.0))
    depth = np.full(x.shape, np.inf)
    for numerator in (-b - half_interval, -b + half_interval):
        with np.errstate(divide="ignore", invalid="ignore"):
            distance = numerator / a
            axial = origin[0] + distance * rays[..., 0]
        visible = (
            (discriminant >= 0) & (distance > 0) & (axial >= 0) & (axial <= length)
        )
        depth = np.minimum(depth, np.where(visible, distance, np.inf))
    return origin + np.where(np.isfinite(depth), depth, np.nan)[..., None] * rays


def save_plots(
    output: Path,
    tag: str,
    x: NDArray,
    y: NDArray,
    expected: NDArray,
    recovered: NDArray,
    error: NDArray,
    valid: NDArray,
    step: int,
) -> None:
    """Plot analytical, recovered and signed world coordinates on the sensor grid."""
    xmin, xmax = int(x.min()), int(x.max())
    ymin, ymax = int(y.min()), int(y.max())
    extent = (xmin - step / 2, xmax + step / 2, ymax + step / 2, ymin - step / 2)
    ix, iy = (x - xmin) // step, (y - ymin) // step
    shape = ((ymax - ymin) // step + 1, (xmax - xmin) // step + 1)

    fig, axes = plt.subplots(
        3, 3, figsize=(19, 7), sharex=True, sharey=True, layout="constrained"
    )
    for component, label in enumerate("XYZ"):
        ground = expected[:, component]
        estimate = recovered[:, component]
        residual = estimate - ground
        lo = min(np.nanmin(ground), np.nanmin(estimate))
        hi = max(np.nanmax(ground), np.nanmax(estimate))
        peak = max(float(np.percentile(np.abs(residual[valid]), 99)), 1e-6)
        for column, (title, values, cmap, limits, mask) in enumerate(
            (
                ("Expected", ground, "viridis", (lo, hi), np.isfinite(ground)),
                ("DIC recovered", estimate, "viridis", (lo, hi), valid),
                (
                    "Difference (DIC − expected)",
                    residual,
                    "RdBu_r",
                    (-peak, peak),
                    valid,
                ),
            )
        ):
            grid = np.full(shape, np.nan)
            grid[iy[mask], ix[mask]] = values[mask]
            axis = axes[component, column]
            image = axis.imshow(
                grid,
                extent=extent,
                origin="upper",
                interpolation="nearest",
                aspect="auto",
                cmap=cmap,
                vmin=limits[0],
                vmax=limits[1],
            )
            if component == 0:
                axis.set_title(title)
            if column == 0:
                axis.set_ylabel(f"World {label}\nReference row (px)")
            if component == 2:
                axis.set_xlabel("Reference column (px)")
            fig.colorbar(
                image,
                ax=axis,
                label="Equivalent px",
                extend="both"
                if column == 2 and np.any(np.abs(residual[valid]) > peak)
                else "neither",
            )
    fig.suptitle(
        "Cone coordinates on the reference image grid · differences use the 99th-percentile scale"
    )
    fig.savefig(output / f"{tag}_shape.png", dpi=180)
    plt.close(fig)

    grid = np.full(shape, np.nan)
    grid[iy[valid], ix[valid]] = error[valid]
    fig, axis = plt.subplots(figsize=(15, 3.7), layout="constrained")
    image = axis.imshow(
        grid, extent=extent, origin="upper", interpolation="nearest", cmap="magma"
    )
    axis.set(
        xlabel="Reference column (px)",
        ylabel="Reference row (px)",
        title="3D position error at matched pixel centres",
    )
    fig.colorbar(image, ax=axis, label="Euclidean error (equivalent px)")
    fig.savefig(output / f"{tag}_error.png", dpi=160)
    plt.close(fig)


def result_directory(folder: Path, pair: str, settings: StereoSettings) -> Path:
    """Keep quadratic results at their existing path and tag other shape functions."""
    suffix = (
        ""
        if settings.shape_function == "QUAD"
        else f"_{settings.shape_function.lower()}"
    )
    return (
        folder
        / f"dic_stereo_{pair}_subset{settings.subset_size}_step{settings.subset_step}{suffix}"
    )


def pair_file_tag(pair: str) -> str:
    return pair if pair == SYMMETRIC_PAIR else f"face_on_{pair}"


def process(case_tag: str, pair: str, settings: StereoSettings) -> None:
    """Correlate the reference pair and compare reconstructed and analytical points."""
    if pair not in ALL_PAIRS:
        raise ValueError(f"Choose a stereo pair from {ALL_PAIRS}")
    if (
        settings.subset_size < 5
        or settings.subset_size % 2 != 1
        or settings.subset_step < 1
    ):
        raise ValueError(
            "Choose an odd subset size of at least five and a positive step"
        )
    matplotlib.use("Agg")
    folder = OUT_DIR / case_tag
    acquisition = json.loads((folder / "acquisition.json").read_text())
    acquisition, secondary_label = stereo_acquisition(folder, acquisition, pair)
    geometry_meta = json.loads(
        (
            OUT_DIR.parent / "data" / "conicalfrustrum" / case_tag / "metadata.json"
        ).read_text()
    )
    geometry, pitch = geometry_meta["geometry"], geometry_meta["pixel_pitch"]
    taper = (geometry["large_radius"] - geometry["small_radius"]) / geometry["length"]
    face = acquisition["cameras"][0]
    secondary = next(
        camera
        for camera in acquisition["cameras"]
        if camera["label"] == secondary_label
    )
    native = calib.loadtxt(
        folder / acquisition["pyvale_calibration_files"][secondary_label]
    )
    calibration = calib.loadtxt(
        folder / acquisition["pyvale_correlation_calibration_files"][secondary_label]
    )
    if pair == SYMMETRIC_PAIR:
        truth = intersect_frustum(face, native.cam0, geometry)
    else:
        with np.load(folder / acquisition["face_on_hoops"]["map"]) as data:
            truth = predict_points(
                data["radius_equivalent_pixels"],
                data["axial_equivalent_pixels"],
                face,
                native.cam0,
                pitch,
            )
    mask = make_roi(truth, secondary, native.cam1, taper, settings)
    height, width = mask.shape
    seed = [
        int(width * settings.seed_fraction[0]),
        int(height * settings.seed_fraction[1]),
    ]
    paths = [
        folder / acquisition["image_pattern"].format(camera=cam["index"], frame=0)
        for cam in (face, secondary)
    ]
    rotated = pair in ROTATED_PAIRS
    if rotated:
        references = [rotate_image(path) for path in paths]
        seed = [seed[1], width - 1 - seed[0]]
        mask = np.rot90(mask)
    else:
        references = paths
    output = result_directory(folder, pair, settings)
    output.mkdir(parents=True, exist_ok=True)
    tag = pair_file_tag(pair)
    print(f"Reconstructing {case_tag} / {pair}", flush=True)
    # Pyvale recognizes this repeated reference pair and reconstructs it only once.
    result = dic.calculate_3d(
        reference=references,
        deformed=references,
        calibration=calibration,
        roi_mask=np.ascontiguousarray(mask, dtype=np.uint8) * 255,
        seed=seed,
        subset_size=settings.subset_size,
        subset_step=settings.subset_step,
        shape_function=settings.shape_function,
        num_threads=settings.threads,
        max_displacement=settings.temporal_search,
        epi_search_distance=settings.epipolar_search,
        threshold=settings.threshold,
        image_filter_kernel=settings.image_filter_kernel,
        layout="COLUMN",
        output_basepath=output,
        output_prefix=f"{tag}_dic_",
        print_level=settings.print_level,
    )
    stereo = result.stereo
    if stereo.x_mm.shape[0] != 1:
        raise RuntimeError("Expected exactly one static reconstruction frame")
    x, y = result.ss_x.astype(int), result.ss_y.astype(int)
    points = np.column_stack((stereo.x_mm[0], stereo.y_mm[0], stereo.z_mm[0]))
    if rotated:
        x, y = width - 1 - y, x
        points = points[:, [1, 0, 2]] * [-1, 1, 1]
    face_basis = Rotation.from_euler("ZYX", face["rotation_zyx_radians"]).as_matrix()
    # Camera positions in acquisition metadata and analytical truth use mesh units.
    mm_per_world_unit = METRES_TO_MM * acquisition.get("world_units_to_metres", 1.0)
    recovered = (
        ((points * AXIS_FLIP) / mm_per_world_unit) @ face_basis.T + face["position"]
    ) / pitch
    expected = truth[y, x] / pitch
    valid = (
        stereo.converged[0]
        & np.isfinite(stereo.cost[0])
        & np.all(
            np.isfinite(recovered) & np.isfinite(expected),
            axis=1,
        )
    )
    if not np.any(valid):
        raise RuntimeError(f"No successful stereo matches for {pair}")
    recovered[~valid] = np.nan
    residual = recovered - expected
    error = np.linalg.norm(residual, axis=1)
    np.savetxt(
        output / f"{tag}_shape_comparison.csv",
        np.column_stack((x, y, valid, expected, recovered, residual, error)),
        delimiter=",",
        fmt="%.10g",
        comments="",
        header=(
            "column,row,valid,expected_x,expected_y,expected_z,recovered_x,recovered_y,"
            "recovered_z,residual_x,residual_y,residual_z,error_equivalent_px"
        ),
    )
    save_plots(
        output,
        tag,
        x,
        y,
        expected,
        recovered,
        error,
        valid,
        settings.subset_step,
    )
    stats = {
        "pair": pair,
        "units": "equivalent pixels",
        "metres_per_equivalent_pixel": mm_per_world_unit * pitch / METRES_TO_MM,
        "valid_subsets": int(valid.sum()),
        "candidate_subsets": valid.size,
        "subset_size": settings.subset_size,
        "subset_step": settings.subset_step,
        "settings": asdict(settings),
        "image_rotation_ccw_degrees": 90 if rotated else 0,
        "component_mean_error": np.mean(residual[valid], axis=0).tolist(),
        "component_rmse": np.sqrt(np.mean(residual[valid] ** 2, axis=0)).tolist(),
        "position_rmse": float(np.sqrt(np.mean(error[valid] ** 2))),
        "position_median_error": float(np.median(error[valid])),
        "position_max_error": float(np.max(error[valid])),
    }
    (output / f"{tag}_statistics.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(
        f"{pair}: {valid.sum()}/{valid.size} valid; RMS {stats['position_rmse']:.4g} px",
        flush=True,
    )


def main() -> None:
    process(CASE_TAG, STEREO_PAIR, StereoSettings())


if __name__ == "__main__":
    main()
