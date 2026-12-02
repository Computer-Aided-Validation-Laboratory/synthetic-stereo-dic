# --------------------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# --------------------------------------------------------------------------------------

"""Measure Quad9 interpolation errors in generated finite-star datasets."""

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

DATA_DIR = Path(__file__).resolve().parent
VIS_DIR = Path(__file__).resolve().parent / "vis"
SAMPLES_PER_PIXEL = 1  # Use 2 for two samples per pixel along each axis.
MAX_ABS_RESIDUAL_PIXELS = 0.001
INTERPOLATION_BLOCK_ROWS = 64
PLOT_DPI = 200


def evaluate_quadratic_basis(natural: NDArray[np.float64]) -> NDArray[np.float64]:
    """Evaluate 1D Lagrange basis functions at nodes -1, +1 and 0."""
    return np.stack(
        (
            0.5 * natural * (natural - 1),
            0.5 * natural * (natural + 1),
            1 - natural**2,
        ),
        axis=-1,
    )


def locate_samples(
    vertices: NDArray[np.float64],
    samples: NDArray[np.float64],
) -> tuple[NDArray[np.intp], NDArray[np.float64], NDArray[np.bool_]]:
    """Locate axis samples in the reference elements and recover natural coordinates."""
    indices = np.searchsorted(vertices, samples, side="right") - 1
    mapped = (samples >= vertices[0]) & (samples <= vertices[-1])
    # Safe indices also permit samples exactly on the final vertex.
    indices = np.clip(indices, 0, vertices.size - 2)
    left = vertices[indices]
    natural = 2 * (samples - left) / (vertices[indices + 1] - left) - 1
    return indices, natural, mapped


def interpolate(
    folder: Path,
    nx: int,
    ny: int,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
) -> tuple[NDArray[np.float64], int]:
    """Interpolate two-frame nodal fields on the ROI grid using the final frame.

    The output has axes (component, evaluation row, evaluation column).
    Geometry validation establishes that the reference isoparametric map
    is affine in each element, so its inverse is the axis-wise linear map.
    """
    columns = 2 * nx + 1
    rows = 2 * ny + 1
    node_count = columns * rows
    coords = np.loadtxt(folder / "coords.csv", delimiter=",", ndmin=2)
    if coords.shape != (node_count, 3):
        raise ValueError(f"Unexpected coordinate array shape in {folder}")

    grid = coords.reshape(rows, columns, 3)
    x_nodes, y_nodes = grid[0, :, 0], grid[:, 0, 1]
    x_vertices, y_vertices = x_nodes[::2], y_nodes[::2]
    for nodes in (x_nodes, y_nodes):
        vertices = nodes[::2]
        widths = np.diff(vertices)
        expected = vertices[:-1] + widths / 2
        precision = 8 * np.finfo(float).eps * np.max(np.abs(nodes))
        if not np.all(widths > 0) or not np.allclose(
            nodes[1::2], expected, rtol=0, atol=precision
        ):
            raise ValueError(f"Expected increasing affine Quad9 axes in {folder}")
    if not (
        np.all(grid[:, :, 0] == x_nodes)
        and np.all(grid[:, :, 1] == y_nodes[:, None])
        and np.all(grid[:, :, 2] == 0.0)
    ):
        raise ValueError(f"Expected a planar tensor-product Quad9 mesh in {folder}")

    connect = np.loadtxt(
        folder / "connectivity.csv", delimiter=",", dtype=np.intp, ndmin=2
    )
    if connect.shape != (nx * ny, 9):
        raise ValueError(f"Unexpected connectivity shape in {folder}")
    bases = (2 * np.arange(ny)[:, None] * columns + 2 * np.arange(nx)).ravel()
    offsets = (
        0,
        2,
        2 * columns + 2,
        2 * columns,
        1,
        columns + 2,
        2 * columns + 1,
        columns,
        columns + 1,
    )
    for node, offset in enumerate(offsets):
        if not np.array_equal(connect[:, node], bases + offset):
            raise ValueError(f"Unexpected Quad9 node ordering in {folder}")

    ix, natural_x, mapped_x = locate_samples(x_vertices, x)
    iy, natural_y, mapped_y = locate_samples(y_vertices, y)
    basis_x = evaluate_quadratic_basis(natural_x)
    basis_y = evaluate_quadratic_basis(natural_y)
    # Tensor-product basis pairs in Riley connectivity order.
    basis_pairs = (
        (0, 0),
        (1, 0),
        (1, 1),
        (0, 1),
        (2, 0),
        (1, 2),
        (2, 1),
        (0, 2),
        (2, 2),
    )
    mapped = mapped_y[:, None] & mapped_x
    recovered = np.zeros((3, len(y), len(x)))
    for component, axis in enumerate("xyz"):
        frames = np.loadtxt(folder / f"field_disp_{axis}.csv", delimiter=",", ndmin=2)
        if frames.shape != (node_count, 2) or not np.all(np.isfinite(frames)):
            raise ValueError(
                f"Expected two finite {axis} displacement frames in {folder}"
            )
        if np.any(frames[:, 0]):
            raise ValueError(f"Expected a zero {axis} reference frame in {folder}")
        nodal_values = frames[:, 1].copy()
        if not np.any(nodal_values):
            continue
        for start in range(0, len(y), INTERPOLATION_BLOCK_ROWS):
            stop = start + INTERPOLATION_BLOCK_ROWS
            elements = iy[start:stop, None] * nx + ix
            block = recovered[component, start:stop]
            for node, (basis_ix, basis_iy) in enumerate(basis_pairs):
                block += (
                    basis_y[start:stop, basis_iy, None]
                    * basis_x[:, basis_ix]
                    * nodal_values[connect[elements, node]]
                )

    recovered[:, ~mapped] = np.nan
    return recovered, mapped.size - int(np.count_nonzero(mapped))


def save_maps(
    output: Path,
    title: str,
    values: NDArray[np.float64],
    extent: NDArray[np.float64],
    limit: float,
) -> None:
    """Save three displacement maps on the same symmetric pixel colour scale."""
    fig, axes = plt.subplots(3, 1, figsize=(23, 10), layout="constrained")
    fig.suptitle(title)
    for axis, component, field in zip(axes, "XYZ", values):
        image = axis.imshow(
            field,
            origin="lower",
            extent=extent,
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            interpolation="nearest",
        )
        axis.set_title(f"{component} component")
        axis.set_ylabel("Reference Y (equivalent px)")
        fig.colorbar(image, ax=axis, label="Equivalent px")
    axes[-1].set_xlabel("Reference X (equivalent px)")
    fig.savefig(output, dpi=PLOT_DPI)
    plt.close(fig)


def save_centreline_residual(
    output: Path,
    title: str,
    x: NDArray[np.float64],
    residual: NDArray[np.float64],
) -> None:
    """Plot signed FE interpolation residuals on the horizontal centreline."""
    fig, axes = plt.subplots(3, 1, figsize=(13, 7), layout="constrained", sharex=True)
    fig.suptitle(title)
    for axis, component, values in zip(axes, "XYZ", residual):
        limit = max(float(np.max(np.abs(values))), 1e-12)
        axis.axhline(0, color="0.5", linestyle="--", linewidth=0.8)
        axis.plot(x, values, linewidth=1)
        axis.set_ylim(-1.05 * limit, 1.05 * limit)
        axis.set_ylabel(f"{component} residual (equivalent px)")
        axis.grid(alpha=0.25)
    axes[-1].set_xlabel("Reference X (equivalent px)")
    fig.savefig(output, dpi=PLOT_DPI)
    plt.close(fig)


def summarise_residual(values: NDArray[np.float64]) -> dict[str, float | bool]:
    """Summarise signed interpolation errors in equivalent pixels."""
    max_abs = float(np.max(np.abs(values)))
    return {
        "rmse_pixels": float(np.sqrt(np.mean(values**2))),
        "max_abs_residual_pixels": max_abs,
        "mean_signed_residual_pixels": float(np.mean(values)),
        "tolerance_met": max_abs <= MAX_ABS_RESIDUAL_PIXELS,
    }


def analyse(refinement: int, samples_per_pixel: int) -> None:
    """Analyse each dataset and save plots plus per-component residual statistics."""
    if min(refinement, samples_per_pixel) < 1:
        raise ValueError("Refinement and samples per pixel must be positive integers")
    if not np.isfinite(MAX_ABS_RESIDUAL_PIXELS) or MAX_ABS_RESIDUAL_PIXELS <= 0:
        raise ValueError(
            "Maximum absolute residual tolerance must be finite and positive"
        )
    matplotlib.use("Agg")
    datasets = []
    for path in sorted(DATA_DIR.glob("fs3d_*/metadata.json")):
        item = json.loads(path.read_text(encoding="utf-8"))
        if item["mesh"]["refinement"] == refinement:
            datasets.append((path, item))
    if not datasets:
        raise FileNotFoundError(
            f"No finite-star datasets for refinement {refinement} in {DATA_DIR}"
        )

    max_amplitude = max(
        np.max(np.abs(item["amplitudes_pixels"])) for _, item in datasets
    )
    # A common scale for analytical and interpolated maps, with headroom for overshoot.
    displacement_limit = 1.05 * max_amplitude if max_amplitude else 1.0

    VIS_DIR.mkdir(parents=True, exist_ok=True)
    for path, item in datasets:
        pitch = item["pixel_pitch"]
        bounds = np.asarray(item["roi_bounds"])
        lower, upper = bounds.T
        sample_counts = np.asarray(item["roi_pixels"]) * samples_per_pixel
        x, y = (
            start + (np.arange(count) + 0.5) * (end - start) / count
            for start, end, count in zip(lower, upper, sample_counts)
        )
        nx, ny = item["mesh"]["elements"]
        centre_y = float(bounds[1].mean())
        # Append the exact centreline so both diagnostics share one mesh load.
        samples, unmapped = interpolate(path.parent, nx, ny, x, np.append(y, centre_y))
        samples /= pitch
        recovered, centreline = samples[:, :-1], samples[:, -1]
        centreline_unmapped = int(np.count_nonzero(np.isnan(centreline[0])))

        # Evaluate the exact displacement independently at the reference samples.
        wavelength_min, wavelength_max = np.asarray(item["wavelength_pixels"]) * pitch
        wavelength = np.interp(x, bounds[0], (wavelength_min, wavelength_max))
        phase = 2 * np.pi * (y[:, None] - centre_y) / wavelength
        phases = np.deg2rad(item["phases_degrees"])
        amplitudes = np.asarray(item["amplitudes_pixels"])
        exact = amplitudes[:, None, None] * np.cos(phase + phases[:, None, None])
        residual = recovered - exact
        # The spatial phase is zero at y = yc, leaving each component's phase offset.
        centreline_residual = centreline - (amplitudes * np.cos(phases))[:, None]

        pattern = item["pattern"]
        tag = path.parent.name
        prefix = tag if samples_per_pixel == 1 else f"{tag}_s{samples_per_pixel}"
        stats_path = VIS_DIR / f"{prefix}_statistics.json"
        stats = {
            "pattern": pattern,
            "tag": tag,
            "mesh": item["mesh"],
            "samples_per_pixel": samples_per_pixel,
            "evaluation_grid": sample_counts.tolist(),
            "unmapped_points": unmapped - centreline_unmapped,
            "max_abs_tolerance_pixels": MAX_ABS_RESIDUAL_PIXELS,
            "components": {},
            "centreline": {
                "reference_y_equivalent_pixels": centre_y / pitch,
                "sample_count": x.size,
                "unmapped_points": centreline_unmapped,
                "components": {},
            },
        }
        if unmapped:
            stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
            raise ValueError(f"{pattern}: {unmapped} unmapped ROI or centreline points")

        for axis, field, line in zip("xyz", residual, centreline_residual):
            stats["components"][axis] = summarise_residual(field)
            stats["centreline"]["components"][axis] = summarise_residual(line)

        stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        peak_residual = max(
            component["max_abs_residual_pixels"]
            for component in stats["components"].values()
        )
        residual_limit = peak_residual or MAX_ABS_RESIDUAL_PIXELS
        extent = bounds.ravel() / pitch
        save_maps(
            VIS_DIR / f"{prefix}_interpolated.png",
            f"{pattern} | Quad9 interpolation",
            recovered,
            extent,
            displacement_limit,
        )
        save_maps(
            VIS_DIR / f"{prefix}_analytical.png",
            f"{pattern} | Analytical displacement",
            exact,
            extent,
            displacement_limit,
        )
        save_maps(
            VIS_DIR / f"{prefix}_residual.png",
            f"{pattern} | Interpolated minus analytical",
            residual,
            extent,
            residual_limit,
        )
        save_centreline_residual(
            VIS_DIR / f"{prefix}_centreline_residual.png",
            f"{pattern} | Centreline residual (Quad9 minus analytical)",
            x / pitch,
            centreline_residual,
        )
        tolerance_met = peak_residual <= MAX_ABS_RESIDUAL_PIXELS
        print(
            f"{pattern}: max |residual| {peak_residual:.6g} equivalent px, "
            f"tolerance {'met' if tolerance_met else 'exceeded'}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refinement", type=int, default=1)
    parser.add_argument("--samples-per-pixel", type=int, default=SAMPLES_PER_PIXEL)
    args = parser.parse_args()
    analyse(args.refinement, args.samples_per_pixel)


if __name__ == "__main__":
    main()
