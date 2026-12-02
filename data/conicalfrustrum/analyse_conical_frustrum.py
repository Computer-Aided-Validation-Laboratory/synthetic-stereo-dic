# --------------------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# --------------------------------------------------------------------------------------

"""Verify a frustum's curved Quad9 geometry and visualize its developed texture."""

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from generate_conical_frustrum import IntArray, develop, quad9_basis
from numpy.typing import NDArray
from PIL import Image

# User-configurable constants.
DATA_DIR = Path(__file__).resolve().parent
VIS_DIR = DATA_DIR / "vis"
SPECKLE_IMAGE = DATA_DIR.parents[1] / "patterns" / "speckle_mono.bmp"
EQUIVALENT_PIXELS_PER_TEXEL = 1.0
SAMPLES_PER_ELEMENT_AXIS = 7  # Includes edges, corners and interior.
GEOMETRY_TOLERANCE_PIXELS = 0.01  # Object-space diagnostic.
ANALYSIS_BLOCK_ELEMENTS = 1024
HOOP_INTERVAL = 20
WINDOW_SIZE = (2000, 700)


def measure_errors(
    coords: NDArray[np.float64],
    connect: IntArray,
    uv: NDArray[np.float64],
    metadata: dict,
) -> tuple[dict, NDArray[np.float64]]:
    """Return global error statistics and the peak position error per cell."""
    length, large, small = (
        metadata["geometry"][key] for key in ("length", "large_radius", "small_radius")
    )
    slope = (large - small) / length
    front = np.deg2rad(metadata["uv"]["seam_azimuth_degrees"]) - np.pi
    pitch = metadata["pixel_pitch"]
    global_azimuth = np.arctan2(coords[:, 2], coords[:, 1])
    principal_radius = np.linalg.norm(coords[:, 1:], axis=1) * np.hypot(1, slope)
    curvature = pitch / principal_radius
    grid = np.linspace(-1, 1, SAMPLES_PER_ELEMENT_AXIS)
    qx, qy = np.meshgrid(grid, grid)
    basis, dxi, deta = quad9_basis(np.column_stack((qx.ravel(), qy.ravel())))
    metric_names = (
        "geometry_error_pixels",
        "developed_uv_error_pixels",
        "principal_stretch_error",
    )
    totals = np.zeros(3)
    peaks = np.zeros(3)
    by_cell = np.empty(len(connect))
    for start in range(0, len(connect), ANALYSIS_BLOCK_ELEMENTS):
        stop = start + ANALYSIS_BLOCK_ELEMENTS
        nodes = connect[start:stop]
        xyz = coords[nodes]
        azimuth = global_azimuth[nodes]
        # Unwrap each patch around its centre, then place that centre on the UV branch.
        local = azimuth - azimuth[:, 8, None]
        unwrapped = np.arctan2(np.sin(local), np.cos(local))
        centre = azimuth[:, 8, None] - front
        material = unwrapped + np.arctan2(np.sin(centre), np.cos(centre))
        interpolated = basis @ xyz
        axial = interpolated[..., 0]
        radius = large - slope * axial
        angle = material @ basis.T
        analytical = radius[..., None] * np.stack(
            (np.cos(angle + front), np.sin(angle + front)), axis=-1
        )
        error = np.linalg.norm(interpolated[..., 1:] - analytical, axis=-1) / pitch
        by_cell[start:stop] = error.max(axis=1)
        uv_nodes = uv[nodes]
        uv_error = (
            np.linalg.norm(basis @ uv_nodes - develop(radius, angle, slope), axis=-1)
            / pitch
        )

        # Compare the UV Jacobian to the exact meridional/circumferential metric.
        dx = np.stack((xyz[..., 0] @ dxi.T, xyz[..., 0] @ deta.T), axis=-1)
        dtheta = np.stack((material @ dxi.T, material @ deta.T), axis=-1)
        exact_jac = np.stack(
            (np.hypot(1, slope) * dx, radius[..., None] * dtheta), axis=-2
        )
        uv_jac = np.stack((dxi @ uv_nodes, deta @ uv_nodes), axis=-1)
        relative = uv_jac @ np.linalg.inv(exact_jac)
        # The two singular values are the principal local stretches.
        stretches = np.linalg.svd(relative, compute_uv=False)
        metric_error = np.max(np.abs(stretches - 1), axis=-1)
        for index, values in enumerate((error, uv_error, metric_error)):
            totals[index] += np.sum(values**2)
            peaks[index] = max(peaks[index], values.max())

    sampled = len(connect) * len(basis)
    stats = {
        name: {"max": float(peak), "rms": float(np.sqrt(total / sampled))}
        for name, peak, total in zip(metric_names, peaks, totals)
    }
    stats["samples"] = sampled
    stats["curvature_per_equivalent_pixel"] = {
        "min": float(curvature.min()),
        "max": float(curvature.max()),
    }
    stats["geometry_tolerance_pixels"] = GEOMETRY_TOLERANCE_PIXELS
    stats["geometry_tolerance_met"] = bool(peaks[0] <= GEOMETRY_TOLERANCE_PIXELS)
    return stats, by_cell


def save_mesh_views(
    tag: str,
    coords: NDArray[np.float64],
    connect: IntArray,
    uv: NDArray[np.float64],
    errors: NDArray[np.float64],
    metadata: dict,
) -> None:
    """Render surface, hoop lines, wrapped speckle, curvature, and geometry error."""
    pitch = metadata["pixel_pitch"]
    length = metadata["geometry"]["length"]
    large = metadata["geometry"]["large_radius"]
    small = metadata["geometry"]["small_radius"]
    axial = metadata["mesh"]["axial_elements"]
    front = np.deg2rad(metadata["uv"]["seam_azimuth_degrees"]) - np.pi

    cells = np.column_stack((np.full(len(connect), 9), connect))
    grid = pv.UnstructuredGrid(
        cells.ravel(), np.full(len(connect), pv.CellType.BIQUADRATIC_QUAD), coords
    )
    grid.cell_data["FE error (equivalent px)"] = errors
    grid.point_data["Hoop curvature (1/equivalent px)"] = pitch / (
        np.linalg.norm(coords[:, 1:], axis=1) * np.hypot(1, (large - small) / length)
    )
    # Pillow also handles the bitmap headers unsupported by VTK's BMP reader.
    with Image.open(SPECKLE_IMAGE) as image:
        texture = pv.Texture(np.array(image.convert("L")))
    texture.repeat = True
    texture.interpolate = True
    # Preserve the bitmap aspect ratio and tile uniformly in developed object space.
    texture_size = np.asarray(texture.dimensions) * pitch * EQUIVALENT_PIXELS_PER_TEXEL
    grid.active_texture_coordinates = (uv - uv.min(axis=0)) / texture_size
    surface = grid.extract_surface(algorithm="dataset_surface", nonlinear_subdivision=2)
    if surface.active_texture_coordinates is None:
        raise RuntimeError("PyVista dropped the developed texture coordinates")

    rings = []
    hoop_ids = np.rint(2 * axial * coords[:, 0] / length).astype(int)
    azimuth = np.arctan2(coords[:, 2], coords[:, 1])
    for hoop in sorted(set(range(0, 2 * axial, 2 * HOOP_INTERVAL)) | {2 * axial}):
        ids = np.flatnonzero(hoop_ids == hoop)
        points = coords[ids[np.argsort(azimuth[ids])]]
        rings.append(pv.lines_from_points(points, close=True))
    seam_points = coords[-metadata["mesh"]["duplicated_seam_nodes"] :]
    seam_line = pv.lines_from_points(seam_points[np.argsort(seam_points[:, 0])])
    direction = np.array([0.0, np.cos(front), np.sin(front)])
    target = np.array([length / 2, 0.0, 0.0])
    pv.global_theme.background = "white"
    for name, title, mesh_options in (
        (
            "mesh",
            "Quad9 frustum, hoop lines and rear UV seam",
            {"color": "lightsteelblue"},
        ),
        (
            "speckle",
            "Speckle bitmap wrapped in developed UVs",
            {"texture": texture, "lighting": False},
        ),
        (
            "curvature",
            "Circumferential principal curvature",
            {
                "scalars": "Hoop curvature (1/equivalent px)",
                "cmap": "viridis",
                "log_scale": True,
            },
        ),
        (
            "geometry_error",
            "Maximum sampled Quad9 geometry error per cell",
            {"scalars": "FE error (equivalent px)", "cmap": "magma"},
        ),
    ):
        plotter = pv.Plotter(off_screen=True, window_size=WINDOW_SIZE)
        try:
            plotter.add_mesh(surface, **mesh_options)
            if name == "mesh":
                for ring in rings:
                    plotter.add_mesh(ring, color="navy", line_width=1.2)
                plotter.add_mesh(seam_line, color="firebrick", line_width=2)
            plotter.add_text(title, position="upper_left", color="black", font_size=13)
            view = -direction if name == "mesh" else direction
            up = np.cross(view, [1.0, 0.0, 0.0])
            plotter.camera_position = (target + 2 * length * view, target, up)
            plotter.enable_parallel_projection()
            plotter.camera.parallel_scale = max(
                1.3 * large, 0.56 * length / (WINDOW_SIZE[0] / WINDOW_SIZE[1])
            )
            plotter.show(screenshot=str(VIS_DIR / f"{tag}_{name}.png"))
        finally:
            plotter.close()


def save_developed_uv(
    tag: str, uv: NDArray[np.float64], connect: IntArray, metadata: dict
) -> None:
    """Draw the developed mesh and the two edges of the UV seam."""
    pitch = metadata["pixel_pitch"]
    seam_count = metadata["mesh"]["duplicated_seam_nodes"]
    # Original and duplicate seam vertices have identical positions but opposite UV angles.
    sine = metadata["geometry"]["large_radius"] - metadata["geometry"]["small_radius"]
    sine /= np.hypot(metadata["geometry"]["length"], sine)
    phi = np.arctan2(uv[:, 1], uv[:, 0])
    positive = np.isclose(phi, np.pi * sine, atol=1e-10, rtol=0)
    fig, axis = plt.subplots(figsize=(10, 6), layout="constrained")
    axis.triplot(
        uv[:, 0] / pitch,
        uv[:, 1] / pitch,
        np.vstack((connect[:, [0, 1, 2]], connect[:, [0, 2, 3]])),
        linewidth=0.3,
        color="0.45",
    )
    for points in (uv[positive], uv[-seam_count:]):
        points = points[np.argsort(np.linalg.norm(points, axis=1))] / pitch
        axis.plot(points[:, 0], points[:, 1], color="firebrick", linewidth=1.6)
    axis.set(
        title="Developed material UV mesh",
        xlabel="Developed U (equivalent px)",
        ylabel="Developed V (equivalent px)",
        aspect="equal",
    )
    fig.savefig(VIS_DIR / f"{tag}_developed_uv.png", dpi=180)
    plt.close(fig)


def analyse(folder: Path) -> dict:
    """Read a Riley dataset and write its diagnostic plots and statistics."""
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    coords = np.loadtxt(folder / "coords.csv", delimiter=",", ndmin=2)
    connect = np.loadtxt(folder / "connect.csv", delimiter=",", dtype=np.int64, ndmin=2)
    uvs = np.loadtxt(folder / "uvs.csv", delimiter=",", ndmin=2)
    if connect.shape[1] != 9 or len(coords) != len(uvs):
        raise ValueError(f"Expected Quad9 cells and per-node UVs in {folder}")
    tag = folder.name
    uv_info = metadata["uv"]
    uv = uvs * uv_info["object_units_per_uv"] + uv_info["origin"]
    stats, errors = measure_errors(coords, connect, uv, metadata)
    stats.update(
        {
            "tag": tag,
            "mesh": metadata["mesh"],
            "geometry": metadata["geometry"],
            "pixel_pitch": metadata["pixel_pitch"],
            "uv_seam_azimuth_degrees": uv_info["seam_azimuth_degrees"],
            "visualization_texture": str(
                SPECKLE_IMAGE.relative_to(DATA_DIR.parents[1])
            ),
            "equivalent_pixels_per_texel": EQUIVALENT_PIXELS_PER_TEXEL,
        }
    )
    save_mesh_views(tag, coords, connect, uv, errors, metadata)
    save_developed_uv(tag, uv, connect, metadata)
    (VIS_DIR / f"{tag}_statistics.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"{tag}: peak geometry {stats['geometry_error_pixels']['max']:.6g} px, "
        f"peak UV {stats['developed_uv_error_pixels']['max']:.6g} px",
        flush=True,
    )
    return stats


def save_convergence(results: list[dict]) -> None:
    """Report independent axial and circumferential refinements."""
    comparisons = []
    for base in results:
        base_mesh = base["mesh"]
        for refined in results:
            other = refined["mesh"]
            if any(
                base[key] != refined[key]
                for key in ("geometry", "pixel_pitch", "uv_seam_azimuth_degrees")
            ):
                continue
            for direction, fixed in (
                ("axial", "circumferential"),
                ("circumferential", "axial"),
            ):
                axis_key, fixed_key = f"{direction}_elements", f"{fixed}_elements"
                if (
                    base_mesh[fixed_key] != other[fixed_key]
                    or base_mesh[axis_key] >= other[axis_key]
                ):
                    continue
                comparisons.append(
                    {
                        "direction": direction,
                        "baseline": base["tag"],
                        "refined": refined["tag"],
                        "elements": [base_mesh[axis_key], other[axis_key]],
                        **{
                            key: [base[key], refined[key]]
                            for key in (
                                "geometry_error_pixels",
                                "developed_uv_error_pixels",
                                "principal_stretch_error",
                            )
                        },
                    }
                )
    if not comparisons:
        return
    (VIS_DIR / "convergence.json").write_text(
        json.dumps(comparisons, indent=2) + "\n", encoding="utf-8"
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for axis, direction in zip(axes, ("axial", "circumferential")):
        for comparison in comparisons:
            if comparison["direction"] != direction:
                continue
            for key, label in (
                ("geometry_error_pixels", "Geometry"),
                ("developed_uv_error_pixels", "Developed UV"),
            ):
                axis.loglog(
                    comparison["elements"],
                    [item["max"] for item in comparison[key]],
                    marker="o",
                    label=label,
                )
        axis.set(
            xlabel=f"{direction.capitalize()} elements",
            ylabel="Maximum error (equivalent px)",
        )
        if axis.lines:
            handles, labels = axis.get_legend_handles_labels()
            legend = dict(zip(labels, handles))
            axis.legend(legend.values(), legend.keys())
        axis.grid(alpha=0.25)
    fig.savefig(VIS_DIR / "convergence.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "tags", nargs="*", metavar="CASE", help="defaults to all generated cases"
    )
    args = parser.parse_args()
    if min(SAMPLES_PER_ELEMENT_AXIS, HOOP_INTERVAL) < 1 or SAMPLES_PER_ELEMENT_AXIS < 3:
        raise ValueError(
            "Require at least three samples per axis and positive hoop interval"
        )
    if not np.isfinite(EQUIVALENT_PIXELS_PER_TEXEL) or EQUIVALENT_PIXELS_PER_TEXEL <= 0:
        raise ValueError("The visualization texture scale must be finite and positive")
    datasets = {
        path.parent.name: path.parent for path in DATA_DIR.glob("cf3d_*/metadata.json")
    }
    tags = sorted(set(args.tags or datasets))
    if not tags or any(tag not in datasets for tag in tags):
        parser.error("provide existing frustum case tags or generate a dataset first")
    matplotlib.use("Agg")
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    save_convergence([analyse(datasets[tag]) for tag in tags])


if __name__ == "__main__":
    main()
