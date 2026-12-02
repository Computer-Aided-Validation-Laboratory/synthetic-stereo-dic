# --------------------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# --------------------------------------------------------------------------------------

"""Render the static conical frustum with five calibrated Riley cameras."""

import argparse
import json
from dataclasses import replace
from math import radians, tan
from pathlib import Path

import numpy as np
import riley
from numpy.typing import NDArray
from render_finite_stars_3d import (
    CAMERA_LABELS,
    FOCAL_LENGTH,
    OFF_AXIS_MARGIN_PIXELS,
    OUTPUT_DIR,
    PSF_SIGMA_PIXELS,
    PSF_SUPPORT_RADIUS_PIXELS,
    ROOT,
    SENSOR_PITCH,
    SPECKLE_DIAMETER_PIXELS,
    STEREO_ANGLE_DEGREES,
    THREADS,
    create_disk_shader,
    create_render_camera,
    save_calibrations,
)
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

DATA_DIR = ROOT / "data" / "conicalfrustrum"
DEFAULT_CASE = "cf3d_r500-10_l4000_e200x256"


def fit_end_hoops(
    pixels: tuple[int, int],
    length: float,
    large: float,
    small: float,
) -> tuple[float, float]:
    """Return the axial camera position and stand-off for exact end-centre framing."""
    width, height = pixels
    fx, fy = FOCAL_LENGTH / np.asarray(SENSOR_PITCH)
    horizontal_slope = (width - 1) / (2 * fx)
    # In an even-height sensor the two central rows have equal and opposite offsets.
    vertical_slope = 0.5 / fy if height % 2 == 0 else 0.0
    standoff_midline = (length / horizontal_slope + large + small) / 2
    if vertical_slope == 0.0:
        depth_large = standoff_midline - large
        return float(horizontal_slope * depth_large), float(standoff_midline)

    vertical_factor = 1 + vertical_slope**2

    def front_depth(standoff: float, radius: float) -> float:
        discriminant = vertical_factor * radius**2 - (vertical_slope * standoff) ** 2
        return (standoff - np.sqrt(max(0.0, discriminant))) / vertical_factor

    def width_error(standoff: float) -> float:
        depths = front_depth(standoff, large) + front_depth(standoff, small)
        return horizontal_slope * depths - length

    # At this stand-off the central row is tangent to the small rim.
    upper = small * np.sqrt(vertical_factor) / vertical_slope
    if upper <= large or width_error(large) >= 0 or width_error(upper) <= 0:
        raise ValueError(
            "Cannot frame both rim centres with these dimensions and optics"
        )
    standoff = brentq(width_error, large, upper, xtol=1e-12)
    axial = horizontal_slope * front_depth(standoff, large)
    return float(axial), float(standoff)


def create_frustum_cameras(
    pixels: tuple[int, int],
    coords: NDArray[np.float64],
    geometry: dict,
    seam_degrees: float,
) -> tuple[riley.Camera, ...]:
    """Arrange a broadside camera and four 20-degree partners on a common plane."""
    axial, standoff = fit_end_hoops(
        pixels, geometry["length"], geometry["large_radius"], geometry["small_radius"]
    )
    front_azimuth = radians(seam_degrees) - np.pi
    front = np.array([0.0, np.cos(front_azimuth), np.sin(front_azimuth)])
    right = np.array([-1.0, 0.0, 0.0])  # Increasing cone X points towards image left.
    up = np.cross(front, right)
    face_basis = np.column_stack((right, up, front))
    target = np.array([axial, 0.0, 0.0])
    position = target + standoff * front
    face = create_render_camera(
        pixels,
        tuple(position),
        tuple(Rotation.from_matrix(face_basis).as_euler("ZYX")),
        tuple(target),
    )
    angle = radians(STEREO_ANGLE_DEGREES)
    baseline = standoff * tan(angle)
    sensor_half_width = (pixels[0] / 2 - OFF_AXIS_MARGIN_PIXELS) * SENSOR_PITCH[0]
    cameras = [face]
    for horizontal, vertical in ((-1, 0), (1, 0), (0, 1), (0, -1)):
        offset = baseline * (horizontal * right + vertical * up)
        # Keep sensor-oriented left/right/above/below and put every camera on the
        # same working plane. Each tilted camera looks at the face-on target.
        position = np.array(face.pos_world) + offset
        tilt = Rotation.from_euler("YX", [horizontal * angle, -vertical * angle])
        basis = face_basis @ tilt.as_matrix()
        local = (coords - position) @ basis
        depth = -local[:, 2]
        if np.any(depth <= 0):
            raise ValueError("Frustum extends behind an off-axis camera")
        horizontal_limit = sensor_half_width / np.max(np.abs(local[:, 0] / depth))
        cameras.append(
            replace(
                face,
                pos_world=tuple(position),
                rot_world=tuple(Rotation.from_matrix(basis).as_euler("ZYX")),
                focal_length=min(FOCAL_LENGTH, float(horizontal_limit)),
            )
        )
    return tuple(cameras)


def sample_face_on(
    camera: riley.Camera,
    geometry: dict,
    pitch: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Intersect face-on pixel-centre rays with the exact finite lateral surface."""
    length = geometry["length"]
    large, small = geometry["large_radius"], geometry["small_radius"]
    taper = (large - small) / length
    axial_camera = camera.pos_world[0]
    standoff = np.hypot(*camera.pos_world[1:])
    width, height = camera.pixels_num
    fx, fy = camera.focal_length / np.asarray(camera.pixels_size)
    x_slope = (np.arange(width)[None, :] - (width - 1) / 2) / fx
    y_slope = (np.arange(height)[:, None] - (height - 1) / 2) / fy
    radius_at_axis = large - taper * axial_camera
    # Ray depth d gives x = axial_camera − x_slope*d and transverse
    # radius hypot(standoff − d, y_slope*d). Solve the equality of their squares.
    curvature = taper * x_slope
    quadratic = 1 + y_slope**2 - curvature**2
    linear_half = standoff + radius_at_axis * curvature
    constant = standoff**2 - radius_at_axis**2
    discriminant = linear_half**2 - quadratic * constant
    root = np.sqrt(np.maximum(discriminant, 0))
    near = constant / (linear_half + root)
    far = (linear_half + root) / quadratic
    tolerance = 1e-8 * pitch

    axial_points = np.full(discriminant.shape, np.nan)
    for depth in (near, far):
        axial = axial_camera - x_slope * depth
        visible = (
            (discriminant >= 0)
            & (depth > 0)
            & (axial >= -tolerance)
            & (axial <= length + tolerance)
            & np.isnan(axial_points)
        )
        axial_points[visible] = np.clip(axial[visible], 0, length)
    return axial_points / pitch, (large - taper * axial_points) / pitch


def render_dataset(dataset: Path, output: Path, *, threads: int) -> None:
    """Render one reference image per camera and write the matching calibrations."""
    metadata = json.loads((dataset / "metadata.json").read_text(encoding="utf-8"))
    geometry = metadata["geometry"]
    pixels = tuple(metadata["roi_pixels"])
    pitch = metadata["pixel_pitch"]
    coords = riley.load_csv(dataset / "coords.csv")
    connect = riley.load_csv(dataset / "connect.csv", dtype=np.int64)
    uvs = riley.load_csv(dataset / "uvs.csv")
    displacements = tuple(
        riley.load_csv(dataset / f"field_disp_{axis}.csv") for axis in "xyz"
    )
    if metadata["frames"] != ["reference"] or any(
        frame.shape != (len(coords), 1) or np.any(frame) for frame in displacements
    ):
        raise ValueError("Expected a single static reference frame")
    cameras = create_frustum_cameras(
        pixels, coords, geometry, metadata["uv"]["seam_azimuth_degrees"]
    )
    axial, radius = sample_face_on(cameras[0], geometry, pitch)
    width, height = pixels
    rows = sorted({(height - 1) // 2, height // 2})
    requested = np.array([geometry["small_radius"], geometry["large_radius"]]) / pitch
    np.testing.assert_allclose(
        radius[rows][:, [0, -1]],
        np.broadcast_to(requested, (len(rows), 2)),
        rtol=0.0,
        atol=1e-8,
    )

    # The dataset already uses a common UV scale for both axes.
    shader = create_disk_shader(uvs, pitch)
    convention = riley.ConnectConvention(
        riley.EElemType.QUAD9,
        riley.EConnectAxis.ROW,
        0,
        riley.ENodeOrder.RILEY,
    )
    mesh = riley.create_mesh(
        convention,
        riley.MeshType.quad9,
        coords,
        connect,
        riley.MeshShaderSet(mono=shader),
        disp=displacements,
    )
    config = riley.RasterConfig(
        parallel=threads,
        save_strategy=riley.SaveStrategy.disk,
        output_name_format="cam{camera}_frame{frame}",
    )
    output.mkdir(parents=True, exist_ok=True)
    print(f"Rendering {dataset.name} with Riley", flush=True)
    riley.raster(mesh, cameras, config, out_dir=str(output))

    np.savez_compressed(
        output / "face_on_hoop_radius.npz",
        radius_equivalent_pixels=radius,
        axial_equivalent_pixels=axial,
    )
    np.savetxt(
        output / "face_on_centreline_hoops.csv",
        np.column_stack((np.arange(width), axial[rows[0]], radius[rows[0]])),
        delimiter=",",
        header="column_index,axial_equivalent_px,radius_equivalent_px",
        fmt=("%d", "%.12g", "%.12g"),
        comments="",
    )
    acquisition = {
        "dataset": dataset.name,
        "image_pattern": "cam{camera}_frame0.tiff",
        "frames": {"0": "reference"},
        "stereo_angle_degrees": STEREO_ANGLE_DEGREES,
        # Export the same 0.1 mm/equivalent-pixel scale as the finite-star cases.
        **save_calibrations(output, cameras, pixel_pitch=pitch),
        "speckle": {
            "pattern": "disk",
            "intrinsic_diameter_equivalent_pixels": SPECKLE_DIAMETER_PIXELS,
            "radius_object_units": shader.params.radius,
            "coverage": shader.params.coverage,
            "radius_jitter_object_units": shader.params.jitter,
            "foreground": shader.params.foreground,
            "background": shader.params.background,
            "seed": shader.params.seed,
        },
        "psf": {
            "type": "gaussian",
            "sigma_pixels": PSF_SIGMA_PIXELS,
            "support_radius_pixels": PSF_SUPPORT_RADIUS_PIXELS,
        },
        "sub_samples_per_axis": cameras[0].sub_sample,
        "face_on_hoops": {
            "map": "face_on_hoop_radius.npz",
            "centreline": "face_on_centreline_hoops.csv",
            "centreline_row_indices": rows,
            "index_convention": "zero-based image rows and columns at pixel centres",
            "map_layout": "[row, column], NaN where the ray misses the lateral surface",
        },
        "cameras": [
            {
                "index": idx,
                "label": label,
                "pixels": camera.pixels_num,
                "position": camera.pos_world,
                "rotation_zyx_radians": camera.rot_world,
                "focal_length": camera.focal_length,
            }
            for idx, (label, camera) in enumerate(zip(CAMERA_LABELS, cameras))
        ],
    }
    (output / "acquisition.json").write_text(
        json.dumps(acquisition, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "tags", nargs="*", metavar="CASE", help=f"defaults to {DEFAULT_CASE}"
    )
    parser.add_argument("--threads", type=int, default=THREADS)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    tags = tuple(dict.fromkeys(args.tags or (DEFAULT_CASE,)))
    for tag in tags:
        if (
            Path(tag).name != tag
            or not tag.startswith("cf3d_")
            or not (DATA_DIR / tag / "metadata.json").is_file()
        ):
            parser.error(f"unknown frustum dataset {tag!r}")
    for tag in tags:
        render_dataset(DATA_DIR / tag, OUTPUT_DIR / tag, threads=args.threads)


if __name__ == "__main__":
    main()
