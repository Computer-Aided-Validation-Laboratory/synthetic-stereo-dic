# --------------------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# --------------------------------------------------------------------------------------

"""Render the symmetric 20-degree stereo pair for finite-star and frustum cases."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import riley
from render_cone_faceon import create_frustum_cameras
from render_star_faceon import (
    CAMERA_PIXELS,
    OFF_AXIS_MARGIN_PIXELS,
    OUTPUT_DIR,
    THREADS,
    create_cameras,
    create_disk_shader,
    find_star_datasets,
    render_pair,
)
from scipy.spatial.transform import Rotation

# User-configurable constants.
HALF_ANGLE_DEGREES = 10.0
LABELS = ("camera0", "camera1")


def render(dataset: Path, output: Path, threads: int) -> None:
    """Render both symmetric views using the original benchmark optics and UVs."""
    meta = json.loads((dataset / "metadata.json").read_text())
    pixels = CAMERA_PIXELS
    coords = riley.load_csv(dataset / "coords.csv")
    uvs = riley.load_csv(dataset / "uvs.csv")
    connect = riley.load_csv(dataset / "connect.csv", dtype=np.int64)
    disp = tuple(riley.load_csv(dataset / f"field_disp_{axis}.csv") for axis in "xyz")

    if "geometry" in meta:
        face = create_frustum_cameras(
            pixels, coords, meta["geometry"], meta["uv"]["seam_azimuth_degrees"]
        )[0]
        # Preserve the frustum's deliberate vertical crop.
        framing_points = coords
        fit_axes = slice(0, 1)
    else:
        bounds = np.asarray(meta["roi_bounds"])
        face = create_cameras(bounds, pixels)[0]
        (xmin, xmax), (ymin, ymax) = bounds
        framing_points = np.array(
            [(x, y, 0.0) for x in (xmin, xmax) for y in (ymin, ymax)]
        )
        fit_axes = slice(None)
        uv_min = uvs.min(axis=0)
        uvs = (uvs - uv_min) / (uvs.max(axis=0) - uv_min)

    target = np.asarray(face.roi_cent_world)
    basis = Rotation.from_euler("ZYX", face.rot_world).as_matrix()
    distance = np.linalg.norm(face.pos_world - target)
    angle = np.deg2rad(HALF_ANGLE_DEGREES)
    offsets = distance * np.tan(angle)
    sensor_half = (np.asarray(pixels) / 2 - OFF_AXIS_MARGIN_PIXELS) * face.pixels_size
    poses = []
    focal = face.focal_length
    for sign in (-1, 1):
        position = np.asarray(face.pos_world) + sign * offsets * basis[:, 0]
        local_basis = basis @ Rotation.from_euler("y", sign * angle).as_matrix()
        local = (framing_points - position) @ local_basis
        projected = local[:, :2] / -local[:, 2, None]
        limits = sensor_half[fit_axes] / np.max(np.abs(projected[:, fit_axes]), axis=0)
        focal = min(focal, float(np.min(limits)))
        poses.append(
            (tuple(position), tuple(Rotation.from_matrix(local_basis).as_euler("ZYX")))
        )
    cameras = tuple(
        replace(face, pos_world=position, rot_world=rotation, focal_length=focal)
        for position, rotation in poses
    )
    shader = create_disk_shader(uvs, meta["pixel_pitch"])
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
        disp=disp,
    )
    acquisition = {
        "psf": {
            "type": "gaussian",
            "sigma_pixels": cameras[0].psf_sigma_x,
            "support_radius_pixels": cameras[0].psf_support_rad,
        },
        "speckle": {
            "pattern": "disk",
            "radius_object_units": shader.params.radius,
            "radius_jitter_object_units": shader.params.jitter,
            "coverage": shader.params.coverage,
            "seed": shader.params.seed,
            "foreground": shader.params.foreground,
            "background": shader.params.background,
        },
        "dataset": dataset.name,
        "stereo_angle_degrees": 2 * HALF_ANGLE_DEGREES,
        "off_axis_degrees": [-HALF_ANGLE_DEGREES, HALF_ANGLE_DEGREES],
    }
    render_pair(
        mesh,
        output,
        cameras,
        LABELS,
        acquisition,
        pixel_pitch=meta["pixel_pitch"],
        threads=threads,
        setup="symmetric",
    )
    (output / "metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )


def run_cases(
    description: str, data_dir: Path, prefix: str, *, defaults: tuple[str, ...]
) -> None:
    """Run the selected symmetric renders for one benchmark family."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("tags", nargs="*", metavar="CASE")
    parser.add_argument("--threads", type=int, default=THREADS)
    args = parser.parse_args()
    if prefix == "star":
        datasets = find_star_datasets()
    else:
        datasets = {
            path.parent.name: path.parent
            for path in sorted(data_dir.glob("cf3d_*/metadata.json"))
        }
    tags = args.tags or defaults or tuple(datasets)
    if not tags:
        parser.error(f"no {prefix} datasets found in {data_dir}")
    if args.threads < 1 or any(tag not in datasets for tag in tags):
        parser.error(f"provide valid {prefix} case tags and a positive thread count")
    for tag in dict.fromkeys(tags):
        out_dir = (
            OUTPUT_DIR / "star" / f"{tag}_symm"
            if prefix == "star"
            else OUTPUT_DIR / "cone" / "symm"
        )
        render(datasets[tag], out_dir, args.threads)
