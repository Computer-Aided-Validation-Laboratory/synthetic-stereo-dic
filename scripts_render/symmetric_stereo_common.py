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
from render_conical_frustrum import create_frustum_cameras
from render_finite_stars_3d import (
    OFF_AXIS_MARGIN_PIXELS,
    OUTPUT_DIR,
    THREADS,
    create_cameras,
    create_disk_shader,
    save_calibrations,
)
from scipy.spatial.transform import Rotation

# User-configurable constants.
HALF_ANGLE_DEGREES = 10.0
LABELS = ("left", "right")
IMAGE_STEM = "symmetric_cam{camera}_frame{frame}"


def render(dataset: Path, threads: int) -> None:
    """Render both symmetric views using the original benchmark optics and UVs."""
    meta = json.loads((dataset / "metadata.json").read_text())
    pixels = tuple(meta["roi_pixels"])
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
    output = OUTPUT_DIR / dataset.name
    output.mkdir(parents=True, exist_ok=True)
    print(f"Rendering symmetric pair for {dataset.name}", flush=True)
    config = riley.RasterConfig(
        parallel=threads,
        save_strategy=riley.SaveStrategy.disk,
        output_name_format=IMAGE_STEM,
    )
    riley.raster(mesh, cameras, config, out_dir=str(output))
    # Both symmetric camera translations use the common 0.1 mm/equivalent-pixel scale.
    calibration = save_calibrations(
        output,
        cameras,
        pixel_pitch=meta["pixel_pitch"],
        labels=LABELS,
        setup="symmetric",
    )
    acquisition = {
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
        "image_pattern": IMAGE_STEM + ".tiff",
        "stereo_angle_degrees": 2 * HALF_ANGLE_DEGREES,
        "off_axis_degrees": [-HALF_ANGLE_DEGREES, HALF_ANGLE_DEGREES],
        **calibration,
        "cameras": [
            {
                "index": index,
                "label": label,
                "pixels": camera.pixels_num,
                "position": camera.pos_world,
                "rotation_zyx_radians": camera.rot_world,
                "focal_length": camera.focal_length,
            }
            for index, (label, camera) in enumerate(zip(LABELS, cameras))
        ],
    }
    (output / "acquisition_symmetric.json").write_text(
        json.dumps(acquisition, indent=2) + "\n"
    )
    print(f"Saved symmetric pair to {output}", flush=True)


def run_cases(
    description: str, data_dir: Path, prefix: str, *, defaults: tuple[str, ...]
) -> None:
    """Run the selected symmetric renders for one benchmark family."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("tags", nargs="*", metavar="CASE")
    parser.add_argument("--threads", type=int, default=THREADS)
    args = parser.parse_args()
    datasets = {
        path.parent.name: path.parent
        for path in sorted(data_dir.glob(f"{prefix}_*/metadata.json"))
    }
    tags = args.tags or defaults or tuple(datasets)
    if not tags:
        parser.error(f"no {prefix} datasets found in {data_dir}")
    if args.threads < 1 or any(tag not in datasets for tag in tags):
        parser.error(f"provide valid {prefix} case tags and a positive thread count")
    for tag in dict.fromkeys(tags):
        render(datasets[tag], args.threads)
