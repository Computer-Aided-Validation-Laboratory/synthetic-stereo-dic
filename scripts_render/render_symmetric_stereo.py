"""Render the symmetric 20-degree stereo pair for finite-star and frustum cases."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import riley
from render_conica_frustrum import DEFAULT_CASE as FRUSTUM_CASE
from render_conica_frustrum import create_frustum_cameras
from render_finite_stars_3d import (
    DATA_DIR as FINITE_STAR_DATA,
)
from render_finite_stars_3d import (
    OFF_AXIS_MARGIN_PIXELS,
    OUTPUT_DIR,
    ROOT,
    THREADS,
    create_cameras,
    create_disk_shader,
    save_calibrations,
)
from scipy.spatial.transform import Rotation

# User-configurable constants.
HALF_ANGLE_DEGREES = 10.0
CASE_TAGS: tuple[
    str, ...
] = ()  # Empty selects all finite stars and the default frustum.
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="*", metavar="CASE")
    parser.add_argument("--threads", type=int, default=THREADS)
    args = parser.parse_args()
    datasets = {
        path.parent.name: path.parent
        for directory, prefix in (
            (FINITE_STAR_DATA, "fs3d"),
            (ROOT / "data/conicalfrustrum", "cf3d"),
        )
        for path in directory.glob(f"{prefix}_*/metadata.json")
    }
    tags = (
        args.tags
        or CASE_TAGS
        or (*sorted(tag for tag in datasets if tag.startswith("fs3d_")), FRUSTUM_CASE)
    )
    if args.threads < 1 or any(tag not in datasets for tag in tags):
        parser.error("provide valid case tags and a positive thread count")
    for tag in dict.fromkeys(tags):
        render(datasets[tag], args.threads)


if __name__ == "__main__":
    main()
