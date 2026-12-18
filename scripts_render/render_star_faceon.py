# --------------------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# --------------------------------------------------------------------------------------

"""Render finite-star datasets with five Riley cameras and four stereo pairs."""

import argparse
import csv
import json
from dataclasses import replace
from math import cos, radians, sin, tan
from pathlib import Path

import numpy as np
import riley
from numpy.typing import NDArray
from pyvale import calib
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "finitestar"
OUTPUT_DIR = ROOT / "out"
STAR_OUTPUT_DIR = OUTPUT_DIR / "star"
CASE_TAGS: tuple[str, ...] = ("inphase",)
PATTERN_SHORT_NAMES = {
    "in_plane": "inplane",
    "out_of_plane": "outofplane",
    "combined_in_phase": "inphase",
    "combined_antiphase": "antiphase",
    "combined_quadrature": "quadrature",
}

CAMERA_PIXELS = (4000, 3001)
STEREO_ANGLE_DEGREES = 20.0
SENSOR_PITCH = (3.45e-6, 3.45e-6)
FOCAL_LENGTH = 0.05
OFF_AXIS_MARGIN_PIXELS = 2.0

SPECKLE_DIAMETER_PIXELS = 4.0  # Nominal diameter in the face-on reference image.
SPECKLE_COVERAGE = 0.6
SPECKLE_SEED = 42
SPECKLE_RADIUS_JITTER_FRACTION = 0.0
# Keep the material intensities away from the endpoints of the 8-bit range.
SPECKLE_FOREGROUND = 0.1
SPECKLE_BACKGROUND = 0.9
PSF_SIGMA_PIXELS = 0.5
PSF_SUPPORT_RADIUS_PIXELS = 4.0 * PSF_SIGMA_PIXELS
SUB_SAMPLE = 8
THREADS = 8

CAMERA_LABELS = ("face_on", "left", "right", "above", "below")
FACEON_PAIRS = ("left",)
METRES_TO_MM = 1000.0
# One equivalent object pixel represents 0.1 mm. Keep mesh and raster poses in
# benchmark units, then scale both camera centres and targets for metric exports.
# This common scene scaling preserves projection, speckle size and stereo angles.
METRES_PER_EQUIVALENT_PIXEL = 1e-4
ROTATE_CAMERA = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])


def create_render_camera(
    pixels: tuple[int, int],
    position: tuple[float, float, float],
    rotation: tuple[float, float, float],
    target: tuple[float, float, float],
) -> riley.Camera:
    """Use the common benchmark optics and image output settings."""
    return riley.Camera(
        pixels_num=pixels,
        pixels_size=SENSOR_PITCH,
        focal_length=FOCAL_LENGTH,
        pos_world=position,
        rot_world=rotation,
        roi_cent_world=target,
        sub_sample=SUB_SAMPLE,
        render_format=riley.RenderFormat.mono,
        background_value=128.0,
        psf_type=riley.PsfType.gaussian,
        psf_sigma_x=PSF_SIGMA_PIXELS,
        psf_sigma_y=PSF_SIGMA_PIXELS,
        psf_support_rad=PSF_SUPPORT_RADIUS_PIXELS,
        output_files=(
            riley.ImageSaveOpts(
                format=riley.ImageFormat.tiff,
                file_bits=8,
                scaling=riley.ScaleStrategy.fixed,
                scaling_min=0.0,
                scaling_max=255.0,
            ),
        ),
    )


def create_disk_shader(uvs: NDArray[np.float64], pitch: float) -> riley.SpeckleShader:
    """Use the common seeded material-space speckle settings."""
    radius = 0.5 * SPECKLE_DIAMETER_PIXELS * pitch
    return riley.SpeckleShader(
        uvs=uvs,
        output_gain=255.0,
        params=riley.Disk2DParams(
            radius=radius,
            coverage=SPECKLE_COVERAGE,
            jitter=radius * SPECKLE_RADIUS_JITTER_FRACTION,
            seed=SPECKLE_SEED,
            foreground=SPECKLE_FOREGROUND,
            background=SPECKLE_BACKGROUND,
        ),
    )


def create_cameras(
    bounds: NDArray[np.float64],
    pixels: tuple[int, int],
) -> tuple[riley.Camera, ...]:
    """Frame the reference ROI and aim five cameras from a common XY plane."""
    (xmin, xmax), (ymin, ymax) = bounds
    corners = np.array(
        ((xmin, ymin, 0.0), (xmax, ymin, 0.0), (xmin, ymax, 0.0), (xmax, ymax, 0.0))
    )
    target = riley.roi_cent_from_coords(corners)
    # Place xmin and xmax on the exact centres of the first and last X pixels.
    half_world_x = 0.5 * (xmax - xmin)
    fx = FOCAL_LENGTH / SENSOR_PITCH[0]
    stand_off = half_world_x * fx / ((pixels[0] - 1) / 2.0)
    face_position = (target[0], target[1], target[2] + stand_off)
    face = create_render_camera(pixels, face_position, (0.0, 0.0, 0.0), target)

    angle = radians(STEREO_ANGLE_DEGREES)
    if not 0.0 < angle < np.pi / 2:
        raise ValueError("The stereo angle must lie between 0 and 90 degrees")
    stand_off = face_position[2] - target[2]
    baseline = stand_off * tan(angle)
    sensor_half_size = (np.asarray(pixels) / 2 - OFF_AXIS_MARGIN_PIXELS) * SENSOR_PITCH
    if np.any(sensor_half_size <= 0):
        raise ValueError("Off-axis margin must be smaller than half the sensor")
    cameras = [face]
    for horizontal, vertical in ((-1, 0), (1, 0), (0, 1), (0, -1)):
        position = (
            face_position[0] + horizontal * baseline,
            face_position[1] + vertical * baseline,
            face_position[2],
        )
        # Riley uses Euler order (Z, Y, X). Each off-axis pose is a single rotation.
        yaw, pitch = horizontal * angle, -vertical * angle
        rotation = np.array(
            (
                (cos(yaw), 0.0, sin(yaw)),
                (0.0, 1.0, 0.0),
                (-sin(yaw), 0.0, cos(yaw)),
            )
        ) @ np.array(
            (
                (1.0, 0.0, 0.0),
                (0.0, cos(pitch), -sin(pitch)),
                (0.0, sin(pitch), cos(pitch)),
            )
        )
        camera_corners = (corners - position) @ rotation
        projected = camera_corners[:, :2] / -camera_corners[:, 2, None]
        # Keep the common working plane and widen the off-axis field only as needed.
        focal_limit = float(
            np.min(sensor_half_size / np.max(np.abs(projected), axis=0))
        )
        cameras.append(
            replace(
                face,
                pos_world=position,
                rot_world=(0.0, yaw, pitch),
                focal_length=min(FOCAL_LENGTH, focal_limit),
            )
        )
    return tuple(cameras)


def read_camera_csv(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8", newline="") as source:
        return dict(csv.reader(source))


def save_calibrations(
    output: Path,
    cameras: tuple[riley.Camera, ...],
    *,
    pixel_pitch: float,
    labels: tuple[str, ...] = CAMERA_LABELS,
    setup: str = "face_on",
) -> dict[str, str | dict[str, str]]:
    """Save Riley OpenCV setups and calibration files in Pyvale's native schema."""
    world_units_to_metres = METRES_PER_EQUIVALENT_PIXEL / pixel_pitch
    metric_cameras = tuple(
        replace(
            camera,
            pos_world=tuple(
                value * world_units_to_metres for value in camera.pos_world
            ),
            roi_cent_world=tuple(
                value * world_units_to_metres for value in camera.roi_cent_world
            ),
            coord_sys=riley.CameraCoordSys.opencv,
        )
        for camera in cameras
    )
    stereo_files = {}
    pyvale_files = {}
    correlation_files = {}
    for label, camera in zip(labels[1:], metric_cameras[1:]):
        pair_tag = setup if setup == "symmetric" else f"{setup}_{label}"
        filename = f"stereo_data_{pair_tag}.csv"
        riley.save_stereo_pair(
            str(output),
            filename,
            metric_cameras[0],
            camera,
        )
        stereo_files[label] = filename
        pair = read_camera_csv(output / filename)
        camera_rows = [
            read_camera_csv(output / pair[key]) for key in ("cam0_file", "cam1_file")
        ]
        if any(row["coord_sys"] != "opencv" for row in camera_rows):
            raise ValueError(f"Riley did not export OpenCV cameras for {filename}")

        rotations = [
            Rotation.from_euler(
                "xyz",
                [
                    float(row[f"rot_{angle}_deg"])
                    for angle in ("gamma_x", "beta_y", "alpha_z")
                ],
                degrees=True,
            ).as_matrix()
            for row in camera_rows
        ]
        translation0, translation1 = [
            np.array([float(row[f"pos_{axis}_m"]) for axis in "xyz"])
            for row in camera_rows
        ]
        relative = rotations[1] @ rotations[0].T
        translation = (translation1 - relative @ translation0) * METRES_TO_MM
        intrinsics = []
        for row in camera_rows:
            intrinsics.append(
                calib.CamIntrinsics(
                    fx=float(row["fx_px"]),
                    fy=float(row["fy_px"]),
                    fs=0.0,
                    # Riley measures from the pixel edge, Pyvale from pixel zero's centre.
                    cx=float(row["cx_px"]) - 0.5,
                    cy=float(row["cy_px"]) - 0.5,
                    distortion=np.array(
                        [float(row[key]) for key in ("k1", "k2", "p1", "p2", "k3")]
                    ),
                )
            )
        native = calib.Calib(
            *intrinsics,
            translation,
            Rotation.from_matrix(relative).as_euler("xyz", degrees=True),
        )
        pyvale_name = f"pyvale_calibration_{pair_tag}.csv"
        calib.savetxt(native, output / pyvale_name)
        pyvale_files[label] = correlation_files[label] = pyvale_name

        if label in ("above", "below"):
            # Pyvale correlates the vertical pairs after rotating both images CCW.
            rotated = []
            for intr, row in zip(intrinsics, camera_rows):
                rotated.append(
                    replace(
                        intr,
                        fx=intr.fy,
                        fy=intr.fx,
                        cx=intr.cy,
                        cy=int(row["pixels_x"]) - 1 - intr.cx,
                    )
                )
            relative = ROTATE_CAMERA @ relative @ ROTATE_CAMERA.T
            correlation = calib.Calib(
                *rotated,
                ROTATE_CAMERA @ translation,
                Rotation.from_matrix(relative).as_euler("xyz", degrees=True),
            )
            pyvale_name = f"pyvale_calibration_{pair_tag}_ccw90.csv"
            calib.savetxt(correlation, output / pyvale_name)
            correlation_files[label] = pyvale_name
    return {
        "stereo_convention": "OpenCV",
        "metres_per_equivalent_pixel": METRES_PER_EQUIVALENT_PIXEL,
        "world_units_to_metres": world_units_to_metres,
        "stereo_files": stereo_files,
        "pyvale_calibration_files": pyvale_files,
        "pyvale_correlation_calibration_files": correlation_files,
    }


def render_pair(
    mesh: riley.Mesh,
    output: Path,
    cameras: tuple[riley.Camera, riley.Camera],
    labels: tuple[str, str],
    acquisition: dict,
    *,
    pixel_pitch: float,
    threads: int,
    setup: str,
) -> None:
    """Render an independent two-camera acquisition and save its calibration."""
    output.mkdir(parents=True, exist_ok=True)
    config = riley.RasterConfig(
        parallel=threads,
        save_strategy=riley.SaveStrategy.disk,
        output_name_format="cam{camera}_frame{frame}",
    )
    print(f"Rendering {output.parent.name}/{output.name}", flush=True)
    riley.raster(mesh, cameras, config, out_dir=str(output))
    metadata = {
        **acquisition,
        **save_calibrations(
            output, cameras, pixel_pitch=pixel_pitch, labels=labels, setup=setup
        ),
        "image_pattern": "cam{camera}_frame{frame}.tiff",
        "cameras": [
            {
                "index": index,
                "label": label,
                "pixels": camera.pixels_num,
                "position": camera.pos_world,
                "rotation_zyx_radians": camera.rot_world,
                "focal_length": camera.focal_length,
            }
            for index, (label, camera) in enumerate(zip(labels, cameras))
        ],
    }
    (output / "acquisition.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


def find_star_datasets() -> dict[str, Path]:
    datasets: dict[str, Path] = {}
    for meta_path in sorted(DATA_DIR.glob("fs3d_*/metadata.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        pattern = meta["pattern"]
        short_name = PATTERN_SHORT_NAMES.get(pattern, pattern)
        datasets[short_name] = meta_path.parent
    return datasets


def render_faceon_pairs(
    mesh: riley.Mesh,
    output: Path,
    cameras: tuple[riley.Camera, ...],
    acquisition: dict,
    pairs: tuple[str, ...],
    *,
    pixel_pitch: float,
    threads: int,
    dataset_metadata: dict | None = None,
) -> None:
    """Render each requested face-on stereo pairing."""
    for pair in pairs:
        partner = cameras[CAMERA_LABELS.index(pair)]
        pair_dir = output if len(pairs) == 1 else output / f"faceon_{pair}"
        render_pair(
            mesh,
            pair_dir,
            (cameras[0], partner),
            ("face_on", pair),
            acquisition,
            pixel_pitch=pixel_pitch,
            threads=threads,
            setup="face_on",
        )
        if dataset_metadata is not None:
            (pair_dir / "metadata.json").write_text(
                json.dumps(dataset_metadata, indent=2) + "\n",
                encoding="utf-8",
            )


def render_dataset(
    dataset: Path,
    output: Path,
    *,
    threads: int,
    pairs: tuple[str, ...] = FACEON_PAIRS,
) -> None:
    """Render both displacement frames and export four face-on stereo setups."""
    metadata = json.loads((dataset / "metadata.json").read_text(encoding="utf-8"))
    pixels = CAMERA_PIXELS
    pitch = metadata["pixel_pitch"]
    bounds = np.asarray(metadata["roi_bounds"], dtype=np.float64)
    coords = riley.load_csv(dataset / "coords.csv")
    connect = riley.load_csv(dataset / "connect.csv", dtype=np.int64)
    uvs = riley.load_csv(dataset / "uvs.csv")
    disp = tuple(riley.load_csv(dataset / f"field_disp_{axis}.csv") for axis in "xyz")

    # Dataset UVs cover the ROI, with padding extending outside [0, 1].
    # Affine rescaling preserves their reference metric and includes the padded mesh.
    uv_min = uvs.min(axis=0)
    uvs = (uvs - uv_min) / (uvs.max(axis=0) - uv_min)
    shader = create_disk_shader(uvs, pitch)
    radius = shader.params.radius
    convention = riley.ConnectConvention(
        riley.EElemType.QUAD9, riley.EConnectAxis.ROW, 0, riley.ENodeOrder.RILEY
    )
    mesh = riley.create_mesh(
        convention,
        riley.MeshType.quad9,
        coords,
        connect,
        riley.MeshShaderSet(mono=shader),
        disp=disp,
    )
    cameras = create_cameras(bounds, pixels)
    acquisition = {
        "dataset": dataset.name,
        "frames": {"0": "reference", "1": "deformed"},
        "stereo_angle_degrees": STEREO_ANGLE_DEGREES,
        "speckle": {
            "pattern": "disk",
            "face_on_diameter_pixels": SPECKLE_DIAMETER_PIXELS,
            "radius_object_units": radius,
            "coverage": SPECKLE_COVERAGE,
            "radius_jitter_object_units": radius * SPECKLE_RADIUS_JITTER_FRACTION,
            "seed": SPECKLE_SEED,
            "foreground": SPECKLE_FOREGROUND,
            "background": SPECKLE_BACKGROUND,
        },
        "psf": {
            "type": "gaussian",
            "sigma_pixels": PSF_SIGMA_PIXELS,
            "support_radius_pixels": PSF_SUPPORT_RADIUS_PIXELS,
        },
        "sub_samples_per_axis": SUB_SAMPLE,
    }
    render_faceon_pairs(
        mesh,
        output,
        cameras,
        acquisition,
        pairs,
        pixel_pitch=pitch,
        threads=threads,
        dataset_metadata=metadata,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="*", metavar="CASE", help="star case names")
    parser.add_argument("--threads", type=int, default=THREADS)
    parser.add_argument("--pair", action="append", choices=FACEON_PAIRS)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")

    datasets = find_star_datasets()
    tags = args.tags or CASE_TAGS or tuple(datasets)
    if not tags:
        parser.error(f"no finite-star datasets found in {DATA_DIR}")
    missing = sorted(set(tags) - datasets.keys())
    if missing:
        parser.error(f"unknown dataset tags: {', '.join(missing)}")
    for tag in dict.fromkeys(tags):
        render_dataset(
            datasets[tag],
            STAR_OUTPUT_DIR / f"{tag}_faceon",
            threads=args.threads,
            pairs=tuple(dict.fromkeys(args.pair or FACEON_PAIRS)),
        )


if __name__ == "__main__":
    main()
