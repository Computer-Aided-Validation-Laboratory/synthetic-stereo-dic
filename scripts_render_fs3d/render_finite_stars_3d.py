"""Render finite-star datasets with five Riley cameras and four stereo pairs."""

import argparse
import json
from dataclasses import replace
from math import cos, radians, sin, tan
from pathlib import Path
from time import perf_counter

import numpy as np
import riley
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "finitestar"
OUTPUT_DIR = ROOT / "out"
CASE_TAGS: tuple[str, ...] = ()  # Empty selects all generated finite-star datasets.

STEREO_ANGLE_DEGREES = 20.0
SENSOR_PITCH = (5e-6, 5e-6)
FOCAL_LENGTH = 0.05
OFF_AXIS_MARGIN_PIXELS = 2.0

SPECKLE_DIAMETER_PIXELS = 3.0  # Nominal diameter in the face-on reference image.
SPECKLE_COVERAGE = 0.5
SPECKLE_SEED = 42
SPECKLE_RADIUS_JITTER_FRACTION = 0.15
PSF_SIGMA_PIXELS = 0.5
PSF_SUPPORT_RADIUS_PIXELS = 4.0*PSF_SIGMA_PIXELS
SUB_SAMPLE = 8
THREADS = 8

CAMERA_LABELS = ("face_on", "left", "right", "above", "below")
STEREO_FILE_PATTERN = "stereo_data_face_on_{label}.csv"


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
    face_position = riley.pos_frame_coords(
        corners,
        pixels,
        SENSOR_PITCH,
        FOCAL_LENGTH,
        (0.0, 0.0, 0.0),
        fov_scale=1.0,
        target=target,
    )
    face = riley.Camera(
        pixels_num=pixels,
        pixels_size=SENSOR_PITCH,
        focal_length=FOCAL_LENGTH,
        pos_world=face_position,
        rot_world=(0.0, 0.0, 0.0),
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


def render_dataset(dataset: Path, output: Path, *, threads: int) -> None:
    """Render both displacement frames and export four face-on stereo setups."""
    metadata = json.loads((dataset / "metadata.json").read_text(encoding="utf-8"))
    pixels = tuple(metadata["roi_pixels"])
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
    radius = 0.5 * SPECKLE_DIAMETER_PIXELS * pitch
    shader = riley.SpeckleShader(
        uvs=uvs,
        output_gain=255.0,
        params=riley.Disk2DParams(
            radius=radius,
            coverage=SPECKLE_COVERAGE,
            jitter=radius * SPECKLE_RADIUS_JITTER_FRACTION,
            seed=SPECKLE_SEED,
        ),
    )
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
    config = riley.RasterConfig(
        parallel=threads,
        save_strategy=riley.SaveStrategy.disk,
        output_name_format="cam{camera}_frame{frame}",
    )
    output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    print(f"Rendering {dataset.name}", flush=True)
    riley.raster(mesh, cameras, config, out_dir=str(output))

    for label, camera in zip(CAMERA_LABELS[1:], cameras[1:]):
        # Riley uses the stereo_data suffix to name each pair's camera files.
        riley.save_stereo_pair(
            str(output), STEREO_FILE_PATTERN.format(label=label), cameras[0], camera
        )
    acquisition = {
        "dataset": dataset.name,
        "image_pattern": "cam{camera}_frame{frame}.tiff",
        "frames": {"0": "reference", "1": "deformed"},
        "stereo_angle_degrees": STEREO_ANGLE_DEGREES,
        "stereo_convention": "Riley OpenGL",
        "stereo_files": {
            label: STEREO_FILE_PATTERN.format(label=label)
            for label in CAMERA_LABELS[1:]
        },
        "speckle": {
            "pattern": "disk",
            "face_on_diameter_pixels": SPECKLE_DIAMETER_PIXELS,
            "radius_object_units": radius,
            "coverage": SPECKLE_COVERAGE,
            "radius_jitter_object_units": radius * SPECKLE_RADIUS_JITTER_FRACTION,
            "seed": SPECKLE_SEED,
        },
        "psf": {
            "type": "gaussian",
            "sigma_pixels": PSF_SIGMA_PIXELS,
            "support_radius_pixels": PSF_SUPPORT_RADIUS_PIXELS,
        },
        "sub_samples_per_axis": SUB_SAMPLE,
        "cameras": [
            {
                "index": index,
                "label": label,
                "pixels": camera.pixels_num,
                "position": camera.pos_world,
                "rotation_zyx_radians": camera.rot_world,
                "focal_length": camera.focal_length,
            }
            for index, (label, camera) in enumerate(zip(CAMERA_LABELS, cameras))
        ],
    }
    (output / "acquisition.json").write_text(
        json.dumps(acquisition, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved {output} in {perf_counter() - start:.1f} s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="*", metavar="CASE", help="dataset folder tags")
    parser.add_argument("--threads", type=int, default=THREADS)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")

    datasets = {
        path.parent.name: path.parent
        for path in sorted(DATA_DIR.glob("fs3d_*/metadata.json"))
    }
    tags = args.tags or CASE_TAGS or tuple(datasets)
    if not tags:
        parser.error(f"no finite-star datasets found in {DATA_DIR}")
    missing = sorted(set(tags) - datasets.keys())
    if missing:
        parser.error(f"unknown dataset tags: {', '.join(missing)}")
    for tag in dict.fromkeys(tags):
        render_dataset(datasets[tag], OUTPUT_DIR / tag, threads=args.threads)


if __name__ == "__main__":
    main()
