# --------------------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# --------------------------------------------------------------------------------------

"""Render benchmark-matched calibration dot sequences in both cameras."""

import argparse
import hashlib
import json
import os
import re
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import riley
from numpy.typing import NDArray
from render_faceon_finite_stars_3d import (
    create_render_camera,
    read_camera_csv,
)
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.calplate.generate_cal_target_quad4 import generate
from targets_cal.cal_target_setup import (
    FACEON_PAIRS,
    FOV_FRACTION,
    POSE_COUNT,
    POSE_SEED,
    ROOT,
    ROTATION_LIMITS_DEG,
    TARGET_IDS,
    TARGET_PITCH_MM,
    TEXTURE_OVERSAMPLING,
    THREADS,
    TRANSLATION_LIMITS_MM,
    load_targets,
)
from targets_cal.generate_cal_target_textures import rasterize


def load_cameras(source: Path) -> tuple[tuple[riley.Camera, ...], NDArray[np.float64]]:
    """Recover renderer poses in metres and reuse the exact benchmark optics."""
    metadata = json.loads((source / "acquisition.json").read_text())
    (stereo_name,) = metadata["stereo_files"].values()
    stereo = read_camera_csv(source / stereo_name)
    centre = tuple(float(stereo[f"roi_cent_{axis}_m"]) for axis in "xyz")
    world_scale = metadata["world_units_to_metres"]
    cameras = []
    for index, entry in enumerate(metadata["cameras"]):
        saved = read_camera_csv(source / stereo[f"cam{index}_file"])
        if saved["distortion_model"].lower() not in ("none", "0"):
            raise ValueError("The stereo visibility check requires undistorted cameras")
        camera = create_render_camera(
            tuple(entry["pixels"]),
            tuple(axis * world_scale for axis in entry["position"]),
            tuple(entry["rotation_zyx_radians"]),
            centre,
        )
        psf = metadata.get("psf", {})
        if psf.get("type", "gaussian") != "gaussian":
            raise ValueError("Expected the benchmark Gaussian PSF")
        cameras.append(
            replace(
                camera,
                pixels_size=(
                    float(saved["pixel_size_x_m"]),
                    float(saved["pixel_size_y_m"]),
                ),
                focal_length=entry["focal_length"],
                sub_sample=int(saved["sub_sample"]),
                background_value=float(saved["background_value"]),
                psf_sigma_x=psf.get("sigma_pixels", camera.psf_sigma_x),
                psf_sigma_y=psf.get("sigma_pixels", camera.psf_sigma_y),
                psf_support_rad=psf.get(
                    "support_radius_pixels", camera.psf_support_rad
                ),
            )
        )
    if len(cameras) != 2:
        raise ValueError(f"Expected an independent stereo pair in {source}")
    return tuple(cameras), np.asarray(centre)


def project(camera: riley.Camera, world: NDArray[np.float64]) -> NDArray[np.float64]:
    """Project world points in the benchmark's undistorted camera coordinates."""
    basis = Rotation.from_euler("ZYX", camera.rot_world).as_matrix()
    local = (world - camera.pos_world) @ basis
    depth = -local[..., 2, None]
    if np.any(depth <= 0):
        return np.full(local.shape[:-1] + (2,), np.inf)
    scale = camera.focal_length / np.asarray(camera.pixels_size)
    return local[..., :2] / depth * scale * [1, -1] + np.asarray(camera.pixels_num) / 2


def sample_poses(
    corners: NDArray[np.float64],
    cameras: tuple[riley.Camera, ...],
    centre: NDArray[np.float64],
    count: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Generate stratified poses spanning the shared stereo field of view."""
    orientation = (
        Rotation.from_euler("ZYX", [camera.rot_world for camera in cameras])
        .mean()
        .as_matrix()
    )
    reference = corners @ orientation.T + centre
    for camera in cameras:
        pixels = np.asarray(camera.pixels_num)
        if np.any(
            np.abs(project(camera, reference) - pixels / 2)
            > pixels * np.asarray(FOV_FRACTION) / 2
        ):
            raise ValueError(
                "The reference plate exceeds the stereo FOV. Reduce TARGET_PITCH_MM."
            )
    direction = orientation[:, 0]
    left_limit, right_limit = np.asarray(TRANSLATION_LIMITS_MM[0]) / 1000

    def visible(points):
        edge_x = points[1] - points[0]
        edge_y = points[3] - points[0]
        normal = np.cross(edge_x, edge_y)
        valid = np.ones(points.shape[1], dtype=bool)
        for camera in cameras:
            pixels = np.asarray(camera.pixels_num)
            extent = np.abs(project(camera, points) - pixels / 2)
            facing = np.sum(normal * (camera.pos_world - points[0]), axis=-1)
            valid &= np.all(
                extent <= pixels * np.asarray(FOV_FRACTION) / 2, axis=(0, 2)
            )
            valid &= facing > 0
        return valid

    # Keep each pose's tilt and depth while finding its horizontal travel in both
    # cameras. Only contract the other five motion ranges when needed.
    for factor in 0.85 ** np.arange(20):
        local_disp = riley.caltarget_motion_from_limits(
            corners,
            count,
            limits=riley.CalTargetMotionLimits(
                translation=((left_limit, right_limit),)
                + tuple(
                    tuple(value * factor / 1000 for value in limits)
                    for limits in TRANSLATION_LIMITS_MM[1:]
                ),
                rotation_deg=tuple(
                    tuple(value * factor for value in limits)
                    for limits in ROTATION_LIMITS_DEG
                ),
            ),
            sampling=riley.ECalTargetMotionSampling.HYPERCUBE,
            include_reference_frame=True,
            seed=POSE_SEED,
        )
        local = np.stack(local_disp, axis=-1)
        # The plate is centred on its local origin, so mean nodal motion
        # gives the rigid translation independently of the sampled rotations.
        sampled_x = local[..., 0].mean(axis=0)
        local[..., 0] -= sampled_x
        world_disp = local @ orientation.T
        world_disp[:, 0] = 0
        points = reference[:, None] + world_disp
        if not np.all(visible(points)):
            continue

        bounds = []
        for limit in (left_limit, right_limit):
            inside = np.zeros(count)
            outside = np.full(count, limit)
            for _ in range(24):
                trial = (inside + outside) / 2
                fits = visible(points + trial[None, :, None] * direction)
                inside = np.where(fits, trial, inside)
                outside = np.where(fits, outside, trial)
            bounds.append(inside)

        left, right = bounds
        fraction = (sampled_x - left_limit) / (right_limit - left_limit)
        if count >= 3:
            # Reserve edge visits for each camera where the pose count allows.
            edge_cameras = cameras if count >= 5 else cameras[:1]
            used = {0}
            for camera in edge_cameras:
                for bound, side in ((left, 0), (right, 1)):
                    projected = project(
                        camera, points + bound[None, :, None] * direction
                    )
                    x = projected[..., 0]
                    margin = (
                        x.min(axis=0)
                        if side == 0
                        else camera.pixels_num[0] - x.max(axis=0)
                    )
                    best = next(
                        index for index in np.argsort(margin) if index not in used
                    )
                    fraction[best] = side
                    used.add(best)
        travel = left + fraction * (right - left)
        travel[0] = 0
        world_disp += travel[None, :, None] * direction
        return reference, world_disp, float(factor)
    raise RuntimeError("Could not fit the calibration poses in both cameras")


def render(
    sources: list[Path],
    output: Path,
    plate: Path,
    texture_path: Path,
    threads: int,
    count: int,
) -> None:
    source = sources[0]
    cameras, centre = load_cameras(source)
    corners = riley.load_csv(plate / "coords.csv")
    reference, movements, scale = sample_poses(corners, cameras, centre, count)
    texture = riley.load_texture_mono_u8(texture_path)
    mesh = riley.create_mesh(
        riley.ConnectConvention(
            riley.EElemType.QUAD4, riley.EConnectAxis.ROW, 0, riley.ENodeOrder.RILEY
        ),
        riley.MeshType.quad4,
        reference,
        riley.load_csv(plate / "connect.csv", dtype=np.int64),
        riley.MeshShaderSet(
            mono=riley.TextureShader(
                uvs=riley.load_csv(plate / "uvs.csv"),
                texture=texture,
            )
        ),
        disp=tuple(np.ascontiguousarray(movements[..., index]) for index in range(3)),
    )
    output.mkdir(parents=True, exist_ok=True)
    print(
        f"Rendering {source.parent.name}/{source.name}: {count} calibration poses",
        flush=True,
    )
    config = riley.RasterConfig(
        parallel=threads,
        save_strategy=riley.SaveStrategy.disk,
        output_name_format="cam{camera}_frame{frame:03}",
    )
    riley.raster(mesh, cameras, config, out_dir=str(output))
    for image in output.glob("cam[01]_frame*.tiff"):
        frame = image.stem.split("_frame", 1)[1]
        if frame.isdigit() and int(frame) >= count:
            image.unlink()
    for axis, name in enumerate("xyz"):
        np.savetxt(
            output / f"field_disp_{name}_m.csv",
            movements[..., axis],
            delimiter=",",
            fmt="%.17g",
        )
    np.savetxt(
        output / "reference_corners_m.csv", reference, delimiter=",", fmt="%.17g"
    )
    infos = json.loads((plate / "metadata.json").read_text())
    infos.update(
        {
            "camera_acquisition": os.path.relpath(source / "acquisition.json", output),
            "matching_camera_acquisitions": [
                os.path.relpath(item / "acquisition.json", output) for item in sources
            ],
            "texture": str(texture_path.relative_to(ROOT)),
            "requested_translation_limits_mm": TRANSLATION_LIMITS_MM,
            "requested_rotation_limits_deg": ROTATION_LIMITS_DEG,
            "pose_sampling": "hypercube_with_stereo_horizontal_bounds",
            "reference_frame": 0,
            "pose_count": count,
            "pose_seed": POSE_SEED,
            "non_horizontal_pose_limits_scale": scale,
            "fov_fraction": FOV_FRACTION,
        }
    )
    (output / "calibration_target.json").write_text(json.dumps(infos, indent=2) + "\n")


def group_camera_setups(
    available: dict[str, Path], layout: str
) -> dict[str, list[Path]]:
    """Group camera pairs by their complete reconstructed renderer configuration."""
    groups: dict[str, list[Path]] = {}
    for folder in available.values():
        source = folder / layout
        cameras, _ = load_cameras(source)
        configuration = json.dumps(
            [asdict(camera) for camera in cameras], sort_keys=True
        )
        digest = hashlib.sha256(configuration.encode()).hexdigest()
        groups.setdefault(digest, []).append(source)
    return groups


def run_cases(
    description: str, prefix: str, *, symmetric: bool, defaults: tuple[str, ...]
) -> None:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("tags", nargs="*", metavar="CASE")
    parser.add_argument("--target", action="append")
    parser.add_argument("--pitch-mm", type=float, default=TARGET_PITCH_MM)
    parser.add_argument("--oversampling", type=int, default=TEXTURE_OVERSAMPLING)
    parser.add_argument("--poses", type=int, default=POSE_COUNT)
    parser.add_argument("--threads", type=int, default=THREADS)
    args = parser.parse_args()
    if min(args.oversampling, args.poses, args.threads) < 1:
        parser.error("oversampling, poses and threads must be positive")
    layouts = (
        ("render_symmetric",)
        if symmetric
        else tuple(f"render_faceon_{p}" for p in FACEON_PAIRS)
    )
    available = {
        folder.name: folder
        for folder in sorted((ROOT / "out").glob(f"{prefix}_*"))
        if all((folder / layout / "acquisition.json").is_file() for layout in layouts)
    }
    tags = args.tags or defaults or tuple(available)
    if not tags or any(tag not in available for tag in tags):
        parser.error(f"no matching {prefix} benchmark renders for the requested cases")
    selected = set(tags)
    setups = []
    for layout in layouts:
        groups = group_camera_setups(available, layout)
        for digest, sources in groups.items():
            if any(source.parent.name in selected for source in sources):
                case_tag = layout.removeprefix("render_")
                if len(groups) > 1:
                    case_tag = f"{case_tag}_{digest[:12]}"
                setups.append((case_tag, sources))
    targets = load_targets(tuple(args.target) if args.target else TARGET_IDS)
    for target in targets:
        plate = generate(target, args.pitch_mm)
        texture = rasterize(target, args.pitch_mm, args.oversampling)
        maker_tag = re.sub(r"[^a-z0-9]+", "_", target["maker"].lower()).strip("_")
        for case_tag, sources in setups:
            output = (
                ROOT / "out" / f"{prefix}_render_calibration_{maker_tag}_{case_tag}"
            )
            existing = output / "calibration_target.json"
            if (
                existing.is_file()
                and json.loads(existing.read_text())["target"] != target["id"]
            ):
                output = output.with_name(f"{output.name}_{target['id']}")
            render(sources, output, plate, texture, args.threads, args.poses)
