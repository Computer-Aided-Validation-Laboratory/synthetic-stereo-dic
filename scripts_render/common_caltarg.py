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
from render_star_faceon import (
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
    maker_tag,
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
    """Generate stratified Latin hypercube poses spanning all 4 FOV edges."""
    orientation = (
        Rotation.from_euler("ZYX", [camera.rot_world for camera in cameras])
        .mean()
        .as_matrix()
    )
    reference = corners @ orientation.T + centre
    dir_x = orientation[:, 0]
    dir_y = orientation[:, 1]

    def visible(points: NDArray[np.float64]) -> NDArray[np.bool_]:
        edge_x = points[1] - points[0]
        edge_y = points[3] - points[0]
        normal = np.cross(edge_x, edge_y)
        valid = np.ones(points.shape[1], dtype=bool)
        for camera in cameras:
            pixels = np.asarray(camera.pixels_num)
            extent = np.abs(project(camera, points) - pixels / 2.0)
            facing = np.sum(normal * (camera.pos_world - points[0]), axis=-1)
            valid &= np.all(
                extent <= pixels * np.asarray(FOV_FRACTION) / 2.0,
                axis=(0, 2),
            )
            valid &= facing > 0.0
        return valid

    def find_bounds(
        pts: NDArray[np.float64],
        direction: NDArray[np.float64],
        max_dist: float = 0.6,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        bounds: list[NDArray[np.float64]] = []
        for sign in (-1.0, 1.0):
            inside = np.zeros(count)
            outside = np.full(count, sign * max_dist)
            for _ in range(28):
                trial = 0.5 * (inside + outside)
                fits = visible(pts + trial[None, :, None] * direction)
                inside = np.where(fits, trial, inside)
                outside = np.where(fits, outside, trial)
            bounds.append(inside)
        return bounds[0], bounds[1]

    if not bool(visible(reference[:, None])[0]):
        raise ValueError(
            "The reference plate exceeds the stereo FOV. "
            "Reduce TARGET_PITCH_MM."
        )

    x_lim = tuple(val / 1000.0 for val in TRANSLATION_LIMITS_MM[0])
    y_lim = tuple(val / 1000.0 for val in TRANSLATION_LIMITS_MM[1])
    z_lim_mm = TRANSLATION_LIMITS_MM[2]

    for factor in 0.9 ** np.arange(20):
        z_lim = tuple(val * factor / 1000.0 for val in z_lim_mm)
        rot_limits = tuple(
            tuple(val * factor for val in axis_lim)
            for axis_lim in ROTATION_LIMITS_DEG
        )
        local_disp = riley.caltarget_motion_from_limits(
            corners,
            count,
            limits=riley.CalTargetMotionLimits(
                translation=(x_lim, y_lim, z_lim),
                rotation_deg=rot_limits,
            ),
            sampling=riley.ECalTargetMotionSampling.HYPERCUBE,
            include_reference_frame=True,
            seed=POSE_SEED,
        )
        local = np.stack(local_disp, axis=-1)
        sampled_x = local[..., 0].mean(axis=0)
        sampled_y = local[..., 1].mean(axis=0)
        local[..., 0] -= sampled_x
        local[..., 1] -= sampled_y
        world_disp = local @ orientation.T
        world_disp[:, 0] = 0.0
        points = reference[:, None] + world_disp
        if not np.all(visible(points)):
            continue

        y_lo, y_hi = find_bounds(points, dir_y)
        frac_y = (sampled_y - y_lim[0]) / (y_lim[1] - y_lim[0])
        travel_y = y_lo + frac_y * (y_hi - y_lo)
        travel_y[0] = 0.0
        points_y = points + travel_y[None, :, None] * dir_y

        x_lo, x_hi = find_bounds(points_y, dir_x)
        frac_x = (sampled_x - x_lim[0]) / (x_lim[1] - x_lim[0])
        travel_x = x_lo + frac_x * (x_hi - x_lo)
        travel_x[0] = 0.0

        world_disp += travel_y[None, :, None] * dir_y
        world_disp += travel_x[None, :, None] * dir_x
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
    sources_by_tag: dict[str, Path],
) -> dict[str, list[Path]]:
    """Group camera pairs by their complete reconstructed renderer config."""
    groups: dict[str, list[Path]] = {}
    for source in sources_by_tag.values():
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
    config_tag = "symm" if symmetric else "faceon"
    case_root = ROOT / "out" / prefix
    if prefix == "star":
        suffix = f"_{config_tag}"
        available = {
            folder.name.removesuffix(suffix): folder
            for folder in sorted(case_root.glob(f"*{suffix}"))
            if (folder / "acquisition.json").is_file()
        }
    else:
        src = case_root / config_tag
        available = (
            {"cone": src} if (src / "acquisition.json").is_file() else {}
        )
    tags = args.tags or defaults or tuple(available)
    if not tags or any(tag not in available for tag in tags):
        parser.error(
            f"no matching {prefix} ({config_tag}) benchmark renders found"
        )
    selected_sources = {tag: available[tag] for tag in dict.fromkeys(tags)}
    groups = group_camera_setups(selected_sources)
    setups = []
    for digest, sources in groups.items():
        case_tag = config_tag if len(groups) == 1 else f"{config_tag}_{digest[:8]}"
        setups.append((case_tag, sources))
    targets = load_targets(tuple(args.target) if args.target else TARGET_IDS)
    for target in targets:
        plate = generate(target, args.pitch_mm, case_tag=prefix)
        texture = rasterize(target, args.pitch_mm, args.oversampling)
        m_tag = maker_tag(target)
        for case_tag, sources in setups:
            output = case_root / f"caltarg_{m_tag}_{case_tag}"
            existing = output / "calibration_target.json"
            if (
                existing.is_file()
                and json.loads(existing.read_text())["target"] != target["id"]
            ):
                output = output.with_name(f"{output.name}_{target['id']}")
            render(sources, output, plate, texture, args.threads, args.poses)
