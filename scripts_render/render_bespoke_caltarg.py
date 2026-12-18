# -----------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# -----------------------------------------------------------------------------

"""Render calibration target poses for the bespoke O1 stereo setup."""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import riley
from common_caltarg import project
from numpy.typing import NDArray
from render_bespoke_speckle import (
    INPUT_NPZ,
    ROOT,
    THREADS,
    build_stereo_cameras,
    load_bespoke_npz,
)
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(ROOT))
from data.calplate.generate_cal_target_quad4 import generate
from targets_cal.cal_target_setup import TARGET_IDS, load_targets, maker_tag
from targets_cal.generate_cal_target_textures import rasterize

CASE_TAG = "bespoke"
SETUP_TAG = "faceon"
TARGET_PITCH_MM = 8.0
TARGET_IMAGE_HEIGHT_PX = 1250
TEXTURE_OVERSAMPLING = 2
POSE_COUNT = 100
POSE_SEED = 42
FOV_FRACTION = (1.0, 1.0)
TRANSLATION_LIMITS_MM = ((-60.0, 60.0), (-60.0, 60.0), (-40.0, 40.0))
ROTATION_LIMITS_DEG = ((-15.0, 15.0), (-15.0, 15.0), (-5.0, 5.0))
MAX_TRAVEL_SEARCH_M = 0.25


def sample_bespoke_poses(
    corners: NDArray[np.float64],
    cameras: tuple[riley.Camera, riley.Camera],
    centre: NDArray[np.float64],
    count: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Sample Latin hypercube poses spanning the full 2D shared stereo FOV."""
    orientation = (
        Rotation.from_euler("ZYX", [cam.rot_world for cam in cameras])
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
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        bounds: list[NDArray[np.float64]] = []
        for sign in (-1.0, 1.0):
            inside = np.zeros(count)
            outside = np.full(count, sign * MAX_TRAVEL_SEARCH_M)
            for _ in range(28):
                trial = 0.5 * (inside + outside)
                fits = visible(pts + trial[None, :, None] * direction)
                inside = np.where(fits, trial, inside)
                outside = np.where(fits, outside, trial)
            bounds.append(inside)
        return bounds[0], bounds[1]

    if not bool(visible(reference[:, None])[0]):
        raise ValueError(
            "Reference plate exceeds stereo FOV. Reduce TARGET_PITCH_MM."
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

    raise RuntimeError("Could not fit calibration poses inside both cameras.")


def render_bespoke_caltarg(
    npz_path: Path,
    pitch_mm: float,
    oversampling: int,
    poses: int,
    threads: int,
    target_ids: tuple[str, ...],
) -> None:
    coords, _, disp = load_bespoke_npz(npz_path)
    cam0, cam1, roi_cent = build_stereo_cameras(coords, disp)
    cameras = (cam0, cam1)
    centre = np.asarray(roi_cent, dtype=np.float64)

    for target in load_targets(target_ids):
        plate = generate(target, pitch_mm, case_tag=CASE_TAG)
        texture_path = rasterize(
            target,
            pitch_mm,
            oversampling,
            image_height_px=TARGET_IMAGE_HEIGHT_PX,
        )
        m_tag = maker_tag(target)
        out_dir = ROOT / "out" / CASE_TAG / f"caltarg_{m_tag}_{SETUP_TAG}"
        out_dir.mkdir(parents=True, exist_ok=True)

        corners = riley.load_csv(plate / "coords.csv")
        reference, movements, scale = sample_bespoke_poses(
            corners, cameras, centre, poses
        )
        texture = riley.load_texture_mono_u8(texture_path)
        mesh = riley.create_mesh(
            riley.ConnectConvention(
                riley.EElemType.QUAD4,
                riley.EConnectAxis.ROW,
                0,
                riley.ENodeOrder.RILEY,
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
            disp=tuple(
                np.ascontiguousarray(movements[..., idx]) for idx in range(3)
            ),
        )

        config = riley.RasterConfig(
            parallel=threads,
            save_strategy=riley.SaveStrategy.disk,
            output_name_format="cam{camera}_frame{frame:03}",
        )
        print(
            f"Rendering bespoke calibration target ({poses} poses, "
            f"pitch={pitch_mm:g} mm, scale={scale:.3f}, "
            f"{threads} threads)...",
            flush=True,
        )
        t0 = perf_counter()
        riley.raster(mesh, cameras, config, out_dir=str(out_dir))
        elapsed = perf_counter() - t0

        for axis, name in enumerate("xyz"):
            np.savetxt(
                out_dir / f"field_disp_{name}_m.csv",
                movements[..., axis],
                delimiter=",",
                fmt="%.17g",
            )
        np.savetxt(
            out_dir / "reference_corners_m.csv",
            reference,
            delimiter=",",
            fmt="%.17g",
        )
        riley.save_stereo_pair(
            str(out_dir),
            "stereo_data_opengl.csv",
            cam0,
            cam1,
        )
        riley.save_stereo_pair(
            str(out_dir),
            "stereo_data_opencv.csv",
            replace(cam0, coord_sys=riley.CameraCoordSys.opencv),
            replace(cam1, coord_sys=riley.CameraCoordSys.opencv),
        )

        infos = json.loads((plate / "metadata.json").read_text())
        infos.update(
            {
                "case_tag": CASE_TAG,
                "setup_tag": SETUP_TAG,
                "plate_dir": str(plate.relative_to(ROOT)),
                "texture": str(texture_path.relative_to(ROOT)),
                "requested_translation_limits_mm": TRANSLATION_LIMITS_MM,
                "requested_rotation_limits_deg": ROTATION_LIMITS_DEG,
                "pose_limits_scale": scale,
                "pose_sampling": "hypercube_per_pose_2d_stereo_bounds",
                "reference_frame": 0,
                "pose_count": poses,
                "pose_seed": POSE_SEED,
                "fov_fraction": FOV_FRACTION,
            }
        )
        (out_dir / "calibration_target.json").write_text(
            json.dumps(infos, indent=2) + "\n"
        )
        print(f"Done in {elapsed:.2f} s -> {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", action="append")
    parser.add_argument("--pitch-mm", type=float, default=TARGET_PITCH_MM)
    parser.add_argument(
        "--oversampling", type=int, default=TEXTURE_OVERSAMPLING
    )
    parser.add_argument("--poses", type=int, default=POSE_COUNT)
    parser.add_argument("--threads", type=int, default=THREADS)
    args = parser.parse_args()
    if min(args.oversampling, args.poses, args.threads) < 1:
        parser.error("oversampling, poses and threads must be positive")
    targets = tuple(args.target) if args.target else TARGET_IDS
    render_bespoke_caltarg(
        INPUT_NPZ,
        pitch_mm=args.pitch_mm,
        oversampling=args.oversampling,
        poses=args.poses,
        threads=args.threads,
        target_ids=targets,
    )


if __name__ == "__main__":
    main()
