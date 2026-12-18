# -----------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# -----------------------------------------------------------------------------

"""Render face-on stereo speckle images for the bespoke O1 specimen."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import riley
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
INPUT_NPZ = ROOT / "data" / "fe_bespoke" / "O1_synthetic_surf_ds10.npz"
OUTPUT_DIR = ROOT / "out" / "bespoke" / "speckle"

# 5 MPx camera and 50 mm lens parameters from Riley DIC UQ demo.
PIXELS_NUM = (2464, 2056)
PIXELS_SIZE = (3.45e-6, 3.45e-6)
FOCAL_LENGTH = 50.0e-3
STEREO_ANGLE_DEGREES = 20.0
FOV_SCALE = 1.0

# Procedural disk speckle and PSF settings.
SPECKLE_DIAMETER_PIXELS = 4.0
SPECKLE_COVERAGE = 0.6
SPECKLE_SEED = 42
SPECKLE_RADIUS_JITTER_FRACTION = 0.0
SPECKLE_FOREGROUND = 0.1
SPECKLE_BACKGROUND = 0.9
BACKGROUND_VALUE = 128.0
PSF_SIGMA_PIXELS = 0.5
PSF_SUPPORT_RADIUS_PIXELS = 4.0 * PSF_SIGMA_PIXELS
SUB_SAMPLE = 8
THREADS = 8


def load_bespoke_npz(
    npz_path: Path,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.int64],
    tuple[NDArray[np.float64], ...],
]:
    with np.load(npz_path) as data:
        coords = np.ascontiguousarray(data["coords"], dtype=np.float64)
        connect = np.ascontiguousarray(data["connect"], dtype=np.int64)
        disp = (
            np.ascontiguousarray(data["disp_x"], dtype=np.float64),
            np.ascontiguousarray(data["disp_y"], dtype=np.float64),
            np.ascontiguousarray(data["disp_z"], dtype=np.float64),
        )
    return coords, connect, disp


def compute_framing_extents(
    coords: NDArray[np.float64],
    disp: tuple[NDArray[np.float64], ...],
) -> tuple[NDArray[np.float64], tuple[float, float, float]]:
    deformed_last = coords + np.column_stack(
        (disp[0][:, -1], disp[1][:, -1], disp[2][:, -1])
    )
    extents = np.ascontiguousarray(np.vstack((coords, deformed_last)))
    roi_cent = riley.roi_cent_from_coords(extents)
    return extents, roi_cent


def build_faceon_camera(
    coords: NDArray[np.float64],
    disp: tuple[NDArray[np.float64], ...],
    *,
    with_psf: bool,
) -> tuple[riley.Camera, NDArray[np.float64], tuple[float, float, float]]:
    extents, roi_cent = compute_framing_extents(coords, disp)
    cam0_rot = (0.0, 0.0, 0.0)
    cam0_pos = riley.pos_frame_coords(
        extents,
        PIXELS_NUM,
        PIXELS_SIZE,
        FOCAL_LENGTH,
        cam0_rot,
        fov_scale=FOV_SCALE,
        target=roi_cent,
    )
    psf_kwargs: dict[str, object] = {}
    if with_psf:
        psf_kwargs = {
            "psf_type": riley.PsfType.gaussian,
            "psf_sigma_x": PSF_SIGMA_PIXELS,
            "psf_sigma_y": PSF_SIGMA_PIXELS,
            "psf_support_rad": PSF_SUPPORT_RADIUS_PIXELS,
        }
    cam0 = riley.Camera(
        pixels_num=PIXELS_NUM,
        pixels_size=PIXELS_SIZE,
        pos_world=cam0_pos,
        rot_world=cam0_rot,
        roi_cent_world=roi_cent,
        focal_length=FOCAL_LENGTH,
        sub_sample=SUB_SAMPLE,
        render_format=riley.RenderFormat.mono,
        background_value=BACKGROUND_VALUE,
        output_files=(
            riley.ImageSaveOpts(
                format=riley.ImageFormat.tiff,
                file_bits=8,
                scaling=riley.ScaleStrategy.fixed,
                scaling_min=0.0,
                scaling_max=255.0,
            ),
        ),
        **psf_kwargs,
    )
    return cam0, extents, roi_cent


def build_stereo_cameras(
    coords: NDArray[np.float64],
    disp: tuple[NDArray[np.float64], ...],
) -> tuple[riley.Camera, riley.Camera, tuple[float, float, float]]:
    cam0, extents, roi_cent = build_faceon_camera(coords, disp, with_psf=True)
    cam1_rot = (0.0, -float(np.deg2rad(STEREO_ANGLE_DEGREES)), 0.0)
    cam1_pos = riley.pos_frame_coords(
        extents,
        PIXELS_NUM,
        PIXELS_SIZE,
        FOCAL_LENGTH,
        cam1_rot,
        fov_scale=FOV_SCALE,
        target=roi_cent,
    )
    cam1 = replace(cam0, pos_world=cam1_pos, rot_world=cam1_rot)
    return cam0, cam1, roi_cent


def render_speckle(
    npz_path: Path,
    out_dir: Path,
    threads: int,
) -> None:
    coords, connect, disp = load_bespoke_npz(npz_path)
    cam0, cam1, roi_cent = build_stereo_cameras(coords, disp)

    px_res_m = riley.calc_pixel_resolution(cam0, roi_cent)
    speckle_radius_m = 0.5 * SPECKLE_DIAMETER_PIXELS * px_res_m
    uvs = np.ascontiguousarray(coords[:, :2], dtype=np.float64)

    shader = riley.SpeckleShader(
        uvs=uvs,
        output_gain=255.0,
        params=riley.Disk2DParams(
            radius=speckle_radius_m,
            coverage=SPECKLE_COVERAGE,
            jitter=speckle_radius_m * SPECKLE_RADIUS_JITTER_FRACTION,
            seed=SPECKLE_SEED,
            foreground=SPECKLE_FOREGROUND,
            background=SPECKLE_BACKGROUND,
        ),
    )

    convention = riley.ConnectConvention(
        elem_type=riley.EElemType.QUAD4,
        elem_axis=riley.EConnectAxis.ROW,
        index_base=1,
        node_order=riley.ENodeOrder.EXODUS,
    )
    mesh = riley.create_mesh(
        convention=convention,
        mesh_type=riley.MeshType.quad4,
        coords=coords,
        connect=connect,
        shaders=riley.MeshShaderSet(mono=shader),
        disp=disp,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    config = riley.RasterConfig(
        parallel=threads,
        save_strategy=riley.SaveStrategy.disk,
        output_name_format="cam{camera}_frame{frame}",
    )

    print(
        f"Rendering bespoke speckle ({disp[0].shape[1]} frames, "
        f"2 cameras, {threads} threads)...",
        flush=True,
    )
    print(
        f"  Face-on resolution: {px_res_m * 1e3:.4f} mm/px "
        f"(speckle diam = {2.0 * speckle_radius_m * 1e3:.4f} mm)",
        flush=True,
    )
    t0 = perf_counter()
    riley.raster([mesh], [cam0, cam1], config, out_dir=str(out_dir))
    elapsed = perf_counter() - t0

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
    with np.load(npz_path) as data:
        meta = {
            "source_npz": str(npz_path.relative_to(ROOT)),
            "node_count": int(coords.shape[0]),
            "element_count": int(connect.shape[0]),
            "element_type": str(data["elem_type"]),
            "frame_count": int(disp[0].shape[1]),
            "time_range": [
                float(data["time"][0]),
                float(data["time"][-1]),
            ],
            "load_range_n": [
                float(data["load"].min()),
                float(data["load"].max()),
            ],
            "extension_range_m": [
                float(data["extension"].min()),
                float(data["extension"].max()),
            ],
            "camera_pixels": list(PIXELS_NUM),
            "pixel_size_m": list(PIXELS_SIZE),
            "focal_length_m": FOCAL_LENGTH,
            "stereo_setup": "faceon_left",
            "stereo_angle_degrees": STEREO_ANGLE_DEGREES,
            "fov_scale": FOV_SCALE,
            "face_on_resolution_mm_per_px": px_res_m * 1e3,
            "speckle_diameter_px": SPECKLE_DIAMETER_PIXELS,
            "psf_sigma_px": PSF_SIGMA_PIXELS,
            "sub_sample": SUB_SAMPLE,
        }
    (out_dir / "metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Done in {elapsed:.2f} s -> {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=THREADS)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    render_speckle(INPUT_NPZ, OUTPUT_DIR, threads=args.threads)


if __name__ == "__main__":
    main()
