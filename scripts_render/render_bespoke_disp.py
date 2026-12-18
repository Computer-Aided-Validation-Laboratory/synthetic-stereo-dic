# -----------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# -----------------------------------------------------------------------------

"""Render face-on ground-truth displacement fields for the bespoke specimen."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import riley
from render_bespoke_speckle import (
    INPUT_NPZ,
    ROOT,
    THREADS,
    build_faceon_camera,
    load_bespoke_npz,
)

OUTPUT_DIR = ROOT / "out" / "bespoke" / "disp"
DISP_AXES = ("x", "y", "z")
CSV_BACKGROUND_VALUE = 0.0
TIFF_BACKGROUND_VALUE = 0.0


def render_displacements(
    npz_path: Path,
    out_dir: Path,
    threads: int,
) -> None:
    coords, connect, disp = load_bespoke_npz(npz_path)
    base_cam, _, _ = build_faceon_camera(coords, disp, with_psf=False)
    out_dir.mkdir(parents=True, exist_ok=True)

    convention = riley.ConnectConvention(
        elem_type=riley.EElemType.QUAD4,
        elem_axis=riley.EConnectAxis.ROW,
        index_base=1,
        node_order=riley.ENodeOrder.EXODUS,
    )

    # 1. Render raw float64 ground-truth displacement fields to CSV.
    disp_stack = np.ascontiguousarray(np.stack(disp, axis=2), dtype=np.float64)
    csv_shader = riley.NodalShader(
        field=disp_stack,
        bits=-1,
        scaling_type=riley.ScaleStrategy.none,
    )
    csv_mesh = riley.create_mesh(
        convention=convention,
        mesh_type=riley.MeshType.quad4,
        coords=coords,
        connect=connect,
        shaders=riley.MeshShaderSet(multifield=csv_shader),
        disp=disp,
    )
    csv_cam = replace(
        base_cam,
        render_format=riley.RenderFormat.multifield,
        render_channels=3,
        background_value=CSV_BACKGROUND_VALUE,
        output_files=(
            riley.ImageSaveOpts(
                format=riley.ImageFormat.csv,
                file_bits=None,
                scaling=riley.ScaleStrategy.none,
            ),
        ),
    )
    csv_config = riley.RasterConfig(
        parallel=threads,
        save_strategy=riley.SaveStrategy.disk,
        output_name_format="cam{camera}_frame{frame}_field{field}",
    )

    frame_count = disp[0].shape[1]
    print(
        f"Rendering bespoke displacement CSVs ({frame_count} frames, "
        f"3 fields, {threads} threads)...",
        flush=True,
    )
    t0 = perf_counter()
    riley.raster([csv_mesh], [csv_cam], csv_config, out_dir=str(out_dir))
    t_csv = perf_counter() - t0
    print(f"  CSV pass done in {t_csv:.2f} s", flush=True)

    # 2. Render each displacement component independently scaled over all
    #    frames to 8-bit TIFFs for visualisation.
    tiff_cam = replace(
        base_cam,
        render_format=riley.RenderFormat.mono,
        background_value=TIFF_BACKGROUND_VALUE,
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
    for axis, field in zip(DISP_AXES, disp, strict=True):
        tiff_shader = riley.NodalShader(
            field=field,
            bits=8,
            scaling_type=riley.ScaleStrategy.auto,
            scale_over=riley.ScaleOver.over_frames,
        )
        tiff_mesh = riley.create_mesh(
            convention=convention,
            mesh_type=riley.MeshType.quad4,
            coords=coords,
            connect=connect,
            shaders=riley.MeshShaderSet(mono=tiff_shader),
            disp=disp,
        )
        tiff_config = riley.RasterConfig(
            parallel=threads,
            save_strategy=riley.SaveStrategy.disk,
            output_name_format=f"cam{{camera}}_frame{{frame}}_disp_{axis}",
        )
        t_start = perf_counter()
        riley.raster(
            [tiff_mesh], [tiff_cam], tiff_config, out_dir=str(out_dir)
        )
        dt = perf_counter() - t_start
        print(
            f"  TIFF pass disp_{axis} done in {dt:.2f} s "
            f"(range=[{field.min():.4g}, {field.max():.4g}] m)",
            flush=True,
        )

    riley.save_camera(
        str(out_dir),
        "cam0_opencv.csv",
        0,
        replace(base_cam, coord_sys=riley.CameraCoordSys.opencv),
    )
    meta = {
        "source_npz": str(npz_path.relative_to(ROOT)),
        "node_count": int(coords.shape[0]),
        "element_count": int(connect.shape[0]),
        "frame_count": int(frame_count),
        "csv_fields": {"field0": "disp_x", "field1": "disp_y", "field2": "disp_z"},
        "disp_ranges_m": {
            axis: [float(field.min()), float(field.max())]
            for axis, field in zip(DISP_AXES, disp, strict=True)
        },
        "psf": "none",
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(f"All displacement outputs saved -> {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=THREADS)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    render_displacements(INPUT_NPZ, OUTPUT_DIR, threads=args.threads)


if __name__ == "__main__":
    main()
