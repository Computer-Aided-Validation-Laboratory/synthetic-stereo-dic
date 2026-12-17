from __future__ import annotations

from pathlib import Path

import netCDF4
import numpy as np
import riley


def read_global_vars(
    exodus_path: Path,
    var_names: tuple[str, ...],
) -> dict[str, np.ndarray]:
    with netCDF4.Dataset(exodus_path, mode="r") as dataset:
        names_raw = np.ma.filled(dataset.variables["name_glo_var"][:], b"")
        glo_names = [
            row.tobytes().decode("utf-8", errors="replace").strip("\x00 ")
            for row in names_raw
        ]
        glo_vals = np.asarray(
            dataset.variables["vals_glo_var"][:], dtype=np.float64
        )

    name_to_idx = {name: idx for idx, name in enumerate(glo_names)}
    out: dict[str, np.ndarray] = {}
    for name in var_names:
        if name not in name_to_idx:
            raise KeyError(
                f"Global variable '{name}' not found in {exodus_path.name}."
            )
        out[name] = np.ascontiguousarray(glo_vals[:, name_to_idx[name]])
    return out


def export_downsampled_surface(
    exodus_path: Path,
    out_path: Path,
    downsample_factor: int = 10,
) -> None:
    disp_keys = ("displacement_x", "displacement_y", "displacement_z")
    sim: riley.ExodusSim = riley.load_exodus(
        exodus_path,
        connect_keys=("connect1",),
        disp_keys=disp_keys,
        nodal_keys=None,
    )
    assert sim.disp is not None
    assert sim.time is not None

    glo_vars = read_global_vars(exodus_path, ("load", "extension"))
    block = sim.elem_blocks["connect1"]

    total_frames = sim.time.shape[0]
    target_frames = (total_frames - 1) // downsample_factor + 1
    frame_idxs = riley.frames_evenly_spaced_idxs(total_frames, target_frames)

    disp_x = np.ascontiguousarray(sim.disp[0][:, frame_idxs])
    disp_y = np.ascontiguousarray(sim.disp[1][:, frame_idxs])
    disp_z = np.ascontiguousarray(sim.disp[2][:, frame_idxs])
    time_ds = np.ascontiguousarray(sim.time[frame_idxs])
    load_ds = np.ascontiguousarray(glo_vars["load"][frame_idxs])
    ext_ds = np.ascontiguousarray(glo_vars["extension"][frame_idxs])

    np.savez_compressed(
        out_path,
        coords=sim.coords,
        connect=block.connect,
        elem_type=np.array(block.elem_type.value),
        disp_x=disp_x,
        disp_y=disp_y,
        disp_z=disp_z,
        time=time_ds,
        load=load_ds,
        extension=ext_ds,
        frame_idxs=frame_idxs.astype(np.int64),
    )

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Saved:        {out_path}")
    print(f"File size:    {size_mb:.2f} MB")
    print(f"Frames:       {total_frames} -> {frame_idxs.size}")
    print(f"Frame range:  [{frame_idxs[0]}, {frame_idxs[-1]}]")
    print(f"coords:       {sim.coords.shape} ({sim.coords.dtype})")
    print(
        f"connect:      {block.connect.shape} ({block.connect.dtype}, "
        f"{block.elem_type.value})"
    )
    print(f"disp_x/y/z:   {disp_x.shape} ({disp_x.dtype})")
    print(
        f"time:         {time_ds.shape}, "
        f"[{time_ds[0]:.4g}, {time_ds[-1]:.4g}]"
    )
    print(
        f"load:         {load_ds.shape}, "
        f"[{load_ds.min():.4g}, {load_ds.max():.4g}]"
    )
    print(
        f"extension:    {ext_ds.shape}, "
        f"[{ext_ds.min():.4g}, {ext_ds.max():.4g}]"
    )


def main() -> None:
    data_dir = Path(__file__).resolve().parent
    exodus_path = data_dir / "O1_synthetic_surf.e"
    out_path = data_dir / "O1_synthetic_surf_ds10.npz"
    export_downsampled_surface(exodus_path, out_path, downsample_factor=10)


if __name__ == "__main__":
    main()
