from __future__ import annotations

from pathlib import Path

import numpy as np
import riley


def print_header(title: str) -> None:
    line = "=" * 72
    print(f"\n{line}")
    print(title)
    print(line)


def summarise_exodus(exodus_path: Path) -> None:
    disp_keys = ("displacement_x", "displacement_y", "displacement_z")
    sim: riley.ExodusSim = riley.load_exodus(
        exodus_path,
        connect_keys=("connect1",),
        disp_keys=disp_keys,
        nodal_keys="all",
    )

    node_count = sim.coords.shape[0]
    time_count = 0 if sim.time is None else sim.time.shape[0]

    print_header(f"Exodus Summary: {exodus_path.name}")
    print(f"Path:             {exodus_path}")
    print(f"Node count:       {node_count}")
    print(f"Coords shape:     {sim.coords.shape} ({sim.coords.dtype})")
    print(f"Frame count:      {time_count}")
    print(f"Element blocks:   {len(sim.elem_blocks)}")
    print(f"Nodal variables:  {len(sim.nodal_vars)}")

    print_header("Coordinate Bounds (Reference Configuration)")
    coord_min = sim.coords.min(axis=0)
    coord_max = sim.coords.max(axis=0)
    coord_span = coord_max - coord_min
    axes = ("X", "Y", "Z")
    for idx, axis in enumerate(axes):
        print(
            f"  {axis}: min={coord_min[idx]: .6g}, "
            f"max={coord_max[idx]: .6g}, "
            f"span={coord_span[idx]: .6g}"
        )

    print_header("Time Steps / Frames")
    if sim.time is None or time_count == 0:
        print("  No time_whole array present.")
    else:
        print(f"  Count:  {time_count}")
        print(f"  Start:  {sim.time[0]:.6g}")
        print(f"  End:    {sim.time[-1]:.6g}")
        if time_count > 1:
            dt = np.diff(sim.time)
            is_uniform = bool(np.allclose(dt, dt[0]))
            print(
                f"  dt:     min={dt.min():.6g}, "
                f"max={dt.max():.6g}, "
                f"median={np.median(dt):.6g} "
                f"(uniform={is_uniform})"
            )
        preview_head = ", ".join(f"{val:.4g}" for val in sim.time[:5])
        preview_tail = ", ".join(f"{val:.4g}" for val in sim.time[-5:])
        print(f"  First 5: [{preview_head}]")
        print(f"  Last  5: [{preview_tail}]")

    print_header("Element Blocks & Connectivity")
    for block_name, block in sim.elem_blocks.items():
        connect = block.connect
        elem_count, nodes_per_elem = connect.shape
        min_idx = int(connect.min())
        max_idx = int(connect.max())
        unique_nodes = int(np.unique(connect).size)
        unreferenced = node_count - unique_nodes

        print(f"  Block '{block_name}':")
        print(f"    Element type:       {block.elem_type}")
        print(f"    Element count:      {elem_count}")
        print(f"    Nodes per element:  {nodes_per_elem}")
        print(
            f"    Connectivity shape: {connect.shape} ({connect.dtype})"
        )
        print(f"    Lowest node index:  {min_idx}")
        print(f"    Highest node index: {max_idx}")
        print(f"    Unique nodes used:  {unique_nodes}")
        print(f"    Unreferenced nodes: {unreferenced}")

    print_header("Displacements")
    if sim.disp is None:
        print("  No displacement fields loaded.")
    else:
        for name, field in zip(disp_keys, sim.disp, strict=True):
            final_min = float(field[:, -1].min())
            final_max = float(field[:, -1].max())
            print(
                f"  {name:16s} shape={field.shape} "
                f"all=[{field.min(): .4g}, {field.max(): .4g}] "
                f"last=[{final_min: .4g}, {final_max: .4g}]"
            )
        disp_mag = np.sqrt(
            sim.disp[0] ** 2 + sim.disp[1] ** 2 + sim.disp[2] ** 2
        )
        print(
            f"  {'|disp|':16s} shape={disp_mag.shape} "
            f"max_all={disp_mag.max(): .4g} "
            f"max_last={disp_mag[:, -1].max(): .4g}"
        )

    print_header("Nodal Variables")
    for name, field in sim.nodal_vars.items():
        final_min = float(field[:, -1].min())
        final_max = float(field[:, -1].max())
        print(f"  {name}")
        print(
            f"    shape={field.shape}, dtype={field.dtype}, "
            f"all=[{field.min(): .4g}, {field.max(): .4g}], "
            f"last=[{final_min: .4g}, {final_max: .4g}]"
        )


def main() -> None:
    exodus_path = Path(__file__).resolve().parent / "O1_synthetic_surf.e"
    summarise_exodus(exodus_path)


if __name__ == "__main__":
    main()
