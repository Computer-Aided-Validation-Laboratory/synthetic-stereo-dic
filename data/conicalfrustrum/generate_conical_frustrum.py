# --------------------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# --------------------------------------------------------------------------------------

"""Generate a curved Quad9 conical frustum and developed material UVs."""

import argparse
import json
from math import cos, pi, radians, sin
from pathlib import Path
from shutil import copyfile

import numpy as np
from numpy.typing import NDArray

# User-configurable constants. Geometric dimensions are in equivalent pixels.
DATA_DIR = Path(__file__).resolve().parent
ROI_PIXELS = (4000, 500)
# Mesh units per equivalent pixel. Riley calibration export assigns 0.1 mm to it.
PIXEL_PITCH = 1.0
LENGTH_PIXELS = 4000.0
LARGE_RADIUS_PIXELS = 500.0
SMALL_RADIUS_PIXELS = 10.0
AXIAL_ELEMENTS = 200
CIRCUMFERENTIAL_ELEMENTS = 256
SEAM_AZIMUTH_DEGREES = 180.0  # Measured from +Y towards +Z.
UV_BORDER = 0.01  # Fraction of the common UV span reserved around curved patches.
NODE_TOLERANCE_PIXELS = 1e-8

# Riley corners, edge midpoints and centre, in natural coordinates.
QUAD9_NODES = np.array(
    [
        [-1, -1],
        [1, -1],
        [1, 1],
        [-1, 1],
        [0, -1],
        [1, 0],
        [0, 1],
        [-1, 0],
        [0, 0],
    ]
)
QUAD9_EDGES = np.array([[0, 1, 4], [1, 2, 5], [2, 3, 6], [3, 0, 7]])
IntArray = NDArray[np.int64]


def quad9_basis(
    points: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return Quad9 values and derivatives with shape (samples, 9)."""
    xi, eta = points.T
    a, b = QUAD9_NODES.T

    def basis(
        coord: NDArray[np.float64], node: IntArray
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        coord = coord[:, None]
        value = np.where(node == 0, 1 - coord**2, coord * (coord + node) / 2)
        derivative = np.where(node == 0, -2 * coord, coord + node / 2)
        return value, derivative

    x, dx = basis(xi, a)
    y, dy = basis(eta, b)
    return x * y, dx * y, x * dy


def develop(
    radius: NDArray[np.float64], angle: NDArray[np.float64], slope: float
) -> NDArray[np.float64]:
    """Map conical coordinates to an isometric annular sector in object units."""
    sine = slope / np.hypot(1, slope)
    slant_radius = radius / sine
    developed_angle = angle * sine
    return slant_radius[..., None] * np.stack(
        (np.cos(developed_angle), np.sin(developed_angle)), axis=-1
    )


def validate_edges(
    coords: NDArray[np.float64],
    connect: IntArray,
    length: float,
    circumferential: int,
    tolerance: float,
) -> None:
    """Check the native mesh has shared quadratic edges except at both open rims."""
    edges = connect[:, QUAD9_EDGES].reshape(-1, 3)
    corners = np.sort(edges[:, :2], axis=1)
    unique, inverse, counts = np.unique(
        corners,
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    min_mid = np.full(len(unique), len(coords), dtype=np.int64)
    max_mid = np.full(len(unique), -1, dtype=np.int64)
    np.minimum.at(min_mid, inverse, edges[:, 2])
    np.maximum.at(max_mid, inverse, edges[:, 2])
    rim_x = coords[unique[counts == 1], 0]
    on_large_rim = np.all(np.abs(rim_x) <= tolerance, axis=1)
    on_small_rim = np.all(np.abs(rim_x - length) <= tolerance, axis=1)
    if (
        np.any(counts > 2)
        or np.any(min_mid != max_mid)
        or np.count_nonzero(on_large_rim) != circumferential
        or np.count_nonzero(on_small_rim) != circumferential
        or not np.all(on_large_rim | on_small_rim)
    ):
        raise ValueError(
            "Native Quad9 mesh has nonconforming edges or unexpected boundaries"
        )


def generate_mesh(
    output: Path,
    length: float,
    large: float,
    small: float,
    seam: float,
    axial: int,
    circumferential: int,
    tolerance: float,
) -> tuple[NDArray[np.float64], IntArray, float]:
    """Build and export a conformal, outward-oriented mesh of the exact CAD cone."""
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("conical_frustum")
        occ = gmsh.model.occ
        start = occ.addPoint(0, large * cos(seam), large * sin(seam))
        stop = occ.addPoint(length, small * cos(seam), small * sin(seam))
        generator = occ.addLine(start, stop)
        for _ in range(4):
            swept = occ.revolve([(1, generator)], 0, 0, 0, 1, 0, 0, pi / 2)
            generator = swept[0][1]
        occ.removeAllDuplicates()
        occ.synchronize()

        surfaces = gmsh.model.getEntities(2)
        if len(surfaces) != 4:
            raise ValueError(
                f"Expected four conical CAD sectors, found {len(surfaces)}"
            )
        mesh = gmsh.model.mesh
        for _, curve in gmsh.model.getEntities(1):
            curve_type = gmsh.model.getType(1, curve)
            if curve_type not in ("Circle", "Line"):
                raise ValueError(f"Unexpected CAD boundary type {curve_type}")
            elements = circumferential // 4 if curve_type == "Circle" else axial
            mesh.setTransfiniteCurve(curve, elements + 1)
        for _, surface in surfaces:
            mesh.setTransfiniteSurface(surface)
            mesh.setRecombine(2, surface)
        gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 0)
        gmsh.option.setNumber("Mesh.SecondOrderLinear", 0)
        mesh.generate(2)
        mesh.setOrder(2)

        types, element_tags, element_nodes = mesh.getElements(2)
        if types.tolist() != [10] or len(element_tags[0]) != axial * circumferential:
            raise ValueError(
                "Expected only complete Quad9 cells at the requested counts"
            )
        _, dimension, order, count, natural, _ = mesh.getElementProperties(10)
        if (dimension, order, count) != (2, 2, 9):
            raise ValueError("Unexpected Gmsh Quad9 element properties")
        natural = natural.reshape(9, 2)
        matches = np.all(QUAD9_NODES[:, None] == natural, axis=-1)
        if not np.all(matches.sum(axis=1) == 1):
            raise ValueError("Cannot translate the Gmsh nodes to Riley Quad9 order")
        permutation = np.argmax(matches, axis=1)

        node_tags, xyz, _ = mesh.getNodes()
        sort = np.argsort(node_tags)
        sorted_tags = node_tags[sort]
        coords = xyz.reshape(-1, 3)[sort]
        radial = np.linalg.norm(coords[:, 1:], axis=1)
        expected = large - (large - small) * coords[:, 0] / length
        correction = np.abs(radial - expected)
        max_correction = float(correction.max())
        if np.any(radial <= 0) or np.any(
            (coords[:, 0] < -tolerance) | (coords[:, 0] > length + tolerance)
        ):
            raise ValueError("Gmsh generated nodes outside the usable frustum")
        for index in np.flatnonzero(correction > tolerance):
            coords[index, 1:] *= expected[index] / radial[index]
            tag = int(sorted_tags[index])
            _, parameters, _, _ = mesh.getNode(tag)
            mesh.setNode(tag, coords[index], parameters)

        nodes = element_nodes[0].reshape(-1, 9)[:, permutation]
        connect = np.searchsorted(sorted_tags, nodes)
        if not np.array_equal(sorted_tags[connect], nodes):
            raise ValueError("Quad9 connectivity contains an unknown Gmsh node tag")
        if len(coords) != 2 * circumferential * (2 * axial + 1):
            raise ValueError("Unexpected node count in the conformal conical mesh")

        points = coords[connect]
        _, dxi, deta = quad9_basis(np.array([[0.0, 0.0]]))
        normal = np.cross(dxi @ points, deta @ points)[:, 0]
        outward = np.einsum("ij,ij->i", normal[:, 1:], points[:, 8, 1:]) > 0
        if not np.all(outward):
            mesh.reverseElements(element_tags[0][~outward])
            # Mirror the natural xi axis, updating corners, midsides and centre.
            connect[~outward] = connect[~outward][:, [1, 0, 3, 2, 4, 7, 6, 5, 8]]

        grid = np.linspace(-1, 1, 5)
        qx, qy = np.meshgrid(grid, grid)
        basis, dxi, deta = quad9_basis(np.column_stack((qx.ravel(), qy.ravel())))
        points = coords[connect]
        normals = np.cross(dxi @ points, deta @ points)
        positions = basis @ points
        if np.any(np.sum(normals[..., 1:] * positions[..., 1:], axis=-1) <= 0):
            raise ValueError(
                "Found an inward, folded or degenerate Quad9 surface Jacobian"
            )
        validate_edges(coords, connect, length, circumferential, tolerance)
        gmsh.write(str(output / "mesh.msh"))
    finally:
        gmsh.finalize()
    return coords, connect, max_correction


def split_uv_seam(
    coords: NDArray[np.float64],
    connect: IntArray,
    seam: float,
    slope: float,
    axial: int,
) -> tuple[
    NDArray[np.float64], IntArray, NDArray[np.float64], NDArray[np.float64], float
]:
    """Duplicate the rear seam and normalize developed UVs with one common scale."""
    azimuth = np.arctan2(coords[:, 2], coords[:, 1])
    shifted = azimuth - (seam - pi)
    angle = np.arctan2(np.sin(shifted), np.cos(shifted))
    is_seam = np.isclose(np.abs(angle), pi, atol=1e-9, rtol=0)
    seam_nodes = np.flatnonzero(is_seam)
    if len(seam_nodes) != 2 * axial + 1:
        raise ValueError(f"Unexpected number of rear seam nodes: {len(seam_nodes)}")
    angle[seam_nodes] = pi
    negative_side = angle[connect[:, 8]] < 0
    replace_node = negative_side[:, None] & is_seam[connect]
    duplicates = np.arange(len(coords), len(coords) + len(seam_nodes))
    export_connect = connect.copy()
    export_connect[replace_node] = duplicates[
        np.searchsorted(seam_nodes, connect[replace_node])
    ]
    export_coords = np.vstack((coords, coords[seam_nodes]))
    export_angle = np.r_[angle, np.full(len(seam_nodes), -pi)]
    if np.any(np.ptp(export_angle[export_connect], axis=1) > pi / 2 + 1e-9):
        raise ValueError("A Quad9 element crosses the developed UV branch cut")
    uv_lengths = develop(
        np.linalg.norm(export_coords[:, 1:], axis=1), export_angle, slope
    )
    span = float(np.max(np.ptp(uv_lengths, axis=0)))
    origin = uv_lengths.min(axis=0) - UV_BORDER * span
    scale = span * (1 + 2 * UV_BORDER)
    return export_coords, export_connect, (uv_lengths - origin) / scale, origin, scale


def generate(axial: int, circumferential: int) -> Path:
    """Write the static benchmark input and return its directory."""
    if axial < 1 or circumferential < 4 or circumferential % 4:
        raise ValueError(
            "Require positive axial counts and circumferential counts divisible by 4"
        )
    settings = np.array(
        [
            LENGTH_PIXELS,
            LARGE_RADIUS_PIXELS,
            SMALL_RADIUS_PIXELS,
            PIXEL_PITCH,
            SEAM_AZIMUTH_DEGREES,
            UV_BORDER,
            NODE_TOLERANCE_PIXELS,
        ]
    )
    if not np.all(np.isfinite(settings)) or min(settings[:4]) <= 0:
        raise ValueError("Require finite settings and positive geometry and pitch")
    if LARGE_RADIUS_PIXELS <= SMALL_RADIUS_PIXELS or min(settings[-2:]) <= 0:
        raise ValueError(
            "Require a taper towards the small end and positive UV border and tolerance"
        )
    length, large, small = settings[:3] * PIXEL_PITCH
    seam = radians(SEAM_AZIMUTH_DEGREES)
    slope = (large - small) / length
    tolerance = NODE_TOLERANCE_PIXELS * PIXEL_PITCH
    tag = (
        f"cf3d_r{LARGE_RADIUS_PIXELS:g}-{SMALL_RADIUS_PIXELS:g}"
        f"_l{LENGTH_PIXELS:g}_e{axial}x{circumferential}"
    )
    output = DATA_DIR / tag
    metadata_path = output / "metadata.json"
    metadata = {
        "tag": tag,
        "geometry": {"length": length, "large_radius": large, "small_radius": small},
        "pixel_pitch": PIXEL_PITCH,
        "roi_pixels": ROI_PIXELS,
        "mesh": {
            "element_type": "Quad9",
            "axial_elements": axial,
            "circumferential_elements": circumferential,
            "node_tolerance_pixels": NODE_TOLERANCE_PIXELS,
        },
        "uv": {"seam_azimuth_degrees": SEAM_AZIMUTH_DEGREES, "border": UV_BORDER},
        "frames": ["reference"],
    }
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text(encoding="utf-8"))
        settings_now = json.loads(json.dumps(metadata))
        for key, expected in settings_now.items():
            recorded = previous[key]
            if isinstance(expected, dict):
                recorded = {name: recorded[name] for name in expected}
            if recorded != expected:
                raise ValueError(f"{tag} already exists with different {key} settings")

    output.mkdir(parents=True, exist_ok=True)
    coords, connect, nodal_error = generate_mesh(
        output, length, large, small, seam, axial, circumferential, tolerance
    )
    coords, connect, uvs, origin, scale = split_uv_seam(
        coords, connect, seam, slope, axial
    )
    np.savetxt(output / "coords.csv", coords, delimiter=",", fmt="%.17g")
    np.savetxt(output / "connectivity.csv", connect, delimiter=",", fmt="%d")
    copyfile(output / "connectivity.csv", output / "connect.csv")
    np.savetxt(output / "uvs.csv", uvs, delimiter=",", fmt="%.17g")
    zero_frame = np.zeros((len(coords), 1))
    for axis in "xyz":
        np.savetxt(
            output / f"field_disp_{axis}.csv", zero_frame, delimiter=",", fmt="%.1f"
        )
    metadata["uv"].update({"origin": origin.tolist(), "object_units_per_uv": scale})
    metadata["mesh"].update(
        {
            "riley_nodes": len(coords),
            "duplicated_seam_nodes": 2 * axial + 1,
            "max_preprojection_node_error_pixels": nodal_error / PIXEL_PITCH,
        }
    )
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"{output}: {len(connect):,} Quad9 elements, {len(coords):,} Riley nodes")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--axial-elements", type=int, default=AXIAL_ELEMENTS)
    parser.add_argument(
        "--circumferential-elements", type=int, default=CIRCUMFERENTIAL_ELEMENTS
    )
    args = parser.parse_args()
    generate(args.axial_elements, args.circumferential_elements)


if __name__ == "__main__":
    main()
