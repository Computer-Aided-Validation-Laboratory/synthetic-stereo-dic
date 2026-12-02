# --------------------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# --------------------------------------------------------------------------------------

"""Generate structured Quad9 finite-star datasets for Riley."""

import argparse
import json
import re
from itertools import pairwise
from pathlib import Path
from shutil import copyfile

import numpy as np
from numpy.typing import NDArray

DATA_DIR = Path(__file__).resolve().parent
ROI_PIXELS = (4000, 500)
# Mesh units per equivalent pixel. Riley calibration export assigns 0.1 mm to it.
PIXEL_PITCH = 1.0
PADDING_PIXELS = (20.0, 20.0)  # Per side, in X and Y.
WAVELENGTH_PIXELS = (10.0, 300.0)
ELEMENTS_PER_OSCILLATION = (16, 16)  # Independently in X and Y.
MAX_ELEMENT_SIZE_PIXELS = 25.0
# Each pattern specifies (X, Y, Z) amplitudes in pixels and phases in degrees.
PATTERNS = {
    "in_plane": ((0.0, 0.5, 0.0), (0.0, 0.0, 0.0)),
    "out_of_plane": ((0.0, 0.0, 0.5), (0.0, 0.0, 0.0)),
    "combined_in_phase": ((0.0, 0.5, 0.5), (0.0, 0.0, 0.0)),
    "combined_antiphase": ((0.0, 0.5, 0.5), (0.0, 0.0, 180.0)),
    "combined_quadrature": ((0.0, 0.5, 0.5), (0.0, 0.0, 90.0)),
}
SELECTED_PATTERNS = tuple(PATTERNS)


def format_tag_value(value: float) -> str:
    """Encode a number with filename-safe decimal and minus signs."""
    return (
        str(value)
        .removesuffix(".0")
        .replace(".", "p")
        .replace("-", "m")
        .replace("+", "")
    )


def format_tag(
    name: str,
    wavelengths: tuple[float, float],
    elements_per_oscillation: tuple[float, float],
    amplitudes: tuple[float, float, float],
) -> str:
    """Name the pattern, wavelength range, mesh density and active amplitudes."""
    wavelengths_tag = "-".join(map(format_tag_value, wavelengths))
    elements_tag = "x".join(map(format_tag_value, elements_per_oscillation))
    amplitudes_tag = "".join(
        f"{axis}{format_tag_value(amplitude)}"
        for axis, amplitude in zip("xyz", amplitudes)
        if amplitude != 0
    )
    return (
        f"fs3d_{name.removeprefix('combined_')}_w{wavelengths_tag}"
        f"_e{elements_tag}_a{amplitudes_tag or '0'}"
    )


def grade_axis(
    breaks: tuple[float, ...],
    max_size: float,
    wavelength_min: float,
    wavelength_slope: float,
    phase_gradient_factor: float,
) -> NDArray[np.float64]:
    """Build vertex positions with mandatory breaks at the ROI edges.

    Within the chirp segment, the X phase gradient in cycles per unit is
    max(|y - yc|) * wavelength_slope / wavelength**2. Its maximum on
    each interval is at the left edge. The outer segments have zero X
    gradient. For Y the supplied size already accounts for the maximum
    gradient over the full X span.
    """
    vertices = [breaks[0]]
    for segment, (left, right) in enumerate(pairwise(breaks)):
        if left == right:
            continue
        while left < right:
            limit = max_size
            if segment == 1 and phase_gradient_factor > 0.0:
                wavelength = wavelength_min + wavelength_slope * (left - breaks[1])
                limit = min(limit, wavelength**2 / phase_gradient_factor)

            remaining = right - left
            if remaining <= limit:
                vertices.append(right)
                break
            # Split a short final remainder into two well-sized elements.
            if remaining <= 2 * limit:
                vertices.extend((left + remaining / 2, right))
                break
            next_left = left + limit
            if next_left <= left:
                raise ValueError("Element size is below coordinate precision")
            vertices.append(next_left)
            left = next_left

    return np.asarray(vertices)


def insert_midpoints(vertices: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the alternating corner and midside coordinates of one axis."""
    nodes = np.empty(2 * vertices.size - 1)
    nodes[::2] = vertices
    nodes[1::2] = vertices[:-1] + np.diff(vertices) / 2
    if np.any(np.diff(nodes) <= 0):
        raise ValueError("Quad9 nodes must be distinct at coordinate precision")
    return nodes


def generate(refinement: int) -> None:
    """Generate all selected patterns using one common reference mesh."""
    if refinement < 1:
        raise ValueError("Refinement must be a positive integer")
    if any(name not in PATTERNS for name in SELECTED_PATTERNS):
        raise ValueError("SELECTED_PATTERNS contains an unknown pattern")
    settings = (
        *ROI_PIXELS,
        PIXEL_PITCH,
        *ELEMENTS_PER_OSCILLATION,
        MAX_ELEMENT_SIZE_PIXELS,
        *WAVELENGTH_PIXELS,
    )
    if not np.all(np.isfinite(settings)) or min(settings) <= 0:
        raise ValueError(
            "ROI, pitch, refinement settings and wavelengths must be positive"
        )
    if not np.all(np.isfinite(PADDING_PIXELS)) or min(PADDING_PIXELS) < 0:
        raise ValueError("Padding must be finite and non-negative")
    if WAVELENGTH_PIXELS[1] < WAVELENGTH_PIXELS[0]:
        raise ValueError("Wavelength limits must be in ascending order")
    for name in SELECTED_PATTERNS:
        amplitudes, phases = PATTERNS[name]
        if not re.fullmatch(r"[a-z0-9]+(?:_[a-z0-9]+)*", name):
            raise ValueError(
                f"Use lowercase letters, digits and underscores in {name!r}"
            )
        if len(amplitudes) != 3 or len(phases) != 3:
            raise ValueError(f"{name} requires three amplitudes and three phases")
        if not np.all(np.isfinite((*amplitudes, *phases))):
            raise ValueError(f"{name} has non-finite amplitudes or phases")

    width, height = (pixels * PIXEL_PITCH for pixels in ROI_PIXELS)
    pad_x, pad_y = (pixels * PIXEL_PITCH for pixels in PADDING_PIXELS)
    wavelength_min, wavelength_max = (
        pixels * PIXEL_PITCH for pixels in WAVELENGTH_PIXELS
    )
    slope = (wavelength_max - wavelength_min) / width
    max_size = MAX_ELEMENT_SIZE_PIXELS * PIXEL_PITCH / refinement
    per_cycle_x, per_cycle_y = (
        count * refinement for count in ELEMENTS_PER_OSCILLATION
    )
    x_vertices = grade_axis(
        (-width / 2 - pad_x, -width / 2, width / 2, width / 2 + pad_x),
        max_size,
        wavelength_min,
        slope,
        per_cycle_x * (height / 2 + pad_y) * slope,
    )
    y_vertices = grade_axis(
        (-height / 2 - pad_y, -height / 2, height / 2, height / 2 + pad_y),
        min(max_size, wavelength_min / per_cycle_y),
        wavelength_min,
        0.0,
        0.0,
    )
    nx, ny = x_vertices.size - 1, y_vertices.size - 1
    x_nodes = insert_midpoints(x_vertices)
    y_nodes = insert_midpoints(y_vertices)
    columns = x_nodes.size
    xx, yy = np.meshgrid(x_nodes, y_nodes)
    coords = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
    uvs = np.column_stack((coords[:, 0] / width + 0.5, coords[:, 1] / height + 0.5))

    # Riley's CCW corners, CCW edge midpoints, then centre. X varies fastest.
    bases = 2 * np.arange(ny)[:, None] * columns + 2 * np.arange(nx)
    offsets = [
        0,
        2,
        2 * columns + 2,
        2 * columns,
        1,
        columns + 2,
        2 * columns + 1,
        columns,
        columns + 1,
    ]
    connect = bases.reshape(-1, 1) + offsets

    fraction = np.clip((coords[:, 0] + width / 2) / width, 0.0, 1.0)
    wavelength = wavelength_min + (wavelength_max - wavelength_min) * fraction
    phase = 2 * np.pi * coords[:, 1] / wavelength
    frames = np.zeros((coords.shape[0], 2))
    metadata = {
        "roi_bounds": [[-width / 2, width / 2], [-height / 2, height / 2]],
        "roi_pixels": ROI_PIXELS,
        "padding_pixels_per_side": PADDING_PIXELS,
        "pixel_pitch": PIXEL_PITCH,
        "wavelength_pixels": WAVELENGTH_PIXELS,
        "mesh": {
            "element_type": "Quad9",
            "elements": [nx, ny],
            "elements_per_oscillation": [per_cycle_x, per_cycle_y],
            "max_element_size_pixels": max_size / PIXEL_PITCH,
            "refinement": refinement,
        },
    }

    for name in SELECTED_PATTERNS:
        amplitudes, phases = PATTERNS[name]
        tag = format_tag(
            name, WAVELENGTH_PIXELS, (per_cycle_x, per_cycle_y), amplitudes
        )
        output = DATA_DIR / tag
        metadata_path = output / "metadata.json"
        pattern_metadata = dict(
            metadata,
            tag=tag,
            pattern=name,
            amplitudes_pixels=amplitudes,
            phases_degrees=phases,
        )
        metadata_text = json.dumps(pattern_metadata, indent=2) + "\n"
        if metadata_path.exists():
            previous = json.loads(metadata_path.read_text(encoding="utf-8"))
            if previous != json.loads(metadata_text):
                raise ValueError(f"{tag} already exists with different metadata")
        output.mkdir(parents=True, exist_ok=True)
        np.savetxt(output / "coords.csv", coords, delimiter=",", fmt="%.17g")
        np.savetxt(output / "uvs.csv", uvs, delimiter=",", fmt="%.17g")
        np.savetxt(output / "connectivity.csv", connect, delimiter=",", fmt="%d")
        copyfile(output / "connectivity.csv", output / "connect.csv")
        for axis, amplitude, phase_degrees in zip("xyz", amplitudes, phases):
            if amplitude == 0.0:
                frames[:, 1] = 0.0
            else:
                frames[:, 1] = (
                    amplitude * PIXEL_PITCH * np.cos(phase + np.deg2rad(phase_degrees))
                )
            np.savetxt(
                output / f"field_disp_{axis}.csv", frames, delimiter=",", fmt="%.17g"
            )

        metadata_path.write_text(metadata_text, encoding="utf-8")
        print(f"{output}: {nx} × {ny} Quad9 elements", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refinement",
        type=int,
        default=1,
        help="multiply elements per oscillation in both axes and divide maximum size",
    )
    generate(parser.parse_args().refinement)


if __name__ == "__main__":
    main()
