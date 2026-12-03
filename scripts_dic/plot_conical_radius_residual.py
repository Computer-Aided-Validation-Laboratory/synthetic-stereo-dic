# --------------------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# --------------------------------------------------------------------------------------

"""Compare affine and quadratic cone radius errors on common stereo subsets."""

import json
from dataclasses import replace
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dic_stereo_concical import (
    CASE_TAG,
    StereoSettings,
    pair_file_tag,
    result_directory,
)
from finite_star_dic_common import (
    ALL_PAIRS,
    OUT_DIR,
    PAIRS,
    SYMMETRIC_PAIR,
    render_directory,
)
from numpy.typing import NDArray

# User-configurable constants.
CASE = CASE_TAG
SETTINGS = StereoSettings()
AXIAL_BAND_WIDTH_PX = 50.0
LOWER_PERCENTILE = 5.0
UPPER_PERCENTILE = 95.0
MIN_BAND_SAMPLES = 30
METHODS = ("AFFINE", "QUAD")
LABELS = ("Affine", "Quadratic")
COLORS = ("tab:orange", "tab:blue")


def read_matches(folder: Path, pair: str, method: str) -> tuple[pd.DataFrame, dict]:
    """Read valid world coordinates and the exact axial position of each match."""
    run = result_directory(folder, pair, replace(SETTINGS, shape_function=method))
    tag = pair_file_tag(pair)
    stats = json.loads((run / f"{tag}_statistics.json").read_text(encoding="utf-8"))
    if stats["settings"]["shape_function"] != method:
        raise ValueError(f"Wrong shape function in {run}")
    columns = (
        "row",
        "column",
        "valid",
        "expected_x",
        "recovered_x",
        "recovered_y",
        "recovered_z",
    )
    samples = pd.read_csv(run / f"{tag}_shape_comparison.csv", usecols=columns)
    return samples.loc[samples["valid"] == 1].drop(columns="valid"), stats


def calculate_radius_error(
    samples: pd.DataFrame, method: str, large: float, taper: float
) -> NDArray[np.float64]:
    """Return radial error referenced to the exact cone at the recovered X coordinate."""
    recovered = np.hypot(
        samples[f"recovered_y_{method}"], samples[f"recovered_z_{method}"]
    )
    exact = large - taper * samples[f"recovered_x_{method}"]
    return (recovered - exact).to_numpy()


def compare_pair(
    folder: Path, pair: str, length: float, large: float, taper: float
) -> tuple[pd.DataFrame, dict]:
    """Bin paired residuals in common circumferential bands using analytical X."""
    affine, affine_stats = read_matches(folder, pair, "AFFINE")
    quad, quad_stats = read_matches(folder, pair, "QUAD")
    if any(
        affine_stats["settings"][key] != value
        for key, value in quad_stats["settings"].items()
        if key != "shape_function"
    ):
        raise ValueError(f"Affine and quadratic settings differ for {pair}")
    samples = affine.merge(
        quad, on=["row", "column"], suffixes=("_AFFINE", "_QUAD"), validate="one_to_one"
    )
    if samples.empty:
        raise ValueError(f"No shared valid pixel centres for {pair}")
    np.testing.assert_allclose(
        samples["expected_x_AFFINE"], samples["expected_x_QUAD"], rtol=0, atol=1e-8
    )
    distance = np.clip(length - samples["expected_x_AFFINE"].to_numpy(), 0, length)
    edges = np.r_[np.arange(0, length, AXIAL_BAND_WIDTH_PX), length]
    band = np.clip(
        np.searchsorted(edges, distance, side="right") - 1, 0, len(edges) - 2
    )
    counts = np.bincount(band, minlength=len(edges) - 1)
    records = []
    summary = {"shared_valid_samples": len(samples), "radial_rmse_equivalent_px": {}}
    for method in METHODS:
        residual = calculate_radius_error(samples, method, large, taper)
        summary["radial_rmse_equivalent_px"][method.lower()] = float(
            np.sqrt(np.mean(residual**2))
        )
        groups = pd.Series(residual).groupby(band)
        percentiles = groups.quantile(
            [LOWER_PERCENTILE / 100, 0.5, UPPER_PERCENTILE / 100]
        ).unstack()
        percentiles.columns = ["lower", "median", "upper"]
        percentiles = percentiles.reindex(np.arange(len(edges) - 1))
        percentiles.loc[counts < MIN_BAND_SAMPLES] = np.nan
        records.append(
            percentiles.assign(
                pair=pair,
                shape_function=method.lower(),
                samples=counts,
                distance_from_tip_equivalent_px=(edges[:-1] + edges[1:]) / 2,
                band_start_equivalent_px=edges[:-1],
                band_end_equivalent_px=edges[1:],
            )
        )
    return pd.concat(records, ignore_index=True), summary


def save_plot(
    output: Path, bands: pd.DataFrame, *, quadratic_only: bool = False
) -> None:
    """Plot signed median profiles and percentile envelopes for every stereo pair."""
    pairs = tuple(bands["pair"].unique())
    rows = (len(pairs) + 1) // 2
    fig, axes = plt.subplots(
        rows, 2, figsize=(13, 4 * rows), sharex=True, sharey=True, layout="constrained"
    )
    for index, (axis, pair) in enumerate(zip(axes.flat, pairs)):
        axis.axhline(0, color="0.4", linestyle="--", linewidth=0.8)
        for method, label, color in zip(METHODS, LABELS, COLORS):
            if quadratic_only and method != "QUAD":
                continue
            series = bands[
                (bands["pair"] == pair) & (bands["shape_function"] == method.lower())
            ]
            x = series["distance_from_tip_equivalent_px"]
            axis.fill_between(
                x, series["lower"], series["upper"], color=color, alpha=0.20
            )
            axis.plot(x, series["median"], color=color, label=label, linewidth=1.6)
        axis.set_title("Symmetric" if pair == SYMMETRIC_PAIR else f"Face-on + {pair}")
        axis.grid(alpha=0.25)
        if index % 2 == 0:
            axis.set_ylabel("Recovered − analytical radius (equivalent px)")
        if index + 2 >= len(pairs):
            axis.set_xlabel("Axial distance from tip (equivalent px)")
            axis.tick_params(labelbottom=True)
    for axis in list(axes.flat)[len(pairs) :]:
        axis.set_visible(False)
    axes[0, 0].legend()
    title = "Quadratic radius residual" if quadratic_only else "Radius residual"
    fig.suptitle(
        f"{title} · median and {LOWER_PERCENTILE:g}th–{UPPER_PERCENTILE:g}th percentiles"
        f" · {AXIAL_BAND_WIDTH_PX:g} px bands"
    )
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    if not 0 <= LOWER_PERCENTILE < 50 < UPPER_PERCENTILE <= 100:
        raise ValueError("Choose lower and upper percentiles on either side of 50")
    if AXIAL_BAND_WIDTH_PX <= 0 or MIN_BAND_SAMPLES < 1:
        raise ValueError("Band width and minimum sample count must be positive")
    matplotlib.use("Agg")
    folder = OUT_DIR / CASE
    source = OUT_DIR.parent / "data" / "conicalfrustrum" / CASE / "metadata.json"
    metadata = json.loads(source.read_text(encoding="utf-8"))
    geometry = metadata["geometry"]
    length, large, small = (
        geometry[key] / metadata["pixel_pitch"]
        for key in ("length", "large_radius", "small_radius")
    )
    taper = (large - small) / length
    profiles, summaries = [], {}
    pairs = (
        ALL_PAIRS
        if (render_directory(folder, SYMMETRIC_PAIR) / "acquisition.json").is_file()
        else PAIRS
    )
    for pair in pairs:
        profile, summary = compare_pair(folder, pair, length, large, taper)
        profiles.append(profile)
        summaries[pair] = summary
    bands = pd.concat(profiles, ignore_index=True)
    output = (
        folder
        / f"dic_radius_subset{SETTINGS.subset_size}_step{SETTINGS.subset_step}_affine_vs_quad"
    )
    output.mkdir(parents=True, exist_ok=True)
    bands.to_csv(output / "radius_residual_bands.csv", index=False)
    save_plot(output / "radius_residual.png", bands)
    save_plot(output / "radius_residual_quadratic.png", bands, quadratic_only=True)
    (output / "radius_residual_statistics.json").write_text(
        json.dumps(
            {
                "band_width_px": AXIAL_BAND_WIDTH_PX,
                "minimum_band_samples": MIN_BAND_SAMPLES,
                "percentiles": [LOWER_PERCENTILE, UPPER_PERCENTILE],
                "pairs": summaries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved radius comparison to {output}", flush=True)


if __name__ == "__main__":
    main()
