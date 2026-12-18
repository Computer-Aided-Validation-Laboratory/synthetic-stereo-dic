# --------------------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# --------------------------------------------------------------------------------------

"""Shared settings and source-to-plate geometry for calibration targets."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "targets_cal" / "cal_targets.json"
TARGET_IDS = ("correlated_solutions_inverted",)
TARGET_PITCH_MM = 20.0
TARGET_IMAGE_HEIGHT_PX = 2000
TEXTURE_OVERSAMPLING = 2
POSE_COUNT = 60
POSE_SEED = 42
FOV_FRACTION = (1.0, 1.0)
TRANSLATION_LIMITS_MM = ((-150.0, 150.0), (-150.0, 150.0), (-100.0, 100.0))
ROTATION_LIMITS_DEG = ((-15.0, 15.0), (-15.0, 15.0), (-5.0, 5.0))
FACEON_PAIRS = ("left",)
THREADS = 8

MAKER_SHORT_NAMES = {
    "correlated solutions": "corrsol",
    "gom": "gom",
    "dantec": "dantec",
}


def maker_tag(target: dict) -> str:
    maker_key = target["maker"].strip().lower()
    if maker_key in MAKER_SHORT_NAMES:
        return MAKER_SHORT_NAMES[maker_key]
    return "".join(ch if ch.isalnum() else "_" for ch in maker_key).strip("_")


def load_targets(tags: tuple[str, ...]) -> list[dict]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    by_id = {target["id"]: target for target in manifest["targets"]}
    return [by_id[tag] for tag in tags]


def describe_target(target: dict, pitch_mm: float) -> dict:
    """Map the fitted vector grid to exact physical plate geometry."""
    if not np.isfinite(pitch_mm) or pitch_mm <= 0:
        raise ValueError("Target dot pitch must be finite and positive")
    nominal = target["nominal_dot_pitch_mm"]
    span = np.asarray(target["plate_size_mm"]) / nominal
    grid = np.asarray(target["grid_columns_rows"])
    if np.any(span <= grid - 1):
        raise ValueError("Plate must extend past the outer dot centres")
    margin = (span - (grid - 1)) / 2
    artwork_origin = np.asarray(target["artwork_grid_origin_pt"])
    artwork_pitch = np.asarray(target["artwork_dot_pitch_pt"])
    crop = artwork_origin - margin * artwork_pitch
    return {
        "target": target["id"],
        "maker": target["maker"],
        "source": target["source"],
        "page": target.get("page", 1),
        "dot_pitch_mm": pitch_mm,
        "plate_size_mm": (span * pitch_mm).tolist(),
        "grid_columns_rows": grid.tolist(),
        "crop_xyxy_pt": np.r_[crop, crop + span * artwork_pitch].tolist(),
        "first_dot_xy_mm_from_top_left": (margin * pitch_mm).tolist(),
    }


def target_leaf(target: dict, pitch_mm: float) -> str:
    return f"{target['id']}_pitch{pitch_mm:g}mm"
