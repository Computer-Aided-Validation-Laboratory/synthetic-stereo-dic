# --------------------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# --------------------------------------------------------------------------------------
"""Run the Pyvale stereo calibration sequentially for all rendered targets."""

from pyvale_cal import OUT_DIR, run_case

CASE_PATTERN = "*_render_calibration_*"


def main() -> None:
    cases = sorted(
        path.name
        for path in OUT_DIR.glob(CASE_PATTERN)
        if (path / "calibration_target.json").is_file()
    )
    if not cases:
        raise FileNotFoundError(f"No calibration render cases in {OUT_DIR}")
    for case in cases:
        run_case(case)


if __name__ == "__main__":
    main()
