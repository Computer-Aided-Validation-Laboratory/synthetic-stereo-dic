# --------------------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# --------------------------------------------------------------------------------------

"""Render calibration images for the symmetric finite-star stereo setup."""

from cal_target_render_common import run_cases

CASE_TAGS = ()


def main() -> None:
    run_cases(__doc__, "fs3d", symmetric=True, defaults=CASE_TAGS)


if __name__ == "__main__":
    main()
