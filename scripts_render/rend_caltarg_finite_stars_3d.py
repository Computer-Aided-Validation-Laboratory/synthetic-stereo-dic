# --------------------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# --------------------------------------------------------------------------------------

"""Render calibration images for the face-on finite-star stereo setup."""

from cal_target_render_common import run_cases

CASE_TAGS = ()


def main() -> None:
    run_cases(__doc__, "fs3d", symmetric=False, defaults=CASE_TAGS)


if __name__ == "__main__":
    main()
