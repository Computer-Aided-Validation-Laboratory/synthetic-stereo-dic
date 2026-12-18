# -----------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# -----------------------------------------------------------------------------

"""Render calibration images for the symmetric finite-star stereo setup."""

from common_caltarg import run_cases
from render_star_faceon import CASE_TAGS


def main() -> None:
    run_cases(__doc__, "star", symmetric=True, defaults=CASE_TAGS)


if __name__ == "__main__":
    main()
