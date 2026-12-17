# --------------------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# --------------------------------------------------------------------------------------

"""Render calibration images for the symmetric conical frustum stereo setup."""

from caltarg_render_common import run_cases
from render_faceon_conical_frustum import DEFAULT_CASE

CASE_TAGS = (DEFAULT_CASE,)


def main() -> None:
    run_cases(__doc__, "cf3d", symmetric=True, defaults=CASE_TAGS)


if __name__ == "__main__":
    main()
