# -----------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# -----------------------------------------------------------------------------

"""Render calibration images for the symmetric conical frustum stereo setup."""

from common_caltarg import run_cases


def main() -> None:
    run_cases(__doc__, "cone", symmetric=True, defaults=("cone",))


if __name__ == "__main__":
    main()
