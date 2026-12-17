# --------------------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# --------------------------------------------------------------------------------------

"""Render symmetric stereo images for selected finite-star datasets."""

from render_faceon_finite_stars_3d import DATA_DIR
from symm_stereo_common import run_cases

CASE_TAGS: tuple[str, ...] = ()  # Empty selects every generated finite-star case.


def main() -> None:
    run_cases(__doc__, DATA_DIR, "fs3d", defaults=CASE_TAGS)


if __name__ == "__main__":
    main()
