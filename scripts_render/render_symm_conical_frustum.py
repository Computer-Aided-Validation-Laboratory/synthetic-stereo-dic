# --------------------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# --------------------------------------------------------------------------------------

"""Render symmetric stereo images for the conical frustum benchmark."""

from render_faceon_conical_frustum import DATA_DIR, DEFAULT_CASE
from symm_stereo_common import run_cases

CASE_TAGS = (DEFAULT_CASE,)


def main() -> None:
    run_cases(__doc__, DATA_DIR, "cf3d", defaults=CASE_TAGS)


if __name__ == "__main__":
    main()
