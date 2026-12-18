# -----------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# -----------------------------------------------------------------------------

"""Render symmetric stereo images for the conical frustum benchmark."""

from common_symm import run_cases
from render_cone_faceon import DATA_DIR, DEFAULT_CASE

CASE_TAGS = (DEFAULT_CASE,)


def main() -> None:
    run_cases(__doc__, DATA_DIR, "cone", defaults=CASE_TAGS)


if __name__ == "__main__":
    main()
