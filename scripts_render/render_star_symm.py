# -----------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# -----------------------------------------------------------------------------

"""Render symmetric stereo images for selected finite-star datasets."""

from common_symm import run_cases
from render_star_faceon import CASE_TAGS, DATA_DIR


def main() -> None:
    run_cases(__doc__, DATA_DIR, "star", defaults=CASE_TAGS)


if __name__ == "__main__":
    main()
