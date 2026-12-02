# --------------------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# --------------------------------------------------------------------------------------

"""Run symmetric stereo DIC for selected finite-star cases."""

from finite_star_dic_common import (
    SYMMETRIC_ACQUISITION,
    SYMMETRIC_PAIR,
    run_stereo_cases,
)


def main() -> None:
    run_stereo_cases(__doc__, (SYMMETRIC_PAIR,), acquisition_file=SYMMETRIC_ACQUISITION)


if __name__ == "__main__":
    main()
