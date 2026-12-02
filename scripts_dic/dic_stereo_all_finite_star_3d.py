# --------------------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# --------------------------------------------------------------------------------------

"""Run the four face-on stereo pairings for selected finite-star cases."""

from finite_star_dic_common import PAIRS, run_stereo_cases


def main() -> None:
    run_stereo_cases(__doc__, PAIRS, acquisition_file="acquisition.json")


if __name__ == "__main__":
    main()
