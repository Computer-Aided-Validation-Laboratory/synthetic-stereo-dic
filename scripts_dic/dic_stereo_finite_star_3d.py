# --------------------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# --------------------------------------------------------------------------------------

"""Run Pyvale stereo DIC for one rendered finite-star case and stereo pair."""

import argparse

from finite_star_dic_common import PAIRS, add_options, process


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", metavar="CASE")
    parser.add_argument("pair", choices=PAIRS)
    add_options(parser)
    args = parser.parse_args()
    process(args.tag, args, args.pair)


if __name__ == "__main__":
    main()
