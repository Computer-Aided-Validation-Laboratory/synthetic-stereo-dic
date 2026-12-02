# --------------------------------------------------------------------------------------
# Synthetic Stereo DIC Challenge
#
# Copyright (c) 2025-2026 Lloyd Fletcher
# Licensed under the MIT License (see LICENSE file for details)
# --------------------------------------------------------------------------------------

"""Run symmetric stereo DIC for the conical frustum benchmark."""

from dataclasses import replace

from dic_stereo_concical import CASE_TAG, StereoSettings, process
from finite_star_dic_common import SYMMETRIC_PAIR

CASE = CASE_TAG
SETTINGS = StereoSettings()
SHAPE_FUNCTIONS = ("QUAD", "AFFINE")


def main() -> None:
    for shape_function in SHAPE_FUNCTIONS:
        process(CASE, SYMMETRIC_PAIR, replace(SETTINGS, shape_function=shape_function))


if __name__ == "__main__":
    main()
