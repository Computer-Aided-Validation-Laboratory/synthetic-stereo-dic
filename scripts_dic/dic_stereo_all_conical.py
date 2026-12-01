"""Run all selected Pyvale stereo pairs for the conical frustum."""

from dataclasses import replace

from dic_stereo_concical import CASE_TAG, StereoSettings, process
from finite_star_dic_common import ALL_PAIRS

# User-configurable constants. Unspecified settings use the single-pair defaults.
CASE = CASE_TAG
STEREO_PAIRS = ALL_PAIRS
SETTINGS = StereoSettings()
SHAPE_FUNCTIONS = ("QUAD", "AFFINE")


def main() -> None:
    for shape_function in SHAPE_FUNCTIONS:
        for pair in STEREO_PAIRS:
            process(CASE, pair, replace(SETTINGS, shape_function=shape_function))


if __name__ == "__main__":
    main()
