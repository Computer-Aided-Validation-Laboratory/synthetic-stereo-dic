"""Run face-on 2D Pyvale DIC for one rendered finite-star case."""

import argparse

from finite_star_dic_common import add_options, process


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", metavar="CASE")
    add_options(parser)
    args = parser.parse_args()
    process(args.tag, args)


if __name__ == "__main__":
    main()
