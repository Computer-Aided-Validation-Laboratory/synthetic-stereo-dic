"""Run all Pyvale stereo pairs for the selected rendered finite-star cases."""

import argparse

from finite_star_dic_common import ALL_PAIRS, OUT_DIR, add_options, process


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "tags", nargs="*", metavar="CASE", help="defaults to all rendered cases"
    )
    add_options(parser)
    args = parser.parse_args()
    rendered = sorted(
        path.parent.name for path in OUT_DIR.glob("fs3d_*/acquisition.json")
    )
    tags = args.tags or rendered
    if not tags:
        parser.error(f"no rendered finite-star cases found in {OUT_DIR}")
    missing = sorted(set(tags) - set(rendered))
    if missing:
        parser.error(f"unknown rendered cases: {', '.join(missing)}")
    for tag in dict.fromkeys(tags):
        for pair in ALL_PAIRS:
            process(tag, args, pair)


if __name__ == "__main__":
    main()
