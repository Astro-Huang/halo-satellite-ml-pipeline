"""Run from the repository root with python3 -m halo_mass."""

import argparse
import csv
import json
from pathlib import Path

from .physics import estimate
from .diagnostics import read_pairs, summarize, histogram_svg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    est = sub.add_parser("estimate", help="PME and five inputs from tracer CSV")
    est.add_argument("csv", type=Path)
    diag = sub.add_parser("diagnose", help="baseline residuals from mass pairs")
    diag.add_argument("table", type=Path)
    diag.add_argument("--svg", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "estimate":
            with args.csv.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            result = estimate([r["r_proj_kpc"] for r in rows],
                              [r["v_los_host_relative_kms"] for r in rows])
        else:
            pairs = read_pairs(args.table)
            result = summarize(pairs)
            if args.svg:
                histogram_svg(pairs, args.svg)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError, OverflowError) as error:
        parser.exit(2, f"Input error: {error}\n")


if __name__ == "__main__":
    main()
