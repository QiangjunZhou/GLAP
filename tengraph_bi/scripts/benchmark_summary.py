#!/usr/bin/env python3
"""Rebuild TenGraph summary.csv and coverage.csv without rerunning queries."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.reporting import write_benchmark_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True,
                        help="Directory containing output-sf<sf>; reports are written here.")
    parser.add_argument("--expected-parameters", type=int, default=30,
                        help="Expected measured parameters per query/mode; use 1 for --test.")
    args = parser.parse_args()
    print(write_benchmark_summary(Path(args.root), args.expected_parameters))


if __name__ == "__main__":
    main()
