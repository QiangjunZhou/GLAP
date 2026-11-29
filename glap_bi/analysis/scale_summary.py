#!/usr/bin/env python3
"""Aggregate selected scale benchmark outputs by SF."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, Iterable, List


DEFAULT_QUERIES = ["10a", "10b", "17", "19a", "19b"]
DEFAULT_SCALE_FACTORS = ["10", "30", "100"]


def parse_csv_list(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def query_label(query: str) -> str:
    return f"BI{query}"


def read_metric(path: Path, query: str, metric: str) -> float:
    values: List[float] = []
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="|")
        if reader.fieldnames is None:
            raise ValueError(f"{path} is missing a header row")
        required = {"q", metric}
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{path} missing column(s): {', '.join(sorted(missing))}")

        for row in reader:
            if (row.get("q") or "").strip() != query:
                continue
            raw_value = (row.get(metric) or "").strip()
            if not raw_value:
                continue
            try:
                values.append(float(raw_value))
            except ValueError:
                continue

    if not values:
        raise ValueError(f"{path} has no rows for q == {query}")
    return sum(values) / len(values)


def collect_metrics(output_root: Path,
                    queries: Iterable[str],
                    scale_factors: Iterable[str],
                    mode: str,
                    metric: str) -> Dict[str, Dict[str, float]]:
    values: Dict[str, Dict[str, float]] = {}
    for query in queries:
        values[query] = {}
        for sf in scale_factors:
            breakdown = output_root / "benchmark" / f"output-sf{sf}" / mode / query / "timings-breakdown.csv"
            if not breakdown.exists():
                raise FileNotFoundError(f"Missing benchmark breakdown: {breakdown}")
            values[query][sf] = read_metric(breakdown, query, metric)
    return values


def write_pivot(output_path: Path,
                values: Dict[str, Dict[str, float]],
                queries: List[str],
                scale_factors: List[str],
                precision: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Query"] + [f"SF{sf}" for sf in scale_factors])
        for query in queries:
            row = [query_label(query)]
            for sf in scale_factors:
                value = values.get(query, {}).get(sf)
                row.append("" if value is None else f"{value:.{precision}f}")
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create scale latency pivots from benchmark timings-breakdown.csv files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output-root",
        required=True,
        help="Scale output root containing benchmark/output-sf*/auto/<query> folders.",
    )
    parser.add_argument(
        "--scale-factors",
        default=",".join(DEFAULT_SCALE_FACTORS),
        help="Comma-separated SF values to include.",
    )
    parser.add_argument(
        "--query-variants",
        default=",".join(DEFAULT_QUERIES),
        help="Comma-separated BI query variants to include.",
    )
    parser.add_argument("--mode", default="auto", help="GLAP mode folder to read.")
    parser.add_argument("--precision", type=int, default=3, help="Decimal places in CSV outputs.")
    parser.add_argument("--end-to-end-output", default="", help="Override end-to-end output path.")
    parser.add_argument("--service-output", default="", help="Override service output path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    queries = parse_csv_list(args.query_variants)
    scale_factors = parse_csv_list(args.scale_factors)
    mode = args.mode.lower()

    if not queries:
        sys.exit("No query variants selected")
    if not scale_factors:
        sys.exit("No scale factors selected")

    try:
        end_to_end = collect_metrics(output_root, queries, scale_factors, mode, "end_to_end_ms")
        service = collect_metrics(output_root, queries, scale_factors, mode, "service_total_ms")
    except (FileNotFoundError, ValueError) as exc:
        sys.exit(str(exc))

    end_to_end_output = Path(args.end_to_end_output) if args.end_to_end_output else output_root / "query.end_to_end.csv"
    service_output = Path(args.service_output) if args.service_output else output_root / "query.service.csv"
    write_pivot(end_to_end_output, end_to_end, queries, scale_factors, args.precision)
    write_pivot(service_output, service, queries, scale_factors, args.precision)


if __name__ == "__main__":
    main()
