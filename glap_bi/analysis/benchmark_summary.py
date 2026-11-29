#!/usr/bin/env python3
"""
Aggregate benchmark summary.csv into a service-time query-by-mode CSV.

Example:
  python benchmark_summary.py --summary ../results/benchmark/benchmark/summary.csv --output ../results/query.service.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from breakdown_summary import collect_breakdown, write_query_pivot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pivot benchmark summary.csv into query.service.csv.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--summary",
        default="results/benchmark/benchmark/summary.csv",
        help="Path to summary.csv produced by the benchmark.",
    )
    parser.add_argument(
        "--breakdown-root",
        default="",
        help="Root containing benchmark timings-breakdown.csv files. "
        "When set, --summary is ignored.",
    )
    parser.add_argument(
        "--output",
        default="query.service.csv",
        help="Where to write the service-time query CSV. Defaults to query.service.csv. "
        "Use '-' for stdout.",
    )
    parser.add_argument(
        "--metric-field",
        default="avg_per_query_ms",
        help="Column name to extract from summary.csv, or breakdown metric when --breakdown-root is set.",
    )
    parser.add_argument(
        "--query-field",
        default="query",
        help="Column name that identifies the query in summary.csv.",
    )
    parser.add_argument(
        "--mode-field",
        default="mode",
        help="Column name that identifies the mode in summary.csv.",
    )
    parser.add_argument(
        "--mode-order",
        default="CPU,Auto,GPU",
        help="Comma-separated output columns. Use 'auto' to preserve file order.",
    )
    parser.add_argument(
        "--precision",
        default="3",
        help="Decimal places for numeric output. Use 'raw' to keep original values when possible.",
    )
    parser.add_argument(
        "--missing",
        default="",
        help="Placeholder for missing values.",
    )
    return parser.parse_args()


def normalize_mode(text: str) -> str:
    return text.strip().lower()


def natural_key(text: str) -> List[object]:
    """Keep numeric portions in order (BI1, BI2a, BI2b...)."""
    parts: List[object] = []
    current = ""
    is_digit = False
    for ch in text:
        if ch.isdigit():
            if not is_digit and current:
                parts.append(current)
                current = ""
            is_digit = True
            current += ch
        else:
            if is_digit and current:
                parts.append(int(current))
                current = ""
            is_digit = False
            current += ch
    if current:
        parts.append(int(current) if is_digit else current)
    return parts


@dataclass
class MetricStats:
    values: List[float]
    first_raw: Optional[str] = None

    def add(self, raw_value: str) -> None:
        value = raw_value.strip()
        if not value:
            return
        if self.first_raw is None:
            self.first_raw = value
        try:
            self.values.append(float(value))
        except ValueError:
            return

    def is_empty(self) -> bool:
        return not self.values and self.first_raw is None

    def render(self, precision: Optional[int], missing: str) -> str:
        if not self.values:
            return self.first_raw if self.first_raw is not None else missing
        if precision is None and len(self.values) == 1 and self.first_raw is not None:
            return self.first_raw
        average = sum(self.values) / len(self.values)
        if precision is None:
            return str(average)
        return f"{average:.{precision}f}"


def parse_precision(value: str) -> Optional[int]:
    normalized = value.strip().lower()
    if normalized in {"raw", "none"}:
        return None
    try:
        return int(normalized)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "precision must be an integer or 'raw'"
        ) from exc


def read_summary(
    summary_path: Path,
    query_field: str,
    mode_field: str,
    metric_field: str,
) -> Tuple[
    Dict[str, Dict[str, MetricStats]],
    List[str],
    Dict[str, str],
]:
    stats_by_query: Dict[str, Dict[str, MetricStats]] = defaultdict(dict)
    mode_order: List[str] = []
    mode_display: Dict[str, str] = {}

    with summary_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{summary_path} is missing a header row.")
        required = {query_field, mode_field, metric_field}
        missing = [field for field in required if field not in reader.fieldnames]
        if missing:
            raise ValueError(
                f"{summary_path} missing column(s): {', '.join(missing)}"
            )

        for row in reader:
            query = (row.get(query_field) or "").strip()
            mode = (row.get(mode_field) or "").strip()
            if not query or not mode:
                continue
            mode_key = normalize_mode(mode)
            if mode_key not in mode_display:
                mode_display[mode_key] = mode
                mode_order.append(mode_key)

            per_query = stats_by_query[query]
            if mode_key not in per_query:
                per_query[mode_key] = MetricStats(values=[])
            per_query[mode_key].add(row.get(metric_field, ""))

    return stats_by_query, mode_order, mode_display


def build_mode_columns(
    mode_order_arg: str,
    fallback_order: Iterable[str],
    mode_display: Dict[str, str],
) -> List[Tuple[str, str]]:
    if mode_order_arg.strip().lower() == "auto":
        return [(mode_display[key], key) for key in fallback_order]

    labels = [label.strip() for label in mode_order_arg.split(",") if label.strip()]
    if not labels:
        return [(mode_display[key], key) for key in fallback_order]
    return [(label, normalize_mode(label)) for label in labels]


def write_output(
    output_path: Path | None,
    columns: List[Tuple[str, str]],
    rows: Iterable[Tuple[str, List[str]]],
) -> None:
    target = sys.stdout if output_path is None else output_path.open("w", newline="")
    with target:
        writer = csv.writer(target)
        writer.writerow(["Query"] + [label for label, _ in columns])
        for query, values in rows:
            writer.writerow([query] + values)


def main() -> None:
    args = parse_args()
    if args.breakdown_root:
        metric_field = "service_total_ms" if args.metric_field == "avg_per_query_ms" else args.metric_field
        try:
            stats = collect_breakdown(Path(args.breakdown_root), metric_field=metric_field)
        except ValueError as exc:
            sys.exit(str(exc))
        if not stats:
            sys.exit(f"No breakdown rows found under {args.breakdown_root}")
        output_path = None if args.output == "-" else Path(args.output)
        parsed_precision = parse_precision(args.precision)
        write_query_pivot(stats, output_path, 3 if parsed_precision is None else parsed_precision)
        return

    summary_path = Path(args.summary)
    if not summary_path.is_file():
        sys.exit(f"Summary file not found: {summary_path}")

    precision = parse_precision(args.precision)

    try:
        stats_by_query, seen_modes, mode_display = read_summary(
            summary_path,
            query_field=args.query_field,
            mode_field=args.mode_field,
            metric_field=args.metric_field,
        )
    except ValueError as exc:
        sys.exit(str(exc))

    if not stats_by_query:
        sys.exit("No rows found in summary.csv.")

    columns = build_mode_columns(args.mode_order, seen_modes, mode_display)
    seen_mode_keys = set(seen_modes)
    output_mode_keys = {mode_key for _, mode_key in columns}
    missing_modes = sorted(seen_mode_keys - output_mode_keys)
    if missing_modes and args.mode_order.strip().lower() != "auto":
        missing_labels = ", ".join(mode_display.get(key, key) for key in missing_modes)
        print(
            f"Warning: modes in summary.csv not in --mode-order: {missing_labels}",
            file=sys.stderr,
        )

    rows = []
    for query in sorted(stats_by_query.keys(), key=natural_key):
        row_values: List[str] = []
        per_query = stats_by_query[query]
        for _, mode_key in columns:
            stats = per_query.get(mode_key)
            if stats is None or stats.is_empty():
                row_values.append(args.missing)
            else:
                row_values.append(stats.render(precision, args.missing))
        rows.append((query, row_values))

    if args.output == "-":
        output_path = None
    elif args.output:
        output_path = Path(args.output)
    else:
        output_path = summary_path.with_name("query.service.csv")
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    write_output(output_path, columns, rows)


if __name__ == "__main__":
    main()
