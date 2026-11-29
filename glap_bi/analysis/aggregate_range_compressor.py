#!/usr/bin/env python3
"""
Aggregate ablation summary.csv files into a single query-by-variant CSV.

The script scans subdirectories under a root (e.g., range_view_on/off) and
pivots a chosen metric so each query occupies one row and each subdirectory
becomes a column. It supports filtering rows by field=value pairs to keep
results consistent when summary.csv includes multiple modes or settings.

Example:
  python aggregate_range_compressor.py --root ../results/benchmark/range_compressor --output ../results/range_query.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from breakdown_summary import collect_breakdown


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pivot ablation summary.csv files into one CSV.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--root",
        default="results/benchmark/range_compressor",
        help="Path to the ablation results root containing subfolders.",
    )
    parser.add_argument(
        "--breakdown-root",
        default="",
        help="Benchmark breakdown root containing subfolders. When set, "
        "timings-breakdown.csv files are read directly.",
    )
    parser.add_argument(
        "--summary-name",
        default="summary.csv",
        help="Summary file name inside each subfolder.",
    )
    parser.add_argument(
        "--metric",
        default="avg_per_query_ms",
        help="Column name to extract from each summary.csv.",
    )
    parser.add_argument(
        "--query-field",
        default="query",
        help="Column name that identifies the query in summary.csv.",
    )
    parser.add_argument(
        "--filter",
        action="append",
        default=["mode=AUTO"],
        help="Filter rows by field=value. Repeat to add more filters.",
    )
    parser.add_argument(
        "--label-map",
        default="range_view_off=wo range,range_view_on=w range",
        help="Comma-separated subdir=label pairs to rename columns.",
    )
    parser.add_argument(
        "--column-order",
        default="",
        help="Comma-separated subdir names to control column order. "
        "Remaining columns are appended in sorted order.",
    )
    parser.add_argument(
        "--precision",
        default="3",
        help="Decimal places for numeric output. Use 'raw' to keep original values.",
    )
    parser.add_argument(
        "--missing",
        default="",
        help="Placeholder for missing values.",
    )
    parser.add_argument(
        "--output",
        help="Where to write the aggregated CSV. Defaults to stdout.",
    )
    return parser.parse_args()


def natural_key(text: str) -> List[object]:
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


def parse_filters(filters: Iterable[str]) -> List[Tuple[str, str]]:
    parsed: List[Tuple[str, str]] = []
    for item in filters:
        if "=" not in item:
            raise ValueError(f"Invalid filter '{item}', expected field=value.")
        field, value = item.split("=", 1)
        field = field.strip()
        value = value.strip()
        if not field:
            raise ValueError(f"Invalid filter '{item}', field cannot be empty.")
        parsed.append((field, value))
    return parsed


def parse_label_map(value: str) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    if not value.strip():
        return mapping
    for item in value.split(","):
        if not item.strip():
            continue
        if "=" not in item:
            raise ValueError(f"Invalid label-map entry '{item}', expected key=value.")
        key, label = item.split("=", 1)
        mapping[key.strip()] = label.strip()
    return mapping


def parse_column_order(value: str) -> List[str]:
    if not value.strip():
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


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

    def render(self, precision: Optional[int], missing: str) -> str:
        if not self.values:
            return self.first_raw if self.first_raw is not None else missing
        average = sum(self.values) / len(self.values)
        if precision is None:
            return str(average)
        return f"{average:.{precision}f}"


def read_summary(
    summary_path: Path,
    query_field: str,
    metric_field: str,
    filters: List[Tuple[str, str]],
) -> Dict[str, MetricStats]:
    results: Dict[str, MetricStats] = {}
    with summary_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{summary_path} is missing a header row.")
        required = {query_field, metric_field}
        missing = [field for field in required if field not in reader.fieldnames]
        if missing:
            raise ValueError(
                f"{summary_path} missing column(s): {', '.join(missing)}"
            )
        for field, _ in filters:
            if field not in reader.fieldnames:
                raise ValueError(
                    f"{summary_path} missing filter column: {field}"
                )

        for row in reader:
            if any((row.get(field, "").strip() != value) for field, value in filters):
                continue
            query = (row.get(query_field) or "").strip()
            if not query:
                continue
            metric_value = row.get(metric_field, "")
            stats = results.get(query)
            if stats is None:
                stats = MetricStats(values=[])
                results[query] = stats
            stats.add(metric_value)
    return results


def write_output(
    output_path: Path | None,
    columns: List[str],
    rows: Iterable[Tuple[str, List[str]]],
) -> None:
    target = sys.stdout if output_path is None else output_path.open("w", newline="")
    with target:
        writer = csv.writer(target)
        writer.writerow(["Query"] + columns)
        for query, values in rows:
            writer.writerow([query] + values)


def main() -> None:
    args = parse_args()
    root = Path(args.breakdown_root or args.root)
    if not root.exists():
        sys.exit(f"Root path not found: {root}")

    filters = parse_filters(args.filter)
    label_map = parse_label_map(args.label_map)
    precision = parse_precision(args.precision)
    preferred_order = parse_column_order(args.column_order)

    subdirs = sorted([p for p in root.iterdir() if p.is_dir()], key=lambda p: p.name)
    if not subdirs:
        sys.exit(f"No subdirectories found under {root}")

    values_by_query: Dict[str, Dict[str, MetricStats]] = defaultdict(dict)
    available_columns: List[str] = []

    for subdir in subdirs:
        if args.breakdown_root:
            metric_field = "service_total_ms" if args.metric == "avg_per_query_ms" else args.metric
            mode_filters = {value for field, value in filters if field == "mode"}
            try:
                breakdown = collect_breakdown(subdir, metric_field=metric_field)
            except ValueError as exc:
                print(f"Skipping {subdir}: {exc}", file=sys.stderr)
                continue
            metrics: Dict[str, MetricStats] = {}
            for (_, query, mode, _), stats in breakdown.items():
                if mode_filters and mode not in mode_filters:
                    continue
                metric_stats = MetricStats(values=[])
                for value in stats.values:
                    metric_stats.add(str(value))
                metrics[query] = metric_stats
            if not metrics:
                print(f"Skipping {subdir}, no matching breakdown rows.", file=sys.stderr)
                continue
            column_key = subdir.name
            available_columns.append(column_key)
            for query, stats in metrics.items():
                values_by_query[query][column_key] = stats
            continue

        summary_path = subdir / args.summary_name
        if not summary_path.is_file():
            print(f"Skipping {summary_path}, file not found.", file=sys.stderr)
            continue

        try:
            metrics = read_summary(
                summary_path,
                query_field=args.query_field,
                metric_field=args.metric,
                filters=filters,
            )
        except ValueError as exc:
            print(f"Skipping {summary_path}: {exc}", file=sys.stderr)
            continue

        if not metrics:
            print(f"Skipping {summary_path}, no matching rows.", file=sys.stderr)
            continue

        column_key = subdir.name
        available_columns.append(column_key)
        for query, stats in metrics.items():
            values_by_query[query][column_key] = stats

    if not available_columns:
        sys.exit("No summaries were loaded; nothing to write.")

    column_order = []
    seen = set()
    for key in preferred_order:
        if key in available_columns and key not in seen:
            column_order.append(key)
            seen.add(key)
    for key in sorted(available_columns):
        if key not in seen:
            column_order.append(key)
            seen.add(key)

    columns = [label_map.get(key, key) for key in column_order]
    queries = sorted(values_by_query.keys(), key=natural_key)

    rows = []
    for query in queries:
        row_values = []
        for key in column_order:
            stats = values_by_query.get(query, {}).get(key)
            if stats is None:
                row_values.append(args.missing)
            else:
                row_values.append(stats.render(precision, args.missing))
        rows.append((query, row_values))

    output_path = Path(args.output) if args.output else None
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    write_output(output_path, columns, rows)


if __name__ == "__main__":
    main()
