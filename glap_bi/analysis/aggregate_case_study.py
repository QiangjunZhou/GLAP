#!/usr/bin/env python3
"""
Aggregate case_study summary.csv files into an SF/Query/Mode pivot table.

The script scans summary.csv files under a root directory (e.g., results/benchmark/case_study)
and pivots a chosen metric so each (SF, Query, Mode) tuple is one row and each
variant subdirectory becomes a column.

Example:
  python aggregate_case_study.py --root ../results/benchmark/case_study --output ../results/case_study_cpu_parallel.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from breakdown_summary import collect_breakdown

SF_PATTERN = re.compile(r"sf(\d+)", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pivot case_study summary.csv files into one CSV.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--root",
        default="results/benchmark/case_study",
        help="Path to the case_study root containing SF subfolders.",
    )
    parser.add_argument(
        "--breakdown-root",
        default="",
        help="Benchmark breakdown root. When set, timings-breakdown.csv files "
        "are read directly instead of summary.csv files.",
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
        "--sf-field",
        default="sf",
        help="Column name that identifies the SF value in summary.csv.",
    )
    parser.add_argument(
        "--mode-field",
        default="mode",
        help="Column name that identifies the mode in summary.csv.",
    )
    parser.add_argument(
        "--mode-values",
        default="CPU,AUTO,GPU",
        help="Comma-separated mode values to include. Use 'all' to keep everything.",
    )
    parser.add_argument(
        "--mode-default",
        default="",
        help="Fallback mode label when mode values are missing.",
    )
    parser.add_argument(
        "--variant-field",
        default="run_label",
        help="Column name that identifies the variant in summary.csv. "
        "If missing or empty, the parent directory name is used.",
    )
    parser.add_argument(
        "--filter",
        action="append",
        default=[],
        help="Filter rows by field=value. Repeat to add more filters.",
    )
    parser.add_argument(
        "--label-map",
        default="cpu_parallel_off=wo cpu_parallel,cpu_parallel_on=w cpu_parallel",
        help="Comma-separated variant=label pairs to rename columns.",
    )
    parser.add_argument(
        "--column-order",
        default="cpu_parallel_off,cpu_parallel_on",
        help="Comma-separated variant names to control column order. "
        "Remaining columns are appended in sorted order.",
    )
    parser.add_argument(
        "--sf-header",
        default="SF",
        help="Header name for the SF column.",
    )
    parser.add_argument(
        "--query-header",
        default="Query",
        help="Header name for the query column.",
    )
    parser.add_argument(
        "--mode-header",
        default="Mode",
        help="Header name for the mode column.",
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


def parse_mode_values(value: str) -> Optional[List[str]]:
    if not value.strip():
        return None
    if value.strip().lower() == "all":
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def normalize_mode(text: str) -> str:
    return text.strip().lower()


def infer_sf_from_path(path: Path) -> Optional[str]:
    for part in reversed(path.parts):
        match = SF_PATTERN.search(part)
        if match:
            return match.group(1)
    return None


def sf_sort_key(sf_value: str) -> Tuple[int, str]:
    match = re.search(r"\d+", sf_value)
    if match:
        return (int(match.group(0)), sf_value)
    return (sys.maxsize, sf_value)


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


def read_summary_rows(
    summary_path: Path,
    query_field: str,
    metric_field: str,
    sf_field: str,
    mode_field: str,
    mode_allowlist: Optional[set[str]],
    mode_default: str,
    variant_field: Optional[str],
    filters: List[Tuple[str, str]],
    fallback_sf: Optional[str],
    fallback_variant: str,
) -> Iterable[Tuple[str, str, str, str, str]]:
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

        active_filters: List[Tuple[str, str]] = []
        missing_filter_fields = []
        for field, value in filters:
            if field not in reader.fieldnames:
                missing_filter_fields.append(field)
            else:
                active_filters.append((field, value))
        if missing_filter_fields:
            print(
                f"Warning: {summary_path} missing filter column(s): "
                f"{', '.join(missing_filter_fields)}; ignoring those filters.",
                file=sys.stderr,
            )

        has_sf_field = sf_field in reader.fieldnames
        if not has_sf_field and sf_field:
            print(
                f"Warning: {summary_path} missing SF field '{sf_field}', "
                "using the directory name when possible.",
                file=sys.stderr,
            )

        has_mode_field = mode_field in reader.fieldnames
        if not has_mode_field and mode_field:
            print(
                f"Warning: {summary_path} missing mode field '{mode_field}', "
                "using fallback values when possible.",
                file=sys.stderr,
            )

        has_variant_field = bool(variant_field) and variant_field in reader.fieldnames
        if variant_field and not has_variant_field:
            print(
                f"Warning: {summary_path} missing variant field '{variant_field}', "
                "using the parent directory name.",
                file=sys.stderr,
            )

        skipped_missing = 0
        for row in reader:
            if any((row.get(field, "").strip() != value) for field, value in active_filters):
                continue
            query = (row.get(query_field) or "").strip()
            if not query:
                continue
            sf_value = (row.get(sf_field) or "").strip() if has_sf_field else ""
            if not sf_value:
                sf_value = fallback_sf or ""
            mode_value = (row.get(mode_field) or "").strip() if has_mode_field else ""
            if not mode_value:
                mode_value = mode_default.strip()
            if not mode_value:
                mode_value = next(
                    (value for field, value in active_filters if field == mode_field),
                    "",
                )
            variant_value = (
                (row.get(variant_field) or "").strip() if has_variant_field else ""
            )
            if not variant_value:
                variant_value = fallback_variant
            if not sf_value or not variant_value or not mode_value:
                skipped_missing += 1
                continue
            if mode_allowlist is not None:
                if normalize_mode(mode_value) not in mode_allowlist:
                    continue
            yield query, sf_value, mode_value, variant_value, row.get(metric_field, "")

        if skipped_missing:
            print(
                f"Warning: {summary_path} skipped {skipped_missing} row(s) "
                "missing SF, mode, or variant values.",
                file=sys.stderr,
            )


def write_output(
    output_path: Path | None,
    header: List[str],
    rows: Iterable[List[str]],
) -> None:
    target = sys.stdout if output_path is None else output_path.open("w", newline="")
    with target:
        writer = csv.writer(target)
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    root = Path(args.breakdown_root or args.root)
    if not root.exists():
        sys.exit(f"Root path not found: {root}")

    filters = parse_filters(args.filter)
    label_map = parse_label_map(args.label_map)
    precision = parse_precision(args.precision)
    preferred_order = parse_column_order(args.column_order)
    mode_list = parse_mode_values(args.mode_values)
    mode_allowlist = (
        {normalize_mode(mode) for mode in mode_list} if mode_list else None
    )
    mode_order = {
        normalize_mode(mode): index for index, mode in enumerate(mode_list or [])
    }

    values_by_key: Dict[Tuple[str, str, str], Dict[str, MetricStats]] = defaultdict(dict)
    available_variants: List[str] = []

    if args.breakdown_root:
        metric_field = "service_total_ms" if args.metric == "avg_per_query_ms" else args.metric
        try:
            breakdown = collect_breakdown(root, metric_field=metric_field)
        except ValueError as exc:
            sys.exit(str(exc))
        for (run_label, query, mode, sf_value), stats in breakdown.items():
            if mode_allowlist is not None and normalize_mode(mode) not in mode_allowlist:
                continue
            key = (sf_value, query, mode)
            metric_stats = values_by_key[key].setdefault(run_label, MetricStats(values=[]))
            for value in stats.values:
                metric_stats.add(str(value))
            if run_label not in available_variants:
                available_variants.append(run_label)
        if not available_variants:
            sys.exit("No breakdown rows were loaded; nothing to write.")
        summaries = []
    else:
        summaries = sorted(root.rglob(args.summary_name))
        if not summaries:
            sys.exit(f"No {args.summary_name} files found under {root}")

    variant_field = args.variant_field.strip() if args.variant_field else ""
    variant_field = variant_field if variant_field else None

    for summary_path in summaries:
        if not summary_path.is_file():
            continue
        fallback_sf = infer_sf_from_path(summary_path)
        fallback_variant = summary_path.parent.name

        try:
            rows = read_summary_rows(
                summary_path,
                query_field=args.query_field,
                metric_field=args.metric,
                sf_field=args.sf_field,
                mode_field=args.mode_field,
                mode_allowlist=mode_allowlist,
                mode_default=args.mode_default,
                variant_field=variant_field,
                filters=filters,
                fallback_sf=fallback_sf,
                fallback_variant=fallback_variant,
            )
        except ValueError as exc:
            print(f"Skipping {summary_path}: {exc}", file=sys.stderr)
            continue

        loaded_any = False
        for query, sf_value, mode_value, variant_value, metric_value in rows:
            loaded_any = True
            key = (sf_value, query, mode_value)
            per_key = values_by_key[key]
            stats = per_key.get(variant_value)
            if stats is None:
                stats = MetricStats(values=[])
                per_key[variant_value] = stats
            stats.add(metric_value)
            if variant_value not in available_variants:
                available_variants.append(variant_value)

        if not loaded_any:
            print(f"Skipping {summary_path}, no matching rows.", file=sys.stderr)

    if not available_variants:
        sys.exit("No summaries were loaded; nothing to write.")

    column_order = []
    seen = set()
    for key in preferred_order:
        if key in available_variants and key not in seen:
            column_order.append(key)
            seen.add(key)
    for key in sorted(available_variants):
        if key not in seen:
            column_order.append(key)
            seen.add(key)

    columns = [label_map.get(key, key) for key in column_order]

    def mode_sort_key(mode_value: str) -> Tuple[int, str]:
        if not mode_order:
            return (0, mode_value)
        normalized = normalize_mode(mode_value)
        return (mode_order.get(normalized, len(mode_order)), mode_value)

    rows = []
    for sf_value, query, mode_value in sorted(
        values_by_key.keys(),
        key=lambda k: (sf_sort_key(k[0]), natural_key(k[1]), mode_sort_key(k[2])),
    ):
        row_values = []
        per_key = values_by_key[(sf_value, query, mode_value)]
        for key in column_order:
            stats = per_key.get(key)
            if stats is None:
                row_values.append(args.missing)
            else:
                row_values.append(stats.render(precision, args.missing))
        rows.append([sf_value, query, mode_value] + row_values)

    output_path = Path(args.output) if args.output else None
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    write_output(
        output_path,
        [args.sf_header, args.query_header, args.mode_header] + columns,
        rows,
    )


if __name__ == "__main__":
    main()
