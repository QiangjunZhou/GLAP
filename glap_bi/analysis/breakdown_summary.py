#!/usr/bin/env python3
"""Summarize GLAP benchmark timings-breakdown.csv outputs."""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple


QUERY_VARIANTS = [
    "1", "2a", "2b", "3", "4", "5", "6", "7", "8a", "8b", "9",
    "10a", "10b", "11", "12", "13", "14a", "14b", "15a", "15b",
    "16a", "16b", "17", "18", "19a", "19b", "20a", "20b",
]
MODE_NAMES = {"cpu": "CPU", "auto": "AUTO", "gpu": "GPU"}
BREAKDOWN_NAME = "timings-breakdown.csv"


@dataclass
class MetricStats:
    values: List[float]
    service_values: List[float]
    end_to_end_values: List[float]
    cuda_values: List[float]
    engine_values: List[float]
    precompute_values: List[float]

    def add(self, row: Dict[str, str], metric_field: str) -> None:
        self.values.append(float(row[metric_field]))
        self.service_values.append(float(row.get("service_total_ms") or 0.0))
        end_to_end = row.get("end_to_end_ms")
        if end_to_end:
            self.end_to_end_values.append(float(end_to_end))
        self.cuda_values.append(float(row.get("cuda_total_ms") or 0.0))
        self.engine_values.append(float(row.get("engine_time_ms") or 0.0))
        self.precompute_values.append(float(row.get("precomputation_ms") or 0.0))

    def average(self, values: List[float]) -> float:
        return 0.0 if not values else sum(values) / len(values)

    @property
    def count(self) -> int:
        return len(self.values)


def natural_key(text: str) -> List[object]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", text) if part]


def query_label(query_variant: str) -> str:
    return f"BI{query_variant}"


def infer_mode(path: Path) -> Optional[str]:
    for part in reversed(path.parts):
        normalized = part.lower()
        if normalized in MODE_NAMES:
            return normalized
    return None


def infer_query_variant(path: Path) -> Optional[str]:
    parent = path.parent.name
    return parent if parent in QUERY_VARIANTS else None


def infer_sf(path: Path, fallback: str = "") -> str:
    for part in reversed(path.parts):
        match = re.match(r"output-sf(.+)$", part)
        if match:
            return match.group(1)
    return fallback


def infer_run_label(root: Path, path: Path) -> str:
    try:
        relative_parts = path.relative_to(root).parts
    except ValueError:
        return "default"

    label_parts = []
    for part in relative_parts:
        if part.startswith("output-sf") or part.lower() in MODE_NAMES:
            break
        label_parts.append(part)
    return "/".join(label_parts) if label_parts else "default"


def iter_breakdown_files(root: Path, include_warmup: bool) -> Iterator[Path]:
    pattern = "timings-breakdown*.csv" if include_warmup else BREAKDOWN_NAME
    for path in sorted(root.rglob(pattern)):
        if not include_warmup and path.name != BREAKDOWN_NAME:
            continue
        yield path


def read_breakdown_rows(path: Path, metric_field: str, query_variant: str) -> Iterator[Dict[str, str]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="|")
        if reader.fieldnames is None:
            return
        required = {"q", metric_field}
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{path} missing column(s): {', '.join(sorted(missing))}")
        for row in reader:
            if (row.get("q") or "").strip() != query_variant:
                continue
            value = (row.get(metric_field) or "").strip()
            if not value:
                continue
            try:
                float(value)
            except ValueError:
                continue
            yield row


def collect_breakdown(root: Path,
                      metric_field: str = "service_total_ms",
                      include_warmup: bool = False,
                      sf_fallback: str = "") -> Dict[Tuple[str, str, str, str], MetricStats]:
    stats: Dict[Tuple[str, str, str, str], MetricStats] = {}
    for path in iter_breakdown_files(root, include_warmup):
        mode = infer_mode(path)
        query_variant = infer_query_variant(path)
        if mode is None or query_variant is None:
            continue
        run_label = infer_run_label(root, path)
        sf = infer_sf(path, sf_fallback)
        key = (run_label, query_label(query_variant), MODE_NAMES[mode], sf)
        if key not in stats:
            stats[key] = MetricStats(
                values=[],
                service_values=[],
                end_to_end_values=[],
                cuda_values=[],
                engine_values=[],
                precompute_values=[],
            )
        for row in read_breakdown_rows(path, metric_field, query_variant):
            stats[key].add(row, metric_field)
    return stats


def write_service_summary(stats: Dict[Tuple[str, str, str, str], MetricStats], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "run_label", "query", "mode", "sf", "num_params",
            "time_total_s", "avg_per_query_ms", "cuda_total_ms",
            "service_total_ms", "engine_time_ms", "precomputation_ms",
        ])
        for (run_label, query, mode, sf), metric in sorted(stats.items(), key=lambda item: (item[0][0], natural_key(item[0][1]), item[0][2], item[0][3])):
            service_avg_ms = metric.average(metric.service_values or metric.values)
            writer.writerow([
                run_label,
                query,
                mode,
                sf,
                metric.count,
                f"{service_avg_ms * metric.count / 1000.0:.6f}",
                f"{service_avg_ms:.3f}",
                f"{metric.average(metric.cuda_values):.3f}",
                f"{service_avg_ms:.3f}",
                f"{metric.average(metric.engine_values):.3f}",
                f"{metric.average(metric.precompute_values):.3f}",
            ])


def write_benchmark_summary(stats: Dict[Tuple[str, str, str, str], MetricStats], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "run_label", "query", "mode", "sf", "num_params",
            "end_to_end_total_s", "end_to_end_avg_ms",
            "service_total_s", "service_avg_ms", "avg_per_query_ms",
            "engine_time_ms", "cuda_total_ms", "precomputation_ms",
        ])
        for (run_label, query, mode, sf), metric in sorted(stats.items(), key=lambda item: (item[0][0], natural_key(item[0][1]), item[0][2], item[0][3])):
            service_values = metric.service_values or metric.values
            end_to_end_values = metric.end_to_end_values
            service_avg_ms = metric.average(service_values)
            end_to_end_avg_ms = metric.average(end_to_end_values)
            writer.writerow([
                run_label,
                query,
                mode,
                sf,
                metric.count,
                f"{sum(end_to_end_values) / 1000.0:.6f}" if end_to_end_values else "",
                f"{end_to_end_avg_ms:.3f}" if end_to_end_values else "",
                f"{sum(service_values) / 1000.0:.6f}",
                f"{service_avg_ms:.3f}",
                f"{service_avg_ms:.3f}",
                f"{metric.average(metric.engine_values):.3f}",
                f"{metric.average(metric.cuda_values):.3f}",
                f"{metric.average(metric.precompute_values):.3f}",
            ])


def build_query_pivot(stats: Dict[Tuple[str, str, str, str], MetricStats],
                      precision: int,
                      metric_name: str = "values") -> List[Tuple[str, List[str]]]:
    values: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for (_, query, mode, _), metric in stats.items():
        metric_values = getattr(metric, metric_name)
        values[query][mode].extend(metric_values)

    rows = []
    for query in sorted(values.keys(), key=natural_key):
        row = []
        for mode in ("CPU", "AUTO", "GPU"):
            mode_values = values[query].get(mode, [])
            if not mode_values:
                row.append("")
            else:
                row.append(f"{sum(mode_values) / len(mode_values):.{precision}f}")
        rows.append((query, row))
    return rows


def write_query_pivot(stats: Dict[Tuple[str, str, str, str], MetricStats],
                      output_path: Optional[Path],
                      precision: int,
                      metric_name: str = "values") -> None:
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    handle = sys.stdout if output_path is None else output_path.open("w", newline="")
    with handle:
        writer = csv.writer(handle)
        writer.writerow(["Query", "CPU", "Auto", "GPU"])
        for query, row in build_query_pivot(stats, precision, metric_name):
            writer.writerow([query] + row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate GLAP benchmark timings-breakdown.csv files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--root", required=True, help="Root containing benchmark output-sf*/mode/query folders.")
    parser.add_argument("--summary-output", help="Optional normalized summary.csv output.")
    parser.add_argument("--query-output", help="Optional service Query,CPU,Auto,GPU pivot output.")
    parser.add_argument("--end-to-end-output", help="Optional end-to-end Query,CPU,Auto,GPU pivot output.")
    parser.add_argument("--profile", choices=["service", "benchmark"], default="service", help="Summary schema to write.")
    parser.add_argument("--metric-field", default="service_total_ms", help="Breakdown metric to average.")
    parser.add_argument("--include-warmup", action="store_true", help="Include timings-breakdown-warmup.csv files.")
    parser.add_argument("--sf", default="", help="Fallback SF when it cannot be inferred from the path.")
    parser.add_argument("--precision", type=int, default=3, help="Decimal places in pivot output.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    if not root.exists():
        sys.exit(f"Root path not found: {root}")

    try:
        stats = collect_breakdown(root, args.metric_field, args.include_warmup, args.sf)
    except ValueError as exc:
        sys.exit(str(exc))

    if not stats:
        sys.exit(f"No breakdown rows found under {root}")

    if args.summary_output:
        if args.profile == "benchmark":
            write_benchmark_summary(stats, Path(args.summary_output))
        else:
            write_service_summary(stats, Path(args.summary_output))
    if args.query_output:
        write_query_pivot(stats, Path(args.query_output), args.precision, "service_values")
    if args.end_to_end_output:
        write_query_pivot(stats, Path(args.end_to_end_output), args.precision, "end_to_end_values")
    if not args.summary_output and not args.query_output and not args.end_to_end_output:
        write_query_pivot(stats, None, args.precision)


if __name__ == "__main__":
    main()
