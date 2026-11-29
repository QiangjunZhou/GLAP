"""Write GLAP-compatible summaries from TenGraph benchmark artifacts."""

from __future__ import annotations

import csv
import math
import re
from collections import Counter
from pathlib import Path


SUMMARY_FIELDS = [
    "run_label", "query", "mode", "sf", "num_params",
    "end_to_end_total_s", "end_to_end_avg_ms",
    "service_total_s", "service_avg_ms", "avg_per_query_ms",
    "engine_time_ms", "cuda_total_ms", "precomputation_ms",
]
COVERAGE_FIELDS = ["system", "sf", "q", "status", "count"]
METRICS = [
    "end_to_end_ms", "service_total_ms", "engine_time_ms",
    "cuda_total_ms", "precomputation_ms",
]


def _read_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="|"))


def _query_key(directory):
    return [int(part) if part.isdigit() else part
            for part in re.split(r"(\d+)", str(directory))]


def write_benchmark_summary(root: Path, expected_parameters: int = 30):
    """Summarize measured passes only; warmup files never enter averages."""
    root = Path(root)
    if expected_parameters < 1:
        raise ValueError("expected_parameters must be positive")
    directories = sorted(
        {path.parent for pattern in ("status.csv", "timings-breakdown.csv")
         for path in root.rglob(pattern)},
        key=_query_key,
    )
    if not directories:
        raise ValueError(f"no measured benchmark artifacts below {root}")

    summaries = []
    coverage = []
    for directory in directories:
        variant = directory.name
        mode = directory.parent.name
        sf_dir = directory.parent.parent.name
        if mode not in {"cpu", "gpu"} or not sf_dir.startswith("output-sf"):
            raise ValueError(f"unexpected benchmark directory: {directory}")
        sf = sf_dir[len("output-sf"):]
        system = f"TenGraph-{mode.upper()}"
        statuses = _read_rows(directory / "status.csv")
        timings = [row for row in _read_rows(directory / "timings-breakdown.csv")
                   if row["q"] == variant]
        indices = set()
        counts = Counter()
        for row in statuses:
            index = int(row["param_index"])
            if (row["tool"], row["sf"], row["q"]) != (system, sf, variant):
                raise ValueError(f"status identity mismatch in {directory}")
            if index < 0 or index in indices:
                raise ValueError(f"invalid or duplicate parameter index in {directory}")
            indices.add(index)
            counts[row["status"]] += 1
        count = counts["success"]
        if count != len(timings):
            raise ValueError(f"successful status/timing count mismatch in {directory}")
        values = {field: [] for field in METRICS}
        for row in timings:
            if (row["tool"], row["sf"]) != (system, sf):
                raise ValueError(f"timing identity mismatch in {directory}")
            for field in METRICS:
                value = float(row[field])
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"invalid {field} in {directory}")
                values[field].append(value)

        summary = dict.fromkeys(SUMMARY_FIELDS, "")
        summary.update(run_label="default", query=f"BI{variant}",
                       mode=mode.upper(), sf=sf, num_params=count)
        if count:
            for source, total, average in (
                ("end_to_end_ms", "end_to_end_total_s", "end_to_end_avg_ms"),
                ("service_total_ms", "service_total_s", "service_avg_ms"),
            ):
                value_sum = sum(values[source])
                summary[total] = f"{value_sum / 1000:.6f}"
                summary[average] = f"{value_sum / count:.3f}"
            summary["avg_per_query_ms"] = summary["service_avg_ms"]
            for field in ("engine_time_ms", "cuda_total_ms", "precomputation_ms"):
                summary[field] = f"{sum(values[field]) / count:.3f}"
        summaries.append(summary)
        missing = len(set(range(expected_parameters)) - indices)
        if missing:
            counts["missing"] = missing
        coverage.extend(
            dict(system=system, sf=sf, q=variant, status=status, count=number)
            for status, number in sorted(counts.items())
        )

    summaries.sort(key=lambda row: (_query_key(row["query"]), row["mode"], row["sf"]))
    for name, fields, rows in (
        ("summary.csv", SUMMARY_FIELDS, summaries),
        ("coverage.csv", COVERAGE_FIELDS, coverage),
    ):
        with (root / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    return root / "summary.csv"
