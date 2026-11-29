#!/usr/bin/env python3
"""Summarize GLAP-Auto and TenGraph end-to-end benchmark results."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


SUPPORTED_VARIANTS = {
    "1",
    "2a",
    "2b",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8a",
    "8b",
    "9",
    "11",
    "12",
    "13",
    "14a",
    "14b",
    "16a",
    "16b",
    "17",
    "18",
}


def _percentile(values, percentile):
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _system_name(tool):
    if tool == "GLAP":
        return "GLAP-Auto"
    return tool


def read_timings(root, statuses=()):
    records = []
    success_indices = defaultdict(list)
    for row in statuses:
        if row["status"] == "success":
            success_indices[
                (row["system"], row["sf"], row["q"])
            ].append(row["param_index"])
    for indices in success_indices.values():
        indices.sort()
    success_cursors = Counter()
    fallback_indices = Counter()
    for path in sorted(Path(root).rglob("timings.csv")):
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle, delimiter="|"):
                query = row["q"]
                if (
                    query not in SUPPORTED_VARIANTS
                    or "precomputation" in query
                    or query == "reads"
                ):
                    continue
                system = _system_name(row["tool"])
                key = (system, row["sf"], query)
                cursor = success_cursors[key]
                if key in success_indices:
                    if cursor >= len(success_indices[key]):
                        raise ValueError(
                            f"more timing rows than successful statuses for {key}"
                        )
                    parameter_index = success_indices[key][cursor]
                    success_cursors[key] += 1
                else:
                    parameter_index = fallback_indices[key]
                    fallback_indices[key] += 1
                records.append(
                    {
                        "system": system,
                        "sf": row["sf"],
                        "q": query,
                        "param_index": parameter_index,
                        "parameters": row["parameters"],
                        "end_to_end_ms": float(row["time"]) * 1000.0,
                        "status": "success",
                    }
                )
    return records


def read_statuses(root):
    statuses = []
    for path in sorted(Path(root).rglob("status.csv")):
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle, delimiter="|"):
                if row["q"] not in SUPPORTED_VARIANTS:
                    continue
                statuses.append(
                    {
                        "system": _system_name(row["tool"]),
                        "sf": row["sf"],
                        "q": row["q"],
                        "param_index": int(row["param_index"]),
                        "status": row["status"],
                        "error": row["error"],
                    }
                )
    return statuses


def read_precomputations(root):
    records = []
    for path in sorted(Path(root).rglob("timings.csv")):
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle, delimiter="|"):
                if "precomputation" not in row["q"]:
                    continue
                variant = row["q"]
                if variant.startswith("q"):
                    variant = variant[1:]
                suffix = "precomputation"
                if variant.endswith(suffix):
                    variant = variant[: -len(suffix)]
                if variant not in SUPPORTED_VARIANTS:
                    continue
                records.append(
                    {
                        "system": _system_name(row["tool"]),
                        "sf": row["sf"],
                        "q": row["q"],
                        "precomputation_ms": float(row["time"]) * 1000.0,
                    }
                )
    return records


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--glap-root", required=True)
    parser.add_argument("--tengraph-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-parameters", type=int, default=30)
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    statuses = read_statuses(args.glap_root) + read_statuses(args.tengraph_root)
    records = read_timings(
        args.glap_root, statuses
    ) + read_timings(args.tengraph_root, statuses)
    precomputations = read_precomputations(
        args.glap_root
    ) + read_precomputations(args.tengraph_root)
    write_csv(
        output / "precomputation.csv",
        ["system", "sf", "q", "precomputation_ms"],
        precomputations,
    )

    status_lookup = {
        (
            row["system"],
            row["sf"],
            row["q"],
            row["param_index"],
        ): row
        for row in statuses
    }
    for row in records:
        status = status_lookup.get(
            (
                row["system"],
                row["sf"],
                row["q"],
                row["param_index"],
            )
        )
        if status is not None:
            row["status"] = status["status"]

    write_csv(
        output / "raw.csv",
        [
            "system",
            "sf",
            "q",
            "param_index",
            "parameters",
            "end_to_end_ms",
            "status",
        ],
        records,
    )

    grouped = defaultdict(list)
    for row in records:
        if row["status"] == "success":
            grouped[(row["system"], row["sf"], row["q"])].append(
                row["end_to_end_ms"]
            )
    per_query = []
    for (system, sf, query), values in sorted(grouped.items()):
        per_query.append(
            {
                "system": system,
                "sf": sf,
                "q": query,
                "success_count": len(values),
                "mean_ms": statistics.fmean(values),
                "median_ms": statistics.median(values),
                "p95_ms": _percentile(values, 0.95),
            }
        )
    write_csv(
        output / "per_query.csv",
        [
            "system",
            "sf",
            "q",
            "success_count",
            "mean_ms",
            "median_ms",
            "p95_ms",
        ],
        per_query,
    )

    coverage_counts = Counter(
        (
            row["system"],
            row["sf"],
            row["q"],
            row["status"],
        )
        for row in statuses
    )
    status_keys = {
        (
            row["system"],
            row["sf"],
            row["q"],
            row["param_index"],
        )
        for row in statuses
    }
    for row in records:
        key = (
            row["system"],
            row["sf"],
            row["q"],
            row["param_index"],
        )
        if key not in status_keys:
            coverage_counts[
                (
                    row["system"],
                    row["sf"],
                    row["q"],
                    row["status"],
                )
            ] += 1
    coverage = [
        {
            "system": system,
            "sf": sf,
            "q": query,
            "status": status,
            "count": count,
        }
        for (system, sf, query, status), count in sorted(
            coverage_counts.items()
        )
    ]
    write_csv(
        output / "coverage.csv",
        ["system", "sf", "q", "status", "count"],
        coverage,
    )

    means = {
        (row["system"], row["sf"], row["q"]): row
        for row in per_query
    }
    comparisons = []
    ratios = defaultdict(list)
    wins = Counter()
    totals = Counter()
    scale_factors = sorted({row["sf"] for row in per_query})
    for sf in scale_factors:
        for system in ("TenGraph-CPU", "TenGraph-GPU"):
            keys = sorted(
                {
                    query
                    for candidate_system, candidate_sf, query in means
                    if candidate_system == system and candidate_sf == sf
                }
            )
            for query in keys:
                glap = means.get(("GLAP-Auto", sf, query))
                baseline = means.get((system, sf, query))
                if glap is None or baseline is None:
                    continue
                if (
                    glap["success_count"] != args.expected_parameters
                    or baseline["success_count"] != args.expected_parameters
                ):
                    continue
                speedup = baseline["mean_ms"] / glap["mean_ms"]
                comparisons.append(
                    {
                        "sf": sf,
                        "q": query,
                        "baseline": system,
                        "glap_auto_mean_ms": glap["mean_ms"],
                        "baseline_mean_ms": baseline["mean_ms"],
                        "glap_speedup": speedup,
                        "winner": (
                            "GLAP-Auto" if speedup > 1.0 else system
                        ),
                    }
                )
                key = (sf, system)
                ratios[key].append(speedup)
                totals[key] += 1
                if speedup > 1.0:
                    wins[key] += 1
    write_csv(
        output / "comparison.csv",
        [
            "sf",
            "q",
            "baseline",
            "glap_auto_mean_ms",
            "baseline_mean_ms",
            "glap_speedup",
            "winner",
        ],
        comparisons,
    )

    summary = {
        "metric": "end_to_end_ms",
        "implementation": "TenGraph reproduction",
        "expected_parameters_per_query": args.expected_parameters,
        "comparisons": {},
    }
    for key, values in sorted(ratios.items()):
        sf, system = key
        summary["comparisons"][f"sf{sf}:{system}"] = {
            "common_success_queries": len(values),
            "geometric_mean_glap_speedup": math.exp(
                statistics.fmean(math.log(value) for value in values)
            ),
            "glap_win_count": wins[key],
            "glap_win_rate": wins[key] / totals[key],
        }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
