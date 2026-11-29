#!/usr/bin/env python3
"""Validate construction measurements and summarize their share of ingestion."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence


NUMERIC_FIELDS = (
    "csv_parse_s",
    "range_build_s",
    "other_ingestion_s",
    "total_s",
    "vertex_count",
    "edge_count",
)
REQUIRED_FIELDS = {
    "sf",
    "trial",
    "mode",
    "run_order",
    *NUMERIC_FIELDS,
    "status",
    "commit",
}


def parse_csv_list(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def sample_std(values: Sequence[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path} is missing a header row")
        missing = REQUIRED_FIELDS - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{path} missing column(s): {', '.join(sorted(missing))}")
        # Legacy comparison rows remain in the archive but do not enter statistics.
        return [row for row in reader if row["mode"] != "without_range"]


def numeric(row: Dict[str, str], field: str) -> float:
    try:
        value = float(row[field])
    except (KeyError, ValueError) as exc:
        raise ValueError(
            f"Invalid {field} for sf={row.get('sf')} trial={row.get('trial')} mode={row.get('mode')}"
        ) from exc
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(
            f"Non-finite or negative {field} for sf={row.get('sf')} trial={row.get('trial')} mode={row.get('mode')}"
        )
    return value


def integer(row: Dict[str, str], field: str) -> int:
    try:
        return int(row[field])
    except (KeyError, ValueError) as exc:
        raise ValueError(
            f"Invalid {field} for sf={row.get('sf')} trial={row.get('trial')} mode={row.get('mode')}"
        ) from exc


def validate_rows(rows: Sequence[Dict[str, str]], scale_factors: Sequence[str], trials: int) -> None:
    expected_keys = {
        (sf, str(trial), "with_range")
        for sf in scale_factors
        for trial in range(1, trials + 1)
    }
    observed_keys = set()
    commits = set()
    run_orders = []

    for row in rows:
        key = (row["sf"], row["trial"], row["mode"])
        if key in observed_keys:
            raise ValueError(f"Duplicate raw measurement: sf={key[0]} trial={key[1]} mode={key[2]}")
        observed_keys.add(key)
        run_orders.append(integer(row, "run_order"))

        if row["status"] != "success":
            raise ValueError(f"Unsuccessful raw measurement: sf={key[0]} trial={key[1]} mode={key[2]}")
        commits.add(row["commit"])
        values = {field: numeric(row, field) for field in NUMERIC_FIELDS}
        if row["mode"] == "with_range" and not 0.0 < values["range_build_s"] <= values["total_s"]:
            raise ValueError(f"Invalid construction or total ingestion time: sf={key[0]} trial={key[1]}")

        decomposition = values["csv_parse_s"] + values["range_build_s"] + values["other_ingestion_s"]
        if abs(values["total_s"] - decomposition) > 5e-7:
            raise ValueError(f"Timing decomposition does not close: sf={key[0]} trial={key[1]} mode={key[2]}")

    missing = expected_keys - observed_keys
    unexpected = observed_keys - expected_keys
    if missing:
        raise ValueError(f"Missing raw measurement(s): {sorted(missing)}")
    if unexpected:
        raise ValueError(f"Unexpected raw measurement(s): {sorted(unexpected)}")
    if len(commits) != 1:
        raise ValueError(f"Raw measurements contain multiple commit identifiers: {sorted(commits)}")
    # Archived paired runs have gaps after excluding the legacy comparison rows.
    if any(order < 1 for order in run_orders) or len(run_orders) != len(set(run_orders)):
        raise ValueError("Run orders must be distinct positive integers")

    for sf in scale_factors:
        sf_rows = [row for row in rows if row["sf"] == sf]
        vertex_counts = {row["vertex_count"] for row in sf_rows}
        edge_counts = {row["edge_count"] for row in sf_rows}
        if len(vertex_counts) != 1 or len(edge_counts) != 1:
            raise ValueError(f"Graph cardinalities differ across trials for SF{sf}")


def values(rows: Iterable[Dict[str, str]], field: str) -> List[float]:
    return [float(row[field]) for row in rows]


def summarize(rows: Sequence[Dict[str, str]], scale_factors: Sequence[str], trials: int) -> List[List[str]]:
    summary: List[List[str]] = []
    for sf in scale_factors:
        with_rows = [row for row in rows if row["sf"] == sf and row["mode"] == "with_range"]

        base = values(with_rows, "csv_parse_s")
        range_build = values(with_rows, "range_build_s")
        total_with = values(with_rows, "total_s")
        other_with = values(with_rows, "other_ingestion_s")

        mean_total_with = statistics.mean(total_with)
        mean_range_build = statistics.mean(range_build)
        range_build_share_pct = 100.0 * mean_range_build / mean_total_with

        metrics = (
            statistics.mean(base),
            sample_std(base),
            mean_range_build,
            sample_std(range_build),
            mean_total_with,
            sample_std(total_with),
            statistics.mean(other_with),
            sample_std(other_with),
            range_build_share_pct,
        )
        summary.append([sf, str(trials), *[f"{metric:.9f}" for metric in metrics]])
    return summary


def write_summary(path: Path, rows: Sequence[Sequence[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "sf",
                "n_per_mode",
                "base_load_mean_s",
                "base_load_std_s",
                "range_build_mean_s",
                "range_build_std_s",
                "total_with_range_mean_s",
                "total_with_range_std_s",
                "other_with_range_mean_s",
                "other_with_range_std_s",
                "range_build_share_pct",
            ]
        )
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Raw ingestion CSV.")
    parser.add_argument("--output", required=True, help="Summary CSV to create.")
    parser.add_argument("--scale-factors", default="10,30,100", help="Expected comma-separated SF values.")
    parser.add_argument("--trials", type=int, default=3, help="Expected construction trials per SF.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scale_factors = parse_csv_list(args.scale_factors)
    if not scale_factors:
        sys.exit("No scale factors selected")
    if args.trials < 1:
        sys.exit("--trials must be positive")

    try:
        rows = read_rows(Path(args.input))
        validate_rows(rows, scale_factors, args.trials)
        summary = summarize(rows, scale_factors, args.trials)
        write_summary(Path(args.output), summary)
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))

    print(f"Wrote {len(summary)} summary row(s) to {args.output}")


if __name__ == "__main__":
    main()
