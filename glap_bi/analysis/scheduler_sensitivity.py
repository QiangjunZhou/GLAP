#!/usr/bin/env python3
"""Validate and summarize the scheduler traversal-threshold sweep."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import socket
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple


QUERY_VARIANTS = [
    "1", "2a", "2b", "3", "4", "5", "6", "7", "8a", "8b", "9",
    "10a", "10b", "11", "12", "13", "14a", "14b", "15a", "15b",
    "16a", "16b", "17", "18", "19a", "19b", "20a", "20b",
]
PLACEMENT_FIELDS = {
    "query", "mode", "sf", "param_index", "op_type", "cpu_count", "gpu_count", "total_count",
}
TIMING_FIELDS = {"q", "end_to_end_ms", "service_total_ms"}


@dataclass(frozen=True)
class PlacementKey:
    query: str
    param_index: int
    op_type: str


@dataclass
class ThresholdData:
    threshold: int
    latencies: Dict[str, List[float]]
    service_latencies: Dict[str, List[float]]
    result_hashes: Dict[str, List[str]]
    placements: Dict[PlacementKey, Tuple[int, int, int]]


def natural_key(text: str) -> List[object]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", text) if part]


def canonicalize(value: object) -> object:
    if isinstance(value, dict):
        return {key: canonicalize(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [canonicalize(item) for item in value]
    return value


def parse_result_cell(cell: str) -> object:
    stripped = cell.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        return json.loads(stripped)
    return stripped


def result_digest(line: str) -> str:
    prefix = line.rstrip("\r\n").split("|", 2)
    if len(prefix) != 3:
        raise ValueError(f"Malformed result row with {len(prefix)} prefix fields")

    decoder = json.JSONDecoder()
    payload = prefix[2].lstrip()
    params, params_end = decoder.raw_decode(payload)
    remainder = payload[params_end:].lstrip()
    if not remainder.startswith("|"):
        raise ValueError("Malformed result row: missing parameter/result separator")
    result_text = remainder[1:].lstrip()
    result, result_end = decoder.raw_decode(result_text)
    if result_text[result_end:].strip():
        raise ValueError("Malformed result row: trailing content after result JSON")

    values = [parse_result_cell(prefix[0]), parse_result_cell(prefix[1]), params, result]
    payload = json.dumps(canonicalize(values), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_timing_file(path: Path, query_variant: str, field: str) -> List[float]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="|")
        if reader.fieldnames is None:
            raise ValueError(f"{path} is missing a header")
        missing = TIMING_FIELDS.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
        values = [
            float(row[field])
            for row in reader
            if (row.get("q") or "").strip() == query_variant and (row.get(field) or "").strip()
        ]
    return values


def read_result_file(path: Path) -> List[str]:
    with path.open(encoding="utf-8") as handle:
        return [result_digest(line) for line in handle if line.strip()]


def parse_count(row: Mapping[str, str], field: str, path: Path) -> int:
    try:
        return int((row.get(field) or "").strip())
    except ValueError as error:
        raise ValueError(f"Invalid {field} in {path}: {row.get(field)!r}") from error


def read_placement_file(path: Path, expected_mode: str, expected_sf: str) -> Dict[PlacementKey, Tuple[int, int, int]]:
    placements: Dict[PlacementKey, Tuple[int, int, int]] = {}
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path} is missing a header")
        missing = PLACEMENT_FIELDS.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            if (row.get("mode") or "").strip().lower() != expected_mode.lower():
                continue
            if (row.get("sf") or "").strip() != expected_sf:
                continue
            query = (row.get("query") or "").strip()
            op_type = (row.get("op_type") or "").strip()
            param_index = parse_count(row, "param_index", path)
            cpu_count = parse_count(row, "cpu_count", path)
            gpu_count = parse_count(row, "gpu_count", path)
            total_count = parse_count(row, "total_count", path)
            if cpu_count < 0 or gpu_count < 0 or total_count < 0 or cpu_count + gpu_count != total_count:
                raise ValueError(f"Invalid placement counts in {path}: {row}")
            key = PlacementKey(query=query, param_index=param_index, op_type=op_type)
            if key in placements:
                raise ValueError(f"Duplicate placement row in {path}: {key}")
            placements[key] = (cpu_count, gpu_count, total_count)
    if not placements:
        raise ValueError(f"No matching placement rows in {path}")
    return placements


def load_threshold(root: Path, threshold: int, sf: str, mode: str, queries: Sequence[str], expected_params: int) -> ThresholdData:
    case_root = root / f"tau_{threshold}" / f"output-sf{sf}" / mode.lower()
    latencies: Dict[str, List[float]] = {}
    service_latencies: Dict[str, List[float]] = {}
    result_hashes: Dict[str, List[str]] = {}
    placements: Dict[PlacementKey, Tuple[int, int, int]] = {}

    for query_variant in queries:
        query_root = case_root / query_variant
        timing_path = query_root / "timings-breakdown.csv"
        result_path = query_root / "results.csv"
        placement_path = query_root / "service" / "placement_summary.csv"
        for path in (timing_path, result_path, placement_path):
            if not path.exists():
                raise ValueError(f"Missing scheduler-sensitivity output: {path}")

        query_latencies = read_timing_file(timing_path, query_variant, "end_to_end_ms")
        query_service_latencies = read_timing_file(timing_path, query_variant, "service_total_ms")
        query_hashes = read_result_file(result_path)
        if len(query_latencies) != expected_params:
            raise ValueError(f"BI{query_variant} tau={threshold} has {len(query_latencies)} timings, expected {expected_params}")
        if len(query_hashes) != expected_params:
            raise ValueError(f"BI{query_variant} tau={threshold} has {len(query_hashes)} results, expected {expected_params}")
        if len(query_service_latencies) != expected_params:
            raise ValueError(
                f"BI{query_variant} tau={threshold} has {len(query_service_latencies)} service timings, "
                f"expected {expected_params}"
            )
        latencies[query_variant] = query_latencies
        service_latencies[query_variant] = query_service_latencies
        result_hashes[query_variant] = query_hashes

        query_placements = read_placement_file(placement_path, mode, sf)
        expected_query_name = f"BI{query_variant}"
        unexpected = [key for key in query_placements if key.query != expected_query_name]
        if unexpected:
            raise ValueError(f"Unexpected query in {placement_path}: {unexpected[0].query}")
        observed_params = {key.param_index for key in query_placements}
        unexpected_params = observed_params.difference(range(expected_params))
        if unexpected_params:
            raise ValueError(
                f"BI{query_variant} tau={threshold} has out-of-range placement parameters: "
                f"{sorted(unexpected_params)}"
            )
        overlap = set(placements).intersection(query_placements)
        if overlap:
            raise ValueError(f"Duplicate placement key across files: {next(iter(overlap))}")
        placements.update(query_placements)

    return ThresholdData(
        threshold=threshold,
        latencies=latencies,
        service_latencies=service_latencies,
        result_hashes=result_hashes,
        placements=placements,
    )


def geometric_mean(values: Iterable[float]) -> float:
    positive = list(values)
    if not positive or any(value <= 0.0 or not math.isfinite(value) for value in positive):
        raise ValueError("Geometric mean requires finite positive values")
    return math.exp(sum(math.log(value) for value in positive) / len(positive))


def compare_results(reference: ThresholdData, candidate: ThresholdData) -> Tuple[int, List[Dict[str, object]]]:
    mismatches = 0
    rows: List[Dict[str, object]] = []
    for query in sorted(reference.result_hashes, key=natural_key):
        reference_hashes = reference.result_hashes[query]
        candidate_hashes = candidate.result_hashes.get(query, [])
        query_mismatches = sum(
            left != right for left, right in zip(reference_hashes, candidate_hashes)
        ) + abs(len(reference_hashes) - len(candidate_hashes))
        mismatches += query_mismatches
        rows.append(
            {
                "tau": candidate.threshold,
                "query": f"BI{query}",
                "num_results": len(candidate_hashes),
                "result_mismatches_vs_tau_100": query_mismatches,
                "status": "ok" if query_mismatches == 0 else "mismatch",
            }
        )
    return mismatches, rows


def compare_placement_counts(reference: ThresholdData, candidate: ThresholdData) -> Tuple[int, List[Dict[str, object]]]:
    if set(reference.placements) != set(candidate.placements):
        missing = set(reference.placements).difference(candidate.placements)
        extra = set(candidate.placements).difference(reference.placements)
        raise ValueError(f"Placement key mismatch for tau={candidate.threshold}: missing={len(missing)}, extra={len(extra)}")

    changed = 0
    rows: List[Dict[str, object]] = []
    for key in sorted(reference.placements, key=lambda item: (natural_key(item.query), item.param_index, natural_key(item.op_type))):
        ref_cpu, ref_gpu, ref_total = reference.placements[key]
        cpu, gpu, total = candidate.placements[key]
        if total != ref_total:
            raise ValueError(f"Placement total changed for tau={candidate.threshold}, {key}: {total} != {ref_total}")
        gpu_delta = gpu - ref_gpu
        absolute_gpu_count_delta = abs(gpu_delta)
        changed += absolute_gpu_count_delta
        if absolute_gpu_count_delta:
            rows.append(
                {
                    "tau": candidate.threshold,
                    "query": key.query,
                    "param_index": key.param_index,
                    "op_type": key.op_type,
                    "cpu_count": cpu,
                    "gpu_count": gpu,
                    "total_count": total,
                    "cpu_delta_vs_tau_100": cpu - ref_cpu,
                    "gpu_delta_vs_tau_100": gpu_delta,
                    "absolute_gpu_count_delta": absolute_gpu_count_delta,
                }
            )
    return changed, rows


def write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(data: Mapping[int, ThresholdData], default_threshold: int) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]]]:
    reference = data[default_threshold]
    latency_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []
    validation_rows: List[Dict[str, object]] = []
    placement_change_rows: List[Dict[str, object]] = []

    for threshold in sorted(data):
        candidate = data[threshold]
        ratios: List[float] = []
        service_ratios: List[float] = []
        worst_query = ""
        worst_ratio = -math.inf
        worst_service_query = ""
        worst_service_ratio = -math.inf
        for query in sorted(reference.latencies, key=natural_key):
            baseline_ms = sum(reference.latencies[query]) / len(reference.latencies[query])
            candidate_ms = sum(candidate.latencies[query]) / len(candidate.latencies[query])
            normalized = candidate_ms / baseline_ms
            baseline_service_ms = sum(reference.service_latencies[query]) / len(reference.service_latencies[query])
            candidate_service_ms = sum(candidate.service_latencies[query]) / len(candidate.service_latencies[query])
            normalized_service = candidate_service_ms / baseline_service_ms
            ratios.append(normalized)
            service_ratios.append(normalized_service)
            if normalized > worst_ratio:
                worst_ratio = normalized
                worst_query = f"BI{query}"
            if normalized_service > worst_service_ratio:
                worst_service_ratio = normalized_service
                worst_service_query = f"BI{query}"
            latency_rows.append(
                {
                    "tau": threshold,
                    "query": f"BI{query}",
                    "num_params": len(candidate.latencies[query]),
                    "mean_end_to_end_ms": f"{candidate_ms:.6f}",
                    "normalized_latency_vs_tau_100": f"{normalized:.9f}",
                    "regression_pct_vs_tau_100": f"{(normalized - 1.0) * 100.0:.6f}",
                    "mean_service_ms": f"{candidate_service_ms:.6f}",
                    "normalized_service_latency_vs_tau_100": f"{normalized_service:.9f}",
                    "service_regression_pct_vs_tau_100": f"{(normalized_service - 1.0) * 100.0:.6f}",
                }
            )

        mismatches, threshold_validation = compare_results(reference, candidate)
        changed, threshold_changes = compare_placement_counts(reference, candidate)
        validation_rows.extend(threshold_validation)
        placement_change_rows.extend(threshold_changes)
        gm_normalized = geometric_mean(ratios)
        gm_service_normalized = geometric_mean(service_ratios)
        summary_rows.append(
            {
                "tau": threshold,
                "num_queries": len(ratios),
                "num_measurements": sum(len(values) for values in candidate.latencies.values()),
                "geomean_normalized_latency_vs_tau_100": f"{gm_normalized:.9f}",
                "geomean_speedup_vs_tau_100": f"{1.0 / gm_normalized:.9f}",
                "worst_query": worst_query,
                "worst_regression_pct_vs_tau_100": f"{(worst_ratio - 1.0) * 100.0:.6f}",
                "geomean_normalized_service_latency_vs_tau_100": f"{gm_service_normalized:.9f}",
                "worst_service_query": worst_service_query,
                "worst_service_regression_pct_vs_tau_100": f"{(worst_service_ratio - 1.0) * 100.0:.6f}",
                "changed_gpu_placement_count_deltas": changed,
                "result_mismatches": mismatches,
            }
        )

    return latency_rows, summary_rows, validation_rows, placement_change_rows


def aggregate_placements(data: Mapping[int, ThresholdData]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for threshold in sorted(data):
        totals: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0])
        for key, (cpu, gpu, total) in data[threshold].placements.items():
            values = totals[key.op_type]
            values[0] += cpu
            values[1] += gpu
            values[2] += total
        for op_type in sorted(totals, key=natural_key):
            cpu, gpu, total = totals[op_type]
            rows.append(
                {
                    "tau": threshold,
                    "op_type": op_type,
                    "cpu_count": cpu,
                    "gpu_count": gpu,
                    "total_count": total,
                    "gpu_ratio": f"{gpu / total:.9f}",
                }
            )
    return rows


def command_output(command: Sequence[str]) -> str:
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def write_manifest(path: Path, args: argparse.Namespace) -> None:
    manifest = {
        "analysis": "scheduler traversal-threshold sensitivity",
        "root": str(args.root.resolve()),
        "sf": args.sf,
        "mode": args.mode,
        "thresholds": args.thresholds,
        "default_threshold": args.default_threshold,
        "execution_order": [
            {
                "query": f"BI{query}",
                "thresholds": args.thresholds[index % len(args.thresholds):]
                + args.thresholds[:index % len(args.thresholds)],
            }
            for index, query in enumerate(args.queries)
        ],
        "expected_queries": len(args.queries),
        "expected_parameters_per_query": args.expected_params,
        "timing_scope": ["end_to_end_ms", "service_total_ms"],
        "hostname": socket.gethostname(),
        "git_commit": command_output(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(command_output(["git", "status", "--porcelain"])),
        "analysis_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "gpu": command_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]),
    }
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sf", default="10")
    parser.add_argument("--mode", default="auto")
    parser.add_argument("--thresholds", type=int, nargs="+", default=[50, 100, 200])
    parser.add_argument("--default-threshold", type=int, default=100)
    parser.add_argument("--queries", nargs="+", default=QUERY_VARIANTS)
    parser.add_argument("--expected-params", type=int, default=30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.default_threshold not in args.thresholds:
        sys.exit("Default threshold must be included in --thresholds")
    try:
        data = {
            threshold: load_threshold(args.root, threshold, args.sf, args.mode, args.queries, args.expected_params)
            for threshold in args.thresholds
        }
        latency_rows, summary_rows, validation_rows, placement_change_rows = summarize(data, args.default_threshold)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        sys.exit(str(error))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        args.output_dir / "query_latency.csv",
        [
            "tau", "query", "num_params", "mean_end_to_end_ms", "normalized_latency_vs_tau_100",
            "regression_pct_vs_tau_100", "mean_service_ms", "normalized_service_latency_vs_tau_100",
            "service_regression_pct_vs_tau_100",
        ],
        latency_rows,
    )
    write_csv(
        args.output_dir / "summary.csv",
        [
            "tau", "num_queries", "num_measurements", "geomean_normalized_latency_vs_tau_100",
            "geomean_speedup_vs_tau_100", "worst_query", "worst_regression_pct_vs_tau_100",
            "geomean_normalized_service_latency_vs_tau_100", "worst_service_query",
            "worst_service_regression_pct_vs_tau_100",
            "changed_gpu_placement_count_deltas", "result_mismatches",
        ],
        summary_rows,
    )
    write_csv(
        args.output_dir / "validation.csv",
        ["tau", "query", "num_results", "result_mismatches_vs_tau_100", "status"],
        validation_rows,
    )
    write_csv(
        args.output_dir / "placement.csv",
        ["tau", "op_type", "cpu_count", "gpu_count", "total_count", "gpu_ratio"],
        aggregate_placements(data),
    )
    write_csv(
        args.output_dir / "placement_changes.csv",
        [
            "tau", "query", "param_index", "op_type", "cpu_count", "gpu_count", "total_count",
            "cpu_delta_vs_tau_100", "gpu_delta_vs_tau_100", "absolute_gpu_count_delta",
        ],
        placement_change_rows,
    )
    write_manifest(args.output_dir / "environment.json", args)

    if any(int(row["result_mismatches"]) != 0 for row in summary_rows):
        sys.exit("Scheduler-sensitivity result validation failed")


if __name__ == "__main__":
    main()
