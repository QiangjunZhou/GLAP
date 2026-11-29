#!/usr/bin/env python3
"""Generate the public CSV tables for hardware analysis."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple

from placement_summary import PlacementStats, aggregate_placement, operation_rows


GLAP_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_ROOT = GLAP_ROOT / "results" / "hardware-analysis"
QUERIES = ("11", "18")
SCALE_FACTORS = (10, 30, 100)
UTILIZATION_QUERIES = ("BI10a", "BI10b", "BI11", "BI18")


def read_csv(path: Path, delimiter: str = ",") -> List[Dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("Cannot compute a percentile of an empty sequence")
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def query_sort_key(query: str) -> Tuple[int, str]:
    text = query.upper()
    if text.startswith("BI"):
        text = text[2:]
    digits = "".join(character for character in text if character.isdigit())
    suffix = text[len(digits):]
    return int(digits), suffix


def summarize_bandwidth(results_root: Path) -> float:
    raw_path = results_root / "bandwidth_raw.csv"
    rows = read_csv(raw_path)
    if not rows:
        raise ValueError(f"No bandwidth rows found in {raw_path}")

    expected = {row["expected_checksum"] for row in rows}
    cpu = {row["cpu_checksum"] for row in rows}
    gpu = {row["gpu_checksum"] for row in rows}
    if len(expected) != 1 or expected != cpu or expected != gpu:
        raise ValueError("Bandwidth benchmark checksum validation failed")

    groups: MutableMapping[Tuple[str, str, int], List[float]] = {}
    group_rows: MutableMapping[Tuple[str, str, int], Dict[str, str]] = {}
    for row in rows:
        if row["is_warmup"].lower() == "true":
            continue
        key = (row["benchmark"], row["device"], int(row["threads"]))
        groups.setdefault(key, []).append(float(row["effective_gbps"]))
        group_rows[key] = row

    required = [
        ("streaming_copy", "cpu", 1),
        ("streaming_copy", "cpu", 16),
        ("streaming_copy", "gpu", 0),
        ("h2d", "pcie", 0),
        ("d2h", "pcie", 0),
    ]
    missing = [key for key in required if key not in groups]
    if missing:
        raise ValueError(f"Missing bandwidth measurements: {missing}")

    medians = {key: statistics.median(groups[key]) for key in required}
    cpu_16t = medians[("streaming_copy", "cpu", 16)]
    output: List[Dict[str, object]] = []
    for key in required:
        values = groups[key]
        source = group_rows[key]
        q1 = percentile(values, 0.25)
        q3 = percentile(values, 0.75)
        output.append(
            {
                "benchmark": key[0],
                "device": key[1],
                "threads": key[2],
                "bytes_per_array": source["bytes_per_array"],
                "traffic_bytes": source["traffic_bytes"],
                "samples": len(values),
                "median_gbps": medians[key],
                "iqr_gbps": q3 - q1,
                "relative_to_cpu_16t": medians[key] / cpu_16t,
            }
        )

    fields = [
        "benchmark",
        "device",
        "threads",
        "bytes_per_array",
        "traffic_bytes",
        "samples",
        "median_gbps",
        "iqr_gbps",
        "relative_to_cpu_16t",
    ]
    write_csv(results_root / "hardware_summary.csv", fields, output)
    return medians[("streaming_copy", "gpu", 0)] / cpu_16t


def summarize_queries(source_root: Path, results_root: Path, capability_ratio: float) -> List[Dict[str, object]]:
    source = source_root / "benchmark" / "summary.csv"
    rows = read_csv(source)
    values: MutableMapping[str, Dict[str, float]] = {}
    for row in rows:
        if int(row["sf"]) != 10:
            continue
        values.setdefault(row["query"], {})[row["mode"].upper()] = float(row["end_to_end_avg_ms"])

    output: List[Dict[str, object]] = []
    for query in sorted(values, key=query_sort_key):
        modes = values[query]
        if set(modes) != {"CPU", "AUTO", "GPU"}:
            raise ValueError(f"Incomplete mode set for {query}: {sorted(modes)}")
        cpu_over_gpu = modes["CPU"] / modes["GPU"]
        cpu_over_auto = modes["CPU"] / modes["AUTO"]
        output.append(
            {
                "query": query,
                "sf": 10,
                "timing_scope": "end_to_end",
                "cpu_ms": modes["CPU"],
                "gpu_ms": modes["GPU"],
                "auto_ms": modes["AUTO"],
                "cpu_over_gpu": cpu_over_gpu,
                "cpu_over_auto": cpu_over_auto,
                "gpu_relative_to_bandwidth_capability": cpu_over_gpu / capability_ratio,
                "auto_relative_to_bandwidth_capability": cpu_over_auto / capability_ratio,
            }
        )

    if len(output) != 28:
        raise ValueError(f"Expected 28 SF10 queries, found {len(output)}")
    fields = [
        "query",
        "sf",
        "timing_scope",
        "cpu_ms",
        "gpu_ms",
        "auto_ms",
        "cpu_over_gpu",
        "cpu_over_auto",
        "gpu_relative_to_bandwidth_capability",
        "auto_relative_to_bandwidth_capability",
    ]
    write_csv(results_root / "query_speedup.csv", fields, output)
    return output


def aggregate_query_placement(results_root: Path) -> Dict[Tuple[int, str], Dict[str, object]]:
    raw_files = sorted((results_root / "placement" / "raw").glob("sf*/bi*/param_*/placement_summary.csv"))
    totals: MutableMapping[Tuple[int, str], List[int]] = {}
    run_labels: MutableMapping[Tuple[int, str], set[str]] = {}
    for path in raw_files:
        for row in read_csv(path):
            key = (int(row["sf"]), row["query"])
            counts = totals.setdefault(key, [0, 0])
            counts[0] += int(row["cpu_count"])
            counts[1] += int(row["gpu_count"])
            run_labels.setdefault(key, set()).add(row["run_label"])

    output: Dict[Tuple[int, str], Dict[str, object]] = {}
    for key, counts in totals.items():
        cpu_count, gpu_count = counts
        total = cpu_count + gpu_count
        output[key] = {
            "cpu_count": cpu_count,
            "gpu_count": gpu_count,
            "gpu_ratio": gpu_count / total,
            "parameters": len(run_labels[key]),
        }
    return output


def load_profile_summaries(results_root: Path) -> Tuple[Dict[Tuple[int, str], Dict[str, str]], Dict[Tuple[int, str], Dict[str, str]]]:
    nsys: Dict[Tuple[int, str], Dict[str, str]] = {}
    ncu: Dict[Tuple[int, str], Dict[str, str]] = {}
    for path in sorted((results_root / "nsys").glob("sf*/bi*/summary.csv")):
        rows = read_csv(path)
        if rows:
            nsys[(int(rows[0]["sf"]), rows[0]["query"])] = rows[0]
    for path in sorted((results_root / "ncu").glob("sf*/bi*/summary.csv")):
        rows = read_csv(path)
        if rows:
            ncu[(int(rows[0]["sf"]), rows[0]["query"])] = rows[0]
    return nsys, ncu


def summarize_case_study(source_root: Path, results_root: Path, capability_ratio: float) -> List[Dict[str, object]]:
    source = source_root / "case_study_cpu_parallel.csv"
    rows = read_csv(source)
    latency: MutableMapping[Tuple[int, str, str], Dict[str, float]] = {}
    for row in rows:
        sf = int(row["SF"])
        query = row["Query"]
        if sf not in SCALE_FACTORS or query not in {"BI11", "BI18"}:
            continue
        latency[(sf, query, row["Mode"].upper())] = {
            "sequential": float(row["wo cpu_parallel"]),
            "parallel": float(row["w cpu_parallel"]),
        }

    placement = aggregate_query_placement(results_root)
    nsys, ncu = load_profile_summaries(results_root)
    output: List[Dict[str, object]] = []
    for sf in SCALE_FACTORS:
        for query in ("BI11", "BI18"):
            cpu = latency[(sf, query, "CPU")]
            gpu = latency[(sf, query, "GPU")]
            auto = latency[(sf, query, "AUTO")]
            cpu_over_gpu = cpu["parallel"] / gpu["parallel"]
            cpu_over_auto = cpu["parallel"] / auto["parallel"]
            cpu_parallel_speedup = cpu["sequential"] / cpu["parallel"]
            placement_row = placement.get((sf, query), {})
            system_row = nsys.get((sf, query), {})
            compute_row = ncu.get((sf, query), {})
            output.append(
                {
                    "sf": sf,
                    "query": query,
                    "cpu_1t_ms": cpu["sequential"],
                    "cpu_16t_ms": cpu["parallel"],
                    "gpu_ms": gpu["parallel"],
                    "auto_ms": auto["parallel"],
                    "cpu_over_gpu": cpu_over_gpu,
                    "cpu_over_auto": cpu_over_auto,
                    "gpu_relative_to_bandwidth_capability": cpu_over_gpu / capability_ratio,
                    "auto_relative_to_bandwidth_capability": cpu_over_auto / capability_ratio,
                    "cpu_parallel_speedup": cpu_parallel_speedup,
                    "cpu_parallel_efficiency": cpu_parallel_speedup / 16.0,
                    "auto_cpu_count": placement_row.get("cpu_count", ""),
                    "auto_gpu_count": placement_row.get("gpu_count", ""),
                    "auto_gpu_placement_ratio": placement_row.get("gpu_ratio", ""),
                    "dominant_kernel": system_row.get("dominant_kernel", ""),
                    "dominant_kernel_time_pct": system_row.get("dominant_kernel_time_pct", ""),
                    "dominant_kernel_total_ms": system_row.get("dominant_kernel_total_ms", ""),
                    "kernel_total_ms": system_row.get("kernel_total_ms", ""),
                    "cuda_api_total_ms": system_row.get("cuda_api_total_ms", ""),
                    "h2d_mib": system_row.get("h2d_mib", ""),
                    "dtoh_mib": system_row.get("dtoh_mib", ""),
                    "achieved_occupancy_pct": compute_row.get("achieved_occupancy_pct", ""),
                    "sm_throughput_pct": compute_row.get("sm_throughput_pct", ""),
                    "dram_throughput_pct": compute_row.get("dram_throughput_pct", ""),
                    "long_scoreboard_stall_pct": compute_row.get("long_scoreboard_stall_pct", ""),
                    "global_atomic_sectors": compute_row.get("global_atomic_sectors", ""),
                }
            )

    fields = [
        "sf",
        "query",
        "cpu_1t_ms",
        "cpu_16t_ms",
        "gpu_ms",
        "auto_ms",
        "cpu_over_gpu",
        "cpu_over_auto",
        "gpu_relative_to_bandwidth_capability",
        "auto_relative_to_bandwidth_capability",
        "cpu_parallel_speedup",
        "cpu_parallel_efficiency",
        "auto_cpu_count",
        "auto_gpu_count",
        "auto_gpu_placement_ratio",
        "dominant_kernel",
        "dominant_kernel_time_pct",
        "dominant_kernel_total_ms",
        "kernel_total_ms",
        "cuda_api_total_ms",
        "h2d_mib",
        "dtoh_mib",
        "achieved_occupancy_pct",
        "sm_throughput_pct",
        "dram_throughput_pct",
        "long_scoreboard_stall_pct",
        "global_atomic_sectors",
    ]
    write_csv(results_root / "case_study_efficiency.csv", fields, output)
    return output


def summarize_placement(source_root: Path, results_root: Path) -> Dict[str, PlacementStats]:
    by_operation, by_query = aggregate_placement(source_root / "placement", mode="AUTO", sf=10)
    fields = ["op_type", "cpu_count", "gpu_count", "total_count", "gpu_ratio", "cpu_ratio"]
    write_csv(results_root / "op_placement.csv", fields, operation_rows(by_operation))
    return by_query


def summarize_utilization(source_root: Path, results_root: Path) -> List[Dict[str, object]]:
    window_path = results_root / "raw" / "device_utilization_windows.csv"
    rows = read_csv(window_path)
    if not rows:
        raise ValueError(f"No utilization windows found in {window_path}")

    sample_path = results_root / "raw" / "device_utilization_samples.csv"
    sample_rows = read_csv(sample_path)
    if not sample_rows:
        raise ValueError(f"No utilization samples found in {sample_path}")
    samples_by_window: MutableMapping[Tuple[str, int], List[Dict[str, str]]] = {}
    for sample in sample_rows:
        query = sample["query"]
        if int(sample["sf"]) != 10 or sample["mode"].upper() != "AUTO":
            raise ValueError(f"Unexpected utilization sample scope for {query}")
        float(sample["elapsed_ms"])
        float(sample["cpu_utilization_pct"])
        float(sample["gpu_utilization_pct"])
        samples_by_window.setdefault((query, int(sample["window"])), []).append(sample)

    by_query_windows: MutableMapping[str, List[Dict[str, str]]] = {}
    for row in rows:
        query = row["query"]
        if int(row["sf"]) != 10 or row["mode"].upper() != "AUTO":
            raise ValueError(f"Unexpected utilization scope for {query}: SF{row['sf']} {row['mode']}")
        if float(row["elapsed_s"]) < float(row["window_target_s"]):
            raise ValueError(f"Utilization window is shorter than its target for {query}")
        if int(row["completed_batches"]) < 1 or int(row["parameters_per_batch"]) != 30:
            raise ValueError(f"Incomplete parameter batches in utilization window for {query}")
        if int(row["samples"]) < 1:
            raise ValueError(f"Utilization window has no samples for {query}")
        window_key = (query, int(row["window"]))
        raw_samples = samples_by_window.get(window_key, [])
        if len(raw_samples) != int(row["samples"]):
            raise ValueError(
                f"Utilization sample count mismatch for {query} window {row['window']}: "
                f"expected {row['samples']}, found {len(raw_samples)}"
            )
        sample_ids = sorted(int(sample["sample"]) for sample in raw_samples)
        if sample_ids != list(range(len(raw_samples))):
            raise ValueError(f"Non-contiguous utilization samples for {query} window {row['window']}")
        by_query_windows.setdefault(query, []).append(row)

    if set(by_query_windows) != set(UTILIZATION_QUERIES):
        raise ValueError(
            f"Expected utilization queries {list(UTILIZATION_QUERIES)}, found {sorted(by_query_windows)}"
        )
    expected_window_keys = {
        (query, int(row["window"]))
        for query, query_rows in by_query_windows.items()
        for row in query_rows
    }
    if set(samples_by_window) != expected_window_keys:
        raise ValueError("Raw utilization samples and window summaries cover different windows")
    window_counts = {len(query_rows) for query_rows in by_query_windows.values()}
    if len(window_counts) != 1:
        raise ValueError("Utilization queries have different window counts")
    configurations = {
        (
            row["cpu_thread_budget"],
            row["sample_interval_ms"],
            row["window_target_s"],
            row["parameters_per_batch"],
        )
        for query_rows in by_query_windows.values()
        for row in query_rows
    }
    if len(configurations) != 1:
        raise ValueError("Utilization windows use inconsistent sampling configurations")

    _, placement_by_query = aggregate_placement(source_root / "placement", mode="AUTO", sf=10)
    output: List[Dict[str, object]] = []
    for query in UTILIZATION_QUERIES:
        query_rows = by_query_windows[query]
        window_ids = {int(row["window"]) for row in query_rows}
        if len(window_ids) != len(query_rows):
            raise ValueError(f"Duplicate utilization window identifiers for {query}")
        if window_ids != set(range(len(query_rows))):
            raise ValueError(f"Non-contiguous utilization window identifiers for {query}")
        cpu_values = [float(row["cpu_utilization_mean_pct"]) for row in query_rows]
        gpu_values = [float(row["gpu_utilization_mean_pct"]) for row in query_rows]
        placement = placement_by_query.get(query)
        if placement is None:
            raise ValueError(f"Missing SF10 AUTO placement for {query}")
        if query in {"BI10a", "BI10b"} and (placement.cpu_count == 0 or placement.gpu_count == 0):
            raise ValueError(f"Expected mixed CPU/GPU placement for {query}")
        if query == "BI11" and (placement.cpu_count == 0 or placement.gpu_count != 0):
            raise ValueError("Expected CPU-only operation placement for BI11 at SF10")
        if query == "BI18" and (placement.cpu_count != 0 or placement.gpu_count == 0):
            raise ValueError("Expected GPU-only operation placement for BI18 at SF10")

        cpu_q1 = percentile(cpu_values, 0.25)
        cpu_q3 = percentile(cpu_values, 0.75)
        gpu_q1 = percentile(gpu_values, 0.25)
        gpu_q3 = percentile(gpu_values, 0.75)
        first = query_rows[0]
        output.append(
            {
                "query": query,
                "sf": 10,
                "mode": "AUTO",
                "cpu_thread_budget": int(first["cpu_thread_budget"]),
                "sample_interval_ms": int(first["sample_interval_ms"]),
                "window_target_s": float(first["window_target_s"]),
                "windows": len(query_rows),
                "samples": sum(int(row["samples"]) for row in query_rows),
                "cpu_op_count": placement.cpu_count,
                "gpu_op_count": placement.gpu_count,
                "cpu_op_ratio": placement.cpu_ratio,
                "gpu_op_ratio": placement.gpu_ratio,
                "cpu_utilization_median_pct": statistics.median(cpu_values),
                "cpu_utilization_iqr_pct": cpu_q3 - cpu_q1,
                "gpu_utilization_median_pct": statistics.median(gpu_values),
                "gpu_utilization_iqr_pct": gpu_q3 - gpu_q1,
            }
        )

    fields = [
        "query",
        "sf",
        "mode",
        "cpu_thread_budget",
        "sample_interval_ms",
        "window_target_s",
        "windows",
        "samples",
        "cpu_op_count",
        "gpu_op_count",
        "cpu_op_ratio",
        "gpu_op_ratio",
        "cpu_utilization_median_pct",
        "cpu_utilization_iqr_pct",
        "gpu_utilization_median_pct",
        "gpu_utilization_iqr_pct",
    ]
    write_csv(results_root / "device_utilization.csv", fields, output)
    return output


def finalize(source_root: Path, results_root: Path, section: str = "all") -> None:
    if section in {"all", "capability"}:
        capability_ratio = summarize_bandwidth(results_root)
        summarize_queries(source_root, results_root, capability_ratio)
        summarize_case_study(source_root, results_root, capability_ratio)
    if section in {"all", "placement", "utilization"}:
        summarize_placement(source_root, results_root)
    if section in {"all", "utilization"}:
        summarize_utilization(source_root, results_root)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument(
        "--section",
        choices=("all", "capability", "placement", "utilization"),
        default="all",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_root = args.source_root.resolve()
    results_root = args.results_root.resolve()
    results_root.mkdir(parents=True, exist_ok=True)
    finalize(source_root, results_root, args.section)


if __name__ == "__main__":
    main()
