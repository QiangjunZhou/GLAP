#!/usr/bin/env python3
"""Profile selected BI queries with nsys CUDA memory usage tracing."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List
from urllib import request

from paths import GLAP_ROOT, REPO_ROOT


ANALYSIS_ROOT = GLAP_ROOT / "analysis"
if str(ANALYSIS_ROOT) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_ROOT))

from nsys_peak_gpu_mem import DEFAULT_QUERIES, DEFAULT_SCALE_FACTORS, parse_csv_list  # noqa: E402


DEFAULT_BINARY = GLAP_ROOT / "test" / "benchmark_server_profile"
DEFAULT_CONFIG = {
    "cpu_parallel": True,
    "dynamic_threads": False,
    "num_threads": 16,
    "range_view": True,
    "gpu_streams": True,
    "num_streams": 4,
    "pool_optimization": True,
    "threshold_projection": 0,
    "threshold_filter": 0,
    "threshold_groupby": 1000,
    "threshold_aggregate": 500,
    "threshold_topk": 0,
    "threshold_traversal": 1000,
    "chunk_size": 64,
}


def encode_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def protocol_line(command: str, payload: Dict[str, object]) -> str:
    tokens = [command]
    for key, value in payload.items():
        tokens.append(f"{key}={encode_value(value)}")
    return "\t".join(tokens)


def is_service_healthy(control_url: str) -> bool:
    try:
        with request.urlopen(control_url.rstrip("/") + "/health", timeout=2) as response:
            if response.status != 200:
                return False
            payload = json.loads(response.read().decode("utf-8"))
            return bool(payload.get("ok", False))
    except Exception:
        return False


def ensure_binary(binary_path: Path) -> None:
    if binary_path.exists():
        return
    target = "profile" if binary_path == DEFAULT_BINARY else None
    command = ["make"] if target is None else ["make", target]
    subprocess.run(command, cwd=GLAP_ROOT, check=True)


def require_inputs(scale_factors: List[str], queries: List[str]) -> None:
    missing: List[Path] = []
    for sf in scale_factors:
        graph_path = GLAP_ROOT / "dataset" / "ldbc" / f"bi{sf}" / "graph.bin"
        if not graph_path.exists():
            missing.append(graph_path)
        for query in queries:
            param_path = GLAP_ROOT / "dataset" / "ldbc" / "parameters" / f"parameters-sf{sf}" / f"bi-{query}.csv"
            if not param_path.exists():
                missing.append(param_path)

    if missing:
        message = "Missing required scale input files:\n" + "\n".join(f"- {path}" for path in missing)
        raise FileNotFoundError(message)


def run_profile(sf: str,
                query: str,
                mode: str,
                num_streams: int,
                runs: int,
                capture_scope: str,
                output_root: Path,
                binary_path: Path,
                nsys: str,
                timeout_s: int,
                skip_existing: bool) -> None:
    report_dir = output_root / "nsys" / f"sf{sf}"
    logs_dir = output_root / "nsys" / "logs" / f"sf{sf}"
    service_output_dir = output_root / "nsys" / "service" / f"sf{sf}" / f"bi{query}"
    report_base = report_dir / f"bi{query}-sf{sf}-{mode.lower()}-s{num_streams}"
    report_file = report_base.with_suffix(".nsys-rep")
    stdout_file = logs_dir / f"bi{query}-sf{sf}-{mode.lower()}-s{num_streams}.stdout.jsonl"
    stderr_file = logs_dir / f"bi{query}-sf{sf}-{mode.lower()}-s{num_streams}.stderr.log"

    report_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    service_output_dir.mkdir(parents=True, exist_ok=True)

    if skip_existing and report_file.exists():
        print(f"Skipping existing report: {report_file}")
        return

    config = dict(DEFAULT_CONFIG)
    config.update({
        "num_streams": num_streams,
        "placement_summary": False,
        "output_dir": str(service_output_dir),
    })

    base_payload: Dict[str, object] = {
        "query": query,
        "mode": mode,
    }
    base_payload.update(config)
    warmup_payload = dict(base_payload)
    protocol_lines = [protocol_line("WARMUP", warmup_payload)]
    if capture_scope == "run":
        protocol_lines.append(protocol_line("PROFILE_START", {}))
    for param_index in range(runs):
        run_payload = dict(base_payload)
        run_payload["param_index"] = param_index
        protocol_lines.append(protocol_line("RUN", run_payload))
    if capture_scope == "run":
        protocol_lines.append(protocol_line("PROFILE_STOP", {}))
    protocol_lines.extend([protocol_line("EXIT", {}), ""])
    protocol = "\n".join(protocol_lines)

    command = [
        nsys,
        "profile",
        "--trace=cuda,nvtx,osrt,opengl,openmp,oshmem",
        "--cuda-memory-usage=true",
        "--sample=none",
        "--cpuctxsw=none",
        "--force-overwrite=true",
        "--output",
        str(report_base),
        str(binary_path),
        "serve",
        "--sf",
        sf,
        "--output-dir",
        str(service_output_dir),
    ]
    if capture_scope == "run":
        command[5:5] = [
            "--capture-range=cudaProfilerApi",
            "--kill=none",
        ]

    print(f"Profiling BI{query} SF{sf} -> {report_file}")
    with stderr_file.open("w") as stderr_handle:
        result = subprocess.run(
            command,
            input=protocol,
            text=True,
            stdout=subprocess.PIPE,
            stderr=stderr_handle,
            cwd=GLAP_ROOT,
            timeout=timeout_s,
        )

    stdout_file.write_text(result.stdout)
    if result.returncode != 0:
        raise RuntimeError(f"nsys profile failed for BI{query} SF{sf}; see {stderr_file}")

    responses = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            responses.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    failures = [response for response in responses if not response.get("ok", False)]
    if failures:
        raise RuntimeError(f"Worker returned an error for BI{query} SF{sf}: {failures[0].get('error', failures[0])}")
    if not report_file.exists():
        raise RuntimeError(f"nsys profile completed but report was not created: {report_file}")


def aggregate_peak_memory(output_root: Path,
                          scale_factors: str,
                          query_variants: str,
                          mode: str,
                          num_streams: int,
                          nsys: str,
                          tmp_root: Path) -> None:
    command = [
        sys.executable,
        str(ANALYSIS_ROOT / "nsys_peak_gpu_mem.py"),
        "--reports-root",
        str(output_root / "nsys"),
        "--output-root",
        str(output_root),
        "--tmp-root",
        str(tmp_root),
        "--scale-factors",
        scale_factors,
        "--query-variants",
        query_variants,
        "--mode",
        mode,
        "--num-streams",
        str(num_streams),
        "--nsys",
        nsys,
    ]
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run nsys peak GPU memory profiling for selected scale queries.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output-root",
        default=os.environ.get("GLAP_SCALE_OUTPUT_ROOT", str(GLAP_ROOT / "results" / "scale")),
        help="Scale output root.",
    )
    parser.add_argument("--scale-factors", default=",".join(DEFAULT_SCALE_FACTORS), help="Comma-separated SF values.")
    parser.add_argument("--query-variants", default=",".join(DEFAULT_QUERIES), help="Comma-separated query variants.")
    parser.add_argument("--mode", default="auto", help="GLAP mode to profile.")
    parser.add_argument("--num-streams", type=int, default=4, help="CUDA stream count.")
    parser.add_argument("--runs", type=int, default=1, help="Number of measured query parameter runs per report.")
    parser.add_argument(
        "--capture-scope",
        choices=["whole", "run"],
        default="whole",
        help="Profile the whole worker process or only measured RUN commands via cudaProfilerApi.",
    )
    parser.add_argument("--smoke", action="store_true", help="Profile only the first selected SF/query.")
    parser.add_argument("--timeout", type=int, default=7200, help="Timeout per query profile in seconds.")
    parser.add_argument("--skip-existing", action="store_true", help="Reuse existing .nsys-rep files.")
    parser.add_argument("--reports-only", action="store_true", help="Create .nsys-rep files and skip peak-memory CSV aggregation.")
    parser.add_argument("--allow-service-running", action="store_true", help="Allow profiling while HTTP service is running.")
    parser.add_argument("--glap-control-url", default=os.environ.get("GLAP_SERVICE_CONTROL_URL", "http://127.0.0.1:3090"))
    parser.add_argument("--binary", default=str(DEFAULT_BINARY), help="Profiling benchmark_server binary path.")
    parser.add_argument("--nsys", default="nsys", help="nsys executable path.")
    parser.add_argument("--tmp-root", default=str(REPO_ROOT / "tmp" / "glap_bi" / "nsys-export"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    scale_factors = parse_csv_list(args.scale_factors)
    queries = parse_csv_list(args.query_variants)
    if args.smoke:
        scale_factors = scale_factors[:1]
        queries = queries[:1]
    if args.runs <= 0:
        sys.exit("--runs must be positive")
    if not scale_factors:
        sys.exit("No scale factors selected")
    if not queries:
        sys.exit("No query variants selected")

    nsys = shutil.which(args.nsys) if "/" not in args.nsys else args.nsys
    if not nsys:
        sys.exit("nsys not found in PATH")

    if is_service_healthy(args.glap_control_url) and not args.allow_service_running:
        sys.exit(
            f"GLAP HTTP service is running at {args.glap_control_url}. "
            "Stop it before memory profiling: bash benchmark/scripts/stop-all.sh"
        )

    binary_path = Path(args.binary)
    ensure_binary(binary_path)
    try:
        require_inputs(scale_factors, queries)
    except FileNotFoundError as exc:
        sys.exit(str(exc))

    mode = args.mode.lower()

    for sf in scale_factors:
        for query in queries:
            run_profile(
                sf=sf,
                query=query,
                mode=mode,
                num_streams=args.num_streams,
                runs=args.runs,
                capture_scope=args.capture_scope,
                output_root=output_root,
                binary_path=binary_path,
                nsys=nsys,
                timeout_s=args.timeout,
                skip_existing=args.skip_existing,
            )

    if not args.reports_only:
        aggregate_peak_memory(
            output_root=output_root,
            scale_factors=",".join(scale_factors),
            query_variants=",".join(queries),
            mode=mode,
            num_streams=args.num_streams,
            nsys=nsys,
            tmp_root=Path(args.tmp_root),
        )


if __name__ == "__main__":
    main()
