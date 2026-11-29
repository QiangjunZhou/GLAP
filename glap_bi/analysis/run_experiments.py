#!/usr/bin/env python3
"""Orchestrate existing GLAP experiments without replacing archived results."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
from itertools import islice
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys

from breakdown_summary import QUERY_VARIANTS
from scheduler_sensitivity import read_result_file, read_timing_file, write_csv


ROOT = Path(__file__).resolve().parents[1]
SCALES = ["1", "3", "10", "30", "100"]
SCALE_QUERIES = ["10a", "10b", "17", "19a", "19b"]
CASE_QUERIES = ["11", "18"]
RANGE_QUERIES = ["2a", "2b", "11", "15a", "15b"]
MODES = ["cpu", "auto", "gpu"]


def read_gpu_power() -> dict:
    """Read the single GPU's identity and current/default power limits."""
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid,power.limit,power.default_limit",
         "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True,
    )
    rows = list(csv.reader(io.StringIO(result.stdout.strip()), skipinitialspace=True))
    if len(rows) != 1 or len(rows[0]) != 3:
        raise ValueError("The experiment suite requires exactly one GPU with readable power limits")
    uuid, current, default = (value.strip() for value in rows[0])
    try:
        current, default = float(current), float(default)
    except ValueError as error:
        raise ValueError("GPU power limits are unavailable; refusing to run unverified experiments") from error
    if not uuid.startswith("GPU-") or any(not math.isfinite(v) or v <= 0 for v in (current, default)):
        raise ValueError("Invalid GPU identity or power limits")
    return {"uuid": uuid, "power_limit_w": current, "default_power_limit_w": default}


def log_gpu_power(temporary: Path, event: str, **values) -> None:
    entry = {"time_utc": datetime.now(timezone.utc).isoformat(), "event": event, **values}
    with (temporary / "gpu_power.jsonl").open("a") as handle:
        handle.write(json.dumps(entry) + "\n")


def check_gpu_power(expected: dict, temporary: Path, event: str) -> dict:
    """Reject drift without silently resetting power during an experiment."""
    try:
        state = read_gpu_power()
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        log_gpu_power(temporary, event, error=str(error))
        raise
    log_gpu_power(temporary, event, **state)
    target = expected["default_power_limit_w"]
    if (state["uuid"] != expected["uuid"]
            or not math.isclose(state["default_power_limit_w"], target, abs_tol=0.01, rel_tol=0)
            or not math.isclose(state["power_limit_w"], target, abs_tol=0.01, rel_tol=0)):
        raise ValueError(
            f"GPU power configuration changed at {event}: expected {expected['uuid']} at "
            f"{target:g} W, observed {state}. Stopping to avoid mixing power configurations."
        )
    return state


def restore_gpu_power(temporary: Path) -> dict:
    """Restore the hardware default before any benchmark stage starts."""
    state = read_gpu_power()
    log_gpu_power(temporary, "before-restore", **state)
    target = state["default_power_limit_w"]
    if not math.isclose(state["power_limit_w"], target, abs_tol=0.01, rel_tol=0):
        # Recheck idleness immediately before changing shared device state.
        active = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True,
        )
        if any(line.strip().isdigit() for line in active.splitlines()):
            raise ValueError("GPU compute processes are active; refusing to change the power limit")
        program = shutil.which("nvidia-smi")
        if program is None:
            raise ValueError("nvidia-smi is unavailable; cannot restore GPU power")
        command = [program, "-i", state["uuid"], "-pl", f"{target:g}"]
        if os.geteuid() != 0:
            command = ["sudo", "-n", *command]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        log_gpu_power(temporary, "restore-command", command=command, returncode=result.returncode,
                      stdout=result.stdout, stderr=result.stderr)
        if result.returncode:
            raise ValueError(
                f"Cannot restore the GPU default of {target:g} W: {result.stderr.strip()}. "
                f"Run {shlex.join(['sudo', program, '-i', state['uuid'], '-pl', f'{target:g}'])} "
                "manually, or authorize that exact command for passwordless sudo, then retry."
            )
    restored = check_gpu_power(state, temporary, "after-restore")
    print(f"GPU power verified: {restored['uuid']} at its default {target:g} W", flush=True)
    return restored


def plan(output: Path, temporary: Path, env: dict, gpu_rerun: bool = False) -> tuple[list, list]:
    """Return serial commands and every expected measured query directory."""
    python = sys.executable
    stages, cases = [], []

    def add(name, *command):
        stages.append((name, [str(value) for value in command]))

    def benchmark(name, experiment, queries, scales, modes, base=output, variants=("",), extra=()):
        add(name, python, "-B", ROOT / "benchmark/benchmark.py",
            "--experiment", experiment, "--backend", "glap", "--queries",
            "--scale_factor", scales[0], "--scale-factors", ",".join(scales),
            "--data_dir", env.get("NEO4J_CSV_DIR", str(ROOT / "dataset/ldbc/bi10/composite-projected-fk")),
            "--query-variant", "", "--query-variants", ",".join(queries),
            "--glap-modes", ",".join(modes), "--glap-config-json", "{}",
            "--output-root", base, *extra)
        for variant in variants:
            for sf in scales:
                for mode in modes:
                    for query in queries:
                        cases.append((base / experiment / variant / f"output-sf{sf}" / mode / query, query))

    modes = ["auto", "gpu"] if gpu_rerun else MODES
    add("build", "make", "-C", ROOT, "all", "profile", *([] if gpu_rerun else ["ingestion"]))
    add("start", "bash", ROOT / "benchmark/scripts/start.sh")
    benchmark("benchmark", "benchmark", QUERY_VARIANTS, ["10"], modes)
    benchmark("placement", "placement", QUERY_VARIANTS, ["10"], ["auto"])
    benchmark("sensitivity", "scheduler_sensitivity", QUERY_VARIANTS, ["10"], ["auto"],
              variants=("tau_50", "tau_100", "tau_200"))
    add("sensitivity-summary", python, "-B", ROOT / "analysis/scheduler_sensitivity.py",
        "--root", output / "scheduler_sensitivity", "--output-dir", output / "scheduler_sensitivity")
    benchmark("range", "range_compressor", RANGE_QUERIES, ["10"], ["auto"],
              variants=("range_view_on", "range_view_off"))
    benchmark("scale-latency", "benchmark", SCALE_QUERIES, SCALES, ["auto"], base=output / "scale")
    benchmark("case-latency", "case_study", CASE_QUERIES, SCALES, modes,
              variants=("cpu_parallel/cpu_parallel_off", "cpu_parallel/cpu_parallel_on"),
              extra=("--case-study", "cpu_parallel"))
    # Measure every main-comparison mode, including for legacy GPU correction runs.
    benchmark("sf100-benchmark", "benchmark", QUERY_VARIANTS, ["100"], MODES, base=output / "sf100")
    add("stop", "bash", ROOT / "benchmark/scripts/stop-all.sh")
    add("benchmark-summary", python, "-B", ROOT / "analysis/breakdown_summary.py",
        "--profile", "benchmark", "--root", output / "benchmark",
        "--summary-output", output / "benchmark/summary.csv",
        "--query-output", output / "query.service.csv", "--end-to-end-output", output / "query.end_to_end.csv")
    add("sf100-summary", python, "-B", ROOT / "analysis/breakdown_summary.py",
        "--profile", "benchmark", "--root", output / "sf100/benchmark",
        "--summary-output", output / "sf100/benchmark/summary.csv",
        "--query-output", output / "sf100/query.service.csv",
        "--end-to-end-output", output / "sf100/query.end_to_end.csv")
    add("range-summary", python, "-B", ROOT / "analysis/aggregate_range_compressor.py",
        "--breakdown-root", output / "range_compressor", "--output", output / "range_query.csv")
    add("scale-summary", python, "-B", ROOT / "analysis/scale_summary.py", "--output-root", output / "scale",
        "--scale-factors", ",".join(SCALES), "--query-variants", ",".join(SCALE_QUERIES), "--mode", "auto")
    add("case-summary", python, "-B", ROOT / "analysis/aggregate_case_study.py",
        "--breakdown-root", output / "case_study/cpu_parallel", "--output", output / "case_study_cpu_parallel.csv")
    add("scale-memory", python, "-B", ROOT / "benchmark/profile_memory.py", "--output-root", output / "scale",
        "--scale-factors", ",".join(SCALES), "--query-variants", ",".join(SCALE_QUERIES),
        "--mode", "auto", "--tmp-root", temporary / "nsys-export-scale")
    add("case-memory", python, "-B", ROOT / "benchmark/profile_memory.py",
        "--output-root", output / "case_study/cpu_parallel", "--scale-factors", "10,30,100",
        "--query-variants", "11,18", "--mode", "gpu", "--runs", "30", "--capture-scope", "whole",
        "--tmp-root", temporary / "nsys-export-case")
    add("hardware", python, "-B", ROOT / "analysis/run_hardware_analysis.py",
        "--phase", "all", "--source-root", output, "--results-root", output / "hardware")
    if not gpu_rerun:
        add("ingestion", "bash", ROOT / "scripts/range_ingestion.sh",
            "--scale-factors", "10,30,100", "--trials", "3", "--no-build", "--output-dir", output / "ingestion")
    return stages, cases


def reuse_paths() -> list:
    """Reuse only CPU query records, ingestion measurements, and static storage."""
    paths = [Path("benchmark/output-sf10/cpu")]
    paths.extend(Path(f"case_study/cpu_parallel/{variant}/output-sf{sf}/cpu")
                 for variant in ("cpu_parallel_off", "cpu_parallel_on") for sf in SCALES)
    paths.extend([Path("ingestion/range_index_ingestion.csv"),
                  Path("ingestion/range_index_ingestion_raw.csv"), Path("range_memory.csv")])
    return paths


def validate_reuse_source(source: Path) -> dict:
    """Reject incomplete runs and obvious changes to the reused experiment inputs."""
    metadata = json.loads((source / "run.json").read_text())
    summary = json.loads((source / "summary.json").read_text())
    if metadata.get("status") != "complete" or summary.get("status") != "complete":
        raise ValueError(f"Reuse source is not a completed run: {source}")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if metadata.get("git_head") != head:
        raise ValueError("Query code commit differs from the source run; rerun the full suite")
    started = datetime.strptime(metadata["started_utc"], "%Y%m%d-%H%M%S-%f").replace(tzinfo=timezone.utc).timestamp()
    # Legacy runs lack content hashes. Reject newer source/input mtimes and record
    # this limitation rather than claiming a historical content-hash comparison.
    inputs = [path for base in (ROOT / "include", ROOT / "benchmark") for path in base.rglob("*")
              if path.is_file() and path.suffix in (".h", ".cuh", ".cu", ".cpp")]
    inputs += [ROOT / f"dataset/ldbc/bi{sf}/graph.bin" for sf in SCALES]
    inputs += list((ROOT / "dataset/ldbc/parameters").glob("parameters-sf*/bi-*.csv"))
    changed = [str(path) for path in inputs if path.stat().st_mtime > started]
    if changed:
        raise ValueError(f"Inputs or query sources changed after the source run; use the full suite: {changed[:5]}")
    for relative in reuse_paths():
        if not (source / relative).exists():
            raise ValueError(f"Missing reuse input: {source / relative}")
    _, source_cases = plan(source, ROOT / "tmp", {})
    _, measured_cases = plan(source, ROOT / "tmp", {}, gpu_rerun=True)
    measured_cases = set(measured_cases)
    cpu_cases = [case for case in source_cases if case not in measured_cases]
    validate_queries(cpu_cases)
    return {"source_root": str(source), "source_git_head": head,
            "reused_query_directories": len(cpu_cases),
            "compatibility_check": "same commit and no newer query source/input mtimes; legacy source has no content hashes"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_reused_inputs(source: Path, output: Path) -> None:
    """Copy selected data, never linking writable outputs into an archived run."""
    records = []
    for relative in reuse_paths():
        src = source / relative
        files = sorted(path for path in src.rglob("*") if path.is_file()) if src.is_dir() else [src]
        for path in files:
            target = output / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise ValueError(f"Refusing to overwrite a reuse destination: {target}")
            digest = file_sha256(path)
            shutil.copy2(path, target)
            if file_sha256(target) != digest:
                raise ValueError(f"Reuse copy verification failed: {path}")
            records.append({"path": str(target.relative_to(output)), "source": str(path), "sha256": digest})
    (output / "reuse_manifest.json").write_text(json.dumps(records, indent=2) + "\n")


def validate_parameters(driver: Path, worker: Path) -> None:
    """Validate the first 30 parameters used by the query driver and worker."""
    prefixes = []
    for path in (driver, worker):
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle, delimiter="|")
            rows = list(islice(reader, 30))
            if len(rows) < 30:
                raise ValueError(f"Expected at least 30 official parameters: {path}, found {len(rows)}")
            prefixes.append((reader.fieldnames, rows))
    if prefixes[0] != prefixes[1]:
        raise ValueError(f"Driver and worker parameter headers or first 30 rows differ: {driver}, {worker}")


def preflight(env: dict, ingestion: bool = True, full_sf100: bool = False) -> None:
    """Check prerequisites before starting services or creating result files."""
    for program in ("bash", "make", "docker", "curl", "nvcc", "nsys", "ncu", "nvidia-smi", "git", "tee"):
        if not shutil.which(program):
            raise ValueError(f"Required executable is missing: {program}")
    for module in ("neo4j", "dateutil"):
        if importlib.util.find_spec(module) is None:
            raise ValueError(f"Missing Python module {module}; install requirements.txt for {sys.executable}")
    local_parameters = ROOT / "dataset/ldbc/parameters"
    driver_parameters = Path(env.get("LDBC_PARAMETERS_ROOT", str(local_parameters)))
    for sf in SCALES:
        graph = ROOT / f"dataset/ldbc/bi{sf}/graph.bin"
        if not graph.is_file():
            raise ValueError(f"Missing graph cache: {graph}")
        queries = QUERY_VARIANTS if sf == "10" or (sf == "100" and full_sf100) else SCALE_QUERIES + CASE_QUERIES
        for query in queries:
            relative = Path(f"parameters-sf{sf}/bi-{query}.csv")
            driver = driver_parameters / relative
            local = local_parameters / relative
            validate_parameters(driver, local)
    for sf in (("10", "30", "100") if ingestion else ()):
        snapshot = ROOT / f"dataset/ldbc/bi{sf}/composite-projected-fk/initial_snapshot"
        if not snapshot.is_dir():
            raise ValueError(f"Missing ingestion snapshot: {snapshot}")
    data = Path(env["NEO4J_DATA_DIR"])
    if not data.is_dir():
        raise ValueError(f"Missing Neo4j bridge data directory: {data}")
    subprocess.run(["docker", "info"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    for port in (7474, 7687, int(env.get("GLAP_SERVICE_PORT", "3090"))):
        with socket.socket() as probe:
            probe.settimeout(1)
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                raise ValueError(f"Port {port} is occupied; stop the existing benchmark stack before this exclusive run")
    active = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
    if any(line.strip().isdigit() for line in active.splitlines()):
        raise ValueError("GPU compute processes are active; run the suite on an idle GPU")
    # Opening with no input checks the exact permission without dropping caches.
    if ingestion and not os.access("/proc/sys/vm/drop_caches", os.W_OK):
        if not shutil.which("sudo"):
            raise ValueError("Cold-cache ingestion requires write access or NOPASSWD sudo for tee /proc/sys/vm/drop_caches")
        subprocess.run(["sudo", "-k", "-n", shutil.which("tee"), "/proc/sys/vm/drop_caches"],
                       input="", text=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def validate_queries(cases: list) -> list:
    """Require complete measurements and agreement across modes/configurations."""
    references, coverage = {}, []
    for directory, query in cases:
        for metric in ("end_to_end_ms", "service_total_ms"):
            values = read_timing_file(directory / "timings-breakdown.csv", query, metric)
            if len(values) != 30 or any(not math.isfinite(v) or v <= 0 for v in values):
                raise ValueError(f"Incomplete or invalid {metric} measurements: {directory}")
        hashes = read_result_file(directory / "results.csv")
        if len(hashes) != 30:
            raise ValueError(f"Expected 30 result records: {directory}")
        sf = directory.parents[1].name
        key = (sf, query)
        if key in references and hashes != references[key]:
            raise ValueError(f"Results disagree across modes/configurations: {directory}")
        references.setdefault(key, hashes)
        coverage.append({"directory": str(directory), "measurements": 30, "results": 30, "status": "ok"})
    return coverage


def finalize(output: Path, cases: list, source: Path = None) -> None:
    coverage = validate_queries(cases)
    if source is not None:
        with (output / "range_memory.csv").open() as old, (output / "service/sf10/range_memory.csv").open() as new:
            if list(csv.DictReader(old)) != list(csv.DictReader(new)):
                raise ValueError("Static graph storage differs from reused data; refusing to mix ingestion results")
        for row in coverage:
            relative = Path(row["directory"]).relative_to(output)
            reused = any(path in relative.parents for path in reuse_paths())
            row.update(origin="reused" if reused else "rerun",
                       source_directory=str(source / relative) if reused else row["directory"])
    shutil.copyfile(output / "service/sf10/range_memory.csv", output / "range_memory.csv")
    # The hardware aggregator reads only the new benchmark summary.
    with (output / "hardware/query_speedup.csv").open(newline="") as handle:
        queries = list(csv.DictReader(handle))
    if len(queries) != 28 or len({row["query"] for row in queries}) != 28:
        raise ValueError("Incomplete hardware-normalized query summary")
    metrics = {"queries": 28.0}
    for mode in ("gpu", "auto"):
        ratios = [float(row[f"cpu_over_{mode}"]) for row in queries]
        normalized = [float(row[f"{mode}_relative_to_bandwidth_capability"]) for row in queries]
        metrics.update({
            f"cpu_over_{mode}_geomean": math.exp(sum(map(math.log, ratios)) / len(ratios)),
            f"cpu_over_{mode}_relative_to_capability_geomean": math.exp(sum(map(math.log, normalized)) / len(normalized)),
            f"cpu_over_{mode}_regressions": sum(value < 1 for value in ratios),
            f"cpu_over_{mode}_above_capability": sum(value > 1 for value in normalized),
            f"cpu_over_{mode}_max": max(ratios),
        })
    internal = output / "hardware/internal"
    internal.mkdir()
    write_csv(internal / "query_speedup_summary.csv", list(metrics), [metrics])
    write_csv(output / "coverage.csv", list(coverage[0]), coverage)
    with (output / "ingestion/range_index_ingestion.csv").open(newline="") as handle:
        ingestion = list(csv.DictReader(handle))
    if {row["sf"] for row in ingestion} != {"10", "30", "100"} or any(int(row["n_per_mode"]) != 3 for row in ingestion):
        raise ValueError("Incomplete ingestion summary")
    # Keep source records and summary provenance together without editing paper files.
    summary = {"status": "complete", "query_directories": len(coverage),
               "measured_cases": 30 * len(coverage), "metrics": metrics,
               "external_baselines": "not rerun", "output_root": str(output)}
    if source is not None:
        reused = sum(row["origin"] == "reused" for row in coverage)
        summary.update(source_root=str(source), reused_query_directories=reused,
                       rerun_query_directories=len(coverage) - reused,
                       reused_cases=30 * reused, rerun_cases=30 * (len(coverage) - reused),
                       ingestion="reused", static_range_storage="reused and verified")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def execute(stages: list, output: Path, temporary: Path, env: dict, power: dict, runner=subprocess.run) -> None:
    """Always stop a stack started here, and propagate the first failed phase."""
    started = False
    try:
        for index, (name, command) in enumerate(stages, 1):
            check_gpu_power(power, temporary, f"before:{name}")
            log = temporary / f"{index:02d}-{name}.log"
            print(f"[{index}/{len(stages)}] {name}: {log}", flush=True)
            if name == "start":
                started = True
            with log.open("w") as handle:
                runner(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)
            if name == "stop":
                started = False
            check_gpu_power(power, temporary, f"after:{name}")
    finally:
        if started:
            with (temporary / "cleanup.log").open("w") as handle:
                runner(["bash", str(ROOT / "benchmark/scripts/stop-all.sh")], cwd=ROOT, env=env,
                       stdout=handle, stderr=subprocess.STDOUT, check=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print all commands; do not start services or create files")
    parser.add_argument("--output-root", type=Path, help="New, nonexistent output directory")
    parser.add_argument("--gpu-rerun", action="store_true", help="Rerun GPU-dependent experiments and reuse CPU/ingestion data")
    parser.add_argument("--source-root", type=Path, help="Completed source run for --gpu-rerun")
    args = parser.parse_args()
    if args.source_root is not None and not args.gpu_rerun:
        parser.error("--source-root requires --gpu-rerun (or my_suppressed/rerun_gpu.sh)")
    source = (args.source_root or ROOT / "results/glap-vldb27/rerun-20260912-044050-045306").resolve() if args.gpu_rerun else None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    prefix = "rerun-gpu" if args.gpu_rerun else "rerun"
    output = (args.output_root or ROOT / "results/glap-vldb27" / f"{prefix}-{stamp}").absolute()
    if source is not None and source in output.resolve().parents:
        parser.error("GPU rerun output must not be inside the archived source directory")
    if output.exists() or output.is_symlink():
        parser.error(f"Refusing to overwrite an existing output path: {output}")
    temporary = ROOT / "tmp" / f"experiments-{stamp}"
    env = dict(os.environ)
    env.update({"SF": "10", "GLAP_CONFIG_JSON": "{}", "BENCHMARK_QUERY_VARIANT": "",
                "GLAP_PYTHON": sys.executable, "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONPATH": str(ROOT / "analysis") + os.pathsep + env.get("PYTHONPATH", ""),
                "TMPDIR": str(temporary), "GLAP_SERVICE_RUNTIME_DIR": str(temporary / "service"),
                "GLAP_SERVICE_PID_FILE": str(temporary / "service/benchmark_service.pid"),
                "GLAP_SERVICE_LOG": str(temporary / "service/benchmark_service.log"),
                "GLAP_SERVICE_OUTPUT_ROOT": str(output / "service"),
                "NEO4J_LOG_DIR": str(temporary / "neo4j-logs"),
                "GLAP_HARDWARE_LOG_ROOT": str(temporary / "hardware"),
                "GLAP_INGESTION_TMP_ROOT": str(temporary / "ingestion")})
    stages, rerun_cases = plan(output, temporary, env, gpu_rerun=args.gpu_rerun)
    _, cases = plan(output, temporary, env)
    # Include reused CPU cases in final validation.
    cases = list(dict.fromkeys(cases + rerun_cases))
    print(f"Results: {output}\nLogs and temporary files: {temporary}", flush=True)
    if args.dry_run:
        if source is not None:
            print(f"Reuse source: {source}")
            for relative in reuse_paths():
                print(f"Reuse (copy and verify): {relative}")
            print(f"New measurements: {len(rerun_cases)} directories / {30 * len(rerun_cases)} cases; "
                  f"reused CPU measurements: {len(cases) - len(rerun_cases)} directories.")
        print("Before all stages: read GPU UUID and default power limit (350 W on this RTX 3090), "
              "restore with nvidia-smi -i UUID -pl DEFAULT_W (sudo -n if needed), and verify.")
        print("Before and after every stage: verify the same GPU remains at its default power limit; "
              "stop on mismatch. Power checks are recorded in the temporary gpu_power.jsonl log.")
        for name, command in stages:
            print(f"{name}: {shlex.join(command)}")
        print(f"Final validation: {len(cases)} query directories, {30 * len(cases)} measured cases; no external baseline reruns.")
        print("Preflight on execution: datasets, matching first 30 parameters, dependencies, idle devices/services, "
              + ("source compatibility and CPU result coverage." if source is not None else "cold-cache permissions.")
              + " Dry-run does not read or change GPU power.")
        return
    reuse_info = validate_reuse_source(source) if source is not None else None
    preflight(env, ingestion=source is None, full_sf100=True)
    output.mkdir(parents=True, exist_ok=False)
    temporary.mkdir(parents=True, exist_ok=False)
    (temporary / "neo4j-logs").mkdir()
    # Nsight's text logs are temporary; binary profiles remain experiment evidence.
    for base, label in ((output / "scale", "scale"), (output / "case_study/cpu_parallel", "case")):
        (base / "nsys").mkdir(parents=True)
        logs = temporary / f"nsys-logs-{label}"
        logs.mkdir()
        (base / "nsys/logs").symlink_to(logs, target_is_directory=True)
    metadata = {"started_utc": stamp, "output_root": str(output), "temporary_root": str(temporary),
                "commands": stages, "status": "running",
                "runtime_inputs": {key: env.get(key) for key in
                                   ("LDBC_ROOT", "LDBC_CYPHER_ROOT", "LDBC_PARAMETERS_ROOT", "NEO4J_DATA_DIR", "NEO4J_CSV_DIR")},
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "git_status": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True)}
    manifest = output / "run.json"
    manifest.write_text(json.dumps(metadata, indent=2) + "\n")
    try:
        if source is not None:
            metadata.update(reuse=reuse_info, rerun_query_directories=len(rerun_cases))
            copy_reused_inputs(source, output)
        power = restore_gpu_power(temporary)
        metadata.update(gpu_power=power, gpu_power_log=str(temporary / "gpu_power.jsonl"))
        manifest.write_text(json.dumps(metadata, indent=2) + "\n")
        execute(stages, output, temporary, env, power)
        check_gpu_power(power, temporary, "before:finalize")
        finalize(output, cases, source=source)
    except (Exception, KeyboardInterrupt) as error:
        metadata.update(status="failed", error=str(error))
        raise
    else:
        metadata["status"] = "complete"
        print(f"Complete: {output / 'summary.json'}", flush=True)
    finally:
        manifest.write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(f"Experiment suite failed: {error}")
