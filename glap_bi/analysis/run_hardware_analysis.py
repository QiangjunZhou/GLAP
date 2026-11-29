#!/usr/bin/env python3
"""Run bandwidth, placement, profiling, and utilization analysis.

Requires --source-root and writes to results/hardware-analysis by default.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import re
import select
import shlex
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, TextIO, Tuple


ANALYSIS_ROOT = Path(__file__).resolve().parent
GLAP_ROOT = ANALYSIS_ROOT.parent
REPO_ROOT = GLAP_ROOT.parent
TOOL_ROOT = GLAP_ROOT / "tools" / "hardware_analysis"
ANALYSIS_SCRIPT = ANALYSIS_ROOT / "hardware_analysis.py"
PROFILE_BINARY = GLAP_ROOT / "test" / "benchmark_server_profile"
DEFAULT_RESULTS_ROOT = GLAP_ROOT / "results" / "hardware-analysis"
QUERIES = ("11", "18")
SCALE_FACTORS = (10, 30, 100)
UTILIZATION_QUERIES = ("10a", "10b", "11", "18")
UTILIZATION_SF = 10
PARAMETERS_PER_BATCH = 30
NCU_METRICS = (
    "gpu__time_duration.sum",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_atom.sum",
)


def timestamp() -> str:
    return dt.datetime.now(dt.timezone.utc).astimezone().isoformat()


def command_text(command: Sequence[str]) -> str:
    return " ".join(shlex.quote(part) for part in command)


def read_process_cpu_ticks(pid: int, proc_root: Path = Path("/proc")) -> int:
    stat_text = (proc_root / str(pid) / "stat").read_text()
    closing_parenthesis = stat_text.rfind(")")
    if closing_parenthesis < 0:
        raise ValueError(f"Malformed process stat for PID {pid}")
    fields = stat_text[closing_parenthesis + 1:].split()
    if len(fields) <= 12:
        raise ValueError(f"Incomplete process stat for PID {pid}")
    return int(fields[11]) + int(fields[12])


def normalized_cpu_utilization(
    previous_ticks: int,
    current_ticks: int,
    elapsed_s: float,
    clock_ticks: int,
    thread_budget: int,
) -> float:
    if elapsed_s <= 0 or clock_ticks <= 0 or thread_budget <= 0:
        raise ValueError("CPU utilization inputs must be positive")
    tick_delta = current_ticks - previous_ticks
    if tick_delta < 0:
        raise ValueError("Process CPU time moved backwards")
    return tick_delta / clock_ticks / elapsed_s / thread_budget * 100.0


def parse_gpu_utilization(text: str) -> float:
    value = float(text.strip().rstrip("%").strip())
    if value < 0.0 or value > 100.0:
        raise ValueError(f"GPU utilization is outside [0, 100]: {value}")
    return value


def canonicalize_result(value: object) -> object:
    if isinstance(value, dict):
        return {key: canonicalize_result(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        items = [canonicalize_result(item) for item in value]
        return sorted(items, key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")))
    return value


def canonicalize_payload_text(payload: str) -> object:
    try:
        return canonicalize_result(json.loads(payload))
    except json.JSONDecodeError:
        timing_line = re.compile(
            r"^(?:CUDA:\s+)?(?:Average\s+)?.*\btime for (?:all queries|each query):"
        )
        lines = [line.strip() for line in payload.splitlines()]
        result_lines = [line for line in lines if line and not timing_line.match(line)]
        return sorted(result_lines)


def payload_digest(payload: object) -> str:
    if isinstance(payload, str):
        canonical = canonicalize_payload_text(payload)
    else:
        canonical = canonicalize_result(payload)
    serialized = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def measurement_complete(started: float, target_s: float, now: Optional[float] = None) -> bool:
    current = time.monotonic() if now is None else now
    return current - started >= target_s


def validate_sampler_exit(returncode: Optional[int], requested_stop: bool) -> None:
    if not requested_stop and returncode is not None:
        raise RuntimeError(f"GPU sampler exited unexpectedly with status {returncode}")


class UtilizationSampler:
    def __init__(
        self,
        pid: int,
        thread_budget: int,
        interval_ms: int,
        gpu_index: int,
    ) -> None:
        self.pid = pid
        self.thread_budget = thread_budget
        self.interval_ms = interval_ms
        self.gpu_index = gpu_index
        self.clock_ticks = int(os.sysconf("SC_CLK_TCK"))
        self.command = [
            "nvidia-smi",
            "--id",
            str(gpu_index),
            "--query-gpu=utilization.gpu",
            "--format=csv,noheader,nounits",
            f"--loop-ms={interval_ms}",
        ]
        self.process: Optional[subprocess.Popen[str]] = None
        self.thread: Optional[threading.Thread] = None
        self.samples: List[Dict[str, float]] = []
        self.error: Optional[BaseException] = None
        self.started_at = ""
        self.start_monotonic = 0.0
        self.previous_monotonic = 0.0
        self.previous_ticks = 0
        self.requested_stop = False

    def start(self) -> None:
        self.started_at = timestamp()
        self.start_monotonic = time.monotonic()
        self.previous_monotonic = self.start_monotonic
        self.previous_ticks = read_process_cpu_ticks(self.pid)
        self.process = subprocess.Popen(
            self.command,
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        if self.process.stdout is None:
            raise RuntimeError("GPU sampler stdout is unavailable")
        first_line = self.process.stdout.readline()
        if not first_line:
            stderr = self.process.stderr.read() if self.process.stderr else ""
            raise RuntimeError(f"GPU sampler failed to start: {stderr.strip()}")
        parse_gpu_utilization(first_line)
        self.previous_monotonic = time.monotonic()
        self.previous_ticks = read_process_cpu_ticks(self.pid)
        self.thread = threading.Thread(target=self._read_samples, name="gpu-utilization-sampler", daemon=True)
        self.thread.start()

    def _read_samples(self) -> None:
        assert self.process is not None and self.process.stdout is not None
        try:
            for line in self.process.stdout:
                now = time.monotonic()
                current_ticks = read_process_cpu_ticks(self.pid)
                elapsed_s = now - self.previous_monotonic
                self.samples.append(
                    {
                        "elapsed_ms": (now - self.start_monotonic) * 1000.0,
                        "cpu_utilization_pct": normalized_cpu_utilization(
                            self.previous_ticks,
                            current_ticks,
                            elapsed_s,
                            self.clock_ticks,
                            self.thread_budget,
                        ),
                        "gpu_utilization_pct": parse_gpu_utilization(line),
                    }
                )
                self.previous_monotonic = now
                self.previous_ticks = current_ticks
        except BaseException as error:
            if not self.requested_stop:
                self.error = error

    def stop(self, runner: "ExperimentRunner") -> List[Dict[str, float]]:
        if self.process is None:
            raise RuntimeError("GPU sampler was not started")
        validate_sampler_exit(self.process.poll(), requested_stop=False)
        self.requested_stop = True
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=5)
        if self.thread is not None:
            self.thread.join(timeout=5)
            if self.thread.is_alive():
                raise RuntimeError("GPU sampler reader did not stop")
        duration_s = time.monotonic() - self.start_monotonic
        runner.log_command(self.command, REPO_ROOT, self.started_at, duration_s, self.process.returncode)
        if self.error is not None:
            raise RuntimeError(f"GPU sampler failed: {self.error}") from self.error
        return list(self.samples)


class ProtocolWorker:
    def __init__(self, runner: "ExperimentRunner", sf: int, output_dir: Path, log_path: Path) -> None:
        self.runner = runner
        self.command = [
            str(PROFILE_BINARY),
            "serve",
            "--sf",
            str(sf),
            "--output-dir",
            str(output_dir),
        ]
        self.started_at = timestamp()
        self.start_monotonic = time.monotonic()
        self.stderr_path = runner.temporary_log_path(log_path.with_suffix(".stderr.log"))
        self.stderr_handle: TextIO = self.stderr_path.open("w")
        self.protocol_handle: TextIO = log_path.open("w")
        self.process = subprocess.Popen(
            self.command,
            cwd=GLAP_ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr_handle,
            text=True,
            bufsize=1,
        )

    def send(self, line: str, timeout_s: float) -> Dict[str, object]:
        if self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError("Benchmark worker pipes are unavailable")
        if self.process.poll() is not None:
            raise RuntimeError(f"Benchmark worker exited with status {self.process.returncode}")
        self.process.stdin.write(line + "\n")
        self.process.stdin.flush()
        deadline = time.monotonic() + timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Benchmark worker response exceeded {timeout_s:.1f} seconds")
            ready, _, _ = select.select([self.process.stdout], [], [], remaining)
            if not ready:
                raise TimeoutError(f"Benchmark worker response exceeded {timeout_s:.1f} seconds")
            response_line = self.process.stdout.readline()
            if response_line == "":
                raise RuntimeError(f"Benchmark worker exited with status {self.process.poll()}")
            response_line = response_line.strip()
            if not response_line.startswith("{"):
                continue
            response = json.loads(response_line)
            logged = dict(response)
            if "payload" in logged:
                logged["payload_sha256"] = payload_digest(logged.pop("payload"))
            self.protocol_handle.write(json.dumps(logged, sort_keys=True) + "\n")
            self.protocol_handle.flush()
            if response.get("ok") is False:
                raise RuntimeError(f"Benchmark worker failed: {response}")
            return response

    def close(self, timeout_s: float) -> None:
        try:
            self.send("EXIT", timeout_s)
            self.process.wait(timeout=timeout_s)
            if self.process.returncode != 0:
                raise RuntimeError(f"Benchmark worker exited with status {self.process.returncode}")
        except BaseException:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5)
            raise
        finally:
            self._finish_log()

    def abort(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        self._finish_log()

    def _finish_log(self) -> None:
        if not self.protocol_handle.closed:
            self.protocol_handle.close()
        if not self.stderr_handle.closed:
            self.stderr_handle.close()
        if getattr(self, "_logged", False):
            return
        self._logged = True
        self.runner.log_command(
            self.command,
            GLAP_ROOT,
            self.started_at,
            time.monotonic() - self.start_monotonic,
            self.process.returncode if self.process.returncode is not None else -1,
        )


class ExperimentRunner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.results_root = args.results_root.resolve()
        self.source_root = args.source_root.resolve()
        self.results_root.mkdir(parents=True, exist_ok=True)
        self.command_log = self.results_root / "commands.jsonl"

    def temporary_log_path(self, path: Path) -> Path:
        root = os.environ.get("GLAP_HARDWARE_LOG_ROOT")
        if root and path.suffix == ".log":
            target = Path(root) / path.relative_to(self.results_root)
            target.parent.mkdir(parents=True, exist_ok=True)
            return target
        return path

    def log_command(self,
                    command: Sequence[str],
                    cwd: Path,
                    started: str,
                    duration_s: float,
                    returncode: int) -> None:
        record = {
            "started_at": started,
            "duration_s": duration_s,
            "cwd": str(cwd),
            "command": list(command),
            "command_text": command_text(command),
            "returncode": returncode,
        }
        with self.command_log.open("a") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    def run(self,
            command: Sequence[str],
            *,
            cwd: Path = GLAP_ROOT,
            input_text: str | None = None,
            stdout_path: Path | None = None,
            stderr_path: Path | None = None,
            timeout_s: int | None = None,
            check: bool = True) -> subprocess.CompletedProcess[str]:
        started = timestamp()
        begin = time.monotonic()
        print(f"[{started}] {command_text(command)}", flush=True)
        if stdout_path is not None:
            stdout_path = self.temporary_log_path(stdout_path)
        if stderr_path is not None:
            stderr_path = self.temporary_log_path(stderr_path)
        stdout_handle = stdout_path.open("w") if stdout_path else subprocess.PIPE
        stderr_handle = stderr_path.open("w") if stderr_path else subprocess.PIPE
        try:
            completed = subprocess.run(
                list(command),
                cwd=cwd,
                input=input_text,
                text=True,
                stdout=stdout_handle,
                stderr=stderr_handle,
                timeout=timeout_s,
                check=False,
            )
        finally:
            if stdout_path and hasattr(stdout_handle, "close"):
                stdout_handle.close()
            if stderr_path and hasattr(stderr_handle, "close"):
                stderr_handle.close()
        duration = time.monotonic() - begin
        self.log_command(command, cwd, started, duration, completed.returncode)
        if check and completed.returncode != 0:
            stderr = completed.stderr if isinstance(completed.stderr, str) else ""
            raise RuntimeError(f"Command failed ({completed.returncode}): {command_text(command)}\n{stderr}")
        return completed

    def capture(self, command: Sequence[str], cwd: Path = REPO_ROOT) -> str:
        completed = self.run(command, cwd=cwd)
        return completed.stdout.strip()

    def collect_metadata(self) -> None:
        print("Collecting environment metadata", flush=True)
        commands = {
            "uname": ["uname", "-a"],
            "lscpu": ["lscpu"],
            "numa": ["numactl", "--hardware"],
            "nvidia_smi_query": [
                "nvidia-smi",
                "--query-gpu=name,pci.bus_id,memory.total,driver_version,clocks.max.memory,clocks.max.sm,power.limit",
                "--format=csv,noheader",
            ],
            "nvidia_smi_full": ["nvidia-smi", "-q"],
            "nvidia_topology": ["nvidia-smi", "topo", "-m"],
            "nvcc": ["nvcc", "--version"],
            "nsys": ["nsys", "--version"],
            "ncu": ["ncu", "--version"],
            "git_head": ["git", "rev-parse", "HEAD"],
            "git_status": ["git", "status", "--short"],
        }
        captured: Dict[str, str] = {}
        for key, command in commands.items():
            try:
                captured[key] = self.capture(command)
            except Exception as error:
                captured[key] = f"ERROR: {error}"

        full_smi = captured.get("nvidia_smi_full", "")
        pcie = {
            "gpu_device_max_generation": extract_first(full_smi, r"Device Max\s*:\s*(\d+)"),
            "host_max_generation": extract_first(full_smi, r"Host Max\s*:\s*(\d+)"),
            "max_link_width": extract_first(full_smi, r"Link Width\s*\n\s*Max\s*:\s*(\d+x)"),
        }
        metadata_path = self.results_root / "environment.json"
        previous = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        metadata = {
            "captured_at": timestamp(),
            "results_root": str(self.results_root),
            "source_root": str(self.source_root),
            "pcie": pcie,
            "commands": captured,
        }
        for key, value in previous.items():
            if key not in metadata:
                metadata[key] = value
        metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")

    def update_environment(self, section: str, values: Mapping[str, object]) -> None:
        path = self.results_root / "environment.json"
        metadata = json.loads(path.read_text()) if path.exists() else {}
        metadata[section] = dict(values)
        path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")

    def foreign_gpu_processes(self, allowed_pids: Iterable[int] = ()) -> List[Dict[str, object]]:
        allowed = set(allowed_pids)
        output = self.capture(
            [
                "nvidia-smi",
                "--id",
                str(self.args.gpu_index),
                "--query-compute-apps=pid,process_name",
                "--format=csv,noheader,nounits",
            ]
        )
        processes: List[Dict[str, object]] = []
        for line in output.splitlines():
            if not line.strip():
                continue
            fields = [field.strip() for field in line.split(",", 1)]
            try:
                pid = int(fields[0])
            except ValueError as error:
                raise RuntimeError(f"Cannot parse GPU process row: {line}") from error
            if pid not in allowed:
                processes.append({"pid": pid, "process_name": fields[1] if len(fields) > 1 else ""})
        return processes

    def collect_gpu_baseline(self) -> List[float]:
        command = [
            "nvidia-smi",
            "--id",
            str(self.args.gpu_index),
            "--query-gpu=utilization.gpu",
            "--format=csv,noheader,nounits",
            f"--loop-ms={self.args.utilization_sample_ms}",
        ]
        started = timestamp()
        begin = time.monotonic()
        process = subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        samples: List[float] = []
        assert process.stdout is not None
        deadline = begin + self.args.gpu_baseline_seconds
        while time.monotonic() < deadline:
            remaining = deadline - time.monotonic()
            ready, _, _ = select.select([process.stdout], [], [], max(remaining, 0.0))
            if not ready:
                break
            line = process.stdout.readline()
            if not line:
                break
            samples.append(parse_gpu_utilization(line))
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        self.log_command(command, REPO_ROOT, started, time.monotonic() - begin, process.returncode)
        if not samples:
            stderr = process.stderr.read().strip() if process.stderr else ""
            raise RuntimeError(f"No idle GPU baseline samples were collected: {stderr}")
        minimum_samples = max(
            1,
            int(self.args.gpu_baseline_seconds * 1000.0 / self.args.utilization_sample_ms) - 2,
        )
        if len(samples) < minimum_samples:
            raise RuntimeError(
                f"Incomplete idle GPU baseline: expected at least {minimum_samples}, found {len(samples)}"
            )
        return samples

    def prepare_parameters(self) -> None:
        selected: List[Dict[str, object]] = []
        for sf in SCALE_FACTORS:
            for query in QUERIES:
                source = (
                    self.source_root
                    / "case_study"
                    / "cpu_parallel"
                    / "cpu_parallel_on"
                    / f"output-sf{sf}"
                    / "auto"
                    / query
                    / "timings-breakdown.csv"
                )
                with source.open(newline="") as handle:
                    rows = list(csv.DictReader(handle, delimiter="|"))
                if len(rows) != 30:
                    raise ValueError(f"Expected 30 parameters in {source}, found {len(rows)}")
                latencies = [float(row["engine_time_ms"]) for row in rows]
                median_latency = statistics.median(latencies)
                param_index = min(
                    range(len(rows)),
                    key=lambda index: (abs(latencies[index] - median_latency), index),
                )
                try:
                    source_label = str(source.relative_to(GLAP_ROOT))
                except ValueError:
                    source_label = str(source)
                selected.append(
                    {
                        "sf": sf,
                        "query": f"BI{query}",
                        "param_index": param_index,
                        "engine_time_ms": latencies[param_index],
                        "median_engine_time_ms": median_latency,
                        "absolute_distance_ms": abs(latencies[param_index] - median_latency),
                        "parameters": rows[param_index]["parameters"],
                        "source": source_label,
                    }
                )
        write_csv(
            self.results_root / "parameter_selection.csv",
            [
                "sf",
                "query",
                "param_index",
                "engine_time_ms",
                "median_engine_time_ms",
                "absolute_distance_ms",
                "parameters",
                "source",
            ],
            selected,
        )

    def build_tools(self) -> None:
        self.run(["make"], cwd=TOOL_ROOT)
        self.run(["make", "profile"], cwd=GLAP_ROOT, timeout_s=self.args.build_timeout)

    def run_bandwidth(self) -> None:
        raw_path = self.results_root / "bandwidth_raw.csv"
        if raw_path.exists() and not self.args.force:
            print(f"Skipping existing bandwidth data: {raw_path}", flush=True)
            return
        command = [
            str(TOOL_ROOT / "bandwidth_benchmark"),
            "--bytes",
            self.args.bytes,
            "--transfer-bytes",
            self.args.transfer_bytes,
            "--warmups",
            str(self.args.warmups),
            "--repetitions",
            str(self.args.repetitions),
            "--cpu-threads",
            "1,16",
            "--output",
            str(raw_path),
        ]
        self.run(command, cwd=GLAP_ROOT, timeout_s=self.args.bandwidth_timeout)

    def run_parameter_batch(
        self,
        worker: ProtocolWorker,
        query: str,
        output_dir: Path,
        reference_hashes: Dict[int, str],
    ) -> None:
        for param_index in range(PARAMETERS_PER_BATCH):
            payload = self.common_payload(query, "auto", param_index, output_dir)
            payload["placement_summary"] = False
            response = worker.send(
                protocol_line("RUN", payload),
                timeout_s=self.args.utilization_query_timeout,
            )
            if "payload" not in response:
                raise RuntimeError(f"Missing result payload for BI{query} parameter {param_index}")
            digest = payload_digest(response["payload"])
            expected = reference_hashes.setdefault(param_index, digest)
            if digest != expected:
                raise RuntimeError(
                    f"Result hash mismatch for BI{query} parameter {param_index}: {digest} != {expected}"
                )

    def run_utilization(self) -> None:
        raw_root = self.results_root / "raw"
        sample_path = raw_root / "device_utilization_samples.csv"
        window_path = raw_root / "device_utilization_windows.csv"
        if sample_path.exists() and window_path.exists() and not self.args.force:
            print(f"Skipping existing utilization data: {window_path}", flush=True)
            return
        if not (self.source_root / "placement").exists():
            raise ValueError(f"Placement input not found: {self.source_root / 'placement'}")

        foreign = self.foreign_gpu_processes()
        if foreign:
            raise RuntimeError(f"GPU {self.args.gpu_index} has other compute processes: {foreign}")
        baseline = self.collect_gpu_baseline()
        baseline_median = statistics.median(baseline)
        baseline_max = max(baseline)
        if baseline_median > 0.0 or baseline_max > self.args.gpu_idle_max_pct:
            raise RuntimeError(
                f"GPU {self.args.gpu_index} is not idle: median {baseline_median:.1f}%, "
                f"maximum {baseline_max:.1f}%"
            )

        raw_root.mkdir(parents=True, exist_ok=True)
        worker = ProtocolWorker(
            self,
            UTILIZATION_SF,
            raw_root / "utilization_service",
            raw_root / "utilization_protocol.jsonl",
        )
        sample_rows: List[Dict[str, object]] = []
        window_rows: List[Dict[str, object]] = []
        try:
            for query in UTILIZATION_QUERIES:
                reference_hashes: Dict[int, str] = {}
                query_output = raw_root / "utilization_service" / f"bi{query}"
                for window_index in range(self.args.utilization_windows):
                    self.run_parameter_batch(worker, query, query_output, reference_hashes)
                    if len(reference_hashes) != PARAMETERS_PER_BATCH:
                        raise RuntimeError(f"Incomplete reference hashes for BI{query}")
                    foreign = self.foreign_gpu_processes([worker.process.pid])
                    if foreign:
                        raise RuntimeError(
                            f"GPU {self.args.gpu_index} acquired other compute processes: {foreign}"
                        )

                    sampler = UtilizationSampler(
                        worker.process.pid,
                        thread_budget=16,
                        interval_ms=self.args.utilization_sample_ms,
                        gpu_index=self.args.gpu_index,
                    )
                    sampler.start()
                    measurement_start = time.monotonic()
                    completed_batches = 0
                    try:
                        while True:
                            self.run_parameter_batch(worker, query, query_output, reference_hashes)
                            completed_batches += 1
                            if measurement_complete(measurement_start, self.args.utilization_window_s):
                                break
                        measurement_end = time.monotonic()
                    finally:
                        collected = sampler.stop(self)

                    elapsed_s = measurement_end - measurement_start
                    start_offset_ms = (measurement_start - sampler.start_monotonic) * 1000.0
                    cutoff_ms = (measurement_end - sampler.start_monotonic) * 1000.0
                    samples = [
                        {
                            **sample,
                            "elapsed_ms": sample["elapsed_ms"] - start_offset_ms,
                        }
                        for sample in collected
                        if start_offset_ms <= sample["elapsed_ms"] <= cutoff_ms
                    ]
                    validate_sample_series(samples, elapsed_s, self.args.utilization_sample_ms)
                    cpu_mean = statistics.fmean(sample["cpu_utilization_pct"] for sample in samples)
                    gpu_mean = statistics.fmean(sample["gpu_utilization_pct"] for sample in samples)
                    for sample_index, sample in enumerate(samples):
                        sample_rows.append(
                            {
                                "query": f"BI{query}",
                                "sf": UTILIZATION_SF,
                                "mode": "AUTO",
                                "window": window_index,
                                "sample": sample_index,
                                **sample,
                            }
                        )
                    window_rows.append(
                        {
                            "query": f"BI{query}",
                            "sf": UTILIZATION_SF,
                            "mode": "AUTO",
                            "window": window_index,
                            "cpu_thread_budget": 16,
                            "sample_interval_ms": self.args.utilization_sample_ms,
                            "window_target_s": self.args.utilization_window_s,
                            "elapsed_s": elapsed_s,
                            "completed_batches": completed_batches,
                            "parameters_per_batch": PARAMETERS_PER_BATCH,
                            "samples": len(samples),
                            "cpu_utilization_mean_pct": cpu_mean,
                            "gpu_utilization_mean_pct": gpu_mean,
                        }
                    )
                    print(
                        f"BI{query} window {window_index + 1}/{self.args.utilization_windows}: "
                        f"{elapsed_s:.2f}s, {completed_batches} batches, {len(samples)} samples",
                        flush=True,
                    )
        except BaseException:
            worker.abort()
            raise
        else:
            worker.close(self.args.utilization_query_timeout)

        write_csv(
            sample_path,
            [
                "query",
                "sf",
                "mode",
                "window",
                "sample",
                "elapsed_ms",
                "cpu_utilization_pct",
                "gpu_utilization_pct",
            ],
            sample_rows,
        )
        write_csv(
            window_path,
            [
                "query",
                "sf",
                "mode",
                "window",
                "cpu_thread_budget",
                "sample_interval_ms",
                "window_target_s",
                "elapsed_s",
                "completed_batches",
                "parameters_per_batch",
                "samples",
                "cpu_utilization_mean_pct",
                "gpu_utilization_mean_pct",
            ],
            window_rows,
        )
        self.update_environment(
            "utilization",
            {
                "completed_at": timestamp(),
                "queries": [f"BI{query}" for query in UTILIZATION_QUERIES],
                "sf": UTILIZATION_SF,
                "mode": "AUTO",
                "windows_per_query": self.args.utilization_windows,
                "window_target_s": self.args.utilization_window_s,
                "parameters_per_batch": PARAMETERS_PER_BATCH,
                "sample_interval_ms": self.args.utilization_sample_ms,
                "cpu_thread_budget": 16,
                "gpu_index": self.args.gpu_index,
                "gpu_idle_max_pct": self.args.gpu_idle_max_pct,
                "gpu_baseline_samples_pct": baseline,
                "gpu_baseline_median_pct": baseline_median,
                "gpu_baseline_max_pct": baseline_max,
                "result_hash": "SHA-256 over timing-free canonical result lines with duplicates preserved",
            },
        )

    def selections(self) -> List[Dict[str, str]]:
        path = self.results_root / "parameter_selection.csv"
        with path.open(newline="") as handle:
            return list(csv.DictReader(handle))

    def validate_existing_results(self) -> None:
        output: List[Dict[str, object]] = []
        for selection in self.selections():
            sf = int(selection["sf"])
            query = selection["query"][2:] if selection["query"].startswith("BI") else selection["query"]
            index = int(selection["param_index"])
            payloads: Dict[str, str] = {}
            parameters: Dict[str, str] = {}
            for mode in ("cpu", "gpu", "auto"):
                path = (
                    self.source_root
                    / "case_study"
                    / "cpu_parallel"
                    / "cpu_parallel_on"
                    / f"output-sf{sf}"
                    / mode
                    / query
                    / "results.csv"
                )
                lines = path.read_text().splitlines()
                if index >= len(lines):
                    raise ValueError(f"Parameter index {index} is missing from {path}")
                parts = lines[index].split("|", 3)
                if len(parts) != 4:
                    raise ValueError(f"Malformed result row in {path}: {lines[index][:200]}")
                parameters[mode] = parts[2]
                payloads[mode] = parts[3]
            parameters_match = len(set(parameters.values())) == 1
            payloads_match = len(set(payloads.values())) == 1
            output.append(
                {
                    "sf": sf,
                    "query": f"BI{query}",
                    "param_index": index,
                    "parameters_match": str(parameters_match).lower(),
                    "payloads_match": str(payloads_match).lower(),
                    "parameters": parameters["auto"],
                }
            )
            if not parameters_match or not payloads_match:
                raise ValueError(f"CPU/GPU/AUTO result mismatch for BI{query} SF{sf} parameter {index}")
        write_csv(
            self.results_root / "result_validation.csv",
            ["sf", "query", "param_index", "parameters_match", "payloads_match", "parameters"],
            output,
        )

    def common_payload(self, query: str, mode: str, param_index: int, output_dir: Path) -> Dict[str, object]:
        return {
            "query": query,
            "mode": mode,
            "param_index": param_index,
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
            "output_dir": str(output_dir),
        }

    def run_placement(self) -> None:
        selections = {(int(row["sf"]), row["query"][2:] if row["query"].startswith("BI") else row["query"]): int(row["param_index"])
                      for row in self.selections()}
        for sf in SCALE_FACTORS:
            sf_root = self.results_root / "placement" / "raw" / f"sf{sf}"
            completion = sf_root / "complete.json"
            if completion.exists() and not self.args.force:
                print(f"Skipping existing placement run: SF{sf}", flush=True)
                continue
            protocol: List[str] = []
            for query in QUERIES:
                query_root = sf_root / f"bi{query}"
                query_root.mkdir(parents=True, exist_ok=True)
                warmup = self.common_payload(query, "auto", selections[(sf, query)], query_root / "service")
                warmup["placement_summary"] = False
                protocol.append(protocol_line("WARMUP", warmup))
                for param_index in range(30):
                    payload = self.common_payload(query, "auto", param_index, query_root / "service")
                    payload.update(
                        {
                            "placement_summary": True,
                            "summary_dir": str(query_root),
                            "run_label": f"param_{param_index:03d}",
                        }
                    )
                    protocol.append(protocol_line("RUN", payload))
            protocol.extend(["EXIT", ""])
            stdout_path = sf_root / "serve.stdout.jsonl"
            stderr_path = sf_root / "serve.stderr.log"
            sf_root.mkdir(parents=True, exist_ok=True)
            command = [str(PROFILE_BINARY), "serve", "--sf", str(sf), "--output-dir", str(sf_root / "service")]
            self.run(
                command,
                input_text="\n".join(protocol),
                stdout_path=stdout_path,
                stderr_path=stderr_path,
                timeout_s=self.args.placement_timeout,
            )
            validate_protocol_output(stdout_path, expected_runs=60)
            placement_files = list(sf_root.glob("bi*/param_*/placement_summary.csv"))
            if len(placement_files) != 60:
                raise RuntimeError(f"Expected 60 placement files for SF{sf}, found {len(placement_files)}")
            completion.write_text(json.dumps({"completed_at": timestamp(), "files": len(placement_files)}, indent=2) + "\n")

    def run_profiles(self) -> None:
        for selection in self.selections():
            sf = int(selection["sf"])
            query_name = selection["query"]
            query = query_name[2:] if query_name.startswith("BI") else query_name
            param_index = int(selection["param_index"])
            nsys_summary = self.run_nsys(sf, query, param_index)
            self.run_ncu(sf, query, param_index, nsys_summary)

    def run_nsys(self, sf: int, query: str, param_index: int) -> Dict[str, object]:
        output_dir = self.results_root / "nsys" / f"sf{sf}" / f"bi{query}"
        output_dir.mkdir(parents=True, exist_ok=True)
        report_base = output_dir / "profile"
        report_path = report_base.with_suffix(".nsys-rep")
        summary_path = output_dir / "summary.csv"
        if report_path.exists() and summary_path.exists() and not self.args.force:
            return read_csv(summary_path)[0]

        payload = self.common_payload(query, "gpu", param_index, output_dir / "service")
        protocol = "\n".join(
            [
                protocol_line("WARMUP", payload),
                "PROFILE_START",
                protocol_line("RUN", payload),
                "PROFILE_STOP",
                "EXIT",
                "",
            ]
        )
        command = [
            "nsys",
            "profile",
            "--trace=cuda,nvtx,osrt,openmp",
            "--cuda-memory-usage=true",
            "--sample=none",
            "--cpuctxsw=none",
            "--capture-range=cudaProfilerApi",
            "--kill=none",
            "--force-overwrite=true",
            "--output",
            str(report_base),
            str(PROFILE_BINARY),
            "serve",
            "--sf",
            str(sf),
            "--output-dir",
            str(output_dir / "service"),
        ]
        stdout_path = output_dir / "profile.stdout.jsonl"
        stderr_path = output_dir / "profile.stderr.log"
        self.run(
            command,
            input_text=protocol,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            timeout_s=self.args.profile_timeout,
        )
        validate_protocol_output(stdout_path, expected_runs=1)
        if not report_path.exists():
            raise RuntimeError(f"Nsight Systems report was not created: {report_path}")

        reports: Dict[str, Path] = {}
        for report in ("cuda_gpu_kern_sum", "cuda_api_sum", "cuda_gpu_mem_time_sum", "cuda_gpu_mem_size_sum"):
            prefix = output_dir / report
            self.run(
                ["nsys", "stats", "--force-export=true", "--report", report, "--format", "csv,column", "--output", str(prefix), str(report_path)],
                timeout_s=self.args.stats_timeout,
            )
            generated = output_dir / f"{report}_{report}.csv"
            if not generated.exists():
                raise RuntimeError(f"Nsight Systems stats file was not created: {generated}")
            reports[report] = generated

        kernel_rows = read_csv(reports["cuda_gpu_kern_sum"])
        if not kernel_rows:
            raise RuntimeError(f"No GPU kernels were recorded for BI{query} SF{sf}")
        kernel_total_ns = sum(float(row["Total Time (ns)"]) for row in kernel_rows)
        dominant = max(kernel_rows, key=lambda row: float(row["Total Time (ns)"]))
        api_rows = read_csv(reports["cuda_api_sum"])
        api_total_ns = sum(float(row["Total Time (ns)"]) for row in api_rows)
        mem_rows = read_csv(reports["cuda_gpu_mem_size_sum"])
        sizes_mb = {row["Operation"]: float(row["Total (MB)"]) for row in mem_rows}
        h2d_mb = sizes_mb.get("[CUDA memcpy Host-to-Device]", 0.0)
        dtoh_mb = sizes_mb.get("[CUDA memcpy Device-to-Host]", 0.0)
        summary: Dict[str, object] = {
            "sf": sf,
            "query": f"BI{query}",
            "param_index": param_index,
            "dominant_kernel": dominant["Name"],
            "dominant_kernel_filter": kernel_identifier(dominant["Name"]),
            "dominant_kernel_time_pct": float(dominant["Total Time (ns)"]) / kernel_total_ns * 100.0,
            "dominant_kernel_total_ms": float(dominant["Total Time (ns)"]) / 1.0e6,
            "kernel_total_ms": kernel_total_ns / 1.0e6,
            "kernel_instances": sum(int(row["Instances"]) for row in kernel_rows),
            "cuda_api_total_ms": api_total_ns / 1.0e6,
            "h2d_mib": h2d_mb * 1.0e6 / (1024.0 * 1024.0),
            "dtoh_mib": dtoh_mb * 1.0e6 / (1024.0 * 1024.0),
        }
        write_csv(summary_path, list(summary), [summary])
        return summary

    def run_ncu(self,
                sf: int,
                query: str,
                param_index: int,
                nsys_summary: Mapping[str, object]) -> Dict[str, object]:
        output_dir = self.results_root / "ncu" / f"sf{sf}" / f"bi{query}"
        output_dir.mkdir(parents=True, exist_ok=True)
        raw_path = output_dir / "metrics.csv"
        summary_path = output_dir / "summary.csv"
        if raw_path.exists() and summary_path.exists() and not self.args.force:
            return read_csv(summary_path)[0]

        payload = self.common_payload(query, "gpu", param_index, output_dir / "service")
        protocol = "\n".join(
            [
                protocol_line("WARMUP", payload),
                "PROFILE_START",
                protocol_line("RUN", payload),
                "PROFILE_STOP",
                "EXIT",
                "",
            ]
        )
        identifier = str(nsys_summary["dominant_kernel_filter"])
        command = [
            "ncu",
            "--csv",
            "--log-file",
            str(raw_path),
            "--profile-from-start",
            "off",
            "--kernel-name-base",
            "demangled",
            "--kernel-name",
            f"regex:.*{re.escape(identifier)}.*",
            "--launch-count",
            str(self.args.ncu_launch_count),
            "--metrics",
            ",".join(NCU_METRICS),
            str(PROFILE_BINARY),
            "serve",
            "--sf",
            str(sf),
            "--output-dir",
            str(output_dir / "service"),
        ]
        stdout_path = output_dir / "profile.stdout.jsonl"
        stderr_path = output_dir / "profile.stderr.log"
        self.run(
            command,
            input_text=protocol,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            timeout_s=self.args.ncu_timeout,
        )
        validate_protocol_output(stdout_path, expected_runs=1)
        summary = summarize_ncu(raw_path, sf, query, param_index)
        write_csv(summary_path, list(summary), [summary])
        return summary

    def finalize(self, section: str = "all") -> None:
        self.run(
            [
                sys.executable,
                str(ANALYSIS_SCRIPT),
                "--source-root",
                str(self.source_root),
                "--results-root",
                str(self.results_root),
                "--section",
                section,
            ]
        )


def extract_first(text: str, pattern: str) -> str:
    match = re.search(pattern, text, flags=re.MULTILINE)
    return match.group(1) if match else "unknown"


def encode_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def protocol_line(command: str, payload: Mapping[str, object]) -> str:
    return "\t".join([command, *(f"{key}={encode_value(value)}" for key, value in payload.items())])


def validate_protocol_output(path: Path, expected_runs: int) -> None:
    responses: List[Dict[str, object]] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            responses.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    failures = [response for response in responses if response.get("ok") is False]
    if failures:
        raise RuntimeError(f"Benchmark worker failed: {failures[0]}")
    runs = [response for response in responses if "payload" in response]
    if len(runs) != expected_runs:
        raise RuntimeError(f"Expected {expected_runs} RUN responses in {path}, found {len(runs)}")


def validate_sample_series(
    samples: Sequence[Mapping[str, float]],
    elapsed_s: float,
    interval_ms: int,
) -> None:
    if elapsed_s <= 0 or interval_ms <= 0:
        raise ValueError("Sample interval and elapsed time must be positive")
    minimum_samples = max(1, int(elapsed_s * 1000.0 / interval_ms) - 2)
    if len(samples) < minimum_samples:
        raise RuntimeError(
            f"Incomplete utilization samples: expected at least {minimum_samples}, found {len(samples)}"
        )
    elapsed_values = [float(sample["elapsed_ms"]) for sample in samples]
    if any(later <= earlier for earlier, later in zip(elapsed_values, elapsed_values[1:])):
        raise RuntimeError("Utilization sample timestamps are not strictly increasing")
    gaps = [later - earlier for earlier, later in zip(elapsed_values, elapsed_values[1:])]
    if gaps and max(gaps) > interval_ms * 3.0:
        raise RuntimeError(f"Utilization sampler gap is too large: {max(gaps):.1f} ms")


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, fields: Sequence[str], rows: Iterable[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def kernel_identifier(name: str) -> str:
    prefix = name.split("<", 1)[0].split("(", 1)[0]
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", prefix)
    if not tokens:
        raise ValueError(f"Cannot derive a kernel identifier from: {name}")
    return tokens[-1]


def parse_metric_value(text: str) -> float:
    value = text.strip().replace(",", "")
    if value in {"", "n/a", "N/A"}:
        return 0.0
    return float(value)


def summarize_ncu(path: Path, sf: int, query: str, param_index: int) -> Dict[str, object]:
    lines = path.read_text().splitlines()
    header_index = next((index for index, line in enumerate(lines) if line.startswith('"ID","Process ID"')), None)
    if header_index is None:
        raise RuntimeError(f"Nsight Compute CSV header was not found in {path}")
    rows = list(csv.DictReader(lines[header_index:]))
    metric_rows = [row for row in rows if "Metric Name" in row and row.get("Metric Name")]
    if not metric_rows:
        raise RuntimeError(f"No Nsight Compute metric rows found in {path}")

    launches: Dict[str, Dict[str, float]] = {}
    for row in metric_rows:
        launch_id = row.get("ID", str(len(launches)))
        launches.setdefault(launch_id, {})[row["Metric Name"]] = parse_metric_value(row["Metric Value"])

    duration_metric = "gpu__time_duration.sum"
    weights = {launch_id: metrics.get(duration_metric, 0.0) for launch_id, metrics in launches.items()}
    if not any(weights.values()):
        weights = {launch_id: 1.0 for launch_id in launches}

    def weighted(metric: str) -> float:
        present = [(weights[launch_id], metrics[metric]) for launch_id, metrics in launches.items() if metric in metrics]
        if not present:
            return 0.0
        total_weight = sum(weight for weight, _ in present)
        return sum(weight * value for weight, value in present) / total_weight

    atomic_metric = "l1tex__t_sectors_pipe_lsu_mem_global_op_atom.sum"
    summary: Dict[str, object] = {
        "sf": sf,
        "query": f"BI{query}",
        "param_index": param_index,
        "profiled_kernel_launches": len(launches),
        "achieved_occupancy_pct": weighted("sm__warps_active.avg.pct_of_peak_sustained_active"),
        "sm_throughput_pct": weighted("sm__throughput.avg.pct_of_peak_sustained_elapsed"),
        "dram_throughput_pct": weighted("dram__throughput.avg.pct_of_peak_sustained_elapsed"),
        "long_scoreboard_stall_pct": weighted("smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"),
        "global_atomic_sectors": sum(metrics.get(atomic_metric, 0.0) for metrics in launches.values()),
    }
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=("all", "prepare", "bandwidth", "placement", "profile", "utilization", "analysis"),
        default="all",
    )
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--bytes", default="2GiB")
    parser.add_argument("--transfer-bytes", default="512MiB")
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--ncu-launch-count", type=int, default=32)
    parser.add_argument("--utilization-windows", type=int, default=5)
    parser.add_argument("--utilization-window-s", type=float, default=10.0)
    parser.add_argument("--utilization-sample-ms", type=int, default=200)
    parser.add_argument("--utilization-query-timeout", type=float, default=300.0)
    parser.add_argument("--gpu-baseline-seconds", type=float, default=2.0)
    parser.add_argument("--gpu-idle-max-pct", type=float, default=5.0)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--build-timeout", type=int, default=1800)
    parser.add_argument("--bandwidth-timeout", type=int, default=900)
    parser.add_argument("--placement-timeout", type=int, default=7200)
    parser.add_argument("--profile-timeout", type=int, default=3600)
    parser.add_argument("--ncu-timeout", type=int, default=7200)
    parser.add_argument("--stats-timeout", type=int, default=600)
    args = parser.parse_args()
    positive = {
        "utilization_windows": args.utilization_windows,
        "utilization_window_s": args.utilization_window_s,
        "utilization_sample_ms": args.utilization_sample_ms,
        "utilization_query_timeout": args.utilization_query_timeout,
        "gpu_baseline_seconds": args.gpu_baseline_seconds,
    }
    invalid = [name for name, value in positive.items() if value <= 0]
    if invalid:
        parser.error(f"The following options must be positive: {', '.join(invalid)}")
    if args.gpu_idle_max_pct < 0 or args.gpu_idle_max_pct > 100:
        parser.error("--gpu-idle-max-pct must be in [0, 100]")
    if args.gpu_index < 0:
        parser.error("--gpu-index must be non-negative")
    return args


def main() -> None:
    args = parse_args()
    runner = ExperimentRunner(args)
    runner.collect_metadata()

    if args.phase in {"all", "prepare", "placement", "profile"}:
        runner.prepare_parameters()
        runner.validate_existing_results()

    if args.phase in {"all", "prepare"}:
        runner.build_tools()
    if args.phase in {"all", "bandwidth"}:
        if args.phase == "bandwidth":
            runner.build_tools()
        runner.run_bandwidth()
    if args.phase in {"all", "placement"}:
        if args.phase == "placement":
            runner.build_tools()
        runner.run_placement()
    if args.phase in {"all", "profile"}:
        if args.phase == "profile":
            runner.build_tools()
        runner.run_profiles()
    if args.phase in {"all", "utilization"}:
        if args.phase == "utilization":
            runner.build_tools()
        runner.run_utilization()
    if args.phase in {"all", "analysis"}:
        runner.finalize("all")
    elif args.phase == "utilization":
        runner.finalize("utilization")


if __name__ == "__main__":
    main()
