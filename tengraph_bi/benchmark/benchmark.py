#!/usr/bin/env python3
"""Standalone benchmark driver for the TenGraph reproduction."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
import re
import socket
import time
from datetime import date
from pathlib import Path
from urllib import parse, request
from urllib.error import HTTPError

import neo4j

try:
    from .reporting import write_benchmark_summary
    from .queries import (
        MAIN_TIMING_HEADER,
        STATUS_HEADER,
        TIMING_HEADER,
        TenGraphQueryError,
        execute_query,
        load_parameter_rows,
        load_result_mapping,
        sanitize_status_error,
    )
except ImportError:
    from reporting import write_benchmark_summary
    from queries import (
        MAIN_TIMING_HEADER,
        STATUS_HEADER,
        TIMING_HEADER,
        TenGraphQueryError,
        execute_query,
        load_parameter_rows,
        load_result_mapping,
        sanitize_status_error,
    )


TENGRAPH_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = TENGRAPH_ROOT.parent
DEFAULT_OUTPUT_ROOT = TENGRAPH_ROOT / "results"
DEFAULT_PARAMETERS_ROOT = (
    REPO_ROOT / "glap_bi" / "dataset" / "ldbc" / "parameters"
)
DEFAULT_COMMON_ROOT = REPO_ROOT / "ldbc_snb_bi" / "common"
SUPPORTED_VARIANTS = [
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
]
EXECUTION_MODES = ["cpu", "gpu"]
BATCH_DATE = date(2012, 11, 29)
BATCH_TYPE = "power"


def parse_csv_list(value: str):
    return [item.strip() for item in value.split(",") if item.strip()]


def selected_variants(args):
    if args.query_variant:
        variants = [args.query_variant]
    elif args.query_variants:
        variants = parse_csv_list(args.query_variants)
    elif args.experiment == "query":
        variants = ["1"]
    else:
        variants = list(SUPPORTED_VARIANTS)
    invalid = [item for item in variants if item not in SUPPORTED_VARIANTS]
    if invalid:
        raise ValueError(
            f"unsupported TenGraph query variant(s): {', '.join(invalid)}"
        )
    return variants


def selected_modes(args):
    if args.tengraph_mode:
        modes = [args.tengraph_mode]
    elif args.tengraph_modes:
        modes = parse_csv_list(args.tengraph_modes)
    elif args.experiment == "query":
        modes = ["cpu"]
    else:
        modes = list(EXECUTION_MODES)
    invalid = [item for item in modes if item not in EXECUTION_MODES]
    if invalid:
        raise ValueError(
            f"unsupported TenGraph mode(s): {', '.join(invalid)}"
        )
    return modes


def post_json(url: str, payload: dict, timeout: float):
    encoded = json.dumps(payload).encode("utf-8")
    http_request = request.Request(
        url,
        data=encoded,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(http_request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        detail = f": {body}" if body else ""
        raise RuntimeError(
            f"HTTP {error.code} from {url}{detail}"
        ) from error
    except socket.timeout as error:
        raise RuntimeError(
            f"request to {url} timed out after {timeout:.0f}s"
        ) from error


class TenGraphService:
    def __init__(self, control_url: str, request_timeout: float):
        self.control_url = control_url.rstrip("/")
        self.request_timeout = request_timeout

    def ensure_running(self):
        try:
            with request.urlopen(
                f"{self.control_url}/health", timeout=2
            ) as response:
                payload = json.loads(response.read().decode("utf-8"))
                if response.status == 200 and payload.get("ok", False):
                    return
        except Exception:
            pass
        raise RuntimeError(
            f"TenGraph service is not reachable at {self.control_url}; "
            "run bash scripts/start.sh from tengraph_bi"
        )

    def warmup(self, variant: str, sf: str, mode: str, config: dict):
        response = post_json(
            parse.urljoin(self.control_url + "/", "tengraph/warmup"),
            {
                "query": variant,
                "sf": str(sf),
                "mode": mode,
                "config": config,
            },
            self.request_timeout,
        )
        if not response.get("ok", False):
            raise TenGraphQueryError(
                str(response.get("status", "error")),
                str(response.get("error", "TenGraph warmup failed")),
            )
        return response


def output_filename(prefix: str, warmup: bool):
    return f"{prefix}-warmup.csv" if warmup else f"{prefix}.csv"


def _write_status(
    handle, tool: str, sf: str, variant: str, index: int, status: str, error=""
):
    handle.write(
        f"{tool}|{sf}|{variant}|{index}|{status}|{error}\n"
    )
    handle.flush()


def _write_precomputation(
    timings,
    breakdown,
    tool: str,
    sf: str,
    variant: str,
    duration: float,
):
    if duration <= 0.0:
        return
    key = f"q{variant}precomputation"
    timings.write(
        f"{tool}|{sf}|{BATCH_DATE}|{BATCH_TYPE}|{key}||"
        f"{duration:.6f}\n"
    )
    timings.flush()
    breakdown.write(
        f"{tool}|{sf}|{BATCH_DATE}|{BATCH_TYPE}|{key}||"
        "0.000|0.000|0.000|0.000|0.000|0.000|0.000|"
        f"{duration * 1000.0:.3f}|0.000\n"
    )
    breakdown.flush()


def _write_breakdown(
    handle,
    tool: str,
    sf: str,
    variant: str,
    parameters: str,
    diagnostics: dict,
):
    handle.write(
        f"{tool}|{sf}|{BATCH_DATE}|{BATCH_TYPE}|{variant}|{parameters}|"
        f"{diagnostics['end_to_end_s'] * 1000.0:.3f}|"
        f"{diagnostics['service_total_s'] * 1000.0:.3f}|"
        f"{diagnostics['engine_time_s'] * 1000.0:.3f}|"
        f"{diagnostics['param_prepare_s'] * 1000.0:.3f}|"
        f"{diagnostics['result_serialize_s'] * 1000.0:.3f}|"
        f"{diagnostics['client_normalize_s'] * 1000.0:.3f}|"
        f"{diagnostics['external_overhead_s'] * 1000.0:.3f}|"
        f"{diagnostics['precomputation_s'] * 1000.0:.3f}|"
        f"{diagnostics['cuda_total_ms']:.3f}\n"
    )
    handle.flush()


def run_query_pass(
    *,
    session,
    service: TenGraphService,
    query_spec: str,
    result_mapping,
    parameters_root: Path,
    output_root: Path,
    sf: str,
    variant: str,
    mode: str,
    warmup: bool,
    parameter_limit: int,
    config: dict,
    query_url: str,
    test: bool,
):
    query_number = int(re.sub(r"[^0-9]", "", variant))
    output_dir = output_root / f"output-sf{sf}" / mode / variant
    output_dir.mkdir(parents=True, exist_ok=True)
    tool = f"TenGraph-{mode.upper()}"
    start = time.perf_counter()

    with ExitStack() as stack:
        results = stack.enter_context(
            (output_dir / output_filename("results", warmup)).open(
                "w", encoding="utf-8"
            )
        )
        timings = stack.enter_context(
            (output_dir / output_filename("timings", warmup)).open(
                "w", encoding="utf-8"
            )
        )
        breakdown = stack.enter_context(
            (
                output_dir
                / output_filename("timings-breakdown", warmup)
            ).open("w", encoding="utf-8")
        )
        statuses = stack.enter_context(
            (output_dir / output_filename("status", warmup)).open(
                "w", encoding="utf-8"
            )
        )
        timings.write(MAIN_TIMING_HEADER)
        breakdown.write(TIMING_HEADER)
        statuses.write(STATUS_HEADER)

        if warmup:
            try:
                response = service.warmup(variant, sf, mode, config)
                _write_precomputation(
                    timings,
                    breakdown,
                    tool,
                    sf,
                    variant,
                    float(
                        response.get("precomputation_time_s", 0.0) or 0.0
                    ),
                )
            except TenGraphQueryError as error:
                _write_status(
                    statuses,
                    tool,
                    sf,
                    variant,
                    -1,
                    error.status,
                    sanitize_status_error(error),
                )
                parameter_limit = 0

        parameter_rows = load_parameter_rows(
            parameters_root, sf, variant
        )
        for index, parameter_row in enumerate(
            parameter_rows[:parameter_limit]
        ):
            parameter_json = json.dumps(parameter_row)
            try:
                rows_json, diagnostics = execute_query(
                    session,
                    query_spec,
                    query_number,
                    variant,
                    sf,
                    index,
                    mode,
                    service_url=query_url,
                    config=config,
                    result_mapping=result_mapping,
                )
            except TenGraphQueryError as error:
                _write_status(
                    statuses,
                    tool,
                    sf,
                    variant,
                    index,
                    error.status,
                    sanitize_status_error(error),
                )
                continue
            except Exception as error:
                _write_status(
                    statuses,
                    tool,
                    sf,
                    variant,
                    index,
                    "error",
                    sanitize_status_error(error),
                )
                if test:
                    raise
                continue

            timings.write(
                f"{tool}|{sf}|{BATCH_DATE}|{BATCH_TYPE}|{variant}|"
                f"{parameter_json}|{diagnostics['end_to_end_s']:.9f}\n"
            )
            timings.flush()
            _write_breakdown(
                breakdown,
                tool,
                sf,
                variant,
                parameter_json,
                diagnostics,
            )
            results.write(
                f"{query_number}|{variant}|{parameter_json}|{rows_json}\n"
            )
            results.flush()
            _write_status(
                statuses, tool, sf, variant, index, "success"
            )

    duration = time.perf_counter() - start
    benchmark_path = output_dir / output_filename("benchmark", warmup)
    benchmark_path.write_text(
        f"time\n{duration:.6f}\n", encoding="utf-8"
    )


def experiment_output_root(args):
    base = (Path(args.output_root) if args.output_root else
            DEFAULT_OUTPUT_ROOT / f"benchmark-sf{args.scale_factor}")
    return base.resolve() / args.experiment


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment",
        choices=["benchmark", "query"],
        default="benchmark",
    )
    parser.add_argument("--scale_factor", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--pgtuning", action="store_true")
    parser.add_argument("--queries", action="store_true")
    parser.add_argument("--backend", choices=["tengraph"], default="tengraph")
    parser.add_argument(
        "--tengraph-query-url",
        default=os.environ.get(
            "TENGRAPH_SERVICE_QUERY_URL",
            "http://host.docker.internal:8081/tengraph/query",
        ),
    )
    parser.add_argument(
        "--tengraph-control-url",
        default=os.environ.get(
            "TENGRAPH_SERVICE_CONTROL_URL", "http://127.0.0.1:8081"
        ),
    )
    parser.add_argument(
        "--tengraph-request-timeout",
        type=float,
        default=float(os.environ.get("TENGRAPH_REQUEST_TIMEOUT", "7200")),
    )
    parser.add_argument("--tengraph-mode", choices=EXECUTION_MODES)
    parser.add_argument("--tengraph-modes")
    parser.add_argument(
        "--output-root",
        default=os.environ.get("TENGRAPH_OUTPUT_ROOT"),
        help="Result root; defaults to results/benchmark-sf<sf>. Adds <experiment>/ below it.",
    )
    parser.add_argument("--query-variant", default="")
    parser.add_argument("--query-variants", default="")
    parser.add_argument(
        "--parameters-root",
        default=os.environ.get(
            "LDBC_PARAMETERS_ROOT", str(DEFAULT_PARAMETERS_ROOT)
        ),
    )
    parser.add_argument(
        "--common-root",
        default=os.environ.get(
            "LDBC_COMMON_ROOT", str(DEFAULT_COMMON_ROOT)
        ),
    )
    parser.add_argument("--config-json", default="{}")
    return parser


def main():
    args = build_parser().parse_args()
    del args.validate
    del args.queries
    data_dir = Path(args.data_dir)
    if not (data_dir / "initial_snapshot").is_dir():
        raise FileNotFoundError(
            f"initial snapshot does not exist below {data_dir}"
        )

    variants = selected_variants(args)
    modes = selected_modes(args)
    parameters_root = Path(args.parameters_root).resolve()
    result_mapping = load_result_mapping(Path(args.common_root).resolve())
    output_root = experiment_output_root(args)
    config = json.loads(args.config_json)
    service = TenGraphService(
        args.tengraph_control_url, args.tengraph_request_timeout
    )
    service.ensure_running()
    query_spec = (Path(__file__).parent / "proxy.cypher").read_text(
        encoding="utf-8"
    )
    measured_limit = 1 if args.test else (100 if args.pgtuning else 30)
    warmup_limit = 1 if args.test else 3

    driver = neo4j.GraphDatabase.driver("bolt://localhost:7687")
    try:
        with driver.session() as session:
            for mode in modes:
                for variant in variants:
                    print(
                        f"================ Q{variant} {mode.upper()} "
                        f"SF{args.scale_factor} ================",
                        flush=True,
                    )
                    for warmup, limit in (
                        (True, warmup_limit),
                        (False, measured_limit),
                    ):
                        run_query_pass(
                            session=session,
                            service=service,
                            query_spec=query_spec,
                            result_mapping=result_mapping,
                            parameters_root=parameters_root,
                            output_root=output_root,
                            sf=args.scale_factor,
                            variant=variant,
                            mode=mode,
                            warmup=warmup,
                            parameter_limit=limit,
                            config=dict(config),
                            query_url=args.tengraph_query_url,
                            test=args.test,
                        )
                    time.sleep(1)
    finally:
        driver.close()
    summary = write_benchmark_summary(output_root, measured_limit)
    print(f"Benchmark summary saved to {summary}", flush=True)


if __name__ == "__main__":
    main()
