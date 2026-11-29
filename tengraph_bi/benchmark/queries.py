"""Neo4j/APOC query execution and TenGraph result normalization."""

from __future__ import annotations

import csv
import importlib.util
import json
import time
from pathlib import Path
from typing import Iterable

from neo4j.exceptions import Neo4jError


TIMING_HEADER = (
    "tool|sf|day|batch_type|q|parameters|end_to_end_ms|"
    "service_total_ms|engine_time_ms|param_prepare_ms|"
    "result_serialize_ms|client_normalize_ms|external_overhead_ms|"
    "precomputation_ms|cuda_total_ms\n"
)
STATUS_HEADER = "tool|sf|q|param_index|status|error\n"
MAIN_TIMING_HEADER = "tool|sf|day|batch_type|q|parameters|time\n"


class TenGraphQueryError(RuntimeError):
    """Structured service or proxy failure."""

    def __init__(self, status: str, message: str):
        super().__init__(message)
        self.status = status


def load_result_mapping(common_root: Path):
    """Load the official LDBC result-column mapping without a Python package dependency."""
    mapping_path = common_root / "result_mapping.py"
    if not mapping_path.is_file():
        raise FileNotFoundError(
            f"LDBC result mapping does not exist: {mapping_path}"
        )
    spec = importlib.util.spec_from_file_location(
        "tengraph_ldbc_result_mapping", mapping_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load LDBC result mapping: {mapping_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.result_mapping


def load_parameter_rows(parameters_root: Path, sf: str, variant: str):
    """Read official parameters while retaining the public string representation."""
    path = parameters_root / f"parameters-sf{sf}" / f"bi-{variant}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"LDBC parameter file does not exist: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = []
        for typed_row in csv.DictReader(handle, delimiter="|"):
            rows.append(
                {
                    typed_name.split(":", 1)[0]: value
                    for typed_name, value in typed_row.items()
                }
            )
    return rows


def _read_proxy_response(tx, query_spec: str, parameters: dict):
    records = tx.run(query_spec, parameters)
    record = records.single()
    if record is None:
        return {}
    return dict(record["value"])


def _is_apoc_read_timeout(error: Neo4jError) -> bool:
    message = str(error)
    return (
        "apoc.load.jsonParams" in message
        and (
            "SocketTimeoutException" in message
            or "Read timed out" in message
        )
    )


def _ordered_rows(query_number: int, rows: Iterable[dict], result_mapping):
    mapping = result_mapping[query_number]
    return [
        {
            descriptor["name"]: row.get(descriptor["name"])
            for descriptor in mapping
        }
        for row in rows
    ]


def execute_query(
    session,
    query_spec: str,
    query_number: int,
    variant: str,
    sf: str,
    parameter_index: int,
    mode: str,
    service_url: str,
    config: dict,
    result_mapping,
):
    """Run one measured request through Neo4j/APOC and normalize its rows."""
    start = time.perf_counter()
    try:
        response = session.write_transaction(
            _read_proxy_response,
            query_spec,
            {
                "serviceUrl": service_url,
                "queryVariant": variant,
                "sf": str(sf),
                "paramIndex": parameter_index,
                "mode": mode,
                "config": config,
            },
        )
    except Neo4jError as error:
        if _is_apoc_read_timeout(error):
            raise TenGraphQueryError(
                "timeout",
                (
                    f"Q{variant} exceeded the Neo4j/APOC HTTP read timeout; "
                    "increase TENGRAPH_REQUEST_TIMEOUT and restart the stack"
                ),
            ) from error
        raise

    normalize_start = time.perf_counter()
    if not response.get("ok", False):
        raise TenGraphQueryError(
            str(response.get("status", "error")),
            str(response.get("error", "unknown TenGraph service error")),
        )
    rows = _ordered_rows(
        query_number, response.get("rows", []), result_mapping
    )
    serialized_rows = json.dumps(rows)
    normalize_time = time.perf_counter() - normalize_start
    end_to_end = time.perf_counter() - start

    service_total = float(response.get("service_total_s", 0.0) or 0.0)
    result_serialize = float(
        response.get("result_serialize_s", 0.0) or 0.0
    )
    external_overhead = max(
        0.0,
        end_to_end - service_total - result_serialize - normalize_time,
    )
    diagnostics = {
        "end_to_end_s": end_to_end,
        "service_total_s": service_total,
        "engine_time_s": float(
            response.get("engine_time_s", 0.0) or 0.0
        ),
        "param_prepare_s": float(
            response.get("param_prepare_s", 0.0) or 0.0
        ),
        "result_serialize_s": result_serialize,
        "client_normalize_s": normalize_time,
        "external_overhead_s": external_overhead,
        "precomputation_s": float(
            response.get("precomputation_time_s", 0.0) or 0.0
        ),
        "cuda_total_ms": float(
            response.get("cuda_total_ms", 0.0) or 0.0
        ),
    }
    return serialized_rows, diagnostics


def sanitize_status_error(error: BaseException) -> str:
    return str(error).replace("|", "/").replace("\r", " ").replace("\n", " ")
