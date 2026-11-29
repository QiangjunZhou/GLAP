import csv
import datetime
import json
import sys
import re
import time
from io import StringIO
from pathlib import Path

from neo4j.exceptions import Neo4jError

from paths import LDBC_COMMON_ROOT, LDBC_CYPHER_ROOT

sys.path.append(str(LDBC_COMMON_ROOT))
from result_mapping import result_mapping

PRECOMPUTATION_QUERY_KEYS = {
    4: "q4precomputation",
    6: "q6precomputation",
    19: "q19precomputation",
    20: "q20precomputation",
}

GLAP_TIMING_HEADER = (
    "tool|sf|day|batch_type|q|parameters|end_to_end_ms|service_total_ms|engine_time_ms|"
    "param_prepare_ms|result_serialize_ms|client_normalize_ms|external_overhead_ms|"
    "precomputation_ms|cuda_total_ms\n"
)


def convert_value_to_string(value, result_type, input):
    if result_type == "ID[]" or result_type == "INT[]" or result_type == "INT32[]" or result_type == "INT64[]":
        return [int(x) for x in value]
    elif result_type == "ID" or result_type == "INT" or result_type == "INT32" or result_type == "INT64":
        return int(value)
    elif result_type == "FLOAT" or result_type == "FLOAT32" or result_type == "FLOAT64":
        return float(value)
    elif result_type == "STRING[]":
        return value
    elif result_type == "STRING":
        return value
    elif result_type == "DATETIME":
        if input:
            return f"{datetime.datetime.strftime(value, '%Y-%m-%dT%H:%M:%S.%f')[:-3]}+00:00"
        else:
            return f"{datetime.datetime.strftime(value.to_native(), '%Y-%m-%dT%H:%M:%S.%f')[:-3]}+00:00"
    elif result_type == "DATE":
        if input:
            return datetime.datetime.strftime(value, '%Y-%m-%d')
        else:
            return datetime.datetime.strftime(value.to_native(), '%Y-%m-%d')
    elif result_type == "BOOL":
        return bool(value)
    else:
        raise ValueError(f"Result type {result_type} not found")

def cast_parameter_to_driver_input(value, parameter_type):
    if parameter_type == "ID[]" or parameter_type == "INT[]" or parameter_type == "INT32[]" or parameter_type == "INT64[]":
        return [int(x) for x in value.split(";")]
    elif parameter_type == "ID" or parameter_type == "INT" or parameter_type == "INT32" or parameter_type == "INT64":
        return int(value)
    elif parameter_type == "STRING[]":
        return value.split(";")
    elif parameter_type == "STRING":
        return value
    elif parameter_type == "DATETIME":
        dt = datetime.datetime.strptime(value, '%Y-%m-%dT%H:%M:%S.%f+00:00')
        return datetime.datetime(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second, dt.microsecond, tzinfo=datetime.timezone.utc)
    elif parameter_type == "DATE":
        dt = datetime.datetime.strptime(value, '%Y-%m-%d')
        return datetime.datetime(dt.year, dt.month, dt.day, tzinfo=datetime.timezone.utc)
    else:
        raise ValueError(f"Parameter type {parameter_type} not found")

def read_query_fun(tx, query_num, query_spec, query_parameters):
    results = tx.run(query_spec, query_parameters)
    mapping = result_mapping[query_num]
    result_tuples = [
            {
                result_descriptor["name"]: convert_value_to_string(result[i], result_descriptor["type"], False)
                for i, result_descriptor in enumerate(mapping)
            }
            for result in results
        ]

    return json.dumps(result_tuples)


def read_glap_query_fun(tx, query_spec, query_parameters):
    results = tx.run(query_spec, query_parameters)
    record = results.single()
    if record is None:
        return {}
    return record["value"]


def is_glap_apoc_read_timeout(exc):
    message = str(exc)
    return (
        "apoc.load.jsonParams" in message
        and "SocketTimeoutException" in message
        and "Read timed out" in message
    )


def convert_scalar_token(value, result_type):
    if result_type in {"ID", "INT", "INT32", "INT64"}:
        return int(value)
    if result_type in {"FLOAT", "FLOAT32", "FLOAT64"}:
        return float(value)
    if result_type == "BOOL":
        return value.lower() == "true"
    if result_type in {"STRING", "STRING[]"}:
        return value
    if result_type in {"DATETIME", "DATE"}:
        return value
    raise ValueError(f"Unsupported scalar result type {result_type}")


def split_glap_row(query_num, row):
    del query_num
    return next(csv.reader(StringIO(row)))


def parse_glap_payload(query_num, payload):
    lines = [line.rstrip() for line in payload.splitlines()]
    data_lines = []
    precomputation_time = None

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("==== "):
            continue
        if re.match(r"^\d+-Parameter:", stripped):
            continue
        if stripped.startswith("CUDA:"):
            continue
        if stripped.startswith("Average "):
            continue
        if " time for all queries:" in stripped:
            continue

        precompute_match = re.match(r"^Precomputation time:\s*([0-9.]+)\s*s$", stripped)
        if precompute_match is not None:
            precomputation_time = float(precompute_match.group(1))
            continue

        data_lines.append(stripped)

    mapping = result_mapping[query_num]
    rows = []
    for line in data_lines:
        tokens = split_glap_row(query_num, line)
        if len(tokens) != len(mapping):
            raise ValueError(
                f"Failed to normalize Q{query_num} row: expected {len(mapping)} values, got {len(tokens)} from '{line}'"
            )
        rows.append(
            {
                descriptor["name"]: convert_scalar_token(tokens[idx], descriptor["type"])
                for idx, descriptor in enumerate(mapping)
            }
        )

    return rows, precomputation_time


def normalize_glap_payload(query_num, payload):
    rows, precomputation_time = parse_glap_payload(query_num, payload)
    return json.dumps(rows), precomputation_time


def reorder_glap_rows(query_num, rows):
    mapping = result_mapping[query_num]
    ordered_rows = []
    for row in rows:
        ordered_rows.append(
            {
                descriptor["name"]: row.get(descriptor["name"])
                for descriptor in mapping
            }
        )
    return ordered_rows


def write_query_fun(tx, query_spec):
    tx.run(query_spec, {})


def run_query(session, query_num, query_variant, query_spec, query_parameters, test, backend="neo4j"):
    if test:
        print(f'Q{query_variant}: {query_parameters}')

    start = time.time()
    if backend == "glap":
        try:
            response = session.write_transaction(read_glap_query_fun, query_spec, query_parameters)
        except Neo4jError as exc:
            if is_glap_apoc_read_timeout(exc):
                raise RuntimeError(
                    f"Q{query_variant} failed because Neo4j/APOC timed out while reading the GLAP HTTP response. "
                    "Increase GLAP_APOC_HTTP_TIMEOUT_READ_MS and restart the benchmark stack. "
                    "GLAP_REQUEST_TIMEOUT only covers Python control and warmup requests, not the "
                    "apoc.load.jsonParams query path."
                ) from exc
            raise
        normalize_start = time.time()
        rows = reorder_glap_rows(query_num, response.get("rows", []))
        results = json.dumps(rows)
        normalize_end = time.time()
        precomputation_time = response.get("precomputation_time_s")
        diagnostics = {
            "end_to_end_s": 0.0,
            "service_total_s": float(response.get("service_total_s", 0.0)),
            "engine_time_s": float(response.get("engine_time_s", 0.0)),
            "param_prepare_s": float(response.get("param_prepare_s", 0.0)),
            "result_serialize_s": float(response.get("result_serialize_s", 0.0)),
            "client_normalize_s": max(0.0, normalize_end - normalize_start),
            "precomputation_s": float(response.get("precomputation_time_s", 0.0) or 0.0),
            "cuda_total_ms": float(response.get("cuda_total_ms", 0.0)),
        }
    else:
        results = session.write_transaction(read_query_fun, query_num, query_spec, query_parameters)
        precomputation_time = None
        diagnostics = None
    end = time.time()
    duration = end - start
    if diagnostics is not None:
        diagnostics["end_to_end_s"] = duration
    if test:
        print(f"-> {duration:.4f} seconds")
        print(f"-> {results}")
    return (results, duration, precomputation_time, diagnostics)


def run_queries(query_variants,
                parameter_csvs,
                session,
                sf,
                batch_id,
                batch_type,
                test,
                pgtuning,
                timings_file,
                results_file,
                parameter_limit=None,
                backend="neo4j",
                query_dir=None,
                glap_url=None,
                glap_mode="auto",
                glap_config=None,
                tool_name="Neo4j",
                engine_timings_file=None):
    start = time.time()
    query_root = Path(query_dir) if query_dir is not None else LDBC_CYPHER_ROOT / "queries"

    for query_variant in query_variants:
        query_num = int(re.sub("[^0-9]", "", query_variant))
        query_subvariant = re.sub("[^ab]", "", query_variant)
        precomputation_recorded = False

        print(f"========================= Q {query_num:02d}{query_subvariant.rjust(1)} =========================")
        query_file = open(query_root / f"bi-{query_num}.cypher", 'r')
        query_spec = query_file.read()
        query_file.close()

        parameters_csv = parameter_csvs[query_variant]

        i = 0
        for query_parameters in parameters_csv:
            i = i + 1

            query_parameters_converted = {k.split(":")[0]: cast_parameter_to_driver_input(v, k.split(":")[1]) for k, v in query_parameters.items()}

            query_parameters_split = {k.split(":")[0]: v for k, v in query_parameters.items()}
            query_parameters_tracking = dict(query_parameters_split)

            if backend == "glap":
                query_parameters_converted = {
                    "glapUrl": glap_url,
                    "queryVariant": query_variant,
                    "sf": str(sf),
                    "paramIndex": i - 1,
                    "glapMode": glap_mode,
                    "glapConfig": glap_config or {},
                }

            query_parameters_in_order = json.dumps(query_parameters_tracking)

            (results, duration, precomputation_time, diagnostics) = run_query(
                session, query_num, query_variant, query_spec, query_parameters_converted, test, backend=backend
            )

            if (
                backend == "glap"
                and precomputation_time is not None
                and precomputation_time > 0.0
                and not precomputation_recorded
                and query_num in PRECOMPUTATION_QUERY_KEYS
            ):
                timings_file.write(
                    f"{tool_name}|{sf}|{batch_id}|{batch_type}|{PRECOMPUTATION_QUERY_KEYS[query_num]}||{precomputation_time:.6f}\n"
                )
                timings_file.flush()
                precomputation_recorded = True
                duration = max(0.0, duration - precomputation_time)
                if engine_timings_file is not None:
                    engine_timings_file.write(
                        f"{tool_name}|{sf}|{batch_id}|{batch_type}|{PRECOMPUTATION_QUERY_KEYS[query_num]}||"
                        f"0.000|0.000|0.000|0.000|0.000|0.000|0.000|{precomputation_time * 1000.0:.3f}|0.000\n"
                    )
                    engine_timings_file.flush()

            timings_file.write(f"{tool_name}|{sf}|{batch_id}|{batch_type}|{query_variant}|{query_parameters_in_order}|{duration}\n")
            timings_file.flush()
            if engine_timings_file is not None and diagnostics is not None:
                external_overhead_s = max(
                    0.0,
                    diagnostics["end_to_end_s"] - diagnostics["service_total_s"] - diagnostics["client_normalize_s"],
                )
                engine_timings_file.write(
                    f"{tool_name}|{sf}|{batch_id}|{batch_type}|{query_variant}|{query_parameters_in_order}|"
                    f"{diagnostics['end_to_end_s'] * 1000.0:.3f}|{diagnostics['service_total_s'] * 1000.0:.3f}|"
                    f"{diagnostics['engine_time_s'] * 1000.0:.3f}|{diagnostics['param_prepare_s'] * 1000.0:.3f}|"
                    f"{diagnostics['result_serialize_s'] * 1000.0:.3f}|{diagnostics['client_normalize_s'] * 1000.0:.3f}|"
                    f"{external_overhead_s * 1000.0:.3f}|{diagnostics['precomputation_s'] * 1000.0:.3f}|"
                    f"{diagnostics['cuda_total_ms']:.3f}\n"
                )
                engine_timings_file.flush()
            results_file.write(f"{query_num}|{query_variant}|{query_parameters_in_order}|{results}\n")
            results_file.flush()

            if parameter_limit is not None and i >= parameter_limit:
                break

            # - test run: 1 query
            # - regular run: 30 queries
            # - paramgen tuning: 100 queries
            if (test) or (not pgtuning and i == 30) or (pgtuning and i == 100):
                break
            # # - regular run: all queries
            # if (test) or (pgtuning and i == 100):
            #     break

    return time.time() - start


def run_precomputations(sf, query_variants, session, batch_date, batch_type, timings_file, backend="neo4j", tool_name="Neo4j"):
    if backend != "neo4j":
        return

    query_root = LDBC_CYPHER_ROOT / "queries"

    if "19a" in query_variants or "19b" in query_variants:
        start = time.time()
        print("Creating graph (precomputing weights) for Q19")
        session.write_transaction(write_query_fun, open(query_root / "bi-19-drop-graph.cypher", 'r').read())
        session.write_transaction(write_query_fun, open(query_root / "bi-19-create-graph.cypher", 'r').read())
        end = time.time()
        duration = end - start
        timings_file.write(f"{tool_name}|{sf}|{batch_date}|{batch_type}|q19precomputation||{duration}\n")

    if "20a" in query_variants or "20b" in query_variants:
        start = time.time()
        print("Creating graph (precomputing weights) for Q20")
        session.write_transaction(write_query_fun, open(query_root / "bi-20-drop-graph.cypher", 'r').read())
        session.write_transaction(write_query_fun, open(query_root / "bi-20-create-graph.cypher", 'r').read())
        end = time.time()
        duration = end - start
        timings_file.write(f"{tool_name}|{sf}|{batch_date}|{batch_type}|q20precomputation||{duration}\n")
