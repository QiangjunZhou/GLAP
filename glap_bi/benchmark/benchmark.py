import argparse
import csv
import datetime
import json
import os
import re
import socket
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib import parse, request

from dateutil.relativedelta import relativedelta
import neo4j

from paths import (
    BENCHMARK_OUTPUT_ROOT,
    BENCHMARK_QUERIES_ROOT,
    GLAP_ROOT,
    LDBC_CYPHER_ROOT,
    LDBC_PARAMETERS_ROOT,
)
from queries import GLAP_TIMING_HEADER, run_precomputations, run_queries


QUERY_VARIANTS = [
    "1", "2a", "2b", "3", "4", "5", "6", "7", "8a", "8b", "9",
    "10a", "10b", "11", "12", "13", "14a", "14b", "15a", "15b",
    "16a", "16b", "17", "18", "19a", "19b", "20a", "20b",
]
GLAP_EXECUTION_MODES = ["cpu", "auto", "gpu"]
DEFAULT_BENCHMARK_RESULTS_ROOT = GLAP_ROOT / "results" / "benchmark"
CASE_STUDY_QUERY_VARIANTS = ["11", "18"]
STREAM_COUNTS = [1, 2, 4, 6, 8]
SCHEDULER_THRESHOLDS = [50.0, 100.0, 200.0]

INSERT_NODES = ["Comment", "Forum", "Person", "Post"]
INSERT_EDGES = [
    "Comment_hasCreator_Person", "Comment_hasTag_Tag", "Comment_isLocatedIn_Country",
    "Comment_replyOf_Comment", "Comment_replyOf_Post", "Forum_containerOf_Post",
    "Forum_hasMember_Person", "Forum_hasModerator_Person", "Forum_hasTag_Tag",
    "Person_hasInterest_Tag", "Person_isLocatedIn_City", "Person_knows_Person",
    "Person_likes_Comment", "Person_likes_Post", "Person_studyAt_University",
    "Person_workAt_Company", "Post_hasCreator_Person", "Post_hasTag_Tag",
    "Post_isLocatedIn_Country",
]
DELETE_NODES = ["Comment", "Post", "Forum", "Person"]
DELETE_EDGES = ["Forum_hasMember_Person", "Person_knows_Person", "Person_likes_Comment", "Person_likes_Post"]

DEFAULT_GLAP_CONFIG = {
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
    "traversal_r_case1_gpu": 100.0,
    "traversal_alpha": 100.0,
    "chunk_size": 64,
}


def tool_name_for_backend(backend):
    return "GLAP" if backend == "glap" else "Neo4j"


def write_batch_fun(tx, query_spec, batch, csv_file):
    result = tx.run(query_spec, batch=batch, csv_file=csv_file)
    return result.value()


def run_update(session, query_spec, batch, csv_file):
    result = session.write_transaction(write_batch_fun, query_spec, batch, csv_file)
    return result[0]


def run_batch_updates(session, data_dir, batch_date, insert_entities, delete_entities, insert_queries, delete_queries):
    batch_id = batch_date.strftime("%Y-%m-%d")
    batch_dir = f"batch_id={batch_id}"
    print(f"#################### {batch_dir} ####################")

    print("## Inserts")
    for entity in insert_entities:
        batch_path = f"{data_dir}/inserts/dynamic/{entity}/{batch_dir}"
        if not os.path.exists(batch_path):
            continue

        print(f"{entity}:")
        for csv_file in [f for f in os.listdir(batch_path) if f.endswith(".csv") or f.endswith(".csv.gz")]:
            print(f"- {entity}/{batch_dir}/{csv_file}")
            run_update(session, insert_queries[entity], batch_dir, csv_file)

    print("## Deletes")
    for entity in delete_entities:
        batch_path = f"{data_dir}/deletes/dynamic/{entity}/{batch_dir}"
        if not os.path.exists(batch_path):
            continue

        print(f"{entity}:")
        for csv_file in [f for f in os.listdir(batch_path) if f.endswith(".csv") or f.endswith(".csv.gz")]:
            print(f"- {entity}/{batch_dir}/{csv_file}")
            run_update(session, delete_queries[entity], batch_dir, csv_file)


def load_dml_queries():
    insert_entities = INSERT_NODES + INSERT_EDGES
    delete_entities = DELETE_NODES + DELETE_EDGES
    dml_root = LDBC_CYPHER_ROOT / "dml"

    insert_queries = {}
    for entity in insert_entities:
        with open(dml_root / f"ins-{entity}.cypher", "r") as insert_query_file:
            insert_queries[entity] = insert_query_file.read()

    delete_queries = {}
    for entity in delete_entities:
        with open(dml_root / f"del-{entity}.cypher", "r") as delete_query_file:
            delete_queries[entity] = delete_query_file.read()

    return insert_entities, delete_entities, insert_queries, delete_queries


def build_glap_config(config_json):
    config = dict(DEFAULT_GLAP_CONFIG)
    if config_json:
        config.update(json.loads(config_json))
    return config


def parse_csv_list(value):
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def merge_config(base_config, overrides):
    config = dict(base_config)
    config.update(overrides or {})
    return config


def parse_glap_modes(glap_mode, glap_modes, backend):
    if backend != "glap":
        return [None]

    selected_modes = []
    if glap_mode:
        selected_modes = [glap_mode]
    elif glap_modes:
        selected_modes = [mode.strip() for mode in glap_modes.split(",") if mode.strip()]
    else:
        selected_modes = list(GLAP_EXECUTION_MODES)

    invalid_modes = [mode for mode in selected_modes if mode not in GLAP_EXECUTION_MODES]
    if invalid_modes:
        raise ValueError(f"Unsupported GLAP mode(s): {', '.join(invalid_modes)}")

    return selected_modes


def post_json(url, payload, timeout=300):
    encoded = json.dumps(payload).encode("utf-8")
    req = request.Request(
        url,
        data=encoded,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            body = ""

        message = f"HTTP Error {exc.code} when POST {url}"
        if body:
            message += f": {body}"
        raise RuntimeError(message) from exc
    except socket.timeout as exc:
        raise RuntimeError(
            f"Timed out after {timeout:.0f}s when POST {url}. "
            "Increase --glap-request-timeout or GLAP_REQUEST_TIMEOUT for large-SF runs."
        ) from exc


def is_service_healthy(control_url):
    health_url = parse.urljoin(control_url if control_url.endswith("/") else control_url + "/", "health")
    try:
        with request.urlopen(health_url, timeout=2) as response:
            if response.status != 200:
                return False
            payload = json.loads(response.read().decode("utf-8"))
            return payload.get("ok", False)
    except Exception:
        return False


class GlapServiceManager:
    def __init__(self, control_url, request_timeout):
        self.control_url = control_url.rstrip("/")
        self.request_timeout = request_timeout

    def ensure_running(self):
        if is_service_healthy(self.control_url):
            return

        raise RuntimeError(
            f"GLAP service is not reachable at {self.control_url}. "
            f"Start the benchmark stack first with: bash {GLAP_ROOT}/benchmark/scripts/start.sh"
        )

    def warmup(self, query_variant, scale_factor, mode, glap_config):
        warmup_url = parse.urljoin(self.control_url + "/", "glap/warmup")
        warmup_config = dict(glap_config or {})
        warmup_config["placement_summary"] = False
        response = post_json(
            warmup_url,
            {
                "query": query_variant,
                "sf": str(scale_factor),
                "mode": mode,
                "config": warmup_config,
            },
            timeout=self.request_timeout,
        )
        if not response.get("ok", False):
            raise RuntimeError(response.get("error", "GLAP warmup failed"))
        return response


def build_glap_settings(args):
    config = build_glap_config(args.glap_config_json)
    manager = GlapServiceManager(
        control_url=args.glap_control_url,
        request_timeout=args.glap_request_timeout,
    )
    manager.ensure_running()

    return {
        "manager": manager,
        "query_url": args.glap_query_url,
        "config": config,
    }


def run_suffix(run_index):
    return "warmup" if run_index == 0 else ""


def output_filename(prefix, run_index):
    suffix = run_suffix(run_index)
    return f"{prefix}-{suffix}.csv" if suffix else f"{prefix}.csv"


def query_number_from_variant(query_variant):
    return int(re.sub("[^0-9]", "", query_variant))


def maybe_record_glap_warmup_precomputation(query_variant, scale_factor, batch_date, batch_type, warmup_response, timings_file, engine_timings_file, tool_name):
    precomputation_time = float(warmup_response.get("precomputation_time_s", 0.0) or 0.0)
    query_num = query_number_from_variant(query_variant)
    query_key = {
        4: "q4precomputation",
        6: "q6precomputation",
        19: "q19precomputation",
        20: "q20precomputation",
    }.get(query_num)
    if query_key is None or precomputation_time <= 0.0:
        return

    timings_file.write(f"{tool_name}|{scale_factor}|{batch_date}|{batch_type}|{query_key}||{precomputation_time:.6f}\n")
    timings_file.flush()

    if engine_timings_file is not None:
        engine_timings_file.write(
            f"{tool_name}|{scale_factor}|{batch_date}|{batch_type}|{query_key}||"
            f"0.000|0.000|0.000|0.000|0.000|0.000|0.000|{precomputation_time * 1000.0:.3f}|0.000\n"
        )
        engine_timings_file.flush()


def run_benchmark(scale_factor,
                  data_dir,
                  test,
                  validate,
                  pgtuning,
                  queries_only,
                  query_variant,
                  run_index,
                  backend="neo4j",
                  parameter_limit=None,
                  glap_settings=None,
                  glap_mode=None,
                  output_root=None,
                  glap_config_overrides=None):
    if backend == "glap" and not queries_only:
        raise ValueError("The GLAP benchmark flow only supports read-only query runs")

    driver = neo4j.GraphDatabase.driver("bolt://localhost:7687")
    session = driver.session()

    try:
        parameter_csvs = {
            query_variant: csv.DictReader(open(LDBC_PARAMETERS_ROOT / f"parameters-sf{scale_factor}" / f"bi-{query_variant}.csv"), delimiter="|")
        }

        insert_entities, delete_entities, insert_queries, delete_queries = load_dml_queries()

        output_root = Path(output_root) if output_root is not None else BENCHMARK_OUTPUT_ROOT / f"output-sf{scale_factor}"
        if backend == "glap":
            output_root = output_root / glap_mode
        output_dir = output_root / query_variant
        output_dir.mkdir(parents=True, exist_ok=True)
        active_glap_config = {}
        if glap_settings is not None:
            active_glap_config = merge_config(glap_settings["config"], glap_config_overrides)
            active_glap_config.setdefault("output_dir", str(output_dir / "service"))

        results_file = open(output_dir / output_filename("results", run_index), "w")
        timings_file = open(output_dir / output_filename("timings", run_index), "w")
        timings_file.write("tool|sf|day|batch_type|q|parameters|time\n")
        engine_timings_file = None
        if backend == "glap":
            engine_timings_file = open(output_dir / output_filename("timings-breakdown", run_index), "w")
            engine_timings_file.write(GLAP_TIMING_HEADER)

        network_start_date = datetime.date(2012, 11, 29)
        network_end_date = datetime.date(2013, 1, 1)
        test_end_date = datetime.date(2012, 12, 2)
        batch_size = relativedelta(days=1)
        batch_date = network_start_date
        benchmark_start = time.time()

        tool_name = tool_name_for_backend(backend)
        query_dir = BENCHMARK_QUERIES_ROOT if backend == "glap" else (LDBC_CYPHER_ROOT / "queries")

        if queries_only:
            batch_type = "power"
            if backend == "glap":
                warmup_response = glap_settings["manager"].warmup(query_variant, scale_factor, glap_mode, active_glap_config)
                maybe_record_glap_warmup_precomputation(
                    query_variant,
                    scale_factor,
                    batch_date,
                    batch_type,
                    warmup_response,
                    timings_file,
                    engine_timings_file,
                    tool_name,
                )

            run_precomputations(
                scale_factor,
                [query_variant],
                session,
                batch_date,
                batch_type,
                timings_file,
                backend=backend,
                tool_name=tool_name,
            )
            reads_time = run_queries(
                [query_variant],
                parameter_csvs,
                session,
                scale_factor,
                batch_date,
                batch_type,
                test,
                pgtuning,
                timings_file,
                results_file,
                parameter_limit=parameter_limit,
                backend=backend,
                query_dir=query_dir,
                glap_url=None if glap_settings is None else glap_settings["query_url"],
                glap_mode="auto" if glap_mode is None else glap_mode,
                glap_config=active_glap_config,
                tool_name=tool_name,
                engine_timings_file=engine_timings_file,
            )
        else:
            current_batch = 1
            while batch_date < network_end_date and (not test or batch_date < test_end_date) and (not validate or batch_date == network_start_date):
                batch_type = "power" if current_batch == 1 else "throughput"
                print(f"\n----------------> Batch date: {batch_date}, batch type: {batch_type} <---------------")

                if current_batch == 2:
                    start = time.time()

                run_batch_updates(session, data_dir, batch_date, insert_entities, delete_entities, insert_queries, delete_queries)
                run_precomputations(
                    scale_factor,
                    [query_variant],
                    session,
                    batch_date,
                    batch_type,
                    timings_file,
                    backend=backend,
                    tool_name=tool_name,
                )
                reads_time = run_queries(
                    [query_variant],
                    parameter_csvs,
                    session,
                    scale_factor,
                    batch_date,
                    batch_type,
                    test,
                    pgtuning,
                    timings_file,
                    results_file,
                    parameter_limit=parameter_limit,
                    backend=backend,
                    query_dir=query_dir,
                    tool_name=tool_name,
                    engine_timings_file=engine_timings_file,
                )
                timings_file.write(f"{tool_name}|{scale_factor}|{batch_date}|{batch_type}|reads||{reads_time:.6f}\n")

                if current_batch >= 2:
                    end = time.time()
                    duration = end - start
                    if duration > 3605:
                        print("Throughput batches finished successfully. Termination criteria met.")
                        break

                current_batch += 1
                batch_date += batch_size

        benchmark_duration = time.time() - benchmark_start
        with open(output_dir / output_filename("benchmark", run_index), "w") as benchmark_file:
            benchmark_file.write("time\n")
            benchmark_file.write(f"{benchmark_duration:.6f}\n")

        results_file.close()
        timings_file.close()
        if engine_timings_file is not None:
            engine_timings_file.close()
    finally:
        session.close()
        driver.close()


def experiment_output_root(args, experiment, case_name, scale_factor):
    base = Path(args.output_root) if args.output_root else DEFAULT_BENCHMARK_RESULTS_ROOT
    root = base / experiment
    if case_name:
        root = root / case_name
    return root / f"output-sf{scale_factor}"


def selected_queries(args, default_variants):
    if args.query_variant:
        return [args.query_variant]
    if args.query_variants:
        return parse_csv_list(args.query_variants)
    return list(default_variants)


def selected_modes(args, default_modes):
    if args.backend != "glap":
        return [None]
    if args.glap_mode or args.glap_modes:
        return parse_glap_modes(args.glap_mode, args.glap_modes, args.backend)
    return list(default_modes)


def selected_scale_factors(args, default_scale_factors=None):
    if args.scale_factors:
        return parse_csv_list(args.scale_factors)
    if default_scale_factors is not None:
        return list(default_scale_factors)
    return [args.scale_factor]


def run_experiment_case(args,
                        glap_settings,
                        experiment,
                        case_name,
                        scale_factor,
                        modes,
                        query_variants,
                        config_overrides):
    output_root = experiment_output_root(args, experiment, case_name, scale_factor)
    for selected_mode in modes:
        if selected_mode is not None:
            label = f"{experiment}/{case_name}" if case_name else experiment
            print(f"========================= {label} MODE {selected_mode.upper()} SF {scale_factor} =========================")
        for query_variant in query_variants:
            for run_index in (0, 1):
                run_config_overrides = dict(config_overrides or {})
                if run_index == 0:
                    run_config_overrides["placement_summary"] = False
                run_benchmark(
                    scale_factor,
                    args.data_dir,
                    args.test,
                    args.validate,
                    args.pgtuning,
                    True,
                    query_variant,
                    run_index,
                    backend=args.backend,
                    parameter_limit=3 if run_index == 0 else None,
                    glap_settings=glap_settings,
                    glap_mode=selected_mode,
                    output_root=output_root,
                    glap_config_overrides=run_config_overrides,
                )
                if run_index == 0:
                    time.sleep(1)


def run_experiment(args, glap_settings):
    experiment = args.experiment

    if experiment == "query":
        query_variants = selected_queries(args, ["1"])
        modes = selected_modes(args, ["auto"])
        for scale_factor in selected_scale_factors(args):
            run_experiment_case(args, glap_settings, experiment, "", scale_factor, modes, query_variants, {})
        return

    if experiment == "benchmark":
        query_variants = selected_queries(args, QUERY_VARIANTS)
        modes = selected_modes(args, GLAP_EXECUTION_MODES)
        for scale_factor in selected_scale_factors(args):
            run_experiment_case(args, glap_settings, experiment, "", scale_factor, modes, query_variants, {})
        return

    if experiment == "placement":
        query_variants = selected_queries(args, QUERY_VARIANTS)
        modes = selected_modes(args, ["auto"])
        for scale_factor in selected_scale_factors(args):
            run_experiment_case(
                args,
                glap_settings,
                experiment,
                "",
                scale_factor,
                modes,
                query_variants,
                {"placement_summary": True},
            )
        return

    if experiment == "scheduler_sensitivity":
        query_variants = selected_queries(args, QUERY_VARIANTS)
        modes = selected_modes(args, ["auto"])
        for scale_factor in selected_scale_factors(args):
            for query_index, query_variant in enumerate(query_variants):
                offset = query_index % len(SCHEDULER_THRESHOLDS)
                threshold_order = SCHEDULER_THRESHOLDS[offset:] + SCHEDULER_THRESHOLDS[:offset]
                for threshold in threshold_order:
                    threshold_label = f"tau_{int(threshold)}"
                    run_experiment_case(
                        args,
                        glap_settings,
                        experiment,
                        threshold_label,
                        scale_factor,
                        modes,
                        [query_variant],
                        {
                            "traversal_r_case1_gpu": threshold,
                            "traversal_alpha": threshold,
                            "placement_summary": True,
                        },
                    )
        return

    if experiment == "range_compressor":
        query_variants = selected_queries(args, ["2a", "2b", "11", "15a", "15b"])
        modes = selected_modes(args, ["auto"])
        cases = [
            ("range_view_on", {"range_view": True}),
            ("range_view_off", {"range_view": False}),
        ]
        for scale_factor in selected_scale_factors(args):
            for case_name, overrides in cases:
                run_experiment_case(args, glap_settings, experiment, case_name, scale_factor, modes, query_variants, overrides)
        return

    if experiment == "streaming_pipeline":
        query_variants = selected_queries(args, QUERY_VARIANTS)
        modes = selected_modes(args, ["auto"])
        cases = []
        for num_streams in STREAM_COUNTS:
            cases.append((f"streaming_no_pool/streams_{num_streams}", {
                "gpu_streams": True,
                "pool_optimization": False,
                "num_streams": num_streams,
            }))
            cases.append((f"streaming_pool/streams_{num_streams}", {
                "gpu_streams": True,
                "pool_optimization": True,
                "num_streams": num_streams,
            }))
        for scale_factor in selected_scale_factors(args):
            for case_name, overrides in cases:
                run_experiment_case(args, glap_settings, experiment, case_name, scale_factor, modes, query_variants, overrides)
        return

    if experiment == "case_study":
        query_variants = selected_queries(args, CASE_STUDY_QUERY_VARIANTS)
        case_study = args.case_study
        if case_study not in {"all", "cpu_parallel", "cpu_scaling"}:
            raise ValueError(f"Unsupported case study: {case_study}")
        cpu_parallel_modes = selected_modes(args, GLAP_EXECUTION_MODES)
        cpu_scaling_modes = selected_modes(args, ["cpu", "auto"])
        scale_factors = selected_scale_factors(args, ["1", "3", "10", "30", "100"])
        for scale_factor in scale_factors:
            if case_study in {"all", "cpu_parallel"}:
                for case_name, overrides in [
                    ("cpu_parallel/cpu_parallel_off", {"cpu_parallel": False}),
                    ("cpu_parallel/cpu_parallel_on", {"cpu_parallel": True}),
                ]:
                    run_experiment_case(args, glap_settings, experiment, case_name, scale_factor, cpu_parallel_modes, query_variants, overrides)

            if case_study not in {"all", "cpu_scaling"}:
                continue

            max_threads = int(os.environ.get("GLAP_CPU_SCALING_MAX_THREADS", DEFAULT_GLAP_CONFIG["num_threads"]))
            threads = []
            value = 1
            while value <= max_threads:
                threads.append(value)
                value *= 2
            if not threads or threads[-1] != max_threads:
                threads.append(max_threads)
            for num_threads in threads:
                run_experiment_case(
                    args,
                    glap_settings,
                    experiment,
                    f"cpu_scaling/threads_{num_threads}",
                    scale_factor,
                    cpu_scaling_modes,
                    query_variants,
                    {
                        "cpu_parallel": True,
                        "dynamic_threads": False,
                        "num_threads": num_threads,
                    },
                )
        return

    raise ValueError(f"Unsupported experiment: {experiment}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment",
        choices=["benchmark", "placement", "scheduler_sensitivity", "range_compressor", "streaming_pipeline", "case_study", "query"],
        default=os.environ.get("GLAP_EXPERIMENT", "benchmark"),
    )
    parser.add_argument("--scale_factor", type=str, required=True)
    parser.add_argument("--scale-factors", default=os.environ.get("GLAP_SCALE_FACTORS", ""))
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--pgtuning", action="store_true")
    parser.add_argument("--queries", action="store_true")
    parser.add_argument("--backend", choices=["neo4j", "glap"], default=os.environ.get("BENCHMARK_BACKEND", "neo4j"))
    parser.add_argument("--glap-query-url", default=os.environ.get("GLAP_SERVICE_QUERY_URL", "http://host.docker.internal:8080/glap/query"))
    parser.add_argument("--glap-control-url", default=os.environ.get("GLAP_SERVICE_CONTROL_URL", "http://127.0.0.1:8080"))
    parser.add_argument("--glap-request-timeout", type=float, default=float(os.environ.get("GLAP_REQUEST_TIMEOUT", "7200")))
    parser.add_argument("--glap-mode", choices=GLAP_EXECUTION_MODES)
    parser.add_argument("--glap-modes")
    parser.add_argument("--glap-config-json", default=os.environ.get("GLAP_CONFIG_JSON", ""))
    parser.add_argument("--output-root", default=os.environ.get("GLAP_BENCHMARK_OUTPUT_ROOT", str(DEFAULT_BENCHMARK_RESULTS_ROOT)))
    parser.add_argument("--query-variant", default=os.environ.get("BENCHMARK_QUERY_VARIANT", ""))
    parser.add_argument("--query-variants", default=os.environ.get("BENCHMARK_QUERY_VARIANTS", ""))
    parser.add_argument("--case-study", choices=["all", "cpu_parallel", "cpu_scaling"], default=os.environ.get("GLAP_CASE_STUDY", "all"))
    args = parser.parse_args()

    glap_settings = None
    if args.backend == "glap":
        glap_settings = build_glap_settings(args)

    run_experiment(args, glap_settings)
