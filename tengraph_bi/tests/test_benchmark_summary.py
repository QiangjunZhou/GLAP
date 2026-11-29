"""Check measured-pass aggregation, coverage, and result layout."""

import csv
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmark import benchmark
from benchmark.queries import STATUS_HEADER, TIMING_HEADER
from benchmark.reporting import write_benchmark_summary


class BenchmarkSummaryTests(unittest.TestCase):
    def setUp(self):
        temporary_root = Path(__file__).resolve().parents[2] / "tmp"
        temporary_root.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=temporary_root)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def fixture(self, variant="14a", mode="cpu", statuses=("success",), timings=(1000,)):
        directory = self.root / "output-sf100" / mode / variant
        directory.mkdir(parents=True, exist_ok=True)
        tool = f"TenGraph-{mode.upper()}"
        with (directory / "status.csv").open("w") as handle:
            handle.write(STATUS_HEADER)
            for index, status in enumerate(statuses):
                handle.write(f"{tool}|100|{variant}|{index}|{status}|\n")
        with (directory / "timings-breakdown.csv").open("w") as handle:
            handle.write(TIMING_HEADER)
            for value in timings:
                handle.write(f"{tool}|100||power|{variant}|{{}}|{value}|{value/2}|"
                             f"{value/4}|0|0|0|0|0|0\n")
            handle.write(f"{tool}|100||power|q{variant}precomputation||"
                         "0|0|0|0|0|0|0|999999|0\n")
        (directory / "timings-breakdown-warmup.csv").write_text("not measured\n")
        return directory

    def read(self, name):
        with (self.root / name).open(newline="") as handle:
            return list(csv.DictReader(handle))

    def test_summary_schema_and_means_exclude_warmup_and_failures(self):
        self.fixture(statuses=("success", "OOM", "success"), timings=(1000, 3000))
        write_benchmark_summary(self.root, expected_parameters=3)
        row, = self.read("summary.csv")
        self.assertEqual(list(row), [
            "run_label", "query", "mode", "sf", "num_params",
            "end_to_end_total_s", "end_to_end_avg_ms", "service_total_s",
            "service_avg_ms", "avg_per_query_ms", "engine_time_ms",
            "cuda_total_ms", "precomputation_ms",
        ])
        self.assertEqual((row["query"], row["mode"], row["sf"]), ("BI14a", "CPU", "100"))
        self.assertEqual(row["num_params"], "2")
        self.assertEqual(row["end_to_end_total_s"], "4.000000")
        self.assertEqual(row["end_to_end_avg_ms"], "2000.000")
        self.assertEqual(row["service_total_s"], "2.000000")
        self.assertEqual(row["service_avg_ms"], "1000.000")
        self.assertEqual(row["avg_per_query_ms"], row["service_avg_ms"])
        self.assertEqual(row["engine_time_ms"], "500.000")
        self.assertEqual(row["precomputation_ms"], "0.000")
        self.assertEqual({r["status"]: r["count"] for r in self.read("coverage.csv")},
                         {"success": "2", "OOM": "1"})

    def test_all_failed_and_missing_keep_rows_with_blank_times(self):
        self.fixture(mode="gpu", statuses=("OOM", "timeout"), timings=())
        write_benchmark_summary(self.root, expected_parameters=3)
        row, = self.read("summary.csv")
        self.assertEqual(row["num_params"], "0")
        self.assertTrue(all(value == "" for key, value in row.items()
                            if key not in {"run_label", "query", "mode", "sf", "num_params"}))
        self.assertEqual({r["status"]: r["count"] for r in self.read("coverage.csv")},
                         {"OOM": "1", "timeout": "1", "missing": "1"})

    def test_header_only_measured_pass_is_missing(self):
        self.fixture(statuses=(), timings=())
        write_benchmark_summary(self.root)
        self.assertEqual(self.read("summary.csv")[0]["num_params"], "0")
        self.assertEqual(self.read("coverage.csv")[0]["count"], "30")

    def test_sorting_and_repeated_generation_are_deterministic(self):
        for variant, mode in (("14a", "gpu"), ("2b", "cpu"), ("14a", "cpu")):
            self.fixture(variant, mode)
        write_benchmark_summary(self.root, 1)
        before = [(self.root / name).read_bytes() for name in ("summary.csv", "coverage.csv")]
        self.assertEqual([(r["query"], r["mode"]) for r in self.read("summary.csv")],
                         [("BI2b", "CPU"), ("BI14a", "CPU"), ("BI14a", "GPU")])
        write_benchmark_summary(self.root, 1)
        self.assertEqual(before, [(self.root / name).read_bytes()
                                  for name in ("summary.csv", "coverage.csv")])

    def test_mismatched_success_count_is_rejected(self):
        self.fixture(statuses=("success", "success"), timings=(1000,))
        with self.assertRaisesRegex(ValueError, "count mismatch"):
            write_benchmark_summary(self.root)

    def test_default_and_explicit_output_roots(self):
        for sf in ("10", "100"):
            args = types.SimpleNamespace(output_root=None, scale_factor=sf, experiment="benchmark")
            self.assertEqual(benchmark.experiment_output_root(args),
                             benchmark.TENGRAPH_ROOT / "results" / f"benchmark-sf{sf}" / "benchmark")
            args.output_root = str(self.root)
            self.assertEqual(benchmark.experiment_output_root(args), self.root / "benchmark")
            args.experiment = "query"
            self.assertEqual(benchmark.experiment_output_root(args), self.root / "query")

    def test_cli_output_root_overrides_environment(self):
        argv = ["--scale_factor", "100", "--data_dir", str(self.root)]
        with patch.dict("os.environ", {"TENGRAPH_OUTPUT_ROOT": str(self.root / "environment")}):
            args = benchmark.build_parser().parse_args(argv)
            self.assertEqual(benchmark.experiment_output_root(args), self.root / "environment" / "benchmark")
            args = benchmark.build_parser().parse_args(argv + ["--output-root", str(self.root / "cli")])
            self.assertEqual(benchmark.experiment_output_root(args), self.root / "cli" / "benchmark")

    def test_driver_warmup_and_measured_counts_and_automatic_report(self):
        parameter_rows = [{"value": str(index)} for index in range(120)]
        diagnostics = dict(end_to_end_s=1.0, service_total_s=0.5, engine_time_s=0.4,
                           param_prepare_s=0.0, result_serialize_s=0.0,
                           client_normalize_s=0.0, external_overhead_s=0.5,
                           precomputation_s=0.0, cuda_total_ms=0.0)
        for flags, expected_warmup, expected_measured in (([], 3, 30), (["--test"], 1, 1), (["--pgtuning"], 3, 100)):
            with self.subTest(flags=flags):
                (self.root / "initial_snapshot").mkdir(exist_ok=True)
                argv = ["benchmark", "--scale_factor", "100", "--data_dir", str(self.root),
                        "--query-variant", "14a", "--tengraph-mode", "cpu",
                        "--output-root", str(self.root)] + flags
                with patch("sys.argv", argv), \
                     patch.object(benchmark, "TenGraphService") as service, \
                     patch.object(benchmark.neo4j.GraphDatabase, "driver"), \
                     patch.object(benchmark, "load_result_mapping", return_value={}), \
                     patch.object(benchmark, "load_parameter_rows", return_value=parameter_rows), \
                     patch.object(benchmark, "execute_query", return_value=(json.dumps([]), diagnostics)) as execute, \
                     patch.object(benchmark.time, "sleep"):
                    service.return_value.warmup.return_value = {"precomputation_time_s": 500.0}
                    benchmark.main()
                self.assertEqual([call.args[5] for call in execute.call_args_list],
                                 list(range(expected_warmup)) + list(range(expected_measured)))
                with (self.root / "benchmark" / "summary.csv").open() as handle:
                    row, = list(csv.DictReader(handle))
                self.assertEqual(row["num_params"], str(expected_measured))
                self.assertEqual(row["end_to_end_avg_ms"], "1000.000")


if __name__ == "__main__":
    unittest.main()
