"""Tests for correctness and benchmark reporting boundaries."""

from __future__ import annotations

import csv
import importlib.util
import shutil
import unittest
import uuid
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str):
    path = REPO_ROOT / "tengraph_bi" / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class ReportingTests(unittest.TestCase):
    def setUp(self):
        self.root = REPO_ROOT / "tmp" / f"reporting-test-{uuid.uuid4().hex}"
        self.root.mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(self.root)

    def test_correctness_reader_ignores_unsupported_queries(self):
        compare_results = _load_script("compare_results")
        supported = self.root / "4"
        unsupported = self.root / "10a"
        supported.mkdir()
        unsupported.mkdir()
        (supported / "results.csv").write_text(
            '4|4|{"date":"2010-01-01"}|[{"count":1}]\n',
            encoding="utf-8",
        )
        (unsupported / "results.csv").write_text(
            '10|10a|{"tag":"x"}|[{"count":2}]\n',
            encoding="utf-8",
        )
        records = compare_results.read_results(self.root)
        self.assertEqual(list(records), [("4", '{"date":"2010-01-01"}')])

    def test_timing_rows_follow_success_status_indices(self):
        summarize = _load_script("summarize")
        query_dir = self.root / "4"
        query_dir.mkdir()
        with (query_dir / "timings.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.writer(handle, delimiter="|")
            writer.writerow(
                ["tool", "sf", "day", "batch_type", "q", "parameters", "time"]
            )
            writer.writerow(
                ["TenGraph-GPU", "100", "", "power", "4", "{}", "1.25"]
            )
        statuses = [
            {
                "system": "TenGraph-GPU",
                "sf": "100",
                "q": "4",
                "param_index": 0,
                "status": "OOM",
                "error": "",
            },
            {
                "system": "TenGraph-GPU",
                "sf": "100",
                "q": "4",
                "param_index": 1,
                "status": "success",
                "error": "",
            },
        ]
        records = summarize.read_timings(self.root, statuses)
        self.assertEqual(records[0]["param_index"], 1)
        self.assertEqual(records[0]["status"], "success")

    def test_precomputation_reader_ignores_unsupported_queries(self):
        summarize = _load_script("summarize")
        query_dir = self.root / "precomputation"
        query_dir.mkdir()
        with (query_dir / "timings.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.writer(handle, delimiter="|")
            writer.writerow(
                ["tool", "sf", "day", "batch_type", "q", "parameters", "time"]
            )
            writer.writerow(
                ["GLAP", "100", "", "power", "q4precomputation", "", "2"]
            )
            writer.writerow(
                ["GLAP", "100", "", "power", "q19precomputation", "", "3"]
            )
        records = summarize.read_precomputations(self.root)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["q"], "q4precomputation")


if __name__ == "__main__":
    unittest.main()
