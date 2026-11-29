"""Tests for the standalone benchmark adapter contract."""

from __future__ import annotations

import types
import unittest

from benchmark import benchmark


class BenchmarkAdapterTests(unittest.TestCase):
    def test_default_benchmark_selection_is_paper_intersection(self):
        args = types.SimpleNamespace(
            experiment="benchmark",
            query_variant="",
            query_variants="",
            tengraph_mode=None,
            tengraph_modes="",
        )
        self.assertEqual(
            benchmark.selected_variants(args),
            benchmark.SUPPORTED_VARIANTS,
        )
        self.assertEqual(len(benchmark.selected_variants(args)), 20)
        self.assertEqual(
            benchmark.selected_modes(args),
            ["cpu", "gpu"],
        )

    def test_single_query_and_mode_override_plural_defaults(self):
        args = types.SimpleNamespace(
            experiment="benchmark",
            query_variant="12",
            query_variants="1,2a",
            tengraph_mode="cpu",
            tengraph_modes="cpu,gpu",
        )
        self.assertEqual(benchmark.selected_variants(args), ["12"])
        self.assertEqual(benchmark.selected_modes(args), ["cpu"])

    def test_invalid_query_and_mode_are_rejected(self):
        args = types.SimpleNamespace(
            experiment="benchmark",
            query_variant="10a",
            query_variants="",
            tengraph_mode=None,
            tengraph_modes="cpu,auto",
        )
        with self.assertRaises(ValueError):
            benchmark.selected_variants(args)
        args.query_variant = "12"
        with self.assertRaises(ValueError):
            benchmark.selected_modes(args)


if __name__ == "__main__":
    unittest.main()
