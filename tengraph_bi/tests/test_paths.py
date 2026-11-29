"""Tests for shared TenGraph artifact paths."""

from __future__ import annotations

import unittest
from pathlib import Path

from tengraph.paths import (
    DEFAULT_CACHE_ROOT,
    TENGRAPH_ROOT,
    resolve_cache_root,
)


class CachePathTests(unittest.TestCase):
    def test_default_cache_is_below_results(self):
        self.assertEqual(
            resolve_cache_root(environ={}),
            DEFAULT_CACHE_ROOT.resolve(),
        )
        self.assertEqual(
            resolve_cache_root(environ={}),
            (TENGRAPH_ROOT / "results" / "cache").resolve(),
        )

    def test_environment_relative_path_uses_tengraph_root(self):
        self.assertEqual(
            resolve_cache_root(
                environ={"TENGRAPH_CACHE_ROOT": "custom/cache"}
            ),
            (TENGRAPH_ROOT / "custom" / "cache").resolve(),
        )

    def test_cli_path_overrides_environment(self):
        self.assertEqual(
            resolve_cache_root(
                "cli/cache",
                {"TENGRAPH_CACHE_ROOT": "environment/cache"},
            ),
            (TENGRAPH_ROOT / "cli" / "cache").resolve(),
        )

    def test_absolute_path_is_preserved(self):
        absolute = Path("/tmp/tengraph-cache-test")
        self.assertEqual(
            resolve_cache_root(
                absolute,
                {"TENGRAPH_CACHE_ROOT": "environment/cache"},
            ),
            absolute,
        )


if __name__ == "__main__":
    unittest.main()
