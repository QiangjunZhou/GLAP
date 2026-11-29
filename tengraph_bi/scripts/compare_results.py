#!/usr/bin/env python3
"""Compare normalized TenGraph rows with GLAP rows."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


SUPPORTED_VARIANTS = {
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
}


def read_results(root):
    records = {}
    for path in sorted(Path(root).rglob("results.csv")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            _, variant, parameters, rows = line.split("|", 3)
            if variant not in SUPPORTED_VARIANTS:
                continue
            key = (variant, parameters)
            if key in records:
                raise ValueError(f"duplicate result key {key} below {root}")
            records[key] = json.loads(rows)
    return records


def equal_value(left, right):
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(
            float(left), float(right), rel_tol=1e-4, abs_tol=1e-5
        )
    return left == right


def equal_rows(expected, actual):
    if len(expected) != len(actual):
        return False
    for expected_row, actual_row in zip(expected, actual):
        if list(expected_row) != list(actual_row):
            return False
        for key in expected_row:
            if not equal_value(expected_row[key], actual_row[key]):
                return False
    return True


def compare(name, expected, actual):
    mismatches = []
    missing = []
    extra = sorted(set(actual) - set(expected))
    for key, expected_rows in expected.items():
        if key not in actual:
            missing.append(key)
            continue
        if not equal_rows(expected_rows, actual[key]):
            mismatches.append(
                {
                    "query": key[0],
                    "parameters": json.loads(key[1]),
                    "expected": expected_rows,
                    "actual": actual[key],
                }
            )
    return {
        "system": name,
        "expected_cases": len(expected),
        "compared_cases": len(expected) - len(missing),
        "missing_cases": len(missing),
        "extra_cases": len(extra),
        "mismatched_cases": len(mismatches),
        "missing": [
            {"query": query, "parameters": json.loads(parameters)}
            for query, parameters in missing
        ],
        "extra": [
            {"query": query, "parameters": json.loads(parameters)}
            for query, parameters in extra
        ],
        "mismatches": mismatches,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--glap-root", required=True)
    parser.add_argument("--tengraph-cpu-root", required=True)
    parser.add_argument("--tengraph-gpu-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    expected = read_results(args.glap_root)
    report = {
        "oracle": "GLAP normalized output",
        "comparisons": [
            compare(
                "TenGraph-CPU",
                expected,
                read_results(args.tengraph_cpu_root),
            ),
            compare(
                "TenGraph-GPU",
                expected,
                read_results(args.tengraph_gpu_root),
            ),
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    failed = any(
        comparison["mismatched_cases"] > 0
        or comparison["extra_cases"] > 0
        or comparison["missing_cases"] > 0
        for comparison in report["comparisons"]
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
