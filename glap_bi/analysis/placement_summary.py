#!/usr/bin/env python3
"""Aggregate benchmark placement summaries by operation and query."""

from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Optional, TextIO, Tuple


REQUIRED_FIELDS = {
    "query",
    "mode",
    "sf",
    "op_type",
    "cpu_count",
    "gpu_count",
    "total_count",
}


@dataclass
class PlacementStats:
    cpu_count: int = 0
    gpu_count: int = 0
    total_count: int = 0

    def add(self, cpu_count: int, gpu_count: int, total_count: int) -> None:
        if cpu_count < 0 or gpu_count < 0 or total_count < 0:
            raise ValueError("Placement counts must be non-negative")
        if cpu_count + gpu_count != total_count:
            raise ValueError(
                f"Placement count mismatch: CPU {cpu_count} + GPU {gpu_count} != total {total_count}"
            )
        self.cpu_count += cpu_count
        self.gpu_count += gpu_count
        self.total_count += total_count

    @property
    def gpu_ratio(self) -> float:
        return 0.0 if self.total_count == 0 else self.gpu_count / self.total_count

    @property
    def cpu_ratio(self) -> float:
        return 0.0 if self.total_count == 0 else self.cpu_count / self.total_count


def placement_files(summary_root: Path) -> Iterator[Path]:
    if summary_root.is_file():
        yield summary_root
        return
    yield from sorted(summary_root.rglob("placement_summary.csv"))


def read_rows(path: Path) -> Iterator[Mapping[str, str]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path} is missing a header row")
        missing = sorted(REQUIRED_FIELDS.difference(reader.fieldnames))
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(missing)}")
        yield from reader


def parse_count(row: Mapping[str, str], field: str, path: Path) -> int:
    try:
        return int((row.get(field) or "0").strip())
    except ValueError as error:
        raise ValueError(f"Invalid {field} in {path}: {row.get(field)!r}") from error


def aggregate_placement(
    summary_root: Path,
    *,
    mode: Optional[str] = "AUTO",
    sf: Optional[int] = 10,
) -> Tuple[Dict[str, PlacementStats], Dict[str, PlacementStats]]:
    if not summary_root.exists():
        raise ValueError(f"Placement summary path not found: {summary_root}")

    by_operation: Dict[str, PlacementStats] = {}
    by_query: Dict[str, PlacementStats] = {}
    matching_rows = 0
    files = list(placement_files(summary_root))
    if not files:
        raise ValueError(f"No placement_summary.csv files found under {summary_root}")

    for path in files:
        for row in read_rows(path):
            cpu_count = parse_count(row, "cpu_count", path)
            gpu_count = parse_count(row, "gpu_count", path)
            total_count = parse_count(row, "total_count", path)
            if cpu_count + gpu_count != total_count:
                raise ValueError(
                    f"Placement count mismatch in {path}: CPU {cpu_count} + GPU {gpu_count} != total {total_count}"
                )

            row_mode = (row.get("mode") or "").strip()
            row_sf = (row.get("sf") or "").strip()
            if mode is not None and row_mode.lower() != mode.lower():
                continue
            if sf is not None and row_sf != str(sf):
                continue

            operation = (row.get("op_type") or "").strip()
            query = (row.get("query") or "").strip()
            if not operation or not query:
                continue
            by_operation.setdefault(operation, PlacementStats()).add(cpu_count, gpu_count, total_count)
            by_query.setdefault(query, PlacementStats()).add(cpu_count, gpu_count, total_count)
            matching_rows += 1

    if matching_rows == 0:
        mode_text = "all modes" if mode is None else f"mode {mode}"
        sf_text = "all scale factors" if sf is None else f"SF{sf}"
        raise ValueError(f"No placement rows matched {mode_text}, {sf_text} under {summary_root}")
    return by_operation, by_query


def natural_key(text: str) -> List[object]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", text)]


def operation_rows(stats_by_operation: Mapping[str, PlacementStats]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for operation in sorted(stats_by_operation, key=natural_key):
        stats = stats_by_operation[operation]
        rows.append(
            {
                "op_type": operation,
                "cpu_count": stats.cpu_count,
                "gpu_count": stats.gpu_count,
                "total_count": stats.total_count,
                "gpu_ratio": f"{stats.gpu_ratio:.6f}",
                "cpu_ratio": f"{stats.cpu_ratio:.6f}",
            }
        )
    return rows


def write_operation_summary(handle: TextIO, stats_by_operation: Mapping[str, PlacementStats]) -> None:
    fields = ["op_type", "cpu_count", "gpu_count", "total_count", "gpu_ratio", "cpu_ratio"]
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(operation_rows(stats_by_operation))


def open_output(path_text: str) -> TextIO:
    if path_text == "-":
        return sys.stdout
    output_path = Path(path_text)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path.open("w", newline="")


def parse_optional_filter(value: str) -> Optional[str]:
    return None if value.strip().lower() == "all" else value.strip()


def parse_optional_sf(value: str) -> Optional[int]:
    return None if value.strip().lower() == "all" else int(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", default="op_placement.csv")
    parser.add_argument("--mode", default="AUTO")
    parser.add_argument("--sf", default="10")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        by_operation, _ = aggregate_placement(
            args.summary,
            mode=parse_optional_filter(args.mode),
            sf=parse_optional_sf(args.sf),
        )
        with open_output(args.output) as handle:
            write_operation_summary(handle, by_operation)
    except ValueError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
