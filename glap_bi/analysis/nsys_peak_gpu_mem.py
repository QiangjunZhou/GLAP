#!/usr/bin/env python3
"""Extract per-query peak GPU memory from Nsight Systems reports."""

from __future__ import annotations

import argparse
import csv
import shutil
import sqlite3
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple


DEFAULT_QUERIES = ["10a", "10b", "17", "19a", "19b"]
DEFAULT_SCALE_FACTORS = ["10", "30", "100"]


@dataclass
class PeakMemoryRecord:
    sf: str
    query: str
    mode: str
    peak_bytes: int
    event_count: int
    memops_htod_bytes: int
    memops_dtoh_bytes: int
    memops_dtod_bytes: int
    memops_memset_bytes: int
    kernel_time_ns: int
    memcpy_time_ns: int
    memset_time_ns: int
    rep_file: Path

    @property
    def peak_mib(self) -> float:
        return self.peak_bytes / (1024.0 * 1024.0)

    @property
    def peak_gib(self) -> float:
        return self.peak_bytes / (1024.0 * 1024.0 * 1024.0)

    @staticmethod
    def bytes_to_mib(value: int) -> float:
        return value / (1024.0 * 1024.0)

    @staticmethod
    def format_memops_mib(value: int) -> str:
        if value == 0:
            return "0.000"
        mib = PeakMemoryRecord.bytes_to_mib(value)
        if abs(mib) < 0.001:
            return f"{mib:.6f}"
        return f"{mib:.3f}"

    @staticmethod
    def format_memops_size(value: int) -> str:
        if value == 0:
            return "0 B"
        if value < 1024:
            return f"{value} B"
        kib = value / 1024.0
        if kib < 1024:
            return f"{kib:.3f} KiB"
        return f"{PeakMemoryRecord.bytes_to_mib(value):.3f} MiB"

    @property
    def memops_size_summary(self) -> str:
        values = [
            self.memops_htod_bytes,
            self.memops_dtoh_bytes,
            self.memops_dtod_bytes,
            self.memops_memset_bytes,
        ]
        return " / ".join(self.format_memops_size(value) for value in values)

    @property
    def memops_htod_mib(self) -> float:
        return self.bytes_to_mib(self.memops_htod_bytes)

    @property
    def memops_dtoh_mib(self) -> float:
        return self.bytes_to_mib(self.memops_dtoh_bytes)

    @property
    def memops_dtod_mib(self) -> float:
        return self.bytes_to_mib(self.memops_dtod_bytes)

    @property
    def memops_memset_mib(self) -> float:
        return self.bytes_to_mib(self.memops_memset_bytes)

    @property
    def memops_time_ns(self) -> int:
        return self.memcpy_time_ns + self.memset_time_ns

    @property
    def total_gpu_time_ns(self) -> int:
        return self.kernel_time_ns + self.memops_time_ns

    @property
    def kernel_pct(self) -> float:
        if self.total_gpu_time_ns == 0:
            return 0.0
        return 100.0 * self.kernel_time_ns / self.total_gpu_time_ns

    @property
    def memops_pct(self) -> float:
        if self.total_gpu_time_ns == 0:
            return 0.0
        return 100.0 * self.memops_time_ns / self.total_gpu_time_ns


def parse_csv_list(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def query_label(query: str) -> str:
    return f"BI{query}"


def query_file_stem(query: str, sf: str, mode: str, num_streams: int) -> str:
    return f"bi{query}-sf{sf}-{mode.lower()}-s{num_streams}"


def find_report(reports_root: Path, sf: str, query: str, mode: str, num_streams: int) -> Optional[Path]:
    file_name = query_file_stem(query, sf, mode, num_streams) + ".nsys-rep"
    candidates = [
        reports_root / f"sf{sf}" / file_name,
        reports_root / file_name,
        reports_root / f"batch.q.nsys-sf{sf}" / file_name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    matches = sorted(reports_root.rglob(file_name))
    return matches[0] if matches else None


def export_to_sqlite(rep_file: Path, sqlite_path: Path, nsys: str) -> None:
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        nsys,
        "export",
        "--type",
        "sqlite",
        "--force-overwrite",
        "true",
        "--output",
        str(sqlite_path),
        str(rep_file),
    ]
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        raise RuntimeError(
            f"nsys export failed for {rep_file}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )


def has_table(connection: sqlite3.Connection, table: str) -> bool:
    return connection.execute(
        "select 1 from sqlite_master where type = 'table' and name = ?",
        (table,),
    ).fetchone() is not None


def sum_duration_ns(connection: sqlite3.Connection, table: str) -> int:
    if not has_table(connection, table):
        return 0
    value = connection.execute(f"select coalesce(sum(end - start), 0) from {table}").fetchone()[0]
    return int(value or 0)


def compute_peak_from_connection(connection: sqlite3.Connection, sqlite_path: Path) -> Tuple[int, int]:
    if not has_table(connection, "CUDA_GPU_MEMORY_USAGE_EVENTS"):
        raise ValueError(f"{sqlite_path} does not contain CUDA_GPU_MEMORY_USAGE_EVENTS")
    rows = connection.execute(
        "select start, memoryOperationType, bytes "
        "from CUDA_GPU_MEMORY_USAGE_EVENTS "
        "where memKind in (2, 5) "
        "order by start, rowid"
    ).fetchall()

    current = 0
    peak = 0
    for _, operation, size in rows:
        if operation == 0:
            current += int(size)
        elif operation == 1:
            current -= int(size)
            if current < 0:
                current = 0
        peak = max(peak, current)
    return peak, len(rows)


def compute_memops_from_connection(connection: sqlite3.Connection) -> Tuple[int, int, int, int, int, int, int]:
    htod_kinds = {1, 11}
    dtoh_kinds = {2, 12}
    dtod_kinds = {8, 13}
    htod_bytes = 0
    dtoh_bytes = 0
    dtod_bytes = 0
    memcpy_time_ns = 0

    if has_table(connection, "CUPTI_ACTIVITY_KIND_MEMCPY"):
        rows = connection.execute(
            "select copyKind, coalesce(sum(bytes), 0), coalesce(sum(end - start), 0) "
            "from CUPTI_ACTIVITY_KIND_MEMCPY "
            "group by copyKind"
        ).fetchall()
        for copy_kind, byte_count, duration_ns in rows:
            copy_kind = int(copy_kind)
            byte_count = int(byte_count or 0)
            memcpy_time_ns += int(duration_ns or 0)
            if copy_kind in htod_kinds:
                htod_bytes += byte_count
            elif copy_kind in dtoh_kinds:
                dtoh_bytes += byte_count
            elif copy_kind in dtod_kinds:
                dtod_bytes += byte_count

    memset_bytes = 0
    if has_table(connection, "CUPTI_ACTIVITY_KIND_MEMSET"):
        memset_bytes = int(connection.execute(
            "select coalesce(sum(bytes), 0) from CUPTI_ACTIVITY_KIND_MEMSET"
        ).fetchone()[0] or 0)

    memset_time_ns = sum_duration_ns(connection, "CUPTI_ACTIVITY_KIND_MEMSET")
    kernel_time_ns = sum_duration_ns(connection, "CUPTI_ACTIVITY_KIND_KERNEL")
    return htod_bytes, dtoh_bytes, dtod_bytes, memset_bytes, kernel_time_ns, memcpy_time_ns, memset_time_ns


def compute_profile_from_sqlite(sqlite_path: Path) -> Tuple[int, int, int, int, int, int, int, int, int]:
    with sqlite3.connect(sqlite_path) as connection:
        peak_bytes, event_count = compute_peak_from_connection(connection, sqlite_path)
        memops = compute_memops_from_connection(connection)
    return (peak_bytes, event_count, *memops)


def collect_peak_records(reports_root: Path,
                         tmp_root: Path,
                         queries: Iterable[str],
                         scale_factors: Iterable[str],
                         mode: str,
                         num_streams: int,
                         nsys: str) -> List[PeakMemoryRecord]:
    records: List[PeakMemoryRecord] = []
    for sf in scale_factors:
        for query in queries:
            rep_file = find_report(reports_root, sf, query, mode, num_streams)
            if rep_file is None:
                raise FileNotFoundError(
                    f"Missing nsys report for sf={sf}, query={query}, mode={mode}, streams={num_streams}"
                )
            sqlite_path = tmp_root / f"{query_file_stem(query, sf, mode, num_streams)}.sqlite"
            export_to_sqlite(rep_file, sqlite_path, nsys)
            (
                peak_bytes,
                event_count,
                memops_htod_bytes,
                memops_dtoh_bytes,
                memops_dtod_bytes,
                memops_memset_bytes,
                kernel_time_ns,
                memcpy_time_ns,
                memset_time_ns,
            ) = compute_profile_from_sqlite(sqlite_path)
            records.append(
                PeakMemoryRecord(
                    sf=sf,
                    query=query,
                    mode=mode.upper(),
                    peak_bytes=peak_bytes,
                    event_count=event_count,
                    memops_htod_bytes=memops_htod_bytes,
                    memops_dtoh_bytes=memops_dtoh_bytes,
                    memops_dtod_bytes=memops_dtod_bytes,
                    memops_memset_bytes=memops_memset_bytes,
                    kernel_time_ns=kernel_time_ns,
                    memcpy_time_ns=memcpy_time_ns,
                    memset_time_ns=memset_time_ns,
                    rep_file=rep_file.resolve(),
                )
            )
    return records


def write_detail(output_path: Path, records: List[PeakMemoryRecord]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "sf",
            "query",
            "mode",
            "peak_bytes",
            "peak_mib",
            "peak_gib",
            "event_count",
            "memops_htod_bytes",
            "memops_htod_mib",
            "memops_dtoh_bytes",
            "memops_dtoh_mib",
            "memops_dtod_bytes",
            "memops_dtod_mib",
            "memops_memset_bytes",
            "memops_memset_mib",
            "kernel_time_ms",
            "memops_time_ms",
            "kernel_pct",
            "memops_pct",
            "rep_file",
        ])
        for record in records:
            writer.writerow([
                record.sf,
                query_label(record.query),
                record.mode,
                record.peak_bytes,
                f"{record.peak_mib:.3f}",
                f"{record.peak_gib:.3f}",
                record.event_count,
                record.memops_htod_bytes,
                record.format_memops_mib(record.memops_htod_bytes),
                record.memops_dtoh_bytes,
                record.format_memops_mib(record.memops_dtoh_bytes),
                record.memops_dtod_bytes,
                record.format_memops_mib(record.memops_dtod_bytes),
                record.memops_memset_bytes,
                record.format_memops_mib(record.memops_memset_bytes),
                f"{record.kernel_time_ns / 1_000_000.0:.3f}",
                f"{record.memops_time_ns / 1_000_000.0:.3f}",
                f"{record.kernel_pct:.3f}",
                f"{record.memops_pct:.3f}",
                str(record.rep_file),
            ])


def write_pivot(output_path: Path,
                records: List[PeakMemoryRecord],
                queries: List[str],
                scale_factors: List[str],
                precision: int) -> None:
    by_key = {(record.query, record.sf): record for record in records}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Query"] + [f"SF{sf}" for sf in scale_factors])
        for query in queries:
            row = [query_label(query)]
            for sf in scale_factors:
                record = by_key.get((query, sf))
                row.append("" if record is None else f"{record.peak_gib:.{precision}f}")
            writer.writerow(row)


def write_profile_summary(output_path: Path, records: List[PeakMemoryRecord]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "SF",
            "Query",
            "Mode",
            "Peak GPU Memory (MiB)",
            "MemOps (HtoD/DtoH/DtoD/memset)",
            "MemOps HtoD (MiB)",
            "MemOps DtoH (MiB)",
            "MemOps DtoD (MiB)",
            "MemOps memset (MiB)",
            "Kernel (%)",
            "MemOps (%)",
            "Report",
        ])
        for record in records:
            writer.writerow([
                f"SF{record.sf}",
                query_label(record.query),
                record.mode,
                f"{record.peak_mib:.3f}",
                record.memops_size_summary,
                record.format_memops_mib(record.memops_htod_bytes),
                record.format_memops_mib(record.memops_dtoh_bytes),
                record.format_memops_mib(record.memops_dtod_bytes),
                record.format_memops_mib(record.memops_memset_bytes),
                f"{record.kernel_pct:.3f}",
                f"{record.memops_pct:.3f}",
                str(record.rep_file),
            ])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate peak GPU memory from Nsight Systems reports.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--reports-root", required=True, help="Root containing .nsys-rep files.")
    parser.add_argument("--output-root", required=True, help="Directory for query.peak_gpu_mem*.csv outputs.")
    parser.add_argument("--tmp-root", default="tmp/glap_bi/nsys-export", help="Temporary SQLite export directory.")
    parser.add_argument("--scale-factors", default=",".join(DEFAULT_SCALE_FACTORS), help="Comma-separated SF values.")
    parser.add_argument("--query-variants", default=",".join(DEFAULT_QUERIES), help="Comma-separated BI query variants.")
    parser.add_argument("--mode", default="auto", help="Mode encoded in report filenames.")
    parser.add_argument("--num-streams", type=int, default=4, help="Stream count encoded in report filenames.")
    parser.add_argument("--precision", type=int, default=3, help="Decimal places in peak GiB outputs.")
    parser.add_argument("--nsys", default="nsys", help="nsys executable path.")
    parser.add_argument("--pivot-output", default="", help="Override pivot output path.")
    parser.add_argument("--detail-output", default="", help="Override detail output path.")
    parser.add_argument("--profile-output", default="", help="Override GPU profiling summary output path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    nsys = shutil.which(args.nsys) if "/" not in args.nsys else args.nsys
    if not nsys:
        sys.exit("nsys not found in PATH")

    reports_root = Path(args.reports_root)
    output_root = Path(args.output_root)
    tmp_root = Path(args.tmp_root)
    queries = parse_csv_list(args.query_variants)
    scale_factors = parse_csv_list(args.scale_factors)
    if not queries:
        sys.exit("No query variants selected")
    if not scale_factors:
        sys.exit("No scale factors selected")

    try:
        records = collect_peak_records(
            reports_root=reports_root,
            tmp_root=tmp_root,
            queries=queries,
            scale_factors=scale_factors,
            mode=args.mode,
            num_streams=args.num_streams,
            nsys=nsys,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        sys.exit(str(exc))

    pivot_output = Path(args.pivot_output) if args.pivot_output else output_root / "query.peak_gpu_mem.csv"
    detail_output = Path(args.detail_output) if args.detail_output else output_root / "query.peak_gpu_mem.detail.csv"
    profile_output = Path(args.profile_output) if args.profile_output else output_root / "query.gpu_profile.csv"
    write_pivot(pivot_output, records, queries, scale_factors, args.precision)
    write_detail(detail_output, records)
    write_profile_summary(profile_output, records)


if __name__ == "__main__":
    main()
