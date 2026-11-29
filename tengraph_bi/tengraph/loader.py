"""Pandas loader for the LDBC SNB BI initial snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

try:
    import pyarrow as pa
    import pyarrow.csv as arrow_csv
except ImportError:
    pa = None
    arrow_csv = None

from .schema import EDGE_SPECS, VERTEX_SPECS, EdgeSpec, VertexSpec
from .paths import resolve_cache_root
from .storage import CUS, EdgeStorage, TensorGraph, VertexTable


CACHE_VERSION = 1


def _csv_files(directory: Path) -> List[Path]:
    files = sorted(directory.glob("*.csv")) + sorted(directory.glob("*.csv.gz"))
    if not files:
        raise FileNotFoundError(f"no CSV files in {directory}")
    return files


def source_fingerprint(snapshot_root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(
        p
        for p in snapshot_root.rglob("*")
        if p.is_file() and (p.name.endswith(".csv") or p.name.endswith(".csv.gz"))
    ):
        stat = path.stat()
        digest.update(str(path.relative_to(snapshot_root)).encode("utf-8"))
        digest.update(str(stat.st_size).encode("ascii"))
        digest.update(str(stat.st_mtime_ns).encode("ascii"))
    return digest.hexdigest()


def source_summary(snapshot_root: Path) -> Dict[str, object]:
    files = []
    total_bytes = 0
    for path in sorted(
        candidate
        for candidate in snapshot_root.rglob("*")
        if candidate.is_file()
        and (
            candidate.name.endswith(".csv")
            or candidate.name.endswith(".csv.gz")
        )
    ):
        stat = path.stat()
        total_bytes += stat.st_size
        files.append(
            {
                "path": str(path.relative_to(snapshot_root)),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        )
    return {
        "file_count": len(files),
        "total_bytes": total_bytes,
        "files": files,
    }


def _datetime_values(values: np.ndarray) -> Dict[str, np.ndarray]:
    milliseconds = _datetime_milliseconds(values)
    datetime_values = milliseconds.astype("datetime64[ms]")
    months_since_epoch = datetime_values.astype("datetime64[M]").astype(
        np.int64
    )
    return {
        "value": milliseconds,
        "day": (milliseconds // 86_400_000).astype(np.int64, copy=False),
        "year": (
            datetime_values.astype("datetime64[Y]").astype(np.int64) + 1970
        ),
        "month": (months_since_epoch % 12 + 1).astype(
            np.int64, copy=False
        ),
    }


def _normalize_header_token(token: str) -> str:
    if token == ":LABEL":
        return "type"
    if token.startswith(":START_ID"):
        return "_start"
    if token.startswith(":END_ID"):
        return "_end"
    return token.split(":", 1)[0]


def _fallback_header(scope: str, entity: str) -> List[str]:
    repo_root = Path(__file__).resolve().parents[2]
    header_path = (
        repo_root / "ldbc_snb_bi" / "cypher" / "headers" / scope / f"{entity}.csv"
    )
    line = header_path.read_text(encoding="utf-8").splitlines()[0]
    return [_normalize_header_token(token) for token in line.split("|")]


def _read_columns(
    directory: Path,
    columns: Sequence[str],
    fallback_header: Sequence[str],
) -> Dict[str, np.ndarray]:
    pieces: Dict[str, List[np.ndarray]] = {column: [] for column in columns}
    for path in _csv_files(directory):
        sample_columns = list(pd.read_csv(path, sep="|", nrows=0).columns)
        has_header = all(column in sample_columns for column in columns)
        if arrow_csv is not None and pa is not None:
            read_options = arrow_csv.ReadOptions(
                use_threads=True,
                column_names=None if has_header else list(fallback_header),
            )
            table = arrow_csv.read_csv(
                path,
                read_options=read_options,
                parse_options=arrow_csv.ParseOptions(delimiter="|"),
                convert_options=arrow_csv.ConvertOptions(
                    include_columns=list(columns),
                    column_types={
                        column: (
                            pa.timestamp("ms", tz="UTC")
                            if column == "creationDate"
                            else pa.string()
                        )
                        for column in columns
                    },
                    strings_can_be_null=False,
                ),
            )
            for column in columns:
                values = table[column].combine_chunks()
                if column == "creationDate":
                    values = values.cast(pa.int64())
                pieces[column].append(
                    values.to_numpy(zero_copy_only=False)
                )
        else:
            frame = pd.read_csv(
                path,
                sep="|",
                usecols=list(columns),
                header=0 if has_header else None,
                names=None if has_header else list(fallback_header),
                dtype=str,
                keep_default_na=False,
                na_filter=False,
                low_memory=False,
            )
            for column in columns:
                pieces[column].append(frame[column].to_numpy(copy=True))
    return {
        column: (
            np.concatenate(values)
            if values
            else np.empty(0, dtype=object)
        )
        for column, values in pieces.items()
    }


def _looks_like_header(columns: Sequence[str]) -> bool:
    return any(
        column in {"id", "name", "creationDate"}
        or column.endswith("Id")
        for column in columns
    )


def _datetime_milliseconds(values: np.ndarray) -> np.ndarray:
    if np.issubdtype(values.dtype, np.integer):
        return values.astype(np.int64, copy=False)
    timestamps = pd.to_datetime(values, utc=True, errors="raise")
    return (
        timestamps.view("int64") // 1_000_000
    ).astype(np.int64, copy=False)


def load_vertex(snapshot_root: Path, name: str, spec: VertexSpec) -> VertexTable:
    directory = snapshot_root / spec.scope / name
    raw = _read_columns(
        directory,
        tuple(spec.columns),
        _fallback_header(spec.scope, name),
    )
    original_ids = raw["id"].astype(np.int64)
    order = np.argsort(original_ids, kind="stable")
    original_ids = original_ids[order]
    if original_ids.size and bool(np.any(original_ids[1:] == original_ids[:-1])):
        raise ValueError(f"duplicate {name} IDs")

    numeric: Dict[str, torch.Tensor] = {}
    strings: Dict[str, np.ndarray] = {}
    for column, kind in spec.columns.items():
        if column == "id":
            continue
        values = raw[column][order]
        if kind == "int":
            numeric[column] = torch.from_numpy(values.astype(np.int64))
        elif kind == "datetime":
            parsed = _datetime_values(values)
            numeric[column] = torch.from_numpy(parsed["value"])
            numeric[f"{column}Day"] = torch.from_numpy(parsed["day"])
            numeric[f"{column}Year"] = torch.from_numpy(parsed["year"])
            numeric[f"{column}Month"] = torch.from_numpy(parsed["month"])
        elif kind == "string":
            strings[column] = values.astype(object, copy=False)
            if column == "content":
                numeric["contentPresent"] = torch.from_numpy(values != "")
        else:
            raise ValueError(f"unsupported vertex column kind: {kind}")
    return VertexTable(
        ids=torch.from_numpy(original_ids),
        numeric=numeric,
        strings=strings,
    )


def _build_cus(
    source: np.ndarray,
    destination: np.ndarray,
    source_count: int,
    destination_count: int,
    properties: Mapping[str, np.ndarray],
) -> CUS:
    order = np.argsort(source, kind="stable")
    ordered_source = source[order]
    ordered_destination = destination[order]
    degrees = np.bincount(ordered_source, minlength=source_count).astype(np.int64)
    return CUS(
        source_count=source_count,
        destination_count=destination_count,
        degrees=torch.from_numpy(degrees),
        destinations=torch.from_numpy(
            ordered_destination.astype(np.int64, copy=False)
        ),
        properties={
            name: torch.from_numpy(values[order].astype(np.int64, copy=False))
            for name, values in properties.items()
        },
    )


def load_edge(
    snapshot_root: Path,
    name: str,
    spec: EdgeSpec,
    vertices: Mapping[str, VertexTable],
) -> EdgeStorage:
    directory = snapshot_root / spec.scope / name
    fallback_header = _fallback_header(spec.scope, name)
    sample_header = list(
        pd.read_csv(_csv_files(directory)[0], sep="|", nrows=0).columns
    )
    header = (
        sample_header
        if _looks_like_header(sample_header)
        else fallback_header
    )
    if len(header) < 2:
        raise ValueError(f"edge file has fewer than two columns: {directory}")
    if "_start" in header and "_end" in header:
        source_column = "_start"
        destination_column = "_end"
    else:
        source_column = header[-2] if not spec.columns else header[1]
        destination_column = header[-1] if not spec.columns else header[2]
    # Dynamic edges have creationDate first; static edges only have endpoints.
    requested = list(spec.columns) + [source_column, destination_column]
    raw = _read_columns(directory, requested, fallback_header)
    source_original = raw[source_column].astype(np.int64)
    destination_original = raw[destination_column].astype(np.int64)
    source = vertices[spec.source].lookup(source_original)
    destination = vertices[spec.destination].lookup(destination_original)
    properties: Dict[str, np.ndarray] = {}
    for column in spec.columns:
        if column == "creationDate":
            properties[column] = _datetime_milliseconds(raw[column])
        else:
            properties[column] = raw[column].astype(np.int64)

    forward = _build_cus(
        source,
        destination,
        len(vertices[spec.source]),
        len(vertices[spec.destination]),
        properties,
    )
    reverse = _build_cus(
        destination,
        source,
        len(vertices[spec.destination]),
        len(vertices[spec.source]),
        properties,
    )
    return EdgeStorage(forward=forward, reverse=reverse)


def _single_destination(edge: CUS, missing: int = -1) -> torch.Tensor:
    result = torch.full(
        (edge.source_count,), missing, dtype=torch.long
    )
    sources = torch.repeat_interleave(
        torch.arange(edge.source_count, dtype=torch.long), edge.degrees
    )
    if sources.numel():
        result[sources] = edge.destinations
    return result


def build_derived(graph: TensorGraph) -> None:
    post_forum = _single_destination(
        graph.edge("Forum_containerOf_Post", reverse=True)
    )
    post_creator = _single_destination(graph.edge("Post_hasCreator_Person"))
    comment_creator = _single_destination(
        graph.edge("Comment_hasCreator_Person")
    )
    comment_parent_post = _single_destination(
        graph.edge("Comment_replyOf_Post")
    )
    comment_parent_comment = _single_destination(
        graph.edge("Comment_replyOf_Comment")
    )
    place_parent = _single_destination(graph.edge("Place_isPartOf_Place"))
    person_city = _single_destination(graph.edge("Person_isLocatedIn_City"))

    root_post = comment_parent_post.clone()
    unresolved = root_post < 0
    for _ in range(max(1, int(comment_parent_comment.numel()))):
        if not bool(unresolved.any()):
            break
        unresolved_indices = torch.nonzero(unresolved, as_tuple=False).flatten()
        parents = comment_parent_comment[unresolved_indices]
        valid_parent = parents >= 0
        if not bool(valid_parent.any()):
            break
        candidate_indices = unresolved_indices[valid_parent]
        candidate_roots = root_post[parents[valid_parent]]
        resolved_now = candidate_roots >= 0
        if not bool(resolved_now.any()):
            break
        root_post[candidate_indices[resolved_now]] = candidate_roots[resolved_now]
        unresolved = root_post < 0
    if bool((root_post < 0).any()):
        missing = int((root_post < 0).sum().item())
        raise ValueError(f"{missing} comments do not resolve to a root Post")

    graph.derived.update(
        {
            "postForum": post_forum,
            "postCreator": post_creator,
            "commentCreator": comment_creator,
            "commentRootPost": root_post,
            "commentForum": post_forum[root_post],
            "placeParent": place_parent,
            "personCity": person_city,
            "personCountry": place_parent[person_city],
        }
    )


def _graph_schema(graph: TensorGraph) -> Dict[str, object]:
    vertices = {}
    for name, table in graph.vertices.items():
        vertices[name] = {
            "rows": len(table),
            "id_dtype": str(table.ids.dtype),
            "numeric": {
                column: str(values.dtype)
                for column, values in table.numeric.items()
            },
            "strings": sorted(table.strings),
        }
    edges = {}
    for name, storage in graph.edges.items():
        edges[name] = {
            "rows": storage.forward.edge_count,
            "degree_dtype": str(storage.forward.degrees.dtype),
            "destination_dtype": str(storage.forward.destinations.dtype),
            "properties": {
                column: str(values.dtype)
                for column, values in storage.forward.properties.items()
            },
        }
    return {"vertices": vertices, "edges": edges}


def load_snapshot(
    snapshot_root: Path,
    scale_factor: str,
    progress: Callable[[str], None] | None = None,
) -> TensorGraph:
    snapshot_root = snapshot_root.resolve()
    vertices: Dict[str, VertexTable] = {}
    for name, spec in VERTEX_SPECS.items():
        if progress is not None:
            progress(f"Loading vertex {name}")
        vertices[name] = load_vertex(snapshot_root, name, spec)

    edges: Dict[str, EdgeStorage] = {}
    for name, spec in EDGE_SPECS.items():
        if progress is not None:
            progress(f"Loading edge {name}")
        edges[name] = load_edge(snapshot_root, name, spec, vertices)

    graph = TensorGraph(
        vertices=vertices,
        edges=edges,
        metadata={
            "cache_version": CACHE_VERSION,
            "scale_factor": str(scale_factor),
            "snapshot_root": str(snapshot_root),
            "source_fingerprint": source_fingerprint(snapshot_root),
            "source_summary": source_summary(snapshot_root),
            "implementation": "TenGraph reproduction",
            "generator": {
                "cache_version": CACHE_VERSION,
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "torch": torch.__version__,
                "torch_intraop_threads": torch.get_num_threads(),
                "torch_interop_threads": torch.get_num_interop_threads(),
            },
        },
    )
    if progress is not None:
        progress("Building parameter-independent derived columns")
    build_derived(graph)
    graph.metadata["schema"] = _graph_schema(graph)
    return graph


def default_snapshot(repo_root: Path, scale_factor: str) -> Path:
    return (
        repo_root
        / "glap_bi"
        / "dataset"
        / "ldbc"
        / f"bi{scale_factor}"
        / "composite-projected-fk"
        / "initial_snapshot"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sf", required=True)
    parser.add_argument("--snapshot-root")
    parser.add_argument("--cache-root")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    snapshot_root = (
        Path(args.snapshot_root)
        if args.snapshot_root
        else default_snapshot(repo_root, args.sf)
    )
    cache_dir = resolve_cache_root(args.cache_root) / f"sf{args.sf}"
    graph = load_snapshot(
        snapshot_root,
        args.sf,
        progress=lambda message: print(message, flush=True),
    )
    print("Writing cache", flush=True)
    graph.save(cache_dir)
    print(json.dumps(graph.metadata, indent=2, sort_keys=True))
    print(f"Saved TenGraph cache to {cache_dir}")


if __name__ == "__main__":
    main()
