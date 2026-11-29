"""Columnar vertex storage and CUS graph topology for TenGraph."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, MutableMapping, Sequence

import numpy as np
import torch


@dataclass
class VertexTable:
    ids: torch.Tensor
    numeric: MutableMapping[str, torch.Tensor] = field(default_factory=dict)
    strings: MutableMapping[str, np.ndarray] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.ids.numel())

    @property
    def ids_numpy(self) -> np.ndarray:
        return self.ids.numpy()

    def lookup(self, original_ids: np.ndarray) -> np.ndarray:
        values = np.asarray(original_ids, dtype=np.int64)
        sorted_ids = self.ids_numpy
        positions = np.searchsorted(sorted_ids, values)
        in_range = positions < sorted_ids.size
        valid = np.zeros(values.shape, dtype=bool)
        if in_range.any():
            valid[in_range] = (
                sorted_ids[positions[in_range]] == values[in_range]
            )
        if not bool(valid.all()):
            missing = values[~valid][:5]
            raise ValueError(f"unknown vertex IDs: {missing.tolist()}")
        return positions.astype(np.int64, copy=False)


@dataclass
class CUS:
    source_count: int
    destination_count: int
    degrees: torch.Tensor
    destinations: torch.Tensor
    properties: MutableMapping[str, torch.Tensor] = field(default_factory=dict)

    @property
    def edge_count(self) -> int:
        return int(self.destinations.numel())

    def to(self, device: torch.device | str) -> "CUS":
        target = torch.device(device)
        return CUS(
            source_count=self.source_count,
            destination_count=self.destination_count,
            degrees=self.degrees.to(target),
            destinations=self.destinations.to(target),
            properties={
                key: value.to(target) for key, value in self.properties.items()
            },
        )


@dataclass
class EdgeStorage:
    forward: CUS
    reverse: CUS


@dataclass
class TensorGraph:
    vertices: MutableMapping[str, VertexTable]
    edges: MutableMapping[str, EdgeStorage]
    derived: MutableMapping[str, torch.Tensor | np.ndarray] = field(
        default_factory=dict
    )
    metadata: MutableMapping[str, object] = field(default_factory=dict)

    def vertex(self, name: str) -> VertexTable:
        return self.vertices[name]

    def edge(self, name: str, reverse: bool = False) -> CUS:
        storage = self.edges[name]
        return storage.reverse if reverse else storage.forward

    def save(self, cache_dir: Path) -> None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        graph_path = cache_dir / "graph.pkl"
        graph_temporary = cache_dir / "graph.pkl.tmp"
        with graph_temporary.open("wb") as handle:
            pickle.dump(self, handle, protocol=pickle.HIGHEST_PROTOCOL)
        graph_temporary.replace(graph_path)
        manifest = dict(self.metadata)
        manifest["cache_file"] = graph_path.name
        manifest["vertex_counts"] = {
            name: len(table) for name, table in self.vertices.items()
        }
        manifest["edge_counts"] = {
            name: edge.forward.edge_count for name, edge in self.edges.items()
        }
        manifest_path = cache_dir / "manifest.json"
        manifest_temporary = cache_dir / "manifest.json.tmp"
        manifest_temporary.write_text(
            json.dumps(manifest, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        manifest_temporary.replace(manifest_path)

    @classmethod
    def load(cls, cache_dir: Path) -> "TensorGraph":
        with (cache_dir / "graph.pkl").open("rb") as handle:
            value = pickle.load(handle)
        if not isinstance(value, cls):
            raise TypeError("cache does not contain a TensorGraph")
        return value


class QueryContext:
    """Per-query lazy device view; nothing is cached across requests."""

    def __init__(self, graph: TensorGraph, device: torch.device | str):
        self.graph = graph
        self.device = torch.device(device)
        self._edges: Dict[tuple[str, bool], CUS] = {}
        self._numeric: Dict[tuple[str, str], torch.Tensor] = {}
        self._ids: Dict[str, torch.Tensor] = {}
        self._derived: Dict[str, torch.Tensor] = {}

    def edge(self, name: str, reverse: bool = False) -> CUS:
        key = (name, reverse)
        if key not in self._edges:
            edge = self.graph.edge(name, reverse)
            self._edges[key] = (
                edge if self.device.type == "cpu" else edge.to(self.device)
            )
        return self._edges[key]

    def numeric(self, vertex: str, column: str) -> torch.Tensor:
        key = (vertex, column)
        if key not in self._numeric:
            value = self.graph.vertex(vertex).numeric[column]
            self._numeric[key] = (
                value if self.device.type == "cpu" else value.to(self.device)
            )
        return self._numeric[key]

    def ids(self, vertex: str) -> torch.Tensor:
        if vertex not in self._ids:
            value = self.graph.vertex(vertex).ids
            self._ids[vertex] = (
                value if self.device.type == "cpu" else value.to(self.device)
            )
        return self._ids[vertex]

    def derived(self, name: str) -> torch.Tensor:
        if name not in self._derived:
            value = self.graph.derived[name]
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"derived value is not a tensor: {name}")
            self._derived[name] = (
                value if self.device.type == "cpu" else value.to(self.device)
            )
        return self._derived[name]

    def tensor(self, value: torch.Tensor | np.ndarray | Sequence[int]) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value.to(self.device)
        return torch.as_tensor(value, device=self.device)

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def close(self) -> None:
        self.synchronize()
        self._edges.clear()
        self._numeric.clear()
        self._ids.clear()
        self._derived.clear()

    def __enter__(self) -> "QueryContext":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
