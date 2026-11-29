"""TenGraph query engine lifecycle and timing boundary."""

from __future__ import annotations

import json
import pickle
import re
import time
from pathlib import Path
from typing import Dict, Tuple

import torch

from .loader import CACHE_VERSION, default_snapshot, load_snapshot, source_fingerprint
from .parameters import ParameterStore
from .paths import resolve_cache_root
from .queries import SUPPORTED_VARIANTS, execute_query
from .storage import QueryContext, TensorGraph


class TenGraphEngine:
    def __init__(
        self,
        repo_root: Path,
        cache_root: Path | None = None,
        snapshot_roots: Dict[str, Path] | None = None,
    ):
        self.repo_root = repo_root.resolve()
        self.cache_root = (
            resolve_cache_root(cache_root)
            if cache_root is not None
            else resolve_cache_root()
        )
        self.snapshot_roots = {
            str(key): Path(value)
            for key, value in (snapshot_roots or {}).items()
        }
        self.parameters = ParameterStore(
            self.repo_root / "glap_bi" / "dataset" / "ldbc" / "parameters"
        )
        self.graphs: Dict[str, TensorGraph] = {}

    def _snapshot_root(self, scale_factor: str) -> Path:
        return self.snapshot_roots.get(
            str(scale_factor),
            default_snapshot(self.repo_root, str(scale_factor)),
        )

    def _load_graph(self, scale_factor: str) -> Tuple[TensorGraph, float]:
        sf = str(scale_factor)
        if sf in self.graphs:
            return self.graphs[sf], 0.0
        start = time.perf_counter()
        cache_dir = self.cache_root / f"sf{sf}"
        snapshot_root = self._snapshot_root(sf).resolve()
        graph = None
        graph_path = cache_dir / "graph.pkl"
        manifest_path = cache_dir / "manifest.json"
        current_fingerprint = source_fingerprint(snapshot_root)
        if graph_path.exists() and manifest_path.exists():
            try:
                manifest = json.loads(
                    manifest_path.read_text(encoding="utf-8")
                )
                if (
                    manifest.get("cache_version") == CACHE_VERSION
                    and manifest.get("source_fingerprint")
                    == current_fingerprint
                ):
                    candidate = TensorGraph.load(cache_dir)
                    if (
                        candidate.metadata.get("cache_version")
                        == CACHE_VERSION
                        and candidate.metadata.get("source_fingerprint")
                        == current_fingerprint
                    ):
                        graph = candidate
            except (
                OSError,
                EOFError,
                pickle.UnpicklingError,
                AttributeError,
                TypeError,
                json.JSONDecodeError,
            ):
                graph = None
        if graph is None:
            graph = load_snapshot(snapshot_root, sf)
            graph.save(cache_dir)
        self.graphs[sf] = graph
        return graph, time.perf_counter() - start

    @staticmethod
    def _device(mode: str) -> torch.device:
        if mode == "cpu":
            return torch.device("cpu")
        if mode != "gpu":
            raise ValueError(f"unsupported TenGraph mode: {mode}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available to PyTorch")
        return torch.device("cuda")

    @staticmethod
    def _validate_variant(query_variant: str) -> str:
        variant = str(query_variant)
        if variant not in SUPPORTED_VARIANTS:
            raise ValueError(f"unsupported query variant: {variant}")
        if re.fullmatch(r"\d+[ab]?", variant) is None:
            raise ValueError(f"invalid query variant: {variant}")
        return variant

    def run(
        self,
        query_variant: str,
        scale_factor: str,
        parameter_index: int,
        mode: str,
        config: dict | None = None,
    ) -> dict:
        del config
        variant = self._validate_variant(query_variant)
        graph, precomputation_time = self._load_graph(str(scale_factor))
        parameter_start = time.perf_counter()
        parameters = self.parameters.get(
            str(scale_factor), variant, int(parameter_index)
        )
        parameter_time = time.perf_counter() - parameter_start
        device = self._device(mode)
        engine_start = time.perf_counter()
        with QueryContext(graph, device) as context:
            rows = execute_query(context, variant, parameters)
            context.synchronize()
        engine_time = time.perf_counter() - engine_start
        return {
            "ok": True,
            "status": "success",
            "rows": rows,
            "engine_time_s": engine_time,
            "param_prepare_s": parameter_time,
            "precomputation_time_s": precomputation_time,
            "implementation": "TenGraph reproduction",
        }

    def warmup(
        self,
        query_variant: str,
        scale_factor: str,
        mode: str,
        config: dict | None = None,
    ) -> dict:
        variant = self._validate_variant(query_variant)
        graph, precomputation_time = self._load_graph(str(scale_factor))
        del graph
        del config
        self._device(mode)
        self.parameters.rows(str(scale_factor), variant)
        return {
            "ok": True,
            "status": "success",
            "warmup_runs": 0,
            "precomputation_time_s": precomputation_time,
            "implementation": "TenGraph reproduction",
        }
