"""Isolated long-lived worker process for the TenGraph service."""

from __future__ import annotations

import multiprocessing as mp
import signal
import threading
import traceback
from pathlib import Path
from typing import Dict

import torch

from .engine import TenGraphEngine


def _error_response(error: BaseException) -> dict:
    if isinstance(error, torch.cuda.OutOfMemoryError):
        status = "OOM"
    elif isinstance(error, TimeoutError):
        status = "timeout"
    elif (
        isinstance(error, IndexError)
        or "unsupported" in str(error).lower()
        or "cuda is not available" in str(error).lower()
    ):
        status = "unsupported"
    else:
        status = "error"
    return {
        "ok": False,
        "status": status,
        "error": str(error),
        "error_type": type(error).__name__,
    }


def _worker_main(
    connection,
    repo_root: str,
    cache_root: str,
    snapshot_roots: Dict[str, str],
) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    engine = TenGraphEngine(
        Path(repo_root),
        Path(cache_root),
        {
            key: Path(value)
            for key, value in snapshot_roots.items()
        },
    )
    while True:
        request = connection.recv()
        if request.get("command") == "stop":
            connection.send({"ok": True, "status": "stopped"})
            return
        try:
            if request["command"] == "query":
                response = engine.run(
                    request["query"],
                    request["sf"],
                    request["param_index"],
                    request["mode"],
                    request.get("config"),
                )
            elif request["command"] == "warmup":
                response = engine.warmup(
                    request["query"],
                    request["sf"],
                    request["mode"],
                    request.get("config"),
                )
            else:
                raise ValueError(
                    f"unsupported worker command: {request.get('command')}"
                )
        except BaseException as error:
            response = _error_response(error)
            response["traceback"] = traceback.format_exc()
            if isinstance(error, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
        connection.send(response)


class TenGraphWorker:
    def __init__(
        self,
        repo_root: Path,
        cache_root: Path,
        snapshot_roots: Dict[str, Path] | None = None,
    ):
        self._context = mp.get_context("spawn")
        self._lock = threading.Lock()
        self._repo_root = str(repo_root)
        self._cache_root = str(cache_root)
        self._snapshot_roots = {
            key: str(value)
            for key, value in (snapshot_roots or {}).items()
        }
        self._start_process()

    def _start_process(self) -> None:
        parent, child = self._context.Pipe()
        self._connection = parent
        self._process = self._context.Process(
            target=_worker_main,
            args=(
                child,
                self._repo_root,
                self._cache_root,
                self._snapshot_roots,
            ),
            daemon=True,
        )
        self._process.start()

    @property
    def alive(self) -> bool:
        return self._process.is_alive()

    def request(
        self, payload: dict, timeout_s: float | None = None
    ) -> dict:
        with self._lock:
            if not self.alive:
                return {
                    "ok": False,
                    "status": "error",
                    "error": "TenGraph worker is not running",
                }
            self._connection.send(payload)
            if timeout_s is not None and not self._connection.poll(timeout_s):
                self._process.terminate()
                self._process.join(timeout=10)
                self._start_process()
                return {
                    "ok": False,
                    "status": "timeout",
                    "error": (
                        f"TenGraph worker exceeded {timeout_s:.3f} seconds"
                    ),
                }
            return self._connection.recv()

    def close(self) -> None:
        with self._lock:
            if not self.alive:
                return
            try:
                self._connection.send({"command": "stop"})
                self._connection.recv()
            except (BrokenPipeError, ConnectionResetError, EOFError, OSError):
                pass
            self._process.join(timeout=10)
