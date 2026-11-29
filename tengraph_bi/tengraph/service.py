"""HTTP service exposing the TenGraph benchmark contract."""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict
from urllib.parse import urlparse

from .paths import resolve_cache_root
from .worker import TenGraphWorker


class TenGraphRequestHandler(BaseHTTPRequestHandler):
    server: "TenGraphHTTPServer"

    def log_message(self, format_string: str, *args) -> None:
        print(
            f"{self.address_string()} - "
            + (format_string % args),
            flush=True,
        )

    def _write_json(self, status_code: int, payload: dict) -> None:
        payload.pop("result_serialize_s", None)
        serialization_start = time.perf_counter()
        serialized = json.dumps(
            payload, ensure_ascii=False, separators=(",", ":")
        )
        serialization_time = time.perf_counter() - serialization_start
        body = (
            '{"result_serialize_s":'
            + repr(serialization_time)
            + ","
            + serialized[1:]
        ).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def do_GET(self) -> None:
        if urlparse(self.path).path != "/health":
            self._write_json(
                404, {"ok": False, "status": "unsupported", "error": "not found"}
            )
            return
        self._write_json(
            200,
            {
                "ok": self.server.worker.alive,
                "status": (
                    "healthy" if self.server.worker.alive else "error"
                ),
                "implementation": "TenGraph reproduction",
            },
        )

    def do_POST(self) -> None:
        request_start = time.perf_counter()
        path = urlparse(self.path).path
        if path == "/shutdown":
            self._write_json(
                200,
                {
                    "ok": True,
                    "status": "stopping",
                    "implementation": "TenGraph reproduction",
                },
            )
            threading.Thread(
                target=self.server.shutdown,
                daemon=True,
            ).start()
            return
        if path not in {"/tengraph/query", "/tengraph/warmup"}:
            self._write_json(
                404, {"ok": False, "status": "unsupported", "error": "not found"}
            )
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            command = "query" if path.endswith("/query") else "warmup"
            request = {
                "command": command,
                "query": str(payload["query"]),
                "sf": str(payload["sf"]),
                "mode": str(payload.get("mode", "cpu")),
                "config": payload.get("config") or {},
            }
            if command == "query":
                request["param_index"] = int(payload["param_index"])
            response = self.server.worker.request(
                request, self.server.query_timeout
            )
        except BaseException as error:
            response = {
                "ok": False,
                "status": "error",
                "error": str(error),
                "error_type": type(error).__name__,
            }
        response.setdefault("rows", [])
        response.setdefault("engine_time_s", 0.0)
        response.setdefault("param_prepare_s", 0.0)
        response.setdefault("precomputation_time_s", 0.0)
        response["service_total_s"] = time.perf_counter() - request_start
        self._write_json(200, response)


class TenGraphHTTPServer(ThreadingHTTPServer):
    def __init__(
        self,
        address,
        worker: TenGraphWorker,
        query_timeout: float,
    ):
        super().__init__(address, TenGraphRequestHandler)
        self.worker = worker
        self.query_timeout = query_timeout


def _snapshot_roots(values: list[str]) -> Dict[str, Path]:
    roots = {}
    for value in values:
        scale_factor, path = value.split("=", 1)
        roots[scale_factor] = Path(path)
    return roots


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--cache-root")
    parser.add_argument("--query-timeout", type=float, default=7200.0)
    parser.add_argument(
        "--snapshot-root",
        action="append",
        default=[],
        metavar="SF=PATH",
    )
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    worker = TenGraphWorker(
        repo_root,
        resolve_cache_root(args.cache_root),
        _snapshot_roots(args.snapshot_root),
    )
    server = TenGraphHTTPServer(
        (args.host, args.port), worker, args.query_timeout
    )
    print(
        f"TenGraph service listening on {args.host}:{args.port}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        worker.close()


if __name__ == "__main__":
    main()
