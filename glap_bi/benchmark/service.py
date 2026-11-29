#!/usr/bin/env python3

import argparse
import atexit
import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess
import threading

from paths import GLAP_ROOT
from queries import parse_glap_payload

DEFAULT_BINARY = GLAP_ROOT / "test" / "benchmark_server"


def ensure_binary(binary_path):
    if binary_path.exists():
        return
    subprocess.run(["make"], cwd=GLAP_ROOT, check=True)


def encode_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


class WorkerProcess:
    def __init__(self, sf, binary_path):
        self.sf = str(sf)
        self.binary_path = binary_path
        self.lock = threading.Lock()
        self.process = subprocess.Popen(
            [
                str(self.binary_path),
                "serve",
                "--sf",
                self.sf,
                "--output-dir",
                str(Path(os.environ.get("GLAP_SERVICE_OUTPUT_ROOT", str(GLAP_ROOT / "results" / "service"))) / f"sf{self.sf}"),
            ],
            cwd=GLAP_ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
        )

    def request(self, command, payload):
        if self.process.poll() is not None:
            raise RuntimeError(f"GLAP worker for sf={self.sf} is not running")

        tokens = [command]
        for key, value in payload.items():
            tokens.append(f"{key}={encode_value(value)}")
        line = "\t".join(tokens)

        with self.lock:
            assert self.process.stdin is not None
            assert self.process.stdout is not None
            self.process.stdin.write(line + "\n")
            self.process.stdin.flush()
            response_line = self.process.stdout.readline()

        if not response_line:
            raise RuntimeError(f"GLAP worker for sf={self.sf} closed its protocol stream")
        return json.loads(response_line)

    def close(self):
        if self.process.poll() is not None:
            return
        try:
            self.request("EXIT", {})
        except Exception:
            pass
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=5)


class WorkerPool:
    def __init__(self, binary_path):
        self.binary_path = binary_path
        self.lock = threading.Lock()
        self.workers = {}

    def get(self, sf):
        key = str(sf)
        with self.lock:
            worker = self.workers.get(key)
            if worker is None or worker.process.poll() is not None:
                worker = WorkerProcess(key, self.binary_path)
                self.workers[key] = worker
            return worker

    def close(self):
        with self.lock:
            workers = list(self.workers.values())
            self.workers.clear()
        for worker in workers:
            worker.close()


def make_handler(worker_pool):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status, payload):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self):
            content_length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_length)
            if not raw_body:
                return {}
            return json.loads(raw_body.decode("utf-8"))

        def _flatten_request(self, body, include_param_index):
            payload = {
                "query": body["query"],
                "mode": body.get("mode", "auto"),
            }
            if include_param_index:
                payload["param_index"] = body["param_index"]

            for key, value in body.get("config", {}).items():
                payload[key] = value

            return payload

        def do_GET(self):
            if self.path != "/health":
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})
                return
            self._send_json(HTTPStatus.OK, {"ok": True})

        def do_POST(self):
            try:
                body = self._read_json()

                if self.path == "/shutdown":
                    self._send_json(HTTPStatus.OK, {"ok": True, "status": "shutting_down"})
                    threading.Thread(target=self.server.shutdown, daemon=True).start()
                    return

                if self.path == "/glap/query":
                    worker = worker_pool.get(body["sf"])
                    response = worker.request("RUN", self._flatten_request(body, include_param_index=True))
                    if response.get("ok", False):
                        query_num = int("".join(ch for ch in body["query"] if ch.isdigit()))
                        rows, parsed_precompute = parse_glap_payload(query_num, response.get("payload", ""))
                        response["rows"] = rows
                        if response.get("precomputation_time_s", 0.0) == 0.0 and parsed_precompute is not None:
                            response["precomputation_time_s"] = parsed_precompute
                    status = HTTPStatus.OK if response.get("ok", False) else HTTPStatus.BAD_GATEWAY
                    self._send_json(status, response)
                    return

                if self.path == "/glap/warmup":
                    worker = worker_pool.get(body["sf"])
                    response = worker.request("WARMUP", self._flatten_request(body, include_param_index=False))
                    status = HTTPStatus.OK if response.get("ok", False) else HTTPStatus.BAD_GATEWAY
                    self._send_json(status, response)
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})
            except KeyError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"Missing field: {exc.args[0]}"})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})

        def log_message(self, fmt, *args):
            return

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--binary", default=str(DEFAULT_BINARY))
    args = parser.parse_args()

    binary_path = Path(args.binary)
    ensure_binary(binary_path)

    worker_pool = WorkerPool(binary_path)
    atexit.register(worker_pool.close)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(worker_pool))
    try:
        server.serve_forever()
    finally:
        server.server_close()
        worker_pool.close()


if __name__ == "__main__":
    main()
