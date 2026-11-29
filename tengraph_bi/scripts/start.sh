#!/usr/bin/env bash

set -eu
set -o pipefail

SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TENGRAPH_ROOT="$(cd "${SCRIPT_ROOT}/.." && pwd)"
REPO_ROOT="$(cd "${TENGRAPH_ROOT}/.." && pwd)"
RUNTIME_DIR="${REPO_ROOT}/tmp/tengraph_bi"
CACHE_ROOT="${TENGRAPH_CACHE_ROOT:-results/cache}"
PORT="${TENGRAPH_SERVICE_PORT:-8081}"
CONTROL_URL="${TENGRAPH_SERVICE_CONTROL_URL:-http://127.0.0.1:${PORT}}"
PID_FILE="${RUNTIME_DIR}/service.pid"
LOG_FILE="${RUNTIME_DIR}/service.log"
NEO4J_SCRIPT="${SCRIPT_ROOT}/neo4j.sh"

cd "${TENGRAPH_ROOT}"
mkdir -p "${RUNTIME_DIR}"
if curl -fsS "${CONTROL_URL}/health" >/dev/null 2>&1; then
    echo "TenGraph service is already running at ${CONTROL_URL}"
else
    nohup env PYTHONPATH="${TENGRAPH_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
        python3 -m tengraph.service \
        --host 0.0.0.0 \
        --port "${PORT}" \
        --query-timeout "${TENGRAPH_QUERY_TIMEOUT:-7200}" \
        --cache-root "${CACHE_ROOT}" \
        >"${LOG_FILE}" 2>&1 &
    echo "$!" >"${PID_FILE}"

    for _ in $(seq 1 60); do
        if curl -fsS "${CONTROL_URL}/health" >/dev/null 2>&1; then
            echo "TenGraph service started at ${CONTROL_URL}"
            break
        fi
        sleep 1
    done
    if ! curl -fsS "${CONTROL_URL}/health" >/dev/null 2>&1; then
        echo "TenGraph service failed to start; see ${LOG_FILE}" >&2
        exit 1
    fi
fi

export GLAP_REQUEST_TIMEOUT="${GLAP_REQUEST_TIMEOUT:-${TENGRAPH_REQUEST_TIMEOUT:-7200}}"
bash "${NEO4J_SCRIPT}" start
echo "TenGraph benchmark stack is ready"
