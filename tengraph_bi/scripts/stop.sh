#!/usr/bin/env bash

set -eu
set -o pipefail

SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TENGRAPH_ROOT="$(cd "${SCRIPT_ROOT}/.." && pwd)"
REPO_ROOT="$(cd "${TENGRAPH_ROOT}/.." && pwd)"
PID_FILE="${REPO_ROOT}/tmp/tengraph_bi/service.pid"
NEO4J_SCRIPT="${SCRIPT_ROOT}/neo4j.sh"
PORT="${TENGRAPH_SERVICE_PORT:-8081}"
CONTROL_URL="${TENGRAPH_SERVICE_CONTROL_URL:-http://127.0.0.1:${PORT}}"
SERVICE_STOPPED=0

cd "${TENGRAPH_ROOT}"
if command -v curl >/dev/null 2>&1; then
    if curl -fsS "${CONTROL_URL}/health" >/dev/null 2>&1; then
        curl -fsS -X POST "${CONTROL_URL}/shutdown" >/dev/null 2>&1 || true
        for _ in $(seq 1 50); do
            if ! curl -fsS "${CONTROL_URL}/health" >/dev/null 2>&1; then
                echo "Stopped TenGraph service via ${CONTROL_URL}/shutdown"
                SERVICE_STOPPED=1
                break
            fi
            sleep 0.1
        done
    fi
fi

if [ "${SERVICE_STOPPED}" -eq 0 ] && [ -f "${PID_FILE}" ]; then
    PID="$(cat "${PID_FILE}")"
    if kill -0 "${PID}" >/dev/null 2>&1; then
        COMMAND="$(ps -p "${PID}" -o args= 2>/dev/null || true)"
        if [[ "${COMMAND}" == *"tengraph.service"* ]]; then
            kill "${PID}"
            wait "${PID}" 2>/dev/null || true
            echo "TenGraph service stopped"
        else
            echo "Refusing to stop PID ${PID}: it is not a TenGraph service" >&2
        fi
    else
        echo "TenGraph service is already stopped"
    fi
elif [ "${SERVICE_STOPPED}" -eq 0 ]; then
    echo "TenGraph service is already stopped"
fi
rm -f "${PID_FILE}"

bash "${NEO4J_SCRIPT}" stop
echo "TenGraph benchmark stack is stopped"
