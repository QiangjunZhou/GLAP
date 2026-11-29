#!/usr/bin/env bash

set -eu
set -o pipefail

SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TENGRAPH_ROOT="$(cd "${SCRIPT_ROOT}/.." && pwd)"
PORT="${TENGRAPH_SERVICE_PORT:-8081}"
CONTROL_URL="${TENGRAPH_SERVICE_CONTROL_URL:-http://127.0.0.1:${PORT}}"

cd "${TENGRAPH_ROOT}"
if ! command -v curl >/dev/null 2>&1; then
    echo "curl is required to check the TenGraph service." >&2
    exit 1
fi
if ! curl -fsS "${CONTROL_URL}/health" >/dev/null 2>&1; then
    echo "TenGraph service is not running at ${CONTROL_URL}." >&2
    echo "Start the stack first: bash scripts/start.sh" >&2
    exit 1
fi

export GLAP_REQUEST_TIMEOUT="${GLAP_REQUEST_TIMEOUT:-${TENGRAPH_REQUEST_TIMEOUT:-7200}}"
bash "${SCRIPT_ROOT}/neo4j.sh" require
