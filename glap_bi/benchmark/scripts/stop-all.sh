#!/usr/bin/env bash

set -eu
set -o pipefail

cd "$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd ..

. scripts/vars.sh

SERVICE_OK=0
NEO4J_OK=0

if command -v curl >/dev/null 2>&1; then
    if curl -fsS -X POST "${GLAP_SERVICE_CONTROL_URL}/shutdown" >/dev/null 2>&1; then
        echo "Stopped GLAP service via ${GLAP_SERVICE_CONTROL_URL}/shutdown"
        SERVICE_OK=1
    else
        echo "GLAP service was not stopped via HTTP shutdown; it may already be down"
    fi
else
    echo "curl not found; skipping GLAP service shutdown"
fi

if [ "${SERVICE_OK}" -eq 0 ] && [ -f "${GLAP_SERVICE_PID_FILE}" ]; then
    SERVICE_PID="$(cat "${GLAP_SERVICE_PID_FILE}")"
    if kill "${SERVICE_PID}" >/dev/null 2>&1; then
        echo "Stopped GLAP service process ${SERVICE_PID}"
        SERVICE_OK=1
    fi
fi

if command -v docker >/dev/null 2>&1; then
    if docker stop "${NEO4J_CONTAINER_NAME}" >/dev/null 2>&1; then
        echo "Stopped Neo4j container ${NEO4J_CONTAINER_NAME}"
        NEO4J_OK=1
    else
        echo "Neo4j container was not stopped; it may already be down"
    fi
else
    echo "docker not found; skipping Neo4j shutdown"
fi

rm -f "${GLAP_SERVICE_PID_FILE}"

if [ "${SERVICE_OK}" -eq 0 ] && [ "${NEO4J_OK}" -eq 0 ]; then
    exit 1
fi
