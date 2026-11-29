#!/usr/bin/env bash

set -eu
set -o pipefail

cd "$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd ..

. scripts/vars.sh

if ! command -v curl >/dev/null 2>&1; then
    echo "curl is required to check the GLAP service. Run ${GLAP_ROOT}/benchmark/scripts/start.sh first." >&2
    exit 1
fi

if ! curl -fsS "${GLAP_SERVICE_CONTROL_URL}/health" >/dev/null 2>&1; then
    echo "GLAP service is not running at ${GLAP_SERVICE_CONTROL_URL}." >&2
    echo "Start the benchmark stack first: bash ${GLAP_ROOT}/benchmark/scripts/start.sh" >&2
    exit 1
fi

if ! command -v docker >/dev/null 2>&1; then
    echo "docker is required to check Neo4j. Run ${GLAP_ROOT}/benchmark/scripts/start.sh first." >&2
    exit 1
fi

if ! docker ps --format '{{.Names}}' | grep -qx "${NEO4J_CONTAINER_NAME}"; then
    echo "Neo4j container is not running: ${NEO4J_CONTAINER_NAME}." >&2
    echo "Start the benchmark stack first: bash ${GLAP_ROOT}/benchmark/scripts/start.sh" >&2
    exit 1
fi

glap_check_neo4j_apoc_timeout_config
