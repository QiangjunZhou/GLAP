#!/usr/bin/env bash

set -eu
set -o pipefail

SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TENGRAPH_ROOT="$(cd "${SCRIPT_ROOT}/.." && pwd)"
REPO_ROOT="$(cd "${TENGRAPH_ROOT}/.." && pwd)"
ACTION="${1:-}"

cd "${TENGRAPH_ROOT}"
export GLAP_REQUEST_TIMEOUT="${GLAP_REQUEST_TIMEOUT:-${TENGRAPH_REQUEST_TIMEOUT:-7200}}"
. "${REPO_ROOT}/glap_bi/benchmark/scripts/vars.sh"

usage() {
    echo "Usage: bash scripts/neo4j.sh start|require|stop" >&2
}

require_docker() {
    if ! command -v docker >/dev/null 2>&1; then
        echo "docker is required to manage the shared Neo4j container." >&2
        exit 1
    fi
}

require_paths() {
    if [ ! -d "${NEO4J_DATA_DIR}" ]; then
        echo "Neo4j data directory does not exist: ${NEO4J_DATA_DIR}" >&2
        echo "For a non-default layout, set it explicitly before starting:" >&2
        echo "  export LDBC_CYPHER_ROOT=/path/to/ldbc_snb_bi/cypher" >&2
        exit 1
    fi
    if [ -z "${NEO4J_CSV_DIR:-}" ] || [ ! -d "${NEO4J_CSV_DIR}" ]; then
        echo "Neo4j CSV directory does not exist: ${NEO4J_CSV_DIR:-<unset>}" >&2
        echo "Set SF/NEO4J_CSV_DIR, then rerun bash scripts/start.sh." >&2
        exit 1
    fi
}

require_running() {
    require_docker
    if ! docker ps --format '{{.Names}}' | grep -qx "${NEO4J_CONTAINER_NAME}"; then
        echo "Neo4j container is not running: ${NEO4J_CONTAINER_NAME}." >&2
        echo "Start the stack first: bash scripts/start.sh" >&2
        exit 1
    fi
    glap_check_neo4j_apoc_timeout_config
}

start_neo4j() {
    require_docker
    require_paths

    neo4j_apoc_args=(
        --add-host=host.docker.internal:host-gateway
        --env "NEO4J_PLUGINS=${NEO4J_PLUGINS_JSON}"
        --env "NEO4J_dbms_security_procedures_unrestricted=${NEO4J_PROCEDURES_UNRESTRICTED}"
        --env "NEO4J_dbms_security_procedures_allowlist=${NEO4J_PROCEDURES_ALLOWLIST}"
        --env "apoc.http.timeout.read=${GLAP_APOC_HTTP_TIMEOUT_READ_MS}"
        --env "apoc.http.timeout.connect=${GLAP_APOC_HTTP_TIMEOUT_CONNECT_MS}"
    )
    proxy_env_args=()
    while IFS= read -r proxy_env; do
        proxy_env_args+=(--env "${proxy_env}")
    done < <(env | grep -E 'http_proxy|https_proxy' || true)

    if docker ps --format '{{.Names}}' | grep -qx "${NEO4J_CONTAINER_NAME}"; then
        echo "Neo4j container already running: ${NEO4J_CONTAINER_NAME}"
    else
        docker run --rm \
            "${proxy_env_args[@]}" \
            --user="$(id -u):$(id -g)" \
            --publish=7474:7474 \
            --publish=7687:7687 \
            --detach \
            --ulimit nofile=40000:40000 \
            ${NEO4J_ENV_VARS} \
            --volume="${NEO4J_DATA_DIR}":/data:z \
            --volume="${NEO4J_CSV_DIR}":/import:z \
            --volume="${NEO4J_CONTAINER_ROOT}"/logs:/logs:z \
            --volume="${NEO4J_CONTAINER_ROOT}"/plugins:/plugins:z \
            "${neo4j_apoc_args[@]}" \
            --env NEO4J_AUTH=none \
            --name "${NEO4J_CONTAINER_NAME}" \
            ${NEO4J_DOCKER_PLATFORM_FLAG} \
            neo4j:"${NEO4J_VERSION}"

        echo -n "Waiting for the database to start ."
        for _ in $(seq 1 120); do
            if docker logs "${NEO4J_CONTAINER_NAME}" 2>&1 | grep -q "Started"; then
                echo
                echo "Database started."
                break
            fi
            echo -n " ."
            sleep 1
        done
        if ! docker logs "${NEO4J_CONTAINER_NAME}" 2>&1 | grep -q "Started"; then
            echo
            echo "Timed out waiting for Neo4j" >&2
            exit 1
        fi
    fi

    glap_check_neo4j_apoc_timeout_config
}

stop_neo4j() {
    require_docker
    if docker stop "${NEO4J_CONTAINER_NAME}" >/dev/null 2>&1; then
        echo "Stopped shared Neo4j container ${NEO4J_CONTAINER_NAME}"
    else
        echo "Shared Neo4j container is already stopped: ${NEO4J_CONTAINER_NAME}"
    fi
}

case "${ACTION}" in
    start)
        start_neo4j
        ;;
    require)
        require_running
        ;;
    stop)
        stop_neo4j
        ;;
    *)
        usage
        exit 2
        ;;
esac
