#!/usr/bin/env bash

set -eu
set -o pipefail

cd "$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd ..

. scripts/vars.sh

GLAP_PYTHON="${GLAP_PYTHON:-python3}"

if ! command -v curl >/dev/null 2>&1; then
    echo "curl is required to manage the GLAP service"
    exit 1
fi

if ! command -v docker >/dev/null 2>&1; then
    echo "docker is required to start Neo4j"
    exit 1
fi

if [ ! -d "${NEO4J_DATA_DIR}" ]; then
    echo "Neo4j data directory does not exist"
    exit 1
fi

if [ -z "${NEO4J_CSV_DIR:-}" ] || [ ! -d "${NEO4J_CSV_DIR}" ]; then
    echo "Neo4j CSV directory does not exist. Set LDBC_ROOT/SF or NEO4J_CSV_DIR."
    exit 1
fi

mkdir -p "${GLAP_SERVICE_RUNTIME_DIR}"

if curl -fsS "${GLAP_SERVICE_CONTROL_URL}/health" >/dev/null 2>&1; then
    echo "GLAP service already running at ${GLAP_SERVICE_CONTROL_URL}"
else
    make -C "${GLAP_ROOT}"
    nohup "${GLAP_PYTHON}" "${GLAP_SERVICE_SCRIPT}" \
        --host "${GLAP_SERVICE_BIND_HOST}" \
        --port "${GLAP_SERVICE_PORT}" \
        > "${GLAP_SERVICE_LOG}" 2>&1 &
    echo "$!" > "${GLAP_SERVICE_PID_FILE}"

    echo -n "Waiting for the GLAP service to start ."
    for _ in $(seq 1 60); do
        if curl -fsS "${GLAP_SERVICE_CONTROL_URL}/health" >/dev/null 2>&1; then
            echo
            echo "GLAP service started."
            break
        fi
        echo -n " ."
        sleep 1
    done
if ! curl -fsS "${GLAP_SERVICE_CONTROL_URL}/health" >/dev/null 2>&1; then
        echo
        echo "Timed out waiting for GLAP service. See ${GLAP_SERVICE_LOG}"
        exit 1
    fi
fi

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
        --volume="${NEO4J_LOG_DIR:-${NEO4J_CONTAINER_ROOT}/logs}":/logs:z \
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
        echo "Timed out waiting for Neo4j"
        exit 1
    fi
fi

glap_check_neo4j_apoc_timeout_config
