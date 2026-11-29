pushd . > /dev/null

cd "$( cd "$( dirname "${BASH_SOURCE[0]:-${(%):-%x}}" )" >/dev/null 2>&1 && pwd )"
cd ..

export GLAP_BENCHMARK_ROOT="$(pwd)"
export GLAP_ROOT="$(cd "${GLAP_BENCHMARK_ROOT}/.." && pwd)"
export REPO_ROOT="$(cd "${GLAP_ROOT}/.." && pwd)"

export SF="${SF:-10}"
export LDBC_ROOT="${LDBC_ROOT:-${REPO_ROOT}/ldbc_snb_bi}"
export LDBC_CYPHER_ROOT="${LDBC_CYPHER_ROOT:-${LDBC_ROOT}/cypher}"
export LDBC_COMMON_ROOT="${LDBC_COMMON_ROOT:-${LDBC_ROOT}/common}"
export LDBC_PARAMETERS_ROOT="${LDBC_PARAMETERS_ROOT:-${LDBC_ROOT}/parameters}"

if [ -z "${NEO4J_CSV_DIR:-}" ]; then
    LOCAL_CSV_DIR="${GLAP_ROOT}/dataset/ldbc/bi${SF}/composite-projected-fk"
    if [ -d "${LOCAL_CSV_DIR}" ]; then
        export NEO4J_CSV_DIR="${LOCAL_CSV_DIR}"
    elif [ -n "${LDBC_SNB_DATAGEN_DIR:-}" ] && [ -f "${LDBC_CYPHER_ROOT}/scripts/use-datagen-data-set.sh" ]; then
        . "${LDBC_CYPHER_ROOT}/scripts/use-datagen-data-set.sh"
    fi
fi

export NEO4J_CONTAINER_NAME="${NEO4J_CONTAINER_NAME:-snb-bi-neo4j}"
export NEO4J_CONTAINER_ROOT="${NEO4J_CONTAINER_ROOT:-${LDBC_CYPHER_ROOT}/scratch}"
export NEO4J_DATA_DIR="${NEO4J_DATA_DIR:-${NEO4J_CONTAINER_ROOT}/data}"
export NEO4J_ENV_VARS="${NEO4J_ENV_VARS:-"--env NEO4J_server_memory_pagecache_size=128g --env NEO4J_server_memory_heap_max__size=32g --env NEO4J_server_memory_heap_initial__size=32g"}"
export NEO4J_VERSION="${NEO4J_VERSION:-5.21.0}"
export NEO4J_PLUGINS_JSON="${NEO4J_PLUGINS_JSON:-[\"apoc\"]}"
export NEO4J_PROCEDURES_UNRESTRICTED="${NEO4J_PROCEDURES_UNRESTRICTED:-apoc.*}"
export NEO4J_PROCEDURES_ALLOWLIST="${NEO4J_PROCEDURES_ALLOWLIST:-apoc.*}"

glap_vars_fail() {
    echo "$1" >&2
    return 1 2>/dev/null || exit 1
}

export GLAP_REQUEST_TIMEOUT="${GLAP_REQUEST_TIMEOUT:-7200}"
if [ -z "${GLAP_APOC_HTTP_TIMEOUT_READ_MS:-}" ]; then
    GLAP_APOC_HTTP_TIMEOUT_READ_MS="$(
        awk -v seconds="${GLAP_REQUEST_TIMEOUT}" 'BEGIN {
            if (seconds !~ /^[0-9]+([.][0-9]+)?$/) {
                exit 1
            }
            printf "%d", seconds * 1000
        }'
    )" || glap_vars_fail "Invalid GLAP_REQUEST_TIMEOUT: ${GLAP_REQUEST_TIMEOUT}"
fi
case "${GLAP_APOC_HTTP_TIMEOUT_READ_MS}" in
    ""|*[!0-9]*)
        glap_vars_fail "Invalid GLAP_APOC_HTTP_TIMEOUT_READ_MS: ${GLAP_APOC_HTTP_TIMEOUT_READ_MS}"
        ;;
esac
export GLAP_APOC_HTTP_TIMEOUT_READ_MS

export GLAP_APOC_HTTP_TIMEOUT_CONNECT_MS="${GLAP_APOC_HTTP_TIMEOUT_CONNECT_MS:-10000}"
case "${GLAP_APOC_HTTP_TIMEOUT_CONNECT_MS}" in
    ""|*[!0-9]*)
        glap_vars_fail "Invalid GLAP_APOC_HTTP_TIMEOUT_CONNECT_MS: ${GLAP_APOC_HTTP_TIMEOUT_CONNECT_MS}"
        ;;
esac

glap_check_neo4j_apoc_timeout_config() {
    local current_read_timeout
    local current_connect_timeout

    current_read_timeout="$(docker exec "${NEO4J_CONTAINER_NAME}" printenv apoc.http.timeout.read 2>/dev/null || true)"
    current_connect_timeout="$(docker exec "${NEO4J_CONTAINER_NAME}" printenv apoc.http.timeout.connect 2>/dev/null || true)"

    if [ "${current_read_timeout}" != "${GLAP_APOC_HTTP_TIMEOUT_READ_MS}" ] || \
       [ "${current_connect_timeout}" != "${GLAP_APOC_HTTP_TIMEOUT_CONNECT_MS}" ]; then
        echo "Neo4j container ${NEO4J_CONTAINER_NAME} is running with mismatched APOC HTTP timeout settings." >&2
        echo "Expected apoc.http.timeout.read=${GLAP_APOC_HTTP_TIMEOUT_READ_MS}, found ${current_read_timeout:-<unset>}." >&2
        echo "Expected apoc.http.timeout.connect=${GLAP_APOC_HTTP_TIMEOUT_CONNECT_MS}, found ${current_connect_timeout:-<unset>}." >&2
        echo "Restart the benchmark stack: bash ${GLAP_ROOT}/benchmark/scripts/stop-all.sh && bash ${GLAP_ROOT}/benchmark/scripts/start.sh" >&2
        return 1
    fi
}

export GLAP_SERVICE_PORT="${GLAP_SERVICE_PORT:-3090}"
export GLAP_SERVICE_BIND_HOST="${GLAP_SERVICE_BIND_HOST:-0.0.0.0}"
export GLAP_SERVICE_CONTROL_URL="${GLAP_SERVICE_CONTROL_URL:-http://127.0.0.1:${GLAP_SERVICE_PORT}}"
export GLAP_SERVICE_QUERY_URL="${GLAP_SERVICE_QUERY_URL:-http://host.docker.internal:${GLAP_SERVICE_PORT}/glap/query}"
export GLAP_SERVICE_SCRIPT="${GLAP_SERVICE_SCRIPT:-${GLAP_BENCHMARK_ROOT}/service.py}"
export GLAP_SERVICE_RUNTIME_DIR="${GLAP_SERVICE_RUNTIME_DIR:-${REPO_ROOT}/tmp/glap_bi}"
export GLAP_SERVICE_PID_FILE="${GLAP_SERVICE_PID_FILE:-${GLAP_SERVICE_RUNTIME_DIR}/benchmark_service.pid}"
export GLAP_SERVICE_LOG="${GLAP_SERVICE_LOG:-${GLAP_SERVICE_RUNTIME_DIR}/benchmark_service.log}"

if [[ "$(uname -m)" == "arm64" ]]; then
    export NEO4J_DOCKER_PLATFORM_FLAG="--platform linux/arm64"
else
    export NEO4J_DOCKER_PLATFORM_FLAG=""
fi

popd > /dev/null
