#!/usr/bin/env bash

set -eu
set -o pipefail

SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TENGRAPH_ROOT="$(cd "${SCRIPT_ROOT}/.." && pwd)"
REPO_ROOT="$(cd "${TENGRAPH_ROOT}/.." && pwd)"
SF="${SF:-10}"
DATA_DIR="${REPO_ROOT}/glap_bi/dataset/ldbc/bi${SF}/composite-projected-fk"
QUERY_VARIANTS="${TENGRAPH_QUERY_VARIANTS:-1,2a,2b,3,4,5,6,7,8a,8b,9,11,12,13,14a,14b,16a,16b,17,18}"
MODES="${TENGRAPH_MODES:-cpu,gpu}"

if [ ! -d "${DATA_DIR}/initial_snapshot" ]; then
    echo "Missing SF${SF} initial snapshot: ${DATA_DIR}" >&2
    exit 1
fi

export LDBC_PARAMETERS_ROOT="${REPO_ROOT}/glap_bi/dataset/ldbc/parameters"
export TENGRAPH_SERVICE_CONTROL_URL="${TENGRAPH_SERVICE_CONTROL_URL:-http://127.0.0.1:8081}"
export TENGRAPH_SERVICE_QUERY_URL="${TENGRAPH_SERVICE_QUERY_URL:-http://host.docker.internal:8081/tengraph/query}"

cd "${TENGRAPH_ROOT}"
bash "${SCRIPT_ROOT}/require-running.sh"

python3 benchmark/benchmark.py \
    --experiment benchmark \
    --queries \
    --backend tengraph \
    --tengraph-modes "${MODES}" \
    --query-variants "${QUERY_VARIANTS}" \
    --scale_factor "${SF}" \
    --data_dir "${DATA_DIR}" \
    "$@"
