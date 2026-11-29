#!/usr/bin/env bash

set -eu
set -o pipefail

cd "$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd ..

. scripts/vars.sh
: "${NEO4J_CSV_DIR:?Set LDBC_ROOT/SF or NEO4J_CSV_DIR before running queries.sh}"

bash scripts/require-running.sh

export GLAP_BENCHMARK_OUTPUT_ROOT=${GLAP_BENCHMARK_OUTPUT_ROOT:-../results/benchmark}

python3 benchmark.py \
    --experiment benchmark \
    --queries \
    --scale_factor "${SF}" \
    --data_dir "${NEO4J_CSV_DIR}" \
    --output-root "${GLAP_BENCHMARK_OUTPUT_ROOT}" \
    "$@"
