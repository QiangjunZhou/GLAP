#!/bin/bash

# Usage: nohup bash scripts/benchmark.sh > test/benchmark.nohup.log 2>&1 &

set -eu
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

TEST_DIR="$ROOT_DIR/test"
RESULT_DIR="$ROOT_DIR/results/benchmark/benchmark"

LOG="$TEST_DIR/benchmark.log"
mkdir -p "$TEST_DIR" "$RESULT_DIR"

. "$ROOT_DIR/benchmark/scripts/vars.sh"
: "${NEO4J_CSV_DIR:?Set LDBC_ROOT/SF or NEO4J_CSV_DIR before running benchmark.sh}"
GLAP_PYTHON="${GLAP_PYTHON:-python3}"

bash "$ROOT_DIR/benchmark/scripts/require-running.sh"
echo "Running benchmark ..."
"$GLAP_PYTHON" "$ROOT_DIR/benchmark/benchmark.py" \
  --experiment benchmark \
  --backend glap \
  --queries \
  --scale_factor "${SF:-10}" \
  --data_dir "$NEO4J_CSV_DIR" \
  "$@" > "$LOG"

echo "Benchmark results saved to $RESULT_DIR"
