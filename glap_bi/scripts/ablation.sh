#!/bin/bash

# Usage: nohup bash scripts/ablation.sh > results/benchmark/ablation.nohup.log 2>&1 &

set -eu
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

TEST_DIR="$ROOT_DIR/test"
RESULT_DIR="$ROOT_DIR/results/benchmark"

LOG="$RESULT_DIR/ablation.log"
mkdir -p "$TEST_DIR" "$RESULT_DIR"

. "$ROOT_DIR/benchmark/scripts/vars.sh"
: "${NEO4J_CSV_DIR:?Set LDBC_ROOT/SF or NEO4J_CSV_DIR before running ablation.sh}"

bash "$ROOT_DIR/benchmark/scripts/require-running.sh"
echo "Running benchmark ablation ..."
python3 "$ROOT_DIR/benchmark/benchmark.py" \
  --experiment range_compressor \
  --backend glap \
  --queries \
  --scale_factor "${SF:-10}" \
  --data_dir "$NEO4J_CSV_DIR" \
  "$@" > "$LOG"

echo "Ablation outputs saved to $RESULT_DIR"
