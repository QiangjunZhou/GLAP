#!/usr/bin/env bash

# Run the SF10 traversal-threshold sensitivity experiment.

set -eu
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
RESULT_ROOT="${GLAP_REVISION_RESULT_ROOT:-$ROOT_DIR/results/glap-vldb27/revision}"

. "$ROOT_DIR/benchmark/scripts/vars.sh"
: "${NEO4J_CSV_DIR:?Set LDBC_ROOT/SF or NEO4J_CSV_DIR before running scheduler_sensitivity.sh}"
GLAP_PYTHON="${GLAP_PYTHON:-python3}"

bash "$ROOT_DIR/benchmark/scripts/require-running.sh"

"$GLAP_PYTHON" "$ROOT_DIR/benchmark/benchmark.py" \
  --experiment scheduler_sensitivity \
  --backend glap \
  --queries \
  --scale_factor "${SF:-10}" \
  --data_dir "$NEO4J_CSV_DIR" \
  --glap-mode auto \
  --output-root "$RESULT_ROOT" \
  "$@"

"$GLAP_PYTHON" "$ROOT_DIR/analysis/scheduler_sensitivity.py" \
  --root "$RESULT_ROOT/scheduler_sensitivity" \
  --output-dir "$RESULT_ROOT/scheduler_sensitivity"
