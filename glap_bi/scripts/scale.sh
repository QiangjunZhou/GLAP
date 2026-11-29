#!/bin/bash

# Usage:
#   bash scripts/scale.sh --phase latency
#   bash scripts/scale.sh --phase memory

set -eu
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

PHASE="latency"
SCALE_FACTORS="${GLAP_SCALE_FACTORS:-1,3,10,30,100}"
QUERY_VARIANTS="${GLAP_SCALE_QUERY_VARIANTS:-10a,10b,17,19a,19b}"
BENCHMARK_OUTPUT_ROOT="${GLAP_BENCHMARK_OUTPUT_ROOT:-$ROOT_DIR/results/benchmark}"
OUTPUT_ROOT="${GLAP_SCALE_OUTPUT_ROOT:-$BENCHMARK_OUTPUT_ROOT/scale}"
GLAP_MODE="auto"
GLAP_REQUEST_TIMEOUT="${GLAP_REQUEST_TIMEOUT:-7200}"
SMOKE=false
EXTRA_ARGS=()

usage() {
  cat <<USAGE
Usage: bash scripts/scale.sh [options]

Options:
  --phase latency|memory|all       Run latency, memory, or both phases.
  --scale-factors LIST            Comma-separated scale factors.
  --query-variants LIST           Comma-separated BI query variants.
  --output-root DIR               Scale result root.
  --glap-mode MODE                GLAP mode for latency and memory profiling.
  --glap-request-timeout SEC      GLAP control timeout in seconds; APOC read timeout defaults to this value * 1000.
  --smoke                         Run a one-query/one-SF smoke test.
  -h, --help                      Show this help.
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --phase)
      PHASE="$2"
      shift 2
      ;;
    --scale-factors)
      SCALE_FACTORS="$2"
      shift 2
      ;;
    --query-variants)
      QUERY_VARIANTS="$2"
      shift 2
      ;;
    --output-root)
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --glap-mode)
      GLAP_MODE="$2"
      shift 2
      ;;
    --glap-request-timeout)
      GLAP_REQUEST_TIMEOUT="$2"
      shift 2
      ;;
    --smoke)
      SMOKE=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ "$PHASE" != "latency" && "$PHASE" != "memory" && "$PHASE" != "all" ]]; then
  echo "Invalid phase: $PHASE (expected latency|memory|all)" >&2
  exit 1
fi

GLAP_MODE="$(printf '%s' "$GLAP_MODE" | tr '[:upper:]' '[:lower:]')"

. "$ROOT_DIR/benchmark/scripts/vars.sh"

FIRST_SF="${SCALE_FACTORS%%,*}"
DATA_DIR="${NEO4J_CSV_DIR:-$ROOT_DIR/dataset/ldbc/bi${FIRST_SF}/composite-projected-fk}"
mkdir -p "$OUTPUT_ROOT" "$ROOT_DIR/test"

run_latency() {
  bash "$ROOT_DIR/benchmark/scripts/require-running.sh"
  echo "Running scale latency benchmark ..."
  LATENCY_ARGS=()
  if [[ "$SMOKE" == true ]]; then
    LATENCY_ARGS+=(--test)
  fi
  python3 "$ROOT_DIR/benchmark/benchmark.py" \
    --experiment benchmark \
    --backend glap \
    --queries \
    --scale_factor "$FIRST_SF" \
    --scale-factors "$SCALE_FACTORS" \
    --data_dir "$DATA_DIR" \
    --query-variants "$QUERY_VARIANTS" \
    --glap-mode "$GLAP_MODE" \
    --glap-request-timeout "$GLAP_REQUEST_TIMEOUT" \
    --output-root "$OUTPUT_ROOT" \
    "${LATENCY_ARGS[@]}" \
    "${EXTRA_ARGS[@]}" > "$ROOT_DIR/test/scale-latency.log"

  python3 "$ROOT_DIR/analysis/scale_summary.py" \
    --output-root "$OUTPUT_ROOT" \
    --scale-factors "$SCALE_FACTORS" \
    --query-variants "$QUERY_VARIANTS" \
    --mode "$GLAP_MODE"
}

service_is_running() {
  command -v curl >/dev/null 2>&1 && curl -fsS "${GLAP_SERVICE_CONTROL_URL}/health" >/dev/null 2>&1
}

run_memory() {
  if service_is_running; then
    echo "GLAP HTTP service is running at ${GLAP_SERVICE_CONTROL_URL}." >&2
    echo "Stop it before memory profiling: bash benchmark/scripts/stop-all.sh" >&2
    exit 1
  fi

  MEMORY_ARGS=()
  if [[ "$SMOKE" == true ]]; then
    MEMORY_ARGS+=(--smoke)
  fi
  python3 "$ROOT_DIR/benchmark/profile_memory.py" \
    --output-root "$OUTPUT_ROOT" \
    --scale-factors "$SCALE_FACTORS" \
    --query-variants "$QUERY_VARIANTS" \
    --mode "$GLAP_MODE" \
    "${MEMORY_ARGS[@]}" \
    "${EXTRA_ARGS[@]}" > "$ROOT_DIR/test/scale-memory.log"
}

case "$PHASE" in
  latency)
    run_latency
    ;;
  memory)
    run_memory
    ;;
  all)
    run_latency
    echo "Stopping benchmark stack before memory profiling ..."
    bash "$ROOT_DIR/benchmark/scripts/stop-all.sh"
    run_memory
    ;;
esac

echo "Scale outputs saved to $OUTPUT_ROOT"
