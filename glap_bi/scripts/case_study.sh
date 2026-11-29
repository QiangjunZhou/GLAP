#!/bin/bash

# Usage:
#   bash scripts/case_study.sh cpu_parallel [options] [benchmark.py args...]
#   bash scripts/case_study.sh cpu_scaling [options] [benchmark.py args...]

set -eu
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

TEST_DIR="$ROOT_DIR/test"
RESULT_DIR="$ROOT_DIR/results/benchmark/case_study"
PHASE="${GLAP_CASE_STUDY_PHASE:-benchmark}"
MEMORY_SCALE_FACTORS="${GLAP_CASE_STUDY_MEMORY_SCALE_FACTORS:-${GLAP_SCALE_FACTORS:-10,30,100}}"
MEMORY_QUERY_VARIANTS="${GLAP_CASE_STUDY_MEMORY_QUERY_VARIANTS:-${BENCHMARK_QUERY_VARIANTS:-11,18}}"
MEMORY_MODE="${GLAP_CASE_STUDY_MEMORY_MODE:-gpu}"
MEMORY_TIMEOUT="${GLAP_CASE_STUDY_MEMORY_TIMEOUT:-7200}"
MEMORY_RUNS="${GLAP_CASE_STUDY_MEMORY_RUNS:-30}"
MEMORY_CAPTURE_SCOPE="${GLAP_CASE_STUDY_MEMORY_CAPTURE_SCOPE:-whole}"
MEMORY_OUTPUT_ROOT="${GLAP_CASE_STUDY_MEMORY_OUTPUT_ROOT:-}"
MEMORY_SMOKE=false

CASE_STUDY="${1:-cpu_parallel}"
if [[ "$CASE_STUDY" == "cpu_parallel" || "$CASE_STUDY" == "cpu_scaling" || "$CASE_STUDY" == "all" ]]; then
  shift || true
else
  echo "Invalid case study: $CASE_STUDY (expected: cpu_parallel|cpu_scaling|all)" >&2
  exit 1
fi

BENCHMARK_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --phase)
      PHASE="$2"
      shift 2
      ;;
    --memory-scale-factors)
      MEMORY_SCALE_FACTORS="$2"
      shift 2
      ;;
    --memory-query-variants)
      MEMORY_QUERY_VARIANTS="$2"
      shift 2
      ;;
    --memory-mode)
      MEMORY_MODE="$2"
      shift 2
      ;;
    --memory-timeout)
      MEMORY_TIMEOUT="$2"
      shift 2
      ;;
    --memory-runs)
      MEMORY_RUNS="$2"
      shift 2
      ;;
    --memory-capture-scope)
      MEMORY_CAPTURE_SCOPE="$2"
      shift 2
      ;;
    --memory-output-root)
      MEMORY_OUTPUT_ROOT="$2"
      shift 2
      ;;
    --memory-smoke)
      MEMORY_SMOKE=true
      shift
      ;;
    --scale-factors)
      MEMORY_SCALE_FACTORS="$2"
      BENCHMARK_ARGS+=("$1" "$2")
      shift 2
      ;;
    --query-variants)
      MEMORY_QUERY_VARIANTS="$2"
      BENCHMARK_ARGS+=("$1" "$2")
      shift 2
      ;;
    --glap-mode)
      MEMORY_MODE="$2"
      BENCHMARK_ARGS+=("$1" "$2")
      shift 2
      ;;
    --test)
      MEMORY_SMOKE=true
      BENCHMARK_ARGS+=("$1")
      shift
      ;;
    *)
      BENCHMARK_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ "$PHASE" != "benchmark" && "$PHASE" != "memory" && "$PHASE" != "all" ]]; then
  echo "Invalid phase: $PHASE (expected benchmark|memory|all)" >&2
  exit 1
fi

LOG="$RESULT_DIR/${CASE_STUDY}.log"
MEMORY_LOG="$TEST_DIR/case-study-${CASE_STUDY}-memory.log"
if [ -z "$MEMORY_OUTPUT_ROOT" ]; then
  MEMORY_OUTPUT_ROOT="$RESULT_DIR/$CASE_STUDY"
fi
mkdir -p "$TEST_DIR" "$RESULT_DIR"

. "$ROOT_DIR/benchmark/scripts/vars.sh"
: "${NEO4J_CSV_DIR:?Set LDBC_ROOT/SF or NEO4J_CSV_DIR before running case_study.sh}"

service_is_running() {
  command -v curl >/dev/null 2>&1 && curl -fsS "${GLAP_SERVICE_CONTROL_URL}/health" >/dev/null 2>&1
}

run_benchmark() {
  bash "$ROOT_DIR/benchmark/scripts/require-running.sh"
  echo "Running benchmark case study: $CASE_STUDY ..."
  python3 "$ROOT_DIR/benchmark/benchmark.py" \
    --experiment case_study \
    --case-study "$CASE_STUDY" \
    --backend glap \
    --queries \
    --scale_factor "${SF:-10}" \
    --data_dir "$NEO4J_CSV_DIR" \
    "${BENCHMARK_ARGS[@]}" > "$LOG"
}

run_memory() {
  if service_is_running; then
    echo "Stopping benchmark stack before case study memory profiling ..."
    bash "$ROOT_DIR/benchmark/scripts/stop-all.sh"
  fi

  MEMORY_ARGS=()
  if [[ "$MEMORY_SMOKE" == true ]]; then
    MEMORY_ARGS+=(--smoke)
  fi

  echo "Profiling case study memory reports ..."
  python3 "$ROOT_DIR/benchmark/profile_memory.py" \
    --output-root "$MEMORY_OUTPUT_ROOT" \
    --scale-factors "$MEMORY_SCALE_FACTORS" \
    --query-variants "$MEMORY_QUERY_VARIANTS" \
    --mode "$MEMORY_MODE" \
    --runs "$MEMORY_RUNS" \
    --capture-scope "$MEMORY_CAPTURE_SCOPE" \
    --timeout "$MEMORY_TIMEOUT" \
    "${MEMORY_ARGS[@]}" > "$MEMORY_LOG"
}

case "$PHASE" in
  benchmark)
    run_benchmark
    ;;
  memory)
    run_memory
    ;;
  all)
    run_benchmark
    run_memory
    ;;
esac

echo "Case study outputs saved to $RESULT_DIR"
