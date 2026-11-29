#!/bin/bash

# Usage: nohup bash scripts/query.sh > test/query.nohup.log 2>&1 &

# Enable strict error handling
set -eu
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

# Output directory for binaries and logs
TEST_DIR="$ROOT_DIR/test"

# ==== Configuration ====

QUERY_VARIANT="1"         # Query variant (used as first positional argument)
SF=10                     # Scale factor (used as second positional argument)
MODE="auto"               # Options: cpu | gpu | both | auto (all: test)
NUM_PARAMS=30             # Number of parameters for the query

# CPU options
ENABLE_CPU_PARALLEL=true  # Use --cpu-parallel
DYNAMIC_THREADS=false      # Use --dynamic-threads
NUM_THREADS=16            # Number of threads if parallel enabled

ENABLE_RANGE_VIEW=true        # Set to true to enable --range-view

# Parallel Processing Thresholds
# 0 means no parallel processing is used
THRESHOLD_PROJECTION=0     # For projection operations
THRESHOLD_FILTER=0         # For filter operations
THRESHOLD_GROUPBY=1000     # For group-by operations
THRESHOLD_AGGREGATE=500    # For aggregate operations
THRESHOLD_TOPK=0           # For sorting/top-k operations
THRESHOLD_TRAVERSAL=1000   # For graph traversal operations
PARALLEL_CHUNK_SIZE=64     # Default chunk size for scheduling

# GPU options
ENABLE_GPU_STREAMS=true       # Use --gpu-streams
NUM_STREAMS=4                 # Number of CUDA streams for GPU pipeline
ENABLE_POOL_OPT=true          # Set to true to enable --pool-opt

# ========================

# Construct mode flags (--cpu / --gpu / --no-cpu / --no-gpu / --auto)
MODE_FLAG=""
case "$MODE" in
  cpu)
    MODE_FLAG="--cpu --no-gpu"
    ;;
  gpu)
    MODE_FLAG="--no-cpu --gpu"
    ;;
  both)
    MODE_FLAG="--cpu --gpu"
    ;;
  auto)
    MODE_FLAG="--no-cpu --no-gpu --auto"
    ;;
  all)
    MODE_FLAG="--cpu --gpu --auto"
    ;;
  *)
    echo "Invalid MODE: $MODE (expected: cpu|gpu|both|auto)"
    exit 1
    ;;
esac

MODE_ARGS=(--glap-mode "$MODE")
if [[ "$MODE" == "both" ]]; then
  MODE_ARGS=(--glap-modes cpu,gpu)
elif [[ "$MODE" == "all" ]]; then
  MODE_ARGS=(--glap-modes cpu,auto,gpu)
fi

# Optional flags based on configuration
OPTIONAL_FLAGS=""

# CPU parallel options
if [[ "$ENABLE_CPU_PARALLEL" == true ]]; then
  OPTIONAL_FLAGS+=" --cpu-parallel"
  if [[ "$DYNAMIC_THREADS" == true ]]; then
    OPTIONAL_FLAGS+=" --dynamic-threads"
  else
    OPTIONAL_FLAGS+=" --threads $NUM_THREADS"
  fi
fi

# Add range-view flag if enabled
if [[ "$ENABLE_RANGE_VIEW" == true ]]; then
  OPTIONAL_FLAGS+=" --range-view"
fi

# Parallel Processing Thresholds
OPTIONAL_FLAGS+=" --projection-threshold $THRESHOLD_PROJECTION"
OPTIONAL_FLAGS+=" --filter-threshold $THRESHOLD_FILTER"
OPTIONAL_FLAGS+=" --groupby-threshold $THRESHOLD_GROUPBY"
OPTIONAL_FLAGS+=" --aggregate-threshold $THRESHOLD_AGGREGATE"
OPTIONAL_FLAGS+=" --topk-threshold $THRESHOLD_TOPK"
OPTIONAL_FLAGS+=" --traversal-threshold $THRESHOLD_TRAVERSAL"
OPTIONAL_FLAGS+=" --chunk-size $PARALLEL_CHUNK_SIZE"

# GPU options
OPTIONAL_FLAGS+=" --gpu-streams $ENABLE_GPU_STREAMS"
if [[ "$ENABLE_GPU_STREAMS" == true ]]; then
  OPTIONAL_FLAGS+=" --num-streams $NUM_STREAMS"
fi
OPTIONAL_FLAGS+=" --pool-opt $ENABLE_POOL_OPT"

LOG="$TEST_DIR/bi$QUERY_VARIANT/sf$SF-$MODE.log"
mkdir -p "$(dirname "$LOG")"

. "$ROOT_DIR/benchmark/scripts/vars.sh"
: "${NEO4J_CSV_DIR:?Set LDBC_ROOT/SF or NEO4J_CSV_DIR before running query.sh}"

bash "$ROOT_DIR/benchmark/scripts/require-running.sh"

# Run the test
echo "Running query $QUERY_VARIANT with scale factor $SF on $MODE mode..."
python3 "$ROOT_DIR/benchmark/benchmark.py" \
  --experiment query \
  --backend glap \
  --queries \
  --scale_factor "$SF" \
  --data_dir "$NEO4J_CSV_DIR" \
  --query-variant "$QUERY_VARIANT" \
  "${MODE_ARGS[@]}" \
  --glap-config-json "{
    \"cpu_parallel\": $ENABLE_CPU_PARALLEL,
    \"dynamic_threads\": $DYNAMIC_THREADS,
    \"num_threads\": $NUM_THREADS,
    \"range_view\": $ENABLE_RANGE_VIEW,
    \"threshold_projection\": $THRESHOLD_PROJECTION,
    \"threshold_filter\": $THRESHOLD_FILTER,
    \"threshold_groupby\": $THRESHOLD_GROUPBY,
    \"threshold_aggregate\": $THRESHOLD_AGGREGATE,
    \"threshold_topk\": $THRESHOLD_TOPK,
    \"threshold_traversal\": $THRESHOLD_TRAVERSAL,
    \"chunk_size\": $PARALLEL_CHUNK_SIZE,
    \"gpu_streams\": $ENABLE_GPU_STREAMS,
    \"num_streams\": $NUM_STREAMS,
    \"pool_optimization\": $ENABLE_POOL_OPT
  }" > "$LOG"

echo "Test finished. Results saved to: $TEST_DIR (log: $LOG)"
