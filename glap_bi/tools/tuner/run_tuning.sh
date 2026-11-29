#!/bin/bash
# Script to run the GLAP parallel tuning with default or custom parameters
# Default usage: nohup bash run_tuning.sh > parallel_tuning.log 2>&1 &

set -eu
set -o pipefail

# Default values from TuningConfig
OUTPUT_DIR="./test"
MIN_THREADS=1
MAX_THREADS=16  # Will be adjusted automatically if it exceeds system threads
MIN_SIZE=1000
MAX_SIZE=100000
SIZE_STEP=10
MIN_THRESHOLD=100
MAX_THRESHOLD=1000000
THRESHOLD_STEP=10
# Default operations to test
OPERATIONS="ProjectionWithIndex Filter GroupBy GroupByCustomHash AggregateCount AggregateVector AggregateExplicit TopK TraversalEdges"
# OPERATIONS="ProjectionWithIndex Filter GroupBy AggregateCount TopK TraversalEdges"
# OPERATIONS="Filter"
REPETITIONS=3
VALIDATE=true
TIMEOUT=10000.0
GPU_TUNING=false
GPU_ID=0

# Function to display usage information
usage() {
    echo "Usage: $0 [options]"
    echo "Options:"
    echo "  -h, --help                   Show this help message"
    echo "  -o, --output-dir DIR         Output directory (default: $OUTPUT_DIR)"
    echo "  -t, --min-threads NUM        Minimum number of threads to test (default: $MIN_THREADS)"
    echo "  -T, --max-threads NUM        Maximum number of threads to test (default: $MAX_THREADS)"
    echo "  -s, --min-size NUM           Minimum input size to test (default: $MIN_SIZE)"
    echo "  -S, --max-size NUM           Maximum input size to test (default: $MAX_SIZE)"
    echo "  -x, --size-step NUM          Multiplier between input sizes (default: $SIZE_STEP)"
    echo "  -l, --min-threshold NUM      Minimum threshold to test (default: $MIN_THRESHOLD)"
    echo "  -L, --max-threshold NUM      Maximum threshold to test (default: $MAX_THRESHOLD)"
    echo "  -X, --threshold-step NUM     Multiplier between thresholds (default: $THRESHOLD_STEP)"
    echo "  -p, --operations OPS         Operations to test, space separated (default: $OPERATIONS)"
    echo "  -r, --repetitions NUM        Number of repetitions for each test (default: $REPETITIONS)"
    echo "  -v, --validate BOOL          Validate results against sequential execution (default: $VALIDATE)"
    echo "  -m, --timeout MS             Maximum execution time in ms for a test (default: $TIMEOUT)"
    echo "  -g, --gpu-tuning BOOL        Enable GPU threshold tuning (default: $GPU_TUNING)"
    echo "  -G, --gpu-id NUM             GPU device ID for tuning (default: $GPU_ID)"
    echo
    echo "Example:"
    echo "  $0 -t 4 -T 8 -s 5000 -S 100000 -l 100 -L 10000 -X 10 -p \"ProjectionWithIndex\""
    exit 1
}

# Parse command-line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -h|--help)
            usage
            ;;
        -o|--output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        -t|--min-threads)
            MIN_THREADS="$2"
            shift 2
            ;;
        -T|--max-threads)
            MAX_THREADS="$2"
            shift 2
            ;;
        -s|--min-size)
            MIN_SIZE="$2"
            shift 2
            ;;
        -S|--max-size)
            MAX_SIZE="$2"
            shift 2
            ;;
        -x|--size-step)
            SIZE_STEP="$2"
            shift 2
            ;;
        -l|--min-threshold)
            MIN_THRESHOLD="$2"
            shift 2
            ;;
        -L|--max-threshold)
            MAX_THRESHOLD="$2"
            shift 2
            ;;
        -X|--threshold-step)
            THRESHOLD_STEP="$2"
            shift 2
            ;;
        -p|--operations)
            OPERATIONS="$2"
            shift 2
            ;;
        -r|--repetitions)
            REPETITIONS="$2"
            shift 2
            ;;
        -v|--validate)
            VALIDATE="$2"
            shift 2
            ;;
        -m|--timeout)
            TIMEOUT="$2"
            shift 2
            ;;
        -g|--gpu-tuning)
            GPU_TUNING="$2"
            shift 2
            ;;
        -G|--gpu-id)
            GPU_ID="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            usage
            ;;
    esac
done

# Navigate to the tuner directory
cd "$(dirname "$0")"

# Backup the output directory if it exists and create a new one
if [ -d "$OUTPUT_DIR" ]; then
    echo "Output directory already exists. Backing up..."
    TIMESTAMP=$(date +%Y%m%d_%H%M)
    mv "$OUTPUT_DIR" "$OUTPUT_DIR.$TIMESTAMP"
fi
mkdir -p "$OUTPUT_DIR"

# Compile the tuner
echo "Compiling the parallel tuner..."
make clean
make || { echo "Compilation failed"; exit 1; }

# Format the operations parameter for command line
OPS_PARAM=""
for op in $OPERATIONS; do
    OPS_PARAM="$OPS_PARAM $op"
done

# Run the tuner with the specified parameters
echo "Running parallel tuning with the following configuration:"
echo "  Output directory: $OUTPUT_DIR"
echo "  Thread range: $MIN_THREADS - $MAX_THREADS"
echo "  Input size range: $MIN_SIZE - $MAX_SIZE (step factor: $SIZE_STEP)"
echo "  Threshold range: $MIN_THRESHOLD - $MAX_THRESHOLD (step factor: $THRESHOLD_STEP)"
echo "  Operations: $OPERATIONS"
echo "  Repetitions: $REPETITIONS"
echo "  Validate results: $VALIDATE"
echo "  Timeout: $TIMEOUT ms"
echo "  GPU threshold tuning: $GPU_TUNING"
echo "  GPU device ID: $GPU_ID"
echo

# Build the command
CMD="./test/parallel_tuner"
CMD="$CMD -o \"$OUTPUT_DIR\""
CMD="$CMD -t $MIN_THREADS"
CMD="$CMD -T $MAX_THREADS"
CMD="$CMD -s $MIN_SIZE"
CMD="$CMD -S $MAX_SIZE"
CMD="$CMD -x $SIZE_STEP"
CMD="$CMD --min-threshold $MIN_THRESHOLD"
CMD="$CMD --max-threshold $MAX_THRESHOLD"
CMD="$CMD --threshold-step $THRESHOLD_STEP"
CMD="$CMD -r $REPETITIONS"
CMD="$CMD -v $VALIDATE"
CMD="$CMD -m $TIMEOUT"
CMD="$CMD --gpu-tuning $GPU_TUNING"
CMD="$CMD --gpu-id $GPU_ID"

# Add operations if specified
if [ ! -z "$OPS_PARAM" ]; then
    CMD="$CMD -p $OPS_PARAM"
fi

# Execute the command
echo "Executing: $CMD"
eval $CMD

# Check exit status
if [ $? -eq 0 ]; then
    echo "Tuning completed successfully."
    echo "Results are available in: $OUTPUT_DIR/optimal_configs.csv"
else
    echo "Tuning failed with exit code $?."
fi 