#!/bin/bash

# Run cold-cache range ingestion from glap_bi
# Defaults: SF10/SF30/SF100, 3 trials of the instrumented construction path per scale
# Results are written to results/
# nohup requires NOPASSWD sudo for tee /proc/sys/vm/drop_caches.

set -eu
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$ROOT_DIR/.." && pwd)"
INGESTION_TMP_ROOT="${GLAP_INGESTION_TMP_ROOT:-$REPO_ROOT/tmp}"

SCALE_FACTORS="10,30,100"
TRIALS=3
OUTPUT_DIR="$ROOT_DIR/results"
DATASET_CONFIG="$ROOT_DIR/dataset/config/range_ingestion_datasets.csv"
BUILD=true
FORCE=false
RESUME=false

usage() {
  cat <<USAGE
Usage: bash scripts/range_ingestion.sh [options]

Options:
  --scale-factors LIST   Comma-separated scale factors (default: 10,30,100).
  --trials N             Construction trials per scale factor (default: 3).
  --output-dir DIR       Result directory.
  --dataset-config FILE  Per-SF skip-first-line configuration.
  --no-build             Reuse test/ingestion_benchmark.
  --force                Archive and replace existing result CSV files.
  --resume               Keep successful rows and retry missing or failed runs.
  -h, --help             Show this help.
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --scale-factors)
      SCALE_FACTORS="$2"
      shift 2
      ;;
    --trials)
      TRIALS="$2"
      shift 2
      ;;
    --output-dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --dataset-config)
      DATASET_CONFIG="$2"
      shift 2
      ;;
    --no-build)
      BUILD=false
      shift
      ;;
    --force)
      FORCE=true
      shift
      ;;
    --resume)
      RESUME=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$TRIALS" in
  ''|*[!0-9]*)
    echo "--trials must be a positive integer" >&2
    exit 2
    ;;
esac
if [[ "$TRIALS" -lt 1 ]]; then
  echo "--trials must be a positive integer" >&2
  exit 2
fi

if [[ ! -f "$DATASET_CONFIG" ]]; then
  echo "Missing dataset configuration: $DATASET_CONFIG" >&2
  exit 1
fi
if [[ "$(head -n 1 "$DATASET_CONFIG" | tr -d '\r')" != "sf,skip_first_line" ]]; then
  echo "Dataset configuration must start with: sf,skip_first_line" >&2
  exit 1
fi

declare -A SKIP_FIRST_LINE_BY_SF=()
config_line=1
while IFS=',' read -r config_sf skip_first_line extra; do
  config_line=$((config_line + 1))
  config_sf="${config_sf//$'\r'/}"
  skip_first_line="${skip_first_line//$'\r'/}"
  if [[ -z "$config_sf" && -z "$skip_first_line" ]]; then
    continue
  fi
  if [[ -n "$extra" || ( "$skip_first_line" != "true" && "$skip_first_line" != "false" ) ]]; then
    echo "Invalid dataset configuration at line $config_line" >&2
    exit 1
  fi
  if [[ -n "${SKIP_FIRST_LINE_BY_SF[$config_sf]+configured}" ]]; then
    echo "Duplicate dataset configuration for SF${config_sf}" >&2
    exit 1
  fi
  SKIP_FIRST_LINE_BY_SF[$config_sf]="$skip_first_line"
done < <(tail -n +2 "$DATASET_CONFIG")

IFS=',' read -r -a SF_VALUES <<< "$SCALE_FACTORS"
if [[ ${#SF_VALUES[@]} -eq 0 ]]; then
  echo "No scale factors selected" >&2
  exit 2
fi
for sf in "${SF_VALUES[@]}"; do
  if [[ -z "$sf" || ! -d "$ROOT_DIR/dataset/ldbc/bi${sf}/composite-projected-fk/initial_snapshot" ]]; then
    echo "Missing initial snapshot for SF${sf}" >&2
    exit 1
  fi
  if [[ -z "${SKIP_FIRST_LINE_BY_SF[$sf]+configured}" ]]; then
    echo "Missing skip_first_line configuration for SF${sf}" >&2
    exit 1
  fi
done

RUNNER="$ROOT_DIR/test/ingestion_benchmark"
RAW_CSV="$OUTPUT_DIR/range_index_ingestion_raw.csv"
SUMMARY_CSV="$OUTPUT_DIR/range_index_ingestion.csv"
FAILED_CSV="$OUTPUT_DIR/range_index_ingestion_failed.csv"

if [[ "$FORCE" == true && "$RESUME" == true ]]; then
  echo "--force and --resume cannot be used together" >&2
  exit 2
fi

TEE_BIN="$(command -v tee || true)"
if [[ -z "$TEE_BIN" ]]; then
  echo "Cold-cache runs require tee to clear /proc/sys/vm/drop_caches." >&2
  exit 1
fi

if [[ -w /proc/sys/vm/drop_caches ]]; then
  CACHE_DROP_COMMAND=("$TEE_BIN" /proc/sys/vm/drop_caches)
else
  if ! command -v sudo >/dev/null 2>&1; then
    echo "Cold-cache runs require direct write access or NOPASSWD sudo for: $TEE_BIN /proc/sys/vm/drop_caches" >&2
    exit 1
  fi
  # Ignore cached credentials and open the exact target without writing to it
  if ! sudo -k -n "$TEE_BIN" /proc/sys/vm/drop_caches </dev/null >/dev/null 2>&1; then
    echo "Cold-cache runs require NOPASSWD sudo for: $TEE_BIN /proc/sys/vm/drop_caches" >&2
    echo "No result files were changed." >&2
    exit 1
  fi
  CACHE_DROP_COMMAND=(sudo -n "$TEE_BIN" /proc/sys/vm/drop_caches)
fi

if [[ "$FORCE" == true ]]; then
  ARCHIVE_DIR="$OUTPUT_DIR/archive/range-ingestion-$(date +%Y%m%d-%H%M%S)"
  archived=false
  for result_file in "$RAW_CSV" "$SUMMARY_CSV" "$FAILED_CSV"; do
    if [[ -e "$result_file" ]]; then
      mkdir -p "$ARCHIVE_DIR"
      mv "$result_file" "$ARCHIVE_DIR/"
      archived=true
    fi
  done
  if [[ "$archived" == true ]]; then
    echo "Archived existing ingestion results: $ARCHIVE_DIR"
  fi
elif [[ "$RESUME" == true ]]; then
  if [[ ! -f "$RAW_CSV" ]]; then
    echo "Cannot resume because the raw CSV does not exist: $RAW_CSV" >&2
    exit 1
  fi
elif [[ -e "$RAW_CSV" || -e "$SUMMARY_CSV" ]]; then
  echo "Result CSV already exists; use --force to replace it: $OUTPUT_DIR" >&2
  exit 1
fi

if pgrep -f "$ROOT_DIR/test/benchmark_server" >/dev/null 2>&1; then
  echo "GLAP benchmark_server is running. Stop it before the ingestion experiment." >&2
  exit 1
fi

if [[ "$BUILD" == true ]]; then
  make -C "$ROOT_DIR" ingestion
fi
if [[ ! -x "$RUNNER" ]]; then
  echo "Missing ingestion runner: $RUNNER" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR" "$INGESTION_TMP_ROOT"
LOG_DIR="$INGESTION_TMP_ROOT/range-ingestion-logs-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$LOG_DIR"

if [[ "$RESUME" == true ]]; then
  CLEAN_RAW="$(mktemp "$INGESTION_TMP_ROOT/range-ingestion-success.XXXXXX")"
  FAILED_ROWS="$(mktemp "$INGESTION_TMP_ROOT/range-ingestion-failed.XXXXXX")"
  awk -F',' 'NR == 1 || $11 == "success"' "$RAW_CSV" > "$CLEAN_RAW"
  awk -F',' 'NR == 1 || $11 != "success"' "$RAW_CSV" > "$FAILED_ROWS"
  if [[ "$(wc -l < "$FAILED_ROWS")" -gt 1 ]]; then
    if [[ -s "$FAILED_CSV" ]]; then
      tail -n +2 "$FAILED_ROWS" >> "$FAILED_CSV"
    else
      cp "$FAILED_ROWS" "$FAILED_CSV"
    fi
  fi
  mv "$CLEAN_RAW" "$RAW_CSV"
  rm -f "$FAILED_ROWS"
fi

COMMIT="$(git -C "$REPO_ROOT" rev-parse HEAD)"
if [[ -n "$(git -C "$REPO_ROOT" status --porcelain)" ]]; then
  COMMIT="${COMMIT}-dirty"
fi

cache_fingerprint() {
  local sf
  for sf in "${SF_VALUES[@]}"; do
    local cache="$ROOT_DIR/dataset/ldbc/bi${sf}/graph.bin"
    if [[ -e "$cache" ]]; then
      stat --format='%n|%s|%Y|%Z' "$cache"
    else
      printf '%s|missing\n' "$cache"
    fi
  done
}

CACHE_BEFORE="$(cache_fingerprint)"

drop_page_cache() {
  sync
  printf '3\n' | "${CACHE_DROP_COMMAND[@]}" >/dev/null
}

has_successful_run() {
  local sf="$1"
  local trial="$2"
  local mode="$3"
  [[ -f "$RAW_CSV" ]] && awk -F',' -v sf="$sf" -v trial="$trial" -v mode="$mode" \
    'NR > 1 && $1 == sf && $2 == trial && $3 == mode && $11 == "success" { found = 1 } END { exit !found }' \
    "$RAW_CSV"
}

global_run_order=0
if [[ -f "$RAW_CSV" ]]; then
  # Continue after archived runs, including legacy comparison measurements.
  global_run_order="$(awk -F',' 'NR > 1 && $4 > max { max = $4 } END { print max + 0 }' "$RAW_CSV")"
fi
for sf in "${SF_VALUES[@]}"; do
  for ((trial = 1; trial <= TRIALS; trial++)); do
    if has_successful_run "$sf" "$trial" with_range; then
      echo "Skipping completed SF${sf} trial ${trial}/${TRIALS} mode=with_range"
      continue
    fi
    global_run_order=$((global_run_order + 1))
    log="$LOG_DIR/sf${sf}-trial${trial}-with_range.log"
    echo "Running SF${sf} trial ${trial}/${TRIALS} mode=with_range order=${global_run_order} ..."
    drop_page_cache
    "$RUNNER" \
      --sf "$sf" \
      --mode with_range \
      --trial "$trial" \
      --run-order "$global_run_order" \
      --commit "$COMMIT" \
      --skip-first-line "${SKIP_FIRST_LINE_BY_SF[$sf]}" \
      --output "$RAW_CSV" \
      > "$log" 2>&1
  done
done

python3 "$ROOT_DIR/analysis/range_ingestion_summary.py" \
  --input "$RAW_CSV" \
  --output "$SUMMARY_CSV" \
  --scale-factors "$SCALE_FACTORS" \
  --trials "$TRIALS"

CACHE_AFTER="$(cache_fingerprint)"
if [[ "$CACHE_BEFORE" != "$CACHE_AFTER" ]]; then
  echo "A graph.bin file changed during the experiment." >&2
  diff <(printf '%s\n' "$CACHE_BEFORE") <(printf '%s\n' "$CACHE_AFTER") || true
  exit 1
fi

echo "Raw results: $RAW_CSV"
echo "Summary: $SUMMARY_CSV"
echo "Logs: $LOG_DIR"
