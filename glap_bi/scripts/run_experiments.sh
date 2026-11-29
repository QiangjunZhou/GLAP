#!/usr/bin/env bash

# Run the complete GLAP experiment suite from a fresh result directory.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
. benchmark/scripts/vars.sh
exec "${GLAP_PYTHON:-python3}" -B analysis/run_experiments.py "$@"
