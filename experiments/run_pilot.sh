#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${1:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
RESULT_DIR="$PROJECT_ROOT/experiment/main/pilot_results"
LOG_DIR="$PROJECT_ROOT/logs"

mkdir -p "$RESULT_DIR" "$LOG_DIR"
export PYTHONPATH="$PROJECT_ROOT/experiment/code${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=1

"$PYTHON_BIN" "$PROJECT_ROOT/experiment/code/run_P1.py" \
  --project-root "$PROJECT_ROOT" \
  --epochs 5 \
  --batch-size 64 \
  --workers 8 \
  --learning-rate 3e-4 \
  --weight-decay 1e-4 \
  --patience 2 \
  --bootstrap-iterations 2000

"$PYTHON_BIN" "$PROJECT_ROOT/experiment/code/run_P2.py" \
  --project-root "$PROJECT_ROOT" \
  --threshold-bootstrap-iterations 2000

printf 'PILOT_ALL_DONE\n'
