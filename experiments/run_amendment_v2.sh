#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${1:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
if [[ ! -d "${PROJECT_ROOT}" ]]; then
  echo "Project root does not exist: ${PROJECT_ROOT}" >&2
  exit 2
fi
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python interpreter is not executable: ${PYTHON_BIN}" >&2
  exit 2
fi
echo "PROJECT_ROOT=${PROJECT_ROOT}"
echo "PYTHON_BIN=${PYTHON_BIN}"
SEEDS=(20260725 20260726 20260727 20260728 20260729)
ARCHITECTURES=(resnet18 convnext_tiny densenet121 efficientnet_b0 swin_tiny)
LOG_ROOT="${PROJECT_ROOT}/experiment/main/amendment_v2_results/logs"
mkdir -p "${LOG_ROOT}"

for architecture in "${ARCHITECTURES[@]}"; do
  for seed in "${SEEDS[@]}"; do
    run_id="${architecture}_seed${seed}"
    done_file="${PROJECT_ROOT}/experiment/main/amendment_v2_results/runs/${run_id}/DONE"
    if [[ -f "${done_file}" ]]; then
      echo "SKIP completed ${run_id}"
      continue
    fi
    echo "START ${run_id} $(date --iso-8601=seconds)"
    "${PYTHON_BIN}" "${PROJECT_ROOT}/experiment/code/run_amendment_v2.py" \
      --project-root "${PROJECT_ROOT}" \
      --architecture "${architecture}" \
      --seed "${seed}" \
      2>&1 | tee "${LOG_ROOT}/${run_id}.log"
    echo "DONE ${run_id} $(date --iso-8601=seconds)"
  done
done

"${PYTHON_BIN}" "${PROJECT_ROOT}/experiment/code/aggregate_amendment_v2.py" \
  --project-root "${PROJECT_ROOT}" \
  2>&1 | tee "${LOG_ROOT}/aggregate.log"

"${PYTHON_BIN}" "${PROJECT_ROOT}/experiment/code/analyze_confidence_v2.py" \
  --project-root "${PROJECT_ROOT}" \
  2>&1 | tee "${LOG_ROOT}/confidence.log"

"${PYTHON_BIN}" "${PROJECT_ROOT}/experiment/code/analyze_domain_shift_v2.py" \
  --project-root "${PROJECT_ROOT}" \
  2>&1 | tee "${LOG_ROOT}/domain_shift.log"
