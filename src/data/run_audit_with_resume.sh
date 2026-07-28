#!/usr/bin/env bash
set -u

project_root="${1:-$(pwd)}"
python_bin="${PYTHON_BIN:-python}"
audit_script="$project_root/src/data/audit_public_datasets.py"
summary="$project_root/data/metadata/audit/audit_summary.json"
log="$project_root/logs/public_dataset_audit.log"

while [ ! -f "$summary" ]; do
  printf '%s AUDIT_ATTEMPT_START\n' "$(date '+%F %T')" >> "$log"
  "$python_bin" "$audit_script" \
    --project-root "$project_root" \
    --workers 8 \
    --batch-size 500 >> "$log" 2>&1
  rc="$?"
  printf '%s AUDIT_ATTEMPT_END rc=%s\n' "$(date '+%F %T')" "$rc" >> "$log"
  if [ -f "$summary" ]; then
    break
  fi
  sleep 3
done

printf '%s AUDIT_WRAPPER_DONE\n' "$(date '+%F %T')" >> "$log"
