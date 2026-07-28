#!/usr/bin/env bash
set -u

if [ "$#" -ne 6 ]; then
  echo "Usage: $0 URL PART_PATH START END EXPECTED_SIZE LOG_FILE" >&2
  exit 2
fi

url="$1"
part_path="$2"
start="$3"
end="$4"
expected_size="$5"
log_file="$6"

mkdir -p "$(dirname "$part_path")" "$(dirname "$log_file")"
touch "$part_path"

log() {
  printf '%s %s\n' "$(date '+%F %T')" "$*" >> "$log_file"
}

while :; do
  have="$(stat -c '%s' "$part_path")"
  if [ "$have" -eq "$expected_size" ]; then
    exit 0
  fi
  if [ "$have" -gt "$expected_size" ]; then
    log "ERROR oversized path=$part_path have=$have expected=$expected_size"
    exit 1
  fi

  from=$((start + have))
  curl \
    --location \
    --fail \
    --show-error \
    --silent \
    --connect-timeout 30 \
    --speed-time 180 \
    --speed-limit 1024 \
    --range "${from}-${end}" \
    "$url" >> "$part_path"
  rc="$?"

  if [ "$rc" -ne 0 ]; then
    log "retry path=$part_path curl_rc=$rc have=$(stat -c '%s' "$part_path")"
    sleep 3
  fi
done

