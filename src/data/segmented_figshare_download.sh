#!/usr/bin/env bash
set -u

if [ "$#" -ne 6 ]; then
  echo "Usage: $0 URL OUTPUT EXPECTED_SIZE EXPECTED_MD5 SEGMENTS LOG_FILE" >&2
  exit 2
fi

url="$1"
output="$2"
expected_size="$3"
expected_md5="$4"
segments="$5"
log_file="$6"

work_dir="${output}.segments"
assembled="${output}.assembled"
mkdir -p "$work_dir" "$(dirname "$log_file")"

log() {
  printf '%s %s\n' "$(date '+%F %T')" "$*" | tee -a "$log_file"
}

download_segment() {
  idx="$1"
  start="$2"
  end="$3"
  part="$work_dir/part_$(printf '%03d' "$idx")"
  target=$((end - start + 1))
  touch "$part"

  while :; do
    have="$(stat -c '%s' "$part")"
    if [ "$have" -eq "$target" ]; then
      log "segment=$idx complete bytes=$have"
      return 0
    fi
    if [ "$have" -gt "$target" ]; then
      log "segment=$idx ERROR oversized have=$have target=$target"
      return 1
    fi

    from=$((start + have))
    log "segment=$idx resume=$from end=$end have=$have target=$target"
    curl \
      --location \
      --fail \
      --show-error \
      --silent \
      --connect-timeout 30 \
      --speed-time 180 \
      --speed-limit 1024 \
      --range "${from}-${end}" \
      "$url" >> "$part"
    rc="$?"
    if [ "$rc" -ne 0 ]; then
      log "segment=$idx retry curl_rc=$rc"
      sleep 5
    fi
  done
}

log "start output=$output size=$expected_size segments=$segments"

pids=""
idx=0
while [ "$idx" -lt "$segments" ]; do
  start=$((expected_size * idx / segments))
  end=$((expected_size * (idx + 1) / segments - 1))
  download_segment "$idx" "$start" "$end" &
  pids="$pids $!"
  idx=$((idx + 1))
done

failed=0
for pid in $pids; do
  if ! wait "$pid"; then
    failed=1
  fi
done

if [ "$failed" -ne 0 ]; then
  log "ERROR one or more segments failed"
  exit 1
fi

rm -f "$assembled"
idx=0
while [ "$idx" -lt "$segments" ]; do
  part="$work_dir/part_$(printf '%03d' "$idx")"
  dd if="$part" of="$assembled" oflag=append conv=notrunc status=none
  idx=$((idx + 1))
done

actual_size="$(stat -c '%s' "$assembled")"
actual_md5="$(md5sum "$assembled" | awk '{print $1}')"
log "assembled size=$actual_size md5=$actual_md5"

if [ "$actual_size" -ne "$expected_size" ] || [ "$actual_md5" != "$expected_md5" ]; then
  log "ERROR verification failed expected_size=$expected_size expected_md5=$expected_md5"
  exit 1
fi

mv -f "$assembled" "$output"
rm -rf "$work_dir"
log "verified and installed output=$output"
