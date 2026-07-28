#!/usr/bin/env bash
set -euo pipefail

project_root="${1:-$(pwd)}"
raw="$project_root/data/raw"
extracted="$project_root/data/extracted"
logs="$project_root/logs"
status_log="$logs/cpu_data_prepare.log"

mkdir -p "$extracted/GRAZPEDWRI-DX" "$extracted/FracAtlas" \
  "$extracted/OrthoFrac-XR" "$logs"

archives=(
  "$raw/GRAZPEDWRI-DX/folder_structure.zip"
  "$raw/GRAZPEDWRI-DX/images_part1.zip"
  "$raw/GRAZPEDWRI-DX/images_part2.zip"
  "$raw/GRAZPEDWRI-DX/images_part3.zip"
  "$raw/GRAZPEDWRI-DX/images_part4.zip"
  "$raw/FracAtlas/FracAtlas.zip"
  "$raw/OrthoFrac-XR/OrthoFrac-XR.zip"
)

log() {
  printf '%s %s\n' "$(date '+%F %T')" "$*" | tee -a "$status_log"
}

test_archive() {
  archive="$1"
  unzip -tq "$archive" >/dev/null
  log "ZIP_OK $archive"
}

log "ZIP_TEST_START count=${#archives[@]}"
pids=""
for archive in "${archives[@]}"; do
  test_archive "$archive" &
  pids="$pids $!"
done
for pid in $pids; do
  wait "$pid"
done
log "ZIP_TEST_DONE"

extract_graz() {
  for archive in \
    "$raw/GRAZPEDWRI-DX/folder_structure.zip" \
    "$raw/GRAZPEDWRI-DX/images_part1.zip" \
    "$raw/GRAZPEDWRI-DX/images_part2.zip" \
    "$raw/GRAZPEDWRI-DX/images_part3.zip" \
    "$raw/GRAZPEDWRI-DX/images_part4.zip"; do
    log "EXTRACT_START $archive"
    unzip -q -o "$archive" -d "$extracted/GRAZPEDWRI-DX"
    log "EXTRACT_DONE $archive"
  done
}

extract_one() {
  archive="$1"
  destination="$2"
  log "EXTRACT_START $archive"
  unzip -q -o "$archive" -d "$destination"
  log "EXTRACT_DONE $archive"
}

extract_graz &
graz_pid="$!"
extract_one "$raw/FracAtlas/FracAtlas.zip" "$extracted/FracAtlas" &
frac_pid="$!"
extract_one "$raw/OrthoFrac-XR/OrthoFrac-XR.zip" "$extracted/OrthoFrac-XR" &
ortho_pid="$!"

wait "$graz_pid"
wait "$frac_pid"
wait "$ortho_pid"

log "EXTRACT_ALL_DONE"

for dataset in GRAZPEDWRI-DX FracAtlas OrthoFrac-XR; do
  dataset_dir="$extracted/$dataset"
  files="$(find "$dataset_dir" -type f | wc -l)"
  images="$(find "$dataset_dir" -type f \( \
    -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' \
    -o -iname '*.bmp' -o -iname '*.tif' -o -iname '*.tiff' \
    -o -iname '*.dcm' \) | wc -l)"
  bytes="$(du -sb "$dataset_dir" | awk '{print $1}')"
  log "DATASET_SUMMARY dataset=$dataset files=$files images=$images bytes=$bytes"
done

df -h "$project_root" | tee -a "$status_log"
log "CPU_DATA_PREPARE_DONE"
