#!/usr/bin/env bash
set -eu

project_root="${1:-$(pwd)}"
concurrency="${CONCURRENCY:-80}"
chunk_size="${CHUNK_SIZE:-16777216}"
worker="$project_root/src/data/range_chunk_worker.sh"
state_root="$project_root/data/rebalanced"
task_file="$state_root/tasks.tsv"
event_log="$project_root/logs/rebalanced_80.log"

mkdir -p "$state_root" "$(dirname "$event_log")"
: > "$task_file"

ids=(
  "graz_part1"
  "graz_part2"
  "graz_part3"
  "graz_part4"
  "fracatlas"
  "orthofrac"
)
urls=(
  "https://ndownloader.figshare.com/files/34268828"
  "https://ndownloader.figshare.com/files/34268849"
  "https://ndownloader.figshare.com/files/34268864"
  "https://ndownloader.figshare.com/files/34268891"
  "https://ndownloader.figshare.com/files/65518038"
  "https://ndownloader.figshare.com/files/64048597"
)
outputs=(
  "$project_root/data/raw/GRAZPEDWRI-DX/images_part1.zip"
  "$project_root/data/raw/GRAZPEDWRI-DX/images_part2.zip"
  "$project_root/data/raw/GRAZPEDWRI-DX/images_part3.zip"
  "$project_root/data/raw/GRAZPEDWRI-DX/images_part4.zip"
  "$project_root/data/raw/FracAtlas/FracAtlas.zip"
  "$project_root/data/raw/OrthoFrac-XR/OrthoFrac-XR.zip"
)
sizes=(
  "4046496654"
  "4122307169"
  "3851047067"
  "4207646096"
  "338436460"
  "579608730"
)
md5s=(
  "964fae38f2f2b6657463922838ddec0e"
  "4c0e859f24166584bbb34800040d9b71"
  "9c61c1acc2930d414d1e8141e265b01e"
  "d35abc668fcec0b5805048760fe448de"
  "fe9da2c7c285915ebee69dfdab8fd396"
  "8a21669f7ef8107c0f7d5e7d4bcf62a6"
)
old_segment_counts=("16" "16" "16" "16" "8" "8")

printf '%s prepare concurrency=%s chunk_size=%s\n' "$(date '+%F %T')" "$concurrency" "$chunk_size" >> "$event_log"

dataset_index=0
while [ "$dataset_index" -lt "${#ids[@]}" ]; do
  id="${ids[$dataset_index]}"
  url="${urls[$dataset_index]}"
  output="${outputs[$dataset_index]}"
  total="${sizes[$dataset_index]}"
  old_count="${old_segment_counts[$dataset_index]}"
  old_dir="${output}.segments"
  dataset_state="$state_root/$id"
  chunk_dir="$dataset_state/chunks"
  pieces_file="$dataset_state/pieces.tsv"

  mkdir -p "$chunk_dir"
  : > "$pieces_file"

  segment_index=0
  while [ "$segment_index" -lt "$old_count" ]; do
    segment_start=$((total * segment_index / old_count))
    segment_end=$((total * (segment_index + 1) / old_count - 1))
    old_part="$old_dir/part_$(printf '%03d' "$segment_index")"

    if [ ! -f "$old_part" ]; then
      touch "$old_part"
    fi

    have="$(stat -c '%s' "$old_part")"
    segment_target=$((segment_end - segment_start + 1))
    if [ "$have" -gt "$segment_target" ]; then
      echo "Existing segment is oversized: $old_part" >&2
      exit 1
    fi

    if [ "$have" -gt 0 ]; then
      printf '%s\t%s\t%s\n' "$segment_start" "$old_part" "$have" >> "$pieces_file"
    fi

    cursor=$((segment_start + have))
    while [ "$cursor" -le "$segment_end" ]; do
      chunk_end=$((cursor + chunk_size - 1))
      if [ "$chunk_end" -gt "$segment_end" ]; then
        chunk_end="$segment_end"
      fi
      target=$((chunk_end - cursor + 1))
      chunk_path="$chunk_dir/$(printf '%012d' "$cursor").part"
      printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$url" "$chunk_path" "$cursor" "$chunk_end" "$target" "$event_log" >> "$task_file"
      printf '%s\t%s\t%s\n' "$cursor" "$chunk_path" "$target" >> "$pieces_file"
      cursor=$((chunk_end + 1))
    done

    segment_index=$((segment_index + 1))
  done

  dataset_index=$((dataset_index + 1))
done

task_count="$(wc -l < "$task_file")"
printf '%s queued tasks=%s\n' "$(date '+%F %T')" "$task_count" >> "$event_log"

# Finish the two small datasets early while using GRAZ tasks to fill all
# remaining worker slots. Existing completed/partial chunk files are reused.
priority_file="$state_root/tasks.priority.tsv"
awk -F '\t' '
  {
    priority = 3
    if ($2 ~ /\/fracatlas\//) {
      priority = 1
    } else if ($2 ~ /\/orthofrac\//) {
      priority = 2
    }
    print priority "\t" $0
  }
' "$task_file" \
  | sort -n -k1,1 \
  | cut -f2- > "$priority_file"
mv -f "$priority_file" "$task_file"

xargs -P "$concurrency" -n 6 "$worker" < "$task_file"

dataset_index=0
while [ "$dataset_index" -lt "${#ids[@]}" ]; do
  id="${ids[$dataset_index]}"
  output="${outputs[$dataset_index]}"
  expected_size="${sizes[$dataset_index]}"
  expected_md5="${md5s[$dataset_index]}"
  dataset_state="$state_root/$id"
  pieces_file="$dataset_state/pieces.tsv"
  sorted_file="$dataset_state/pieces.sorted.tsv"
  assembled="${output}.assembled"

  sort -n -k1,1 "$pieces_file" > "$sorted_file"
  rm -f "$assembled"

  while IFS=$'\t' read -r offset piece expected_piece_size; do
    actual_piece_size="$(stat -c '%s' "$piece")"
    if [ "$actual_piece_size" -ne "$expected_piece_size" ]; then
      echo "Piece verification failed: $piece" >&2
      exit 1
    fi
    dd if="$piece" of="$assembled" oflag=append conv=notrunc status=none
  done < "$sorted_file"

  actual_size="$(stat -c '%s' "$assembled")"
  actual_md5="$(md5sum "$assembled" | awk '{print $1}')"
  printf '%s assembled id=%s size=%s md5=%s\n' \
    "$(date '+%F %T')" "$id" "$actual_size" "$actual_md5" >> "$event_log"

  if [ "$actual_size" -ne "$expected_size" ] || [ "$actual_md5" != "$expected_md5" ]; then
    echo "Final verification failed for $id" >&2
    exit 1
  fi

  mv -f "$assembled" "$output"
  rm -rf "${output}.segments" "$dataset_state"
  printf '%s verified and installed id=%s output=%s\n' \
    "$(date '+%F %T')" "$id" "$output" >> "$event_log"

  dataset_index=$((dataset_index + 1))
done

printf '%s all downloads verified\n' "$(date '+%F %T')" >> "$event_log"
