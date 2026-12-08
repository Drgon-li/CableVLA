#!/usr/bin/env bash
set -uo pipefail
shopt -s nullglob

case ${1:-} in
  -h|--help)
    printf '%s\n' 'Usage: collect_random_layout_batches.sh [--output-dir DIR]' \
      'Environment: OUTPUT_ROOT, WORKERS, START_BATCH, BATCH_COUNT, WIRE_COLLECT_PYTHON, MUJOCO_EGL_DEVICE_ID'
    exit 0
    ;;
  --output-dir)
    if [[ $# != 2 || -z $2 ]]; then
      printf '%s\n' '--output-dir requires exactly one directory' >&2
      exit 2
    fi
    output_dir=$2
    ;;
  '')
    ;;
  *)
    printf 'Unexpected argument: %s\n' "$1" >&2
    exit 2
    ;;
esac

script_path=$(readlink -f -- "${BASH_SOURCE[0]}") || exit 1
collector_dir=$(dirname -- "$script_path")
project_root=$(cd -- "$collector_dir/../.." && pwd) || exit 1
workers=${WORKERS:-1}
start_batch=${START_BATCH:-0}
batch_count=${BATCH_COUNT:-1}
root=${output_dir:-${OUTPUT_ROOT:-$project_root/outputs/formal_random_layout_v2}}
python=${WIRE_COLLECT_PYTHON:-python}
for tool in "$python" jq; do
  command -v "$tool" >/dev/null || { echo "Missing command: $tool" >&2; exit 1; }
done
"$python" -c 'import mujoco, numpy, PIL, imageio, imageio_ffmpeg' || exit 1
collector=$collector_dir/gen_episode.py
worker_pids=()

stop_workers() {
  for pid in "${worker_pids[@]}"; do
    pkill -TERM -P "$pid" 2>/dev/null || true
  done
  ((${#worker_pids[@]})) && kill "${worker_pids[@]}" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap 'stop_workers; exit 143' INT TERM

collect_slot() {
  trap 'pkill -TERM -P "$BASHPID" 2>/dev/null || true; exit 143' INT TERM
  batch=$1
  slot=$2
  batch_dir=$(printf '%s/batch_%06d' "$root" "$batch")
  if compgen -G "$(printf '%s/ep_slot%02d_seed*.json' "$batch_dir" "$slot")" >/dev/null; then
    return 0
  fi
  attempt=0
  mkdir -p "$batch_dir/attempts"
  index=$((batch * 280000 + slot * 10000))
  shape_seed=$((5200000 + index))
  behavior_seed=$((917000 + index))
  trial=$(printf '%s/attempts/slot_%02d_try_00000_seed%d' "$batch_dir" "$slot" "$behavior_seed")

  env MUJOCO_GL=egl "$python" -u "$collector" \
    --arc 0.89 --shape-seed "$shape_seed" --random-layout \
    --require-initial-left-grasp --seed "$behavior_seed" --gripper-sensor sphere_spring \
    --adaptive-standoff --record-mode tactile --out "$trial" \
    --video "$trial.wrist.mp4" --video-camera orbbec_305_wrist \
    --topdown-video "$trial.topdown.mp4" > "$trial.log" 2>&1
  rc=$?

  if ((rc == 0)) && jq -e '.success == true' "$trial.json" >/dev/null 2>&1 \
      && [ -s "$trial.npz" ] && [ -s "$trial.wrist.mp4" ] && [ -s "$trial.topdown.mp4" ]; then
    out=$(printf '%s/ep_slot%02d_seed%d' "$batch_dir" "$slot" "$behavior_seed")
    for suffix in json npz log wrist.mp4 topdown.mp4; do
      mv "$trial.$suffix" "$out.$suffix"
    done
    return 0
  fi

  reason=$(jq -r '.failure_reason // "unknown"' "$trial.json" 2>/dev/null || printf 'rc_%d' "$rc")
  printf '%s\t%s\t%s\n' "$slot" "$behavior_seed" "$reason" >> "$batch_dir/skipped.tsv"
  rm -f "$trial.json" "$trial.npz" "$trial.log" "$trial.wrist.mp4" "$trial.topdown.mp4"
  return 0
}

mkdir -p "$root"
end_batch=$((start_batch + batch_count))
collect_worker() {
  slot=$1
  batch=$start_batch
  while ((batch < end_batch)); do
    collect_slot "$batch" "$slot" || return
    batch=$((batch + 1))
  done
}

for slot in $(seq 0 $((workers - 1))); do
  collect_worker "$slot" &
  worker_pids+=("$!")
done
failed=0
for pid in "${worker_pids[@]}"; do
  wait "$pid" || failed=1
done
worker_pids=()
((failed == 0)) || exit 1

for ((batch = start_batch; batch < end_batch; batch++)); do
  batch_dir=$(printf '%s/batch_%06d' "$root" "$batch")
  files=("$batch_dir"/ep_slot*.json)
  if ((${#files[@]})); then
    jq -s '{count:length, success:(map(select(.success == true))|length)}' \
      "${files[@]}" > "$batch_dir/summary.json"
  else
    printf '{"count":0,"success":0}\n' > "$batch_dir/summary.json"
  fi
done
