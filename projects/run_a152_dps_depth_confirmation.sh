#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")" || exit 1
python_bin=${PYTHON_BIN:-/home/lzy/anaconda3/bin/python}
root=${A152_ROOT:-/data0/lzy/ZAPS-results/diag_a152_dps_depth_confirmation}
first=${1:-0}
second=${2:-1}
if [[ "$first" == "$second" ]]; then
  echo 'Pass two distinct GPU indices. The launcher falls back to serial if only one has room.' >&2
  exit 2
fi
mkdir -p "$root" || exit 1
exec 9>"$root/launcher.lock"
flock -n 9 || { echo 'An A152 launcher is already running.' >&2; exit 1; }
export MKL_THREADING_LAYER=GNU
unset MKL_SERVICE_FORCE_INTEL
CUDA_VISIBLE_DEVICES="" "$python_bin" -m unittest -v utils.test_a145_temporal_panel \
  2>&1 | tee -a "$root/tests.log" || exit 1

can_run() {
  local device=$1 free
  free=$(nvidia-smi -i "$device" --query-gpu=memory.free --format=csv,noheader,nounits) || return 1
  printf 'A152 GPU gpu=%s free=%s MiB (need 6144 MiB)\n' "$device" "$free"
  [[ "$free" =~ ^[[:space:]]*[0-9]+[[:space:]]*$ ]] && [[ "$free" -ge 6144 ]]
}

worker() {
  local device=$1 task=$2
  printf 'A152 START gpu=%s %s\n' "$device" "$task"
  CUDA_VISIBLE_DEVICES="$device" "$python_bin" -u -m utils.diag_a152_dps_depth_confirmation "$task" \
    --gpu "$device" --root "$root" 2>&1 | tee -a "$root/$task.log"
}

failed=0
available=()
for gpu in "$first" "$second"; do
  if can_run "$gpu"; then
    available+=("$gpu")
  fi
done
if (( ${#available[@]} == 2 )); then
  worker "$first" gaussian_deblur &
  gaussian_pid=$!
  worker "$second" motion_deblur &
  motion_pid=$!
  wait "$gaussian_pid" || failed=1
  wait "$motion_pid" || failed=1
elif (( ${#available[@]} == 1 )); then
  printf 'A152 SERIAL gpu=%s\n' "${available[0]}"
  worker "${available[0]}" gaussian_deblur || failed=1
  worker "${available[0]}" motion_deblur || failed=1
else
  echo 'A152 currently has no GPU with at least 6144 MiB free.' >&2
  failed=1
fi
CUDA_VISIBLE_DEVICES="" "$python_bin" -m utils.diag_a152_dps_depth_confirmation matrix --root "$root" || failed=1
exit "$failed"
