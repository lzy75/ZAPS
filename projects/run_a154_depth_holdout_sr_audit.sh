#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")" || exit 1
python_bin=${PYTHON_BIN:-/home/lzy/anaconda3/bin/python}
root=${A154_ROOT:-/data0/lzy/ZAPS-results/diag_a154_depth_holdout_sr_audit}
first=${1:-0}
second=${2:-1}
[[ "$first" != "$second" ]] || { echo 'Pass two distinct GPU indices.' >&2; exit 2; }
mkdir -p "$root" || exit 1
exec 9>"$root/launcher.lock"
flock -n 9 || { echo 'An A154 launcher is already running.' >&2; exit 1; }
export MKL_THREADING_LAYER=GNU
unset MKL_SERVICE_FORCE_INTEL
CUDA_VISIBLE_DEVICES="" "$python_bin" -m unittest -v utils.test_a153_depth_transfer utils.test_a145_temporal_panel \
  2>&1 | tee -a "$root/tests.log" || exit 1

room() {
  local free
  free=$(nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits) || return 1
  printf 'A154 GPU gpu=%s free=%s MiB (need 6144 MiB)\n' "$1" "$free"
  [[ "$free" =~ ^[[:space:]]*[0-9]+[[:space:]]*$ ]] && [[ "$free" -ge 6144 ]]
}

lane() {
  local device=$1 job mode host task failed=0
  shift
  for job in "$@"; do
    IFS=: read -r mode host task <<<"$job"
    printf 'A154 START gpu=%s %s %s %s\n' "$device" "$mode" "$host" "$task"
    CUDA_VISIBLE_DEVICES="$device" "$python_bin" -u -m utils.diag_a154_depth_holdout_sr_audit "$mode" "$host" "$task" \
      --gpu "$device" --root "$root" 2>&1 | tee -a "$root/${mode}_${host}_${task}.log" || failed=1
  done
  return "$failed"
}

left=(sr_audit:dps:super_resolution sr_audit:pigdm:super_resolution
      holdout:zaps:gaussian_deblur holdout:zaps:motion_deblur holdout:zaps:inpainting
      holdout:pigdm:gaussian_deblur holdout:pigdm:motion_deblur)
right=(holdout:dps:inpainting)
available=()
for gpu in "$first" "$second"; do
  if room "$gpu"; then
    available+=("$gpu")
  fi
done
failed=0
if (( ${#available[@]} == 2 )); then
  lane "$first" "${left[@]}" &
  lane_a=$!
  lane "$second" "${right[@]}" &
  lane_b=$!
  wait "$lane_a" || failed=1
  wait "$lane_b" || failed=1
elif (( ${#available[@]} == 1 )); then
  printf 'A154 SERIAL gpu=%s\n' "${available[0]}"
  lane "${available[0]}" "${left[@]}" "${right[@]}" || failed=1
else
  echo 'A154 currently has no GPU with at least 6144 MiB free.' >&2
  failed=1
fi
CUDA_VISIBLE_DEVICES="" "$python_bin" -m utils.diag_a154_depth_holdout_sr_audit matrix --root "$root" || failed=1
exit "$failed"
