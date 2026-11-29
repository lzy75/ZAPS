#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")" || exit 1
python_bin=${PYTHON_BIN:-/home/lzy/anaconda3/bin/python}
root=${A151_ROOT:-/data0/lzy/ZAPS-results/diag_a151_existing_settings_screen}
first=${1:-0}
second=${2:-1}
if [[ "$first" == "$second" ]]; then
  echo 'A151 needs two different GPU indices.' >&2
  exit 2
fi
mkdir -p "$root" || exit 1
exec 9>"$root/launcher.lock"
flock -n 9 || { echo 'An A151 queue already holds the launcher lock.' >&2; exit 1; }
export MKL_THREADING_LAYER=GNU
unset MKL_SERVICE_FORCE_INTEL
CUDA_VISIBLE_DEVICES="" "$python_bin" -m unittest -v utils.test_a146_guarded_panel utils.test_a145_temporal_panel \
  2>&1 | tee -a "$root/tests.log" || exit 1

wait_gpu() {
  local device=$1 free
  while :; do
    free=$(nvidia-smi -i "$device" --query-gpu=memory.free --format=csv,noheader,nounits) || return 2
    [[ "$free" =~ ^[[:space:]]*[0-9]+[[:space:]]*$ ]] || return 2
    [[ "$free" -ge 6144 ]] && return 0
    printf 'A151 WAIT gpu=%s free=%s MiB (need 6144 MiB)\n' "$device" "$free"
    sleep 10
  done
}

lane() {
  local device=$1 job host task failed=0
  shift
  for job in "$@"; do
    host=${job%%:*}
    task=${job#*:}
    local summary="$root/${host}_${task}/summary.json"
    if [[ -f "$summary" ]] && "$python_bin" -c \
      'import json,sys; sys.exit(json.load(open(sys.argv[1])).get("status") != "complete")' "$summary"; then
      printf 'A151 REUSE %s %s\n' "$host" "$task"
      continue
    fi
    wait_gpu "$device" || return
    printf 'A151 START gpu=%s %s %s\n' "$device" "$host" "$task"
    CUDA_VISIBLE_DEVICES="$device" "$python_bin" -u -m utils.diag_a151_existing_settings_screen "$host" "$task" --root "$root" \
      2>&1 | tee -a "$root/${host}_${task}.log" || failed=1
  done
  return "$failed"
}

failed=0
CUDA_VISIBLE_DEVICES="" "$python_bin" -m utils.diag_a151_existing_settings_screen audit --root "$root" \
  2>&1 | tee -a "$root/pigdm_super_resolution_audit.log" || failed=1
lane "$first" dps:super_resolution zaps:super_resolution dps:gaussian_deblur &
lane_a=$!
lane "$second" dps:motion_deblur pigdm:inpainting &
lane_b=$!
wait "$lane_a" || failed=1
wait "$lane_b" || failed=1
CUDA_VISIBLE_DEVICES="" "$python_bin" -m utils.diag_a151_existing_settings_screen matrix --root "$root" || failed=1
exit "$failed"
