#!/usr/bin/env bash
set -euo pipefail
run=${1:?fresh absolute run directory required}
pin=${2:?full immutable commit required}
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
source_repo=${A161_ANCHOR_SERVER_CHECKOUT:-/home/lzy/ZAPS}
python_bin=${A161_ANCHOR_PYTHON:-/home/lzy/anaconda3/bin/python}
preset=${A161_ANCHOR_PRESET:-sr}
mode=${A161_ANCHOR_MODE:-run}
gpu=${A161_ANCHOR_GPU:-0}
[[ $run = /* && -d $run && ! -e $run/run.log && $pin =~ ^[0-9a-f]{40}$ ]]
[[ $(git -C "$repo" rev-parse HEAD) == "$pin" ]]
[[ $mode == preflight || $mode == run ]]
[[ $preset == sr || $preset == boundary_blur ]]
[[ $gpu =~ ^([0-9]+|GPU-[0-9a-fA-F-]+)$ ]]
sync_default=1
if [[ $mode == preflight ]]; then sync_default=0; fi
sync_results=${A161_ANCHOR_SYNC:-$sync_default}
[[ $sync_results == 0 || $sync_results == 1 ]]

# Keep model library discovery explicit while placing experiment sources first in sys.path.
export PYTHONPATH="${A161_ANCHOR_GUIDED_PARENT:-$source_repo}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID MKL_THREADING_LAYER=GNU
entry=$repo/projects/utils/diag_a161_paper_table_completion.py
args=(--root "$run" --pin "$pin" --preset "$preset")
if [[ -n ${A161_ANCHOR_IMAGENET_DIR:-} ]]; then args+=(--imagenet-dir "$A161_ANCHOR_IMAGENET_DIR"); fi
if [[ -n ${A161_ANCHOR_FFHQ_DIR:-} ]]; then args+=(--ffhq-dir "$A161_ANCHOR_FFHQ_DIR"); fi
if [[ -n ${A161_ANCHOR_IMAGENET_CHECKPOINT:-} ]]; then args+=(--imagenet-checkpoint "$A161_ANCHOR_IMAGENET_CHECKPOINT"); fi
if [[ -n ${A161_ANCHOR_FFHQ_CHECKPOINT:-} ]]; then args+=(--ffhq-checkpoint "$A161_ANCHOR_FFHQ_CHECKPOINT"); fi
if [[ -n ${A161_ANCHOR_MOTION_KERNEL:-} ]]; then args+=(--motion-kernel "$A161_ANCHOR_MOTION_KERNEL"); fi
if [[ -n ${A161_ANCHOR_IMAGENET_PARENT:-} ]]; then args+=(--imagenet-parent "$A161_ANCHOR_IMAGENET_PARENT"); fi

experiment() {
    printf 'A161 CPU preflight for %s at %s\n' "$preset" "$pin"
    CUDA_VISIBLE_DEVICES='' "$python_bin" -u "$entry" anchor preflight "${args[@]}" || return $?
    if [[ $mode == run ]]; then
        printf 'A161 target admission before reconstruction on GPU %s\n' "$gpu"
        CUDA_VISIBLE_DEVICES="$gpu" "$python_bin" -u "$entry" anchor run "${args[@]}" --gpu "$gpu" || return $?
    fi
}

rc=0
experiment 2>&1 | tee "$run/run.log" || {
    statuses=("${PIPESTATUS[@]}")
    rc=${statuses[0]}
    if (( rc == 0 )); then rc=${statuses[1]}; fi
}
if [[ ! -s $run/SUMMARY.txt ]]; then
    status=incomplete
    if [[ $mode == preflight && $rc == 0 ]]; then status=preflight_passed; fi
    printf 'A161 %s, exit=%s. Log %s/run.log\n' "$status" "$rc" "$run" > "$run/SUMMARY.txt"
    printf '{"status":"%s","exit_code":%s,"completed_cases":0,"planned_cases":20}\n' "$status" "$rc" > "$run/summary.json"
fi
cat -- "$run/SUMMARY.txt"
printf 'A161 exit=%s log=%s/run.log\n' "$rc" "$run"
if [[ $sync_results == 1 ]]; then
    if ! bash "$repo/projects/utils/sync_a161_scalar_anchor.sh" "$run" 2>&1 | tee "$run/sync.log"; then
        printf 'WARNING A161 result push failed. Local results remain at %s. Sync log %s/sync.log\n' "$run" "$run" >&2
    fi
fi
exit "$rc"
