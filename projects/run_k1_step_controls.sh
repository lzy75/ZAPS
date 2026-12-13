#!/usr/bin/env bash
set -euo pipefail

pin=${1:?full immutable experiment commit required}
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
source_repo=${A161_ANCHOR_SERVER_CHECKOUT:-/home/lzy/ZAPS}
python_bin=${A161_ANCHOR_PYTHON:-/home/lzy/anaconda3/bin/python}
output=${K1_CONTROLS_OUTPUT:-/data0/lzy/ZAPS-results/diag_k1_step_controls}
gpu=${K1_CONTROLS_GPU:-1}
mode=${K1_CONTROLS_MODE:-run}
[[ $pin =~ ^[0-9a-f]{40}$ && $output = /* && $gpu =~ ^([0-9]+|GPU-[0-9a-fA-F-]+)$ ]]
[[ "$mode" == run || "$mode" == preflight ]]
[[ $(git -C "$repo" rev-parse HEAD) == "$pin" && -x $python_bin ]]
if git -C "$repo" symbolic-ref -q HEAD; then exit 66; fi
mkdir -p -- "$output"
run=$(mktemp -d "$output/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXXXX")
printf 'K1 step controls results: %s\n' "$run"
git -C "$repo" show -s --format='%H %T' HEAD > "$run/code_identity.txt"

export PYTHONPATH="${A161_ANCHOR_GUIDED_PARENT:-$source_repo}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID MKL_THREADING_LAYER=GNU
entry="$repo/projects/utils/diag_a161_paper_table_completion.py"
args=(--root "$run" --pin "$pin" --preset imagenet-sr-motion)
if [[ -n ${A161_ANCHOR_IMAGENET_DIR:-} ]]; then args+=(--imagenet-dir "$A161_ANCHOR_IMAGENET_DIR"); fi
if [[ -n ${A161_ANCHOR_IMAGENET_CHECKPOINT:-} ]]; then args+=(--imagenet-checkpoint "$A161_ANCHOR_IMAGENET_CHECKPOINT"); fi
if [[ -n ${A161_ANCHOR_IMAGENET_PARENT:-} ]]; then args+=(--imagenet-parent "$A161_ANCHOR_IMAGENET_PARENT"); fi
if [[ -n ${A162_MOTION_PARENT:-} ]]; then args+=(--motion-parent "$A162_MOTION_PARENT"); fi
if [[ -n ${A162_MOTION_KERNEL:-} ]]; then args+=(--motion-kernel "$A162_MOTION_KERNEL"); fi

rc=0
printf 'CPU preflight at %s\n' "$pin"
CUDA_VISIBLE_DEVICES='' "$python_bin" -u "$entry" k1-step-controls preflight "${args[@]}" 2>&1 |
    tee "$run/preflight.log" || rc=$?
if (( rc == 0 )) && [[ $mode == run ]]; then
    printf 'GPU %s: ImageNet SR4 and motion, eight arms\n' "$gpu"
    CUDA_VISIBLE_DEVICES="$gpu" "$python_bin" -u "$entry" k1-step-controls run "${args[@]}" --gpu "$gpu" 2>&1 |
        tee "$run/run.log" || rc=$?
fi
if [[ $mode == run && ( ! -s $run/SUMMARY.txt || ! -s $run/summary.json ) ]]; then
    if (( rc == 0 )); then rc=74; fi
    if [[ ! -s $run/SUMMARY.txt ]]; then
        printf 'Incomplete, exit=%s. Read the logs in %s.\n' "$rc" "$run" > "$run/SUMMARY.txt"
    fi
    if [[ ! -s $run/summary.json ]]; then
        printf '{"status":"incomplete","exit_code":%s,"costs_are_lower_bounds":true}\n' "$rc" > "$run/summary.json"
    fi
fi
if [[ -s $run/SUMMARY.txt ]]; then
    cat -- "$run/SUMMARY.txt"
fi
printf 'K1 step controls exit=%s mode=%s results=%s\n' "$rc" "$mode" "$run"
exit "$rc"
