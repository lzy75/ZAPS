#!/usr/bin/env bash
set -euo pipefail
pin=${1:?full immutable commit required}
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
source_repo=${A161_ANCHOR_SERVER_CHECKOUT:-/home/lzy/ZAPS}
python_bin=${A161_ANCHOR_PYTHON:-/home/lzy/anaconda3/bin/python}
output=${A170_OUTPUT:-/data0/lzy/ZAPS-results/diag_a170_mechanism_ablation}
gpu=${A170_GPU:-1}
[[ $pin =~ ^[0-9a-f]{40}$ && $output = /* && $gpu =~ ^([0-9]+|GPU-[0-9a-fA-F-]+)$ ]]
[[ $(git -C "$repo" rev-parse HEAD) == "$pin" ]]
if git -C "$repo" symbolic-ref -q HEAD; then exit 66; fi
mkdir -p -- "$output"
run=$(mktemp -d "$output/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXXXX")

export PYTHONPATH="${A161_ANCHOR_GUIDED_PARENT:-$source_repo}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID MKL_THREADING_LAYER=GNU
entry=$repo/projects/utils/diag_a161_paper_table_completion.py
args=(--root "$run" --pin "$pin" --preset motion-ablation)
if [[ -n ${A161_ANCHOR_IMAGENET_DIR:-} ]]; then args+=(--imagenet-dir "$A161_ANCHOR_IMAGENET_DIR"); fi
if [[ -n ${A161_ANCHOR_IMAGENET_CHECKPOINT:-} ]]; then args+=(--imagenet-checkpoint "$A161_ANCHOR_IMAGENET_CHECKPOINT"); fi
if [[ -n ${A162_MOTION_PARENT:-} ]]; then args+=(--motion-parent "$A162_MOTION_PARENT"); fi
if [[ -n ${A162_MOTION_KERNEL:-} ]]; then args+=(--motion-kernel "$A162_MOTION_KERNEL"); fi

if [[ -n ${A170_FFHQ_DIR:-} ]]; then args+=(--ffhq-dir "$A170_FFHQ_DIR"); fi
if [[ -n ${A170_FFHQ_CHECKPOINT:-} ]]; then args+=(--ffhq-checkpoint "$A170_FFHQ_CHECKPOINT"); fi
if [[ -n ${A170_FFHQ_MOTION_KERNEL:-} ]]; then args+=(--ffhq-motion-kernel "$A170_FFHQ_MOTION_KERNEL"); fi
if [[ -n ${A170_A157_PARENT:-} ]]; then args+=(--a157-parent "$A170_A157_PARENT"); fi

experiment() {
    printf 'A170 CPU preflight at %s\n' "$pin"
    CUDA_VISIBLE_DEVICES='' "$python_bin" -u "$entry" mechanism-ablation preflight "${args[@]}" || return $?
    printf 'A170 target admission on GPU %s\n' "$gpu"
    CUDA_VISIBLE_DEVICES="$gpu" "$python_bin" -u "$entry" mechanism-ablation run "${args[@]}" --gpu "$gpu"
}

rc=0
experiment 2>&1 | tee "$run/run.log" || {
    statuses=("${PIPESTATUS[@]}")
    rc=${statuses[0]}
    if (( rc == 0 )); then rc=${statuses[1]}; fi
}
if [[ ! -s $run/SUMMARY.txt ]]; then
    if (( rc == 0 )); then rc=74; fi
    printf 'A170 incomplete, exit=%s. Log %s/run.log\n' "$rc" "$run" > "$run/SUMMARY.txt"
fi
cat -- "$run/SUMMARY.txt"
printf 'A170 exit=%s log=%s/run.log\n' "$rc" "$run"
if (( rc == 0 )); then
    if ! grep -Fq 'A170 motion mechanism | complete | 13/13 cases | ' "$run/SUMMARY.txt"; then
        printf 'A170 success report missing. Local files remain at %s\n' "$run" >&2
        exit 74
    fi
    if ! bash "$repo/projects/utils/sync_a161_scalar_anchor.sh" "$run" mechanism-ablation 2>&1 | tee "$run/sync.log"; then
        printf 'WARNING A170 result push failed. Local results remain at %s. Sync log %s/sync.log\n' "$run" "$run" >&2
    fi
fi
exit "$rc"
