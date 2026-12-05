#!/usr/bin/env bash
# Entry for the immutable A161 ImageNet SR depth checkout.
set -euo pipefail
run=${1:?absolute new run directory required}
pin=${2:?full immutable commit required}
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
source_repo=${A161_DEPTH_SERVER_CHECKOUT:-/home/lzy/ZAPS}
python_bin=${A161_DEPTH_PYTHON_BIN:-/home/lzy/anaconda3/bin/python}
images=${A161_DEPTH_IMAGES:-/home/lzy/imagenet/256x256}
weights=${A161_DEPTH_CHECKPOINT:-$source_repo/projects/modules/models/256x256_diffusion_uncond.pt}
parent=${A161_DEPTH_PARENT_RUN:-/data0/lzy/ZAPS-results/diag_a161_paper_table_completion/20261204T130644Z-XEL2t8X5/p0}
mode=${A161_DEPTH_MODE:-preflight}
[[ $run = /* && -d $run && $pin =~ ^[0-9a-f]{40}$ ]]
[[ $(git -C "$repo" rev-parse HEAD) == "$pin" ]]
[[ $mode == preflight || $mode == run ]]
sync_default=0
if [[ $mode == run ]]; then
    gpu=${A161_DEPTH_GPU:?explicit single GPU index or UUID required}
    [[ $gpu =~ ^([0-9]+|GPU-[0-9a-fA-F-]+)$ ]]
    sync_default=1
fi
sync_results=${A161_DEPTH_SYNC:-$sync_default}
[[ $sync_results == 0 || $sync_results == 1 ]]

export PYTHONPATH="$source_repo${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID GIT_TERMINAL_PROMPT=0
entry="$repo/projects/utils/diag_a161_imagenet_sr_depth.py"
args=(--root "$run" --pin "$pin" --imagenet-dir "$images" --checkpoint "$weights" --parent-run "$parent")

experiment() {
    printf 'A161 DEPTH PHASE CPU preflight, pin=%s\n' "$pin"
    CUDA_VISIBLE_DEVICES='' "$python_bin" -u "$entry" preflight "${args[@]}" || return $?
    if [[ $mode == run ]]; then
        printf 'A161 DEPTH PHASE target validation and reconstruction on %s\n' "$gpu"
        CUDA_VISIBLE_DEVICES="$gpu" "$python_bin" -u "$entry" run "${args[@]}" --gpu "$gpu" || return $?
    fi
}

experiment_rc=0
experiment 2>&1 | tee "$run/run.log" || experiment_rc=${PIPESTATUS[0]}
if [[ -s "$run/SUMMARY.txt" ]]; then
    cat -- "$run/SUMMARY.txt" || true
else
    printf 'A161 DEPTH exited with code %s before its Python summary. Log: %s/run.log\n' \
        "$experiment_rc" "$run" | tee "$run/SUMMARY.txt" || true
fi
printf 'A161 DEPTH exit=%s log=%s/run.log\n' "$experiment_rc" "$run"
if [[ $sync_results == 1 ]]; then
    sync_rc=0
    bash "$repo/projects/utils/sync_a161_sr_depth.sh" "$run" 2>&1 | tee "$run/sync.log" || sync_rc=$?
    if (( sync_rc != 0 )); then
        printf 'A161 DEPTH WARNING archive sync exit=%s. Local evidence: %s (sync.log)\n' "$sync_rc" "$run" >&2
    fi
fi
exit "$experiment_rc"
