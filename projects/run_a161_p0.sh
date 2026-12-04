#!/usr/bin/env bash
# Called in the pinned checkout by the review bootstrap.
set -euo pipefail

run_dir=${1:?absolute new run directory required}
pin=${2:?full immutable commit SHA required}
mode=${A161_MODE:-preflight}
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
python_bin=${A161_PYTHON_BIN:-/home/lzy/anaconda3/bin/python}
data=${A161_DATA:-/home/lzy/imagenet/256x256}
server_repo=${A161_SERVER_CHECKOUT:-/home/lzy/ZAPS}
weights=${A161_CHECKPOINT:-$server_repo/projects/modules/models/256x256_diffusion_uncond.pt}

[[ $run_dir = /* && -d $run_dir && $pin =~ ^[0-9a-f]{40}$ ]]
[[ $(git -C "$repo" rev-parse HEAD) == "$pin" ]]
[[ $mode == preflight || $mode == run ]]
if [[ $mode == run ]]; then
    gpu=${A161_GPU:?explicit single GPU index or UUID required in run mode}
    [[ $gpu =~ ^([0-9]+|GPU-[0-9a-fA-F-]+)$ ]]
fi
# The A114 model adapter imports the server's separately installed guided_diffusion.
export PYTHONPATH="$server_repo${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
cd "$repo"
args=(--root "$run_dir" --imagenet-dir "$data" --checkpoint "$weights")
printf 'A161 P0 PHASE CPU preflight, pin=%s\n' "$pin"
CUDA_VISIBLE_DEVICES='' "$python_bin" -u projects/utils/diag_a161_paper_table_completion.py p0 preflight "${args[@]}"
if [[ $mode == run ]]; then
    printf 'A161 P0 PHASE target checks and reconstruction on %s\n' "$gpu"
    CUDA_VISIBLE_DEVICES="$gpu" "$python_bin" -u projects/utils/diag_a161_paper_table_completion.py p0 run "${args[@]}" --gpu "$gpu"
    test -s "$run_dir/p0/SUMMARY.txt"
else
    printf 'A161 P0 CPU preflight passed. Gate: %s/p0/gate.json\n' "$run_dir"
fi
