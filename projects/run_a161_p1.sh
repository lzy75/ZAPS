#!/usr/bin/env bash
# P1 uses one explicit card and a separate result directory.
set -euo pipefail
run_dir=${1:?absolute new run directory required}
pin=${2:?pinned git commit required}
preset=${3:?select pigdm-k1, pigdm or dps}
mode=${A161_P1_MODE:-preflight}
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
source_repo=${A161_P1_SERVER_CHECKOUT:-/home/lzy/ZAPS}
python_bin=${A161_P1_PYTHON_BIN:-/home/lzy/anaconda3/bin/python}
parent_results=${A161_P1_PARENT_RESULTS:-/data0/lzy/ZAPS-results}
images=${A161_P1_IMAGES:-/home/lzy/FFHQ/00000/00000}
weights=${A161_P1_CHECKPOINT:-$source_repo/projects/modules/models/ffhq_10m.pt}
[[ $run_dir = /* && -d $run_dir && $pin =~ ^[0-9a-f]{40}$ ]]
[[ $(git -C "$repo" rev-parse HEAD) == "$pin" ]]
[[ $preset == pigdm-k1 || $preset == pigdm || $preset == dps ]]
[[ $mode == preflight || $mode == run ]]
if [[ $mode == run ]]; then
    gpu=${A161_P1_GPU:?explicit single GPU index or UUID required}
    [[ $gpu =~ ^([0-9]+|GPU-[0-9a-fA-F-]+)$ ]]
fi
export PYTHONPATH="$source_repo${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID MKL_THREADING_LAYER=GNU
unset MKL_SERVICE_FORCE_INTEL
cd "$repo"
args=(--root "$run_dir" --images "$images" --checkpoint "$weights" --parent-results "$parent_results")
entry=projects/utils/diag_a161_p1_deblur_depth.py
printf 'A161 P1 PHASE CPU preflight %s, pin=%s\n' "$preset" "$pin"
CUDA_VISIBLE_DEVICES='' "$python_bin" -u "$entry" "$preset" preflight "${args[@]}"
if [[ $mode == run ]]; then
    printf 'A161 P1 PHASE target-card validation and sampling %s on %s\n' "$preset" "$gpu"
    CUDA_VISIBLE_DEVICES="$gpu" "$python_bin" -u "$entry" "$preset" run "${args[@]}" --gpu "$gpu"
    test -s "$run_dir/$preset/SUMMARY.txt"
fi
