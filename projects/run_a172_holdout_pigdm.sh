#!/usr/bin/env bash
set -euo pipefail

pin=${1:?full immutable commit required}
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
source_repo=${A172_SERVER_CHECKOUT:-/home/lzy/ZAPS}
python_bin=${A172_PYTHON:-/home/lzy/anaconda3/bin/python}
output=${A172_OUTPUT:-/data0/lzy/ZAPS-results/diag_a172_holdout_pigdm}
gpu=${A172_GPU:-1}

[[ $pin =~ ^[0-9a-f]{40}$ && $output = /* && $gpu =~ ^([0-9]+|GPU-[0-9a-fA-F-]+)$ ]]
[[ $(git -C "$repo" rev-parse HEAD) == "$pin" ]]
mkdir -p -- "$output"
run=$(mktemp -d "$output/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXXXX")
printf 'A172 pin=%s physical_gpu=%s results=%s\n' "$pin" "$gpu" "$run"

export PYTHONPATH="${A172_GUIDED_PARENT:-$source_repo}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID MKL_THREADING_LAYER=GNU
entry=$repo/projects/utils/diag_a172_holdout_pigdm.py

rc=0
CUDA_VISIBLE_DEVICES="$gpu" "$python_bin" -u "$entry" \
    --root "$run" --pin "$pin" --gpu "$gpu" 2>&1 | tee "$run/run.log" || rc=$?
if [[ ! -s $run/SUMMARY.txt ]]; then
    if (( rc == 0 )); then rc=74; fi
    printf 'A172 incomplete, exit=%s. Log %s/run.log\n' "$rc" "$run" > "$run/SUMMARY.txt"
fi
cat -- "$run/SUMMARY.txt"
if (( rc != 0 )); then exit "$rc"; fi
if ! grep -Fxq "A172 | complete | 60/60 cases | pin=$pin" "$run/SUMMARY.txt"; then
    printf 'A172 completion marker missing. Local files remain at %s\n' "$run" >&2
    exit 74
fi
if ! A161_ANCHOR_SERVER_CHECKOUT="$source_repo" \
     A161_ANCHOR_SYNC_TIMEOUT_SECONDS="${A172_SYNC_TIMEOUT_SECONDS:-180}" \
     bash "$repo/projects/utils/sync_a161_scalar_anchor.sh" "$run" a172 2>&1 | tee "$run/sync.log"; then
    printf 'A172 push failed. Local results remain at %s. See sync.log.\n' "$run" >&2
    exit 75
fi
