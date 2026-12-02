#!/usr/bin/env bash
set -uo pipefail

base=2a5932525c5933547c374c81c928bffcf9de15f6
revision=0c762c4671a5bc1bad5e29cc1056ba33cd1748ae
experiment_ref=refs/heads/lzy75/a156-frozen-strong-scalar-a154-schema
checkout=${A156_SERVER_CHECKOUT:-"$HOME/ZAPS"}
python_bin=${A156_PYTHON_BIN:-${PYTHON_BIN:-/home/lzy/anaconda3/bin/python}}
default_parent=/data0/lzy/ZAPS-results/diag_a154_depth_holdout_sr_audit
parent=${A154_ROOT:-$default_parent}
output=${A156_OUTPUT_ROOT:-/data0/lzy/ZAPS-results/diag_a156_frozen_strong_scalar_2x2}
gpu=${A156_GPU:-0}
history=${A156_HISTORY_EVIDENCE:-"$parent/environment.json"}
guided=${A156_GUIDED_DIFFUSION_ROOT:-$checkout}

absolute() { if [[ $1 = /* ]]; then printf '%s' "$1"; else printf '%s/%s' "$PWD" "$1"; fi; }
checkout=$(absolute "$checkout")
parent=$(absolute "$parent")
output=$(absolute "$output")
history=$(absolute "$history")
guided=$(absolute "$guided")

printf -v start 'A156 START gpu=%s checkout=%s parent=%s output=%s' "$gpu" "$checkout" "$parent" "$output"
printf '%s\n' "$start"
python3 -c '
from pathlib import Path
import sys
output, *protected = [Path(path).resolve() for path in sys.argv[1:]]
for path in protected:
    if output == path or output in path.parents or path in output.parents:
        raise SystemExit(f"A156 output must be separate from {path}")
' "$output" "$parent" "$checkout" "$default_parent" || exit "$?"
mkdir -p -- "$output" || exit "$?"
run=$(mktemp -d "$output/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXXXX") || exit "$?"
printf 'A156 RUN %s\n' "$run"

stage=initialization
scratch=''
staging_ref=''
worktree=''

mark_stage() {
    printf '%s\n' "$1" > "$scratch/stage"
    printf 'A156 STAGE %s\n' "$1"
}

fallback_summary() {
    local rc=$1
    python3 - "$run" "$stage" "$rc" "$revision" "$parent" <<'PY'
import csv
import json
import sys
from pathlib import Path

path, stage, code, revision, parent = sys.argv[1:]
root = Path(path)

def save(name, value):
    pending = root / (name + ".launcher-tmp")
    pending.write_text(json.dumps(value, indent=2) + "\n")
    pending.replace(root / name)

status_path = root / "status.json"
state = json.loads(status_path.read_text()) if status_path.exists() else {}
state.update(experiment="A156", status="failed", launch_stage=stage, exit_code=int(code))
if state.get("branch") in (None, "pending"):
    state["branch"] = "stop"
state.setdefault("actual_cost", {"forwards": 0, "optimizer_backward_completed": 0})
state["cost_is_lower_bound"] = bool(state.get("cost_is_lower_bound")) or stage == "A156 driver"
state.setdefault("error", f"{stage} exited {code}; see run.log")
save("status.json", state)
records = {
    "summary.json": state,
    "resolved_config.json": dict(experiment="A156", commit=revision, parent=parent),
    "gate.json": dict(branch=state["branch"], error=state["error"]),
    "manifest.json": dict(commit=revision, parent_root=parent),
    "cost_ledger.json": dict(actual_cost=state["actual_cost"], cost_is_lower_bound=state["cost_is_lower_bound"]),
}
for name, content in records.items():
    if not (root / name).exists():
        save(name, content)
if not (root / "paired_per_image.csv").exists():
    with (root / "paired_per_image.csv").open("w", newline="") as handle:
        csv.writer(handle).writerow(["task", "image_id", "observation_source"])
(root / "SUMMARY.txt").write_text(
    f"A156 failed | {state['branch']}\ncommit={revision} root={root}\n"
    f"failure: {state['error']}\nactual={state['actual_cost']}\nrun.log={root / 'run.log'}\n"
)
PY
}

finalize() {
    local rc=$? keep_scratch=0
    trap - EXIT
    if [[ -n $scratch && -s $scratch/stage ]]; then
        stage=$(<"$scratch/stage")
    fi
    if [[ ! -s $run/SUMMARY.txt ]]; then
        (( rc != 0 )) || rc=1
        if ! fallback_summary "$rc"; then
            printf 'A156 failed | %s exited %s\ncommit=%s root=%s\nrun.log=%s/run.log\n' \
                "$stage" "$rc" "$revision" "$run" "$run" > "$run/SUMMARY.txt"
        fi
    fi
    if [[ -n $worktree && -e $worktree/.git ]] && ! git -C "$checkout" worktree remove --force "$worktree"; then
        keep_scratch=1
        printf 'A156 could not remove its temporary worktree %s\n' "$worktree" >&2
        (( rc != 0 )) || rc=1
    fi
    if [[ -n $staging_ref ]] && git -C "$checkout" show-ref --verify --quiet "$staging_ref"; then
        if ! git -C "$checkout" update-ref -d "$staging_ref"; then
            (( rc != 0 )) || rc=1
        fi
    fi
    if [[ -n $scratch && $keep_scratch = 0 ]] && ! rm -rf -- "$scratch"; then
        (( rc != 0 )) || rc=1
    fi
    printf '\n===== %s/SUMMARY.txt =====\n' "$run"
    cat "$run/SUMMARY.txt" || { (( rc != 0 )) || rc=1; }
    printf 'A156 EXIT %s\n' "$rc"
    exit "$rc"
}

trap finalize EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf '%s\nA156 RUN %s\n' "$start" "$run" > "$run/run.log" || exit "$?"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/zaps-a156.XXXXXXXX") || exit "$?"
staging_ref="refs/a156/${scratch##*/}"
worktree="$scratch/worktree"

fetch_experiment() {
    local git_cmd=(git -C "$checkout" fetch --no-tags origin "$experiment_ref:$staging_ref")
    local rc
    if command -v timeout >/dev/null; then
        git_cmd=(timeout --foreground 120s "${git_cmd[@]}")
    fi
    "${git_cmd[@]}" && return 0
    rc=$?
    printf 'A156 could not fetch %s from origin (exit %s)\n' "$experiment_ref" "$rc" >&2
    return "$rc"
}

run_a156_module() {
    # Older Dynamo builds its rules from the live Torch API objects. Build the
    # rule map before the A156 VJP/JVP guards enter scope in either process.
    "$python_path" -u -c '
import runpy
import sys
from importlib.util import find_spec

import torch

vision = find_spec("torchvision")
print(f"A156 Python {sys.version.split()[0]} {sys.executable}")
print(f"A156 Torch {torch.__version__} {torch.__file__}")
print(f"A156 TorchVision {vision.origin if vision else None}")

from torch._dynamo import trace_rules

trace_rules.get_torch_obj_rule_map()
print(f"A156 Dynamo rule map initialized {trace_rules.__file__}")
runpy.run_module(sys.argv.pop(1), run_name="__main__", alter_sys=True)
' "$@"
}

(
    set -Eeuo pipefail
    mark_stage 'fetch experiment branch'
    export GIT_TERMINAL_PROMPT=0
    export GIT_SSH_COMMAND=${GIT_SSH_COMMAND:-'ssh -o BatchMode=yes -o ConnectTimeout=10 -o ConnectionAttempts=1 -o ServerAliveInterval=10 -o ServerAliveCountMax=2'}
    fetch_experiment
    mark_stage 'verify revision and create temporary worktree'
    actual=$(git -C "$checkout" rev-parse --verify "$staging_ref^{commit}")
    if [[ $actual != "$revision" ]]; then
        printf 'A156 experiment branch SHA mismatch. Expected %s, fetched %s.\n' "$revision" "$actual" >&2
        exit 1
    fi
    git -C "$checkout" -c core.hooksPath=/dev/null -c core.autocrlf=false worktree add --detach "$worktree" "$revision"
    head=$(git -C "$worktree" rev-parse HEAD)
    previous=$(git -C "$worktree" rev-parse --verify HEAD^)
    dirty=$(git -C "$worktree" status --porcelain)
    if [[ $head != "$revision" || $previous != "$base" || -n $dirty ]]; then
        printf 'A156 temporary checkout failed validation. HEAD=%s parent=%s expected=%s parent=%s.\n' \
            "$head" "$previous" "$revision" "$base" >&2
        exit 1
    fi
    printf 'A156 LOCKED %s parent=%s\n' "$head" "$previous"
    mark_stage 'CPU environment and self-check'
    if ! python_path=$(command -v -- "$python_bin") || [[ ! -x $python_path ]]; then
        printf 'A154 Python unavailable: %s\n' "$python_bin" >&2
        exit 1
    fi
    python_path=$(absolute "$python_path")
    export PYTHONPATH="$guided${PYTHONPATH:+:$PYTHONPATH}"
    export MKL_THREADING_LAYER=GNU
    unset MKL_SERVICE_FORCE_INTEL
    cd "$worktree/projects"
    CUDA_VISIBLE_DEVICES='' run_a156_module unittest -v \
        utils.test_a156_frozen_strong_scalar_2x2 utils.test_shared_prefix_feedback_runtime \
        utils.test_a153_depth_transfer utils.test_a145_temporal_panel
    mark_stage 'GPU resource preflight'
    if [[ ! $gpu =~ ^[0-9]+$ ]]; then
        printf 'Use a numeric physical A156_GPU index.\n' >&2
        exit 1
    fi
    gpu_free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
    if [[ ! $gpu_free =~ ^[[:space:]]*[0-9]+[[:space:]]*$ || $gpu_free -lt 6144 ]]; then
        printf 'GPU %s needs at least 6144 MiB free; observed %s MiB.\n' "$gpu" "$gpu_free" >&2
        exit 1
    fi
    mark_stage 'A156 driver'
    CUDA_VISIBLE_DEVICES="$gpu" run_a156_module utils.diag_a156_frozen_strong_scalar_2x2 \
        --root "$run" --parent "$parent" --gpu "$gpu" --history-evidence "$history"
) 2>&1 | tee -a "$run/run.log"
codes=("${PIPESTATUS[@]}")
if (( codes[0] != 0 )); then exit "${codes[0]}"; fi
exit "${codes[1]}"
