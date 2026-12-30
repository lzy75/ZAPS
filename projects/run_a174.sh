#!/usr/bin/env bash
# A174 v2. Read from the exact reviewed release in ~/ZAPS.
set -euo pipefail
pin=${1:?immutable release pin required}
[[ $pin =~ ^[0-9a-f]{40}$ ]] || exit 64
repo=$(git rev-parse --show-toplevel)
[[ $(git rev-parse --verify "$pin^{commit}") == "$pin" ]] || exit 65
gpu=${A174_GPU:-1}
base=${A174_OUTPUT:-/data0/lzy/ZAPS-results/diag_a174_cond_gaussian}
python_bin=${A174_PYTHON:-/home/lzy/anaconda3/bin/python}
[[ $gpu =~ ^([0-9]+|GPU-[0-9a-fA-F-]+)$ && $base == /* && -x $python_bin ]] || exit 64
[[ $(realpath -m -- "$base") == "$base" && $base != /data0/lzy/ZAPS-results/diag_a173_thesis20* ]] || exit 64
if [[ -n ${A174_RESUME:-} ]]; then
    mode=resume
    run=$A174_RESUME
    [[ $run =~ ^[[:alnum:]_-]{8,60}$ && -d $base/$run && ! -L $base/$run ]] || exit 64
    dir=$base/$run
else
    mode=new
    mkdir -p -- "$base"
    dir=$(mktemp -d "$base/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXXXX")
    run=${dir##*/}
fi
printf 'A174 run=%s pin=%s gpu=%s directory=%s\n' "$run" "$pin" "$gpu" "$dir"
exec 9<"$dir"
flock -n 9
git cat-file blob "$pin:projects/utils/a174/guard.py" |
    python3 -I -B - "$dir" "$pin" "$gpu" "$mode"
tree=$dir/checkout
[[ ! -L $tree ]] || exit 65
if [[ ! -e $tree ]]; then
    git -c core.hooksPath=/dev/null worktree add --quiet --detach "$tree" "$pin"
fi
cd "$tree"
[[ $(git rev-parse HEAD) == "$pin" && $(git rev-parse --show-toplevel) == "$tree" ]] || exit 65
if git symbolic-ref -q HEAD >/dev/null; then exit 65; fi
changes=$(git --no-optional-locks status --porcelain --untracked-files=all)
[[ -z $changes ]] || exit 65
export PYTHONPATH="$tree/projects:$tree:${A174_GUIDED_PARENT:-$repo}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID MKL_THREADING_LAYER=GNU
root=$dir/$run-screen
[[ ! -L $root ]] || exit 65
mkdir -p -- "$root/logs"
log=$(mktemp "$root/logs/attempt-XXXXXXXX")
printf 'A174 full_log=%s\n' "$log"
set +e
CUDA_VISIBLE_DEVICES="$gpu" "$python_bin" -u -m utils.a174 \
    --pin "$pin" --root "$root" --gpu "$gpu" 2>&1 | tee "$log"
codes=("${PIPESTATUS[@]}")
set -e
rc=${codes[0]}
if (( rc == 0 && codes[1] != 0 )); then rc=${codes[1]}; fi
if (( rc != 0 )); then printf 'A174 stopped: exit=%s log=%s\n' "$rc" "$log" >&2; fi
exit "$rc"
