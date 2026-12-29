#!/usr/bin/env bash
# A173 v1. Read from a full commit in the Ubuntu server repository.
set -euo pipefail
pin=${1:?immutable release pin required}
[[ $pin =~ ^[0-9a-f]{40}$ ]] || exit 64
source_repo=$(git rev-parse --show-toplevel)
[[ $(git rev-parse --verify "$pin^{commit}") == "$pin" ]] || exit 65
gpu=${A173_GPU:-1}
batch=${A173_BATCH:-P0}
base=${A173_OUTPUT:-/data0/lzy/ZAPS-results/diag_a173_thesis20}
python_bin=${A173_PYTHON:-/home/lzy/anaconda3/bin/python}
[[ $gpu =~ ^([0-9]+|GPU-[0-9a-fA-F-]+)$ && $base == /* && -x $python_bin ]] || exit 64
case "$batch" in
    P0|P1P|P1D|P2|P3) queue=("$batch") ;;
    all) queue=(P0 P1P P1D P2 P3) ;;
    *) exit 64 ;;
esac
mkdir -p -- "$base"
if [[ -n ${A173_RESUME:-} ]]; then
    run=$A173_RESUME
    [[ $run =~ ^[[:alnum:]_-]{8,60}$ && -d "$base/$run" && ! -L "$base/$run" ]] || exit 64
else
    dir=$(mktemp -d "$base/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXXXX")
    run=${dir##*/}
fi
dir=$base/$run
printf 'A173 run=%s pin=%s gpu=%s directory=%s\n' "$run" "$pin" "$gpu" "$dir"
exec 9>"$dir/.queue.lock"
flock -n 9
# A sealed standalone batch must never be silently promoted into an all queue.
if [[ -n ${A173_RESUME:-} ]]; then
    [[ -f $dir/.mode && $(cat "$dir/.mode") == "$batch" ]] || exit 65
else
    printf '%s\n' "$batch" > "$dir/.mode"
    if [[ $batch == all ]]; then touch "$dir/.linked"; fi
fi
tree=$dir/checkout
if [[ ! -e $tree ]]; then
    git worktree add --quiet --detach "$tree" "$pin"
fi
cd "$tree"
[[ ! -L $tree && $(git rev-parse HEAD) == "$pin" ]] || exit 65
if git symbolic-ref -q HEAD >/dev/null; then exit 65; fi
changes=$(git status --porcelain --untracked-files=all)
[[ -z $changes ]] || exit 65
export PYTHONPATH="$tree/projects:$tree:${A173_GUIDED_PARENT:-$source_repo}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID MKL_THREADING_LAYER=GNU
for b in "${queue[@]}"; do
    root=$dir/$run-$b
    [[ ! -L $root ]] || exit 65
    mkdir -p -- "$root/logs"
    log=$(mktemp "$root/logs/attempt-XXXXXXXX")
    printf 'A173 batch=%s full_log=%s\n' "$b" "$log"
    set +e
    CUDA_VISIBLE_DEVICES="$gpu" "$python_bin" -u -m utils.a173 \
        --pin "$pin" --root "$root" --gpu "$gpu" --batch "$b" 2>&1 | tee "$log"
    codes=("${PIPESTATUS[@]}")
    set -e
    rc=${codes[0]}
    if (( rc == 0 && codes[1] != 0 )); then rc=${codes[1]}; fi
    if (( rc != 0 )); then
        printf 'A173 stopped: batch=%s exit=%s log=%s\n' "$b" "$rc" "$log" >&2
        exit "$rc"
    fi
done
