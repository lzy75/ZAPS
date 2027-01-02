#!/usr/bin/env bash
# Read only from the signed diagnostic pin in ~/ZAPS.
set -euo pipefail
pin=${1:?full pin}
[[ $pin =~ ^[0-9a-f]{40}$ ]] || exit 64
repo=$(git rev-parse --show-toplevel)
[[ $(git rev-parse --verify "$pin^{commit}") == "$pin" ]] || exit 65
gpu=${A176_GPU:-1}
base=${A176_OUTPUT:-/data0/lzy/ZAPS-results/diag_a176_suffix}
py=${A176_PYTHON:-${A175_PYTHON:-${A174_PYTHON:-/home/lzy/anaconda3/bin/python}}}
[[ $gpu =~ ^([0-9]+|GPU-[0-9a-fA-F-]+)$ && $base == /* && -x $py ]] || exit 64
[[ $(realpath -m -- "$base") == "$base" && $base != "$repo" && $base != "$repo"/* ]] || exit 64
[[ $base != */diag_a17[345]_* ]] || exit 64
mkdir -p -- "$base"
dir=$(mktemp -d "$base/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXXXX")
printf 'A176 run=%s pin=%s gpu=%s directory=%s\n' "${dir##*/}" "$pin" "$gpu" "$dir"
exec 9<"$dir"
flock -n 9
tree=$dir/checkout
git -c core.hooksPath=/dev/null worktree add --quiet --detach "$tree" "$pin"
cd "$tree"
[[ $(git rev-parse HEAD) == "$pin" && $(git rev-parse --show-toplevel) == "$tree" ]] || exit 65
if git symbolic-ref -q HEAD >/dev/null; then exit 65; fi
[[ -z $(git --no-optional-locks status --porcelain --untracked-files=all) ]] || exit 65
export PYTHONPATH="$tree/projects:$tree:${A176_GUIDED_PARENT:-${A175_GUIDED_PARENT:-${A174_GUIDED_PARENT:-$repo}}}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID MKL_THREADING_LAYER=GNU
export A173_IMAGENET_CHECKPOINT=${A173_IMAGENET_CHECKPOINT:-/home/lzy/dps/models/imagenet256_dps.pt}
root=$dir/${dir##*/}-suffix
mkdir -- "$root"
log=$dir/full.log
set +e
CUDA_VISIBLE_DEVICES="$gpu" "$py" -u -m utils.a176 --pin "$pin" --root "$root" --gpu "$gpu" 2>&1 | tee "$log"
codes=("${PIPESTATUS[@]}")
set -e
rc=${codes[0]}
if (( rc == 0 && codes[1] != 0 )); then rc=${codes[1]}; fi
if (( rc != 0 )); then printf 'A176 stopped: exit=%s log=%s\n' "$rc" "$log" >&2; fi
exit "$rc"
