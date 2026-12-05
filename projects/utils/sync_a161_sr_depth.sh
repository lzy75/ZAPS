#!/usr/bin/env bash
# Append one immutable run's explicit evidence files to the dedicated results ref.
set -euo pipefail
run=${1:?absolute run directory required}
name=${run##*/}
[[ $run = /* && -d $run && ! -L $run && $name =~ ^[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]+$ ]]
[[ -s "$run/SUMMARY.txt" && -f "$run/run.log" ]]
destination="synced_results/diag_a161_imagenet_sr_depth/$name"
ref=refs/heads/results/latest-sync
https=${A161_DEPTH_HTTPS_ORIGIN:-https://github.com/lzy75/ZAPS.git}
ssh=${A161_DEPTH_SSH_ORIGIN:-git@github.com:lzy75/ZAPS.git}
export GIT_TERMINAL_PROMPT=0
export GIT_SSH_COMMAND='ssh -o BatchMode=yes -o ConnectTimeout=15'
scratch=$(mktemp -d "${TMPDIR:-/tmp}/zaps-a161-depth-sync.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
git init -q "$scratch"
git -C "$scratch" remote add origin "$https"
vcs() { git -C "$scratch" -c http.version=HTTP/1.1 "$@"; }

transport() {
    local delay
    vcs remote set-url origin "$https" || return
    for delay in 0 2 5; do
        sleep "$delay"
        if vcs "$@"; then return 0; fi
    done
    vcs remote set-url origin "$ssh" || return
    vcs "$@"
}

files=()
add_file() {
    local relative=$1 file="$run/$1"
    if [[ -L $file ]]; then
        printf 'Symlink in A161 results whitelist: %s\n' "$file" >&2
        exit 65
    fi
    if [[ -f $file ]]; then files+=("$relative"); fi
}

for name in bootstrap.log run.log SUMMARY.txt status.json gate.json resolved_config.json summary.json replay.json absolute.csv paired.csv; do
    add_file "$name"
done
[[ ! -L "$run/cases" ]]
for i in {0..9}; do
    printf -v key 'cases/imagenet_super_resolution_%05d_s%d' "$i" "$((1000+i))"
    [[ ! -L "$run/$key" ]]
    add_file "$key/run.json"
    for arm in scalar K1 K2 K4; do
        add_file "$key/${arm}_trace.json"
        add_file "$key/${arm}_partial_trace.json"
    done
done

# Build on the live ref, with no checkout and no modification of existing paths.
# A concurrent append is retried from the new parent once. Pushes are fast-forward only.
for pass in 1 2; do
    transport fetch --no-tags --depth=1 origin "$ref" || exit $?
    tip=$(vcs rev-parse --verify 'FETCH_HEAD^{commit}')
    if vcs cat-file -e "$tip:$destination" 2>/dev/null; then
        printf 'A161 archive already exists, refusing overwrite: %s\n' "$destination" >&2
        exit 73
    fi
    vcs read-tree "$tip"
    for file in "${files[@]}"; do
        object=$(vcs hash-object -w --no-filters -- "$run/$file")
        vcs update-index --add --cacheinfo "100644,$object,$destination/$file"
    done
    tree=$(vcs write-tree)
    commit=$(vcs -c user.name='ZAPS Results' -c user.email='zaps-results@users.noreply.github.com' \
        commit-tree "$tree" -p "$tip" -m "Archive A161 ImageNet SR depth ${run##*/}")
    if transport push --porcelain origin "$commit:$ref"; then
        printf 'A161 whitelist archived at %s (%s)\n' "$destination" "$commit"
        exit 0
    fi
done
printf 'A161 archive push failed. Local evidence: %s\n' "$run" >&2
exit 74
