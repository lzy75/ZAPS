#!/usr/bin/env bash
# Publish a new append-only run directory using a detached index in a temporary repository.
(
    set -euo pipefail
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
    export GIT_CONFIG_COUNT=2 GIT_CONFIG_KEY_0=http.proxy GIT_CONFIG_VALUE_0= GIT_CONFIG_KEY_1=https.proxy GIT_CONFIG_VALUE_1=
    export GIT_TERMINAL_PROMPT=0 GIT_NO_REPLACE_OBJECTS=1
    export GIT_SSH_COMMAND='ssh -o BatchMode=yes -o ConnectTimeout=10 -o ConnectionAttempts=1'

    run=$(cd -- "${1:?result directory required}" && pwd -P)
    run_id=${run##*/}
    [[ $run_id =~ ^[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]+$ && -s $run/SUMMARY.txt && -s $run/summary.json ]]
    ref=refs/heads/results/latest-sync
    destination=synced_results/diag_a161_scalar_anchor/$run_id
    scratch=$(mktemp -d)
    trap 'rm -rf -- "$scratch"' EXIT
    cd -- "$scratch"
    git init -q
    mkdir -p -- "$destination/representative"
    files=()
    for name in SUMMARY.txt summary.json paired_per_image.csv; do
        if [[ -f $run/$name && ! -L $run/$name ]]; then
            cp -- "$run/$name" "$destination/$name"
            files+=("$destination/$name")
        fi
    done
    [[ ${#files[@]} -ge 2 && -f $destination/SUMMARY.txt && -f $destination/summary.json ]]
    for cell in imagenet_super_resolution_00000 ffhq_super_resolution_00020 ffhq_inpainting_00020 ffhq_motion_deblur_00020; do
        for arm in scalar K1 anchored_K1; do
            name=representative/${cell}_${arm}.png
            if [[ -f $run/$name && ! -L $run/$name ]]; then
                cp -- "$run/$name" "$destination/$name"
                files+=("$destination/$name")
            fi
        done
    done

    # Retry on the newest tip, including after concurrent non-fast-forward rejection.
    for round in 1 2 3; do
        for transport in 'https://github.com/lzy75/ZAPS.git' 'git@github.com:lzy75/ZAPS.git' 'ssh://git@ssh.github.com:443/lzy75/ZAPS.git'; do
            printf 'A161 sync attempt %s via %s\n' "$round" "$transport"
            if ! timeout -k 5 30 git -c http.version=HTTP/1.1 -c http.https://github.com/lzy75/ZAPS.git.proxy= \
                fetch --depth=1 --no-tags --progress "$transport" "$ref"; then continue; fi
            parent=$(git rev-parse --verify 'FETCH_HEAD^{commit}')
            existing=$(git ls-tree -r --name-only "$parent" -- "$destination")
            if [[ -n $existing ]]; then
                for name in "${files[@]}"; do
                    [[ $(git rev-parse --verify "$parent:$name") == $(git hash-object -- "$name") ]] || {
                        printf 'A161 sync refused to overwrite %s\n' "$destination" >&2
                        exit 65
                    }
                done
                [[ $(printf '%s\n' "$existing" | wc -l) -eq ${#files[@]} ]] || exit 65
                printf 'A161 identical result already archived at %s\n' "$destination"
                exit 0
            fi
            git read-tree "$parent"
            git -c core.autocrlf=false add -f -- "${files[@]}"
            tree=$(git write-tree)
            commit=$(git -c user.name='ZAPS experiment sync' -c user.email='zaps-results@users.noreply.github.com' \
                commit-tree "$tree" -p "$parent" -m "Archive A161 scalar-anchored K1 $run_id")
            if timeout -k 5 30 git -c http.version=HTTP/1.1 -c http.https://github.com/lzy75/ZAPS.git.proxy= \
                push --progress "$transport" "$commit:$ref"; then
                printf 'A161 published %s at %s\n' "$destination" "$commit"
                exit 0
            fi
        done
    done
    printf 'A161 could not publish %s\n' "$destination" >&2
    exit 1
)
