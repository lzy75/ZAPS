#!/usr/bin/env bash
# A161 ImageNet SR depth, draft v1. Pass the reviewed full SHA as the sole argument.
(
    set -euo pipefail
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY no_proxy NO_PROXY
    unset GIT_CONFIG_PARAMETERS GIT_PROXY_COMMAND
    export GIT_CONFIG_COUNT=2 GIT_CONFIG_KEY_0=http.proxy GIT_CONFIG_VALUE_0= GIT_CONFIG_KEY_1=https.proxy GIT_CONFIG_VALUE_1=
    export GIT_TERMINAL_PROMPT=0 GIT_NO_LAZY_FETCH=1 GIT_NO_REPLACE_OBJECTS=1
    export GIT_SSH_COMMAND='ssh -o BatchMode=yes -o ConnectTimeout=10 -o ConnectionAttempts=1 -o ProxyCommand=none -o ProxyJump=none'

    pin=${1:?reviewed immutable SHA required}
    ref=refs/heads/lzy75/a161-sr-diag-k248
    parent=f2474b64994c49cb082e5803301c6381aa3582ef
    base=e87e714d248b6ecb9594c745416c5fe967f31570
    source_repo=${A161_ANCHOR_SERVER_CHECKOUT:-/home/lzy/ZAPS}
    output=${A161_SR_DEPTH_OUTPUT:-/data0/lzy/ZAPS-results/diag_a161_sr_diag_k248}
    export A161_SR_DEPTH_GPU=${A161_SR_DEPTH_GPU:-0}
    [[ $pin =~ ^[0-9a-f]{40}$ && $pin != "$parent" && $output = /* ]]
    printf 'A161 ImageNet SR4 requires 9 GiB (9216 MiB) free on GPU %s.\n' "$A161_SR_DEPTH_GPU"
    mkdir -p -- "$output"
    run=$(mktemp -d "$output/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXXXX")
    scratch=$(mktemp -d)
    trap 'rm -rf -- "$scratch"' EXIT
    repo=$scratch/cache
    work=$scratch/worktree
    tracking="refs/remotes/origin/${ref#refs/heads/}"

    verify() {
        local actual
        actual=$(git -C "$repo" rev-parse --verify "$1^{commit}" 2>/dev/null) || return
        [[ $actual == "$pin" && $(git -C "$repo" rev-parse --is-shallow-repository) == false ]] || return 1
        git -C "$repo" merge-base --is-ancestor "$base" "$parent" || return
        git -C "$repo" merge-base --is-ancestor "$parent" "$pin" || return
        git -C "$repo" rev-list --objects --missing=print "$pin" > "$scratch/closure" || return
        if LC_ALL=C grep -q '^?' "$scratch/closure"; then return 1; fi
        git -C "$repo" fsck --connectivity-only --no-dangling --no-reflogs "$pin" >/dev/null
    }

    bootstrap() {
        local cached='' transport actual recovered=0 refetch=0
        local -a options
        if git -C "$source_repo" rev-parse --git-dir >/dev/null 2>&1; then
            git clone --shared --no-checkout -- "$source_repo" "$repo" || return
            cached=$(git -C "$source_repo" rev-parse --verify "$tracking^{commit}" 2>/dev/null) || cached=''
        else
            git init -q "$repo" || return
        fi
        if verify "$ref" || verify "$tracking" || { [[ $cached == "$pin" ]] && verify "$pin"; }; then
            printf 'A161 reused local fixed ref and validated full object closure\n'
        else
            for transport in 'ssh://git@github.com:22/lzy75/ZAPS.git' 'ssh://git@ssh.github.com:443/lzy75/ZAPS.git' 'https://github.com/lzy75/ZAPS.git'; do
                options=(--no-tags --progress)
                if [[ $(git -C "$repo" rev-parse --is-shallow-repository) == true ]]; then options+=(--unshallow); fi
                if (( refetch )); then options+=(--refetch); fi
                printf 'A161 incremental fetch %s\n' "$transport"
                if ! timeout -k 5 30 git -C "$repo" -c http.version=HTTP/1.1 -c http.https://github.com/lzy75/ZAPS.git.proxy= \
                    fetch "${options[@]}" "$transport" "$ref"; then continue; fi
                actual=$(git -C "$repo" rev-parse --verify 'FETCH_HEAD^{commit}') || return
                if [[ $actual != "$pin" ]]; then
                    printf 'Fixed ref mismatch. Expected %s and fetched %s\n' "$pin" "$actual" >&2
                    return 66
                fi
                if verify FETCH_HEAD; then recovered=1; break; fi
                printf 'A161 incomplete local history or objects after fetch\n' >&2
                refetch=1
            done
            (( recovered == 1 )) || return 65
        fi
        git -C "$repo" worktree add --detach "$work" "$pin" || return
        [[ $(git -C "$work" rev-parse HEAD) == "$pin" ]] || return 66
        if git -C "$work" symbolic-ref -q HEAD; then return 66; fi
        printf 'A161 verified %s %s and detached in %s\n' "$ref" "$pin" "$work"
    }

    rc=0
    bootstrap 2>&1 | tee "$run/bootstrap.log" || {
        statuses=("${PIPESTATUS[@]}")
        rc=${statuses[0]}
        if (( rc == 0 )); then rc=${statuses[1]}; fi
    }
    if (( rc != 0 )); then
        printf 'A161 incomplete during bootstrap, exit=%s. Log %s/bootstrap.log\n' "$rc" "$run" | tee "$run/SUMMARY.txt"
        exit "$rc"
    fi
    bash "$work/projects/run_a161_sr_diag_k248.sh" "$run" "$pin"
)
