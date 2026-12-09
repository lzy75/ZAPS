#!/usr/bin/env bash
# Pass the reviewed full commit as the sole argument. Source checkout is read-only.
(
    set -euo pipefail
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
    export GIT_CONFIG_COUNT=2 GIT_CONFIG_KEY_0=http.proxy GIT_CONFIG_VALUE_0= GIT_CONFIG_KEY_1=https.proxy GIT_CONFIG_VALUE_1=
    export GIT_TERMINAL_PROMPT=0 GIT_NO_LAZY_FETCH=1 GIT_NO_REPLACE_OBJECTS=1
    export GIT_SSH_COMMAND='ssh -o BatchMode=yes -o ConnectTimeout=10 -o ConnectionAttempts=1'

    pin=${1:?reviewed immutable SHA required}
    ref=refs/heads/lzy75/a161-scalar-anchored-k1
    base=e87e714d248b6ecb9594c745416c5fe967f31570
    source_repo=${A161_ANCHOR_SERVER_CHECKOUT:-/home/lzy/ZAPS}
    output=${A161_ANCHOR_OUTPUT:-/data0/lzy/ZAPS-results/diag_a161_scalar_anchor}
    preset=${A161_ANCHOR_PRESET:-sr}
    export A161_ANCHOR_GPU=${A161_ANCHOR_GPU:-0}
    export A161_ANCHOR_PRESET=$preset
    [[ $pin =~ ^[0-9a-f]{40}$ ]]
    case $preset in
        sr) minimum='9 GiB (9216 MiB)' ;;
        boundary_blur) minimum='6 GiB (6144 MiB)' ;;
        *) printf 'Unknown A161_ANCHOR_PRESET: %s\n' "$preset" >&2; exit 64 ;;
    esac
    printf 'A161 %s requires %s free on one GPU. Set A161_ANCHOR_GPU to its index or UUID.\n' "$preset" "$minimum"

    mkdir -p -- "$output"
    run=$(mktemp -d "$output/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXXXX")
    scratch=$(mktemp -d)
    trap 'rm -rf -- "$scratch"' EXIT
    repo=$scratch/cache
    work=$scratch/worktree

    verify() {
        local actual
        actual=$(git -C "$repo" rev-parse --verify "$1^{commit}" 2>/dev/null) || return
        [[ $actual == "$pin" && $(git -C "$repo" rev-parse --is-shallow-repository) == false ]] || return 1
        git -C "$repo" merge-base --is-ancestor "$base" "$pin" || return
        git -C "$repo" rev-list --objects --missing=print "$pin" > "$scratch/closure" || return
        if LC_ALL=C grep -q '^?' "$scratch/closure"; then return 1; fi
        git -C "$repo" fsck --connectivity-only --no-dangling --no-reflogs "$pin" >/dev/null
    }

    bootstrap() {
        git clone --shared --no-checkout -- "$source_repo" "$repo" || return
        local cached tracking="refs/remotes/origin/${ref#refs/heads/}"
        cached=$(git -C "$source_repo" rev-parse --verify "$tracking^{commit}" 2>/dev/null) || cached=''
        if verify "$ref" || verify "$tracking" || { [[ $cached == "$pin" ]] && verify "$pin"; }; then
            printf 'A161 reused local fixed ref and validated full object closure\n'
        else
            local transport actual recovered=0 refetch=0
            local -a fetch_options
            for transport in 'git@github.com:lzy75/ZAPS.git' 'ssh://git@ssh.github.com:443/lzy75/ZAPS.git' 'https://github.com/lzy75/ZAPS.git'; do
                fetch_options=(--no-tags --progress)
                if [[ $(git -C "$repo" rev-parse --is-shallow-repository) == true ]]; then fetch_options+=(--unshallow); fi
                if (( refetch )); then fetch_options+=(--refetch); fi
                printf 'A161 incremental fetch %s\n' "$transport"
                if ! timeout -k 5 30 git -C "$repo" -c http.version=HTTP/1.1 -c http.https://github.com/lzy75/ZAPS.git.proxy= \
                    fetch "${fetch_options[@]}" "$transport" "$ref"; then continue; fi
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
        printf 'A161 incomplete during bootstrap. Log %s/bootstrap.log\n' "$run" | tee "$run/SUMMARY.txt"
        exit "$rc"
    fi
    bash "$work/projects/run_a161_scalar_anchor.sh" "$run" "$pin"
)
