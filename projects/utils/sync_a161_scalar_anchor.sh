#!/usr/bin/env bash
# Publish a new append-only run directory using a detached index in a temporary repository.
(
    set -euo pipefail
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY no_proxy NO_PROXY
    unset GIT_CONFIG_PARAMETERS GIT_PROXY_COMMAND
    export GIT_CONFIG_COUNT=2 GIT_CONFIG_KEY_0=http.proxy GIT_CONFIG_VALUE_0= GIT_CONFIG_KEY_1=https.proxy GIT_CONFIG_VALUE_1=
    export GIT_TERMINAL_PROMPT=0 GIT_NO_LAZY_FETCH=1 GIT_NO_REPLACE_OBJECTS=1
    export GIT_SSH_COMMAND='ssh -o BatchMode=yes -o ConnectTimeout=10 -o ConnectionAttempts=1 -o ProxyCommand=none -o ProxyJump=none'

    run=$(cd -- "${1:?result directory required}" && pwd -P)
    run_id=${run##*/}
    [[ $run_id =~ ^[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9]+$ && -s $run/SUMMARY.txt ]]
    if [[ ${2:-anchor} != a172 ]]; then [[ -s $run/summary.json ]]; fi
    source_repo=${A161_ANCHOR_SERVER_CHECKOUT:-/home/lzy/ZAPS}
    sync_timeout=${A161_ANCHOR_SYNC_TIMEOUT_SECONDS:-180}
    if [[ ! $sync_timeout =~ ^[1-9][0-9]*$ ]]; then
        printf 'A161 sync timeout must be a positive number of seconds: %s\n' "$sync_timeout" >&2
        exit 64
    fi
    ref=refs/heads/results/latest-sync
    experiment=A161
    required=(SUMMARY.txt summary.json)
    selected=(SUMMARY.txt summary.json paired_per_image.csv)
    case ${2:-anchor} in
        anchor)
            study=diag_a161_scalar_anchor
            title='scalar-anchored K1'
            representatives=(imagenet_super_resolution_00000 ffhq_super_resolution_00020 ffhq_inpainting_00020 ffhq_motion_deblur_00020)
            arms=(scalar K1 anchored_K1)
            ;;
        sr-diag-k248)
            study=diag_a161_sr_diag_k248
            title='ImageNet SR physical depth'
            representatives=(imagenet_super_resolution_00000)
            arms=(scalar K2 K4 K8)
            ;;
        anchored-subband)
            experiment=A162
            study=diag_a162_anchored_subband
            title='ImageNet anchored subband'
            representatives=(imagenet_super_resolution_00000 imagenet_motion_deblur_00000)
            arms=(scalar K1 subband)
            ;;
        sign-projection)
            experiment=A163
            study=diag_a163_sign_projection
            title='ImageNet sign-projected K1'
            representatives=(imagenet_super_resolution_00000 imagenet_motion_deblur_00000)
            arms=(scalar K1 route_c)
            ;;
        alpha-diag)
            experiment=A164
            study=diag_a164_alpha_diag_k1
            title='ImageNet diagonal multiplier alpha K1'
            representatives=(imagenet_super_resolution_00000 imagenet_motion_deblur_00000)
            arms=(scalar K1 alpha_k1)
            ;;
        mechanism-ablation)
            experiment=A170
            study=diag_a170_mechanism_ablation
            title='paired motion mechanism ablations'
            required=(SUMMARY.txt paired_per_image.csv per_frame.csv)
            selected=("${required[@]}")
            grep -Fq 'A170 motion mechanism | complete | 13/13 cases | ' "$run/SUMMARY.txt"
            representatives=(ffhq_motion_deblur_00020 imagenet_motion_deblur_00000)
            ;;
        imagenet-depth-complete)
            experiment=A171
            study=diag_a171_imagenet_depth_complete
            title='ImageNet Gaussian deblur and random inpainting depth curves'
            required=(SUMMARY.txt summary.json paired_per_image.csv)
            selected=("${required[@]}")
            grep -Fq 'A171 ImageNet depth complete | complete | 20/20 cases | ' "$run/SUMMARY.txt"
            representatives=(imagenet_gaussian_deblur_00000 imagenet_inpainting_00000)
            arms=(K0 K1 K2 K4 K8)
            ;;
        a172)
            experiment=A172
            study=diag_a172_holdout_pigdm
            title='independent holdouts and PiGDM relaxation'
            required=(SUMMARY.txt paired_per_image.csv)
            selected=("${required[@]}")
            grep -Eq '^A172 \| complete \| 60/60 cases \| pin=[0-9a-f]{40}$' "$run/SUMMARY.txt"
            representatives=(
                ffhq_zaps_inpainting_00030 ffhq_zaps_super_resolution_00030
                imagenet_zaps_inpainting_00010 imagenet_zaps_super_resolution_00010
                ffhq_pigdm_inpainting_00020 ffhq_pigdm_super_resolution_00020
            )
            ;;
        *) exit 64 ;;
    esac
    destination=synced_results/$study/$run_id
    scratch=$(mktemp -d)
    trap 'rm -rf -- "$scratch"' EXIT
    if git -C "$source_repo" rev-parse --git-dir >/dev/null 2>&1; then
        git clone -q --shared --no-checkout -- "$source_repo" "$scratch/repo"
        printf 'A161 sync reuses Git objects from %s\n' "$source_repo"
    else
        git init -q "$scratch/repo"
    fi
    cd -- "$scratch/repo"
    mkdir -p -- "$destination/representative"
    files=()
    for name in "${selected[@]}"; do
        if [[ -f $run/$name && ! -L $run/$name ]]; then
            cp -- "$run/$name" "$destination/$name"
            files+=("$destination/$name")
        fi
    done
    for name in "${required[@]}"; do
        [[ -s $destination/$name ]]
    done
    for cell in "${representatives[@]}"; do
        if [[ $experiment == A170 ]]; then
            if [[ $cell == ffhq_* ]]; then
                arms=(original_K1 one_K1)
            else
                arms=(K0 K1 K2 K4 K8 pixel_K1)
            fi
        fi
        if [[ $experiment == A172 ]]; then
            if [[ $cell == ffhq_pigdm_* ]]; then
                arms=(GT OBS BASE K1 damped_05)
            else
                arms=(GT OBS BASE K0 K1)
            fi
        fi
        for arm in "${arms[@]}"; do
            name=representative/${cell}_${arm}.png
            if [[ $experiment == A170 || $experiment == A171 || $experiment == A172 ]]; then
                [[ -s $run/$name && ! -L $run/$name ]]
            fi
            if [[ -f $run/$name && ! -L $run/$name ]]; then
                cp -- "$run/$name" "$destination/$name"
                files+=("$destination/$name")
            fi
        done
    done

    # Retry on the newest tip, including after concurrent non-fast-forward rejection.
    ssh22='ssh://git@github.com:22/lzy75/ZAPS.git'
    ssh443='ssh://git@ssh.github.com:443/lzy75/ZAPS.git'
    https='https://github.com/lzy75/ZAPS.git'
    transports=("$ssh22" "$ssh443" "$https")
    if [[ $experiment == A172 ]]; then transports=("$ssh443" "$ssh22" "$https"); fi
    for round in 1 2 3; do
        for transport in "${transports[@]}"; do
            printf 'A161 sync attempt %s via %s (%ss per Git operation)\n' "$round" "$transport" "$sync_timeout"
            if ! timeout -k 5 "$sync_timeout" git -c http.version=HTTP/1.1 -c http.https://github.com/lzy75/ZAPS.git.proxy= \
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
                commit-tree "$tree" -p "$parent" -m "Archive $experiment $title $run_id")
            if timeout -k 5 "$sync_timeout" git -c http.version=HTTP/1.1 -c http.https://github.com/lzy75/ZAPS.git.proxy= \
                push --progress "$transport" "$commit:$ref"; then
                printf 'A161 published %s at %s\n' "$destination" "$commit"
                exit 0
            fi
        done
    done
    printf 'A161 could not publish %s\n' "$destination" >&2
    exit 1
)
