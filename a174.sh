#!/usr/bin/env bash
# Four-line launcher authenticates this file before executing it.
set -euo pipefail
[[ $1 =~ ^[0-9a-f]{40}$ ]] || exit 64
export GIT_NO_LAZY_FETCH=1
if ! git cat-file -e "$1"; then
    url=https://github.com/lzy75/ZAPS
    git_https=(git -c "http.$url.proxy=" -c "http.$url.version=HTTP/1.1"
        -c "http.$url.followRedirects=false" -c core.hooksPath=/dev/null)
    [[ $("${git_https[@]}" ls-remote --get-url "$url") == "$url" ]] ||
        { echo 'A174 refused rewritten source' >&2; exit 65; }
    for entry in 'proxy=' 'version=HTTP/1.1' 'followRedirects=false'; do
        value=$("${git_https[@]}" config --get-urlmatch "http.${entry%%=*}" "$url")
        [[ $value == "${entry#*=}" ]] || exit 65
    done
    GIT_ALLOW_PROTOCOL=https GIT_TERMINAL_PROMPT=0 timeout 2m "${git_https[@]}" \
        fetch --no-write-fetch-head --no-tags "$url" "$1"
fi
git cat-file blob "$1:projects/run_a174.sh" | bash -s -- "$1"
