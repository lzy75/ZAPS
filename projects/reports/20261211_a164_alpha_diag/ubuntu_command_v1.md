---
任务: A164 · 对角乘子一步物理优化 (alpha_k1) · 版本: v1 · 日期: 2026-12-11
来源分类: 实验方案
状态: 待真机执行
---

# A164 Ubuntu 入口命令

以下 5 行命令沿用 A163 真机一次跑通的隔离启动格式，拉取 `origin/lzy75/a164-alpha-diag-k1`，锁定固定 commit SHA，默认使用 GPU 1（可通过 `A164_GPU` 覆写），并在结束后自动同步白名单结果到 `origin/results/latest-sync` 的 `synced_results/diag_a164_alpha_diag_k1/<run-id>`。

```bash
( set -euo pipefail; unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY no_proxy NO_PROXY GIT_PROXY_COMMAND GIT_CONFIG_PARAMETERS; export GIT_SSH_COMMAND='ssh -o BatchMode=yes -o ConnectTimeout=10 -o ProxyCommand=none -o ProxyJump=none' GIT_TERMINAL_PROMPT=0 GIT_NO_LAZY_FETCH=1 GIT_NO_REPLACE_OBJECTS=1 GIT_CONFIG_COUNT=2 GIT_CONFIG_KEY_0=http.proxy GIT_CONFIG_VALUE_0= GIT_CONFIG_KEY_1=https.proxy GIT_CONFIG_VALUE_1=
pin=540bfeeeda8595b5708f6f1c8e7d84f303d12c1b; ref=refs/heads/lzy75/a164-alpha-diag-k1; scratch=$(mktemp -d); trap 'rm -rf -- "$scratch"' EXIT; git clone -q --shared --no-checkout -- "${A161_ANCHOR_SERVER_CHECKOUT:-/home/lzy/ZAPS}" "$scratch/repo"; cd "$scratch/repo"
opts=(--no-tags --progress); if [[ $(git rev-parse --is-shallow-repository) == true ]]; then opts+=(--unshallow); fi; fetch(){ timeout -k 5 30 git -c http.version=HTTP/1.1 -c http.https://github.com/lzy75/ZAPS.git.proxy= fetch "${opts[@]}" "$1" "$ref"; }; fetch ssh://git@github.com:22/lzy75/ZAPS.git || fetch ssh://git@ssh.github.com:443/lzy75/ZAPS.git || fetch https://github.com/lzy75/ZAPS.git
git merge-base --is-ancestor "$pin" FETCH_HEAD; git worktree add --detach "$scratch/work" "$pin"; test "$(git -C "$scratch/work" rev-parse HEAD)" = "$pin"
A164_GPU="${A164_GPU:-1}" bash "$scratch/work/projects/run_a164_alpha_diag.sh" "$pin" )
```
