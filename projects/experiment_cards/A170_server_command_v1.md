---
任务: A170 · 角色: 测测 · 版本: v1 · 日期: 2026-12-14
输入: A170_mechanism_ablation_v1.md · 测测与鞭鞭双签 · 冻结提交 a29d378efa5f6942e444b1ce060ea9d7c53a8796
来源分类: 实验方案
状态: 双签通过，待真机执行
---

# A170 Ubuntu 命令

默认使用 GPU 1，可用 `A170_GPU` 覆盖。预计 A170a 2.5–4 分钟，A170b 18–23 分钟，全程 22–30 分钟，结果同步另计。运行结果写入 `/data0/lzy/ZAPS-results/diag_a170_mechanism_ablation/<run-id>/`。

```bash
( set -euo pipefail; unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY no_proxy NO_PROXY GIT_PROXY_COMMAND GIT_CONFIG_PARAMETERS; export GIT_SSH_COMMAND='ssh -o BatchMode=yes -o ConnectTimeout=10 -o ProxyCommand=none -o ProxyJump=none' GIT_TERMINAL_PROMPT=0 GIT_NO_LAZY_FETCH=1 GIT_NO_REPLACE_OBJECTS=1 GIT_CONFIG_COUNT=2 GIT_CONFIG_KEY_0=http.proxy GIT_CONFIG_VALUE_0= GIT_CONFIG_KEY_1=https.proxy GIT_CONFIG_VALUE_1=
pin=a29d378efa5f6942e444b1ce060ea9d7c53a8796; ref=refs/heads/lzy75/a170-mechanism-ablation; scratch=$(mktemp -d); trap 'rm -rf -- "$scratch"' EXIT; git clone -q --shared --no-checkout -- "${A161_ANCHOR_SERVER_CHECKOUT:-/home/lzy/ZAPS}" "$scratch/repo"; cd "$scratch/repo"
opts=(--no-tags --progress); if [[ $(git rev-parse --is-shallow-repository) == true ]]; then opts+=(--unshallow); fi; fetch(){ timeout -k 5 30 git -c http.version=HTTP/1.1 -c http.https://github.com/lzy75/ZAPS.git.proxy= fetch "${opts[@]}" "$1" "$ref"; }; fetch ssh://git@github.com:22/lzy75/ZAPS.git || fetch ssh://git@ssh.github.com:443/lzy75/ZAPS.git || fetch https://github.com/lzy75/ZAPS.git
git merge-base --is-ancestor "$pin" FETCH_HEAD; git worktree add --detach "$scratch/work" "$pin"; test "$(git -C "$scratch/work" rev-parse HEAD HEAD^)" = "$(printf '%s\n%s' "$pin" 540bfeeeda8595b5708f6f1c8e7d84f303d12c1b)"
A170_GPU="${A170_GPU:-1}" bash "$scratch/work/projects/run_a170_mechanism_ablation.sh" "$pin" )
```
