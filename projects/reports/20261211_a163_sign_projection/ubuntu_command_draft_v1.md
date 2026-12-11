---
任务: A163 · Orca 53 · 角色: 测测 · 版本: v1 · 日期: 2026-12-11
来源分类: 实验方案
状态: 供协调人核验，待独立评审与方向签结
---

# A163 Ubuntu 入口草案

以下 5 行绑定待审实现 `4e501a8b672c6fcb99f4f269970dfb0f56023932`。获取 `origin/lzy75/imagenet-sign-projection-k1` 对应 GitHub 分支，确认固定提交是其祖先或当前提交，再核对 detached HEAD。这样签结或证据文档可独立提交。两项真实签结后更新发布 SHA 和记录。GPU 默认 1，预设 `A163_GPU` 可覆写。目标机 `bash`、GNU `timeout`、Git、现有 ZAPS checkout 及 A162 的资产布局为前置项。

```bash
( set -euo pipefail; unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY no_proxy NO_PROXY GIT_PROXY_COMMAND GIT_CONFIG_PARAMETERS; export GIT_SSH_COMMAND='ssh -o BatchMode=yes -o ConnectTimeout=10 -o ProxyCommand=none -o ProxyJump=none' GIT_TERMINAL_PROMPT=0 GIT_NO_LAZY_FETCH=1 GIT_NO_REPLACE_OBJECTS=1 GIT_CONFIG_COUNT=2 GIT_CONFIG_KEY_0=http.proxy GIT_CONFIG_VALUE_0= GIT_CONFIG_KEY_1=https.proxy GIT_CONFIG_VALUE_1=
pin=4e501a8b672c6fcb99f4f269970dfb0f56023932; ref=refs/heads/lzy75/imagenet-sign-projection-k1; scratch=$(mktemp -d); trap 'rm -rf -- "$scratch"' EXIT; git clone -q --shared --no-checkout -- "${A161_ANCHOR_SERVER_CHECKOUT:-/home/lzy/ZAPS}" "$scratch/repo"; cd "$scratch/repo"
opts=(--no-tags --progress); if [[ $(git rev-parse --is-shallow-repository) == true ]]; then opts+=(--unshallow); fi; fetch(){ timeout -k 5 30 git -c http.version=HTTP/1.1 -c http.https://github.com/lzy75/ZAPS.git.proxy= fetch "${opts[@]}" "$1" "$ref"; }; fetch ssh://git@github.com:22/lzy75/ZAPS.git || fetch ssh://git@ssh.github.com:443/lzy75/ZAPS.git || fetch https://github.com/lzy75/ZAPS.git
git merge-base --is-ancestor "$pin" FETCH_HEAD; git worktree add --detach "$scratch/work" "$pin"; test "$(git -C "$scratch/work" rev-parse HEAD)" = "$pin"
A163_GPU="${A163_GPU:-1}" bash "$scratch/work/projects/run_a163_sign_projection.sh" "$pin" )
```

入口在 `/data0/lzy/ZAPS-results/diag_a163_sign_projection/` 新建时间戳目录。它先运行 CPU 资产与观测预检，再检查指定设备和显存。完成或失败后打印摘要与实验退出码，并按 A162 白名单追加三份摘要/指标文件及两格首图的三臂 PNG。全量轨迹、检查点状态、观测与日志保存在运行目录。同步失败提示与实验退出码分别保留。
