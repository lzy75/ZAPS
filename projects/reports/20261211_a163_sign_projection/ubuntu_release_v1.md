---
任务: A163 · Orca 53 · 角色: 测测 · 版本: v1 · 日期: 2026-12-11
来源分类: 双签回传 | 本地验证 | 实验方案
状态: 双签通过，冻结发布，待用户执行
---

# A163 Ubuntu 冻结发布

签前实现 `edd64f19ecc7388170a663ee1f063f63b975ae89`，签前实验卡 SHA-256 `d60cecacee1577db420811108537ad8bb4bd3c1d081932e5334c38432fb7a640`。冻结运行提交 `524c22361b918db4cb9a35e53f431544b913cff1`，签后实验卡 SHA-256 `2465b76b096509b1292f8e910729206347e64fafd6144a833e4e6be3a72b9014`。相对验收分支头 `48b2c229373c41822609688b486ccc901c9ebb04`，冻结提交只变更实验卡签结与状态。分支 `origin/lzy75/imagenet-sign-projection-k1` 同时承载后续交付记录。 [双签实验卡](../../experiment_cards/A163_imagenet_sign_projection_v2.md)

在 Ubuntu Bash 整段粘贴。默认 GPU 1，可预设 `A163_GPU` 覆写。命令用已有 ZAPS checkout 的 Git 对象创建临时仓库，依次尝试 SSH 22、SSH 443、无代理 HTTPS，核对固定提交并在独立 detached worktree 启动。使用 `A161_ANCHOR_SERVER_CHECKOUT` 可覆写默认源 checkout。

```bash
( set -euo pipefail; unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY no_proxy NO_PROXY GIT_PROXY_COMMAND GIT_CONFIG_PARAMETERS; export GIT_SSH_COMMAND='ssh -o BatchMode=yes -o ConnectTimeout=10 -o ProxyCommand=none -o ProxyJump=none' GIT_TERMINAL_PROMPT=0 GIT_NO_LAZY_FETCH=1 GIT_NO_REPLACE_OBJECTS=1 GIT_CONFIG_COUNT=2 GIT_CONFIG_KEY_0=http.proxy GIT_CONFIG_VALUE_0= GIT_CONFIG_KEY_1=https.proxy GIT_CONFIG_VALUE_1=
pin=524c22361b918db4cb9a35e53f431544b913cff1; ref=refs/heads/lzy75/imagenet-sign-projection-k1; scratch=$(mktemp -d); trap 'rm -rf -- "$scratch"' EXIT; git clone -q --shared --no-checkout -- "${A161_ANCHOR_SERVER_CHECKOUT:-/home/lzy/ZAPS}" "$scratch/repo"; cd "$scratch/repo"
opts=(--no-tags --progress); if [[ $(git rev-parse --is-shallow-repository) == true ]]; then opts+=(--unshallow); fi; fetch(){ timeout -k 5 30 git -c http.version=HTTP/1.1 -c http.https://github.com/lzy75/ZAPS.git.proxy= fetch "${opts[@]}" "$1" "$ref"; }; fetch ssh://git@github.com:22/lzy75/ZAPS.git || fetch ssh://git@ssh.github.com:443/lzy75/ZAPS.git || fetch https://github.com/lzy75/ZAPS.git
git merge-base --is-ancestor "$pin" FETCH_HEAD; git worktree add --detach "$scratch/work" "$pin"; test "$(git -C "$scratch/work" rev-parse HEAD)" = "$pin"
A163_GPU="${A163_GPU:-1}" bash "$scratch/work/projects/run_a163_sign_projection.sh" "$pin" )
```

入口先做 CPU 资产与观测预检，再检查指定 GPU 和显存。每次结果写入 `/data0/lzy/ZAPS-results/diag_a163_sign_projection/` 下独立目录，终端打印摘要与退出码，并自动尝试向 `origin/results/latest-sync` 追加白名单内三份摘要或指标和两格首图三臂 PNG。完整轨迹与日志留在原运行目录。

实现回归 106/106，测测独立复评 7/7。以上发布命令及已提交的入口和同步脚本均通过 `bash -n`。发布验证 3/3，耗时 12.336 秒，覆盖隔离 Git 传输顺序、固定提交检验、默认卡与覆写、运行退出状态和同步白名单。真机 GPU 实验由用户执行。 [清单 7 修订验收](implementation_verification_v2.md)
