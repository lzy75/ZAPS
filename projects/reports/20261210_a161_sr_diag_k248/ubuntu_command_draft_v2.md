---
任务: A161 ImageNet SR4 标准物理对角 K2/K4/K8 启动稿
角色: 测测 / 原生 Codex
版本: v2
日期: 2026-12-10
上一版: ubuntu_command_draft_v1.md
输入: A161d f2474b64994c49cb082e5803301c6381aa3582ef
来源分类: 实验方案
相对上一版的改动: 预览件绑定初评后的修订候选
未决项: 修订候选复核、鞭鞭方向把控、审核后的整 SHA 与远端分支
状态: 本地草稿
---

# Ubuntu 启动稿

[独立 Bash 主体](../../../scripts/bootstrap_a161_sr_diag_k248.sh)包含完整流程。内部预览件 `ubuntu_pinned_candidate_v2.sh` 展开修订候选 SHA，可从第二行开始整段粘贴。公开交付使用通过复核和方向把控并推送的最后 SHA。提交无法包含自身的 SHA，因此预览件由提交后的 Git 对象单独生成。

复制件从 Ubuntu 的任意目录运行。它优先从 `/home/lzy/ZAPS` 做只读增量克隆，通过同名本地或远端跟踪 ref 验证锁定的 SHA。缓存不足时严格按 SSH 22、SSH 443、无代理 HTTPS 拉取该分支，核对整 SHA、两级完整祖先、非浅仓库、对象闭包和连通性，再创建一次性 detached worktree。它清理环境代理和注入的 Git config，并对 Git HTTP/HTTPS 指定空代理、对 SSH 关闭代理命令和跳板。脚本会打印固定执行路径与新结果目录。

运行段用同一 Python 先在 `CUDA_VISIBLE_DEVICES=''` 下完成 CPU 预检，再只暴露指定卡执行目标准入和重建。默认读取与 A161d 一致的路径，`A161_SR_DEPTH_GPU` 为索引或 UUID，要求空闲 9 GiB。实验结束打印 `SUMMARY.txt`，本地保存 `bootstrap.log`、`run.log` 和 `sync.log`。默认向 GitHub 的 `origin/results/latest-sync` 追加 `synced_results/diag_a161_sr_diag_k248/<run-id>`，只读取授权摘要、逐图 CSV 与四张指定代表 PNG。非快进冲突重新基于最新 tip 提交，已有同 run ID 内容只能幂等确认。实验失败返回该阶段的原始非零码。归档失败告警并保留本地结果和实验退出码。

协调方在本地候选或最后冻结提交上可用以下命令生成锁定整 SHA 的粘贴件。输出文件置于实验报告目录，用于内部预览或审核后的交付。

```bash
pin=$(git rev-parse HEAD)
git show "${pin}:scripts/bootstrap_a161_sr_diag_k248.sh" |
  awk -v pin="$pin" 'NR==2 {$0="# A161 ImageNet SR depth. Internal candidate draft v2."} /^    pin=/ {$0="    pin=" pin} {print}' >projects/reports/20261210_a161_sr_diag_k248/ubuntu_pinned_candidate_v2.sh
bash -n projects/reports/20261210_a161_sr_diag_k248/ubuntu_pinned_candidate_v2.sh
```
