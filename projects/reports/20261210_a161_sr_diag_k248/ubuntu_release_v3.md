---
任务: A161 ImageNet SR4 标准物理对角 K2/K4/K8 Ubuntu 正式交付
角色: 测测 / 原生 Codex
版本: v3
日期: 2026-12-10
上一版: ubuntu_command_draft_v2.md
输入: 双评审通过的 A161_imagenet_sr_diag_k248_v2.md，运行源码 b3bf6561491c933d3aca9c9d730353d487adce32
来源分类: GitHub 归档 | 本地派生 | 实验方案
相对上一版的改动: 冻结评审结果，提供完整命令和短引导
未决项: Ubuntu 真资产预检、配对与质量实测、墙钟及新批次线上同步
状态: 正式交付
---

# A161 ImageNet SR4 Ubuntu 交付

实验卡已通过测测独立复核与鞭鞭方向把控。执行分支为 `origin/lzy75/a161-sr-diag-k248`，发布提交仅增补评审和交付文档。已核验的运行源码为 `b3bf6561491c933d3aca9c9d730353d487adce32`，其直接父为 A161d `f2474b64994c49cb082e5803301c6381aa3582ef`，P0 `e87e714d248b6ecb9594c745416c5fe967f31570` 是祖先。 [最终实验卡](../../experiment_cards/A161_imagenet_sr_diag_k248_v2.md)

正式交付生成两个带发布整 SHA 的本地文件。SHA 在提交后填写，以可独立通过 `git ls-remote` 查到的分支 tip 为准。

- `ubuntu_release_v3.sh` 是完整粘贴件，展开已审的 Bash 主体。它先清理代理，优先尝试从 `/home/lzy/ZAPS` 只读增量克隆，缓存不足时依次走 SSH 22、SSH 443、无代理 HTTPS。通过分支 SHA、祖先、对象闭包及连通性检查后进入独立 detached worktree。
- `ubuntu_release_short_v3.sh` 沿用 A161d 已验证的引导方式。先从本地 Git 取固定版本的 Bash 主体，缺失时从固定 SHA 的 GitHub Raw 无代理取回。对主体做 SHA-256 校验，随后调用同一 Bash。主体期望 SHA-256 为 `0e8d995a3eaae87f481df1a4d4e61105c23a8bab322636fc9ad478d62b75cda8`。完整件可直接使用，无需额外下载引导文件。

在 Ubuntu Bash 终端粘贴任选一个文件的完整内容。默认 GPU **0**，要求单卡空闲 **9216 MiB**。若使用另一张卡，粘贴前运行 `export A161_SR_DEPTH_GPU=1`，也可将 `1` 换成具体的 `GPU-…` UUID。默认 Python 为 `/home/lzy/anaconda3/bin/python`，结果根目录为 `/data0/lzy/ZAPS-results/diag_a161_sr_diag_k248`。预计 RTX 3090 **14–18 分钟**，另计 Git 网络和设备排队。

启动后先执行隐藏 CUDA 的 CPU 预检，通过后才暴露指定单卡并执行目标准入与重建。脚本打印 `SUMMARY.txt`，完整日志留在新 run 目录。正式运行默认自动追加到 `origin/results/latest-sync`，同步白名单为 `SUMMARY.txt`、`summary.json`、`paired_per_image.csv` 和首图 `00000` 的四张指定重建 PNG。归档失败会提示 `sync.log` 与本地目录，实验退出码保持。请回传打印的 `SUMMARY.txt` 原文。

验收范围为本地 CPU 与隔离 Git 测试。实现方 89 项、独立复核 75 项均通过。Ubuntu 真资产预检、目标设备配对与画质、实际墙钟、本批次线上同步待正式运行核验。 [实现核验](implementation_verification_v2.md)
