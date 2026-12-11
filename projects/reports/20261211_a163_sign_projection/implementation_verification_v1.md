---
任务: A163 · Orca 53 · 角色: 测测 · 版本: v1 · 日期: 2026-12-11
来源分类: 本地派生 | GitHub 归档 | 实验方案
状态: 本地实现与证据待独立评审和鞭鞭方向签结
---

# A163 Route C 本机验收

独立分支 `lzy75/imagenet-sign-projection-k1` 从 `c5d59448315d161f0ad01685989aec03d4a36b6b` 起，核验 `638eb6262aeb3a992d431f02f2ac83df8877df37` 为其祖先。候选实现为 `4e501a8b672c6fcb99f4f269970dfb0f56023932`。原标量和 K1 算法、宿主训练与恢复、db4 和物理算子沿用已发布代码。

实验卡 SHA-256 `e95ff061ff2faa82c9d09fb30cbc63f3a5e43eee5e4b22282ae8bcdd0ac6d943`。 [A163 实验卡](../../experiment_cards/A163_imagenet_sign_projection_v1.md)

## 数值与账本

- 合成矩阵检查投影支撑、双符号、零标量且 `c` 非零、有支撑无可行位移、零支撑、零响应、非下降、非有限响应与实际代理、设备和硬失败。FP32 `clean=2²³` 的消减样例有正预测收益，但实测目标持平，回到精确标量。解析线搜索覆盖内部和端点解，和独立 FP64 点积在 4 eps 内一致，候选系数在相同 FP32 运算和混合顺序下逐项相等。标量回退和候选 `γq` 后传均核对。
- 在完整 256×256 图形上用仓库 DPS Resizer 4×、原运动核与周期 db4 分别单步复验。两格的标量记录、同状态 `η` 和系数锚代理与原 K1 数值完全相等。两格的未约束候选均有反号，Route C 输出系数无反号，无支撑外注入。实际候选 H 的代理能量和 trace 完全相等。
- CPU 生产 Python 入口每格执行一个 32×32 合成 PNG，前缀 9 轮、三个 30 步尾臂。使用真实 Resizer、db4、冻结运动核、采样与 Adam。设备、模型权重载入、GPU 遥测和图像质量指标为替身。显式恢复同份 `prefix.pt` 后，标量和 K1 的末端 FP32 张量按整数位视图逐位相同，全部逐步 trace 也完全相等。核对 P0 只在 SR 首图读前缀，运动来自独立 A114 观测路径。生产每格通过首步 Gram 与三臂终点 RNG 配对。`route_c.pt` 为有限张量，硬失败保留已有前缀和部分成本，没有空白输出张量。

下表为每格 CPU 替身 30 步尾臂实际计数。H 包含末步损失，Resizer 后端合计包含直接 H、物理伴随前向和反传重放。

| 格 | 臂 | H | Hᵀ | Resizer 后端 H | Resizer 反传重放 | 物理 VJP |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SR | 标量 | 91 | 30 | 150 | 29 | 30 |
| SR | 原 K1 | 177 | 60 | 266 | 29 | 60 |
| SR | Route C | 205 | 60 | 294 | 29 | 60 |
| 运动 | 标量 | 91 | 30 | 0 | 0 | 0 |
| 运动 | 原 K1 | 181 | 60 | 0 | 0 | 0 |
| 运动 | Route C | 211 | 60 | 0 | 0 | 0 |

替身 SR 候选接受 28/30 步，运动 30/30 步。两例合计 720F、24 次优化反传、0 score-input VJP/JVP。每例共享前缀 270F/9B；每尾 30F/1B。完整面板的 7200F/240B 校验使用两例账本展开，实际本机仅执行两例及单步检查。此处无真实重建画质结论与 Ubuntu 时钟估计更新。原生预检在隔离 clean detached checkout 上用故意缺失的图像路径验证，退出 1，产出 `incomplete 0/20`、JSON 和 CSV 表头，计 0F/0B。

## 冻结归档与发布

读本地归档缓存，校对 24 个文件的 SHA-256 与固定 Git 提交的 blob ID，SR 十例观测指纹和指标、运动十例的身份、原始 `y.pt` 文件指纹和指标全部对上。SR 历史 K1 − 标量为 −0.48460 dB、−0.04519 SSIM、+0.01147 LPIPS，运动为 +0.63997 dB、+0.03352 SSIM、−0.04682 LPIPS。运动归档的固定可比指标为 PSNR/SSIM/LPIPS，SR 还含 raw MSE。历史完整前缀和 RNG 尚未核验，A114 实际 `y.pt` 与真资产待目标机预检。 [逐例源路径与 SHA-256](../20261210_a162_anchored_subband/paired_reference_v1.json)

隔离 Git 测试覆盖默认 GPU 1 和覆写、SSH 22 → SSH 443 → HTTPS、固定 SHA 独立 checkout、输入 checkout 零文件改动、并发追加、白名单、重复同步和覆盖拒绝、运行失败退出码及同步错误提示。Bash 命令验收使用假入口和临时 Git 仓库。实现与 CPU 证据可供独立评审。真实画质、运行时间和最终 Ubuntu 命令等待双签与用户执行。 [待签 Ubuntu 入口](ubuntu_command_draft_v1.md)

macOS CPU，PyTorch 2.6.0，101/101 回归通过，耗时 100.720 秒。新入口和共用同步脚本均通过 `bash -n`。各项验证未使用 GPU。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=projects:. python -m unittest -v \
  utils.test_a163_sign_projection utils.test_a163_sign_projection_delivery \
  utils.test_a162_anchored_subband utils.test_a162_anchored_subband_delivery \
  utils.test_a161_scalar_anchor utils.test_a161_scalar_anchor_delivery utils.test_a161_imagenet \
  utils.test_a161_sr_diag_k248 utils.test_a161_sr_diag_k248_delivery \
  utils.test_diagonal_feedback utils.test_diagonal_feedback_runtime \
  utils.test_aligned_diagonal_feedback utils.test_aligned_diagonal_feedback_runtime
```
