---
任务: A161 ImageNet SR4 标准物理对角初评修订
角色: 测测 / 原生 Codex
版本: v2
日期: 2026-12-10
上一版: implementation_verification_v1.md
输入: 候选 4f60bf74973cb01fc7df096a9698e22317a0663d 与测测初评原文 SHA-256 8a139bd0160ff8902c06b8f790d789690c6528cc9240baa5d053a2725b20ce49
来源分类: GitHub 归档 | 本地派生 | 实验方案
相对上一版的改动: 独立物理目标权重、实测离线账本、失败边界、截止路由
未决项: 修订复核、方向把控、真资产 CPU 预检及 Ubuntu 真机运行
状态: 本地修订候选，待复核
---

# 初评退回后的实现核验

待复核候选建立在 A161d 整 SHA `f2474b64994c49cb082e5803301c6381aa3582ef` 的直接父系上。P0 `e87e714d248b6ecb9594c745416c5fe967f31570` 为祖先，旧诊断 `11043b2a3049fbc175f2feec28e9326f034c2c9d` 不在此父系。原候选 `4f60bf74973cb01fc7df096a9698e22317a0663d` 仍标识初评报告所评对象。初评完成 43 项独立 CPU 测试，但用真实算子复现了目标退化，结论为退回。实验卡收录十项完整评审和复核差异。 [修订实验卡](../../experiment_cards/A161_imagenet_sr_diag_k248_v2.md)

| 初评项 | 修订与核验 |
| --- | --- |
| 3，物理权重与标量退化 | 标量控制、首步 Gram 门、γ 与标量证据字段沿用原函数。K 臂按残差能量、测量数和 σ 直接算物理权重，γ=0 时只要物理目标非零且支撑非空，就从零初值进入梯度检查。轨迹独立记录物理权重和残差能量 |
| 5，离线预算 | 成功路径的 CPU 十图观测/伴随和目标端响应/伴随分开列。按 H/Hᵀ/Resizer 后端 F/显式 VJP，CPU 为 40/20/70/40，目标为 13/42/56/44。这是方案计数。两者的 denoiser F/B 和 score-input VJP/JVP 都为零 |
| 6，失败账本 | CPU 每图以实际 H/Hᵀ 和 VJP 钩子从观测开始记录，在退出该 case 时落盘。真实 Resizer 已完成观测和伴随后，父归档的 mask、y、均值或噪声校验失败，仍可读取 4 H、2 Hᵀ、7 后端 F、4 次尝试并完成的物理 VJP。注入第一次物理 VJP 异常时记录 1 次尝试、0 次完成。摘要分别汇总 CPU 与目标离线账本，批次失败标为已登记成本下界 |
| 10，回收截止 | 明确 2026-12-10 截止、双评审、可取得的固定 SHA、真资产预检和设备排队等前提。RTX 3090 的 14–18 分钟为运行区间估计。逾期结果走中期备份与论文正文 |

新数值回归用真实 DPS Resizer、level-3 db4 和合成 32×32 FP32 张量。两组射线响应能量分别是 0 和约 $8.26\times10^{-28}$。两组旧标量权重及 γ 均为 0，独立物理权重约 0.93750000、首个投影梯度范数约 0.64951900。两组 K2 都接受 1 步后达到阈值，代理从约 3.375 降到 $1.44\times10^{-12}$ 和 $3.13\times10^{-14}$。该回归只检验物理求解与终止逻辑。

## CPU 与投递检查

Python 3.11.15、PyTorch 2.6.0、macOS arm64，CUDA 不可用。从独立工作树根执行相关 CPU 套件，退出 0，`Ran 89 tests in 46.386s`，`OK`。针对性数值与锚定兼容套件另执行 33 项，全部通过。

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=projects:. CUDA_VISIBLE_DEVICES='' \
  /tmp/zaps-anchored-cpu/bin/python -m unittest -v \
  utils.test_a161_sr_diag_k248 utils.test_a161_sr_diag_k248_delivery \
  utils.test_a161_scalar_anchor utils.test_a161_scalar_anchor_delivery utils.test_a161_imagenet \
  utils.test_shared_prefix_feedback utils.test_shared_prefix_feedback_runtime \
  utils.test_equal_nfe_feedback utils.test_equal_nfe_feedback_runtime \
  utils.test_equal_nfe_feedback_r1 utils.test_equal_nfe_feedback_r2 utils.test_equal_nfe_feedback_r3 \
  utils.test_linear_adjoint_autograd_guard utils.test_noise_signal_shrink \
  utils.test_paper_clock_alignment utils.test_paper_clock_runtime utils.test_a153_depth_transfer
```

重新执行的测试覆盖真实 CPU sampler 四臂、模拟目标设备边界、离线账本、隔离 Git 祖先与代理回退、白名单、并发重试和退出码。三份 Bash 主体与内部预览逐文件执行 `bash -n`。

另以内容一致的候选执行代码 `7194a6367144253a0a853e37058b5b99b022732f` 直接运行 [v1 核验报告中的缺资产预检命令](implementation_verification_v1.md)。目录为 `/tmp/a161-k248-v2-negative.ZXCtaPBH`。实际退出 1，`status.json` 与 `summary.json` 都为 `incomplete`，阶段 `cpu_preflight`，0/10、0F/0B。缺文件发生在算子入口前，CPU 和目标离线成本均登记为零下界。日志没有进入目标准入。

当前缺少服务器上的固定 ImageNet 输入、checkpoint、完整 P0 观测与真实目标设备。ImageNet GPU 读数和本版线上同步待正式运行，保留发布前双评审闸门。 [内部预览生成方案](ubuntu_command_draft_v2.md)
