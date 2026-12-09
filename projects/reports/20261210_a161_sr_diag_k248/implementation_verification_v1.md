---
任务: A161 ImageNet SR4 标准物理对角实现核验
角色: 测测 / 原生 Codex
版本: v1
日期: 2026-12-10
上一版: 无
输入: A161d f2474b64994c49cb082e5803301c6381aa3582ef 与归档 511b61a134435d5941e4975aa31b22eb025893f3
来源分类: GitHub 归档 | 本地派生 | 实验方案
相对上一版的改动: 核验四臂实现、物理成本、启动及同步
未决项: 双评审和真资产 Ubuntu 实验
状态: 候选实现 CPU 验证完成
---

# A161 ImageNet SR4 深度候选验证

## 身份与输入

- 本地专用分支 `lzy75/a161-sr-diag-k248` 的实现以整 SHA `f2474b64994c49cb082e5803301c6381aa3582ef` 为直接父提交。Git 验证 `e87e714d248b6ecb9594c745416c5fe967f31570` 是该父提交祖先。P0 该次变更负责传播 SR 重复伴随失败。旧 `11043b2a3049fbc175f2feec28e9326f034c2c9d` 不在继承链上，其诊断外壳未参与。
- 通过固定 GitHub 归档下载的 `summary.json` 和 `paired_per_image.csv` 与本地归档副本逐字节一致。汇总记录执行 SHA 为 `f2474b64…`、RTX 3090、`complete`，运行编号 `20261209T141111Z-Z755KBWI`。CSV SHA-256 为 `4524662aa9abb1a79646cdd2007b24f4321a18a6a2db6f0f91299ed6b448a84a`。十个历史观测哈希及首图 scalar 指标与新指纹文件逐值一致。历史归档缺少严格的跨批逐图前缀和 RNG 指纹，故计算面板仅含四臂。 [固定归档](https://github.com/lzy75/ZAPS/tree/511b61a134435d5941e4975aa31b22eb025893f3/synced_results/diag_a161_scalar_anchor/20261209T141111Z-Z755KBWI)

## 本地执行

Python 3.11.15，PyTorch 2.6.0，macOS arm64，`torch.version.cuda=None`。从仓库根运行以下 CPU 套件，退出 **0**，`Ran 86 tests in 48.896s`，`OK`。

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

| 验证项 | 本地实际结果 |
| --- | --- |
| 物理定义 | 实 Resizer 与 level-3 db4 的显式投影梯度与 autograd 一致，测试阈值为相对误差小于 2e−6。解析线性算子上第一步与 A161d 非锚定 K1 核逐值相同，K2/K4/K8 检查支撑、代理、精确前向及原生反传 |
| 短路和计数 | 实 Resizer hook 的独立测数与逐状态账本相符。检验零目标、γ=0 但目标非零、零初梯度、零曲率、浮点无进展、最后一步满足阈值和预算耗尽 |
| 配对及设备 | 实 CPU 原生前缀和四臂后缀、CPU/meta 算子与缓存设备检查、Adam moment 搬移边界、模拟 CUDA RNG 独立恢复和漂移拒绝均通过。测试没有申请 CUDA |
| 准入与读出 | 模拟父观测指纹错配拒绝、固定配置贯通、目标准入失败汇总、逐图 CSV 和部分配对的报告。继承的 A161d 首图 replay、伴随闸门和原有 preset 回归随套件执行 |
| 投递 | 隔离 Git 仓库通过本地无网缓存、浅历史恢复、SSH 22→443→HTTPS、错误 SHA 拒绝、并发非快进重试及幂等测试。裸 Git 对象树严格等于允许路径，拒绝同 run ID 覆写，排除未授权 PNG、张量、日志与 symlink |
| 退出状态 | 模拟 CPU 预检失败退出 17 且未进入 GPU 命令。模拟目标阶段退出 42，归档失败后仍退出 42，独立归档失败留下警告。三个 Bash 主体通过逐文件 `bash -n` |

另用候选代码 `3ceb0569f1add0751d30de644987cd69d40603c3` 的真实 Bash/Python 入口运行失败回归。该提交与最终本地候选的执行代码相同。

```bash
run_dir=$(mktemp -d /tmp/a161-k248-negative-preflight.XXXXXXXX)
pin=$(git rev-parse HEAD)
A161_SR_DEPTH_MODE=preflight A161_SR_DEPTH_SYNC=0 \
  A161_ANCHOR_PYTHON=/tmp/zaps-anchored-cpu/bin/python \
  A161_ANCHOR_IMAGENET_DIR="$run_dir/missing-imagenet" \
  bash projects/run_a161_sr_diag_k248.sh "$run_dir" "$pin"
```

实际目录 `/tmp/a161-k248-negative-preflight.OoBNDqAq`，退出 **1**。`status.json` 和 `summary.json` 均为 `incomplete`，失败阶段 `cpu_preflight`，缺少指定的 `00000.png`。可打印摘要记录 0/10、0F/0B，日志没有进入目标设备准入。

## 证据边界

本机缺少服务器的十张已固定 ImageNet PNG、ImageNet checkpoint 和 P0 的原始运行张量。目标预检、真机配对、质量、各阶段实测时钟及新协议的线上同步均待实际运行。旧 RTX 3090 上的实跑及同步归档只覆盖 A161d。此候选保持本地，按卡片顺序由测测新会话初评与鞭鞭把关。

变更登记 2026-12-10 · 原生 Codex · 本独立工作树新增 A161 ImageNet SR 深度卡、诊断、启动与验证 · 补超分标量差距的深度证据。共享协作看板和协作日志由协调方持有。
