---
任务: A162 标量锚定低维对角 CPU 核验
角色: 测测 / 原生 Codex
版本: v1
日期: 2026-12-10
来源分类: GitHub 归档 | 本地派生 | 实验方案
未决项: 独立初评、方向把控及真资产/真机画质实测
---

# A162 机制与实现核验

## 代码和归档身份

| 对照 | 可证实的实现 | 证据范围 |
| --- | --- | --- |
| A89 `diagonal_feedback.py` | Haar 一级四个互斥子带。以 `z_b=γ_b||P_bq||` 拟合原 `ωr`，枚举 ≤16 个非负活动面并校验 KKT；在并列解中用图像修正距离贴近标量。没有统一 Gram ridge 或单带相对上限。 | [A89 实现](../../utils/diagonal_feedback.py) |
| A90 `aligned_diagonal_feedback.py` | 可选原 db4 的 Mallat 布局，薄 QR 后调 SciPy NNLS，通过对偶乘子限制图像校正的总范数。 | [A90 实现](../../utils/aligned_diagonal_feedback.py) |
| A161d `f2474b64994c49cb082e5803301c6381aa3582ef` | P0 共享前缀，保留原标量。普通 K1 从 `p₀=γ Wq` 出发，对 `½||M(H(clean+Wᵀp/a)−H(clean))−ωr||²` 做一次最速下降，梯度由原生精确伴随和 DWT 得出，再单方向精确线搜索。系数支撑为 `Wq!=0`，观测掩模另行用于残差与拉回的散布，绝大多数实数系数可独立更新，最多 3×256²。无幅度/符号约束、无全局收敛声明。该提交的锚定 K1 对比臂另有曲率阻尼及图像相对半径 .5，保留原标量，并检查候选实际代理。 | [K1 原始更新](../../utils/equal_nfe_feedback_runtime.py)、[A161d 源](https://github.com/lzy75/ZAPS/commit/f2474b64994c49cb082e5803301c6381aa3582ef) |
| A161 K2/K4/K8 `638eb6262aeb3a992d431f02f2ac83df8877df37` | ImageNet 无掩模 SR 和固定 `Wq!=0` 支撑上的同类物理最速下降。按当前残差能量直接定物理 ω，即使原单射线响应能量过小导致标量规则未解析也可有正目标。每次检查投影梯度，按 `||g_k||/||g_0||≤.01` 停止，否则最多 K 次，严格实际代理下降才接收。K=1 在标准已解析非零目标下可与旧 K1 首步对齐。 | [深度更新](../../utils/a161_sr_diag_k248.py)、[计数修复](https://github.com/lzy75/ZAPS/commit/638eb6262aeb3a992d431f02f2ac83df8877df37) |
| A161 SR 深度 `d45f18e4d7aa047751ce8f7cac606c771b31904a` | 这是 results/latest-sync 的归档提交。固定批次 10/10 完成，3900F、130 次优化反传。K2、K4 各 290 个非零目标点耗尽 2/4 步，K8 290 个达到梯度标准（6 步 29 个，7 步 261 个），每臂另有 10 个零目标点。K8 更接近该代理的驻点，PSNR/SSIM/LPIPS 相对标量均更差。 | [固定批次摘要](https://github.com/lzy75/ZAPS/blob/d45f18e4d7aa047751ce8f7cac606c771b31904a/synced_results/diag_a161_sr_diag_k248/20261210T075427Z-afXTx3lC/SUMMARY.txt) |

A161d 的 ImageNet SR 未约束 K1 对标量的配对平均为 −0.48460 dB、−0.04519 SSIM、+0.01147 LPIPS。A114 的 ImageNet 运动 K1 对标量为 +0.63997 dB、+0.03352 SSIM、−0.04682 LPIPS。两组各有十个同协议的父研究内部对照，原始指标和观测来源在固定表。历史 SR 恶化可以与观测零空间、响应弱辨识、掩模支撑和后续轨迹变化相容，现有归档不能把这些因素单独指定为原因。候选的低维约束只检验受控改动。 [逐图历史来源](paired_reference_v1.json)

## 256×256 原生 CPU 算子

本机 ARM CPU、Torch 2.6.0，seed 162。真实 ImageNet/FFHQ 算子实例，输入是固定白噪声、常量和合成纹理拉回，后者经本宿主原生映射及固定 db4 系数调制构造。未使用模型、真图或学习轨迹。完整列范数、谱、条件、边界读数和重建误差进入 JSON。 [逐项数值](operator_gram_v1.json)

| 宿主和算子，合成原生拉回 | Haar4 的最大有效相关 / 有效秩 / Gram 条件 | db4 十子带 | db4 四尺度 |
| --- | --- | --- | --- |
| ImageNet SR4 | .822 / 1.00 / 8.82e7 | .525 / 1.01 / r=9/10 | .511 / 1.01 / 4.28e5 |
| FFHQ SR4 | .810 / 1.00 / 9.24e7 | .490 / 1.01 / r=9/10 | .476 / 1.01 / 3.62e5 |
| 两宿主 Gaussian | .983 / 1.00 / r=3/4 | .331 / 1.00 / r=8/10 | .306 / 1.00 / 1.80e7 |
| 两宿主 Motion | .492 / 1.00 / 4.93e4 | .637 / 1.07 / 6.48e4 | .531 / 1.07 / 4.64e3 |

有效秩为 `tr(G)^2/tr(G²)`，数值秩用相对最大特征值 1e−8 门槛。相关性表排除响应模长低于峰值 1e−3 的列，完整列信息在 JSON。白噪声方向中四尺度 Gram 条件为 SR 68.8、高斯 1.06e3、运动 1.72，说明合成状态方向本身显著影响可辨识度。合成拉回上的 SR Haar 有 1 个近零响应，十子带有 2 个，四尺度无此阈值下的近零。高斯三种结构近零数依次 1、5、1。运动该方向无列落入阈值，仍有显著谱不均衡。四尺度改善两种 SR 的原始条件，同时高斯仍高度病态，故候选对共享 Gram 加统一 ridge。

- SR4 的角点与中心脉冲质量均为 .0625，常数角点 1，符合该 cubic Resizer 的边界。ImageNet 的原映射与精确伴随一致到相对 4.73e−8；FFHQ 历史 bicubic 映射相对精确伴随约差 15.8，使用同一个真实 H，但 q 的拉回不同。各真实精确伴随双线性相对误差小于 1.4e−9。
- 高斯和运动为真实 61×61 零填充算子。中心脉冲质量约 1。高斯角点脉冲与常数角点约 .32091，运动约 .45536 和 .54444，反映核非中心对称，伴随需翻核。原 DPS motion kernel 用 seed 0 重生的 .npy SHA-256 与 A114 文件固定值完全一致。
- 真零与近零有不同含义。常量的 Haar 三个细节列在输入和输出上均逐元素为零。白噪声和合成拉回各带没有发现非零输入带经本机 H 后逐元素全零。SR 另以实际 64×256 单轴权重证明存在 192 维数学零空间。投影得到的非零二维输入实测 `||Hq||/||q||` 为 FP64 3.18e−17、FP32 9.70e−9，属于数学零空间方向的有限精度残留。两种模糊的弱列是实际非零；零填充边界令周期小波频带与观测边界不同，不能从频率抑制直接断言严格零空间。
- Haar 与 db4 10/4 组在 256×256 原生诊断中最大相对分解误差 1.21e−6。独立测试检查打包支撑无遗漏/重叠、非方形合法输入保形及组间近似正交。原生 FFT 实现需要每级至少 8 个采样，以容纳 db4 滤波器长度，因此生产 level 3 模块以边长至少 32 的整数兼容输入为前提。

## 有限精度与预算核对

A162 的四维偏移控制由 Cholesky + SciPy BVLS 求盒约束。正则负责弱识别方向，逐带共享物理幅值尺度。标量分支在锚点保持精确 FP32 原更新，导数仍为原标量直通。真零响应维固定回锚，恢复的 LL3 列在测量总和的 FP32 舍入包络内也按零处理。正锚定后若系统仍数值异常、分解误差过大或已测候选代理未下降，原样返回标量。每时点已接收的目标与惩罚在同一实际 H 下审核，报告只据此陈述观测目标与相对成本。

本机数值回归覆盖纯数组病态和盒约束、掩模、零/数值退化、实际下降的预算、保形/重建、原生 Resizer 与两类真实模糊、与 A161 共同前缀的三臂实际计数、同观测/初值/RNG、生产资源门控仿真、历史文件哈希、配对报告、归档 HTTP/1.1 回退/竞态/不可覆盖/退出状态。完整测试统计见末尾。

## 评审与发布边界

审阅了共享 ZAPS 根规则、实验目录规则、本机个人 PackyAPI 路由规则与测测评审清单。本阶段仅用本机 Codex 会话与 CPU，未调用其他模型网关。专用分支为 `lzy75/a162-anchored-subband`。旧分支和共享工作树只读。A162 编号与本机现有卡片、Git refs 和结果树无冲突。

发布时应在 3–5 行内完成代理清理、进入 `/home/lzy/ZAPS`、由固定远端分支取回完整 SHA 并显式核验、创建新 detached worktree 和新 run 目录、设置一张卡后执行入口并打印摘要。当前只核验入口、资源门槛和隔离归档替身。双评后再锁定对外 SHA 和命令。真实 ImageNet、权重、LPIPS 资产和 A114 `y.pt` 在本机缺失，Ubuntu 内容指纹及 GPU 质量待实测。

CPU 诊断复算：

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=projects:. python -m utils.diag_a162_operator_gram --output /tmp/a162-operator-gram.json
```

## 本机复验记录

- 相关回归套件 88/88。最终实现追加覆盖 FFHQ 原生映射后，A162 数值和旧预检接口复跑 12/12。测试环境隐藏 CUDA，资源和传输案例为隔离替身。
- 同一三步采样替身，以下为实际计数。每臂 3 次 denoiser 前向和 1 次优化反传，额外得分 VJP/JVP 为 0。所有病例的九轮前缀为 27 次前向，三个子带步均通过实际代理下降。

| 原生算子 | 标量 H | 候选 H | 候选 Ht / 原映射 / 物理 VJP，与标量相同 |
| --- | ---: | ---: | --- |
| ImageNet SR4 | 10 | 22 | 3 / 0 / 3 |
| ImageNet Motion | 10 | 22 | 3 / 0 / 0 |
| ImageNet Gaussian | 10 | 22 | 3 / 0 / 0 |
| FFHQ SR4 | 10 | 22 | 0 / 3 / 0 |

256×256 的真实 ImageNet Resizer 单步直接测试实记候选 7H、0 Ht（其中包含原残差 H），实际带罚代理通过下降门控。生产 Python 入口用本机完整候选 SHA 与故意缺失的图像目录进行负向演练，CPU 准入返回 1，生成 `incomplete 0/20` 摘要、状态、JSON 与仅有表头的 CSV。隔离 Git 归档回归覆盖两条 SSH 都失败之后的 HTTP/1.1、并发追加重试、白名单、幂等重发、拒绝原路径覆盖、同步失败不改变实验退出码。

复跑相关回归：

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=projects:. python -m unittest \
  utils.test_a162_anchored_subband utils.test_a162_anchored_subband_delivery \
  utils.test_a161_scalar_anchor utils.test_a161_scalar_anchor_delivery utils.test_a161_imagenet \
  utils.test_a161_sr_diag_k248 utils.test_a161_sr_diag_k248_delivery \
  utils.test_diagonal_feedback utils.test_diagonal_feedback_runtime \
  utils.test_aligned_diagonal_feedback utils.test_aligned_diagonal_feedback_runtime
```

算子 Gram JSON SHA-256 `86fafa84b16390af015090780b00ea2ee6ca27adac6cdcbdd211b6e8de81e468`。冻结逐图历史表 SHA-256 `fc7913075b1e40ec13eb1413c9a05a5975adfa5d1eac5110c297b825d18e6e2f`。
