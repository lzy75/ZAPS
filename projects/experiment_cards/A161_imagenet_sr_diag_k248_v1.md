---
任务: A161 ImageNet 4× 超分的标准物理对角深度
角色: 测测 / 原生 Codex
版本: v1
日期: 2026-12-10
上一版: 无
输入: A161d f2474b64994c49cb082e5803301c6381aa3582ef 与 P0 e87e714d248b6ecb9594c745416c5fe967f31570
来源分类: GitHub 归档 | 本地派生 | 实验方案
相对上一版的改动: 首次冻结 scalar 与标准物理对角 K2/K4/K8 的设计
未决项: 测测独立初评、鞭鞭方向把控及 Ubuntu 实行
状态: 草稿
---

# A161 ImageNet 4× 超分标准物理对角深度

## 问题与参照

在 A161d 的 ImageNet 超分设置检验多做几步无锚定的物理对角更新能否弥合标量差距，并通过三指标联合首筛。

主假设是至少一个 K 臂相对本批 scalar 的平均 ΔPSNR ≥ +0.10 dB、严格 PSNR 胜 ≥ 7/10、平均 ΔSSIM ≥ 0 且平均 ΔLPIPS ≤ 0。如果十图均通过一致性门控却没有任何 K 满足全部条件，本面板否定这项假设。如果代理下降但终局质量仍落后，保留负例并报告代价。K 间配对描述本面板随深度增加的变化。

A161d 的 `sr` preset 在 RTX 3090 完成 20/20。ImageNet 原 K1 相对 scalar 的均值差为 −0.48460 dB、−0.045194 SSIM、+0.011465 LPIPS。锚定 K1 相对 scalar 为 −0.40621 dB、−0.038019 SSIM、+0.005769 LPIPS。锚定 K1 相对原 K1 有所回升，两个方向臂在该 ImageNet 面板三项均值都落后标量。公开结果可跨批核对观测指纹、指标和协议，缺少逐图共享前缀及最终 RNG 指纹。旧数字只交代发起本实验的依据。 [A161d 固定归档](https://github.com/lzy75/ZAPS/tree/511b61a134435d5941e4975aa31b22eb025893f3/synced_results/diag_a161_scalar_anchor/20261209T141111Z-Z755KBWI)

本候选以 `f2474b64994c49cb082e5803301c6381aa3582ef` 为直接父提交。其祖先 P0 `e87e714d248b6ecb9594c745416c5fe967f31570` 把重复伴随失败传播到 SR 准入门，A161d 在其上增加已实跑的设备核验、配对方案与发布流程。新入口沿用 A161d 的 P0 驱动。历史首图 scalar 参考取自 A161d 已运行的逐图 CSV。 [A161d 配对输入](../reports/20261209_a161_anchor/paired_inputs_v1.json)

## 固定条件

- 只使用 A161d 复用面板 ImageNet `00000–00009`，256×256 RGB，ZAPS 4× SR，σ=0.05 在模型域添加。逐图、checkpoint、guided_diffusion 库与 LPIPS 权重走原预检。checkpoint SHA-256 为 `a37c32fffd316cd494cf3f35b339936debdc1576dad13fe57c42399a5dbc78b1`。
- 观测为 $y=Hx_\mathrm{GT}+0.05\epsilon$。噪声由独立 CPU FP32 Generator 生成，观测 seed 和采样 seed 均取 `1000+image_id`。P0 观测存在时沿用原张量并逐项核验，兼容的重建须通过可用 P0 指纹与固定 A161d 十个 $y$ SHA-256 门。观测无 mask，测量数为 $3\times64\times64$。 [A161d 观测指纹](../reports/20261210_a161_sr_diag_k248/observation_fingerprints_v1.json)
- 固定 guided_diffusion ImageNet FP32、LEGACY_IEEE、线性 β、1,000 时间刻度、[15,10,5] 整数时间表、原 DDPM、η=1、Tweedie clamp [−1,1]。db4 level 3，ζ₀=0.1，D₀=0.2，Adam lr=0.001 与原默认 betas/eps，MSE mean，联合梯度范数裁剪 1，ζ 下限 $10^{-6}$。
- 每图共享原生九轮 270F/9B 和一份 Adam 状态、ζ/D、噪声 latent、时间表及 CPU 与 CUDA RNG。四臂以图号取模轮转，各从共享前缀重新恢复。入场逐值核查，逐臂核验首步标量 Gram 与末端 CPU/CUDA RNG。目标算子、latent、模型、DWT 与 Adam moments 同设备，非 capturable 的 Adam step 在 CPU。各臂各跑一次第十轮 30F/1B，评价该轮输出。
- 保留旧 CPU、目标设备和重复伴随门。每张图核对 CPU 与目标 Resizer 响应，目标首图核验精确伴随，十图各做四次 FP32 伴随复算。首图 scalar 复播沿用 0.002 dB、0.0002 SSIM/LPIPS、$2\times10^{-6}$ raw MSE 的误差上限。

## 唯一变量与物理定义

在第十轮每个状态，scalar 使用 A161d 原闭式噪声修正收缩 $\omega=\max(0,1-m\sigma^2/\|r\|^2)$，沿原生方向 $q$ 返回 $\gamma q$，其中 $\gamma=\omega\max(0,\langle r,Lq\rangle)/\|Lq\|^2$。$r=y-Hx_\mathrm{clean}$，$s=\max(\sqrt{\bar\alpha_t},10^{-8})$，$L=H/s$。退化 Gram 沿用原标量零解。$H$ 是 DPS 四倍缩小 Resizer 的抗混叠三次核和对称边缘反射，$H^\top$ 是同一 Resizer 的精确线性伴随。

三个 K 臂各自在当前状态冻结 $r,q,s,\omega$ 与 db4 支撑 $M=\mathbf{1}_{Wq\ne0}$，从 $p_0=\gamma Wq$ 起步并最小化 $J(p)=\tfrac12\|A p-\omega r\|_2^2$，其中 $A=H W^\top M/s$。每步使用 $g=MWH^\top(Ap-\omega r)/s$，以 $\eta=\|g\|^2/\|Ag\|^2$ 更新 $p\leftarrow M(p-\eta g)$。

沿用 A161d 的 FP32 响应表示 `H(clean+delta/s)-H(clean)` 和 FP64 点积累加。每个候选经一次实际 Resizer 重算，验收后返回 $W^\top p$。原生 $q$ 的 straight-through 反传保留，`delta+(q-q.detach())` 使前向实际使用验收后的校正。A161d 锚定版的首步带 `0.1 max(c_g,c_q)` 阻尼及 0.5 半径限制，拒绝时回到精确标量。本次标准物理对角以闭式标量作初始化并持续精确线搜索，阻尼为零，更新半径无约束，使用整个末轮。GT 只用于固定观测构造、算子校验和离线评价。

### 短路、数值检查与终态

- 零目标且 γ=0 时直接返回零，记录 `zero_target` 并保留已付的标量 Gram 开销。γ=0 而目标非零时继续求解。空支撑记 `empty_support`。初始投影梯度严格为零记 `zero_initial_gradient`。
- 每次接受更新后复用实际观测误差，通过下一次伴随验证更新后的梯度。若 $\|g_k\|/\|g_0\|\le0.01$，记 `criterion_met`。到达 K 时仍实际测该比值，未达阈值记 `budget_exhausted`。K 是最大接受更新数。预算耗尽只说明此比值门槛未达到。
- 零曲率、候选未改变、容差内目标持平或微升分别记 `zero_curvature`、`unchanged_candidate`、`no_proxy_decrease`，保留当前已验收解和已发生的调用。非有限值或目标上升超出 $128\epsilon_\mathrm{FP32}\max(1,J)$ 硬失败。门控失败中止批次，保留已完成的配对及失败时的阶段与累计成本。

## 成本与读数

| 单图阶段 | 模型 F/B | H | 精确 Hᵀ / 显式物理 VJP | Resizer 后端 F | W / Wᵀ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 共享前缀九轮 | 270/9 | 279 | 270 | 810 | 270/270 |
| scalar 末轮 | 30/1 | 91 | 30 | 150 | 30/30 |
| K2 末轮上限 | 30/1 | 241 | 120 | 390 | 150/180 |
| K4 末轮上限 | 30/1 | 361 | 180 | 570 | 210/300 |
| K8 末轮上限 | 30/1 | 601 | 300 | 930 | 330/540 |

每个末轮含 30 个状态和一次终端 loss H。K 臂每状态有 3 次共同 H（原生 clean、Gram clean 与 Gram response）和 1 次共同 Hᵀ。另计初始代理 H、梯度 Hᵀ、线探测 H 和候选验收 H，按实际执行记账。Resizer 后端还含每次 Hᵀ 的后端 F、每轮 29 次原生可微伴随在优化器反传中的重放。每轮前缀为 31 H、30 Hᵀ、90 后端 F、30 分析与 30 合成。CPU 与目标验证调用归入各自的 gate。

全批上限 3,900F、130B、15,730 H、9,000 Hᵀ/显式物理 VJP、28,500 Resizer 后端 F。每个独立方法等效 300F/10B。score-input VJP/JVP 必须为零。归档每图及各臂的实际更新、终态、线探测、候选探测、共享前缀和末轮同步墙钟、各臂物理算子调用合计。

RTX 3090 估计 **14–18 分钟**，从 CPU 预检到实验摘要，另计 Git 网络和设备排队。历史 A161d ImageNet 十图 case 墙钟合计 712.00 s，平均前缀 51.14 s，scalar/K1/锚定 K1 末轮分别为 5.98/6.19/6.28 s。按新增一轮十图约 62 s、CPU 预检及其他启动开销约 40 s，按 K1 成本计算约 13.6 分钟。为 K2/K4/K8 的额外 H/Hᵀ、候选验收和 GPU 标量同步预留时间。短路比例与设备负载会影响实际墙钟。

## 判定与归档

主报告给出四臂的 PSNR/SSIM/LPIPS 均值与六个两两配对。胜、平、负以原始浮点差严格判定，LPIPS 越低越好。各指标列方向最差图及原始差值，另附 raw MSE、带噪观测的物理 RMSE 和平均及中位同步墙钟。PSNR/SSIM 按历史 uint8 口径，LPIPS 为 CPU Alex v0.1。按图配对重采样 10,000 次，seed 161，报告样本内 95% 描述区间。十图为复用面板，结论限于当前 ImageNet 超分协议。

| 结果 | 判定 | 后续 |
| --- | --- | --- |
| 通过联合首筛 | 至少一个 K 满足四项质量门槛，单列秒数、物理 VJP 和最差图 | 比较通过臂的质量与成本。独立留出验证另立任务 |
| 未通过联合首筛 | 完成全部十对，所有 K 均至少一项未达门槛 | 保留负例和代理/质量错位，沿用预定 stop 和时段 |
| 结果接近 | 小差值、区间宽、指标方向冲突，或 K 臂主要触发同一提前终态 | 如实报告严格胜平负、区间和实际费用 |
| 门控失败 | 资产、首图复播、配对、物理或计数失败 | 保留失败阶段与累计开销，用全新 run ID 修复复核 |

服务器结果根目录 `/data0/lzy/ZAPS-results/diag_a161_sr_diag_k248`，每次分配新目录。实验结束展示 `SUMMARY.txt`，同步白名单仅含 `SUMMARY.txt`、`summary.json`、`paired_per_image.csv` 与 `00000` 的四张指定重建 PNG。推送失败留下本地结果与 `sync.log`，实验退出码保持。观测张量、前缀、逐状态 trace 和完整日志保存在服务器。

## 评审记录

- 测测独立初评待填写，由新会话按清单核验。
- 鞭鞭方向把控待填写，顺序在独立初评之后。
- 目前为本地候选草案。Ubuntu 命令以两项评审完成后的固定整 SHA 生成。
