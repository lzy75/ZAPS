---
任务: A164 · 对角乘子一步物理优化 (alpha_k1) · 版本: v1 · 日期: 2026-12-11
来源分类: 实验方案 | 本地派生
状态: 待真机执行
---

# A164 · ImageNet 4× 超分与运动去模糊对角乘子一步物理优化（`alpha_k1`）

## 假设与固定条件

以对角步长乘子 $\alpha$（令 $p(\alpha) = \alpha \odot c$，锚点 $\alpha_0 = \gamma_t \mathbf{1}$）为优化变量的一步精确线搜索更新，相比直接逐系数梯度更新（原 K1），对零或弱小波系数自然衰减、避免系数空间跨支撑扰动，从而在 ImageNet 4× 超分上修复原 K1 退化，同时在 ImageNet 运动去模糊上保留逐系数收益。

- 基座 `524c22361b918db4cb9a35e53f431544b913cff1`（A163 发布提交），祖先 `c5d59448315d161f0ad01685989aec03d4a36b6b`（A162 发布提交）。完全复用 A163/A162 的两格冻结协议、共享 270F/9B 前缀、观测与 RNG、FP32、db4、Adam、模型权重、指标与资产准入。唯一变量为末轮 30 步的对角校准更新。
- 两格固定为 ImageNet 4× 超分（`00000–00009`）与 ImageNet 运动去模糊（`00000–00009`）。三臂 `scalar`、`K1`、`alpha_k1` 同一设备、共享前缀，每臂等价 300F/10B，20 例实计 7200F/240B，零新增 denoiser F、零新增 score-input VJP/JVP。

## 核心算法（`alpha_k1`）

保留原 $w_t$、$r_t$、闭式标量锚点 $p_0 = \gamma_t c$（$c = W q_t$）及原物理伴随梯度 $g = M W A^\top e / \sqrt{\bar\alpha_t}$（$e = A W^\top p_0 / \sqrt{\bar\alpha_t} - w_t r_t$）：

1. 归一化系数：$\tilde{c} = c / \max(\|c\|_\infty, 10^{-12})$（FP64 计算，消除 $\tilde{c}^2$ 下溢/溢出风险，且正标量缩放与精确线搜索 $\eta$ 严格抵消）。
2. 系数空间下降方向：$v = \tilde{c}^2 \odot g$（仅作用于非零支撑 $M$，满足 $\langle g, v \rangle = \|\tilde{c} \odot g\|_2^2 \ge 0$）。
3. 闭式精确线搜索步长：$\eta = \langle g, v \rangle / \|A W^\top v / \sqrt{\bar\alpha_t}\|_2^2$（FP64 点积，使用实际线性算子响应 $H(W^\top v / \sqrt{\bar\alpha_t})$）。
4. 候选更新：$p_1 = p_0 - \eta v$，$\delta = W^\top p_1$。
5. 安全回退：若 $\langle g, v \rangle \le 0$、曲率 $\|A v\|_2^2 \le 10^{-24}$、候选非有限、或实测 FP64 代理能量未严格低于 $\min(J(p_0), J(\gamma_t q_t))$，则精确回退标量 $\gamma_t q_t$。
6. 直通反传：复用 A163 候选的 $\gamma_t q_t$ 反传桥与前向精确值。

每尾臂最多 181 H（含末端损失）、固定 60 $H^\top$，不增加任何 $H^\top$ 或物理 VJP。额外记录单步代理降幅 `proxy_drop`、`relative_proxy_drop`、相对 $p_0$ 位移及回退次数。

## 发布与同步

分支 `lzy75/a164-alpha-diag-k1`，结果目录 `/data0/lzy/ZAPS-results/diag_a164_alpha_diag_k1`，同步目录 `synced_results/diag_a164_alpha_diag_k1/<run-id>`（自动追加推送 `origin/results/latest-sync` 白名单：`SUMMARY.txt`、`summary.json`、`paired_per_image.csv` 及两格首图三臂 PNG）。
