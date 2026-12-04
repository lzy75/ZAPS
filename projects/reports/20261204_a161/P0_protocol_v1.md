---
任务: A161 P0 ImageNet 补洞和 4× 超分
版本: v1
日期: 2026-12-04
状态: 实现与本地 CPU 证据，待独立复核及方向审查
来源: 实验方案、固定 GitHub 归档、本地派生
---

# A161 P0 协议与复核记录

P0 填表 1 的 ImageNet 随机补洞与 4× 超分，共六个方法格。两任务各使用 A114 的十个固定 ImageNet 256×256 PNG，00000–00009。按 A114 文件 SHA-256 逐图核验；不是论文原始千图基准。加载沿用 `load_image_as_tensor`，转 RGB，在已经是 256×256 的文件上调用同尺寸 Lanczos 路径。模型为 A114 ImageNet unconditional 256×256 FP32，权重 SHA-256 `a37c32fffd316cd494cf3f35b339936debdc1576dad13fe57c42399a5dbc78b1`。服务端独立 `guided_diffusion` 的四个模型源文件按 A62 同路径归档指纹核验，A114 归档本身没有这些外部库的逐文件指纹。

| 协议 | 随机补洞 | 4× 超分 |
| --- | --- | --- |
| H | 原生共享 RGB 的逐像素二值掩膜，保留 `rand >= .7`，缺失概率 .7，无方块 | DPS Resizer 的默认可分离三次核，尺度 .25，抗锯齿，中心坐标，重复边像素的对称镜像索引 |
| 原生引导回投影、闭式求解伴随 | 都为同一掩膜乘法 | 都为同一个 DPS Resizer 的精确转置，由物理 autograd VJP 计算 |
| ζ 初值 | .1 | .1 |
| 掩膜 / 噪声种子 | 2001000+图号 / 201000+图号 | 无 / 1000+图号 |
| 有效 M | 保留像素计数 ×3，实际数及掩膜 SHA-256 逐图输出 | 3×64×64 = 12288 |
| 观测张量 | 1×3×256×256；包含全尺寸加性噪声，原生 ZAPS 的 MSE 口径不变，闭式臂只用可见 RGB 坐标 | 1×3×64×64 |

- **本地 ImageNet SR 已跑参考。** 归档 `d2c8122086db7e05ecd00a94c01d2915e6125f3c` 的 `imagenet_20261008_172549/run.json` 指定 scale=4、`sr_transpose=exact`、ζ=.1、模型域 σ=.05。可得的 `b626296542a54adb248de6dab29d032aabe4b89f` 源码中本算子和 DPS Resizer 与本工作树字节相同。该记录标注历史 checkout dirty，算子口径另以已提交实现和目标机伴随/反传门控共同确认。A102 FFHQ SR 使用的 `legacy_bicubic` 是另一个回投影口径。
- **补洞口径和新增种子。** A102 的 `shrink_multitask_runtime.make_operator`、`diag_equal_nfe_feedback.observation` 和三臂原始函数给出 70% 随机丢弃、单通道共享掩膜、自伴随、全尺寸加噪及闭式臂有效观测的定义。A64 的 ImageNet 本地路径 `paper_clock_alignment.cases` 和 A56 `diag_frozen_direction_transfer` 使用上述掩膜和分任务种子公式。A64 的相关历史任务使用 unit-domain 包装和既有观测，本次沿 A114 用模型域 σ=.05、无额外仿射缩放。A161 在 CPU 用两个独立 FP32 Torch 生成器冻结新观测、掩膜及噪声，记录各自张量 SHA-256 和生成环境。这是新建观测，历史 CUDA 掩膜与噪声的字节不作为匹配目标。
- **共同学习与方法身份。** D=.2、db4 level 3、Adam lr=.001、DDPM η=1 固定方差、15/10/5 的实际 30 点、FP32 IEEE，重建种子 1000+图号。直接调用 A114 原有 `shared_prefix_feedback_runtime.train_prefix` 与 `run_suffix`。第十轮原生 ZAPS、原收缩闭式标量、同目标原闭式对角三臂各自执行优化倒传，评价该次更新前已生成的图。继承原生支持 `DWT(q)!=0`、原直通桥和零梯度、零曲率回退。逐点验证原 shrinkage 及闭式下降；共同观测、初始潜变量、Adam 共享状态和末 RNG 只配对一次。真值供冻结观测、物理预检和离线评分。
- **归档回归。** A114 完成 20/20，归档 `3ddd77f04d01622b58ef409702f9abd7ba50bfcf`，执行 `45ca676dc4a91ed4f1fb9761fe714fcc10167497`。证据 JSON 保存 plan、summary、高斯和运动 00000 run、首点、追踪、权重和逐图 SHA。预检核验十图、A114 两个归档 probe 的 270/9 和 30/1 调用序列、首点原始算术、三臂指标及方法实现源文件字节一致性。回归使用固定存档和本地合成 score CPU 路径，成本 0 个真实 denoiser 前向。若复核要求再做固定图模型重放，先从归档记录路径读回 00000 的原始 `y.pt`（GitHub 仅有观测 PNG 与原张量文件哈希）及 A102 运动核，核验 SHA 后单独建回归 run；两例三臂额外 720F/24B。
- **成本。** 联合 7200F/240B，每任务 3600F/120B，每个原方法等效 300F/10B，0 score-input VJP/JVP。记录 H、Hᵀ、Resizer 内部前向、独立调用的物理 VJP、DWT 和离线指标用时。优化器倒传图内通过 H 与 Hᵀ 的渲染物理运算计入该倒传本身，Resizer 内部前向仍计数。CPU 与目标卡精确伴随/反向门控开销另记录；预检不调用真实 denoiser。每张图有 GPU 进程采样及设备信息。
- **判定和交付。** 各任务十图独立，分别报告标量减原生、方向减标量、方向减原生，使用未舍入的 PSNR、SSIM、LPIPS 和 raw MSE。平均 ΔPSNR ≥ .10 dB、至少 7/10 PSNR 严格胜、平均 ΔSSIM ≥0、平均 ΔLPIPS ≤0 是质量联合门槛；十图、精确伴随、预算、配对、有限输出过门即保留该组指标。分析产物包括 `resolved_config.json`、`gate.json`、`status.json`、`absolute.csv`、`paired.csv`、`summary.json`、`SUMMARY.txt`、日志及逐图记录。任何失败保留成本及证据。全部产物进入新 run 目录。

## 本地验证边界

- CPU 测试在 Torch 2.6.0 运行了实际 256×256 物理算子门控与 32×32 三臂完整共享前缀循环，后者使用合成 score 和指标桩。验证独立种子、有效观测数、旧回投影拒绝、权重/图像 SHA 拒绝、原收缩约束、联合计数、终点配对和负结果的入表门槛。
- 目标 Ubuntu CPU 预检需要真实 A114 十图、固定 ImageNet 权重、固定 `guided_diffusion`、已缓存 AlexNet 骨干及 LPIPS Alex 校准。缺文件、SHA 不符、模型依赖漂移或门控失败均中止并记录。预检核验真实文件、全十图观测、精确 Hᵀ 数值、LPIPS 现有缓存及有限指标，然后生产进程在实际绑定的目标卡重新核验 Hᵀ 和 CPU 预检的观测均值。Mac 检查到缺目标权重，未通过真实资产门控。GPU 由用户操作，P1/P2 另案。
