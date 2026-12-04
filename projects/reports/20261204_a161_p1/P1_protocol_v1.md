---
任务: A161 P1 两种去模糊的浅层深度
日期: 2026-12-04
状态: 本地实现和 CPU 复核候选
依据: A161_P1_deblur_depth_v2.md，SHA-256 0897954246c05803c6c822de1b3cb98ed477bde38edcb66783a3996fa1d55605
---

# A161 P1 去模糊运行口径

P1 独立分支以 A154 发布记录 `2a5932525c5933547c374c81c928bffcf9de15f6` 为基线。入口 `projects/run_a161_p1.sh` 在单一指定设备检查 6 GiB 可用显存后启动，不调度多卡。默认仅 CPU 预检。P0 分支、文件及 9 GiB 准入规则保持原样。

| 选择 | 两任务各自的正式方法 | 同批正式 F/score-input VJP | 00020 重放纯额外 F/VJP |
| --- | --- | ---: | ---: |
| `pigdm-k1` | SCALAR、K1 | 4000 / 4000 | 200 / 200 |
| `pigdm` | SCALAR、K1、K2、K8、K12 | 10000 / 10000 | 0 / 0 |
| `dps` | SCALAR、K1、K4、K8、K12 | 100000 / 100000 | 0 / 0 |

新 SCALAR 在 ΠGDM 20 图耗费 2000 F/VJP，在 DPS 20 图耗费 20000 F/VJP，均已包含在正式预算。每个任务 00020 固定对照重放 SCALAR 与父方向，ΠGDM 高斯 K8、运动 K2，DPS 两任务 K4。落在正式臂中的当次重放只执行一次，当次结果进入同批报告。按四项绝对误差 0.002 dB / 0.0002 / 0.0002 / 2e−6 输出差值，同时保存当前入窗张量和初末 RNG 指纹。DPS 另与历史值对比这些指纹，ΠGDM 的历史字段记为缺失。超限结果保留为历史重放异常，同批正式结果按自身配对/预算门控判定。程序无自动重试。

## 证据与复用

固定 GitHub 结果归档为 `6adfc872b8041a8f016056169421d7d3185eb475`。在本地逐字节登记四个父任务的 resolved config、summary、40 例 run.json，以及 00020 锚点和父方向的轨迹文件，逐例核对与 summary 一致。A154 两个 ΠGDM 去模糊任务使用 `137a5daa90769e964bf3883d2ca7d8871bf9d33c` 版本的入口源指纹，A152 记录的入口和求解器源指纹与 `27db34796b271eea442d7655ab7b374dd9e37090` 对应文件一致。

- A154 原生 ΠGDM 使用 A85R1 发布系数、100 个训练时间 990→0、物理窗 90→0 共 10 点。归档保存各臂绝对结果、raw MSE、补偿步数及成本，入窗和初末 RNG 由 A154 当时在内存中检查。P1 逐图生成当次标量入窗状态，零历史质量臂拼接。
- A152 DPS 原生 1000 点 999→0，物理窗 99→0。每个历史方向臂的已存入窗/配对与同图 SCALAR 一致。归档可锁定被记录的源指纹，缺少逐次运行的确切完整执行提交。P1 记录 00020 的历史指纹重放和既有与新数值，整行同批重建。跨批时钟不参与质量复用判定，也不计算跨批时延比。
- A160 同一归档为 partial 28/120，两个 ΠGDM 去模糊格均 pending/0。A160 的 OURS 在历史源码中使用原 ω 与同一原生物理窗口、A118 单步和直接目标检验；A154 深度的 cap=1 共享第一步，并执行 A135 投影梯度与后续停止检查。A160 记录入口是首个网络输入，缺少 A154 所需的窗起点内容指纹；它另外独立生成观测。当前没有可以和 A154 配对的已完成 OURS，BASE 不用于 SCALAR。未来若有新结果，复用仍须核验逐图观测和入窗、原 K1 接受路径与 00020 额外重放。当前实现没有启用跨批质量拼接。

## 目标机只读数据

默认从 `/data0/lzy/ZAPS-results` 读取对应父观测，可通过环境变量改父根目录。每个所选方法家族只需这 20 个原始张量文件：

- ΠGDM 两任务 `diag_a154_depth_holdout_sr_audit/holdout_pigdm_{gaussian_deblur,motion_deblur}/cases/<task>_<00020–00029>_n050_s<1020–1029>/observation.pt`。
- DPS 两任务 `diag_a152_dps_depth_confirmation/{gaussian_deblur,motion_deblur}/cases/<task>_<00020–00029>_n050_s<1020–1029>/observation.pt`。

另需同一批 `/home/lzy/FFHQ/00000/00000/00020.png` 到 `00029.png`、冻结 `ffhq_10m.pt`、A62 记录指纹的四个 `guided_diffusion` 模块、当前本地 AlexNet/LPIPS 权重缓存。ΠGDM 运动核位于父记录锁定的 `/data0/lzy/ZAPS-results/diag_pigdm_noisy_transfer/A85R1_ffhq_20261104/motion_kernel.npy`，DPS 运动核位于 `/data0/lzy/ZAPS-results/diag_shrink_multitask/A71_20261029/motion_kernel.npy`。两份核使用同一固定 SHA-256，读取各宿主各自登记的文件。准备阶段不要求父目录有任何额外早期源码、run.json 或 summary，已固定记录可在证据 JSON 中独立检索。观测缺失或哈希不符即停止，保留当次门控结果。

CPU 完成模型文件和图像 SHA、原始观测 Tensor schema、目标算子窗和 FFT 或卷积伴随及缓存指标门控。生产采样前对目标设备重复双线性检验，并以原模型域 σ=.05 和原 CUDA 观测种子重建观测逐元素核对。两个 host 均无网络外 autograd VJP，H/Ht 属原生 FFT 或卷积，H/Hᵀ、DWT、原生正则求解、FFT/IFFT 与 score-input VJP 分开记。正式轨迹保留原 ω、γ、实际更新数、停止原因、裁定前后代理目标和时钟。

## 产物

独立目录 `diag_a161_p1_deblur_depth/<run_id>/<preset>/`。保存 `resolved_config.json`、`gate.json`、`status.json`、逐例 `run.json` 与臂轨迹、`absolute.csv`、`paired.csv`、`progress.json`、`summary.json` 和 `SUMMARY.txt`。成功的 CPU preflight 另外保存 `preflight_summary.json`。失败终态保留样本、操作、方法、正式/额外重放的实际已尝试成本、已有逐图证据并返回非零。输出时间含单卡同批重建与 CPU 返回的同步时间，保存同卡计算进程采样。固定联合质量门槛仍用未舍入值，不选择最优深度替换固定方案。
