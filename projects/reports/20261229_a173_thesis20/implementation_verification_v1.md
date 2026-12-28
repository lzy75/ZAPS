---
任务: task_648fba4c905a / msg_2587a4282d22
角色: 测测 · 原生 Codex 协作
版本: v1
日期: 2026-12-29
上一版: 无
输入:
  - ~/ZAPS/projects/reports/thesis_writing/AUDIT_EXPERIMENTS_20IMG_v1.md (SHA256 7c62e97fc43c3563e75b895813baa3730b1ff4205fbfbd3414ea2adae5558854)
  - origin/results/latest-sync @ e222ebe7eb5c97efbc0611da59ce49bd85245b52
  - lzy75/thesis20-paired @ 55919e850539636538875684b110406e2e85f749
来源分类: 本地派生（CPU 测试） / 实验方案 / GitHub 归档
相对上一版的改动: 首次记录候选入口和可复核边界
未决项 / 待核: 双签、正式发布、Ubuntu 真机资产预检和回传
状态: 待验收
---

# A173 实现与本地验证

## 给测测和鞭鞭的评审入口

独立树 `~/orca/workspaces/ZAPS/thesis20-paired`。候选父提交 7f81ae0b067d53b61945e23cc321d157afd0d686 含 A171 实跑 bb4666c88174ef41cc421309a419555cba3cfeb5。实现提交树 7b62d9245c0945554901ef72119a4943577606af，只新增卡片、入口和独立 Python 包。验证说明后续单独提交，发布 SHA 目前尚未产生。没有改历史采样器的调用接口。

|检查对象|路径或固定身份|复核要点|
|---|---|---|
|实验卡|projects/experiment_cards/A173_thesis20_v1.md，SHA256 caffd44ea26220c92cc961b3d9d43d2f550c4e53f83d956b665bc5eabb04af74|末尾两个签字栏待填。初评请另开对话按十项清单写入卡片。方向复核重点为联合门槛、时长、真 σ=.10 两模糊与另选 .05 运动的定位。|
|面板|projects/utils/a173/images_v1.json，SHA256 d8ca1375b740d14e4e1ca2e274ece18e87a80969f3d773cccd0bbe83f95bf770|来自 A160、A114、A172a，40 个不同 PNG 字节指纹；真实像素与资产均在正式入口核查。每库 20 图为历史复用，主表 0/8 可直接合并为合格成品。|
|计划及适配|同包 plan.py、runtime.py|按原生 A172 的共享前缀接口、A171 深度更新、A160 真机采样与计数、A156 关收缩选择器执行。每格按图轮换臂序。真实 σ 只造一次 y。高噪 K1 在同一 y 上变更收缩器 σ̂。|
|逐图与统计|records.py、stats.py|每图任务独立 attempt，先核全部臂，再以完成标识封口。复用前重算散列。失败保留，禁换图。逐格摘要含分片均差、最差图、标准差、胜平负、时间和区间，主检验精确配对符号秩及批内 Holm。P0 与 P2/P3 同一 run 时核查控制身份并以相对结果路径、键和 SHA 留源。|
|回传|sync.py|子进程清代理，按 SSH 22、SSH 443、HTTPS HTTP/1.1，最多两轮，每次从远端当前结果树的最新头重建。只接受指定目录新增文件，冲突阻断，已有同内容视作已回传。正常快进，推后重读树核对。不同结果或异常不覆盖。|
|启动器|projects/run_a173.sh、同包 __main__.py、terminal_v1.draft|仅保留占位稿，四行换入模拟完整 SHA 后长度为 29、42、54、62。默认单卡 1、P0。顺序 all 为 P0/P1P/P1D/P2/P3。支持指定 A173_GPU、A173_BATCH、A173_RESUME；锁同一运行目录。候选未签，正式入口拒绝执行。|

P0 两库共 160 个图任务，实际 57,600F。全程 480 个图任务、2,000 臂、354,400F、4,480 次优化反传、220,000 网络输入 VJP、0 JVP。各臂独立计价合计 700,000F。3090 历史负载代理估算为 943.35 分钟，区间 850.09–1045.54 分钟；未计预检、换模、评价、I/O、回传与重试。样本数不因跨批复用增长。MAD 仅为稠密模糊观测的 Haar HH1 估计器；.05 运动五档与 MAD 未纳入。P3 仅 ImageNet 原目标 K=0..8，无 FFHQ 深度或其他门控、锚定方法。

## CPU 复核方式

运行于 Darwin arm64，Python 3.11.15、Torch 2.15.0、torchvision 0.29.2、NumPy 2.4.6、SciPy 1.17.1、scikit-image 0.26.0、PyWavelets 1.9.0、LPIPS 0.1.4、Pillow 13.0.0、Git 2.39.3、Bash 3.2.57。临时依赖目录为 `/tmp/a173audit.qLA9t8CN/env`。从独立树根执行以下本地测试。

```bash
bash -n projects/run_a173.sh
git diff --check 7f81ae0b067d53b61945e23cc321d157afd0d686 HEAD
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/projects" PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg MPLCONFIGDIR=/tmp/a173audit.qLA9t8CN/mpl
/tmp/a173audit.qLA9t8CN/env/bin/python -m unittest -v \
  utils.a173.test_records utils.a173.test_delivery utils.a173.test_sampling \
  utils.test_a172_holdout_pigdm.SamplerTests \
  utils.test_a171_imagenet_depth_complete \
  utils.test_a160_multimodel_multitask_main.A160Tests
```

## 测试结果与追溯

2026-12-29 在上述实现提交上完成 49 项 CPU 测试，用时 123.292 秒，全部通过，无跳过。A173 逐图与统计 9 项、交付 12 项、采样 6 项。历史回归覆盖 A172 采样 2 项、A171 深度 6 项、A160 主表 14 项。Bash 语法检查和 Git 差异空白检查均通过。另核实两库八格的采样配置与时间步表经 JSON 往返不变。未签卡片调用准入检查时，按预期停在测测独立初评。

|本机取证缓存（临时路径）|SHA-256|
|---|---|
|`/tmp/a173audit.qLA9t8CN/all_final.log` 完整 CPU 日志|`2b96363321aaaaff0ee204de52db9af77f241d84e3d7acd840d5dbe5dd3ec0a1`|
|`/tmp/a173audit.qLA9t8CN/dryplan.log` 代码身份、五批预算与未签门控|`c90b176cb6ad2905194f6bc61dadd8d79d01fc380919767f86f9ad77b40c28b6`|

开发起点取 A172。断线重连后通过 SSH 443 直接查得当次 master 为 `ee1124501ddf5b6fc53795d869ba59771a168fcc`，结果分支固定为文首 SHA。默认 SSH 22 曾超时。历史审计阶段稿 SHA-256 为 `191182f44e89c8e50550d49153ab39687d9f222b43cd96a9bd1bad7f81e24de9`，经独立续核后使用文首定稿，原始取证缓存保留在同一临时目录。临时日志与历史数据均不随代码提交。

## 验证边界

* 实际采样循环接合成小网络与小尺寸张量，评价返回值使用替身。核查三臂、连续整数深度、偏差干预、双宿主全链、预算和哈希。首次暴露 DPS 补洞读取掩膜的次序错误，现先对输出做 H 再取有效观测；另一次暴露 Bash 复合条件失败可能继续，现逐处显式退出。没有使用生产图片、权重或 GPU。
* 手工构造的完整面板验证表格和统计路径，不据此得出方法收益。统计检验与 SciPy 的无并列样例核对，同时测试全零和并列。签字缺失、缺臂、损坏、错配或跨批标准噪声变化均拒绝。原始张量、卡片和尝试日志留在运行目录。远端白名单仅含清单、配置、逐图 JSON/CSV、统计 JSON、摘要、卡片及预设首图 PNG。
* Git 测试使用临时本地 file:// 仓库模拟非快进、并发新增、路径冲突和幂等重传。SSH 与 Ubuntu 启动测试使用命令替身，核实运行路径含空格、代理环境、失败短路、队列顺序、双重失败退出码和回传失败保留 completed 状态。未对结果远端写入，也未验证 Ubuntu 的真实认证、显存和服务可用性。
* 预检时使用目标机现有权重、缓存 AlexNet、LPIPS 校准权重、guided_diffusion 库、DPS vendored 源码、运动核和实际图像。首次 GPU 准入及每图质量由评审通过后的正式入口留证。失败的模型或硬件异常可能仅剩部分计数，不能把预算当作完整消耗。峰值显存按每图各臂共用的运行范围记录，不能解释为单臂独立部署峰值。
