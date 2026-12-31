---
任务: task_17c38018630e
角色: 测测 · 原生 Codex
日期: 2026-12-31
版本: v1
上一版: 无，承接 A174 正式结果
输入:
  - A174 固定代码 0f679cb547302a8231c6c62425115ae60c1eb444
  - A174 归档 27a689e594f682a2d29dd6c5053ef94b4daf9914
  - projects/experiment_cards/A175_sr_mechanism_v1.md
来源分类: GitHub 归档（A174 完成行）｜本地派生（回算、离线 CPU）｜实验方案（A175）
相对上一版的改动: 新增独立六例机制探针与交付草稿，既有 A174 代码与制品不变
未决项 / 待核: 独立初评、鞭鞭方向签结、正式版及服务器原件、真实 GPU 与网络
状态: 本地候选，未发布
---

# A175 父结果、实现和验证

工作树 `/Users/liziyue.22/orca/workspaces/ZAPS/a174-cond-gaussian-posterior`，分支 `lzy75/a175-sr-mechanism`。本地引用、工作树、主目录协作看板、计划、卡片和远端分支未见 A175 冲突。分支直接源于 A174 双签发布，发布引用仍固定。原 `A174-offline.bundle` 保持 82,293 字节，SHA-256 `e92a5652c8d3a2318de828cc2d84f2f23bb7393eba8990c64b787282a67c9af6`，旧包与旧离线说明不入新提交。

## 1. 父结果原件

2026-12-31 本机经无代理 HTTPS、HTTP/1.1 在临时 bare 仓只读查询并按 SHA 取件。`refs/heads/results/latest-sync` 当时指向 `27a689e594f682a2d29dd6c5053ef94b4daf9914`。取回的 commit 原始头给出父对象 `e222ebe7eb5c97efbc0611da59ce49bd85245b52` 和树 `e5573e354cc49f979b3df224d53068a843174007`。Git 路径 [synced_results/diag_a174_cond_gaussian/20261231T031232Z-3hwFFHd0-screen](https://github.com/lzy75/ZAPS/tree/27a689e594f682a2d29dd6c5053ef94b4daf9914/synced_results/diag_a174_cond_gaussian/20261231T031232Z-3hwFFHd0-screen) 含下表三件和两格各自 00000 的三张代表 PNG。仅读取表格原件，逐件重算 Git blob ID 和 SHA-256。

| 文件 | 字节 | Git blob | SHA-256 |
|---|---:|---|---|
| SUMMARY.txt | 25,891 | `bea1829c1b11f130fce3fc6e77c7ec7e18ba8fab` | `f3e56d8337f2fa89f643fdc827b508b21ba63f8ca2ebf13f16e9ce9107728f7a` |
| paired_per_image.csv | 40,045 | `8dd30d2517fbe2097d6489600dbdadbbb0f60617` | `699ad2e41b768726987c99104357aafd0886b40316b551563ba5de033ebe8b68` |
| statistics.json | 227,074 | `3b5bdc326fabad81ad75de0d83044aea5b136467` | `0da966d2b41d30e29fa7fe15459f3f619918f39bc17c1fc21722bf8d41371233` |

statistics.status 为 complete，代码树 `5101e939714b524971550ef3ce530a3fe2dc8c3b`，卡摘要 `f0c07bad86d0a5fbd6ddfa4f44ad47b34f12aec8cffd0025092c0282825d3072`，协议 `ba741951288ceae104a101f30c5efc83ff2a21a347a228a6a6235f4827dde4e7`。用发布版 `report.summary` 重制摘要，与原字节相等。按 CSV 独立回算十图两格绝对均值、三组四指标逐图差、胜场、全程与后缀配对比中位数，逐项与统计 JSON 相等。筛六行与 `archive_v1.json` 的冻结锚点相符。仅在内存读取另十四行用于核实归档，诊断无这些样本的模型调用。

默认运行目录 `/data0/lzy/ZAPS-results/diag_a174_cond_gaussian/20261231T031232Z-3hwFFHd0/20261231T031232Z-3hwFFHd0-screen` 由归档批名及签后入口推得。归档未记录调用时是否覆盖输出根。不能从远端核实该目录仍在，也没有原始 y、标准噪声、prefix.pt、最终 FP32、Adam、入出 RNG、状态张量、逐臂 trace、全部成功指针或完整配置。stats.paths 的 attempt 源自上游 P0，不能当作 A174 成功尝试。A175 按 A174 自己的 completed.json 定位并核实。压缩 PNG 不参与。

## 2. A174 实测全格与本次六行

时间均为秒。全程为同例公共前缀加某臂末轮的等价方法时钟。每格十张均标记 `no_other_pid_sampled`，原门控记录两格时间合格，不能据此推断新运行负载。PSNR 单位为 dB，SSIM、LPIPS 无量纲，RMSE 为物理观测残差。

| 格 | 臂 | PSNR | SSIM | LPIPS | RMSE | 平均全程 | 平均后缀 |
|---|---|---:|---:|---:|---:|---:|---:|
| SR | K0 | 22.861666 | .6334062 | .4085905 | .049465 | 58.7402 | 6.1530 |
| SR | K1 | 22.334105 | .5872614 | .4364429 | .049452 | 59.0373 | 6.4501 |
| SR | B | 23.135450 | .6282540 | .4684529 | .034835 | 59.8947 | 7.3075 |
| 运动 | K0 | 20.395492 | .5181775 | .5251568 | .053983 | 62.2551 | 6.5505 |
| 运动 | K1 | 20.952161 | .5524709 | .4731372 | .054053 | 62.4753 | 6.7707 |
| 运动 | B | 21.592910 | .5774994 | .4801471 | .050823 | 62.8772 | 7.1726 |

| 格 | 配对 | ΔPSNR | ΔSSIM | ΔLPIPS | 三项胜场/10 | 全程比中位数 | 后缀比中位数 |
|---|---|---:|---:|---:|---|---:|---:|
| SR | B−K0 | +.2737841 | −.0051522 | +.0598624 | 9 / 6 / 1 | 1.01747 | 1.16974 |
| SR | B−K1 | +.8013443 | +.0409926 | +.0320100 | 9 / 9 / 2 | 1.01480 | 1.13506 |
| SR | K1−K0 | −.5275602 | −.0461448 | +.0278524 | 0 / 0 / 1 | 1.00545 | 1.05104 |
| 运动 | B−K0 | +1.1974175 | +.0593219 | −.0450097 | 10 / 10 / 10 | 1.00901 | 1.08296 |
| 运动 | B−K1 | +.6407485 | +.0250285 | +.0070099 | 10 / 9 / 5 | 1.00672 | 1.06169 |
| 运动 | K1−K0 | +.5566690 | +.0342935 | −.0520196 | 10 / 10 / 10 | 1.00148 | 1.01427 |

三项无平局，LPIPS 越低越好。SR 的 B−K0 物理 RMSE 平均 −.0146295，十图均降低，却有九图 LPIPS 变差。运动物理 RMSE 平均 −.0031602。SR 只过 PSNR 与胜数，SSIM、LPIPS 未过。运动满足原四项及时间条件，联合快筛失败。以下各三图为从同批抽出的诊断用行，不能替代上表。

|格 |图|K0 PSNR / SSIM / LPIPS|K1 PSNR / SSIM / LPIPS|B PSNR / SSIM / LPIPS|B−K0 三差|B−K1 三差|B/K1 全程 / 后缀|
|---|---|---|---|---|---|---|---|
|SR|00000|21.76112 / 0.65774 / 0.22724|21.32523 / 0.59447 / 0.27503|22.07658 / 0.62244 / 0.28566|+0.31547 / -0.03530 / +0.05842|+0.75135 / +0.02796 / +0.01064|1.02858 / 1.24648|
|SR|00001|24.92451 / 0.69629 / 0.51813|24.37686 / 0.63540 / 0.55973|25.10131 / 0.70063 / 0.56518|+0.17680 / +0.00434 / +0.04704|+0.72444 / +0.06524 / +0.00545|1.01767 / 1.15410|
|SR|00009|26.70637 / 0.87532 / 0.27949|26.64288 / 0.85852 / 0.30571|26.51161 / 0.75898 / 0.42555|-0.19477 / -0.11634 / +0.14607|-0.13127 / -0.09954 / +0.11984|1.00229 / 1.01990|
|运动|00000|20.67157 / 0.54000 / 0.39938|20.98507 / 0.56418 / 0.36547|21.72697 / 0.59173 / 0.37967|+1.05540 / +0.05174 / -0.01971|+0.74190 / +0.02756 / +0.01420|1.00563 / 1.05277|
|运动|00001|20.40764 / 0.50307 / 0.61097|21.13283 / 0.55107 / 0.60065|21.66999 / 0.58259 / 0.54071|+1.26235 / +0.07952 / -0.07026|+0.53716 / +0.03152 / -0.05995|1.00297 / 1.02632|
|运动|00009|22.50038 / 0.78260 / 0.37779|23.84223 / 0.88137 / 0.25892|24.56956 / 0.80167 / 0.36468|+2.06918 / +0.01907 / -0.01310|+0.72733 / -0.07971 / +0.10576|1.00765 / 1.06969|

全部二十例实际均冷启，SR 回退理由为 `P0 observation or image changed`，运动为缺 P0 可比的框架 UUID 时钟证据，不能沿用先前预计的 4500F。实际新工作 7200F / 240 次优化反传，等价方法 18000F，网络输入 VJP/JVP 均 0。采样 1486.961 s、评价 20.139 s、原诊断 28.307 s，最后尝试到采样后记录的墙钟 1610.240 s。A174 的 K0/K1 两图诊断没有给出 B 三图的直接与传播对照。

## 3. 固定源和依赖

| 文件（相对根） | SHA-256 |
|---|---|
| projects/modules/degradations.py | e25293451e787ef2fe52fd904436f6c33aadfdc522d2cb7de1b557e4628be696 |
| projects/modules/wavelet.py | fd29252c73263aa379f3085089d054e6be6777fd7ef674e88036dfffed43459b |
| projects/modules/zaps_algorithm.py | e66d72ec5c9b4b973d1b59445c297248b938fc088d802511c9fc6eb67317a427 |
| projects/utils/diag_ffhq_four_tasks_unit.py | c15892b461ce6df0677df73e69db1a58efb5ec0d405e071546278bf613baf7a1 |
| projects/utils/a174/solver.py | c9788e6f38406a7fd039432d87064203b81ac2eb785cef513887131f18ad846c |
| projects/utils/shared_prefix_feedback_runtime.py | 3a8749ae10dfc74711ec805ea9f55ec5c4de267611bb178891dfbb5787ea617d |
| projects/experiment_cards/A175_sr_mechanism_v1.md | 8991ee97409918696ff40af7996a31c9e8c02f54f145842f151340a1099faae1 |
| projects/run_a175.sh | e4e76425a2b81c18d97f8520155beeadf3114379d5daded3949bcf15d3aa9990 |
| projects/utils/a175/https_v1.draft | b02c1fea0f47908319c8c5366b3cb0adc433c3e70aad3dad549b5c4252e89b78 |
| projects/utils/a175/offline_v1.draft | 0976da786b96c2013c56ed0c88382e1586d80627a781fa6e274f51ab797603d6 |

Ubuntu 父运行记录为 RTX 3090 物理 1、CUDA 11.8、torch 2.6.0+cu118、Python 3.11.7。新入口默认 `/home/lzy/anaconda3/bin/python`，按 `A175_PYTHON`、`A174_PYTHON` 覆盖。A174 统计中的实际模型为 `/home/lzy/dps/models/imagenet256_dps.pt`，此处沿用，仍接受 `A173_IMAGENET_CHECKPOINT`，只接受同一哈希。引导库在 `/home/lzy/ZAPS/guided_diffusion`，按 `A175_GUIDED_PARENT`、`A174_GUIDED_PARENT` 或原仓根查找。图像默认 `/home/lzy/imagenet/256x256`，可用 `A173_IMAGENET_DIR`。核 `/data0/lzy/ZAPS-results/diag_shared_prefix_feedback/A102_20261110/motion_kernel.npy`，可用 `A173_KERNEL`。沿用 Torch Hub AlexNet 缓存和 LPIPS Alex v0.1 校准权重。网络、库、时钟、指标和顺序见 `archive_v1.json`，旧签后资产检查不放宽。需要原 CUDA/驱动、框架物理 UUID 和显存准入、规范绝对输出路径、目录锁及分离工作树。需 Bash、Git、GNU timeout、sha256sum、realpath、mktemp、flock、tee。A174 已跑通不能证明路径现在仍可用。

A174 预检的原始 CPU 观测同时重新计算算子门。A175 对新观测和有签批的归档锚点逐项比较，独立记录物理 H/Ht、Resizer 后端与显式 VJP。父配置与父观测摘要必须自洽。新算子门的浮点误差数值与保存值不要求逐位相同，y、标准噪声与输入哈希无容差。A174 自身有入口 RNG、Adam、前缀和第一步 Gram 比较，A175 从成功尝试恢复后沿用这些检查，并复核后缀出口。原始 B 与重放 B 分开记载。GT 对照发生在重建以后，不能以归档数字筛选轨迹。

## 4. 预算与离线证据

从六行相加，原前缀 317.8703 s、K0 末轮 38.7881 s、K1 末轮 40.2392 s、B 末轮 43.9217 s。按原末轮速度线性折算 54 次诊断读出约 13.2 s，含原反传和物理作用比例，仅为排班代理。完整缓存的模型部分约 57 s，双对照均缺约 136 s，全冷约 454 s。另加下述 CPU 参考、重复评价、加载与文件开销。结合旧记录与本机代理，预留 3–6、4–8、9–14 分钟三个区间，跨硬件无实测保证，不计回传和异常重试。

本机 macOS arm64，Git 2.39.3，临时 CPU 环境 `/private/tmp/a173audit.qLA9t8CN/env/bin/python`，Python 3.11.15、torch 2.15.0。`CUDA_VISIBLE_DEVICES` 置空。测试通过系统沙箱禁网，不使用真实服务器、CUDA、ImageNet 权重、LPIPS 权重或原件。真实 A174 算法、Adam/后缀、时间网格、DWT、原生 H/Ht 和投影均执行。以 CPU 线性网络及合成输入、指标替身验证同状态调用、直接/读出差、身份、拒绝成本和信道。32² 的 SR 小夹具在 1001 与 1009 两种子处超出原 4% RMS 门，六例联测中 SR 改用 96²，运动 32²，原门与种子不变。六例合成目录保留合法成功指针和另一个失败目录。共核 24 个探针、54 个后续读出、234F 和 324 行长表。首次拒绝 Gram 时实测额外一次 F，缺一及缺两对照分别仅付 60F、90F 末轮，缺前缀或记录损坏走 360F 冷路径，另加本例读出。故意把参考上限降为 0，仅剩 CG2 与无校正对照，不计入有效参考数。

运动核通过原 A102 生成器 seed 0 重新生成，序列化 .npy 的摘要和 `[1,1,61,61]` float32 张量摘要 `b579a8891ef5ce2fa67ef4b37dea9ead0e8ee6398e8b7d53baf744d5b8e33e13` 分别与父统计及 CSV 相等。服务器仍要求真实文件。另以 256² 随机输入、非恒定 D、同一运动核、近似 ᾱ 点 0.00004 / .064 / .992 / .9999 在单线程 CPU 计参考解。SR 迭代 19/19/7/3，合计 2.69 s；运动 183/178/20/5，合计 16.21 s。八点最大复核相对残差 9.69e−10。按每格三图粗推两格参考约 57 s，运动 FFT 与真实卷积核对每例另约 3.5 s。这些是合成代理，不报告 A175 机制方向。真实时点的 ᾱ 来自原冻结时钟。

本机执行 `python -B -m unittest -v utils.a175.test_mechanism utils.a175.test_delivery utils.a174.test_solver utils.a174.test_delivery.Transport.test_order_proxy_timeout_warning_and_status utils.a174.test_delivery.Transport.test_failure_after_print_never_overwrites_summary`。共 27 项，其中 A175 18 项及 A174 9 项。独立临时夹具明细 `/private/tmp/a175-diag.a7lcOEZv`，可能被系统清理。以下是本轮回归摘录。

```text
test_cache (utils.a175.test_mechanism.EndToEnd.test_cache) ... ok
test_missing_control_and_bad_prefix (utils.a175.test_mechanism.EndToEnd.test_missing_control_and_bad_prefix) ... ok
test_motion_and_cold (utils.a175.test_mechanism.EndToEnd.test_motion_and_cold) ... ok
test_rejected_gram_metered_before_cold_restart (utils.a175.test_mechanism.EndToEnd.test_rejected_gram_metered_before_cold_restart) ... ok
test_six_real_suffixes_and_export (utils.a175.test_mechanism.EndToEnd.test_six_real_suffixes_and_export) ... ok
test_unqualified_reference_skips_only_reference (utils.a175.test_mechanism.EndToEnd.test_unqualified_reference_skips_only_reference) ... ok
test_wrong_anchors_and_mutated_rhs (utils.a175.test_mechanism.EndToEnd.test_wrong_anchors_and_mutated_rhs) ... ok
test_admission_actions (utils.a175.test_mechanism.Reference.test_admission_actions) ... ok
test_cg2_and_ref_match_two_mode_dense (utils.a175.test_mechanism.Reference.test_cg2_and_ref_match_two_mode_dense) ... ok
test_dense_oracle_and_refusal (utils.a175.test_mechanism.Reference.test_dense_oracle_and_refusal) ... ok
test_frozen_panel (utils.a175.test_mechanism.Reference.test_frozen_panel) ... ok
test_split_and_measurement_expansion (utils.a175.test_mechanism.Reference.test_split_and_measurement_expansion) ... ok
test_true_kernel_and_clock (utils.a175.test_mechanism.Reference.test_true_kernel_and_clock) ... ok
test_order_and_warning (utils.a175.test_delivery.Delivery.test_order_and_warning) ... ok
test_unsigned_or_failed_run_never_transfers (utils.a175.test_delivery.Delivery.test_unsigned_or_failed_run_never_transfers) ... ok
test_offline_and_damage (utils.a175.test_delivery.Drafts.test_offline_and_damage) ... ok
test_ordinary_https_missing_cache_and_failure (utils.a175.test_delivery.Drafts.test_ordinary_https_missing_cache_and_failure) ... ok
test_rewrite_refused_and_parent_protected (utils.a175.test_delivery.Drafts.test_rewrite_refused_and_parent_protected) ... ok
test_bad_metric_adjoint_descent_and_nonfinite (utils.a174.test_solver.Numerical.test_bad_metric_adjoint_descent_and_nonfinite) ... ok
test_dense_exact_nonisotropic_two_modes (utils.a174.test_solver.Numerical.test_dense_exact_nonisotropic_two_modes) ... ok
test_full_size_terminal_physics (utils.a174.test_solver.Numerical.test_full_size_terminal_physics) ... ok
test_physical_operators_and_effective_mask (utils.a174.test_solver.Numerical.test_physical_operators_and_effective_mask) ... ok
test_skip_coefficient_same_innovation_and_endpoint (utils.a174.test_solver.Numerical.test_skip_coefficient_same_innovation_and_endpoint) ... ok
test_tiny_positive_denominator (utils.a174.test_solver.Numerical.test_tiny_positive_denominator) ... ok
test_zero_A_or_rhs (utils.a174.test_solver.Numerical.test_zero_A_or_rhs) ... ok
test_order_proxy_timeout_warning_and_status (utils.a174.test_delivery.Transport.test_order_proxy_timeout_warning_and_status) ... ok
test_failure_after_print_never_overwrites_summary (utils.a174.test_delivery.Transport.test_failure_after_print_never_overwrites_summary) ... ok

----------------------------------------------------------------------
Ran 27 tests in 77.048s

OK
```

## 5. 发布前边界

`projects/utils/a175/https_v1.draft` 与 `offline_v1.draft` 为各五行的 Bash **测试模板**，占位符不对应可交付版本。联网首取仅走 lzy75/ZAPS 的 HTTPS HTTP/1.1，离线路径设计为在临时 bare 仓仅挂双签 A175 发布引用并排除 A174 固定前提制作 v2 增量 bundle，包名 `~/A175-offline.bundle`。正式时还需核唯一引用、对象集合、SHA-256 和字节数。二者均以同一正式 pin 的 `projects/run_a175.sh` 进入干净 detached 树。无内嵌 base64。未签卡必须拒绝进入 GPU 绑定。旧 A174 包不参与增量写入。

CLI 测试用隔离临时 Git 仓、真实 bundle 和停止替身。真实远端传输、Linux 个别工具、采样进程以本地替身实现。草稿经 bash -n，源路径带空格、缺件、缓存、错误目标、网络失败、包损坏、父目录保护、原分支与 FETCH_HEAD/索引/工作区保留、GPU 1 与覆盖 4、退出码均核对。最初本机 Bash 3.2 在条件块的目标比较失败后仍继续执行，已改为显式退出，复测确认传输前拦截。模拟三路同步逐一核对摘要先输出、各路成功与全断网警告，真实结果分支无写入。新实验失败保留本地日志和已有分例，未实现跨运行断点续算。服务器时钟、重放一致性、GPU 数值及收益尚无本次实测。待双签和发布回读后另给正式命令。
