---
任务: task_b75fd7534c30，事项 71
角色: 测测 · 原生 Codex
版本: v1
日期: 2027-01-02
上一版: 无，承接 A175 完整后缀方案
输入:
  - A175 正式 88bf99e62f03b694f07c0e49953d23b6e56f27cb
  - A175 归档 f5b210d93fa5970f132152c9fad7f4cd238ca70f
  - A174 正式 0f679cb547302a8231c6c62425115ae60c1eb444
  - A174 归档 27a689e594f682a2d29dd6c5053ef94b4daf9914
  - 鞭鞭 msg_b0dd04da0898 与 projects/experiment_cards/A176_suffix_v1.md
来源分类: GitHub 归档（A174、A175）｜本地派生（重算与合成 CPU）｜实验方案（A176）
相对上一版的改动: 从 A175 同状态探针转为原父轨迹的完整后缀对照，逐图严格过半
未决项 / 待核: 初评、方向签结、正式版、服务器环境和运行
状态: 本机候选，未发布
---

# A176 完整后缀对照的实现与验证

工作树 /Users/liziyue.22/orca/workspaces/ZAPS/a174-cond-gaussian-posterior，独立分支 lzy75/a176-suffix。查本地分支与工作树、主目录计划、看板、卡片和 GitHub 同编号分支未见冲突。主目录方案 /Users/liziyue.22/ZAPS/projects/reports/20270102_a175_mechanism/A175_mechanism_review_and_suffix_plan_v1.md 的 SHA-256 为 ad38e190f37d61efae8d07dec0ec98e3b87e71e7d9e65563ee8a00ee74eb5e46。按本轮授权使用每图两个方向各自严格过半的条件，原建议的 20% 等效带不参与判定。

## 1. 归档复核

本轮 GitHub HTTPS HTTP/1.1 直连查询 75 秒超时，随后 SSH 443 只读查询确认 A175 分支与 results/latest-sync 仍指向上述固定提交。源仓为部分克隆。以本地 Git 提交、树和 blob ID 为准，读取前轮已取回的完整文件，逐件按 blob 头和内容重算 Git ID 并核 SHA-256。没有下载或改写服务器浮点原件。

- [A175 归档](https://github.com/lzy75/ZAPS/tree/f5b210d93fa5970f132152c9fad7f4cd238ca70f/synced_results/diag_a175_sr_mechanism/20261231T123629Z-t0D0WHMA-probes) 的树为 4329521f24e89bd64c33a14cb8a2f79dbeed7cff，直接父为下列 A174 归档。本机原件路径 /private/tmp/a175-recheck.jfXyiskR。
- [A174 归档](https://github.com/lzy75/ZAPS/tree/27a689e594f682a2d29dd6c5053ef94b4daf9914/synced_results/diag_a174_cond_gaussian/20261231T031232Z-3hwFFHd0-screen) 的树为 e5573e354cc49f979b3df224d53068a843174007。本机原件路径 /private/tmp/a175-diag.a7lcOEZv。临时目录可能被系统清理。

| 来源 / 文件 | Git blob | SHA-256 |
|---|---|---|
| A175 SUMMARY.txt | 0c350b8c699b16d6c0e45c0ddd2bf1841c584163 | c1cccf965d30d343c0cb7b3cc14f2234defb976e918dd2252ff3c0eaf2bc90ce |
| A175 paired_per_image.csv | 7072913a6314e5731b639cf0443914c30cc9070b | d93343ffe0e28b4f3f615b99efda37954b0e0652217984c81cdec125c822acfa |
| A175 statistics.json | 9d38a362dc1099a01ce141439e908b61de7ce3ba | eb9d0d4954e9db0223c85e462ac7314a847d6acb18007991fd30fae7cc0b2d60 |
| A174 SUMMARY.txt | bea1829c1b11f130fce3fc6e77c7ec7e18ba8fab | f3e56d8337f2fa89f643fdc827b508b21ba63f8ca2ebf13f16e9ce9107728f7a |
| A174 paired_per_image.csv | 8dd30d2517fbe2097d6489600dbdadbbb0f60617 | 699ad2e41b768726987c99104357aafd0886b40316b551563ba5de033ebe8b68 |
| A174 statistics.json | 3b5bdc326fabad81ad75de0d83044aea5b136467 | 0da966d2b41d30e29fa7fe15459f3f619918f39bc17c1fc21722bf8d41371233 |

在仓根设置 PYTHONPATH=projects:. 后，运行本目录 anchors_v1.py 并给出 A175 三件所在目录，标准输出即 projects/utils/a176/anchors_v1.json。复核归档 complete、正式提交、A174 父身份、六例顺序与 324 行长表、24 个合格参考及 B 逐位复现。每例取 A175 记录的成功尝试名、封存摘要、前缀和学习参数、入口和出口流、四个创新、K0/B 浮点身份和终局指标。旧 A175 的 archive_v1.json 提供 A174 的测量和控制器锚点。两份证据均有文件摘要守卫。

| A175 六例终局，LPIPS 差 | 超分 B−K0 | 运动 B−K0 | 运动 B−K1 |
|---|---:|---:|---:|
| 00000 | +0.0584218 | −0.0197099 | +0.0141993 |
| 00001 | +0.0470438 | −0.0702649 | −0.0599458 |
| 00009 | +0.1460651 | −0.0131014 | +0.1057624 |

以上数值都来自既有回传。按该历史方向，运动三图的正损失占比应无定义，仍须报告原量纲效应。A176 表格与运行摘要计算本轮各臂数值，不能预填 A175 原差或按这些历史方向筛样本。A174 超分十图 LPIPS 退化 0.0598624，九图变差，联合未过。运动相对 K1 的十图感知负例仍在。测试不提供 A176 科学结论。

## 2. 代码路径与验收逻辑

- 原 A175 只记录四时点探针和终局摘要，未留完整切点；原 A174 保存真实前缀和浮点原件。复用 A175 的 prepare、qualify、Parent 和 A174/A173 的数据、账本、精度、物理及验签代码。resolved_config 中 cases 内的原顺序仅是父记录身份。实际采样按 parents、forks 和逐例 phases 复核，无 K1 网络调用。
- study.py 通过原 run_suffix 跑两条完整父轨迹，保留末轮反传，取更新前输出。trajectory.py 在 _predict_eps 进入前克隆父潜变量和流。各分支新建原 ZAPS 和 Adam，核实完整入口后还原对应切点，截取原升序 tau 的前 n 项，实际访问未截短的 D、ζ 的 n−1 到 0。分支直接运行原 _custom_suffix，末端另做一次 H 验证，省去不会影响输出的更新。B 在局部入口沿原代码另算一次 Gram 响应，仅审计，不拿 999 的 Gram 去比较 333、24 或 0。
- 每条 step 记录全程步号及实际参数索引，slot 内保留原子段的局部步号、标量系数或 CG2 记录。分叉入口审计 x、m、r、未校正跳步，同位置标准抽样、实际创新、两侧 RNG 哈希和时间必须逐一相同。终跳无抽样。每图 *_cuts.pt 留在本地，含一份前缀和 Adam、两父的三组切点和八个更新前输出，逐值校验序列化及回读摘要。原父数据目录只读。
- 末 15、2、1 跳同图并排。原量纲差、占比、符号、单向和联合命中保存至统计 JSON 与 CSV，七对各指标差另见 paired。CSV 每臂一行，图级 G 和对照列在同图八行重复，计数按 key 去重。判界详见实验卡第 4 节。冷跑缺原件、原件不符或指标超界的图不参与比例判定，原始结果与原因保留。source.cached 可能包含拒绝前可见的文件，实际依据 source.path、rejected、checks 和 phases。物理或身份门失败停止并记录故障，成功汇总要求六例齐全。
- 原模型域 R0、Ry、噪声能量和有符号交叉项分开。SR 用同一 Resizer 可分离矩阵的右逆，逐项验正交、能量相加、幂等和 A·null。运动的测量项用同一零填充算子，FFT 实现与真 H/Ht 对照，周期 DFT 弱能量限于诊断代理。逐步 m_t 的误差及五处画质均在采样后基于已付费输出离线计算，x_t 只作状态身份。每例 96 个干净读出，画质评价 34 次（含八终局），无新增网络读出。

## 3. 真实时钟与估算

A175 固定统计的六例实际为 234F，其中 B 重放 180F、额外读出 54F，优化反传 6，输入 VJP/JVP 为 0，显式物理 VJP 360，Resizer 反向重放 87，H/Ht 552/720，DWT 分析与合成各 1260。导出前墙钟 234.780 秒，含准入 13.063、加载 10.689、B 重放 38.325、额外读出 6.697、高精度参考 123.620、三臂终局评价合计 11.020 秒。A176 不再求这些高精度参考。只按 B 重放速度粗折算 576F 约 122.6 秒。A174 同六例前缀合计 317.870 秒，为六例都冷时额外估值。

| 六例来源 | 实际计划 F | 优化反传 | 估计墙钟 |
|---|---:|---:|---:|
| 全有可信父原件，重放父轨迹并分支 | 576 | 12 | 4–7 分钟 |
| 三例同种子冷跑，三例可用 | 1386 | 39 | 7–11 分钟 |
| 六例全冷 | 2196 | 66 | 9–14 分钟 |

每个冷例加 270F 和 9 次优化反传，另加被拒路径实际已调用数。240F 不符合本设计的真实父轨迹成本。首步拒绝可在 1F 后触发，完整双亲后才发现不一致则会更多。没有将拒绝、物理 VJP、评价或反传折算成去噪 F。phase_seconds 中反传和 Adam 已包含在阶段总秒数内。

本机 bench_cpu_v1.py 在单线程 CPU 上以 256² 合成张量、真实 SR、A102 seed 0 重建运动核，各做 104 次 FP64 分解。SR 初始化及求值为 0.005 / 1.526 秒，运动为 2.320 / 3.089 秒，六例约 21 秒。此代理未调用 LPIPS，实际每例 34 次画质评价，需另留模型加载、CPU 线程、指纹同步、序列化和文件开销。以上区间为排班量级，未计重试、排队及网络，不能代替服务器实测。

## 4. 本机 CPU 与交付演练

macOS arm64，原临时 A173 环境已缺 pyvenv.cfg。在 /private/tmp/a176-suffix.m2pgadqa/env 使用 uv 离线缓存另建独立 Python 3.11.15、torch 2.15.0 CPU 环境，未永久安装。置空 CUDA_VISIBLE_DEVICES，OMP_NUM_THREADS=1，使用 sandbox-exec 禁网，PYTHONPATH 为仓下 projects 与仓根。检查项目入口和两份模板的 bash -n。回归命令在仓根使用下列模块。

```bash
python -Bu -m unittest -v utils.a176.test_suffix utils.a176.test_delivery \
  utils.a175.test_mechanism utils.a175.test_delivery utils.a174.test_solver \
  utils.a174.test_delivery.Transport.test_order_proxy_timeout_warning_and_status \
  utils.a174.test_delivery.Transport.test_failure_after_print_never_overwrites_summary
```

- A176 使用真实原算子、时间表、Adam、前缀、K0/B、分支、计数、FP64 投影和导出。六图合成输入的 SR 为 96²，运动为 32²，沿用 A175 的冻结噪声门和原核生成器。小网络及画质指标为 CPU 替身，不解读其分数。两格各一例另行做六个同策略切点重复，共额外 72F，仅测试使用。均逐位复现，入口、配对创新、终跳无抽样、RNG 和参数索引分别检查。
- 六例缓存路径实测 48 个终局，576F 分为父 360、长分支 180、短分支 36。反传 12，输入 VJP/JVP 均零。H/Ht 1800/1440，DWT 分析与合成各 2304，Resizer 后端 1794、显式物理 VJP 720、反向重放 174。另验读盘切点、八个终局、原仓不写、坏前缀、缺必要父臂、归档偏差、测量与创新错配。单例冷跑 366F/11 次反传，首步拒绝后 367F/11 次，保留拒绝记录。验负、零、近零、恰 1e−5 的 G，比例恰 0.5、异号、单向与双向过半、跨图不可合并及缺较早分离。
- 两套五行 Bash 草稿由测试替换假 pin 和假包摘要。临时 Git 仓真实建包、导入、缓存与 detached worktree，网络请求指向本地替身。验证原仓有修改仍保留、URL 重写拒绝、首取失败退出、默认卡 1 与覆盖、父目录保护、损坏包及缓存损坏拒绝。独立调用真实 approval 守卫拒绝未签卡，并模拟失败不传、先打印后回传、顺序与全失败告警。未用临时签名代替正式评审。
- 正式双签后才能填入正式 SHA 和 bundle SHA-256。离线包仅以 A175 正式 88bf99e62f03b694f07c0e49953d23b6e56f27cb 为前提，同一签后提交与一条发布引用，私下传递。两路均从 ~/ZAPS 读同一正式 Git blob，入口默认物理卡 1，可用 A176_GPU 覆盖。输出根为 /data0/lzy/ZAPS-results/diag_a176_suffix，独立新批次。先打印完整摘要，再按 HTTPS HTTP/1.1、SSH 443、SSH 22 向 results/latest-sync 的 synced_results/diag_a176_suffix/<run>-suffix/ 同步三件。仅 sync.json 的 verified 确认回传，失败只告警，不丢本地文件与实验退出码。
- Ubuntu 需保留已运行 A175 的 Git 历史与资产。原 Python 为 /home/lzy/anaconda3/bin/python，Python 3.11.7、torch 2.6.0+cu118、CUDA 11.8。原模型 /home/lzy/dps/models/imagenet256_dps.pt，引导库 /home/lzy/ZAPS/guided_diffusion，原图 /home/lzy/imagenet/256x256，核 /data0/lzy/ZAPS-results/diag_shared_prefix_feedback/A102_20261110/motion_kernel.npy，AlexNet 与 LPIPS Alex v0.1 缓存。A176_PYTHON 和 A176_GUIDED_PARENT 优先，保留 A175/A174 兼容查找和 A173 的数据环境变量。沿用 nvidia-smi、设备 UUID 和 9 GiB 空闲显存准入。没有访问 Ubuntu 或 GPU，未验当前真图、原件存续、网络、写回权限、CUDA 同状态复现及耗时。Mac 版本不可代替冻结服务器环境。

| 候选输入 | SHA-256 |
|---|---|
| 含签批边界的卡 | 6a8bb5a2c998e235173a7c4e0caec22dbcf6e9f210d3345cb3a7cdf6b00c3e09 |
| projects/run_a176.sh | 85f7776000f05be378cadb2bc6a4eafb301f71b2fe367eb5592e95fac4123c78 |
| projects/utils/a176/anchors_v1.json | 907d348f6eaf1a5e8d08ae22aebc9eeb81c5cd474b42a96fd3696571d1cacd50 |
| projects/utils/a176/https_v1.draft | 9ac55c3ed47682e95c93a153e3ffd37060330cc229c68f48c7a0725121a55690 |
| projects/utils/a176/offline_v1.draft | 3ab5371af0c19a03da0955aee8ca9255101863227d4adcad5435d895d5830dd8 |

## 5. 最终回归记录

本机禁网 CPU 共 44/44 项通过，A176 17 项、A175 18 项、A174 相关 9 项。以下保留本轮用例名和测试器结尾，去掉临时目录与故障注入时的预期告警。

```text
test_archives (utils.a176.test_suffix.Rules.test_archives)
test_boundaries (utils.a176.test_suffix.Rules.test_boundaries)
test_reproduction_envelope (utils.a176.test_suffix.Rules.test_reproduction_envelope)
test_separation (utils.a176.test_suffix.Rules.test_separation)
test_unpooled_hits (utils.a176.test_suffix.Rules.test_unpooled_hits)
test_broken_parent (utils.a176.test_suffix.TestFork.test_broken_parent)
test_identical_restarts (utils.a176.test_suffix.TestFork.test_identical_restarts)
test_identity_drift (utils.a176.test_suffix.TestFork.test_identity_drift)
test_motion_unswitched_restarts (utils.a176.test_suffix.TestFork.test_motion_unswitched_restarts)
test_quality_mismatch_does_not_select_rerun (utils.a176.test_suffix.TestFork.test_quality_mismatch_does_not_select_rerun)
test_rejected_gram_and_cost (utils.a176.test_suffix.TestFork.test_rejected_gram_and_cost)
test_six_and_export (utils.a176.test_suffix.TestFork.test_six_and_export)
test_order_and_warning (utils.a176.test_delivery.Delivery.test_order_and_warning)
test_unsigned_or_failed_run_never_transfers (utils.a176.test_delivery.Delivery.test_unsigned_or_failed_run_never_transfers)
test_offline_and_damage (utils.a176.test_delivery.Drafts.test_offline_and_damage)
test_ordinary_https_missing_cache_and_failure (utils.a176.test_delivery.Drafts.test_ordinary_https_missing_cache_and_failure)
test_rewrite_refused_and_parent_protected (utils.a176.test_delivery.Drafts.test_rewrite_refused_and_parent_protected)
test_cache (utils.a175.test_mechanism.EndToEnd.test_cache)
test_missing_control_and_bad_prefix (utils.a175.test_mechanism.EndToEnd.test_missing_control_and_bad_prefix)
test_motion_and_cold (utils.a175.test_mechanism.EndToEnd.test_motion_and_cold)
test_rejected_gram_metered_before_cold_restart (utils.a175.test_mechanism.EndToEnd.test_rejected_gram_metered_before_cold_restart)
test_six_real_suffixes_and_export (utils.a175.test_mechanism.EndToEnd.test_six_real_suffixes_and_export)
test_unqualified_reference_skips_only_reference (utils.a175.test_mechanism.EndToEnd.test_unqualified_reference_skips_only_reference)
test_wrong_anchors_and_mutated_rhs (utils.a175.test_mechanism.EndToEnd.test_wrong_anchors_and_mutated_rhs)
test_admission_actions (utils.a175.test_mechanism.Reference.test_admission_actions)
test_cg2_and_ref_match_two_mode_dense (utils.a175.test_mechanism.Reference.test_cg2_and_ref_match_two_mode_dense)
test_dense_oracle_and_refusal (utils.a175.test_mechanism.Reference.test_dense_oracle_and_refusal)
test_frozen_panel (utils.a175.test_mechanism.Reference.test_frozen_panel)
test_split_and_measurement_expansion (utils.a175.test_mechanism.Reference.test_split_and_measurement_expansion)
test_true_kernel_and_clock (utils.a175.test_mechanism.Reference.test_true_kernel_and_clock)
test_order_and_warning (utils.a175.test_delivery.Delivery.test_order_and_warning)
test_unsigned_or_failed_run_never_transfers (utils.a175.test_delivery.Delivery.test_unsigned_or_failed_run_never_transfers)
test_offline_and_damage (utils.a175.test_delivery.Drafts.test_offline_and_damage)
test_ordinary_https_missing_cache_and_failure (utils.a175.test_delivery.Drafts.test_ordinary_https_missing_cache_and_failure)
test_rewrite_refused_and_parent_protected (utils.a175.test_delivery.Drafts.test_rewrite_refused_and_parent_protected)
test_bad_metric_adjoint_descent_and_nonfinite (utils.a174.test_solver.Numerical.test_bad_metric_adjoint_descent_and_nonfinite)
test_dense_exact_nonisotropic_two_modes (utils.a174.test_solver.Numerical.test_dense_exact_nonisotropic_two_modes)
test_full_size_terminal_physics (utils.a174.test_solver.Numerical.test_full_size_terminal_physics)
test_physical_operators_and_effective_mask (utils.a174.test_solver.Numerical.test_physical_operators_and_effective_mask)
test_skip_coefficient_same_innovation_and_endpoint (utils.a174.test_solver.Numerical.test_skip_coefficient_same_innovation_and_endpoint)
test_tiny_positive_denominator (utils.a174.test_solver.Numerical.test_tiny_positive_denominator)
test_zero_A_or_rhs (utils.a174.test_solver.Numerical.test_zero_A_or_rhs)
test_order_proxy_timeout_warning_and_status (utils.a174.test_delivery.Transport.test_order_proxy_timeout_warning_and_status)
test_failure_after_print_never_overwrites_summary (utils.a174.test_delivery.Transport.test_failure_after_print_never_overwrites_summary)
Ran 44 tests in 116.321s

OK
```
