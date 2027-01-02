---
任务: task_7c59783c8bbf，事项 71
角色: 测测 · 原生 Codex
版本: v2
日期: 2027-01-02
上一版: implementation_verification_v1.md
输入:
  - 退回候选 3a99eb97641aa5458714937af774eddb8688e606
  - 独立初评 independent_review_v1.md，SHA-256 9a7feb0e6ba03a4c87fb3da5665e6922a7b1065a51dd04f9c04b954e9c888d49
  - 鞭鞭 msg_b0dd04da0898 与本轮修复授权
来源分类: 本地派生（合成 CPU 判表验证）｜实验方案（A176）｜GitHub 归档（沿用 v1 已核 A174 与 A175 身份和时钟）
相对上一版的改动: 拆分本轮配对与历史归因资格，修正冷跑占比和计数
未决项 / 待核: 独立复评、方向签结、服务器原件及运行
状态: 本地候选，未签批、未发布
---

# A176 唯一退回项修复

本报告取代 v1 第 2 节中“冷跑缺原件、原件不符或指标超界的图不参与比例判定”的旧结论。独立初评原文在 /Users/liziyue.22/orca/workspaces/ZAPS/a176-independent-review/projects/reports/20270102_a176_suffix/independent_review_v1.md。签批仍绑定 projects/experiment_cards/A176_suffix_v1.md 原路径，文件头版本更新为 v2。

## 1. 两种判断分别留证

本轮直接由自身八个终局形成对照。测量、前缀、Adam、初值、真实 00/11 轨迹、六个分支、共同输入 Gram、切点、同创新和出入 RNG 沿原路径核验。失败仍停止。评估与导出还要重核八臂记录、父背景、时间索引、入口与逐跳配对。判据只接收本轮数值，缺历史浮点件不再写入占比无定义原因。

历史归因仍要求原 A174 成功尝试的浮点件、A175 固定前缀及身份命中、FP32 复现门与归档质量门。没有原件时即使重放终局摘要与归档相同，也不能声称复现原件。历史指标偏差不触发基于 GT 的重跑。source.reasons 留存缺件或被拒原因，rejected 和 rejected_F 记录已付成本。

| 每图字段 | 含义 |
|---|---|
| current_paired | 本轮八臂配对通过。若核验失败，则按故障路径退出，不能生成合格终表 |
| current_defined | 本轮配对通过且本轮 G 严格大于 1e−5 |
| history_eligible | 另具可信历史原件并通过复现门，与 G 正负无关 |
| history_defined | current_defined 与 history_eligible 的交集 |
| history_issues | 历史限制。独立于 JSON 的 effects.undefined 与 CSV 的 current_undefined |

统计 JSON 的 rows、每臂 CSV 和 SUMMARY 同列四个标志。G、末 15/2/1 跳的有符号原差、两方向比例、严格过半和同图联合命中均用本轮 00/11 作基准。无定义时保留 G、原差及原因。按任务去重数图，JSON 的 cells 与 SUMMARY 以同名字段给出图数。current_hits 统计本轮可判图，history_hits 只筛其中可归因历史的子集，禁止相加或跨图凑齐方向。CSV 每图八行，按 key 去重后可复算各项。先前的 parents_checked、defined、eligible 和行级 issues 由明确区分范围的字段替代。

## 2. 正 G 退回复现

本机 96² 超分合成输入，真实前缀与 Adam、K0/B、原生 Resizer、采样、切点和物理计费，冻结小网络及图像质量替身。按终局张量 SHA-256 固定 LPIPS 替身值，00 为 .25，11 为 .5，01 为 .4375，10 为 .3125。与夹具父记录一致。仅破坏临时成功尝试下的 K0.pt，通过正常 Parent.select 和 study.analyze 执行同种子冷跑。新旧提交在同一设置下均重现 G=.25，两方向 C=.1875。以下只检验计数逻辑。

| 版本和路径 | C注入/G | C去掉/G | 本轮联合 | 可归因历史 | 去噪前向 / 优化反传 |
|---|---:|---:|---|---|---:|
| 修复前，复用 | .75 | .75 | 是 | 是 | 96 / 2 |
| 修复前，缺原件冷跑 | 无定义 | 无定义 | 漏计 | 否 | 366 / 11 |
| 修复后，复用 | .75 | .75 | 是 | 是 | 96 / 2 |
| 修复后，缺原件冷跑 | .75 | .75 | 是 | 否 | 366 / 11 |

test_positive_cold_and_history_subset 逐项核对两条路径的前缀、Adam、标准噪声、观测、逐跳记录和八终局摘要相等。单个冷例放回其余五个 G=0 的合成面板后，超分三个本轮配对通过、一个可判、两例历史资格通过、零例历史可判。末 15 跳本轮注入、去掉和联合命中各 1，历史子集各 0。运动可判数为 0。导出 48 行，实际合计 846F 和 21 次反传。另改坏该冷例 01_2 首跳创新，导出必须拒绝。既有合成原图、测量、种子、入口 RNG、首步 Gram、切点、创新、原件损坏、质量漂移、负 G、临界 G、恰半和跨图方向不合并等验证继续保留。

## 3. 验证环境与成本边界

本机 macOS arm64，Python 3.11.15、torch 2.15.0，使用既有 /private/tmp/a176-suffix.m2pgadqa/env。禁网、CUDA_VISIBLE_DEVICES 置空、单线程、仓根 PYTHONPATH=projects:.。项目 Bash 和两份五行模板均作 bash -n 检查。首次联合回归的两个测试使用了同一个临时夹具目录，第二次建目录触发 FileExistsError，已按用例 ID 隔离后重新运行。旧 A174/A175 分支与私有附件、A176 入口和两份启动草稿不变。

原采样、重放和计费函数未修改。单例预先发现坏件为 366F/11 次反传，拒绝首步后另付 1F，共 367F/11 次。六例完整复用为 576F/12 次，三例冷跑为 1386F/39 次，全冷为 2196F/66 次，网络输入 VJP/JVP 均零。依据 v1 中 A175 固定回传导出前 234.780 秒、A174 六例前缀 317.870 秒和本机 CPU 代理，沿用 4–7、7–11、9–14 分钟排班估算，异常重试和传输另计。未运行 GPU，未验证 Ubuntu 当前资产、原件可用性、CUDA 数值或时钟。测试替身分数不构成机制结论。

## 4. 最终回归

隔离后整组 45/45 通过，unittest 用时 236.225 秒。A176 全量 18 项，A175 机制与交付 18 项，A174 求解和收尾 9 项。日志中 A176 failed 为故障留存用例的预期输出。六例纯复用合成轨迹合计约 15.48 秒，576F、优化反传 12 次、物理 VJP 720 次、Resizer 反向重放 174 次。该计时不含夹具准备，不能视为服务器跑时。

仓根复现命令如下，python 使用上面的既有解释器，macOS 禁网策略由 sandbox-exec 执行。

```bash
for f in projects/run_a176.sh projects/utils/a176/*.draft; do bash -n "$f" || exit 1; done
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 PYTHONPATH=projects:. GIT_ALLOW_PROTOCOL=file GIT_NO_LAZY_FETCH=1 GIT_NO_REPLACE_OBJECTS=1 \
  sandbox-exec -p '(version 1)(allow default)(deny network*)' python -Bu -m unittest -v utils.a176.test_suffix utils.a176.test_delivery utils.a175.test_mechanism utils.a175.test_delivery utils.a174.test_solver utils.a174.test_delivery.Transport.test_order_proxy_timeout_warning_and_status utils.a174.test_delivery.Transport.test_failure_after_print_never_overwrites_summary
```

本机临时证据为 /private/tmp/a176-revision.kqPpfDT0/before.log、/private/tmp/a176-revision.kqPpfDT0/after.log 与 /private/tmp/a176-revision.kqPpfDT0/final.log。最终日志 SHA-256 为 eb7a60d5950ac7d0f9e0ca774614971f00ed3ac8fab7e4773e03656e89d0dd18。回归本身已收录在 projects/utils/a176/test_suffix.py，不依赖临时日志。卡含签批边界的 SHA-256 为 5b5b0a91016a9cf41db358c3e2dd829bab22dc648bd16f94c1e2d80e7959ca1b。除卡摘要覆盖本报告，提交后以 approval.content 和独立过滤 Git 目录树两种方式核对，并随候选 SHA 交复评。
