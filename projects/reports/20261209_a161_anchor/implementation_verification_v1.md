---
任务: A161 标量锚定 db4 K1 实现验收
角色: 测测
版本: v1
日期: 2026-12-09
来源分类: GitHub 归档 | 本地派生 | 实验方案
状态: CPU 验证完成，目标 Ubuntu 采样待运行
---

# 实现验收

## 固定代码与输入

- 专用分支 `lzy75/a161-scalar-anchored-k1`。代码实现提交 `18ff2f64acd63e83c32c076650602db273df2398`，祖先 `e87e714d248b6ecb9594c745416c5fe967f31570` 即已运行的 A161 P0。后续评审记录提交随最终发放 SHA 一并核验。
- [实验卡](../../experiment_cards/A161_scalar_anchored_k1_v2.md) 由独立复核记录约束放行。[配对输入](paired_inputs_v1.json) SHA-256 `5f490b776e51eec57debe30863b96db8a60fa4eb1a659e5ef77e771dcc969059`。
- `projects/utils/diag_a161_paper_table_completion.py` 是原 P0 CLI。新增 `anchor` 阶段，复用原目标设备准入、模型加载与冻结、首图物理探针、SR 重复伴随、GPU 时钟采样和 case 结果记录。
- `projects/utils/a161_imagenet.py` 复用 P0 ImageNet CPU 观测、精确 Resizer、模型库/指标核验、原有 `sample_case` 与 `phase_counters`。在共享前缀实验入口注入原标量、原 K1 与锚定 K1 三臂。FFHQ 复用历史宿主配置与算子，超分的原生 bicubic guidance 与精确代理伴随分账。
- `projects/utils/shared_prefix_feedback_runtime.py` 复用九轮原生前缀与第十轮后缀。快照 zeta、D、latent、时间索引及 RNG state 为 CPU。目标采样入口显式搬回模型设备。Adam 的 `exp_avg`/`exp_avg_sq` 跟随参数，默认非 capturable 的 `step` 留在 CPU。源代码与配置由 P0 祖先历史及本次干净固定提交分别绑定。

## 原故障和新设备边界

- [固定故障摘要](https://github.com/lzy75/ZAPS/blob/5e3e0840b692242657d0cdd20feef0eab549b673/synced_results/diag_a161_imagenet_sr_depth/20261209T120121Z-PQtxBofO/summary.json) 记载 `imagenet_super_resolution_00000_s1000` 在 `prefix` 退出。实跑 270F、9B、810 次 Resizer 后端前向，完成 0/10。归档不含原始 traceback。
- `11043b2a:projects/utils/diag_a161_imagenet_sr_depth.py:248–260` 在成功完成前缀后取指纹、保存并调用 `parent_diagnostics`。`shared_prefix_feedback_runtime.py:33–37` 保留本次 Adam 的 CUDA moment tensors。`a161_sr_evidence.py:294–297` 用 `map_location='cpu'` 读取父快照，`:268–275` 递归传递 Adam 叶子，`:254–263` 对 CPU/CUDA 原值 `.double()` 后直接相减。哈希副本的 `.cpu()` 未改变原操作数。该路径与失败阶段及完整前缀计数吻合。
- 新路径 `a161_anchor.audit_tensor_pair` 对父、子叶子分别 `detach().cpu()` 再做双精度比较。真实轨迹在 `a161_anchor_runtime.assert_devices`、`check_sampler` 和修正入口检查观测、mask、模型/时间表、DWT、Resizer 权重与索引、latent 和优化器张量。`test_legacy_prefix_diagnostic_mixed_device_and_repaired_cpu_boundary` 用 CPU/meta 重现跨设备减法，设备感知替身实际走修复函数，另有真实 module/meta 构造与 CPU native loop 回归。架构参考包括 `5b9c8d16:projects/utils/diag_a159_imagenet_2x2.py` 的 CPU 观测审计与显式目标设备，以及 `5955862c:projects/utils/a160_native_runtime.py` 的 CPU 快照、设备恢复及遮挡掩膜指纹。
- 旧深度分支保持原样。若要重新检验其 K1/K2/K4 深度效应，需要单独修复原诊断并重新钉住；本实验固定 K1，检验锚定步长规则。

## 本地 CPU 回归

Python 3.11.15，PyTorch 2.6.0，CPU 执行，CUDA 不可用。测试 `Ran 41 tests in 42.391s`，`OK`。41 项包括 20 项锚定与设备、7 项投递与归档、10 项继承 P0、4 项原前缀/桥接/线性伴随。命令在仓库根执行，`python` 指向已安装实验依赖的 Python。

```bash
PYTHONPATH=projects:. CUDA_VISIBLE_DEVICES='' python -m unittest -v \
  utils.test_a161_scalar_anchor utils.test_a161_scalar_anchor_delivery \
  utils.test_a161_imagenet utils.test_shared_prefix_feedback_runtime \
  utils.test_equal_nfe_feedback_r3 utils.test_linear_adjoint_autograd_guard
```

| 路径 | 验证结果 |
| --- | --- |
| `projects/utils/test_a161_scalar_anchor.py` | 真实 db4、两种 SR 构造、补洞、运动算子的 P0 sampler 三臂 CPU 执行；原 K1 返回与现有桥接逐值相同；固定测量和 RNG、实际候选半径、精确零空间分量、被候选代理拒绝后精确标量回退、两 preset 联合门和 CPU/meta 旧故障回归通过 |
| 同上 | 缺父 `.pt` 时逐项验证 4 个可用父指纹；任一项改变均报错。无父记录情形保留重建证据。首图 P0 固定指标复播留 Ubuntu |
| `projects/utils/test_a161_scalar_anchor_delivery.py` | 临时隔离 Git 仓库完整缓存复用，浅源保持不动并在独立克隆恢复完整历史，SSH22 失败→SSH443、两条 SSH 失败→HTTPS、错误 SHA 拒绝执行。工具替身直接检查六个代理变量清空、两个 Git 配置项及每次 `timeout -k 5 30` |
| 同上 | 临时真实裸 Git 远端发布，只含摘要、配对 CSV 和代表重建；排除日志、张量、未列入 PNG 和 symlink。并发写入先发生，实测非快进被拒绝，随后的更新保留并发提交。重复同内容幂等，变更内容拒绝覆盖 |
| 同上与 P0 继承回归 | 模拟 CPU preflight 在 GPU 入口前，运行假进程退出 42，归档故障只发警告且原退出 42 保留，`summary.json` 标明 `incomplete`。P0 部分失败保留已完成行、失败阶段、计数和终态摘要。CUDA 不可用在 GPU inventory 前中止 |

`scripts/bootstrap_a161_scalar_anchor.sh`、`projects/run_a161_scalar_anchor.sh`、`projects/utils/sync_a161_scalar_anchor.sh` 通过 Bash 语法核验。Ubuntu 命令稿由 bootstrap 原文和最后审定 SHA 展开为单个可粘贴的子 shell，不包含 bundle 或共享工作树操作。测试中的传输故障为隔离模拟，不代表已在 Ubuntu 验证每条公网路径。

另用固定提交 `e2cd90c9` 和真实 shell/Python 入口执行 `A161_ANCHOR_MODE=preflight`，显式提供不存在的本地 ImageNet 目录并关闭同步。预期得到退出码 1，`status.json` 与 `summary.json` 均为 `incomplete`，失败阶段 `cpu_preflight`，0 对、0 模型前向，未进入 CUDA 准入。

## 时钟与未验证项

原深度故障的 ImageNet 同首图前缀 42.83 s、模型加载 10.61 s、CPU 预检 20.97 s。A160 FFHQ 归档的历史 300F/10B 为约 27–29 s 每图。按 360F/12B、每格十图并留出鉴权、校验、CPU 指标和写盘波动，相近环境估算 `sr` 17–25 分钟，`boundary_blur` 11–16 分钟。传输与共享 GPU 的真实等待时间未知。

未发起任何 GPU 任务。真资产 CPU 预检、CUDA 准入、目标重复伴随、兼容父指标复播、终局质量、真实 GPU 时钟与 Ubuntu 结果发布均留待固定命令执行。
