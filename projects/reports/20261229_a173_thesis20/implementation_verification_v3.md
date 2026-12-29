---
任务: task_0ff1e2017fd9 / msg_2587a4282d22
角色: 测测 · Codex 协作
版本: v3
日期: 2026-12-29
上一版: implementation_verification_v2.md
输入:
  - 复评退回 f317ed81e2645db16c0021883ddb6fa51e749f05
  - ~/orca/workspaces/ZAPS/thesis20-review/projects/reports/20261229_a173_thesis20/independent_review_v2.md (SHA-256 4ecdd60740051ea8c393b7203df2aa2f36c808489f0f19602aaa5f39827c179f)
  - ~/ZAPS/projects/reports/thesis_writing/AUDIT_EXPERIMENTS_20IMG_v1.md (SHA-256 7c62e97fc43c3563e75b895813baa3730b1ff4205fbfbd3414ea2adae5558854)
  - 结果归档 R = e222ebe7eb5c97efbc0611da59ce49bd85245b52
来源分类: 本地派生（CPU 与命令替身） / GitHub 归档 / 实验方案
相对上一版的改动: ImageNet 双模糊统一 CPU 协议，区分历史键与摘要数，整批预检和续跑复验
未决项 / 待核: 原初评会话复评、方向把控、Ubuntu 资产和真实设备
状态: 待复评，未发布
---

# A173 第二次退回复验

**结论与复评对象。** 主表仍为 0/8 格可直接合并，导入历史分数 0 行。ImageNet 高斯和运动各 20 图全部采用 `A173-ImageNet-blur-CPU-v1`。前十图保留历史 CUDA 对照，不能宣称重放或独立留出。实现和卡在原分支 `lzy75/thesis20-paired` 提交 `64618aa60c41879e5fe26bc2558c7df8cc802131`，树 `b6f371192a8e7ec55615f0a79eac3157024ccc4d`。本记录单独提交，评审请绑定包含本记录的最终提交和清单。不得沿用上轮签批。卡 `projects/experiment_cards/A173_thesis20_v1.md` 的 SHA-256 为 `ae56f40b873b83880b23a48712abd3653ef81235414f60a557f018631c4a0158`，原两轮退回记录在卡末，当前签批区留空。两份输入报告均复核原哈希，未改写。

## 1. 先在被退回提交复现

复评第 1 节的 `preview.py` 在修订前后输出逐字节相同。00004 的 A114 旧文件经 A171 高斯、A170b 运动引用。A114 提交 `3ddd77f04d01622b58ef409702f9abd7ba50bfcf` 在 cuda:0 计算模糊及噪声，CPU 使用同一种子也不能据此认定 y 相等。量化 GT 显示往返最大误差 1 级，以下差异来自显示预览，仅用于定位历史来源。未以预览认定原 PNG 或浮点张量身份。

|00004|R 行|测量种子|双方未饱和通道值|其中绝对差 >3 级|最大差|全图 MAE|
|---|---|---:|---:|---:|---:|---:|
|高斯|G 22|401004|196603|137125|42|7.189|
|运动|M 32|601004|196608|137552|43|7.197|

独立 `frozen.py` 的 00000 合成反例使用 seed 17 及替身运动核。高斯的冻结 / CPU raw 摘要前缀为 `2f82270fb7c5 / b234ad2625ac`，运动为 `f6c2cc1ed31d / f79fd1a3395e`。旧版报 Historical y mismatch 时两例均为 0 次前向尝试。按旧顺序若前 80 例成功，P0 到首个风险点已消耗 28,800F 和 960 次优化反传。这是排程推算。修订后重验同一差异，并显式拒绝注入旧文件，两个反例仍为 0 次前向尝试。

## 2. 统一协议和精确适用范围

* 两个任务均对 00000–00019 用同一条 A161 路径。CPU 解码 RGB、PIL LANCZOS 到 256²，FP32 归一到 [−1,1]。通过 `a161_imagenet.operator` 与 `observation` 在 CPU 计算逐通道 61² 卷积，步长 1，零填充 30，高斯标准差 3 或卡中固定运动核。CPU Generator 的种子分别为 401000+i、601000+i，y=H(x)+0.050ε，无裁剪。采样初值 1731000+i，服务器求解器使用选定可见卡 cuda:0。卡中列出加载、算子与实际设备实参。FFHQ 测量仍在采样设备执行。
* R 的 D/P/J/M/G/H 六表分别有 80/40/20/10/20/60 条引用。`projects/utils/a173/observations_v1.json` 从本地固定对象重建后逐字节一致，SHA-256 `e23b661631b63ba388bbc1b89d958d6095380b97e1054860e59f2370133505c8`。200 个宿主键含 typed 160、raw 40，**不同摘要共 160 个**。40 个 FFHQ DPS 键与对应 ZAPS 同值。此处更正 v2 的计数。
* `projects/utils/a173/blur_policy_v1.json` 的 SHA-256 为 `ec0237b4f62e7746b0605cc5767f18f1a87797aaeddc0b558acdb8b807e23844`。按键与行号预列 G/M 的 20 个 A114 模糊键，前十标为 audit_only，后十标为 new。两组都用本轮 CPU y。其他 **180 键强核**，含 typed 160、raw 20，共 **140 个不同摘要**，含 G 的补洞。无失配后降级或换图。

|例次|P0|P1P|P1D|P2|P3|总计|
|---|---:|---:|---:|---:|---:|---:|
|历史有表项|120|40|40|0|60|260|
|必须相等|100|40|40|0|40|220|
|本轮新协议或无历史表项|60|40|40|80|40|260|
|其中仅审计 A114|20|0|0|0|20|40|

`runtime.Production.prepare` 在任一采样和 LPIPS 冒烟前，对整批待跑项各生成一次观测。逐例核对来源、图像与解码张量、测量协议、设备、核、真 σ、随机流、标准噪声和 y。配置保存每图观测元数据摘要，待跑项直接使用预检缓存。同一图各臂共享观测。续跑只核已完成项记录与封存摘要，未完成项重建并比对。联用 P3 时 `link` 在采样前比对有效 P0 的同图观测，封口时复核 RNG 和 K0/K1。两次对照不增加独立 n。P2 真 σ 改变时要求同一标准噪声和不同 y。历史失配保留键、源行、编码、设备、期望和实际摘要，发布前仍须复核父批、封口与统计。

## 验收与边界

本机 macOS arm64，Python 3.11.15，Torch 2.15.0，Pillow 13.0.0，NumPy 2.4.6，Git 2.39.3，Bash 3.2.57。隐藏 CUDA，使用本地历史 Git 对象、合成图和临时仓。以下是仓库根目录的 CPU 检查。

```bash
set -e -o pipefail
export PY=/tmp/a173audit.qLA9t8CN/env/bin/python
export PYTHONPATH="$PWD/projects:$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' GIT_NO_LAZY_FETCH=1 MPLBACKEND=Agg
bash -n projects/run_a173.sh
"$PY" -B -m utils.a173.archive | cmp - projects/utils/a173/observations_v1.json
"$PY" -B -m unittest -v utils.a173.test_records utils.a173.test_delivery \
  utils.a173.test_revision utils.a173.test_sampling \
  utils.test_a172_holdout_pigdm.SamplerTests utils.test_a171_imagenet_depth_complete \
  utils.test_a160_multimodel_multitask_main.A160Tests utils.a173.test_blur
```

**验收结果。** 完整回归 72 项全部通过，用时 391.320 秒。记录、交付、初评回归、共享采样、A172、A171、A160 和双模糊分别为 9、14、17、6、2、6、14 和 4 项。Bash 语法、离线重建比对和变更空白检查通过。

|检查|证据和限制|
|---|---|
|双模糊全格|`test_blur.py` 使用 20 张不同的 256² 合成 PNG 和核摘要相符的运动核。P0/P3 各 20 高斯和 20 运动，共 80 次真实 CPU 测量，按每图种子独立复算 ε，逐项断言 y 精确相同且 P3 与 P0 的测量元数据一致。80 次均传同一缓存对象至 A161 采样入口。00004 两任务两批还执行真实前缀至替身网络首次前向钩子，随即主动中止。未完成图像重建或质量评估。|
|错误件与续跑|注入旧文件、更换协议、篡改真 σ 或更换测量和初值种子的反例均在采样前被拦截。篡改缓存 y 时首次前向尝试为 0。180 个强核键逐个注入错误 y 均拒绝。三例夹具将错误的历史补洞 y 放在最后，整批 0 例完成，采样器及 LPIPS 均未调用。完成项无须重造，封存摘要或 P0 对照漂移被拒。|
|父批与成本|`panels.py` 在 P2、P3 第 23 次调用制造中断，损坏 P0 后不得新增调用，恢复 P0 才补余下 58 例。`linkreal.py` 用替身网络与指标验证 FFHQ 高斯三档同噪不同 y、ImageNet 补洞 K0/K1 输出逐位一致。`stop.py` 在前缀注入异常，记 3 次尝试、2 次完成，保留成本下界。|
|准入与签批|`preflight.py` 在 2 GiB 空闲时拒绝 P0，错图、重复解码、错权重、错核和错 pin 均拒绝。`sign.py` 在临时 Git 仓检查双签仅改评审行，未签完、脏树、错 pin、代码漂移或过期摘要拒绝。临时签名仅为测试数据。|
|回传|五批命令替身核准文件集合分别为 27/13/13/23/39 件，共 115 件，限 5 份 SUMMARY.txt、5 份 paired_per_image.csv、5 份 statistics.json 和 100 张代表性重建 PNG。测试覆盖临时裸库树、并发、非快进、代理清理、SSH 22 → SSH 443 → HTTPS 回退与分离退出状态。未接触真实结果远端。|

**预算与解释。** P0 160 例、480 臂、57,600F 和 1,920 次优化反传，历史近似 154.35 分钟。全队列成功路径 480 例、2,000 臂、354,400F、4,480 次优化反传、220,000 输入 VJP、0 输入 JVP，独立计价 700,000F。沿原审计 3090 历史采样估算 943.35 分钟，区间 850.09–1045.54 分钟。整批预检前移，无新增网络采样。CPU 观测缓存峰值、首检、加载、I/O、评测、重试和回传未定标。P2 五档与 MAD 的真 σ=.10 和 FFHQ 双去模糊范围不变。旧稿真 σ=.05 的运动桥接仍待方向把控。

**待验。** 原初评会话复评及鞭鞭方向把控尚未完成。Ubuntu 仍须核实原图、权重、依赖和 LPIPS、180 键的实际历史重放、CPU 卷积数值及 P0/P3 跨进程同 y、真实 CUDA 随机流与算子、内存显存和磁盘、实耗及恢复成本。A114 CUDA 文件只作历史定位，未取得服务器原件。真实认证、网络回退和远端成品落树未测。此轮未运行 GPU、未发布或外发运行命令。

## 证据留存

本机临时目录 `/tmp/a173-meas.YE4z1bvz`，`before/pin` 和 `after/pin` 记录复现提交与实现提交。`before` 和 `after` 的 source 与 preview 日志分别逐字节一致。以下 SHA-256 供原评审会话核对，临时日志可能因系统清理失效。

```text
62519ebd90e41312b60f2a9db22e2b5351290da04807acebdb2592e278bb46f2  before/pin
4a717b8ad860561ad32be0dbd5cf0ba556bab48511317bd0115d3a8620c58732  before/source.log
78ccb3270b9309619ce0cdc221c4598992d535bca24237375d740c2ee905728c  before/preview.log
9ae4f60a165abebbf6696a41ffee59c515b269e9d4efdb8133c6d83e557b8f80  before/frozen.log
ffc5a4b847ecba70cbb7ac449c2c021ffb6043e00240827dc20592d796bbf61f  after/pin
35c68e5b190db3db0d878abd30740183bf529fb3eaa1e19afe61675beedaa1dc  after/full.log
4a717b8ad860561ad32be0dbd5cf0ba556bab48511317bd0115d3a8620c58732  after/source.log
9b7add0fd53e2da8f18be7222b6a11908cba0788c9efdfe82610a81823d38cca  after/preflight.log
b8b3b0cc330004d264d1eac91058f39b828277f0a3ebf760d81832a940c4d29a  after/panels.log
7c211239af1af9280888a55b3544860f9adc48668581629d8ba8c058fff65b9e  after/sign.log
78ccb3270b9309619ce0cdc221c4598992d535bca24237375d740c2ee905728c  after/preview.log
00c98ac73d838fc21f6386b69698c2cd6d1886b50a90d617dea18e655f3a60be  after/frozen.log
91d6312c943f225ed8e9142a86bb6b6706a258b14631613af1ea5f4336370a0a  after/stop.log
0f651b444c34e0755391801a85dff3d790c89e9aac27c01847b2a1802c7943bc  after/linkreal.log
66829b905d06904a0a24eba7eef7077a5fb487dc0edcecbb5af7ac64aa8b14a0  review.patch
```

按复评报告内嵌摘要提取脚本。初评的 preflight 沿用 v2 修补，复评的 source、preview、panels、stop、linkreal 保持原样。仅在临时副本适配 linked worktree 对象路径，以及将原冻结文件失配断言更新为新协议的显式拒绝。原件和旧提交反例留存。以下为 `review.patch` 全文。

```diff
--- sign.py
+++ fixtures/sign.py
@@ -12 +12 @@
-    (root/'.git/objects/info/alternates').write_text(str(plan.REPO/'.git/objects')+'\n')
+    (root/'.git/objects/info/alternates').write_text(subprocess.check_output(['git','rev-parse','--path-format=absolute','--git-path','objects'],text=True).strip()+'\n')
--- frozen.py
+++ fixtures/frozen.py
@@ -19,0 +20,2 @@
+        frozen=c.pop('frozen_y_archive')
+        real=archive.historical([c])[c['key']]
@@ -23 +25 @@
-        assert archive.compare(c,payload,expected)['status']=='matched'
+        assert r.p0.tensor_id(payload['y'])['sha256']==expected[1]
@@ -26,0 +29,2 @@
+        assert archive.compare(c,cpu,real)['status']=='audit_only'
+        c['frozen_y_archive']=frozen
@@ -32 +36 @@
-            assert 'Historical y mismatch' in str(e) and obs['forward_attempts']==0
+            assert 'archived input' in str(e) and obs['forward_attempts']==0
```
