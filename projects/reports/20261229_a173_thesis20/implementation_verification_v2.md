---
任务: task_17faf56828a3 / msg_2587a4282d22
角色: 测测 · Codex 协作
版本: v2
日期: 2026-12-29
上一版: implementation_verification_v1.md
输入:
  - 退回候选 f616b6de0dc7c7ed86a91ca32929e5121bec00d5
  - ~/orca/workspaces/ZAPS/thesis20-review/projects/reports/20261229_a173_thesis20/independent_review_v1.md (SHA-256 bc627ba5fcab6b5e9fbd567364b47f034d2542d712f0a2c7cf9cb2778a905dd8)
  - ~/ZAPS/projects/reports/thesis_writing/AUDIT_EXPERIMENTS_20IMG_v1.md (SHA-256 7c62e97fc43c3563e75b895813baa3730b1ff4205fbfbd3414ea2adae5558854)
  - 结果归档 R = e222ebe7eb5c97efbc0611da59ce49bd85245b52
来源分类: 本地派生（CPU 与命令替身） / GitHub 归档 / 实验方案
相对上一版的改动: 复现初评阻塞项，记录修订、验证和放行边界
未决项 / 待核: 原初评会话复评、方向把控、Ubuntu 准入和实测
状态: 待复评，未发布
---

# A173 初评退回复验

## 冻结范围

同一独立分支 `lzy75/thesis20-paired`，修订实现提交 `e34d54a64fb2f93c97e92e2a7c75201060a96a11`，Git 树 `2a5da4c6ae775a71814396750f9db346a860ef01`。随后单独提交本说明。复评以含本说明的提交为准，卡片 `projects/experiment_cards/A173_thesis20_v1.md` 的 SHA-256 为 `1889f7c817d2712aed3c349d54d50c7a654406fde2a86049d49886892ea7da9b`。初评原文、主树审计及第一版验证说明不变。以下模块名相对 `projects/utils/a173/`。

1. **评审与版本。** 卡末完整保留原初评退回行。新版 `approval.py` 把候选全文截止到唯一复评边界行（包括末尾换行）。精确匹配候选完整提交、卡片 SHA-256、其他跟踪文件清单 SHA-256、两角色和顺序、通过状态、日期及非空评审说明。每个后续提交只能追加预期的一行或两行签批，正文或代码变更需重新评审。临时 Git 仓验证合法的两次追加、只有一条、无效日期、错误哈希、待评、退回、重复记录、正文及执行文件变化。签批人身份由实际评审流程保证。原候选的已退回记录不能用于放行本版。
2. **同轮与断点。** `run_a173.sh` 固定队列模式并沿用锁，`link.py` 绑定 P0 封口、逐图 JSON 与 CSV 摘要。每次进入联用队列复核已封口兄弟批次。先验已存在的 P0、配置和断点行，再开始新采样。独立成品不能静默并入联用。P2 同图三档核标准噪声、不同 y、实际初值与首尾 RNG，允许学得的前缀不同。P3 对应 P0 的 y、掩膜、初值与 RNG 相同，K0/K1 的 PSNR、SSIM、LPIPS 最大绝对差须 ≤2e−5。观测及初值在首个前向前核验，后验差值逐图核验再写完成标记。封口、续跑、重传均重查父批。损坏 P0 时 P2 从原先先跑 80 例改为 0 例。篡改 P1P 摘要在打印和发送前拒绝，真实回传失败仍独立返回 75。
3. **随机流。** 统一采样种子 1731000+i，保留各历史测量种子。全尺寸补洞从旧前缀恢复的初值与标准噪声原本逐元素相等。修订后用相同的原始字节编码，初值 SHA-256 为 `a79f260f7449f8fb81e6705886bea5c28d6bf4a7fec6bf0b8d8c329eb67e0c81`，噪声仍为 `c60bf11701bc510ca33d4ff3b4461e8e3708c46aedf4b3b2c51245d10718754d`。各宿主按实际初始状态与标准噪声在共同元素长度逐图比较，防止超分短张量因形状不同漏检。旧采样轨迹不能据此视为同种子复现。24 格首例 CPU 探针均未见相同张量。P2 八臂初值已分离，MAD 独立复算同为 0.0991530214413179，仅为夹具数值。
4. **历史与准入。** `archive.py` 可从 R 六个 CSV 重建 `observations_v1.json`（SHA-256 `e23b661631b63ba388bbc1b89d958d6095380b97e1054860e59f2370133505c8`）。200 个独立 y 指纹对应 P0/P1P/P1D/P2/P3 共 120/40/40/0/60 次对照。J/M/G 取原始字节，D/P/H 取 dtype、shape 和小端值，运行时用相应编码核对，另 220 次注明新观测或 A157 种子不符。实际 y 尚未经服务器核验。主表 0/8 可直接复用，旧图仅作探索。AlexNet 主干和 LPIPS 校准权重按 R 中 A160 完整哈希检查，固定 PyWavelets、驱动、cuDNN、CUDA、主机和指标依赖。临时图测试拒绝图指纹、解码重复、权重、核和 pin 五类错误。
5. **空间与费用。** `accounting.py` 按主机采样路径、剩余例与臂数、封口副本和余量估算。CPU 实测 256² 前缀 71,575,089 字节。新 P0 门槛 17,930,649,600 字节，2 GiB 在准入前拒绝，剩一例时仅保留该例与整批封口开销。新全队列 38.5703125 GiB。成功工作量从完成计数器重算后与计划核对。DPS 补洞首臂第三次前向预钩子异常，失败记录包含 3 次前向尝试、2 次完成、2 次输入 VJP 完成、2 次 H，优化 B 和物理 VJP 均为 0。保留计数、尝试用时和已结束阶段。成功、失败、重跑、评价、加载分账，跨重启汇总。硬中断只能保留已落盘的计数下界，未观测的卡时不能插补。
6. **回传范围。** `sync.py` 清子进程代理，对目标仓 URL 加空代理和 HTTP/1.1，SSH 显式停用代理命令及跳转，保留非交互认证。临时 HOME 同时设置通用、站点、仓库专项代理，URL 匹配结果为空，父进程与 credential helper 配置保留。保留 SSH 22、SSH 443、HTTPS 的两轮顺序和非快进重建。仅发布统计 JSON、逐图 CSV、SUMMARY.txt 与代表图重建 PNG。P1P 在临时裸库写入并重复发送，反查本次目录精确为 3+10 件，原有其他路径保留。GT、OBS、完整记录、卡片、配置和内部清单只留本地。P2/P3 以 P0 的 CSV 路径、键和摘要留源。

## 结果解释边界

成功路径仍为 480 个图任务、2,000 臂，354,400F、4,480 次优化反传、220,000 输入 VJP、0 JVP，各臂独立计价共 700,000F。沿审计的 3090 历史采样估时为 943.35 分钟，情景区间 850.09–1045.54 分钟，未含准入、评测、磁盘操作、同步或重试。时间状态为 shared 或 unknown 时，数值联合门槛通过也不进入 qualified_screen。P2 仅真 σ=.10 的 FFHQ 双去模糊五档与 MAD，真 σ=.05 运动的桥接选择仍待方向把控。未执行任何 GPU 工作，未连接结果远端，未推送或发放运行命令。真实设备、Ubuntu 资产、显存、认证、实际重放及物理质量均待核。

## 复核路径

环境同 v1，Darwin arm64、Python 3.11.15、Torch 2.15.0、torchvision 0.29.2、NumPy 2.4.6、SciPy 1.17.1、scikit-image 0.26.0、PyWavelets 1.9.0、LPIPS 0.1.4、Pillow 13.0.0、Git 2.39.3、Bash 3.2.57。以下只在本机独立树根运行 CPU 测试。

```bash
export PY=/tmp/a173audit.qLA9t8CN/env/bin/python
export PYTHONPATH="$PWD/projects:$PWD" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES='' GIT_NO_LAZY_FETCH=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg D="$(mktemp -d /tmp/a173-recheck.XXXXXXXX)"
export MPLCONFIGDIR="$D/mpl" XDG_CACHE_HOME="$D/cache"
bash -n projects/run_a173.sh
git diff --check f616b6de0dc7c7ed86a91ca32929e5121bec00d5 HEAD
"$PY" -B -m utils.a173.archive | cmp - projects/utils/a173/observations_v1.json
"$PY" -B -m unittest -v utils.a173.test_records utils.a173.test_delivery \
  utils.a173.test_revision utils.a173.test_sampling \
  utils.test_a172_holdout_pigdm.SamplerTests \
  utils.test_a171_imagenet_depth_complete \
  utils.test_a160_multimodel_multitask_main.A160Tests
```

**九组复验。** 先以初评报告中的提取段逐个核对内嵌脚本 SHA-256，在旧版原样运行全部九组。另将七个反例转成 `test_revision.py` 的前七项断言，在源码未动时 7/7 失败。保留本机临时目录 `/tmp/a173-fix.Y8WIi6k1`。其中 `before/test_revision.log` SHA-256 为 `cc8334a827b20040c8df64b961229e3df417c63b475265cad169923f89f40dc0`。修订后按下表运行，九组均按预期完成。日志清单 `before/SHA256SUMS` 与 `after/SHA256SUMS` 的 SHA-256 分别为 `fc3fa64c57f625b3c68ec8afa4abdd049ba80a250cdc290ced8007349f7e8206` 和 `0c8c278e320f8c157870fcfe474d5de6d8759ab666066457725e71c88ed95ea1`。目录为临时本机证据，不随候选发布。

|脚本|旧版|修订后|
|---|---|---|
|history.py|40 个图指纹、A160 partial、历史时钟|原脚本复核一致，点估 943.348132 分钟|
|preflight.py|P0 被 2 GiB 放行|低容量提前拒绝，32 GiB 替身通过五批配置往返，五类错误被拒绝|
|measure.py|24 格首例中 10 次完整张量相同|0/24 相同，另测截短前缀相同会被拒绝|
|prfx.py|保存的补洞初值等于标准噪声|重读 prefix.pt 与 observation.pt 后不相等|
|high.py|八臂初值等于标准噪声|不相等，八臂收缩能量及 MAD 复算通过|
|check.py|无效签批被接收，缺父批复核，先打印坏摘要，专项代理残留|无效签批和初值漂移被拒，父批损坏阻断重传，坏摘要不打印，URL 代理为空。123 组符号枚举及 80 组 Holm 核对通过|
|criteria.py|六项逐一否决及全零差|数值门槛不变，另测计时未知时禁止判定稳定|
|resume.py|旧 P3 不查新 P0，损坏 P0 后先采 80 例|模式切换和外部放入的父批均触发拒绝，损坏 P0 时采样 0 例|
|failedcost.py|仅留异常与观测|有逐阶段计数、独立监测与异常成本，前向 3/2|

复验时在临时目录用初评的九个原脚本。下方补丁只用于其中四个脚本的副本，加入预期拒绝断言、补齐新增环境替身并核实失败成本。其余五个原样重跑。原报告不变。以下 diff 取自 `fixture.patch`（SHA-256 `bce46a7c7829dcf9af9138cc63df29603d0fa50c03df0267f8e59d95d21e7060`），已经在临时副本执行 `patch -p1` 并逐文件比对。修订版运行时不要执行原提取段中仅限旧提交和旧卡的两行断言，仍需检查报告和九个脚本的哈希。

<details>
<summary>夹具对照差异</summary>

```diff
--- a/check.py
+++ b/check.py
@@ -39 +39,3 @@
-  cli.approved();print('APPROVED stale/invalid/rejected lines')
+  try:cli.approved()
+  except ValueError as e:print('stale blocked',e)
+  else:raise AssertionError('stale approved')
@@ -71 +73,2 @@
-   print("unknown all 20 timing, joint_screen=", z['joint_screen'])
+   assert z['joint_screen'] and not z['qualified_screen']
+   print('unknown timing numeric only')
@@ -79,2 +82,5 @@
-   r.complete(rows,cfg['cases'],p.identity(cfg))
-   print('P2 center, initial changed',r.center_evidence(root,cfg,rows)['status'])
+   for verify in (lambda:r.complete(rows,cfg['cases'],p.identity(cfg)),lambda:r.center_evidence(root,cfg,rows)):
+    try:verify()
+    except ValueError as e:print('changed initial blocked',e)
+    else:raise AssertionError('initial')
+   rows[0]['pairing']['initial_noise']='same'
@@ -88 +94,3 @@
- print('P2 sync verified after P0 damaged',len(sync.verified(roots['P2'],'P2',PIN)))
+ try:sync.verified(roots['P2'],'P2',PIN)
+ except ValueError as e:print('P2 sync blocked',e)
+ else:raise AssertionError('damaged P0')
@@ -93 +101,3 @@
-  print('cli code',cli.dispatch(arg))
+  try:cli.dispatch(arg)
+  except ValueError as e:print('summary blocked',e)
+  else:raise AssertionError('broken summary')
--- a/failedcost.py
+++ b/failedcost.py
@@ -25,0 +26,3 @@
+ cost=records.read(next(root.rglob('failure.json')))['cost']
+ print('failed ledger',cost)
+ assert cost['counts']['forward_attempts']==3 and cost['counts']['forwards']==2
--- a/preflight.py
+++ b/preflight.py
@@ -22 +22,6 @@
- with patch.dict(os.environ,env),patch.dict(r.protocol.CHECKPOINTS,ck,clear=True),patch.object(r,'KERNEL_SHA',p.digest(k)),patch.object(r.p0,'model_library',return_value={'fake':'test'}),patch.object(r.p0,'metric_gate',return_value={'seconds':0,'values':{},'code_sha256':'test'} ) as metric,patch.object(r.parent.delivery,'admitted',return_value=fake) as admission,patch.object(r.shutil,'disk_usage',return_value=SimpleNamespace(free=2*1024**3)):
+ with patch.dict(os.environ,env),patch.dict(r.protocol.CHECKPOINTS,ck,clear=True),patch.object(r,'KERNEL_SHA',p.digest(k)),patch.object(r.p0,'model_library',return_value={'fake':'test'}),patch.object(r.p0,'metric_gate',return_value={'seconds':0,'values':{},'code_sha256':'test'} ) as metric,patch.object(r.parent.delivery,'admitted',return_value=fake) as admission,patch.object(r,'metric_assets'),patch.object(r,'device_id',return_value=dict(fake,cudnn='fixture')),patch.object(r.accounting.shutil,'disk_usage',return_value=SimpleNamespace(free=2*1024**3)) as disk:
+  try:r.Production(t,pin,'1').qualify(cases_for('P0'))
+  except ValueError as ex:assert 'Insufficient storage' in str(ex);print('2GiB blocked',ex)
+  else:raise AssertionError('2GiB')
+  assert not admission.called and not metric.called
+  disk.return_value.free = 32*1024**3
@@ -24 +29 @@
-   metric.return_value={'seconds':0,'values':{}}
+   metric.return_value=dict(seconds=0,values={},backbone=dict(sha256=r.BACKBONE),calibration=dict(sha256=r.CALIBRATION))
--- a/resume.py
+++ b/resume.py
@@ -49 +49,10 @@
- one('P0')
+ try:one('P0')
+ except ValueError as e:print('late parent blocked',e)
+ else:raise AssertionError('late parent')
+ # Simulate an independently sealed P0 moved into this run, bypassing the shell.
+ other=mkroot('P0')
+ with contextlib.redirect_stdout(io.StringIO()):
+  tmp=q/'isolated'/'other'
+  tmp.mkdir(parents=True)
+  r.run(tmp,'P0',Engine())
+ for f in tmp.iterdir(): f.rename(other/f.name)
@@ -57,2 +66,5 @@
-  rc=cli.dispatch(SimpleNamespace(root=root,batch=b,pin=PIN))
- print('resume P3 exit',rc,ioout.getvalue().splitlines()[-1], 'center after',r.read(root/'publish/statistics.json')['center'])
+  try:cli.dispatch(SimpleNamespace(root=root,batch=b,pin=PIN))
+  except ValueError as e:assert 'mode changed' in str(e)
+  else:raise AssertionError('stale P3')
+ assert not ioout.getvalue()
+ print('P3 stopped before output')
@@ -64 +76,3 @@
- except ValueError as ex:print('P0 damage stopped P2 only after',runner.calls,'cases',ex)
+ except ValueError as ex:print('P0 damage stopped P2 after',runner.calls,'cases',ex)
+ else:raise AssertionError('P2 resume')
+ assert not runner.calls
```

</details>

## 汇总和复评交接

2026-12-29 在修订实现提交上完成 68 项 CPU 回归，用时 361.010 秒，全部通过，无跳过。包括逐图与统计 9 项、交付 14 项、初评专项 17 项、采样 6 项及历史 A172/A171/A160 各 2/6/14 项。完整日志 `/tmp/a173-fix.Y8WIi6k1/full.log` 的 SHA-256 为 `16b8f9dd964e572a57e05a74350f704fa93e0988b8e84412c4b48c3f89d7525d`。另对 ZAPS 前缀第三次前向注入异常，记录 3 次尝试、2 次完成、2 次 H、2 次伴随和前缀阶段，见同目录 `zaps_failure.py` 与 `zaps_failure.log`。Git 差异与 Bash 语法检查通过。四行占位稿代入模拟提交后长度为 29、42、54、62。入口仍有双签门控，未发可执行指令。

请原初评会话重点复验审批绑定、P0 早验及既有封口、FFHQ 实际随机流和失败计量，再由鞭鞭判定新种子对解释的影响、时长和高噪估计方案。签批前可在候选根以以下本地只读方式重算三项绑定值。追加首条评审后应以已确认的候选 SHA 代替下述 HEAD。

```bash
"$PY" -B -c 'from hashlib import sha256
from utils.a173.plan import REPO, CARD
from utils.a173.approval import git, content
ref=git(REPO,"rev-parse","HEAD").decode().strip()
card, files=content(REPO,ref,CARD)
print(ref, sha256(card).hexdigest(), files)'
```
