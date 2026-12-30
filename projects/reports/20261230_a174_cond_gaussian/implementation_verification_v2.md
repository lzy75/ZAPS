---
任务: task_8365567523ee
角色: 测测 · 原生 Codex
版本: v2
日期: 2026-12-30
上一版: projects/reports/20261230_a174_cond_gaussian/implementation_verification_v1.md
输入:
  - A174 首个候选 125157c3825c8081474c467d828f864c2f38d7bc，A173 基线 36c7773dd79f6d84597b6c5cef9bf49fec58f68a
  - /Users/liziyue.22/orca/workspaces/ZAPS/a174-independent-review/projects/reports/20261230_a174_cond_gaussian/independent_review_v1.md，SHA-256 6d5307de3b6c09a8562ffd2c65ac13b56ab14c9caa2b57e2a8184e635bda0dd5
来源分类: 本地派生（CPU、临时仓、离线替身）｜实验方案
相对上一版的改动: 按独立初评 R1–R4 补验封存、续跑、回传端点和 GPU 身份
未决项 / 待核: 新候选独立复评、双评落卡、发布绑定、服务器原件、GPU 与真实传输
状态: 待独立复评，未推送，未运行 GPU
---

# A174 初评退回后的本机复验

工作树 `/Users/liziyue.22/orca/workspaces/ZAPS/a174-cond-gaussian-posterior`，分支 `lzy75/a174-cond-gaussian-posterior`。复评以包含本报告的候选提交为准。卡末签批区为空。算法、样本、种子、账本和阈值见 v1。与首个候选逐文件比对，`projects/utils/a174/{solver,diagnostics,plan,report}.py` 均未变。以下路径相对本工作树。

|复评对象|SHA-256 或 Git 子树|
|---|---|
|projects/experiment_cards/A174_cond_gaussian_v1.md|ed8a1c0234909849d14e86d5e61533acd062577d07436e9e75e157ae330e91d5|
|a174.sh|888e5709601552cea6faa40255558b86523f9a6efebfa0bf77f2381fc94c8e10|
|projects/run_a174.sh|722302775c46882418c62693087f78411fe888b1b69800bebfd97360feb5b83e|
|projects/utils/a174/terminal_v1.draft|ee36cdc2ad9fd76298df0dadcd9d422a647ffae20b5fa5b1b625cacf869210e9|
|projects/utils/a174/__main__.py|09c240b70f91f0e1232a1278449d30bdf2704223c6a2018fd85007c6254d5d9e|
|projects/utils/a174|98f27fb92cb06097776d14b86cdebee8a1e26d19|
|projects/utils/a173|6abae6fd9bb721c9e163824e5445120a1f2c3a2c|

## 修订及反例来源

原反例来自上述独立初评第 2 节及其临时证据目录 `/private/tmp/a174-independent.GYifdokW/`。下列脚本和同名日志均属初评工作树外的原始材料。本次根据反例改写了本树的 CPU 测试，未运行向其他库投送的脚本。下文 Python 文件均在 `projects/utils/a174/` 下。

### R1 封存前、恢复和重传

来源为 `seal.py`、`paths_check.py` 及 `seal.log`、`paths.log`。在 `run.py` 中分开只读 completed 与创建尝试的 new_case。首次写入 sealed 前、恢复和重传前，evidence 按计划顺序核对身份、配置、20 个成功指针、尝试名和 paired 摘要，运行 A173 记录校验，逐行比对内存或封存记录，重算全部必需文件摘要以及监控样本对应的时钟状态。断点已有成功项先逐图核验。已封存但发布目录缺失时拒绝重采样。

`test_review.Evidence` 在第二例开始时截短首例 B.pt、替换 load.json，阻止首次封存。另在 sealed 和 complete 下分别损坏指针、配对记录、逐件原始张量、轨迹、计数、监控及代表图。还测试了指针缺失、改写监控后同步改写摘要的情况。失败不会打印成功摘要、提升状态、发起同步或为补件调用采样。正常恢复可提升状态。已有封存件在失败前后按字节摘要比对。

### R2 续跑和异常写入

来源为 `resume.py`、`delivery_check.py` 及 `resume.log`、`delivery.log`、`paths.log`。入口从固定提交读 `guard.py`。新建仅接收本次随机空目录，续跑先核对已有身份、请求卡号、卡摘要、完整提交、批次和路径，再建 checkout 及日志。Shell 与 Python 分别只读锁定批目录和结果目录，拒绝软链接、特殊文件和多链接常规文件。A174 的 JSON 更新在已核目录排他创建唯一临时文件后原子替换。A173 原准入与容量检查仍由父实现执行，在准入前校验结果目录。目录检查和协作锁防护已有异常路径，不主张抵挡具有同等文件权限的进程并发恶意换目录。

`test_delivery.Shell`、`Transport` 和 `test_review.Evidence` 对无身份、身份错项、换卡续跑、锁或同步临时文件指向摘要以及日志目录跳转逐一核对目录快照。无效续跑未落新文件或调用采样。正常同身份续跑和换卡开新批可用。模拟打印后才出现旧临时名链接且三路传输失败，原 SUMMARY 和 complete 状态逐字节保留，显示路径及警告，返回 0。采样返回 19 时即使 tee 同时返回 18，仍返回 19。仅 tee 失败返回 18。

### R3 发布目标和首取

来源为 `delivery_check.py`、`extra.py` 及 `delivery.log`、`extra.log`。发布沿用 A173 的快进、回读和同名占用保护。每次传输在临时裸库核验同一远端所有实际读写 URL，SSH 再核验有效用户、主机、端口和代理配置。HTTPS 限定精确 URL 的空代理与 HTTP/1.1，拒绝重定向。清理代理环境、限制协议、关闭连接复用和本地转发，保留 SSH 身份及主机密钥核验。Git 单命令限时 180 秒，SSH 连接及配置检查分别限时 10 秒。先打印并刷新完整 SUMMARY，后按 SSH 22、SSH 443、HTTPS 顺序尝试，任一路回读成功即止。

`test_review.Endpoint` 以不指向仓库的字符串构造 insteadOf 和 pushInsteadOf，拦截任何实际 fetch/push。SSH 配置输出由 CPU 替身提供。错误主机及目标均在发送前拒绝。`test_delivery.Transport` 仅向指定临时目标裸库以 file 协议验证九件产物、历史保留、幂等和同名冲突。开启 blob 过滤后发现旧 Git 的 write-tree 会隐式取回旧对象，改用 --missing-ok 保持已取树中不变对象的引用，新增对象仍逐件写入并核对差异和回读。

首取草稿的四行在代入 40 位 SHA 后分别为 59、63、62、65 字符。HTTPS 取件限时两分钟，以准确 URL 覆盖冲突的代理和 HTTP/2 配置，使用 --no-write-fetch-head。只在临时 HOME 和带空格的模拟源路径运行，file 协议映射至指定假服务器，使用替身采样。验证首次缺对象、脱网有缓存、脱网无缓存、错误路径、脏工作区、原 HEAD、origin 及 FETCH_HEAD 保持。没有改用户配置。

### R4 卡身份和计时

来源为 `extra.py`、`paths_check.py` 及 `extra.log`、`paths.log`。`device.py` 将请求的物理编号或 UUID 唯一解析到管理端 UUID，核验 Torch 逻辑设备 0 的 UUID。旧版属性缺失时查询已初始化 CUDA 驱动的同一可见序号，查询失败即停止。先核对续跑设备，再核对 A173 准入结果，采样前复查实际卡。监控 PID 和落盘样本共用该 UUID。时钟复用还须父批及当前设备证据一致，监控样本身份和竞争状态符合要求。`test_review.Binding`、`test_paths.Paths` 覆盖默认卡、显式覆盖、重复身份、同型号异卡、旧驱动替身、无法取证、父件缺证明和混卡监控。

**计时边界**　固定 A173 代码未保存框架侧 UUID 和逐样本 UUID。按此格式生成的 P0 即使其余原件完好，也只能复用已核前缀、重测两条对照后缀。全批同一路径时新增 1800F/60B。旧前缀用时未获证明，方法等效时间只作描述，运动时钟门不能判过。600F/20B 的全复用由补足证据的合成夹具验证。缺件或损坏仍按图冷跑，全批冷跑为 7200F/240B。没有读取服务器原件、运行 GPU 或实测网络，v1 的历史耗时估算不作本轮实测。

## CPU 复验结果

本机 macOS arm64，沿用 v1 的 Python 3.11.15、Torch 2.15.0 临时环境。没有安装依赖。原始日志位于 `/private/tmp/a174-v2.IPIn2OmV/`，可能随本机临时目录清理。

|本次复验|数量|耗时|结果及日志 SHA-256|
|---|---:|---:|---|
|A174 全量，求解器、路径、交付、初评反例|7+9+11+10|73.250 s|37/37 通过，a174.log 为 886dace71cad75647955d47045cd6de782e409d34cab6c521733ae2380a674ba|
|A173 记录、交付、修订回归|9+14+17|26.881 s|40/40 通过，legacy.log 为 0f61de4f4e502b9d088fbbe50715e9d1d2c5073c0ef4fa4bd2782b314092030c|
|A173 观测归档、三个 Shell 文件语法、git diff --check|单列|未计|归档逐字节一致，其余通过|

A173 固定版本和路径均未修改。A173 的 72 项全量结果来自 v1，本轮只复跑上述 40 项相关用例。记录、传输、设备和签批均未改动 A173 代码。v2 的复评入口为本工作树中下列命令。需要本机已缓存的历史 Git 对象，不需要真实服务。

```bash
set -e -o pipefail
export PY=/private/tmp/a173audit.qLA9t8CN/env/bin/python
export PYTHONPATH="$PWD/projects:$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' GIT_NO_LAZY_FETCH=1 MPLBACKEND=Agg
bash -n a174.sh
bash -n projects/run_a174.sh
bash -n projects/utils/a174/terminal_v1.draft
"$PY" -B -m utils.a173.archive | cmp - projects/utils/a173/observations_v1.json
"$PY" -B -m unittest -v utils.a173.test_records utils.a173.test_delivery utils.a173.test_revision
"$PY" -B -m unittest -v utils.a174.test_solver utils.a174.test_paths \
  utils.a174.test_delivery utils.a174.test_review
git diff --check 125157c3825c8081474c467d828f864c2f38d7bc HEAD
git diff --exit-code 36c7773dd79f6d84597b6c5cef9bf49fec58f68a HEAD -- 'projects/*[Aa]173*'
```
