---
任务: task_4ab1b1dc6b77
角色: 测测 · 原生 Codex
版本: v3
日期: 2026-12-30
上一版: projects/reports/20261230_a174_cond_gaussian/implementation_verification_v2.md
输入:
  - A174 前候选 6037d3508689df75a15ef5147807ebffe35dd317，A173 基线 36c7773dd79f6d84597b6c5cef9bf49fec58f68a
  - /Users/liziyue.22/orca/workspaces/ZAPS/a174-independent-review/projects/reports/20261230_a174_cond_gaussian/independent_review_v2.md（SHA-256 36b32580a378b65b9c3d02844ede9d0a8f9a26156d7b3ffedda673b67535e734）
  - /Users/liziyue.22/ZAPS/projects/reports/thesis_writing/A173_RELEASE_DELIVERY_v2.md（SHA-256 cb46f36e729f98ccc15347ffff42e6321e9bd6842c24e65dbad8c26bf7f21629）
  - /Users/liziyue.22/ZAPS/projects/reports/thesis_writing/SR4X_ROOT_CAUSE_AND_OPTIMIZATION_v1.md §6 及本轮派单
来源分类: 本地派生（CPU、合成监控、临时 Git）｜实验方案
相对上一版的改动: 复评 R1–R3 修订，原格式 P0 的运动格改走同种子冷跑
未决项 / 待核: 独立复评、双评落卡、发布与远端回读、服务器资料、真实网络与 GPU 表现
状态: 待复评，未推送
---

# A174 二次退回后的本机验证

工作树 `/Users/liziyue.22/orca/workspaces/ZAPS/a174-cond-gaussian-posterior`，分支 `lzy75/a174-cond-gaussian-posterior`。复评对象为直接继承上述前候选且包含本报告的提交。独立意见尚未签入。以下源码路径相对本树，单独写文件名时位于 `projects/utils/a174/`。

|候选对象|SHA-256 或 Git 子树|
|---|---|
|projects/experiment_cards/A174_cond_gaussian_v1.md|59c2b96841e7063cf903a747c5ba4b535c531f335f5da5ccfdd56e373f23c938|
|a174.sh|fe7c5c9964c217e6686ba702ad24522d4755ce72f60d02bf7831da360569071f|
|projects/run_a174.sh|fda7a33c6aa9eb79f0bf96216936fcca4adb6df7f73e21930f9b48e44c50df6b|
|projects/utils/a174/terminal_v1.draft|6d6cc395efb495a8c5c2f76151c8aa0261b180e9d292fd4699608014317ec0fc|
|projects/utils/a174/__main__.py|09c240b70f91f0e1232a1278449d30bdf2704223c6a2018fd85007c6254d5d9e|
|projects/utils/a174|ccd3900d20cd425b471e543cc3b84a638f611487|
|projects/utils/a173|6abae6fd9bb721c9e163824e5445120a1f2c3a2c|

## 1 原件和中断证据

反例来源为独立复评第 2 节和 `/private/tmp/a174-review2.Vdr0y10R/` 中的 raw、raw_legacy、evidence、resume、launch 与 motion 脚本和日志。本树以 test_paths、test_review、test_delivery 中的隔离夹具复验，不调用真实资产、网络或 GPU。

- **R1 首次登记。** guard.store 按写入方提供的内存字节取摘要，在已核目录内排他写临时文件后替换。新张量的序列化流在 CPU 以 weights_only 解包，核对叶张量形状、类型、有限性与原值，终局还须为真图同形的 FP32。父件控制张量、轨迹和前缀保留已核字节。代表图按原编码器在内存重建预期 PNG，轨迹、监控、原始计数和配对记录按写入方 JSON 编码固定摘要。read_attempt 在成功指针落盘前核对已写全部必需件及监控、配对、计数、观测、前缀，并在续跑、组装和重传时复用。所有额外读写和校验均在方法计时外。
- **R1 反例。** 在首图原图库写完、采样返回前，分别清空 B.pt、截半 B.pt、截半 B_trace.json、冷跑截半 B.pt。未生成成功指针、发布目录或成功摘要，未调用同步。失败账本分别留有 30、90、90、360 次前推。另对首张已登记证据、各个已封存文件及组装中 SUMMARY 截断做反例。组装目录通过与已发布目录相同的完整只读核验后才可写 sealed、改名、写 complete。组装失败后续跑沿用全部 20 行，逐例入口调用增量为零。
- **R2 续跑。** checkpoint 检查卡、提交、请求卡号、精度、配置摘要、游标和有序成功前缀，并预读失败账本。允许刚落盘的指针比运行游标多一项。执行前逐个复验现有成功尝试，以正式成本逻辑预读所有重试和未提交尝试。动态准入在同文件系统的临时目录执行，只复制经核的成功指针，以便按余量计磁盘。配置、设备和测量一致后才更新当前批次，按序从首个缺项继续。准入或断点校验失败保留已有批次文件。
- **R2 反例。** 删除首个已声明指针、修改状态或游标、损坏失败账本、漂移提交、卡摘要或精度，均在采样和同步前停止。另在动态准入写出容量和设备记录后模拟资产失败，以及模拟测量变化。每次比较原批目录字节摘要与文件集合，均无变化。两项已成功的中断恢复只执行后 18 项。单个指针领先游标的断点只执行后 19 项。缺少失败记录的未提交尝试仍计中断下界。

## 2 首取来源与回传

A173 交付 v2 记录了 Ubuntu 首取 SSH 443 握手失败和同一公开仓库的匿名 HTTPS 读取。A174 四行替换完整发布 SHA 后为 **65、65、64、65** 个 ASCII 字符。先从现有普通 `~/ZAPS` Git 仓读取该提交的引导脚本。缺件时 curl 仅访问 `https://raw.githubusercontent.com/lzy75/ZAPS/<pin>/a174.sh`，首参数 -q 忽略用户 curl 初始化文件，禁代理、不跟随重定向、HTTP/1.1、90 秒上限。执行前按脚本单个尾换行核完整文件 SHA-1 `f08a08898ac8220515ad994b70ca4fa82b31532f`。该值用于校验四行中内嵌的引导脚本，正式签批仍用完整候选 SHA 和两份 SHA-256。

引导脚本在 Git 首取前用 ls-remote --get-url 只读核对实际 URL 为 `https://github.com/lzy75/ZAPS`，再核对具体 URL 生效的空代理、HTTP/1.1 与关闭重定向。只允许 HTTPS、两分钟、完整祖先、无标签、保留现有 FETCH_HEAD。异常地址不进入 Git 传输。不修改用户 Git 配置。首次无缓存需 Ubuntu Bash、curl、sha1sum、timeout、支持上述开关的 Git 及两个公开 HTTPS 域名可达。测试限普通本地仓，不涵盖已有 partial clone 的 Git 自动取件。

test_delivery.Shell 对 curl 和 timeout 使用封闭替身，先核准参数、目标与协议，再在指定临时 file 仓取测试提交。Mac 的 sha1sum 以 shasum -a 1 实现同一计算。篡改引导内容或把 Git 目标映射到无效域名，均未进入 Git 数据传输、创建运行目录或采样。缓存重跑时移走临时源，未再次取件。默认卡 1、显式换卡新开、同卡恢复、错卡拒绝和退出码均实测。R4 身份代码、先打印完整 SUMMARY 再回传的入口和 SSH 22、SSH 443、HTTPS HTTP/1.1 路由保持原版本。

## 3 运动格时钟与三档排班

设备证明仍须物理和 Torch UUID 一致，父前缀和当前监控均合格才可判运动时钟门。前缀不可信时两格均同种子冷跑。仅时钟不合格时，超分仍可用可信前缀重放三后缀，运动改为从同种子重测前缀和三后缀，每图多 270F/9B。仅对照输出缺失而前缀时钟可核时，运动仍优先复用前缀。逐图路径、原因、方法秒数和实际新增 F/B 均保留。运动仍按合格实测的完整方法秒数逐图 B/K1 比的中位数 ≤1.20 判门，不使用上界。竞争、设备或协议无法确认时不放行。质量、两图审计和求解公式未变。

运动 32² 夹具使用原核、真实采样循环和替身网络，隔离父件选路并模拟缺证明，确认本批重测 360F、K1 与父件逐位相同。超分 32² 夹具保留真实 A173 封存入口及成功指针，验证三种复用路径。其余合成账目和监控只用于流程验证。

|排班条件|成功新增 F / 优化 B|按历史前推量折算的纯采样时间|
|---|---:|---:|
|双格可核控制和时钟|600 / 20|3.26 分钟|
|原 P0 预计路径，超分只复用前缀，运动冷跑|4500 / 150|30.12 分钟|
|全冷启动|7200 / 240|39.11 分钟|

来源为根因报告 §6 的 3090 历史双格三臂每图 71.94、162.72 秒。按每格新增前推数占 360F 的比例加权，再乘 10/60。若两格均可复用前缀且对照全缺，则 1800F/60B、约 9.78 分钟。15–20 分钟仅为双格前缀可复用的排班目标。历史共卡、B 算子成本、校验、加载、诊断、评价和回传均可能影响墙钟。服务器 P0 未取证，以上不作新实测。

## 4 CPU 回归与复评入口

使用 macOS arm64 上的既有临时环境 Python 3.11.15、Torch 2.15.0、Git 2.39.3、Bash 3.2.57，未安装依赖。日志目录 `/private/tmp/a174-v3.OAxat5ER/` 可能随系统清理。预检发现给 curl 单列 -q 后第二行有 66 字符，已将独立原文下载限时改为 90 秒，保留 Git 的 120 秒。复验 Shell 5/5 通过。配置摘要、运行记录与汇总文件分开核验，未对外写入。

|提交前同一源码和卡|结果|日志及 SHA-256|
|---|---|---|
|A174 求解器、路径、交付、复评|44/44（7+11+12+14），98.797 秒|a174-candidate.log，aa39e5095bdd7fa059c07e8cc2b9f86e47ce2d6999ebd2e76af97d9cbaef2397|
|A173 记录、交付、修订|40/40（9+14+17），25.927 秒|a173-before.log，032ed024a0f2bcdd0ed6ea686506d278f20c22fdd5e494eddf21a4c1693e1c89|

A173 固定路径、版本和观测归档不变，72 项完整旧回归见 v1。与 6037d350 比较，solver、plan、diagnostics、report、device、transport、__main__ 均无差异。提交后的独立复跑日志按 `a174-after.log`、`a173-after.log` 和 `candidate.log` 命名，提交 SHA、卡正文及除卡其余跟踪项摘要在提交后从对象库读取并随工单回报。候选 SHA 与带签发布 SHA 不能混用。

```bash
set -e -o pipefail
export PY=/private/tmp/a173audit.qLA9t8CN/env/bin/python
export PYTHONPATH="$PWD/projects:$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' GIT_NO_LAZY_FETCH=1 MPLBACKEND=Agg
bash -n a174.sh
bash -n projects/run_a174.sh
bash -n projects/utils/a174/terminal_v1.draft
"$PY" -B -m utils.a173.archive | cmp - projects/utils/a173/observations_v1.json
"$PY" -B -m unittest -v utils.a174.test_solver utils.a174.test_paths \
  utils.a174.test_delivery utils.a174.test_review
"$PY" -B -m unittest -v utils.a173.test_records utils.a173.test_delivery utils.a173.test_revision
git diff --check 6037d3508689df75a15ef5147807ebffe35dd317 HEAD
git diff --exit-code 36c7773dd79f6d84597b6c5cef9bf49fec58f68a HEAD -- 'projects/*[Aa]173*'
```
