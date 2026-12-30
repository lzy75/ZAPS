---
任务: task_6bc8fa6df4d1
角色: 测测 · 原生 Codex
版本: v1
日期: 2026-12-30
上一版: 无
输入:
  - A173 36c7773dd79f6d84597b6c5cef9bf49fec58f68a，树 0cf2927215f7addeb6a48838c311ee179f9affe0
  - ~/ZAPS/projects/reports/thesis_writing/SR4X_ROOT_CAUSE_AND_OPTIMIZATION_v1.md §5–6（9780eaf2a356）
  - projects/experiment_cards/A174_cond_gaussian_v1.md（5edb8e351202cb0a4e77aa1376dad34bf69bbab2cd0a3b2a82cb815d0d906d40）
来源分类: 本地派生（CPU 合成、临时仓） / 实验方案
相对上一版的改动: 首版双格快筛和独立入口
未决项 / 待核: 测测新会话初评、双评落卡、固定远端发布、Ubuntu 实机资产、P0 原件、时钟与质量
状态: 待独立初评，未发布
---

# A174 本机验证

在独立分支 lzy75/a174-cond-gaussian-posterior 从 A173 固定发布提交派生。只新增卡、配置与入口、utils/a174、验证记录和分支变更日志。A173、共用采样器、物理算子及历史数据无修改。卡记录用户授权和鞭鞭 2026-12-30 的方向签结 msg_affe5a8768e8。签批区为空，沿 A173 approval.verify 的候选正文及其余跟踪树双哈希门控。本阶段不提供已绑定的运行命令。

## 1 复验结果与命令

本机 macOS arm64，Python 3.11.15、Torch 2.15.0、Pillow 13.0.0、NumPy 2.4.6、Git 2.39.3、Bash 3.2.57。使用已有的临时 CPU 环境，隐藏 CUDA。没有安装依赖、修改用户配置、连接真实服务器、运行 GPU 或发布代码和结果。

|套件|检查数|耗时|结果|
|---|---:|---:|---|
|A173 v3 完整回归|72|912.279 s|通过，分组 9/14/17/6/2/6/14/4|
|A174 求解器 / 复用路径 / 交付与判据|7+9+9|97.645 s|25 项通过|
|另测 256² 合成物理探针|四算子 × 四时刻|单列|16 组终值均低于零解，第二步中有 1 处容差内微升|

下列 CPU 命令从工作树根执行。旧历史观察表需本地已缓存的 A173 历史 Git 对象。临时环境路径可能随系统清理失效。独立目录内原始日志 /private/tmp/a174-verify.n60ucZEJ/ 的 a173.log、a174.log、probe2.log 的 SHA-256 分别为 7de9ba48d1bf1d52c5b70eb311cf087c0d5a2f6f1064e6314466533c17333892、8b0a4bf9fcafe093274062cc0c4bdd3ecc1adfdf4b1afbd558e9f13b5e1ea2b8、a28af6bbab8f83d228eddb8216bb3c185a9e7710bed499057df3588098ad1c63。

```bash
set -e -o pipefail
export PY=/private/tmp/a173audit.qLA9t8CN/env/bin/python
export PYTHONPATH="$PWD/projects:$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' GIT_NO_LAZY_FETCH=1 MPLBACKEND=Agg
bash -n projects/run_a174.sh
"$PY" -B -m utils.a173.archive | cmp - projects/utils/a173/observations_v1.json
"$PY" -B -m unittest -v utils.a173.test_records utils.a173.test_delivery \
  utils.a173.test_revision utils.a173.test_sampling \
  utils.test_a172_holdout_pigdm.SamplerTests utils.test_a171_imagenet_depth_complete \
  utils.test_a160_multimodel_multitask_main.A160Tests utils.a173.test_blur
"$PY" -B -m unittest -v utils.a174.test_solver utils.a174.test_paths utils.a174.test_delivery
```

## 2 实现与证据边界

- 样本由 A173 matrix('P0') 选 ImageNet 两格各 00000–00009，原 BASE 的轮转位置给 B。P0 字段保留给原 CPU 测量协议，实验身份另标 A174。生产沿用 A173 准入、完整观测预检、模型与 LPIPS 指纹、grid 和 alpha 时钟、A102 train_prefix 和 run_suffix、A171 K1、A161 计数与更新前输出。B 仅在已有 clean、原 q、真实有效残差上挂接 response_update。首步另做 1 H 的 Gram 核查，所得 w 和 γ 不参与 B。每正常步 CG2 最多额外 2 H、3 Ht 和 6 对分析/合成。通用补洞使用原 informative 与其零填充伴随。原优化 backward、Resizer 内部物理 VJP 和重放分别计数，输入 VJP/JVP 为 0。
- 原变量零解起步，FP32 算子与 FP64 点积。检查正定 P，正曲率与 ‖Ld‖²+σ²‖d‖² 的相对差 ≤2e−5。仅在正规残余平方或严格正曲率 ≤1e−24 时数值退化早停。对各次迭代按线性累积 Lv 计算 J=(‖Lv−r‖²+σ²‖v‖²)/2，沿 A171 容差 128 eps·max(1,J)。探针对实际 A(h) 另作直接复核。budget_exhausted 表示两步用完。密集 3×2 非各向同性系统与 FP64 真解核对，另测零残差、零算子、极小正分母、错误伴随、非正定与非有限、掩膜外污染、DDPM 所有跳步的同一创新及终点。
- A 只在两格前两张的 B 轨迹取 999、518、24。复用这次预测，保存相同状态的 m、q、r、D 等在内存，离开方法计时后重算 A171 支撑、方向和 P 线搜索。报告锚点范数、w、γ、η、增量角度及范数、正交余量、旧代理和 MAP。K0/K1 终局取实值与裁剪 MSE、干净测量误差、噪声对齐及分解。附录和逐图计数在统计 JSON，摘要逐项打印。诊断不消耗额外网络调用，物理与离线秒数单列。
- SR 从 CPU Resizer 的 field_of_view 和 weights 累加镜像重索引，双轴右逆解各自的 Gram 系统。测试每通道秩 4096，最大右逆误差 3.33e−16，‖A null‖/max(1,‖Ax‖)=2.58e−16。运动为零边界 61² 算子，未核实全秩，**没有严格零空间结论**。仅对四个运动终局误差在 CPU 做最多 16 维、二次正交化的 A* A Krylov 限制。零填充线性 FFT 与实际 H、Ht 交叉核验，按 Ritz 奇异值 ≤.05 投影弱分量，其余是正交补。每个误差自有子空间，不能视作精确全谱切分。合成探针 FFT 误差 5.38e−17，弱响应比 .02457，正规特征残差 .00357。有限诊断在计时外串行，有额外总墙钟，未做 65536² 稠密分解。

## 3 封存、退回与计时

只读指定父批。先复用 A173 sync.verified 验完整封存、源卡、160 例、统计和 CSV，再验固定提交和树、图像与解码、y/无噪均值/标准噪声/掩膜/核、权重和实现、控制器及依赖。按 completed.json 的成功尝试与已封存 records.json 逐字节摘要核对，拒绝新近失败尝试。先验字节后 weights_only=True 在 CPU 解包。核对 ζ、D、Adam 两组九次更新、参数和时钟、入出 CPU/CUDA RNG，按种子独立重建初值和 9×29+29 个噪声位置。每个实跑后缀用 A161 check_suffix 复核恢复值。B 首步用 A161 自然尺度 64 eps 与可信历史 Gram 和本次对照比较。父身份或前缀不可信、没有可核首步、暖恢复失配则同种子冷跑。冷跑若仍不一致即停，不放宽门槛。

|核验路径|净新增 F / 优化 B 每图|全 20 例假设同路径|CPU 证据|
|---|---:|---:|---|
|controls|30 / 1|600 / 20|真实 A173 小图前缀、控制张量、指标和时钟核过，仅生成 B，断点后完成项不再采样|
|prefix|90 / 3|1800 / 60|删 K0 输出重放双方；缺一轨迹仍用另一份已核 Gram；不同设备或监测异常标注时钟不可判|
|cold|360 / 12|7200 / 240|缺前缀、破损字节、首步 Gram 注错均自动回退。缺件时 K0/K1 与原 CPU 输出逐位相等。Gram 注错另计已消耗 1F|

每臂方法等效 300F/10B。前三路径表是成功成本，中断下界在统计 JSON 另列。生产原件不在本机。夹具的封存父批仅一例使用真实 32² 采样循环，其余记录合成。两格各走过小图真实 K0/K1/B 循环，网络与质量指标均为替身。通过普通 dispatch→execute→get_case→封存→恢复入口，用替身替换服务器外层资产、签字与网络，另测未签卡阻断。首轮指标替身复用了父采样器会修改的字典，六例报错，已修为每次返回新字典后全套通过。未把夹具成本或质量当作实测。

控制时钟要求设备身份、精度、协议和前后采样无其他 PID。缺任一时重放可用的对照，父前缀时钟不可信仍阻止方法时钟门通过。本批同样要求监测明确无竞争。采用 A173 方法等效秒数（共享前缀加本臂后缀）逐图 B/K1 中位数，另报纯后缀中位比。运动 K1 对 K0 无正增益时不判保留成功。SR 为 +.10 dB、≥7 胜、SSIM 不降且 LPIPS 不升。运动为保留 ≥80% 增益、SSIM 严格升且 LPIPS 严格降、比值 ≤1.20。全量逐图与反例保留，复用面板仅供开发筛选。

复用目标 15–20 分钟来自根因报告 §6 排班。A173 历史 3090 每图三臂 71.94/162.72 秒估冷跑 10×(71.94+162.72)/60=39.11 分钟纯采样。运动有共卡混杂，B 的算子与延迟、模型加载、预检、I/O、诊断、统计、回传另计。首个完整配对和逐图墙钟在日志输出。

## 4 交付替身

terminal_v1.draft 只含占位符。临时 Git 仓替换为 40 位测试提交后四行长度为 59、63、62、62。逐字执行时从带空格的 HOME 下 ~/ZAPS 进入，先查缓存，缺件走 2 分钟上限的 HTTPS HTTP/1.1 抓取，避免依赖历史失败的 SSH 启动。用进程级 Git 配置重定向到临时文件服务器，并禁止非 file 协议。实测独立 detached worktree、离线有/无缓存、错误源目录、错误 pin、GPU 默认 1 与覆盖 3、恢复路径、模拟采样与 tee 同时失败。Mac 用替身覆盖 Ubuntu 的 flock、timeout 和 realpath -m，采样入口替换为无 GPU 脚本。未改用户 Git 配置。

按 A173 临时裸库与快进回读机制，只选三份报告及六张重建。先打印完整摘要并 flush，再清代理按 SSH22、SSH443、HTTPS HTTP/1.1 顺序尝试，继承 Git 子命令 180 秒和 SSH 连接 10 秒上限。三个出口成功及全失败、超时、只警告、保留原退出码、重传幂等、旧远端文件保留均作了本地测试。真实认证、GitHub 访问、Ubuntu 依赖、显存与 P0 命中率待核。

## 5 额外 256² 合成探针

下表每格为 J₂/J₀ 与相对正规残余。每组均取同一个合成 r，D 是随机小扰动。没有用真图、训练前缀或真实模型。运动早期正规残余仍约 .38，固定两步没有解到真解。第一次额外用零容差断言逐次单调，补洞 t=0 的第二步增加 8.6443e−7 而触发断言。原有门控容差为 .430906，原正曲率 3.29e−17，终值仍低于零解。复核保留此例，未修改生产容差或迭代次数。

|算子|999|518|24|0|
|---|---:|---:|---:|---:|
|SR|.061763 / .060001|.065322 / .059536|.867687 / .001099|.998177 / 2.04e−7|
|运动|.462327 / .380218|.462660 / .379847|.725389 / .120999|.992216 / .000105|
|高斯|.314437 / .195878|.314690 / .195738|.570235 / .079072|.985189 / 8.81e−5|
|补洞|.002494 / 8.30e−6|.002666 / 7.42e−6|.228480 / 1.86e−7|.961532 / 4.50e−10|

可用第 1 节相同 CPU 环境执行以下复核。

```python
from collections import Counter
import torch
from modules.diffusion_model import _precompute_diffusion_params
from modules.wavelet import OrthogonalDWT2D
from utils.a161_imagenet import operator
from utils.diag_ffhq_four_tasks_unit import original_motion_kernel
from utils.a174.solver import solve
from utils.a174.diagnostics import sr_projection,motion_projection
torch.set_num_threads(1)
rng=torch.Generator().manual_seed(174)
wave=OrthogonalDWT2D(level=3)
ab=_precompute_diffusion_params()["alphas_cumprod"]
x=torch.randn(1,3,256,256,generator=rng)
d=.2+.009*(2*torch.rand(3,256,256,generator=rng)-1)
for task in ("super_resolution","motion_deblur","gaussian_deblur","inpainting"):
    op=operator(dict(task=task,mask_seed=2001000),"cpu",kernel=original_motion_kernel(0))
    y=op.H(x)
    r=y+.05*torch.randn(y.shape,generator=rng)
    for t in (999,518,24,0):
        count=Counter()
        h,p=solve(op,wave,d,r,ab[t],.05,count)
        j=p["objective"]
        print(task,t,p["updates"],"J/J0",j[-1]/j[0],"rel",p["normal_relative"],"M",p["measurements"])
        print("delta2",j[2]-j[1],"tol",128*2**-23*max(1.,j[1]),"curvature",p["steps"][-1]["curvature"])
        assert j[0]>j[-1] and all(b<=a+128*2**-23*max(1.,a) for a,b in zip(j,j[1:]))
    if task in ("super_resolution","motion_deblur"):
        project=(sr_projection if task=="super_resolution" else motion_projection)(op.double(),256)
        _,row,rest,m=project(x.double())
        print(m)
```
