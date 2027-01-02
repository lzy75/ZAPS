# A174 独立工作树变更日志

- 2026-12-30 · 测测 · A174_cond_gaussian_v1.md、run_a174.sh、utils/a174/、reports/20261230_a174_cond_gaussian/ · 新增条件高斯均值校正双格快筛和 CPU 验证，追查 A173 的 ImageNet 超分退化，独立初评待办。
- 2026-12-30 · 测测 · a174.sh、projects/run_a174.sh、A174_cond_gaussian_v1.md、utils/a174/、implementation_verification_v2.md · 按初评 R1–R4 补足封存复验、续跑保护、回传目标和 GPU 身份核验，待独立复评。
- 2026-12-30 · 测测 · a174.sh、projects/run_a174.sh、A174_cond_gaussian_v1.md、utils/a174/、implementation_verification_v3.md · 按复评 R1–R3 绑定原件、只读检查断点并固定首取来源，运动格缺前缀可比证明时同种子冷跑，待独立复评。

- 2026-12-31 · 测测 · A175_sr_mechanism_v1.md、run_a175.sh、utils/a175/、reports/20261231_a175_sr_mechanism/ · 从 A174 双签提交派生六例离线机制诊断，27 项 CPU 验证通过，待独立初评和方向签结，未发布。
- 2027-01-02 · 测测 · A176_suffix_v1.md、run_a176.sh、utils/a176/、reports/20270102_a176_suffix/ · A175 双签版派生六例双向完整后缀诊断，逐图严格过半，44 项 CPU 回归通过，未推送、未跑 GPU，待双评。
- 2027-01-02 · 测测 · A176_suffix_v1.md、utils/a176/、reports/20270102_a176_suffix/implementation_verification_v2.md · 分开本轮同种子冷跑判定与 A174/A175 历史归因，45 项 CPU 回归通过，待独立复评和方向签批。
