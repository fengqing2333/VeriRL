# VeriRL v2.1.0 科研严谨性与工程可靠性研发路线图

**目标版本**：`v2.1.0`（开发分支 `feat/v2.1`，基于 `feat/v2.0` @ `70100ef`；独立实验输出目录 `runs/v2_1/`，完整保留 `runs/v2/` 全部历史产物）

**核心目标**：针对外部独立审查在 V2.0 中指出的五类科研严谨性与工程复现问题（训练非确定性导致的提前分叉、单一种子耦合 SFT/输入计划/采样、优势占比不等同于真实梯度、统计复核共享核心模块及小样本独立性限制、配置指纹不完整与 V2.0 报告多处表述偏差），逐项以可验证证据排查、重构、补跑受控实验并交付独立复核报告，为后续 V3.0 算法创新建立可信基线。

---

## 1. 外部独立审查核实结果（基于 `runs/v2/formal` 原始日志实证）

| 审查项 | 本地原始日志实证核查结果 | 结论 |
|---|---|---|
| **E/F 及 A/C、B/D 在首次门控/奖励差异前即发生分叉** | 实测 `runs/v2/formal`：`seed=17` E/F step 0 候选与 loss 完全一致，但 step 0 `grad_norm` 已出现 `1.1e-7` 差异（`0.63951205` vs `0.63951194`），step 1 `max_lp_diff=1.455e-3`，step 2 生成分叉；`seed=29` step 2 `max_lp_diff=1.282e-2`，step 11 分叉；`seed=53` step 0 内两轮 inner update 即致 loss 差 `2.42e-4`，step 3 分叉。 | **已证实（P0）** |
| **V2.0 报告将 Seed 29 `F vs E` 误述为 `38.8% → 0.0%`** | 实测 `seed=29`：`D → E` 为 `38.8% → 4.8%`（分项解耦主效），`E → F` 为 `4.8% → 0.0%`（全错门控净效），`D → F` 为 `38.8% → 0.0%`。 | **已证实（P0 勘误）** |
| **V2.0 报告将 Seed 17 组 B 误归为过度澄清** | 实测 `seed=17` 组 B OOD：`correct_call = 95.8%`，`false_call = 47.2%`，`over_clarification = 2.1%`，属明显过度调用而非过度澄清。 | **已证实（P0 勘误）** |
| **单一种子同时控制 SFT、输入顺序与 Rollout 采样** | `scripts/run_v2.py` 使用同一 `seed` 驱动 `SFT`、`build_v2_prompt_schedule` 与 `GRPO`，无法将 `seed=29` 退化直接归因于 SFT 初始化。 | **已证实（P0 勘误 + 解耦实验）** |
| **`D - A` 归因于判分器过于笼统** | `D` 与 `A` 同时改动奖励配方（`R2 → R1`）和判分严格度（`loose → strict`），需按 `C-A`/`D-B` 归因判分器、`B-A`/`D-C` 归因奖励配方，并单列交互项 `(D-C)-(B-A)`。 | **已证实（P0 勘误）** |
| **GRPO 断点续跑指纹未覆盖全部超参 & `uv.lock` 停留在 `0.2.0`** | `scripts/run_v2.py:1213` 仅哈希 `arm/spec/model_name/seed/prompt_ids`；`uv.lock:777` `verirl` 仍为 `0.2.0`。 | **已证实（P1 修复）** |

---

## 2. 分阶段实施计划与验收门禁

### Phase 1 — `v2.1.1` 训练非确定性排查与确定性研究模式【P0】
- [ ] **逐 Step 训练轨迹审计工具**（`src/verirl/rollout/determinism.py` + `train_grpo` 钩子）：记录 Python/NumPy/Torch CPU/CUDA RNG 摘要、Prompt ID 与输入 token IDs、生成 token IDs、Task/Aux/Total Reward、实际 Advantage、Old/Ref/Current Logprob、KL、Loss、Grad Norm、梯度摘要、可训练参数摘要、Optimizer State 摘要，并自动对比两条轨迹定位首次分叉 Step 与精确阶段。
- [ ] **非确定性来源系统排查与可选 `Deterministic Research Mode`**：覆盖 `random`/`numpy`/`torch`/`cuda` 种子、独立采样与训练 RNG、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、`torch.use_deterministic_algorithms(True, warn_only=...)`、SDPA backend（`math` vs `flash`/`mem_efficient`）、TF32 开关、cuDNN 确定性设置及 RNG 状态快照；明确报告硬件/算子对严格确定性的支持与限制，不虚构 bitwise reproducibility。
- [ ] **在线重复实验（`runs/v2_1/determinism/`）**：在 `seed=17` 与 `seed=29` 下执行默认模式 vs 确定性模式的 `A/A` 与 `E/E` 重复实验（各重复 2 次），报告首次分叉 Step、Token/Reward/Advantage/预测一致率、参数 L2/Linf 差、指标差与耗时/显存开销。
- [ ] **重验 `E/F` 门控实验**：在确定性研究模式下重跑 `E/F`（`seed=17, 29, 53`），区分门控生效前差异、首次有效门控事件与门控后分叉；并补充固定 Rollout + 相同初始权重的单步更新实验隔离门控真实影响。

### Phase 2 — `v2.1.2` 随机种子解耦与受控因果实验【P0】
- [ ] **完全解耦随机种子**：在 `scripts/run_v2_1.py` 及 `GRPOConfig` / `SFTConfig` 中显式分离并记录 `data_seed`、`sft_seed`（含 `lora_init_seed` / `sft_shuffle_seed`）、`schedule_seed`（含独立 `order_seed` 与 `prompt_set_seed`）、`rollout_seed`、`optimizer_seed`、`bootstrap_seed`。
- [ ] **四大受控因果实验（`runs/v2_1/causal/`，固定 12 步 × 2 题 × 4 候选 = 96 rollouts/arm）**：
  - **实验一（SFT 初始策略影响）**：固定数据集、`schedule_seed=42`、`rollout_seed=101`，变化 `sft_seed ∈ {17, 29, 53}`（组 `A`、`D`，复用实验四对应切片）。
  - **实验二（Rollout 随机性影响）**：固定同一 SFT checkpoint 与 `schedule_seed=42`，变化 `rollout_seed ∈ {101, 202, 303}`（组 `A`、`D`，复用实验四对应切片）。
  - **实验三（训练输入顺序 vs 题目集合影响）**：固定 SFT 与 `rollout_seed=101`，分别仅改变**相同题目集合的排列顺序**（`order_seed ∈ {0, 1, 2}`）与改变**训练题目集合**（`prompt_set_seed ∈ {42, 100, 200}`），不混淆两变量。
  - **实验四（3×3×2 SFT × Rollout 交叉实验）**：`sft_seed ∈ {17, 29, 53}` × `rollout_seed ∈ {101, 202, 303}` × `arm ∈ {A, D}`，共 18 次受控 GRPO 训练，报告全套行为指标、有效对照组、全错辅助占比、Call Attempt Rate、Pass@G 与方差分解。

### Phase 3 — `v2.1.3` 奖励机制与真实梯度层面验证【P0】
- [ ] **固定 Rollout 机制对照与真实梯度测量**（`src/verirl/algorithms/gradient_audit.py`、`scripts/verify_advantage_gradients.py`、`tests/test_advantage_gradients.py`）：
  - 在 `D`（Standard GRPO）、`E`（Decoupled `g=1`）、`F`（Decoupled `g=0`）下覆盖全部 8 类工况（全对、全错同格式、全错异格式、部分对、全错异任务分、极低成功率、辅助权重变化、不同 Group Size）。
  - 在小模型与真实 `Qwen/Qwen2.5-1.5B-Instruct` 单步固定候选上直接测量**策略梯度、KL 正则梯度、总梯度、裁剪前后范数、梯度余弦相似度与 AdamW 实际参数更新量**，清晰界定门控可消除与无法消除的更新信号。

### Phase 4 — `v2.1.4` 独立统计复核与工程可靠性【P1】
- [ ] **独立统计复核程序**（`scripts/audit_v2_independent.py`）：不调用 `verirl.compare` 核心汇总统计函数，直接从冻结任务与原始预测独立复算全部指标、配对胜平负、多种子统计、2×2 交互与 Bootstrap CI，附带独立人工定义判分预期测试集，复核 V2.0 与 V2.1 两套实验并明确共享依赖与残余盲区。
- [ ] **增强统计展示**（`src/verirl/compare.py`）：补充逐种子原始值、跨种子均值/标准差/最小最大值、场景内抽样波动 vs 跨种子波动分解、分层两阶段 Bootstrap 及小种子数独立性限制声明。
- [ ] **完整配置指纹与续跑回归测试**（`scripts/run_v2.py`、`scripts/run_v2_1.py`、`tests/test_resume_fingerprint.py`）：覆盖全部训练超参、模型修订、数据与 SFT 摘要、全部种子、生成/优势/判分/输入计划/确定性/精度/算法版本，并在恢复前验证权重/预测/日志/摘要完整性。
- [ ] **依赖、版本与 CPU-only 兼容性修复**：同步更新 `pyproject.toml`、`src/verirl/__init__.py`、`uv.lock` 至 `2.1.0`，验证纯 CPU 环境测试、`train` 可选依赖测试、Ruff 与旧 CLI 向后兼容。

### Phase 5 — `v2.1.5` V2.0 报告勘误、V2.1 完整报告与跨模型审查【P0】
- [ ] 在保留全部 V2.0 原始数据和历史结果前提下，在 `docs/EXPERIMENTS_V2.md`、`README.md`、`CHANGELOG.md` 中添加明确勘误并逐条修正五类问题。
- [ ] 完成 `docs/EXPERIMENTS_V2_1.md`，更新 `docs/ROADMAP_V2_1.md`、`docs/ROADMAP.md`、`README.md`、`CHANGELOG.md`。
- [ ] 调度独立模型（Codex High）对 V2.1 核心代码、统计复核与报告进行交叉审查并逐条核验修复。
- [ ] 全量敏感信息扫描、Git 排除校验与 `feat/v2.1` 本地阶段提交。
