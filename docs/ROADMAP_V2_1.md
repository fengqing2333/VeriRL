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

### Phase 1 — `v2.1.1` 训练非确定性排查与确定性研究模式【P0 — 已完成】
- [x] **逐 Step 训练轨迹审计工具**（`src/verirl/rollout/determinism.py` + `train_grpo` 钩子）：记录 Python/NumPy/Torch CPU/CUDA RNG 摘要、Prompt ID 与输入 token IDs、生成 token IDs、Task/Aux/Total Reward、实际 Advantage、Old/Ref/Current Logprob、KL、Loss、Grad Norm、梯度摘要、可训练参数摘要、Optimizer State 摘要，并自动对比两条轨迹定位首次分叉 Step 与精确阶段。
- [x] **非确定性来源系统排查与可选 `Deterministic Research Mode`**：覆盖 `random`/`numpy`/`torch`/`cuda` 种子、独立采样与训练 RNG、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、`torch.use_deterministic_algorithms(True, warn_only=...)`、SDPA backend（`math` vs `flash`/`mem_efficient`）、TF32 开关、cuDNN 确定性设置及 RNG 状态快照；明确报告硬件/算子对严格确定性的支持与限制，不虚构 bitwise reproducibility。
- [x] **在线重复实验（`runs/v2_1/determinism/`）**：在 `seed=17` 与 `seed=29` 下执行进程严格隔离的默认模式 vs 确定性模式 `A/A` 与 `E/E` 重复实验（各重复 2 次），4/4 default 在 step 0–1 分叉，4/4 det 实现 100% bit-exact（`L2=0.0`, `392/392` 张量一致）。
- [x] **重验 `E/F` 门控实验**：在确定性研究模式下重跑 `E/F`（`seed=17, 29, 53`），3/3 全部在首个全错辅助方差步（step 4 / 4 / 10）精确于 `applied_advantages` 首次分叉，且净 OOD 差异极小（`0.0 / 0.0 / -0.8 pp`）。

### Phase 2 — `v2.1.2` 随机种子解耦与受控因果实验【P0 — 已完成】
- [x] **完全解耦随机种子**：在 `scripts/run_v2_1.py` 及 `GRPOConfig` / `SFTConfig` 中显式分离并记录 `data_seed`、`sft_seed`（含 `lora_init_seed` / `sft_shuffle_seed`）、`schedule_seed`（含正交 `order_seed` 与 `prompt_set_seed`）、`rollout_seed`、`optimizer_seed`、`bootstrap_seed`。
- [x] **四大受控因果实验（`runs/v2_1/causal/`，33 次运行，固定 12 步 × 2 题 × 4 候选 = 96 rollouts/arm）**：
  - **实验一（SFT 初始策略影响）**、**实验二（Rollout 随机性影响）**、**实验三（训练输入顺序 vs 题目集合严格分离）**、**实验四（3×3×2 SFT × Rollout × `{A, D}` 交叉矩阵 + ANOVA SS 方差分解）**全部完成。

### Phase 3 — `v2.1.3` 奖励机制与真实梯度层面验证【P0 — 已完成】
- [x] **固定 Rollout 机制对照与真实梯度测量**（`src/verirl/algorithms/gradient_audit.py`、`scripts/verify_advantage_gradients.py`、`tests/test_advantage_gradients.py`）：完成 8 工况小模型与真实 `Qwen/Qwen2.5-1.5B-Instruct` 精确 token ID 单步梯度实测，验证标准 GRPO 缩放不变性、AdamW 首步缩放不变性抵消 `E` 衰减以及 `F` 门控下残余 KL 梯度回拉更新。

### Phase 4 — `v2.1.4` 独立统计复核与工程可靠性【P1 — 已完成】
- [x] **独立统计复核程序**（`scripts/audit_v2_independent.py`）：零 `torch`、零 `verirl.compare` 导入、12/12 人工判分预期测试集通过，独立复核 V2.0（`<=1e-12`）与 V2.1 全部 33 组因果实验及 ANOVA SS（`max_rate_diff=0.0`）。
- [x] **增强统计展示**（`src/verirl/compare.py`）：新增 `compute_v2_1_extended_multiseed_stats`，分离场景内 SE 与跨种子 SE 并实现两阶段分层 Bootstrap，明示小种子数独立性限制。
- [x] **完整配置指纹与续跑回归测试**（`src/verirl/run_fingerprint.py`、`scripts/run_v2.py`、`scripts/run_v2_1.py`、`tests/test_resume_fingerprint.py`）：22 项参数变更回归测试与产物完整性校验全通过。
- [x] **依赖、版本与 CPU-only 兼容性修复**：`pyproject.toml`、`src/verirl/__init__.py`、`uv.lock` 统一同步至 `2.1.0`，纯 CPU 模拟测试与全量测试全绿。

### Phase 5 — `v2.1.5` V2.0 报告勘误、V2.1 完整报告与跨模型审查【P0 — 已完成】
- [x] 在保留全部 V2.0 原始数据和历史结果前提下，在 `docs/EXPERIMENTS_V2.md`、`README.md`、`CHANGELOG.md` 中完成五项勘误。
- [x] 完成 `docs/EXPERIMENTS_V2_1.md`，更新 `docs/ROADMAP_V2_1.md`、`docs/ROADMAP.md`、`README.md`、`CHANGELOG.md`。
- [x] 完成独立跨模型审查（Codex `gpt-6.3-astra` High），发现的 2 Critical / 6 Major / 3 Minor 全部核验并修复。
- [x] 全量敏感信息扫描、Git 排除校验与 `feat/v2.1` 本地交付完成（详见 [EXPERIMENTS_V2_1.md](EXPERIMENTS_V2_1.md)）。
