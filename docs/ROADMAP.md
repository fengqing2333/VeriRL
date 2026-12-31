# VeriRL 分版本开发路线图

下一版提案见 [V3 逐题复核与 V4 实验计划](ROADMAP_V4.md)。先验证模型能否区分工具不适用与请求缺参，V4 尚未开跑。

当前发布版为 `v3.0.0`（本地分支 `feat/v3`）。V3 全周期研究（前置复核 → V3.0 最小差异数据与基线 → V3.1 解耦排程与梯度审计 → V3.2 预注册 3×3 留出集确认与官方 BFCL v3 外部迁移 → V3.3 0.5B 跨规模验证与复现包）已完成本地交付，详见 [V3 研究报告](EXPERIMENTS_V3.md)、[V3.2 预注册协议](V3_PROTOCOL.md) 与 [V3 路线图](ROADMAP_V3.md)。

历史交付记录完整保留：[v2.1 严谨性与因果实验报告](EXPERIMENTS_V2_1.md)、[v2.1 路线图](ROADMAP_V2_1.md)、[v2.0 实验报告](EXPERIMENTS_V2.md) 与 [v2.0 研究计划](ROADMAP_V2.md)。下文保留 v0.1 至 v1.0 的历史开发记录。

本文档是 `VeriRL` 的权威版本规划。每一版都遵循三条铁律：
1. **单版闭环可用**：每一版结束都有可独立运行、可测试的交付物，不堆未验证代码；
2. **先测试后结论**：核心数学公式（优势、KL、Loss、Mask）必须有确定性数值/梯度单测；
3. **个人可独立掌控（L3 目标）**：核心算法模块保持透明可读，关键计算逻辑可脱稿推导和白板手写。

---

## 总览

| 版本 | 主题 | 核心交付物 | 算力要求 |
|---|---|---|---|
| **v0.1** | 通用 Rollout 协议 + 框架无关诊断器 | 标准 JSONL Schema、`verirl diagnose`、TRL 日志适配器、Markdown 体检报告 | 纯 CPU |
| **v0.2** | 可插拔 Verifier & 强弱评测分离 | `BaseVerifier` / `BaseEvaluator`、Tool-Use 三态首发插件、反事实扰动审计 | 纯 CPU |
| **v0.3** | 白盒 SFT + Online DPO 训练核 | Masked SFT、精对齐 `logprobs`、SFT Merge / 双 Adapter 参考策略、Online DPO | 单卡 4070 (12GB) |
| **v0.4** | 白盒 GRPO / Dr.GRPO + KL 验证 | 组内优势、2×2 归一化开关、`inner_updates` Clip 监控、$k_3$ 玩具分布梯度验证 | 单卡 4070 (12GB) |
| **v0.5** | 正确性感知分项优势 + 3 组核心实验 | `Correctness-Aware Group Advantage`、`verirl compare`、三组受控实证报告 | 4070 + 可选云卡 3B |
| **v1.0** | Text-to-SQL 第二插件 + 正式开源 | 单库弱验证 vs 多库强评测 SQL 插件、完整文档/CI/案例、打 `v1.0.0` Tag | 4070 + CPU |

---

## v0.1 — 通用 Rollout 日志协议 & 框架无关诊断器（MVP）[已完成 — `v0.1.0`]

**目标**：不依赖 GPU、不绑定训练框架，先交付一个任何做 RLVR 的人都能直接拿来用的「RL 训练体检仪」。

### 范围与交付
- [x] `src/verirl/schema.py`：定义严格的 `RolloutRecord` JSONL 协议：
  - 必填字段：`step`、`prompt_id`、`group_id`、`completion_id`、`prompt`、`completion`、`completion_tokens`、`rewards`（拆分为 `task_reward` + `aux_rewards` 字典 + `total_reward`）、`action_type`、`error_tag`；
  - 可选字段：`eval_success`（独立 Held-out 评测真值）、`logprob_mean`、`entropy_mean`、`kl_mean`、`metadata`；
  - 严格校验：拒绝缺字段、非法数值（NaN/Inf）、不一致的 `total_reward` 口径或重复主键。
- [x] `src/verirl/diagnostics/`：
  1. **零方差组细粒度分类**：统计总零方差组、任务正确性零方差组、**全错但存在辅助奖励方差的组（All-Wrong Aux-Variance Groups）**、有效对照组占比；
  2. **缩放不变性与辅助优势占比（`Auxiliary Advantage Ratio`）**：计算常规 GRPO 标准化下，全错辅助组贡献的绝对优势占比，并直接给出“调小辅助权重 $\lambda$ 仍不改变标准化优势”的诊断提示；
  3. **Reward–Success Gap**：按 step 对比训练总奖励均值与独立评测 `eval_success` 曲线，自动标记背离拐点（Reward 涨而 Success 跌）；
  4. **动作与长度漂移（Action & Length Drift）**：追踪各类 `action_type`（如 `call` / `clarify` / `refuse`）占比变化，以及正/负样本回复长度分化；
  5. **可疑作弊错题本（Hacking Casebook）**：自动抽取 Top-K「高 `total_reward` 但 `eval_success == False` 或长度异常」的样本对照展示。
- [x] `src/verirl/adapters/`：提供轻量适配器（含 `TRL` 回调导出示例与 `generic` 字段映射），将外部框架 rollout 转为 `VeriRL` 标准 JSONL。
- [x] `verirl diagnose <rollouts.jsonl> --out <report.md>` 与 `verirl convert` CLI 命令。

### 验收门禁
- [x] `pytest` 全通过：包含「全错组辅助奖励权重缩放到 0.1 倍时标准 GRPO 优势不变」的精确数值断言、异常脏日志拒绝测试、Report 端到端生成测试；
- [x] 附带 `examples/sample_hacking_rollouts.jsonl` 示例文件（Synthetic Case Study），单条命令即可生成可读 Markdown 体检报告。

---

## v0.2 — 可插拔 Verifier 协议 & 强弱双评测架构（Tool-Use 插件）[已完成 — `v0.2.0`]

**目标**：建立「Training Verifier（训练给分）」与「Held-out Evaluator（独立判真）」分离的插件架构，切入结构化工具调用场景中真实存在的三态决策痛点（在抑制缺参误调用的同时，避免模型滑向完整请求过度追问与懒惰拒答）。

### 范围与交付
- [x] `src/verirl/verifiers/base.py`：统一 `TrainingVerifier`（返回分项 reward + `action_type` + `error_tag`）与 `HeldoutEvaluator`（返回端到端真值与行为分类指标：Correct Call、False Call、Over-Clarification、False Refusal、Group Success）。
- [x] `src/verirl/verifiers/tool_use.py`：首发工具调用三态插件：
  - 支持直接调用（完整参数）、缺参追问、无可用工具拒答三态判定；
  - 内置 4 套可配置训练奖励配方（`R0` 纯任务正确性、`R1` 正确性+格式、`R2` 正确性+格式+误调用惩罚、`R3` 正确性门控辅助奖励），用于后续受控对照；
  - 支持反事实一致性检查（Counterfactual Consistency：在无关编号/表述扰动前后检测决策是否翻转）。
- [x] `src/verirl/verifiers/evaluation.py` & `verirl eval` CLI：输出 `Verifier Score vs Held-out Metrics` 差异报告并支持 `--out-rollouts` 直接串联 `verirl diagnose`。

### 验收门禁
- [x] 构造覆盖格式刷分、虚假参数抄写、过度追问、懒惰拒答、合法边界调用的单元测试集，确保 Verifier 与 Evaluator 行为 100% 确定；
- [x] 可离线对模型预测 JSONL 一键输出 `Verifier Score vs Held-out Metrics` 差异报告。

---

## v0.3 — 纯 PyTorch 白盒监督与偏好核（SFT + Online DPO）[已完成 — `v0.3.0`]

**目标**：落地干净、可验证梯度的白盒训练基础设施，并打通本地 RTX 4070（12GB）的显存与速度基线。

### 范围与交付
- [x] `src/verirl/rollout/logprobs.py`：精确处理 prompt/completion 拼接、left-padding 偏移、shift logits 与 completion-only mask，保证 logprob 计算零错位。
- [x] `src/verirl/algorithms/sft.py`：Assistant-only Masked Cross-Entropy、梯度累积与有效 token 归一化。
- [x] `src/verirl/algorithms/dpo.py`：手写 DPO Loss + On-policy 采样配对（从当前策略生成多条回复，经 Verifier 打分后按显著分差构造 Chosen/Rejected）。
- [x] **Reference Policy 规范管理**（`src/verirl/algorithms/reference.py`）：提供显式 `merge_and_unload()` 合并 SFT LoRA 后再初始化 RL LoRA 的标准流程与冻结 SFT Adapter + 可训练 Policy Adapter 双适配器方案，确保 Reference Policy 精确等于 SFT 后策略而非原始基座。
- [x] `src/verirl/data/tool_use_gen.py` & `scripts/generate_tool_use_data.py`：确定性中英文三态 Tool-Use 训练/验证/OOD 数据生成器（域内外 schema 与参数名严格不相交）。
- [x] `scripts/bench_4070.py`：实测 Qwen2.5-1.5B-Instruct（BF16 + LoRA r=16 + Grad Checkpointing）在 4070 12GB 上的显存峰值与步时。

### 验收门禁
- [x] 单元测试：20 条玩具样本的 SFT / DPO 过拟合测试与参考公式数值对齐（误差 $< 10^{-5}$）；
- [x] 实测记录本地 4070 的显存上限、最大安全 batch 与耗时（SFT `4×512`: 7502.7 MiB / 0.6464 s；`2×1024`: 7506.7 MiB / 0.6631 s；Online DPO `2×4` 生成: 6593.7 MiB / 6.9938 s）。

---

## v0.4 — 纯 PyTorch 白盒 GRPO / Dr.GRPO 核 & KL 梯度验证 [已完成 — `v0.4.0`]

**目标**：独立实现完整的白盒 GRPO 训练循环，把所有后训练高频面试底层细节做成可测、可观测的代码与日志。

### 范围与交付
- [x] `src/verirl/rollout/sampler.py`：单卡分批 Rollout（左填充批量生成 + KV Cache）、生成与反传显存阶段分离、自动落盘为 `v0.1` 标准 JSONL。
- [x] `src/verirl/algorithms/advantages.py`：支持标准 GRPO、Dr.GRPO 及独立拆解的 **2×2 归一化开关**（回复长度归一化 on/off × 组内标准差归一化 on/off）+ 细粒度零方差组过滤选项（`none` / `total` / `task`）。
- [x] `src/verirl/algorithms/kl.py` & `scripts/verify_kl_gradients.py`：实现 $k_1$ / $k_3$ KL 估计器，并附带**小型离散分布精确 KL vs 采样估计梯度对照脚本**（直观厘清“数值无偏”与“反向传播梯度”的差异）。
- [x] `src/verirl/algorithms/grpo.py` & `src/verirl/train_runner.py`：
  - 明确区分 `Reference Policy`、`Old Policy`、`Current Policy`；
  - 支持可配置 `inner_updates >= 1`，每步统计 `ratio` 分布、`clip_frac`、策略熵与 KL 散度；
  - 接入 `verirl train --config <yaml>` CLI 与 4070 12GB 示例配置（`configs/`）。

### 验收门禁
- [x] `inner_updates == 1` 时断言 `ratio == 1.0` 且 `clip_frac == 0.0`；`inner_updates > 1` 时验证真实 Clip 触发；
- [x] 本地 4070 稳定跑通 Qwen2.5-1.5B-Instruct 的 SFT → GRPO 闭环（SFT 4684.9 MiB / GRPO 4960.3 MiB 峰值显存），且产出日志无缝通过 `verirl diagnose`。

---

## v0.5 — 正确性感知分项优势（核心改进）与 3 组受控主实验 [已完成 — `v0.5.0`]

**目标**：针对全错组缩放不变性导致的辅助奖励放大问题，实现改进优势算法，并跑出扎实、诚实、可复现的 3 组核心实证。

### 范围与交付
- [x] 在 `src/verirl/algorithms/advantages.py` 实现 **Correctness-Aware Group Advantage**：
  - 将任务优势 $A_i^{\text{task}}$ 与辅助优势 $A_i^{\text{aux}} = R_i^{\text{aux}} - \bar{R}^{\text{aux}}$ 解耦，并通过组内完成状态门控 $g(x)$ 控制辅助项作用（全错组抑制或衰减辅助更新、部分/全成功组按策略启用）；
  - 记录实验边界：不预设必胜，同时分析冷启动、初始成功率门槛与任务奖励不对称边界。
- [x] 实现 `verirl compare <run_a> <run_b> ...`（`src/verirl/compare.py`）：对齐相同测试题与配对统计，输出多算法对比表（含生成 token 预算、GPU 耗时、域内与 OOD 泛化、过度追问率、误调用率与配对胜负差）。
- [x] 在本地 RTX 4070（12GB）上用 `Qwen/Qwen2.5-1.5B-Instruct` 完成 **3 组核心受控实验**（`scripts/run_experiments.py`）：
  1. **后训练算法对照**：Base vs SFT vs SFT+Online DPO vs SFT+GRPO；
  2. **缩放不变性与分项门控消融**：同 SFT 起点对比 Standard GRPO vs Dr.GRPO vs Correctness-Aware GRPO；
  3. **底层机制微实验**：离散分布 $k_1/k_3$ KL 梯度对照、`inner_updates=1/2/4` 的 `ratio`/`clip_frac` 变化、以及细粒度零方差组过滤的采样效率。

### 验收门禁
- [x] 所有结论均有 `scripts/run_experiments.py`、固定随机种子与本地 4070 实测数据支撑；
- [x] 产出公开可读的实验分析文档 `docs/EXPERIMENTS.md`。

---

## v1.0 — 跨任务扩展（Text-to-SQL 双库验证插件）与正式发布 [已完成 — `v1.0.0`]

**目标**：验证 `VeriRL` 的通用插件化能力，完成开源级打磨并发布 `v1.0.0`。

### 范围与交付
- [x] `src/verirl/verifiers/text_to_sql.py`：
  - 基于内存 SQLite 实现第二个可插拔任务（含只读 authorizer 与 DDL/DML/PRAGMA 安全拦截）；
  - **弱 Training Verifier**（单数据库执行对比结果集）vs **强 Held-out Evaluator**（多分布变异数据库执行，抓出 `false_positive_single_db` 伪正确 SQL）；
  - 复验 `verirl eval --task text_to_sql` → `verirl diagnose` 与分项优势机制在跨任务场景下的表现（附 `examples/text_to_sql_*.jsonl` 合成示例）。
- [x] 开源工程打磨：完善 `README.md`（三层架构、5 条 CLI 快速上手、RTX 4070 实证摘要、`TRL` `VeriRLTRLCallback` 集成示例）、完整 `pytest`（含 `torch` 可选隔离）+ `ruff` 纯 CPU GitHub Actions CI（`.github/workflows/ci.yml`），正式发布 `v1.0.0`。
