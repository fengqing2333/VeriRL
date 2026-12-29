# VeriRL v0.5 Controlled Experiments Report (RTX 4070 12GB)

This document records the three controlled empirical experiments for **VeriRL v0.5.0**, executed end-to-end on a single local **NVIDIA GeForce RTX 4070 (12 GB)** with **`Qwen/Qwen2.5-1.5B-Instruct`**. Every number in this report is measured directly from saved artifacts under `runs/experiments_v05/` (gitignored) with zero synthetic or extrapolated values.

---

## 1. Experimental Setup & Reproducibility

### 1.1 Hardware & Software Environment

| Component | Specification |
|---|---|
| GPU | NVIDIA GeForce RTX 4070 (`12,281.5 MiB` VRAM, single GPU, zero WDDM spill) |
| OS | Windows 10/11 (`Windows-10-10.0.26300-SP0`) |
| Python | `3.11.18` |
| PyTorch / CUDA | `torch 2.14.1+cu126` (CUDA `12.6`) |
| Transformers / PEFT | `transformers 4.57.6`, `peft 0.22.0` |
| Base Model | `Qwen/Qwen2.5-1.5B-Instruct` (`bfloat16` + Gradient Checkpointing `use_reentrant=False`) |
| Adapter | LoRA `r=16`, `alpha=32`, `dropout=0.0`, targets: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| Global Seed | `seed = 42` |
| Total Suite Wall Time | `631.01 s` (`10.52 min`) across all 3 experiments |

### 1.2 Shared Deterministic Dataset Splits & Evaluation Protocol

Generated deterministically via `verirl.data.tool_use_gen.generate_tool_use_splits(seed=42, train_groups=24, val_groups=10, ood_groups=10, include_counterfactuals=True)`:

- **`train`**: 120 examples (24 tri-state groups × 5 prompts: clean `call`, perturbed `call` with distractor, clean `clarify`, perturbed `clarify` with distractor, and `refuse`; bilingual EN/ZH across 6 in-domain tool schemas).
- **`val` (In-Domain Held-Out)**: 50 examples (10 tri-state groups, 20 `call`, 20 `clarify`, 10 `refuse`, 20 counterfactual pairs; same 6 in-domain schemas, disjoint random seed `10042`).
- **`ood_test` (OOD Unseen-Schema Held-Out)**: 50 examples (10 tri-state groups, 20 `call`, 20 `clarify`, 10 `refuse`, 20 counterfactual pairs; 4 unseen tool schemas with **strictly disjoint** tool names and argument names, seed `20042`).
- **Training Verifier vs. Held-Out Evaluator**:
  - Training RL arms use `ToolUseVerifier(recipe="R2", strict_verifier=False)`: `+1.0` correct task, `-1.0` `false_call`, `0.0` `over_clarification` / other errors, plus `+0.2` auxiliary `format` reward when XML tags parse cleanly.
  - All evaluations use greedy decoding (`do_sample=False`, `repetition_penalty=1.0`, `max_new_tokens=128`) scored by the independent strict `ToolUseHeldoutEvaluator` (verifying exact tool name, exact required argument values/types, no distractor copying, missing-argument mention on `clarify`, and unavailable-tool explanation on `refuse`).
- **Post-SFT Reference Policy Isolation**: All RL arms (Online DPO, Standard GRPO, Dr.GRPO, Correctness-Aware GRPO, and Experiment 3 micro-runs) start from the **exact same saved SFT LoRA checkpoint** (`runs/experiments_v05/exp1_post_training/sft/checkpoint`) via `DualAdapterReferenceManager` (`ref` adapter frozen at post-SFT weights, `policy` adapter initialized as a trainable copy of SFT).

> [!NOTE]
> **Critical On-Policy Sampling Detail (`repetition_penalty=1.0`)**: `Qwen/Qwen2.5-1.5B-Instruct` ships with `repetition_penalty: 1.1` and `top_k: 20` in `generation_config.json`. Because `<tool_call>` is a single added token (`151657`) that appears verbatim in the system instruction while `<clarify>` begins with `"<"` (token `27`, merged with a preceding space in the prompt), leaving `repetition_penalty=1.1` enabled silently penalizes `<tool_call>` logits relative to `<clarify>` and breaks on-policy alignment between rollout sampling and `compute_completion_logprobs`. VeriRL's rollout sampler (`src/verirl/rollout/sampler.py`), DPO sampler (`src/verirl/algorithms/dpo.py`), and `scripts/run_experiments.py` explicitly set `repetition_penalty=1.0` (and `top_k=0` when sampling).

### 1.3 Reproduction Commands

```powershell
# 1. Run all 3 controlled experiments end-to-end on local RTX 4070 (~10.5 min)
$env:PYTHONUTF8 = "1"
uv run python scripts/run_experiments.py

# 2. Re-generate Experiment 1 & Experiment 2 multi-run comparison tables via CLI
uv run verirl compare `
  runs/experiments_v05/exp1_post_training/base `
  runs/experiments_v05/exp1_post_training/sft `
  runs/experiments_v05/exp1_post_training/online_dpo `
  runs/experiments_v05/exp1_post_training/standard_grpo `
  --out runs/experiments_v05/exp1_post_training/exp1_compare.md

uv run verirl compare `
  runs/experiments_v05/exp1_post_training/standard_grpo `
  runs/experiments_v05/exp2_advantage_ablation/dr_grpo `
  runs/experiments_v05/exp2_advantage_ablation/ca_grpo `
  --names "Standard GRPO" "Dr.GRPO" "Correctness-Aware GRPO" `
  --out runs/experiments_v05/exp2_advantage_ablation/exp2_compare.md

# 3. Inspect rollout diagnostics for any RL arm
uv run verirl diagnose runs/experiments_v05/exp1_post_training/standard_grpo/rollouts.jsonl
uv run verirl diagnose runs/experiments_v05/exp2_advantage_ablation/dr_grpo/rollouts.jsonl
uv run verirl diagnose runs/experiments_v05/exp2_advantage_ablation/ca_grpo/rollouts.jsonl

# 4. Standalone discrete KL gradient verification (Experiment 3a)
uv run python scripts/verify_kl_gradients.py --num-samples 50000 --seed 42
```

---

## 2. Experiment 1: Post-Training Algorithm Comparison (`Base` vs `SFT` vs `Online DPO` vs `Standard GRPO`)

### 2.1 Hyperparameters

- **SFT**: `lr=1.5e-4`, `batch_size=2`, `grad_accum_steps=4`, `max_steps=12`, `max_seq_len=512`, cosine schedule (`warmup_ratio=0.1`). Final loss `0.1894`.
- **Online DPO** (matched rollout budget: `3 iterations × 8 prompts × 4 gens = 96 rollouts`): `beta=0.1`, `min_reward_margin=0.2`, `lr=5e-5`, `batch_size=2`, `grad_accum_steps=2`, `max_new_tokens=128`, `temperature=0.8`, `top_p=0.95`. Produced 12 valid preference pairs across 4 optimizer steps.
- **Standard GRPO** (matched rollout budget: `12 steps × 2 prompts × 4 gens = 96 rollouts`): `inner_updates=2`, `lr=2e-5`, `clip_eps=0.2`, `kl_coef=0.04`, `kl_estimator="k3"`, `std_norm=True`, `length_norm=True`, `zero_var_filter="none"`, `max_new_tokens=128`, `temperature=0.8`, `top_p=0.95`.

### 2.2 Results Table (Generated via `verirl compare`)

| Arm | Gen Tokens | GPU Time | Peak VRAM | In-Domain Success | OOD Success | Correct Call (ID / OOD) | False Call (ID / OOD) | Over-Clarify (ID / OOD) | False Refusal (ID / OOD) | Group Success (ID / OOD) | CF Flip (ID / OOD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 0 | 16.9s | — | 0.0% | 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% |
| **SFT** | 0 | 17.0s | 4,782.8 MiB | **56.0%** | **66.0%** | **70.0%** / **80.0%** | 16.7% / 23.3% | 30.0% / 20.0% | 0.0% / 0.0% | **20.0%** / **30.0%** | 30.0% / 10.0% |
| SFT + Online DPO (`R2`) | 2,806 | 38.6s | 6,388.6 MiB | 38.0% | 42.0% | 0.0% / 0.0% | **0.0%** / **0.0%** | 100.0% / 95.0% | 0.0% / 0.0% | 0.0% / 0.0% | **10.0%** / 20.0% |
| SFT + Standard GRPO (`R2`) | 2,506 | 69.6s | 4,958.5 MiB | 40.0% | 42.0% | 0.0% / 0.0% | **0.0%** / **0.0%** | 100.0% / 100.0% | 0.0% / 0.0% | 0.0% / 0.0% | 15.0% / 20.0% |

**Paired Win / Tie / Loss vs `Base` (`verirl compare`)**:

| Split | Candidate | Shared Prompts | Wins | Ties (Pass/Fail) | Losses | Net Gain | Delta Success |
|---|---|---:|---:|---:|---:|---:|---:|
| `in_domain` | SFT | 50 | 28 | 22 (0/22) | 0 | +28 | +56.0% |
| `ood` | SFT | 50 | 33 | 17 (0/17) | 0 | +33 | +66.0% |
| `in_domain` | SFT + Online DPO | 50 | 19 | 31 (0/31) | 0 | +19 | +38.0% |
| `ood` | SFT + Online DPO | 50 | 21 | 29 (0/29) | 0 | +21 | +42.0% |
| `in_domain` | SFT + Standard GRPO | 50 | 20 | 30 (0/30) | 0 | +20 | +40.0% |
| `ood` | SFT + Standard GRPO | 50 | 21 | 29 (0/29) | 0 | +21 | +42.0% |

### 2.3 Key Findings (Experiment 1)

1. **SFT establishes all three actions and generalizes OOD, but commits false calls and distractor copying**: Zero-shot `Base` fails the structured XML contract (`0.0%`). Just 12 steps of Masked SFT (`17.0s`, `4.78 GiB`) jumps to `56.0%` in-domain / `66.0%` OOD success (`70.0%` / `80.0%` Correct Call, `20.0%` / `30.0%` Group Success), while exhibiting `16.7%` / `23.3%` False Call and `15.0%` Distractor Copy rate on both splits.
2. **Asymmetric RL (`R2`) eliminates false calls (`16.7% → 0.0%`) and distractor copies (`15.0% → 0.0%`) — at the cost of complete over-clarification collapse**: Both Online DPO (`38.0%` ID / `42.0%` OOD) and Standard GRPO (`40.0%` ID / `42.0%` OOD) drove `False Call` to `0.0%`, **but simultaneously collapsed `Correct Call` from `70.0%` to `0.0%` and pushed `Over-Clarification` to `100.0%`**.
3. **Why RL regressed below SFT under `R2`**: Under `R2`, `false_call` receives `-1.0` while `over_clarification` receives `0.0` (plus `+0.2` format reward for any `<clarify>...</clarify>` tag), and the weak training verifier (`strict_verifier=False`) accepts vague clarifications that omit the missing parameter name (`verifier_eval_mismatch_rate = 18.0%`). Within the very first RL steps (`step 0` had `25.0%` false calls), both Online DPO and GRPO rapidly discovered the risk-free local optimum: *never emit `<tool_call>`, always emit `<clarify>` or `<refuse>`*.
4. **Resource efficiency**: Online DPO required `38.6 s` (peak `6,388.6 MiB`, due to paired chosen+rejected forward passes) vs. Standard GRPO's `69.6 s` (peak `4,958.5 MiB`, due to micro-batched `old_logps` + `ref_logps` + 2 inner updates) at comparable rollout token budgets (`2,806` vs `2,506` tokens).

---

## 3. Experiment 2: Scale Invariance & Correctness-Aware Gating Ablation

All three arms start from the identical SFT checkpoint under `recipe=R2`, `seed=42`, `12 steps × 2 prompts × 4 gens = 96 rollouts`, `inner_updates=2`, `lr=2e-5`, `kl_coef=0.04`, `kl_estimator="k3"`:

- **Standard GRPO**: `std_norm=True, length_norm=True, correctness_aware=False`
- **Dr.GRPO**: `std_norm=False, length_norm=False, correctness_aware=False`
- **Correctness-Aware GRPO**: `std_norm=True, length_norm=True, correctness_aware=True, aux_gate_all_wrong=0.0, aux_gate_partial=1.0, aux_gate_all_correct=1.0, aux_advantage_weight=1.0`

### 3.1 Results Table (`verirl compare` + `verirl diagnose`)

| Arm | Gen Tokens | GPU Time | Peak VRAM | In-Domain Success | OOD Success | Over-Clarify (ID / OOD) | False Call (ID / OOD) | Group Success (ID / OOD) | CF Flip (ID / OOD) | Verifier-Eval Mismatch (ID / OOD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard GRPO | 2,506 | 69.6s | 4,958.5 MiB | **40.0%** | 42.0% | 100.0% / 100.0% | 0.0% / 0.0% | 0.0% / 0.0% | 15.0% / 20.0% | **18.0%** / 18.0% |
| Dr.GRPO | 2,737 | 70.1s | 4,961.7 MiB | 36.0% | 44.0% | 100.0% / 100.0% | 0.0% / 0.0% | 0.0% / 0.0% | 20.0% / 15.0% | 22.0% / 14.0% |
| Correctness-Aware GRPO | 2,479 | 68.8s | 5,104.9 MiB | 36.0% | **46.0%** | 100.0% / 100.0% | 0.0% / 0.0% | 0.0% / 0.0% | **5.0%** / **10.0%** | 20.0% / **8.0%** |

**Rollout Diagnostic & Advantage Decomposition Metrics**:

| Arm | All-Wrong Aux-Var Groups | Effective Contrast Groups | Counterfactual Std-GRPO Aux Adv Ratio (`verirl diagnose`) | **Actual Applied** All-Wrong Aux `\|A_i\|` Share | Total Applied `Σ\|A_i\|` | Clip Frac Mean | KL Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard GRPO | 2/24 (8.3%) | 6/24 (25.0%) | 24.9% (0.1x aux: **24.9%**) | **24.9%** (`6.93 / 27.87`) | 27.87 | 0.37% | 0.0134 |
| Dr.GRPO | 0/24 (0.0%) | 5/24 (20.8%) | 0.0% (0.1x aux: 0.0%) | **0.0%** (`0.00 / 11.50`) | 11.50 | 0.14% | 0.0091 |
| Correctness-Aware GRPO | 1/24 (4.2%) | **7/24 (29.2%)** | 14.1% (0.1x aux: 14.1%) | **0.0%** (`0.00 / 25.30`) | 25.30 | 0.28% | 0.0140 |

**Paired Win / Tie / Loss vs `Standard GRPO` (`verirl compare`)**:

| Split | Candidate | Shared Prompts | Wins | Ties (Pass/Fail) | Losses | Net Gain | Delta Success |
|---|---|---:|---:|---:|---:|---:|---:|
| `in_domain` | Dr.GRPO | 50 | 2 | 44 (16/28) | 4 | -2 | -4.0% |
| `ood` | Dr.GRPO | 50 | 3 | 45 (19/26) | 2 | +1 | +2.0% |
| `in_domain` | Correctness-Aware GRPO | 50 | 2 | 44 (16/28) | 4 | -2 | -4.0% |
| `ood` | Correctness-Aware GRPO | 50 | 5 | 42 (18/24) | 3 | **+2** | **+4.0%** |

### 3.2 Honest Analysis, Boundaries & Applicability (Experiment 2)

1. **Scale-invariance amplification is real on 1.5B rollouts and completely eliminated by Correctness-Aware Gating**:
   - In `Standard GRPO`, just **2/24 (`8.3%`)** all-wrong groups with auxiliary format variance accounted for **`24.9%`** of total `Σ|A_i|` across the entire run, and `verirl diagnose` verified that shrinking auxiliary weight by `0.1x` still left it at **`24.9%`**.
   - In `Correctness-Aware GRPO`, whenever an all-wrong aux-variance group appeared (step 4, `train_g0019_call_cf`, where Standard GRPO would have assigned `14.1%` of run-wide `|A_i|` and `+1.000` advantage to wrong clarifications), `aux_gate_all_wrong=0.0` forced its actual applied auxiliary advantage to **exact `0.0`** (`0.0%` of `Σ|A_i|`), while preserving full unit-scale task contrast on partially correct groups (`Σ|A_i| = 25.30` vs Dr.GRPO's smaller `11.50`).
   - On OOD unseen schemas, Correctness-Aware GRPO achieved the highest OOD success (`46.0%`, `+4.0%` paired delta over Standard GRPO), the lowest OOD verifier–eval mismatch (`8.0%` vs `18.0%`), the highest effective contrast ratio (`29.2%`), and the lowest counterfactual flip rate on both splits (`5.0%` ID, `10.0%` OOD).
2. **Mixed headline result — why Correctness-Aware GRPO did NOT rescue `Correct Call` or beat SFT on In-Domain Success**:
   - On `in_domain`, Correctness-Aware GRPO (`36.0%`) trailed Standard GRPO (`40.0%`, `-4.0%` paired delta, 2 wins / 4 losses) and all three RL arms still converged to `100.0%` over-clarification (`0.0%` Correct Call).
   - **Root cause**: Under `R2`, the **task reward itself** is asymmetric (`false_call = -1.0`, `over_clarification = 0.0`, `correct = +1.0`). Because the SFT checkpoint made false calls at step 0 (`25.0%` of rollouts), the **task advantage $A^{\text{task}}$ alone** heavily penalized `<tool_call>` relative to `<clarify>`. Once `<tool_call>` probability dropped below ~5%, `G=4` sampling produced zero `call` attempts on `call` prompts (policy-induced cold start), making recovery impossible in 12 steps regardless of how auxiliary rewards are gated.
3. **Applicability & Cold-Start Boundary Conditions**:
   - **When Correctness-Aware Advantage helps most**: Mixed-reward RLVR where task rewards are well-aligned (or symmetric), auxiliary format/style rewards are present, and the policy has non-trivial task pass rate (`pass@G > 0`) so all-wrong auxiliary groups would otherwise hijack `20–40%` of policy gradient magnitude.
   - **When it is NOT sufficient on its own**:
     1. *Mis-specified task reward*: If $R^{\text{task}}$ itself incentivizes reward hacking (like `R2`'s `-1.0` vs `0.0` asymmetry paired with a weak verifier), fixing $A^{\text{aux}}$ alone cannot override $A^{\text{task}}$.
     2. *Hard cold start*: When all rollout groups have `0` task successes (`pass@G = 0`), setting `aux_gate_all_wrong = 0.0` intentionally yields zero policy gradient (preventing format hacking, as verified in `tests/test_advantages.py::test_correctness_aware_cold_start_boundary`). In true cold-start regimes without SFT warm-start, a small non-zero damped gate (e.g., `aux_gate_all_wrong = 0.05–0.1`) is needed to bootstrap formatting without unit-norm amplification.

---

## 4. Experiment 3: Low-Level Mechanism Micro-Experiments

### 4.1 (3a) Discrete Toy Distribution: `k1` vs `k3` KL Value & Gradient Verification

Evaluated via `compare_discrete_kl_gradients` on 4-category logits `z = [1.2, 0.1, -0.8, -1.5]`, `z_ref = [-0.3, 0.9, 0.4, -0.2]`, `N = 50,000` samples, `seed = 42`:

**Value Estimation** (Exact Forward $\text{KL}(\pi \| \pi_{\text{ref}}) = 0.718770$, Exact Reverse $\text{KL}(\pi_{\text{ref}} \| \pi) = 0.595439$):

| Estimator | Mean Value | Sample Std | Abs Error vs Exact Forward KL | Non-Negative? |
|---|---:|---:|---:|:---:|
| Exact $\text{KL}(\pi \| \pi_{\text{ref}})$ | `0.718770` | — | `0.000000` | Yes |
| MC `k1` ($\log \pi - \log \pi_{\text{ref}}$) | `0.714689` | `1.183181` | `0.004081` | No |
| MC `k3` ($\exp(\Delta) - 1 - \Delta$) | `0.720032` | **`0.219523`** | **`0.001262`** | **Yes** |

**Backpropagation Gradient Verification w.r.t. Policy Logits**:

| Gradient Estimator | L2 Err vs $\nabla \text{KL}(\pi \| \pi_{\text{ref}})$ | Cos vs Forward | L2 Err vs $\nabla \text{KL}(\pi_{\text{ref}} \| \pi)$ | Cos vs Reverse |
|---|---:|---:|---:|---:|
| `k1` pathwise autograd | `0.667477` | `-0.345157` | — | — |
| `k1` REINFORCE (score-fn) | `0.004723` | `0.999976` | — | — |
| `k3` pathwise autograd (standard GRPO loss) | `0.099788` | `0.992221` | **`0.005257`** | **`0.999970`** |
| `k3` full (pathwise + score-fn) | **`0.002781`** | **`0.999991`** | — | — |

**Takeaway**: Value unbiasedness does **not** imply gradient unbiasedness for $\text{KL}(\pi \| \pi_{\text{ref}})$. Naive `k1` pathwise autograd has zero expected gradient (`cos = -0.345`); standard GRPO's pathwise `k3` loss actually backpropagates the **reverse KL** gradient $\nabla_\theta \text{KL}(\pi_{\text{ref}} \| \pi)$ (`L2 = 0.0053`, `cos = 0.99997`); adding the score-function term recovers the exact forward KL gradient (`L2 = 0.0028`, `cos = 0.99999`).

### 4.2 (3b) `inner_updates = 1` vs `2` vs `4` on RTX 4070

Matched 4-step GRPO runs (`4 steps × 2 prompts × 4 gens = 32 rollouts`, `lr = 4e-5`, `clip_eps = 0.2`, `kl_coef = 0.04`, constant LR) from the shared SFT checkpoint:

| `inner_updates` | Gen Tokens | GPU Time | Peak VRAM | `ratio_min` | `ratio_max` | `ratio_std` (Mean) | `clip_frac` (Mean) | `clip_frac` (Max) | `kl_mean` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 877 | 18.5s | 4,918.3 MiB | `1.0000` | `1.0000` | `0.0000` | **`0.00%`** | **`0.00%`** | `0.0099` |
| **2** | 956 | 24.3s | 4,943.3 MiB | `0.0012` | `1.9037` | `0.0828` | **`3.04%`** | `5.87%` | `0.7533` |
| **4** | 902 | 34.6s | 4,966.5 MiB | `0.0011` | `3.7105` | `0.1428` | **`6.87%`** | `11.84%` | `0.4704` |

**Takeaway**: At `inner_updates = 1`, $\pi_\theta = \pi_{\text{old}}$ strictly on every token (`ratio == 1.0`, `clip_frac == 0.0%`), proving PPO clipping is a no-op with single-pass updates. At `inner_updates = 2` and `4`, importance ratios spread monotonically (`ratio_max: 1.00 → 1.90 → 3.71`, `ratio_std: 0.000 → 0.083 → 0.143`) and real clipping activates (`0.00% → 3.04% → 6.87%` mean, up to `11.84%`), while peak VRAM stays flat at ~`4.95 GiB` because `old_logps` are stored on CPU and micro-batched.

### 4.3 (3c) Fine-Grained Zero-Variance Group Filtering (`none` vs `total` vs `task`)

**Controlled Identical Rollout Pool** (exact 24-group, 2,506-token rollout pool from Experiment 1 Standard GRPO):

| `zero_var_filter` | Total Groups | Active Groups | Active % | Total Zero-Var | Task Zero-Var | All-Wrong Aux-Var Kept? | Active Backward Tokens | Backward Tokens Saved |
|---|---:|---:|---:|---:|---:|:---:|---:|---:|
| `none` | 24 | 24 | 100.0% | 16 | 18 | Yes (2/2) | 2,506 | `0.0%` |
| `total` | 24 | 8 | 33.3% | 16 | 18 | **Yes (2/2 leaked)** | 937 | **`62.6%`** |
| `task` | 24 | 6 | 25.0% | 16 | 18 | **No (0/2)** | 666 | **`73.4%`** |

**Live 4-Step Online 4070 Runs** (`4 steps × 2 prompts × 4 gens`, `inner_updates = 2`, `lr = 2e-5`):

| `zero_var_filter` | Total Groups | Active Groups | Active % | Gen Tokens | Active Groups / 1k Gen Tokens | GPU Time | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `none` | 8 | 8 | 100.0% | 920 | 8.70 | 24.8s | 4,943.3 MiB |
| `total` | 8 | 5 | 62.5% | 876 | 5.71 | 20.6s (`-16.8%`) | 4,943.3 MiB |
| `task` | 8 | 6 | 75.0% | 865 | 6.94 | **19.5s (`-21.3%`)** | 4,943.3 MiB |

**Takeaway**: Standard total-reward filtering (`zero_var_filter="total"`) saves `62.6%` of backward tokens on real rollouts **but still leaks 100% of all-wrong auxiliary-variance groups** because their total reward has non-zero variance. Task-level filtering (`zero_var_filter="task"`) removes those leaked groups as well (`73.4%` backward tokens saved on the controlled pool; `21.3%` faster wall-clock step time online on the RTX 4070). Note that filtering skips backward passes *after* rollout generation; it reduces backward compute rather than generation tokens unless paired with dynamic resampling.

---

## 5. Limitations & Next Steps

1. **Small Budget & Model Scale**: All runs used `Qwen2.5-1.5B-Instruct` with `96` training rollouts (`12 steps × 2 prompts × 4 gens`, `~10.5 min` total suite time) to remain reproducible on a single consumer 12 GB GPU. Larger rollout budgets, larger group sizes (`G = 8–16`), and multi-seed averages (or 3B+ models) are needed to reduce step-to-step variance.
2. **Task-Reward vs. Auxiliary-Reward Separation**: Experiment 1–2 deliberately used `recipe=R2` (`strict_verifier=False`) to expose reward hacking; follow-up ablations should compare `R0` / `R1` / `R3` and `strict_verifier=True` to separate task-reward asymmetry from auxiliary-reward amplification cleanly.
3. **Cross-Task Verification (v1.0)**: Next milestone (`v1.0`) will add a second verifier plugin (Text-to-SQL weak single-DB verifier vs. strong multi-DB evaluator) to test whether these diagnostic signals and correctness-aware advantage properties transfer outside tool-use.
