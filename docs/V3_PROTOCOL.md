# VeriRL V3.2 Pre-Registered Formal Confirmation Protocol (Frozen Before Heldout Unsealing)

> **Status**: **FROZEN BEFORE ANY HELDOUT TEST EVALUATION (Amended v1.1 after Codex High Independent Pre-Registration Review).**
> At the time of this commit, zero model predictions and zero model evaluations have been executed on `runs/v3/data_frozen/heldout_test.jsonl` or `runs/v3/data_frozen/heldout_refusal.jsonl`. Automated dataset-generation checks (`verify_v3_gold_completions` and label-based text shortcut probe summaries) are recorded in `runs/v3/data_frozen/manifest.json` without inspecting heldout prompts or running any model on them.

---

## 1. Pre-Registered Evidence Summary from V3.0 & V3.1 (`dev` Only)

All design, screening, and selection decisions below used ONLY the 3 unseen `dev` tool families (`library`, `hr_leave`, `cloud_ops`; 60 scenarios / 120 minimal pairs + 30 independent refusals; parent `sft_seed = 17`; continued SFT used `sft_seed = 1702` on dev; 100% independently verified on pure CPU with max absolute diff `~2.22e-16`):

| Arm (`dev`, parent `sft_seed=17`) | Paired Pass (Fam-Wtd) | Overall Strict | `fc` (Missing-Arg) | `oc` (Over-Clarify) | Refusal | Budget / Note |
|---|---:|---:|---:|---:|---:|---|
| Standard SFT (`1` ep) | `66.67%` | `82.08%` | `12.50%` | `15.83%` | `100.0%` | `128` opt steps |
| **Continued SFT (`+1` ep, `lr=5e-5`)** | **`73.33%`** | **`85.83%`** | `12.50%` | **`5.00%`** | `100.0%` | **Strongest simple baseline on `dev`** |
| Zero-Bias Matched Decoding (`b=0.0`) | `64.17%` | `80.83%` | `21.67%` | `6.67%` | `100.0%` | 2-vs-4 tag length asymmetry |
| Feasible Action-Bias (`b=-2.0`) | `64.17%` | `80.83%` | `12.50%` | `17.50%` | `100.0%` | Dev observation: H0 not supported (unconstrained max `66.67%`) |
| Standard GRPO (`unpaired_balanced`, 48s) | `65.83%` | `81.67%` | `22.50%` | `6.67%` | `100.0%` | `384` rollouts, `96` opt steps |
| Same-Scenario Paired (`λ=0`, 48s) | `65.83%` | `81.25%` | `17.50%` | `10.83%` | `100.0%` | `384` rollouts; Dev observation: H1 not supported (`+0.0 pp`) |
| **Active Paired Action-Margin (`m=10.0, λ=0.25`, 48s)** | **`68.33%`** | **`82.08%`** | **`11.67%`** | `15.83%` | `100.0%` | **#1 RL candidate on `dev`** (`+2.50 pp` vs Std GRPO, `-10.83 pp` `fc`) |
| Matched-Supervision Action-CE (`λ=0.25`, 48s) | `65.00%` | `80.83%` | `18.33%` | `10.00%` | `100.0%` | Same action labels, `-3.33 pp` vs Margin |
| Explore + Task Filter (`T=1.2, zvf="task"`, 48s) | `64.17%` | `80.83%` | `12.50%` | `18.33%` | `100.0%` | `384` rollouts |
| `G=8` Matched Rollout Budget (`24s × 8`) | `67.50%` | `82.08%` | `12.50%` | `15.00%` | `100.0%` | `384` rollouts |

Because **no RL candidate beat Continued SFT (`73.33%`) on `dev`**, per `docs/ROADMAP_V3.md` and the V3 authorization protocol we lock the single most informative RL candidate (**Active Paired Action-Margin GRPO**, `68.33%` dev paired pass, `-10.83 pp` false calls vs Standard GRPO) for formal sealed confirmation against **Continued SFT** (primary comparator) and **Standard GRPO** / **Standard SFT** (fixed controls), transparently pre-registered as a **falsification and failure-boundary study** — without weakening thresholds or moving goalposts.

---

## 2. Single Pre-Registered Primary Hypothesis & Decision Rules

- **Primary Hypothesis (`H_primary`)**: Across 3 independent new SFT seeds × 3 independent new rollout seeds on the sealed 6-family unseen heldout benchmark (`heldout_test`), **Active Paired Action-Margin GRPO (`m=10.0, λ=0.25`, 48 steps)** relative to the strongest dev simple baseline (**Continued SFT, `+1` epoch, `lr=5e-5`**) achieves:
  1. **Engineering Target**: Primary metric (`paired_strict_pass_family_weighted`) gain **`>= +5.0 pp`**, with `missing_arg_false_call_rate` degradation **`<= +2.0 pp`**, `over_clarification_rate` degradation **`<= +2.0 pp`**, `overall_strict_success_rate` drop **`<= 2.0 pp`**, and `refusal_strict_rate` drop **`<= 2.0 pp`**.
  2. **Statistical Evidence (Evaluated Separately from Engineering Target)**:
     - **Sign & Estimator**: Contrasts are defined as **`B - A = Active_Margin - Continued_SFT`**. Within each of the `K = 3` independent SFT seeds, the 3 rollout seeds `{401, 503, 607}` are averaged into a single SFT-row score conditional on that shared rollout panel (noting explicitly that shared per-prompt RNG streams cross SFT rows, so hierarchical CIs quantify SFT-seed × scenario uncertainty conditional on the fixed 3-seed rollout panel rather than full rollout-panel variance).
     - **Bootstrap Specification**: Two-stage hierarchical paired bootstrap with **fixed 6 heldout tool families**, resampling **whole 4-slot scenarios with replacement within each family** and resampling the `K = 3` SFT rows with replacement, using **identical bootstrap draws across all arms and rows**, **`B = 4,000`**, **`bootstrap_seed = 202603`**, and **empirical `[2.5%, 97.5%]` percentile intervals**. For `refusal_strict_rate` (`60` items = 20 language-specific base templates × 3 cycles), resample whole **base refusal template clusters** (`20` clusters) with replacement alongside SFT rows.
     - **Explicit Pass / Inconclusive / Fail Rules**:
       - Primary superiority (`paired_strict_pass_family_weighted`): **Supported** iff CI lower bound `> 0.0`; **Adverse** iff CI upper bound `< 0.0`; **Inconclusive** iff CI includes `0.0`.
       - Adverse error guardrails (`missing_arg_false_call_rate`, `over_clarification_rate`, tolerance `+2.0 pp`): **Non-inferiority supported** iff CI upper bound `<= +2.0 pp` (crossing `0.0` is compatible with non-inferiority); **Violated** iff CI lower bound `> +2.0 pp`; **Inconclusive** iff CI straddles `+2.0 pp`.
       - Success guardrails (`overall_strict_success_rate`, `refusal_strict_rate`, tolerance `-2.0 pp`): **Non-inferiority supported** iff CI lower bound `>= -2.0 pp`; **Violated** iff CI upper bound `< -2.0 pp`; **Inconclusive** iff CI straddles `-2.0 pp`.
- **Fixed Secondary Contrasts (Reported Alongside `H_primary`, Never Substituted as Primary)**:
  - `Active_Margin - Standard_GRPO` (isolates same-scenario pairing + active margin loss over standard GRPO at identical `384`-rollout budget)
  - `Active_Margin - Standard_SFT` (isolates RL post-training effect from shared SFT init)
  - `Continued_SFT - Standard_SFT` (isolates extra supervised training on the same in-domain data)
  - `Standard_GRPO - Standard_SFT` (tests whether standard GRPO reproduces false-call drift on 6 brand-new unseen tool families)
  - Strict minimal pairs (`is_strict_minimal_pair=True`, 96 scenarios) reported separately alongside `length_inversion` stress pairs (24 scenarios).

---

## 3. Frozen Models, Hyperparameters, Seeds & Matrix

- **Base Model**: `Qwen/Qwen2.5-1.5B-Instruct` (local HF cache, `bfloat16`, LoRA `r=16, alpha=32, dropout=0.0`, targets `q/k/v/o/gate/up/down_proj`).
- **Execution Mode**: Strict **Deterministic Research Mode** (`CUBLAS_WORKSPACE_CONFIG=:4096:8` before `import torch`, `torch.use_deterministic_algorithms(True, warn_only=False)`, `math` SDPA, `allow_tf32=False`, `per_prompt_rollout_rng=True`).
- **Evaluator Version**: `tool_use_v3.1` (`src/verirl/verifiers/tool_use_v3.py`), verified against pure-CPU independent re-implementation (`scripts/audit_v3_independent.py`).
- **Checkpoint Selection Rule**: Strictly **final training step checkpoint** (epoch 1 for Standard SFT, epoch +1 for Continued SFT, step 48 for all GRPO runs). **ZERO heldout-based checkpoint selection, hyperparameter retuning, or seed replacement.**
- **Brand-New Seeds (Disjoint from V2/V2.1 `{17, 29, 53}` and V3.0/V3.1 `{17}` / `{101, 202, 303}`)**:
  - Independent SFT Seeds: **`sft_seed ∈ {107, 211, 307}`** (3 independent SFT weight initializations; SFT counts as `K = 3` independent points, NEVER inflated to 9).
  - Independent Rollout Seeds: **`rollout_seed ∈ {401, 503, 607}`** (`3 SFT × 3 Rollout = 9` cells per RL arm; reported both as full 3×3 matrix and per-SFT-row means).
  - Fixed Base Schedule & GRPO Optimizer Seeds: `prompt_set_seed = 42`, `pair_seed = 0`, `batch_order_seed = 0`, `slot_seed = 0`, GRPO `optimizer_seed = 777` (SFT uses `sft_seed` for LoRA init, shuffle, and optimizer; Continued SFT uses `sft_seed + 1000` formally, vs `1702` on dev).
  - Schedule Sensitivity Checks (on `sft_seed = 107, rollout_seed = 401`): `batch_order_seed ∈ {1, 2}` for BOTH `Standard GRPO` and `Active Paired Action-Margin` (`4` runs).
- **Locked Arm Hyperparameters**:
  1. `Standard SFT`: `1` epoch (`128` opt steps, `batch_size=4, grad_accum=2, lr=2e-4, cosine, warmup=0.05`).
  2. `Continued SFT`: `+1` epoch from corresponding `Standard SFT` checkpoint (`128` extra opt steps, `batch_size=4, grad_accum=2, lr=5e-5, cosine, warmup=0.05`, `shuffle_seed = sft_seed + 1000`).
  3. `Standard GRPO`: `48` steps × `2` prompts × `4` gens (`384` rollouts, `inner_updates=2, lr=1e-5, kl_coef=0.04, kl_estimator="k3", clip_eps=0.2, std_norm=True, length_norm=True, zero_var_filter="none", R1 strict, pairing_mode="unpaired_balanced", aux_loss_mode="none"`).
  4. `Active Paired Action-Margin GRPO`: Identical to `Standard GRPO` EXCEPT `pairing_mode="same_scenario"`, `aux_loss_mode="paired_margin"`, `aux_loss_weight=0.25`, `action_margin=10.0`.
- **Total Formal Heldout Matrix**: `3` Standard SFT + `3` Continued SFT + `9` Standard GRPO + `9` Active Paired Action-Margin + `4` Schedule Sensitivity = **`28` deterministic GPU runs** (estimated `~4.8 GPU hours`, well within remaining `77+ GPU hours`).

---

## 4. Frozen Dataset & External Transfer Digests

### 4.1 Synthetic Minimal-Pair Benchmark (`runs/v3/data_frozen/`, `synthetic=true`)
- `train.jsonl` (`1,020` examples, 6 families): split digest `4991e958227125d17517b138f23ac607423a999e4d079a3e84babd7a6ebb069e`
- `dev.jsonl` (`240` examples, 3 unseen families): split digest `8cd9595b8f6d9a13cab6d072320dbc2aa7b9bcfff3cf35a113ab7af86c94c7de`
- `dev_refusal.jsonl` (`30` examples): split digest `ae6aeed85b772ff562d9c5f3c102ec8d7f5406e5c1c48e599bae5432833c6546`
- `heldout_test.jsonl` (`480` examples, 120 scenarios across 6 disjoint unseen families: `logistics`, `finance_fx`, `smart_home`, `healthcare`, `devops_ci`, `dining`): split digest `15a09d43132c48daf445e4901a912e3bbbd933d0f5b95a1500e00955143715e4`
- `heldout_refusal.jsonl` (`60` examples): split digest `a94947c631ec8c02cb5681579c264430cd88e0baa8e920963b32588010f588f2`
- Verified `0` cross-split overlaps across primary tool families, primary tool names, primary parameter names (refusal decoy tools belong to their split's own schema pool and are excluded from primary schema checks), raw call argument values of length `>= 3` characters (short integers excluded), gold calls, formatted prompts, and Qwen2.5 truncated tokens (`0` truncations).

### 4.2 Official BFCL External Transfer (`runs/v3/bfcl_frozen/`)
- Source: `gorilla-llm/Berkeley-Function-Calling-Leaderboard` (`Apache-2.0`), pinned revision `61fc0608cfd831fcfbbaa676ebdfef0ed963eeda`.
- Adapter: **`bfcl_v3_transfer_adapter_v1.1`** (`src/verirl/data/bfcl_transfer.py`, zero real tool execution, `0` unadapted items; strictly requires `format_valid=True` and `source="xml_tag"` for strict tag metrics, reporting format-relaxed semantic matches and `invalid_format_count` separately).
- Subsets & File SHA-256:
  - `BFCL_v3_simple.json` (first `100` items `simple_0..simple_99`): `fbc37b2ad252bf9af985582e0e07b456173fe627d957491472ea9cef5fb83158`
  - `BFCL_v3_simple_answers.json`: `2911a2bc00df82c4f999ffa64fedb0164cb88e96212ffa5972087eb91fd496ee`
  - `BFCL_v3_irrelevance.json` (first `100` items `irrelevance_0..irrelevance_99`): `975f51c51f688649fd190078efd87081241e0a326f9114a2ea3c1ca2440d8690`
- Evaluated on all 3 new SFT seeds (`107, 211, 307`) across `Standard SFT`, `Continued SFT`, `Standard GRPO (roll401)`, and `Active Paired Action-Margin (roll401)` (`12` BFCL transfer runs).
- **Mandatory Reporting Disclaimer**: External transfer under VeriRL's tag protocol; NOT an official BFCL leaderboard score; no-call on `irrelevance` is NEVER equated with correct clarification; raw outputs, parse failures, and `clarify_on_irrelevance` vs `explicit_refuse` are reported separately.

---

## 5. Exclusion, Failure & Statistical Rules

- **Zero Exclusions**: No seed, scenario, or run may be dropped post-hoc. Any failed/OOM/nonfinite run must be logged in `.local/v3/ISSUES.md` and reported in `docs/EXPERIMENTS_V3.md`.
- **Independence Accounting**: Each SFT seed (`K = 3`) is treated as one independent training cluster; the 3 rollout seeds per SFT seed are averaged within each SFT row before cross-seed hierarchical resampling, and all 9 individual cells + worst-case cell are reported verbatim. Shared scenarios across arms use identical bootstrap indices (`B = 4000`, `bootstrap_seed = 202603`). With `K = 3` SFT seeds, hierarchical CIs draw from `3^3 = 27` ordered seed tuples (`10` unordered multisets) and are explicitly accompanied by raw per-seed numbers without claiming universal generalization.
- **No Post-Unsealing Tuning & Recovery Rules**: Once `--suite v3_2_formal` executes, `heldout_test` is unsealed. Interrupted runs may ONLY be resumed under the exact same locked `protocol_sha256`, code/model/dataset digests, and incomplete run directory; any completed formal run with a mismatched fingerprint raises an error rather than overwriting. The 12 pre-registered BFCL evaluations (`--suite v3_2_bfcl`) are part of this frozen protocol and explicitly permitted after formal checkpoints complete. Any additional post-unsealing experiments must live in a separate exploratory directory and cannot overwrite formal confirmation tables.
