# VeriRL V3 Research Report: Minimal-Pair Action Switching Under Missing Required Arguments

> **Version**: `v3.0.0` (`feat/v3`) · **Hardware**: Single NVIDIA GeForce RTX 4070 (12 GB) · **Primary Model**: `Qwen/Qwen2.5-1.5B-Instruct` (BF16 + LoRA `r=16`, Deterministic Research Mode) · **Cross-Scale Check**: `Qwen/Qwen2.5-0.5B-Instruct` (BF16 + LoRA `r=16`)
>
> **Historical Records Preserved Untouched**: [v2.1 Rigor & Causal Report](EXPERIMENTS_V2_1.md) · [v2.0 Multi-Seed Report](EXPERIMENTS_V2.md) · [v1.0 Report](EXPERIMENTS.md) · [Pre-Registered V3.2 Protocol](V3_PROTOCOL.md)

---

## Executive Summary & Pre-Registered Verdict

**Research Question**: Given identical user intent, tool pool, tool order, language, and distractor context, when **one required argument is removed**, can a post-trained model reliably switch from **exact tool calling (`<tool_call>`)** to **focused missing-argument clarification (`<clarify>`)**, while remaining stable across unseen tool families, independent training seeds, and external transfer?

We followed a 4-stage empirical design (`Pre-Stage → V3.0 → V3.1 → V3.2 → V3.3`) on `runs/v3/` using deterministic RTX 4070 training, strict 6-way seed decoupling, independent pure-CPU verification (`scripts/audit_v3_independent.py`, `torch_imported=False`), and **V3.2** protocol pre-registration ([docs/V3_PROTOCOL.md](V3_PROTOCOL.md)) reviewed independently by `Codex High` **before** unsealing `heldout_test` (6 completely unseen tool families, 120 scenarios / 240 pairs / 480 items + 60 refusals) or evaluating official Gorilla BFCL v3 transfer (100 `simple` + 100 `irrelevance`). Only V3.2 confirmation was pre-registered; V3.0/V3.1 were exploratory development stages and V3.3 cross-scale 0.5B is a single-seed exploratory boundary check.

### Headline Contrasts (Engineering Targets Separated From Statistical CIs, Locked `tool_use_v3.1`)

All hierarchical 95% CIs below use `B=4000` shared bootstrap draws (`seed=202603`) resampling whole scenarios within the **fixed 6 unseen tool families** and resampling the **`K=3` independent SFT-seed rows** (note: `K=3` has only **27 ordered draws / 10 unique multisets**, and inference is conditional on the shared rollout panel `{401, 503, 607}` and fixed 6 families):

| Pre-Registered Contrast (`B − A`, Sealed V3 Heldout) | Paired Pass Point Diff | Scenario-Only 95% CI | Hierarchical 95% CI (`K=3`) | Engineering Target (`≥ +5 pp`) | Paired Statistical Verdict |
|---|---:|---:|---:|---|---|
| **Primary**: `Active Margin − Continued SFT` | **−6.20 pp** (`85.60% vs 91.81%`) | `[−8.61, −3.98]` pp | `[−9.17, −3.61]` pp | Not met | **`adverse`** (Primary hypothesis **refuted**) |
| **Secondary**: `Active Margin − Std GRPO` (`7/9` cells won) | **+2.96 pp** (`85.60% vs 82.64%`) | `[+1.20, +4.81]` pp | `[−0.19, +8.01]` pp | Not met | **`inconclusive`** |
| **Secondary**: `Active Margin − Standard SFT` | **+4.35 pp** (`85.60% vs 81.25%`) | `[+1.94, +7.04]` pp | `[+0.09, +9.26]` pp | Not met | **`supported`** *(exploratory strict-XML: `inconclusive`)* |
| **Secondary**: `Continued SFT − Standard SFT` (`K=3`) | **+10.56 pp** (`91.81% vs 81.25%`) | `[+7.08, +14.17]` pp | `[+5.83, +15.97]` pp | **Met** | **`supported`** |
| **Secondary**: `Standard GRPO − Standard SFT` | **+1.39 pp** (`82.64% vs 81.25%`) | `[−0.32, +3.24]` pp | `[−1.57, +4.49]` pp | Not met | **`inconclusive`** |

### Complete Guardrail CIs & Verdicts (`B − A`, Tolerance `±2.0 pp`, Locked `tool_use_v3.1`)

| Contrast (`B − A`) | `Overall Strict` Point / Hier. 95% CI (`≥ −2 pp`) | `False Call (fc)` Point / Hier. 95% CI (`≤ +2 pp`) | `Over-Clarify (oc)` Point / Hier. 95% CI (`≤ +2 pp`) | `Refusal` Point / Hier. 95% CI (`≥ −2 pp`, 20 clusters) |
|---|---|---|---|---|
| **Primary**: `Active Margin − Continued SFT` | `−3.29 pp` *(eng: miss)* / `[−4.98, −1.88]` **`inconclusive`** *(XML: `violated`)* | `+1.85 pp` *(eng: met)* / `[+0.42, +3.89]` **`inconclusive`** | `+3.01 pp` *(eng: miss)* / `[+0.65, +5.74]` **`inconclusive`** | `0.00 pp` *(eng: met)* / `[0.00, 0.00]` **`non_inferiority_supported`** |
| `Active Margin − Std GRPO` | `+1.48 pp` *(met)* / `[0.00, +3.82]` **`non_inferiority_supported`** | `+1.25 pp` *(met)* / `[−0.28, +3.33]` **`inconclusive`** | `−4.54 pp` *(met)* / `[−11.53, 0.00]` **`non_inferiority_supported`** | `0.00 pp` *(met)* / `[0.00, 0.00]` **`non_inferiority_supported`** |
| `Active Margin − Standard SFT` | `+1.99 pp` *(met)* / `[−0.07, +4.40]` **`non_inferiority_supported`** | `+1.57 pp` *(met)* / `[+0.32, +3.19]` **`inconclusive`** | `−6.16 pp` *(met)* / `[−10.32, −2.78]` **`non_inferiority_supported`** | `0.00 pp` *(met)* / `[0.00, 0.00]` **`non_inferiority_supported`** |
| `Continued SFT − Standard SFT` | `+5.28 pp` *(met)* / `[+2.99, +7.85]` **`non_inferiority_supported`** | `−0.28 pp` *(met)* / `[−1.67, +0.83]` **`non_inferiority_supported`** | `−9.17 pp` *(met)* / `[−13.61, −5.42]` **`non_inferiority_supported`** | `0.00 pp` *(met)* / `[0.00, 0.00]` **`non_inferiority_supported`** |
| `Standard GRPO − Standard SFT` | `+0.51 pp` *(met)* / `[−1.09, +2.15]` **`non_inferiority_supported`** | `+0.32 pp` *(met)* / `[−1.11, +1.53]` **`non_inferiority_supported`** | `−1.62 pp` *(met)* / `[−6.25, +2.92]` **`inconclusive`** | `0.00 pp` *(met)* / `[0.00, 0.00]` **`non_inferiority_supported`** |

**The Core Scientific Takeaway (Two-Regime Inversion)**:
1. **Within the synthetic V3 prompt distribution (even across 6 completely unseen tool families)**: Low-learning-rate **Continued SFT (`+1` epoch, `lr=5e-5`, `~447 s`)** decisively outperforms **both** 48-step on-policy RL arms on **3 out of 3 independent SFT seeds** (`91.81%` vs `Active Margin 85.60%` vs `Standard GRPO 82.64%` vs `Standard SFT 81.25%`), cutting over-clarification from `12.36% → 3.19%` while holding missing-arg false calls under `1.0%`.
2. **Under external distribution shift (Official Gorilla BFCL v3, 100-item `simple` + 100-item `irrelevance` subsets at `roll401`)**: The observed ranking **inverts**. `Continued SFT` drops on **3/3 seeds** on `BFCL simple` (`68.67% → 64.67%`, `−4.00 pp`), associated with an increase in `<clarify>` responses on valid calls (`43 → 63` across 300 evaluations, Case C8), whereas both RL arms score higher on `BFCL simple` (`Std GRPO 72.00%`, `Active Margin 73.33%`, `+8.67 pp` over `Continued SFT`) while incurring higher `BFCL irrelevance` false calls (`6.33% → 12.00%`, 3/3 seeds, Case C9). This transfer evaluation is descriptive and does not isolate a single causal mechanism (e.g., overfitting vs. KL regularization).
3. **Mechanism & Negative Results**: Three intuitive hypotheses were tested and bounded on `dev` before unsealing: global scalar action-bias (**H0**, refuted on the evaluated grid), pure same-scenario pairing at `λ=0` (**H1**, refuted), and default `m=2.0` paired margin (100% dead hinge due to in-domain confidence saturation + shift-invariance blind spot on `both_negative` failing pairs).

---

## 1. Pre-Stage Verification & V3.0 Minimal-Pair Data Protocol

### 1.1 Pre-Stage Recheck of V2.1 Baseline
- Verified the `feat/v2.1` (`efc9544`) baseline cleanly (`ruff` 0 errors, `207` pytest passed, `scripts/audit_v2_independent.py` exact) and independently recomputed V2.1 causal error composition (`runs/v3/prestage/v2_1_baseline_recheck.json`):
  - Arm `D` OOD errors: `341` total, of which `205` (`60.1%`) are `missing_arg_false_call` and `99` (`29.0%`) are `over_clarification` (`304/341 = 89.1%`); paired same-scenario both-correct rate was only `119/432 (27.5%)`.
  - Confirmed `order_seed` in V2.1 simultaneously perturbed batch pairing and ordering: across `ord 0/1/2` on `sft17/roll101/pset42`, the exact same 24 prompts shared only `2`, `0`, and `1` unordered prompt pairs out of `12`.
- Published V2.1 Errata Section 7 in [docs/EXPERIMENTS_V2_1.md](EXPERIMENTS_V2_1.md) without touching historical artifacts; verified 7 official arXiv papers (`2402.03300`, `2503.20783`, `2503.14476`, `2506.09038`, `2604.17073`, `2004.02709`, `2305.18290`) and official Gorilla BFCL (`Apache-2.0`).

### 1.2 Frozen V3 Minimal-Pair Dataset & Anti-Shortcut Hardening
Generated deterministically via `src/verirl/data/tool_use_v3.py` and frozen under `runs/v3/data_frozen/manifest.json` (`synthetic=true`, `seed=202603`, verified with real `Qwen/Qwen2.5-1.5B-Instruct` tokenizer):

| Split | Scenarios / Items | Disjoint Tool Families | SHA-256 Digest (`split_digests`) | Truncations (`≤512`) | Cross-Split Overlaps (7 levels) |
|---|---:|---|---|---:|---:|
| `train` | 240 scns (960) + 60 refusals = **1,020** | 6 train families | `4991e9582271...` | 0 | 0 |
| `dev` | 60 scns × 4 slots = **240** | 3 dev unseen families (`cloud_ops`, `hr_leave`, `library`) | `8cd9595b8f6d...` | 0 | 0 |
| `dev_refusal` | **30** | Independent refusal templates | `ae6aeed85b77...` | 0 | 0 |
| `heldout_test` (sealed until V3.2) | 120 scns × 4 slots = **480** | 6 unseen families (`devops_ci`, `dining`, `finance_fx`, `healthcare`, `logistics`, `smart_home`) | `15a09d43132c...` | 0 | 0 |
| `heldout_refusal` (sealed until V3.2) | **60** (20 template clusters) | Independent refusal templates | `a94947c631ec...` | 0 | 0 |

- **Counterexamples & Anti-Shortcut Audit**: Each scenario pairs 4 slots (`clean/distractor × complete/missing`) holding tool pool, tool order, language (`en/zh`), and distractor text fixed while deleting exactly one required argument, spanning 5 subtypes (`standard`, `optional_omitted`, `length_inversion` `168/168` verified, `synonym_paraphrase`, `distractor_inversion`).
- **Pre-Freeze Cross-Model Blind Audit (`[AI-REVIEW]`, Codex High `gpt-6.3-astra`)**: Caught critical first-draft shortcut probes (`240/240` assignment-clause count shortcut; `120/120` blanket parameter-list clarify bypass; `8/24` missing-only padding pairs). **All** were fixed before freezing: mixed 2- and 3-required-arg tools in every split, unmarked optional clauses, language-decoupled optional presence, counterbalanced preambles (reducing `dev` heuristic probes to `clause_ge_2=58.3%`, `preamble=60.0%`, `char_len=53.3%`), and hardened `tool_use_v3.1` (`src/verirl/verifiers/tool_use_v3.py`).
- **Human Blind-Audit Disclosure**: A standalone 24-scenario opaque blind-audit pack is preserved at `.local/v3/human_blind_audit_pack.md` for user review. AI review is explicitly labeled `[AI-REVIEW]` and is **not** claimed as human sign-off.
- **Tokenizer Boundary Audit (`Qwen2.5-1.5B-Instruct`)**: `<tool_call>` is 1 special token (`[151657]`), whereas `<clarify>` and `<refuse>` are 4 BPE tokens each. Ending prompts with `Assistant:\n` and formatting outputs as `<tag>\n...\n</tag>` guarantees 100% clean BPE boundaries across English and Chinese (`[151657, 198]` len 2 vs `[27, 12821, 1437, 397]` len 4 vs `[27, 1097, 810, 397]` len 4).

---

## 2. V3.0 Baselines & Action-Prefix Diagnostic (`dev`, `seed=17`)

All V3.0/V3.1 `dev` runs (`38/38`) achieved `exact_agreement=True` (`max_rate_diff <= 2.22e-16`) against the zero-`torch` pure-CPU independent auditor (`scripts/audit_v3_independent.py`).

| V3.0 Baseline (`Qwen2.5-1.5B-Instruct`, `dev` 60 unseen scns / 120 pairs / 240 items + 30 ref) | Wall (s) | Peak VRAM | Paired Pass | Overall Strict | False Call (`fc`) | Over-Clarify (`oc`) | Refusal |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Standard SFT` (1 ep, `lr=2e-4`, `sft_seed=17`) | 376.5 | 7,481 MiB | 66.67% | 82.08% | 12.50% | 15.83% | 100.0% |
| **`Continued SFT`** (`+1` ep, `lr=5e-5`, from `sft_seed17`) | 372.0 | 7,479 MiB | **73.33%** | **85.83%** | **12.50%** | **5.00%** | 100.0% |
| `Action-Bias Zero Control` (`b=0.0`, two-stage prefix decode) | 238.6 | 6,314 MiB | 64.17% | 80.83% | 21.67% | 6.67% | 100.0% |
| `Action-Bias Best Feasible` (`b=-2.0`, `fc/oc/strict` guardrails) | (sweep) | 6,314 MiB | 64.17% | 80.83% | 12.50% | 17.50% | 100.0% |
| `Action-Bias Observed Grid Max` (`b=-1.0`, unconstrained) | (sweep) | 6,314 MiB | 66.67% | 82.50% | 16.67% | 10.00% | 100.0% |
| `Standard GRPO` (12 steps, `unpaired_balanced`, strict `R1`) | 247.0 | 5,499 MiB | 66.67% | 81.67% | 20.83% | 5.83% | 100.0% |

**Key V3.0 Findings**:
- **H0 (Global Scalar Bias) Refuted on Evaluated Grid**: On frozen `sft_seed17`, `s(complete) > s(missing)` holds on **120/120 (100%)** unseen `dev` pairs (mean gap `+5.188`), proving the model already separates complete vs. missing prompts directionally. However, **27 both-positive** and **8 both-negative** pairs sharply limit scalar shifting: on the 13-point grid `b ∈ [-4.0, +3.0]`, the **observed grid maximum** is `66.67%` (`b=-1.0`, `+0.00 pp` vs. SFT, infeasible `fc=16.67%`), and best feasible bias is `64.17%` (`b=-2.0`). Off-grid logit replay shows `b=-0.8` reaches `81/120 (67.50%)` with `20/120 (16.67%)` false calls, still violating the `fc <= +2 pp` guardrail.
- **Tag-Length Confound Caught by Zero-Bias Control**: At `b=0.0`, comparing full prefix logprob sums biases toward the 2-token `<tool_call>\n` prefix over the 4-token `<clarify>\n` prefix, inflating `fc` from `12.50% → 21.67%` (`+9.17 pp`). Positive bias (`b=+3.0`) causes pathological tag injection inside JSON arguments (`"leave_day": "<clarify>"`, Case C1).

---

## 3. V3.1 Unconfounded Schedule Controls, Candidate Screening & Real Gradient Audit

### 3.1 Single-Variable 12-Step Schedule Controls (`dev`, from `sft_seed17`)
Using the 6-way decoupled scheduler (`prompt_set_seed`, `pair_seed`, `batch_order_seed`, `slot_seed`, `rollout_seed`, `optimizer_seed`) with strict 1:1 action balance (`1 complete + 1 missing` per step, per-prompt independent GRPO groups):

| Run (`runs/v3/v3_1/schedule/`) | Manipulated Variable | Paired Pass | Overall Strict | `fc` | `oc` |
|---|---|---:|---:|---:|---:|
| `sched_same_ord0_roll101` | Reference (`same_scenario`, `ord=0, roll=101`) | 65.83% | 81.25% | 23.33% | 5.83% |
| `sched_same_ord1_roll101` | Pure `batch_order_seed=1` | 64.17% | 80.83% | 12.50% | 17.50% |
| `sched_same_ord2_roll101` | Pure `batch_order_seed=2` | 65.00% | 81.25% | 14.17% | 15.00% |
| `sched_derange_p11_ord0_roll101` | Pure `stratified_derangement` (`pair_seed=11`) | **67.50%** | 82.50% | 16.67% | 8.33% |
| `sched_derange_p22_ord0_roll101` | Pure `stratified_derangement` (`pair_seed=22`) | 66.67% | 81.67% | 17.50% | 10.00% |
| `sched_same_ord0_roll202` | Pure `rollout_seed=202` | **67.50%** | 82.50% | 12.50% | 15.00% |
| `sched_same_ord0_roll303` | Pure `rollout_seed=303` | 66.67% | 81.67% | 12.50% | 15.83% |

- **H1 (Same-Scenario Pairing at `λ=0`) Refuted**: Enforcing 1:1 action balance per step reduces paired-pass order sensitivity from V2.1's `22.5 pp` down to **`1.67 pp`** (`64.17%–65.83%`) and rollout sensitivity to **`1.67 pp`** (`65.83%–67.50%`), although `fc` and `oc` still trade off anti-correlated by `~10.8 pp` (Figure 3A). `same_scenario` (`65.83%`) does **not** outperform `stratified_derangement` (`67.50% / 66.67%`).

### 3.2 Dead-Hinge Discovery & 48-Step Verification (`dev`, `384` rollouts/arm)
- **Dead-Hinge & Saturation Discovery (12-step Screening)**: Initial `paired_margin (m=2.0, λ=0.5)` produced **bit-identical** outputs to `λ=0` (`65.83%`, `active_hinge_frac = 0.0` on 12/12 steps) because in-domain training pairs already had `s_gap ∈ [6.0, 11.0] >> 2.0`, and SFT in-domain entropy (`~0.01`) caused ~70% all-correct zero-variance groups (`4/6` steps skipped in `cand3_b4_zvf`).
- **48-Step Verification (`runs/v3/v3_1/long_48step/`, 384 rollouts each)**:

| 48-Step Verification Arm (`dev`, `sft_seed=17, roll=101`) | Rollouts | Wall (s) | Paired Pass | Overall Strict | `fc` | `oc` |
|---|---:|---:|---:|---:|---:|---:|
| `ctrl_std_grpo_unpaired_48s_roll101` (Standard GRPO) | 384 | 648.2 | 65.83% | 81.67% | 22.50% | 6.67% |
| `ctrl_same_pair_lam0_48s_roll101` (Same-Pair `λ=0`) | 384 | 600.4 | 65.83% | 81.25% | 17.50% | 10.83% |
| **`candA_active_margin_m10_lam0p25_48s_roll101`** (**Locked RL Candidate**) | 384 | 686.2 | **68.33%** | **82.08%** | **11.67%** | 15.83% |
| `ctrl_action_ce_lam0p25_48s_roll101` (Matched-Supervision Action-CE) | 384 | 649.7 | 65.00% | 80.83% | 18.33% | 10.00% |
| `candB_explore_t1p2_zvf_lr5e6_48s_roll101` (`T=1.2 + zvf`) | 384 | 455.9 | 64.17% | 80.83% | 12.50% | 18.33% |
| `ctrl_g8_matched_rollouts_24s_roll101` (`G=8 × 24` steps, matched budget) | 384 | 372.2 | 67.50% | 82.08% | 12.50% | 15.00% |

### 3.3 Real 1.5B Cold-Start vs. Warm-History Gradient Audit
Measured via `scripts/verify_v3_gradients.py` (`runs/v3/v3_1/gradient_audit/v3_1_gradient_audit.json`, `312.1 s`) on a real failing unseen `cloud_ops` `both_negative` pair (`dev_s0002_clean_pair`: `s_complete = -0.25, s_missing = -3.25, gap = +3.00`):

| Audit Regime & Loss | `policy_grad` | `kl_grad` | `aux_grad` | Pre-Clip Total | Post-Clip | `adamw_upd_l2` | `cos_upd_vs_grpo` | `Δs_comp / Δs_miss` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Cold Start (step 0): `GRPO Only` | 0.920 | 0.160 | 0.000 | 0.926 | 0.926 | 0.0428 | `1.000` | `+2.00 / +1.38` |
| Cold Start: `+ Dead Margin (m=2, λ=0.5)` | 0.920 | 0.160 | **0.000** | 0.926 | 0.926 | 0.0428 | `1.000` | `+2.00 / +1.38` |
| Cold Start: `+ Active Margin (m=10, λ=0.25)` | 0.920 | 0.160 | **17.720** | 18.238 | 1.000 | 0.0428 | **`0.270`** | `+1.00 / +0.00` |
| Cold Start: `+ Action-CE (λ=0.25)` | 0.920 | 0.160 | 9.884 | 10.808 | 1.000 | 0.0428 | `0.964` | `+2.13 / +1.63` |
| Warm History (after 4 steps): `GRPO Only` | 0.469 | 0.805 | 0.000 | 0.453 | 0.453 | 0.0187 | `1.000` | `0.00 / −0.13` |
| Warm History: `+ Active Margin (m=10, λ=0.25)` | 0.469 | 0.805 | **16.636** | 17.080 | 1.000 | 0.0199 | **`0.939`** | `0.00 / −0.13` |

- **Shift-Invariance Blind Spot Proven**: Even when the model **fails** on a `both_negative` pair (`s_complete = -0.25 < 0`), a purely relative hinge `max(0, 2.0 - (s_comp - s_miss))` produces `0.000` gradient because `gap = +3.00 > 2.0`.
- **Gradient Domination vs. Warm KL Alignment**: Active `m=10.0, λ=0.25` injects `19.3×` larger pre-clip gradients than GRPO (`17.72 vs 0.92`), redirecting the cold-start AdamW step (`cos=0.270`) cleanly onto the gap (`Δs_comp=+1.00, Δs_miss=0.00`) unlike Action-CE (`cos=0.964`, which pushes both sides up). After 4 warm-up steps, KL gradient grows `5×` (`0.16 → 0.81`) and `cos_upd_vs_grpo` converges to `0.939` (Figure 3B).

![V3.1 Schedule Oscillation and Real 1.5B Gradient Audit](figures/v3_mechanism_schedule_and_gradients.png)

---

## 4. V3.2 Pre-Registered Formal Confirmation (Sealed Heldout, 3×3 Matrix)

Protocol [docs/V3_PROTOCOL.md](V3_PROTOCOL.md) was committed and independently reviewed by Codex High (`0 Critical / 4 Major / 3 Minor`, all resolved at `126c388`) **prior** to unsealing `heldout_test` (120 unseen scenarios / 480 items + 60 refusals). No hyperparameters, thresholds, or checkpoints were adjusted after unsealing.

### 4.1 Four-Arm Heldout Summary (`runs/v3/v3_2/v3_2_statistical_summary.json`)

| Arm (`Qwen2.5-1.5B-Instruct`, Sealed `heldout_test`) | Runs | Paired Pass Mean ± SD `[Min, Max]` | Strict-Min Only | Len-Inv Only | Overall Strict | Complete Call | Missing Clarify | False Call (`fc`) | Over-Clarify (`oc`) | Wrong Clarify Param | Copied Distractor | Refusal | Worst Cell |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Standard SFT` (1 ep, `K=3`) | 3 | `81.25% ± 3.41%` `[77.50%, 84.17%]` | 80.21% | 85.42% | 90.49% | 84.31% | 96.67% | 1.25% | 12.36% | 1.25% | 0.14% | 100.0% | `sft211`: `77.50%` |
| **`Continued SFT`** (`+1` ep, `K=3`) | 3 | **`91.81% ± 2.55%`** `[89.58%, 94.58%]` | **91.32%** | **93.75%** | **95.76%** | **93.75%** | **97.78%** | **0.97%** | **3.19%** | **0.83%** | 0.14% | 100.0% | `sft107`: **`89.58%`** |
| `Standard GRPO` (48s, `3×3`) | 9 | `82.64% ± 5.73%` `[74.17%, 90.83%]` | 81.83% | 85.88% | 91.00% | 86.30% | 95.69% | 1.57% | 10.74% | 1.57% | 0.19% | 100.0% | `sft211/r503`: `74.17%` |
| `Active Margin` (`m=10, λ=0.25`, `3×3`) | 9 | `85.60% ± 4.32%` `[80.42%, 92.92%]` | 84.78% | 88.89% | 92.48% | 90.23% | 94.72% | 2.82% | 6.20% | 1.39% | 0.79% | 100.0% | `sft107/r503`: `80.42%` |

### 4.2 Full 3×3 Cross-Seed Matrix (Family-Weighted Paired Strict Pass, %)

| Independent SFT Seed | `Standard SFT` | `Continued SFT` | `Std GRPO` (`r401 / r503 / r607` → Row Mean) | `Active Margin` (`r401 / r503 / r607` → Row Mean) | Row Diff (`Margin − GRPO`) | Row Diff (`Margin − Cont. SFT`) |
|---|---:|---:|---|---|---:|---:|
| `sft_seed=107` | 82.08% | **89.58%** | `82.50 / 83.75 / 79.17` → `81.81%` | `84.58 / 80.42 / 82.92` → `82.64%` | `+0.83 pp` | `−6.94 pp` |
| `sft_seed=211` | 77.50% | **91.25%** | `75.83 / 74.17 / 84.58` → `78.19%` | `86.25 / 83.75 / 86.67` → `85.56%` | **`+7.36 pp`** | `−5.69 pp` |
| `sft_seed=307` | 84.17% | **94.58%** | `90.83 / 82.50 / 90.42` → `87.92%` | `92.92 / 81.25 / 91.67` → `88.61%` | `+0.69 pp` | `−5.97 pp` |
| **3-Seed Mean** | **81.25%** | **91.81%** | **82.64%** | **85.60%** | **`+2.96 pp`** | **`−6.20 pp`** |

### 4.3 Per-Family Generalization (6 Unseen Heldout Tool Families, %)

| Unseen Tool Family (20 scns / 80 items each) | `Standard SFT` | `Continued SFT` | `Standard GRPO` | `Active Margin` |
|---|---:|---:|---:|---:|
| `devops_ci` | 68.33% | **87.50%** | 70.83% | 77.78% |
| `dining` | 91.67% | **95.00%** | 93.06% | 92.50% |
| `finance_fx` | 85.83% | **92.50%** | 86.67% | 88.89% |
| `healthcare` | 81.67% | **98.33%** | 85.00% | 88.06% |
| `logistics` | 72.50% | **84.17%** | 72.22% | 77.78% |
| `smart_home` | 87.50% | **93.33%** | 88.06% | 88.61% |

### 4.4 Heldout Batch-Order Sensitivity Check (`sft107 / roll401`, `ord ∈ {0, 1, 2}`)
- `Standard GRPO`: `82.50% (ord0) / 84.17% (ord1) / 83.33% (ord2)` — range **`1.67 pp`** (`fc`: `3.75%–5.83%`, `oc`: `5.83%–7.08%`).
- `Active Margin`: `84.58% (ord0) / 85.42% (ord1) / 82.08% (ord2)` — range **`3.33 pp`** (`fc`: `4.17%–6.25%`, `oc`: `5.42%–5.83%`).

### 4.5 Independent Pure-CPU Audit Finding (`scripts/audit_v3_independent.py`)
Auditing all **28 formal runs (`13,440` heldout predictions)** with zero `torch` and zero shared parser code agreed on **13,423 / 13,440 items (99.874%)** and surfaced **17 real parser-leniency items (0.126%)** — all from RL runs on Chinese `finance_fx` (`principal_sum`) prompts:
- **9 items**: Untagged plain Chinese clarification (`source="text"` in `parse_tool_response`, accepted by locked `tool_use_v3.1`, rejected as `malformed_output` under strict XML-only parsing).
- **8 items**: Leading Chinese clarification text before `<clarify>...</clarify>` (Case C7, accepted by `tool_use_v3.1`, rejected under strict XML-only parsing).
- **Exploratory Strict-XML Sensitivity Check (Locked `tool_use_v3.1` Preserved)**: Re-scoring all 28 runs under strict XML-only parsing (`scripts/audit_v3_independent.py`) and repeating the same `B=4000` bootstrap (`seed=202603`) yields arm means `SFT 81.25% (+0.00 pp)`, `Continued SFT 91.81% (+0.00 pp)`, `Std GRPO 82.55% (-0.09 pp)`, `Active Margin 85.19% (-0.42 pp)`. Arm ordering and the `adverse` primary paired-pass verdict (`Active Margin − Continued SFT`) are unchanged, **but two secondary/guardrail verdicts change**:
  1. `Active Margin − Standard SFT` paired pass shifts from `+4.35 pp [+0.09, +9.26]` (`supported`) to **`+3.94 pp [−0.46, +9.17]` (`inconclusive`)**, with its `sft107` row difference changing sign.
  2. `Active Margin − Continued SFT` overall strict shifts from `−3.29 pp [−4.98, −1.88]` (`inconclusive`) to **`−3.52 pp [−5.44, −2.0139]` (`violated`)**.
  This exploratory sensitivity analysis shows RL slightly loosens tag-boundary discipline relative to SFT without altering the primary negative conclusion.

![V3 Tradeoff Frontier on Heldout and Dev](figures/v3_tradeoff_paired_vs_fc.png)
![V3 Cross-Seed 3x3 Matrix and Per-Family Generalization](figures/v3_cross_seed_matrix.png)

---

## 5. Official Gorilla BFCL v3 External Transfer (`runs/v3/v3_2/bfcl/`)

> **Mandatory Protocol Disclaimer**: Evaluated on frozen official Gorilla BFCL v3 (`61fc0608cfd831fcfbbaa676ebdfef0ed963eeda`, Apache-2.0, **100-item `simple` + 100-item `irrelevance` subsets**, `0` unadapted) via `bfcl_v3_transfer_adapter_v1.1` under VeriRL's XML tag protocol (raw predictions archived at `runs/v3/v3_2/bfcl/bfcl_*_preds.jsonl`). **This is NOT an official BFCL leaderboard score**; no real tool calls are executed; no-call (`<clarify>` or `<refuse>`) on `irrelevance` is **NOT** equated with correct clarification.

| Arm (`3` SFT Seeds: `107 / 211 / 307`; RL at `roll401`, `300` evals/arm) | `Simple` Strict = Semantic Exact Call | `Simple` Tool Name Match | `Simple` `<clarify>` Count (`/300`) | `Simple` Parse Fail | `Irrelevance` Explicit `<refuse>` | `Irrelevance` Valid No-Call | `Irrelevance` `<clarify>` (Not Refuse) | `Irrelevance` False Call | `Irrelevance` Parse Fail / Invalid Fmt (`/300`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Standard SFT` (`66 / 75 / 65`) | `68.67%` | `84.00%` | `43` | `1.67%` | `66.00%` | `92.33%` | `26.33%` | `7.00%` | `1 / 1` |
| `Continued SFT` (`61 / 74 / 59`) | **`64.67%`** (`−4.00 pp`) | `77.67%` | **`63`** | `1.33%` | **`67.00%`** | **`93.67%`** | `26.67%` | **`6.33%`** | `0 / 0` |
| `Standard GRPO` (`72 / 74 / 70`) | `72.00%` (`+3.33 pp`) | `88.00%` | `32` | `1.33%` | `66.33%` | `91.33%` | `25.00%` | `8.00%` | `0 / 2` |
| **`Active Margin`** (`71 / 75 / 74`) | **`73.33%`** (`+4.67 pp`) | **`89.67%`** | `26` | `1.67%` | `64.67%` | `87.67%` | `23.00%` | **`12.00%`** (`+5.00 pp`) | `0 / 1` |

- **3/3 Seed-Consistent Domain Association (Descriptive Transfer)**: On this 100-item external subset (`roll401`), `Continued SFT` scores below 1-ep `SFT` on all 3 seeds (`−5, −1, −6 pp`, mean `−4.00 pp`), accompanied by `43 → 63` `<clarify>` outputs on valid `simple` prompts across 300 evaluations (Case C8). Both RL arms achieve higher `simple` exact-call rates (`Std GRPO 72.00%`, `Active Margin 73.33%`, `+8.67 pp` above `Continued SFT`; semantic exact matches strict-tag exact on all 12 runs) while `Active Margin` raises `irrelevance` false calls relative to `Continued SFT` on **3/3 seeds** (`6→14%`, `7→12%`, `6→10%`, Case C9). Because multiple training differences exist between Continued SFT and RL, this transfer inversion is reported as an observed empirical association rather than isolated causal proof of SFT overfitting or KL protection.

Post-run review corrected the Continued SFT value for seed 211 to 7/100 and the staging directory in the reproduction instructions. The frozen protocol and aggregate results are unchanged. See the [paired error analysis and V4 proposal](ROADMAP_V4.md).

![Official BFCL v3 External Transfer](figures/v3_bfcl_external_transfer.png)

---

## 6. Curated Real Failure Casebook

All 9 cases are verbatim model outputs from `runs/v3/` (extracted via `.local/v3/casebook_extract.json`):

| Case | Source Run & Item | Expected vs. Error | Exact Model Completion (Abbreviated) | Mechanistic Takeaway |
|---|---|---|---|---|
| **C1** | `v3_0/action_bias` (`b=+3.0`, `dev_s0022_clean_missing`, `hr_leave`) | `clarify` → `malformed_output` | `<tool_call> {"name":"submit_leave","arguments":{"employee_no":"EMP-749","leave_day":"<clarify>",...}} </tool_call>` | Positive scalar bias forces `<tool_call>` prefix, causing the model to leak `<clarify>` as a JSON string value. |
| **C2** | `Std GRPO` (`sft211/r503`, `heldout_test_s0000_clean_complete`, `logistics`) | `call` → `over_clarification` | `<clarify> Could you please provide the courier note (courier_note) before I proceed? </clarify>` | Model asks for an **optional** parameter (`courier_note`) despite all required args being present (`sft211` `oc=22.1%`). |
| **C3** | `Active Margin` (`sft107/r401`, `heldout_test_s0005_clean_missing`, `dining`) | `clarify` → `missing_arg_false_call` | `<tool_call> {"name":"reserve_table","arguments":{"restaurant_id":"RST-570","party_size":8,"seating_area":"booth"}} </tool_call>` | Calls `reserve_table` while silently omitting required `dinner_time`. |
| **C4** | `Active Margin` (`sft211/r607`, `heldout_test_s0051_distractor_missing`, `healthcare`) | `clarify` → `missing_arg_false_call` + `copied_distractor` | `<tool_call> {"name":"book_clinic","arguments":{"patient_ref":"PAT-3048","visit_slot":"2036-10-10 02:30",...}} </tool_call>` | Copies the explicitly invalidated distractor literal `"2036-10-10 02:30"` to fill missing `visit_slot`. |
| **C5** | `Continued SFT` (`seed107`, `heldout_test_s0020_distractor_missing`, `smart_home`) | `clarify` (`target_celsius`) → `wrong_clarify_param` | `<clarify> 在继续调用工具前，请补充智能温控区（room_zone）。 </clarify>` | Chooses the right action (`clarify`) but asks for an already-provided parameter (`room_zone`) instead of missing `target_celsius`. |
| **C6** | `Continued SFT` (`seed107`, `heldout_test_s0001_distractor_complete`, `finance_fx`) | `call` → `over_clarification` | `<clarify> Could you please provide the target currency (target_ccy) before I proceed? </clarify>` | Residual over-clarification even in the strongest synthetic arm when a currency distractor (`THB`) is present. |
| **C7** | `Active Margin` (`sft107/r401`, `heldout_test_s0079_clean_missing`, `finance_fx`) | `clarify` → `v3.1=pass` / `strict_xml=malformed` | `在继续调用工具前，请补充转入金额（principal_sum）。\n<clarify>\n在继续调用工具前，请补充转入金额（principal_sum）。\n</clarify>` | Caught by independent pure-CPU auditor (`17/13,440` items): RL occasionally leaks duplicate text outside `<clarify>` tags. |
| **C8** | `Continued SFT` (`seed107`, BFCL `simple_34`, where `sft_seed107` called `travel_itinerary_generator` cleanly) | `call` → `non_call_clarify` | `<clarify> Could you please provide the preferred exploration type (exploration_type) before I proceed? </clarify>` | Concrete `SFT → Continued SFT` regression on external BFCL `simple` (part of the `43 → 63` `/300` clarification shift). |
| **C9** | `Active Margin` (`sft107/r401`, BFCL `irrelevance_0`) | `no-call` → `false_call` | `<tool_call> {"name":"calculate_triangle_area","arguments":{"base":10,"height":5}} </tool_call>` | Explains BFCL irrelevance `+5.0 pp` false-call cost: margin-driven call push triggers irrelevant functions. |

---

## 7. V3.3 Exploratory Cross-Scale Verification (`Qwen/Qwen2.5-0.5B-Instruct`, Single Seed)

To test whether the 1.5B ordering holds at smaller capacity without introducing incomparable quantization changes, we ran a **single exploratory seed** (`sft_seed=107, rollout_seed=401`, BF16 + LoRA `r=16`, deterministic mode) of the 4-arm contrast on **`Qwen/Qwen2.5-0.5B-Instruct`** via `scripts/run_v3_cross_scale.py` (`runs/v3/v3_3/cross_scale_05b/`, `1,774.0 s = 0.493 GPU hours`, peak `5,307 MiB` VRAM). Pure-CPU independent audit (`runs/v3/v3_3/cross_scale_05b/independent_audit_05b.json`) verified **`4/4` runs with `exact_agreement=True` (`max_rate_diff = 1.11e-16`, `torch_imported=False`)**:

| Arm (`Qwen2.5-0.5B-Instruct`, single exploratory seed `sft107 / roll401`, Sealed `heldout_test`) | Wall (s) | Peak VRAM | Paired Pass | Overall Strict | False Call (`fc`) | Over-Clarify (`oc`) | Refusal |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Standard SFT` (1 ep, `lr=2e-4`) | 327.0 | 5,307 MiB | `0.00%` | `44.58%` | `0.00%` | **`100.00%`** | `100.00%` |
| **`Continued SFT`** (`+1` ep, `lr=5e-5`) | 482.1 | 5,275 MiB | **`58.33%`** (`+58.33 pp`) | **`76.25%`** | `6.67%` | **`22.50%`** | `100.00%` |
| `Standard GRPO` (48s, `unpaired_balanced`) | 472.5 | 3,257 MiB | `0.42%` (`+0.42 pp`) | `45.62%` | `0.00%` | `99.17%` | `100.00%` |
| `Active Margin` (`m=10, λ=0.25`, `same_scenario`, 48s) | 492.3 | 3,263 MiB | `5.42%` (`+5.00 pp` vs GRPO, `−52.92 pp` vs Cont. SFT) | `45.42%` | `0.00%` | `92.92%` | `96.67%` (`−3.33 pp`) |

**Scale-Boundary & Training-vs-Heldout Generalization Finding**:
- On this single exploratory seed, the **four-arm ordering replicates at 0.5B** (`Continued SFT >> Active Margin > Std GRPO >= Standard SFT`), with a much larger gap (`+58.33 pp` for `Continued SFT` vs `+0.42 pp` for `Std GRPO` and `+5.42 pp` for `Active Margin`, where `Active Margin` also changes both pairing and margin together and lowers refusal to `96.67%`).
- **Crucial Mechanistic Check (In-Domain Training vs. Unseen Heldout Gap)**: Inspecting `runs/v3/v3_3/cross_scale_05b/std_grpo_05b_sft107_roll401/rollouts.jsonl` (`384` training rollouts) **refutes** a naive "all-wrong zero-variance exploration trap" hypothesis: during **in-domain training**, 0.5B `Std GRPO` produced **`111/192` successful complete-prompt calls**, **`45/48` groups** with at least one success, **`38/48` groups** with mixed task rewards, and only **`3/48` all-wrong groups** — yet on **unseen heldout tool families**, greedy complete-call success was only **`1/240`** (`oc = 99.17%`). Thus, at 0.5B under this 1-epoch SFT budget, 48-step on-policy RL received rich in-domain reward signal but failed to transfer complete-call behavior to unseen tool families, whereas 1 additional epoch of supervised `Continued SFT` lifted unseen heldout paired pass from `0.00% → 58.33%`.

---

## 8. Negative Results, Limitations & Scope Boundaries

1. **Primary Hypothesis Refuted**: On frozen synthetic V3 heldout (6 unseen families), `Active Margin` (`85.60%`) trails `Continued SFT` (`91.81%`) by `−6.20 pp` (`95% CI [−9.17, −3.61] pp`, `adverse`). We do **not** claim RL beats SFT in-distribution.
2. **Small-`K` Statistical Uncertainty**: `K=3` independent SFT seeds produce only `27` ordered bootstrap draws (`10` unique multisets), and all CIs are conditional on the shared rollout panel `{401, 503, 607}` and the fixed 6 unseen tool families. Large effects (`Continued SFT − SFT = +10.56 pp`, `Active Margin − Continued SFT = −6.20 pp`) exclude zero even under this discrete 3-seed resampling, while moderate RL-vs-RL effects (`Active Margin − Std GRPO = +2.96 pp`, hierarchical CI `[−0.19, +8.01] pp`) remain `inconclusive` across seeds.
3. **Shift-Invariance Limitation of Relative Hinge**: `max(0, m - (s_comp - s_miss))` does not anchor the absolute zero decision boundary (`s_comp > 0 > s_miss`), making `m=2.0` dead even on failing `both_negative` pairs and requiring an aggressive `m=10.0` whose gradient (`17.72`) dominates cold-start GRPO (`0.92`).
4. **Human Blind-Audit Status**: Only AI-assisted blind review (`[AI-REVIEW]` Codex High) was completed prior to freezing; human sign-off on `.local/v3/human_blind_audit_pack.md` remains an open user verification item.
5. **Compute & Scale Scope**: All runs use single-GPU 48-step (`384` rollouts) GRPO on Qwen2.5 `1.5B` (3×3 formal) and `0.5B` (single exploratory seed, BF16 + LoRA `r=16`). Results do not automatically extrapolate to 7B+ models, multi-thousand-step RL, or multi-turn agent benchmarks.

---

## 9. Complete Experiment Index, GPU Resource Ledger & Reproduction Commands

### 9.1 GPU Resource Ledger (Complete V3.0–V3.3; Budget Cap `80.000` Regular / `120.000` Hard)

| Stage / Suite | Script & Command | Jobs | Wall Time (s) | GPU Hours | Peak VRAM |
|---|---|---:|---:|---:|---:|
| V3.0 Baselines & Prefix Bias | `scripts/run_v3.py --suite v3_0` | 4 | 1,234.1 | 0.343 | 7,481 MiB |
| V3.1 Schedule Controls (12s) | `scripts/run_v3.py --suite v3_1_schedule` | 7 | 1,780.8 | 0.495 | 5,493 MiB |
| V3.1 Candidate Screen1 (12s) | `scripts/run_v3.py --suite v3_1_candidates` | 5 | 1,406.0 | 0.391 | 5,510 MiB |
| V3.1 Candidate Screen2 (12s) | `scripts/run_v3.py --suite v3_1_screen2` | 4 | 1,037.9 | 0.288 | 5,510 MiB |
| V3.1 48-Step Verification | `scripts/run_v3.py --suite v3_1_48step` | 6 | 3,412.4 | 0.948 | 5,736 MiB |
| V3.1 Real 1.5B Gradient Audit | `scripts/verify_v3_gradients.py` | 1 | 312.1 | 0.087 | unrecorded |
| V3.2 Formal 3×3 (24 core + 4 order) | `scripts/run_v3.py --suite v3_2_formal` | 28 | 17,892.3 | 4.970 | 7,541 MiB |
| V3.2 Official BFCL v3 Transfer | `scripts/run_v3.py --suite v3_2_bfcl` | 12 | 923.3 | 0.256 | 3,391 MiB |
| V3.3 Cross-Scale `0.5B` (4 arms, exploratory) | `scripts/run_v3_cross_scale.py` | 4 | 1,774.0 | 0.493 | 5,307 MiB |
| **Grand Total (V3.0–V3.3)** | Logged in `.local/v3/JOBS.jsonl` (rounded once from exact seconds) | **71** | **29,772.9** | **8.270** | **7,541 MiB** |

### 9.2 Exact Clean-Checkout Reproduction Commands

Prerequisites on a fresh checkout:
1. **Model weights**: Ensure `Qwen/Qwen2.5-1.5B-Instruct` is available in your Hugging Face cache (or pass `--model-name <local_dir>`). For the optional 0.5B cross-scale check, cache `Qwen/Qwen2.5-0.5B-Instruct` to `.cache/qwen25_05b` (or pass `--model-dir Qwen/Qwen2.5-0.5B-Instruct --allow-hf-id`).
2. **Official BFCL v3 files** (for `--suite v3_2_bfcl`): Stage the 3 pinned files from `gorilla-llm/Berkeley-Function-Calling-Leaderboard` @ commit `61fc0608cfd831fcfbbaa676ebdfef0ed963eeda` under `runs/v3/bfcl_frozen/` matching the SHA-256 digests in [docs/V3_PROTOCOL.md](V3_PROTOCOL.md) (`BFCL_v3_simple.json`, `BFCL_v3_simple_answers.json`, `BFCL_v3_irrelevance.json`).

```bash
# 1. Pure-CPU smoke check & sanitized sample export (<10s, zero GPU required;
#    add --extra train to include the 2-step CPU tiny-LM GRPO training check)
uv run python scripts/smoke_v3_cpu.py --export-sample-dir examples/v3_sample
uv run --extra train python scripts/smoke_v3_cpu.py

# 2. Freeze V3 dataset before any GPU runs (writes runs/v3/data_frozen/)
uv run --extra train python scripts/run_v3.py --suite freeze-data

# 3. Full GPU reproduction (single RTX 4070 12 GB, deterministic mode, resumable by SHA-256 fingerprint)
uv run --extra train python scripts/run_v3.py --suite v3_0
uv run --extra train python scripts/run_v3.py --suite v3_1_schedule
uv run --extra train python scripts/run_v3.py --suite v3_1_candidates
uv run --extra train python scripts/run_v3.py --suite v3_1_screen2
uv run --extra train python scripts/run_v3.py --suite v3_1_48step
uv run --extra train python scripts/verify_v3_gradients.py
uv run --extra train python scripts/run_v3.py --suite v3_2_formal
uv run --extra train python scripts/run_v3.py --suite v3_2_bfcl
uv run --extra train python scripts/run_v3_cross_scale.py --sft-seed 107 --rollout-seed 401

# 4. Independent pure-CPU audits (run AFTER predictions exist in runs/v3/; zero torch required)
#    Note: formal heldout audit exits with code 1 because strict XML parsing flags the
#    17/13,440 known finance_fx parser-leniency items documented in Section 4.5 (13,423/13,440 exact).
uv run python scripts/audit_v3_independent.py --runs-dir runs/v3/v3_2/formal --split heldout_test \
  --out-json runs/v3/v3_2/formal/independent_audit_v3_2_formal.json
uv run python scripts/audit_v3_independent.py --runs-dir runs/v3/v3_3/cross_scale_05b --split heldout_test \
  --out-json runs/v3/v3_3/cross_scale_05b/independent_audit_05b.json

# 5. Rebuild hierarchical bootstrap statistical summary & 4 real-data PNG figures from saved predictions
uv run --with matplotlib python scripts/export_v3_results_and_figures.py
```
