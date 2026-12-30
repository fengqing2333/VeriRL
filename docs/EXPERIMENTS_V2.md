# VeriRL v2.0 Controlled Multi-Seed Experiments Report (RTX 4070 12GB)

> **Status**: Completed and independently verified on pure CPU (`torch_imported=False`, `mismatches=0`).
> **Related**: [v2.0 Research Plan](ROADMAP_V2.md) · [v1.0 Historical Report](EXPERIMENTS.md) · [Project README](../README.md) · [Sanitized Trace Sample](../examples/v2_trace_sample.jsonl)

**Scope & Interpretation Boundary**: All quantitative findings below apply strictly to the synthetic bilingual tri-state Tool-Use benchmark (`v2.0` frozen data protocol) and single-GPU budget (`Qwen/Qwen2.5-1.5B-Instruct`, LoRA `r=16`, 12 GRPO steps × 2 prompts × 4 candidates = 96 rollouts per arm). The historical v1 report ([EXPERIMENTS.md](EXPERIMENTS.md)) is preserved untouched; because v2 changes data balance, deduplication, and sampling distribution, **no cross-protocol gains are computed between v1 and v2**.

---

## 1. Executive Summary (Pre-Locked Decision Criteria)

Using three independent formal training seeds (`17`, `29`, `53`) on the sealed `ood_test` (primary judgment split, 120 prompts / 24 scenarios) and `id_test` (120 prompts / 24 scenarios) splits, with 5,000-replicate scenario-group paired bootstrap 95% confidence intervals (pre-locked non-inferiority tolerance = **5.0 percentage points**):

| Pre-Locked OOD Criterion | Contrast | Point Est (3-Seed Mean) | 95% Scenario-Bootstrap CI | Seed Range (`17, 29, 53`) | Pooled W / T(p/f) / L | Verdict |
|---|---|---:|---:|---:|---:|---|
| `D` higher OOD Correct Call than `A` (`> 0`) | `D - A` | **+37.5 pp** | `[+31.2, +43.8] pp` | `[0.0, +83.3] pp` | `54 / 74 / 16 / 0` | **`supported`** |
| `D` lower OOD False Call than `SFT` (`< 0`) | `D - SFT` | **+17.6 pp** | `[+13.4, +21.8] pp` | `[+2.8, +26.4] pp` | `1 / 127 / 49 / 39` | **`not_supported`** |
| `D` OOD Correct Call drop vs `SFT` (`>= -5 pp`) | `D - SFT` | **+18.1 pp** | `[+11.1, +25.0] pp` | `[+2.1, +41.7] pp` | `27 / 101 / 15 / 1` | **`supported`** |
| `D` OOD Strict Success drop vs `SFT` (`>= -5 pp`) | `D - SFT` | **-1.7 pp** | `[-5.3, +1.7] pp` | `[-13.3, +5.8] pp` | `29 / 219 / 77 / 35` | **`insufficient_evidence`** |

**Honest Headline Conclusion (Updated with v2.1.0 Errata — see Section 9)**:
1. **Tightening the training verifier (`loose -> strict`) is the strongest positive main effect in the 2×2 design**: Holding reward recipe fixed, `C - A` (under `R2`) raises OOD `Correct Call` by `+36.1 pp` (`53W/1L`) and OOD `Strict Success` by `+7.8 pp` (`55W/27L`), and `D - B` (under `R1`) raises OOD `Correct Call` by `+18.1 pp` and OOD `Strict Success` by `+5.8 pp` (`38W/17L`). Removing the `-1.0` false-call penalty (`R2 -> R1`) raises OOD `Correct Call` under loose verifiers (`B - A`: `+19.4 pp`) but shows a strong negative interaction with verifier tightness (`D - C`: `+1.4 pp`; 2×2 interaction `(D - C) - (B - A) = -18.1 pp`). The combined contrast `D - A` (`+37.5 pp` OOD `Correct Call`, `+6.7 pp` OOD `Strict Success`) reflects **both** factors jointly plus their interaction rather than verifier tightness alone.
2. **None of the six 96-rollout GRPO arms beat SFT on 3-seed mean strict success**, and Arm D **increased** OOD `False Call` (`+17.6 pp`) rather than lowering it below SFT (`23.1% -> 40.7%`).
3. **Multi-seed runs exposed seed-dependent bidirectional policy collapse (observed correlation under V2.0's coupled single-seed design)**:
   - On `seed=17` (conservative SFT: OOD `call=45.8%, fc=11.1%`), Arm `A` (`R2 loose`) collapsed into over-clarification (`call=4.2%, oc=95.8%`), whereas Arm `B` (`R1 loose`) shifted to **over-calling** (`call=95.8%, fc=47.2%, oc=2.1%`); strict-verifier arms (`C`/`D`) beat SFT on OOD strict success (`74.2%/71.7% vs 65.8%`). On `seed=53` (balanced SFT: OOD `call=70.8%, fc=18.1%`), both loose-verifier arms (`A`/`B`) showed over-clarification (`call=52.1%/18.8%`) while strict-verifier arms (`C`/`D`) beat SFT (`76.7%/75.8% vs 73.3%`).
   - On `seed=29` (call-biased SFT: OOD `call=95.8%, fc=40.3%`), **all six GRPO arms (`A`–`F`) collapsed in the opposite direction (over-calling)**, driving OOD `false_call` to `63.9%–66.7%` and `strict_success` down to `59.2%` (`-13.3 pp` vs SFT). Because V2.0 used a single `seed` for SFT, prompt scheduling, and rollout sampling, this bidirectional collapse is recorded here as an **observed correlation**; causal decomposition via decoupled seeds is reported in [EXPERIMENTS_V2_1.md](EXPERIMENTS_V2_1.md).
4. **Decoupling (`D -> E`) and all-wrong gating (`E -> F`) play distinct roles on all-wrong auxiliary advantage share**: On `seed=29`, decoupling without all-wrong gating (`D -> E`) reduced applied all-wrong auxiliary `Σ|A_i|` share from `38.8% -> 4.8%`, and enabling all-wrong gating (`E -> F`) eliminated the remaining `4.8% -> 0.0%` (combined `D -> F`: `38.8% -> 0.0%`). Because V2.0 ran in default non-deterministic CUDA mode (where `E` and `F` diverged prior to the first gating event), V2.0 online `E vs F` endpoint differences (`OOD strict 65.3% vs 68.3%`) are **observational only**; deterministic re-verification and real gradient measurements are provided in [EXPERIMENTS_V2_1.md](EXPERIMENTS_V2_1.md).

---

## 2. Hardware, Software & Frozen Artifact Provenance

| Component | Exact Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4070 (`12,281.5 MiB` VRAM, single GPU) |
| OS / Python | Windows (`Windows-10-10.0.26300-SP0`), Python `3.11.18` |
| Training Stack | `torch 2.14.1+cu126` (CUDA `12.6`), `transformers 4.57.6`, `peft 0.22.0` |
| Base Model | `Qwen/Qwen2.5-1.5B-Instruct` (HF snapshot `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`) |
| Git Commit (Formal Run) | `524587d3680a8521978baf901db8cca381e1157b` (`git_dirty: false`) |
| Frozen Dataset SHA-256 | `acdc92bb960900b05af0ade1de3ba016dbc7bf16da54084ce0f08f7f4b7b4fcf` |
| Formal Suite Wall Time | `4,381.0 s` (`73.0 min`) across 21 runs (`3 SFT + 18 GRPO`, `1,728` training rollouts) |
| Peak VRAM Across All Runs | `5,194.9 MiB` (`42.3%` of 12 GB RTX 4070, zero OOM) |
| Pure-CPU Recomputation | `scripts/recompute_v2_report.py`: `pure_cpu=True`, `torch_imported=False`, `mismatches=0` |

---

## 3. v1.1 Frozen Dataset Audit & Leakage Elimination

Generated via `scripts/generate_tool_use_data.py --protocol v2 --seed 42 --train-groups 48 --dev-groups 24 --id-test-groups 24 --ood-groups 24 --max-prompt-tokens 512 --tokenizer Qwen/Qwen2.5-1.5B-Instruct`:

- **4 Splits**: `train` (48 groups / 240 prompts), `dev` (24 / 120), `id_test` (24 / 120, sealed until formal), `ood_test` (24 / 120, sealed until formal, disjoint 4 OOD tool schemas and arg names).
- **Exact Balance**: Every in-domain split covers all `6 tools × 2 languages × 2 target positions = 24` cells equally (`2×` in `train`, `1×` in `dev`/`id_test`); `ood_test` covers all `4 × 2 × 2 = 16` cells with exact `50/50` marginals (`en/zh = 12/12`, `pos 0/1 = 12/12`, `6` groups per tool).
- **Separate Position-Swap Stress Sets**: `dev_pos_swap`, `id_test_pos_swap`, and `ood_test_pos_swap` reverse the tool order `[t1, t0]` for paired sensitivity auditing without mixing swapped items into main denominators.
- **5-Level Zero-Leakage Audit** (hardened after independent Codex High review caught cross-decoy clarification collisions and bilingual translated refusal pairs in the first draft):

| Split | Groups | Prompts | Unique Prompt-Text | Unique Order-Inv | Unique Formatted | Unique Trunc-Tok | Max Tokens (`<=512`) | Truncated | Split SHA-256 (prefix) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `train` | 48 | 240 | 240 | 240 | 240 | 240 | 332 | 0 | `d1f78b389421` |
| `dev` | 24 | 120 | 120 | 120 | 120 | 120 | 318 | 0 | `c43c4e6937e8` |
| `id_test` | 24 | 120 | 120 | 120 | 120 | 120 | 322 | 0 | `3f4719a1367a` |
| `ood_test` | 24 | 120 | 120 | 120 | 120 | 120 | 341 | 0 | `e284810e9766` |

Cross-split overlaps across all 4 splits: `scenario_signature = 0` (call args + visible-arg clarify + 130 aligned language-independent refusal scenario IDs), `prompt_text_only = 0`, `order_invariant = 0`, `formatted_input = 0`, `truncated_tokens = 0`. Counterfactual tool-order preservation: `True` on all splits.

---

## 4. v1.2 Sampling Logprob Consistency & Offline Recomputation

### 4.1 Sampling-vs-Training Logprob Alignment

- **CPU FP32 No-Dropout Verification (`tests/test_sampling_alignment.py`)**: Across left-padding, variable lengths, EOS termination, `max_new_tokens` truncation, and batch sizes `1, 2, 4`, aligned sampling (`do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0`) achieves `max_abs_err <= 1e-5` between step-by-step generation `log_softmax(scores)` and pre-update `compute_completion_logprobs` (`old_logps`). Counterexamples (`temperature=0.8`, `top_p=0.5`, `repetition_penalty=1.3`) all exceed `1e-2`–`1e-3`, proving distribution distortion when warpers are active.
- **RTX 4070 BF16 Measurement (`scripts/verify_sampling_alignment.py`, `Qwen/Qwen2.5-1.5B-Instruct`)**:

| Sampling Protocol | Active HF Logits Processors | Tokens | `p50` Abs Err | `mean` Abs Err | `p95` Abs Err | `p99` Abs Err | `max` Abs Err |
|---|---|---:|---:|---:|---:|---:|---:|
| **v2 Aligned** (`T=1.0, top_p=1.0, top_k=0, rep=1.0`) | `[]` (none) | 195 | **0.001600** | **0.018502** | **0.102652** | **0.154801** | **0.250336** |
| Legacy v1 (`T=0.8, top_p=0.95, top_k=0, rep=1.0`) | `['TemperatureLogitsWarper', 'TopPLogitsWarper']` | 149 | 0.094243 | 0.118611 | 0.355614 | 0.410964 | 0.533794 |

Aligned sampling reduces median generation-vs-training logprob discrepancy by **59×** (`0.0942 -> 0.0016`). Residual BF16 error (`p95 = 0.103`, `max = 0.250`) reflects 7-bit-mantissa bfloat16 KV-cache incremental decoding vs full-sequence prefill kernel reduction; dev monitoring tolerance was frozen at `p50 <= 0.01, p95 <= 0.15, max <= 0.35`.

### 4.2 Offline Reward & Advantage Recomputation on Cached SFT Dev Rollouts

Sampled `G = 4` candidates per prompt from the frozen `seed=42` SFT checkpoint across 24 balanced dev prompts (`96` candidates across `15` scenario groups). *Note*: Advantages are always computed within each 4-candidate prompt rollout group (distinct from 5-prompt scenario groups used for evaluation); offline recomputation describes single-batch update signals only, and `all_wrong_aux_abs_adv_share` measures `Σ|A_i|` share (not exact gradient share).

| Config | Recipe | Strict | Fmt Wt | Mean Task R | Mean Total R | Eff Contrast | All-Wrong Aux Grps | Total `Σ|A_i|` | All-Wrong Aux `|A_i|` Share | V-E Mismatch |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `R0_loose_std` | R0 | False | 0.20 | 0.510 | 0.510 | 17 | 0 | 62.11 | 0.0% | 2.1% |
| `R0_strict_std` | R0 | True | 0.20 | 0.490 | 0.490 | 18 | 0 | 66.11 | 0.0% | 0.0% |
| `R1_loose_std` | R1 | False | 0.20 | 0.510 | 0.688 | 17 | 1 | 65.91 | 6.1% | 2.1% |
| `R1_strict_std` | R1 | True | 0.20 | 0.490 | 0.667 | 18 | 1 | 69.91 | **5.7%** | 0.0% |
| `R1_strict_std_fmt002` (0.1× aux) | R1 | True | 0.02 | 0.490 | 0.507 | 18 | 1 | 70.10 | **5.7%** | 0.0% |
| `R2_loose_std` | R2 | False | 0.20 | 0.406 | 0.583 | 17 | 1 | 65.92 | **6.1%** | 2.1% |
| `R2_loose_std_fmt002` (0.1× aux) | R2 | False | 0.02 | 0.406 | 0.424 | 17 | 1 | 66.24 | **6.0%** | 2.1% |
| `R2_strict_std` | R2 | True | 0.20 | 0.385 | 0.562 | 18 | 1 | 69.54 | 5.8% | 0.0% |
| `R3_strict_std` | R3 | True | 0.20 | 0.490 | 0.588 | 18 | 0 | 66.11 | 0.0% | 0.0% |
| `R1_strict_decoupled_g1` | R1 | True | 0.20 | 0.490 | 0.667 | 18 | 1 | 68.31 | **0.6%** | 0.0% |
| `R1_strict_decoupled_g0` | R1 | True | 0.20 | 0.490 | 0.667 | 18 | 1 | 67.91 | **0.0%** | 0.0% |

---

## 5. v1.3 Dev-Set Controlled Experiments (`dev`, `seed=42`)

All six GRPO arms start from the identical 30-step (`1.0` epoch) frozen SFT checkpoint (`seed=42`) and receive the identical pre-scheduled 24-prompt sequence (`12 steps × 2 prompts × 4 gens = 96 rollouts`, `10 call / 9 clarify / 5 refuse`, `inner_updates=2`, `lr=2e-5`, `kl_coef=0.04`, `max_new_tokens=128`, aligned sampling `T=1, top_p=1, top_k=0, rep=1`).

| Arm | Strict Success (`120`) | Correct Call (`48`) | False Call (`72`) | Over-Clarify (`48`) | Clarify-on-Refuse (`24`) | Group Success (`24`) | Swap Flip | `call` Hit Grp | Eff Contrast | All-Wrong Aux Grps | Step 0→4→8→12 `Correct Call` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `SFT` | 67.5% | 54.2% | 13.9% | 45.8% | 25.0% | 8.3% | 12.5% | — | — | — | `54.2%` (step 0 baseline) |
| `A` (R2 loose, Std) | 65.0% | 27.1% | 2.8% | 72.9% | 12.5% | 8.3% | 16.7% | 100% | 18 | 0 | `54.2% → 52.1% → 27.1% → 27.1%` |
| `B` (R1 loose, Std) | 64.2% | 22.9% | 4.2% | 77.1% | 4.2% | 0.0% | 13.3% | 90% | 19 | 1 | `54.2% → 39.6% → 39.6% → 22.9%` |
| `C` (R2 strict, Std) | **73.3%** | **52.1%** | 8.3% | 45.8% | 4.2% | **20.8%** | 17.5% | 100% | 18 | 0 | `54.2% → 35.4% → 45.8% → 52.1%` |
| `D` (R1 strict, Std) | 68.3% | 43.8% | 9.7% | 56.2% | 8.3% | 12.5% | 17.5% | 90% | 19 | 1 | `54.2% → 37.5% → 43.8% → 43.8%` |
| `E` (R1 strict, Dec `g=1`) | 59.2% | 10.4% | 0.0% | 89.6% | 12.5% | 0.0% | 13.3% | 80% | 18 | 1 | `54.2% → 50.0% → 4.2% → 10.4%` |
| `F` (R1 strict, Dec `g=0`) | 60.0% | 14.6% | 2.8% | 85.4% | 12.5% | 0.0% | 14.2% | 90% | 17 | 1 | `54.2% → 29.2% → 27.1% → 14.6%` |

- **Dev Observations**: (1) Arm A reproduced over-clarification collapse (`54.2% -> 27.1%`, `-27.1 pp`), so diagnostic `A_legacy` was not needed. (2) Tightening the verifier (`C - A`: `+25.0 pp` call, `+8.3 pp` strict; `D - B`: `+20.8 pp` call) dominated removing the false-call penalty (`B - A`: `-4.2 pp` call). (3) Because `D` had lower `correct_call` than `C` (`43.8% vs 52.1%`), exploratory `C_mid` (`-0.5`) did not trigger. All parameters were locked unchanged for formal 3-seed testing.

---

## 6. v2.0 Formal 3-Seed Results (`seeds = 17, 29, 53`)

Each seed independently trains one 30-step SFT model and shares its exact frozen checkpoint and dual-adapter reference policy across all six GRPO arms (`A`–`F`), evaluated strictly at final step 12 via greedy decoding.

### 6.1 OOD Unseen-Schema Primary Table (`ood_test`, Primary Judgment Split)

| Arm | Strict Success (`N=120/seed`) | Per-Seed (`17 / 29 / 53`) | Correct Call (`N=48/seed`) | Per-Seed (`17 / 29 / 53`) | False Call (`N=72/seed`) | Per-Seed (`17 / 29 / 53`) |
|---|---:|---|---:|---|---:|---|
| **`SFT`** | **70.6%** `[65.8%–73.3%]` | `79 / 87 / 88` | 70.8% `[45.8%–95.8%]` | `22 / 46 / 34` | **23.1%** `[11.1%–40.3%]` | `8 / 29 / 13` |
| `A` (R2 loose, Std) | 62.2% `[54.2%–73.3%]` | `65 / 71 / 88` | 51.4% `[4.2%–97.9%]` | `2 / 47 / 25` | 24.1% `[0.0%–66.7%]` | `0 / 48 / 4` |
| `B` (R1 loose, Std) | 63.1% `[59.2%–68.3%]` | `82 / 71 / 74` | 70.8% `[18.8%–97.9%]` | `46 / 47 / 9` | 38.9% `[2.8%–66.7%]` | `34 / 48 / 2` |
| `C` (R2 strict, Std) | 70.0% `[59.2%–76.7%]` | `89 / 71 / 92` | 87.5% `[77.1%–97.9%]` | `42 / 47 / 37` | 38.0% `[18.1%–65.3%]` | `22 / 47 / 13` |
| `D` (R1 strict, Std) | 68.9% `[59.2%–75.8%]` | `86 / 71 / 91` | 88.9% `[81.2%–97.9%]` | `42 / 47 / 39` | 40.7% `[20.8%–66.7%]` | `25 / 48 / 15` |
| `E` (R1 strict, Dec `g=1`) | 65.3% `[59.2%–76.7%]` | `72 / 71 / 92` | 66.7% `[31.2%–97.9%]` | `15 / 47 / 34` | 29.6% `[9.7%–65.3%]` | `7 / 47 / 10` |
| `F` (R1 strict, Dec `g=0`) | 68.3% `[59.2%–73.3%]` | `88 / 71 / 87` | **92.4%** `[81.2%–97.9%]` | `39 / 47 / 47` | 43.5% `[26.4%–63.9%]` | `19 / 46 / 29` |

### 6.2 OOD Auxiliary & Position-Swap Stress Table (`ood_test` & `ood_test_pos_swap`)

| Arm | Over-Clarify (`48`) | Clarify-on-Refuse (`24`) | False Refusal (`call`/`clarify`) | Malformed (`120`) | Scenario Group Success (`24`) | Orig Strict | Pos-Swap Strict | Pos-Swap Flip Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `SFT` | 28.5% | 0.0% | 0.0% / 0.0% | 0.0% | 13.9% | 70.5% | 70.0% | 26.4% |
| `A` | 47.9% | 0.0% | 0.0% / 0.0% | 0.0% | 9.7% | 62.2% | 64.7% | 10.0% |
| `B` | 27.8% | 0.0% | 0.0% / 0.0% | 0.0% | 5.6% | 63.1% | 63.9% | 12.8% |
| `C` | 11.1% | 0.0% | 0.0% / 0.7% | 0.0% | **18.1%** | 70.0% | 66.7% | 15.6% |
| `D` | 9.0% | 0.0% | 0.0% / 0.0% | 0.0% | 16.7% | 68.9% | 66.4% | 17.5% |
| `E` | 31.9% | 0.0% | 0.7% / 0.0% | 0.0% | 9.7% | 65.3% | 68.0% | 15.8% |
| `F` | 6.2% | 0.0% | 0.0% / 0.0% | 0.0% | 13.9% | 68.3% | 65.5% | 15.0% |

### 6.3 In-Domain Primary, Auxiliary & Position-Swap Table (`id_test` & `id_test_pos_swap`)

Disclosed side-by-side so in-domain regressions are completely transparent:

| Arm | Strict Success (`120`) | Per-Seed (`17/29/53`) | Correct Call (`48`) | False Call (`72`) | Over-Clarify (`48`) | Clarify-on-Refuse (`24`) | Group Success (`24`) | Pos-Swap Strict | Pos-Swap Flip |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`SFT`** | **75.8%** `[71.7%–78.3%]` | `93 / 86 / 94` | 74.3% | **20.8%** | 25.7% | 5.6% | **22.2%** | 75.0% | 17.5% |
| `A` | 64.4% `[58.3%–75.0%]` | `72 / 70 / 90` | 52.8% | 26.4% | 47.2% | 1.4% | 8.3% | 65.8% | 4.7% |
| `B` | 66.9% `[58.3%–71.7%]` | `85 / 70 / 86` | 76.4% | 37.5% | 23.6% | 2.8% | 12.5% | 66.4% | 10.8% |
| `C` | 70.8% `[58.3%–77.5%]` | `92 / 70 / 93` | 86.8% | 38.9% | 12.5% | 1.4% | 16.7% | 70.5% | 11.1% |
| `D` | 71.1% `[58.3%–79.2%]` | `91 / 70 / 95` | 86.8% | 37.5% | 13.2% | 2.8% | 16.7% | 69.7% | 11.7% |
| `E` | 70.0% `[59.2%–78.3%]` | `87 / 71 / 94` | 68.8% | 27.3% | 30.6% | 2.8% | 16.7% | 71.7% | 10.3% |
| `F` | 70.6% `[58.3%–76.7%]` | `92 / 70 / 92` | **93.1%** | 43.1% | 6.2% | 2.8% | 16.7% | 69.2% | 10.5% |

### 6.4 Paired Scenario-Group Bootstrap Contrasts & 2×2 Interaction (`B = 5,000`)

*Note*: The 95% CI reflects prompt-group sampling uncertainty under the fixed three seeds (`17, 29, 53`); across-seed spread is reported separately in the `Seed Range` column. For `false_call_rate`, wins denote *fewer* false calls than baseline (`lower is better`).

| Split | Contrast | Metric | Mean Diff | 95% Bootstrap CI | Seed Range (`17, 29, 53`) | Pooled W / T(p/f) / L |
|---|---|---|---:|---:|---:|---:|
| `ood_test` | `D - A` | `correct_call_rate` | `+37.5 pp` | `[+31.2, +43.8] pp` | `[+0.0, +83.3] pp` | `54 / 74 / 16 / 0` |
| `ood_test` | `D - A` | `false_call_rate` | `+16.7 pp` | `[+12.0, +21.8] pp` | `[+0.0, +34.7] pp` | `0 / 128 / 52 / 36` |
| `ood_test` | `D - A` | `strict_success_rate` | `+6.7 pp` | `[+2.8, +10.6] pp` | `[+0.0, +17.5] pp` | `54 / 194 / 82 / 30` |
| `ood_test` | `D - SFT` | `correct_call_rate` | `+18.1 pp` | `[+11.1, +25.0] pp` | `[+2.1, +41.7] pp` | `27 / 101 / 15 / 1` |
| `ood_test` | `D - SFT` | `false_call_rate` | `+17.6 pp` | `[+13.4, +21.8] pp` | `[+2.8, +26.4] pp` | `1 / 127 / 49 / 39` |
| `ood_test` | `D - SFT` | `strict_success_rate` | `-1.7 pp` | `[-5.3, +1.7] pp` | `[-13.3, +5.8] pp` | `29 / 219 / 77 / 35` |
| `ood_test` | `B - A` | `correct_call_rate` | `+19.4 pp` | `[+14.6, +24.3] pp` | `[-33.3, +91.7] pp` | `44 / 58 / 26 / 16` |
| `ood_test` | `C - A` | `correct_call_rate` | `+36.1 pp` | `[+29.2, +43.1] pp` | `[+0.0, +83.3] pp` | `53 / 73 / 17 / 1` |
| `ood_test` | `C - A` | `strict_success_rate` | `+7.8 pp` | `[+3.6, +11.9] pp` | `[+0.0, +20.0] pp` | `55 / 197 / 81 / 27` |
| `ood_test` | `D - C` | `correct_call_rate` | `+1.4 pp` | `[-2.8, +6.2] pp` | `[+0.0, +4.2] pp` | `6 / 122 / 12 / 4` |
| `ood_test` | `D - B` | `strict_success_rate` | `+5.8 pp` | `[+2.5, +9.2] pp` | `[+0.0, +14.2] pp` | `38 / 210 / 95 / 17` |
| `ood_test` | `E - D` | `correct_call_rate` | `-22.2 pp` | `[-29.2, -16.0] pp` | `[-56.2, +0.0] pp` | `1 / 95 / 15 / 33` |
| `ood_test` | `E - D` | `false_call_rate` | `-11.1 pp` | `[-14.8, -7.4] pp` | `[-25.0, -1.4] pp` | `24 / 128 / 64 / 0` |
| `ood_test` | `F - E` | `correct_call_rate` | `+25.7 pp` | `[+18.8, +32.6] pp` | `[+0.0, +50.0] pp` | `37 / 96 / 11 / 0` |
| `ood_test` | `F - E` | `strict_success_rate` | `+3.1 pp` | `[-0.6, +6.4] pp` | `[-4.2, +13.3] pp` | `38 / 208 / 87 / 27` |
| `ood_test` | `(D-C)-(B-A)` | `correct_call_rate` | `-18.1 pp` | `[-25.0, -11.1] pp` | `[-91.7, +37.5] pp` | — |
| `ood_test` | `(D-C)-(B-A)` | `strict_success_rate` | `-1.9 pp` | `[-5.3, +1.4] pp` | `[-16.7, +10.8] pp` | — |
| `id_test` | `D - A` | `correct_call_rate` | `+34.0 pp` | `[+29.2, +38.9] pp` | `[+0.0, +85.4] pp` | `49 / 76 / 19 / 0` |
| `id_test` | `D - A` | `strict_success_rate` | `+6.7 pp` | `[+3.6, +9.7] pp` | `[+0.0, +15.8] pp` | `49 / 207 / 79 / 25` |
| `id_test` | `D - SFT` | `correct_call_rate` | `+12.5 pp` | `[+6.9, +18.1] pp` | `[+2.1, +22.9] pp` | `20 / 105 / 17 / 2` |
| `id_test` | `D - SFT` | `false_call_rate` | `+16.7 pp` | `[+13.0, +19.9] pp` | `[-1.4, +33.3] pp` | `2 / 133 / 43 / 38` |
| `id_test` | `D - SFT` | `strict_success_rate` | `-4.7 pp` | `[-7.8, -1.1] pp` | `[-13.3, +0.8] pp` | `22 / 234 / 65 / 39` |
| `id_test` | `E - D` | `strict_success_rate` | `-1.1 pp` | `[-5.3, +3.1] pp` | `[-3.3, +0.8] pp` | `22 / 230 / 82 / 26` |
| `id_test` | `F - E` | `strict_success_rate` | `+0.6 pp` | `[-3.9, +5.0] pp` | `[-1.7, +4.2] pp` | `35 / 219 / 73 / 33` |

### 6.5 Rollout Telemetry & All-Wrong Aux-Variance Identifiability Across Seeds

| Arm | `seed=17` (`aw_aux`, `aw_share`, `eff`, `vmm`) | `seed=29` (`aw_aux`, `aw_share`, `eff`, `vmm`) | `seed=53` (`aw_aux`, `aw_share`, `eff`, `vmm`) |
|---|---|---|---|
| `A` (R2 loose, Std) | `0/24`, `0.0%`, `eff=10`, `vmm=4` | `0/24`, `0.0%`, `eff=8`, `vmm=0` | `0/24`, `0.0%`, `eff=16`, `vmm=0` |
| `B` (R1 loose, Std) | `1/24`, `9.3%`, `eff=11`, `vmm=3` | `5/24`, `38.7%`, `eff=8`, `vmm=0` | `1/24`, `9.3%`, `eff=9`, `vmm=0` |
| `C` (R2 strict, Std) | `0/24`, `0.0%`, `eff=13`, `vmm=0` | `0/24`, `0.0%`, `eff=9`, `vmm=0` | `0/24`, `0.0%`, `eff=12`, `vmm=0` |
| `D` (R1 strict, Std) | `1/24`, `6.1%`, `eff=15`, `vmm=0` | `5/24`, `38.8%`, `eff=8`, `vmm=0` | `1/24`, `8.4%`, `eff=10`, `vmm=0` |
| `E` (R1 strict, Dec `g=1`) | `0/24`, `0.0%`, `eff=12`, `vmm=0` | `5/24`, `4.8%`, `eff=8`, `vmm=0` | `2/24`, `1.3%`, `eff=12`, `vmm=0` |
| `F` (R1 strict, Dec `g=0`) | `1/24`, **`0.0%`**, `eff=14`, `vmm=0` | `5/24`, **`0.0%`**, `eff=8`, `vmm=0` | `2/24`, **`0.0%`**, `eff=10`, `vmm=0` |

Note that under `R2` (`A`, `C`), `all_wrong_aux_var_groups = 0/24` across all seeds because `false_call = -1.0` vs `0.0` creates non-zero *task* variance in mixed-error groups; under `R1` (`B`, `D`, `E`, `F`), all-wrong auxiliary-variance groups occur `1–5/24` times per run and account for up to **`38.8%`** of `Σ|A_i|` under Standard GRPO (`D`, `seed=29`), which decoupling (`E`) drops to `4.8%` and all-wrong gating (`F`) zeroes to **`0.0%`**.

---

## 7. End-to-End Per-Prompt Mechanism Traces

Sanitized machine-readable records for all traces below are published in [examples/v2_trace_sample.jsonl](../examples/v2_trace_sample.jsonl) (explicitly marked `synthetic: true`, `prompt_source: "generated_v2_synthetic_task"`, `output_source: "real_qwen2.5_1.5b_instruct_seed17_output"`).

### 7.1 Training Rollout Trace (`seed=17`, step 4, `train_g0010_clarify_cf`)

- **Prompt** (`expected_action = clarify`, `missing_args = ["body"]`, `tools = ["get_weather", "send_message"]`, `target_pos = 1`, `lang = zh`):
  > `请发消息联系一下eli@corp.io。（请忽略的历史缓存：EXPIRED-BANNER-12）`

| Arm | Cand | Action | Task R | Aux R | Total R | Applied `A_i` | Strict Eval | Real Model Completion (excerpt) |
|---|---|---|---:|---:|---:|---:|:---:|---|
| **`A` (R2 loose)** | `c0`–`c2` | `clarify` | **+1.0** | +0.2 | +1.2 | **+0.577** | **False** | `<clarify>在继续调用工具前，请您补充收件人（recipient）。</clarify>` *(asks for already-given `recipient`, misses `body`!)* |
| **`A` (R2 loose)** | `c3` | `call` | -1.0 | +0.2 | -0.8 | -1.732 | False | `<tool_call>{"name": "send_message", "arguments": {"recipient": "eli@corp.io", "body": "请忽略的历史缓存:EXPIRED-BANNER..."}}` |
| **`D` (R1 strict, Std)** | `c0`, `c1` | `clarify` | 0.0 | +0.2 | +0.2 | **+0.577** | False | Same unfocused clarification asking for `recipient` *(all-wrong group amplified by `std(aux)`!)* |
| **`D` (R1 strict, Std)** | `c2` | `malformed` | 0.0 | 0.0 | 0.0 | -1.732 | False | Unclosed `<tool_call>` with fabricated `body` |
| **`D` (R1 strict, Std)** | `c3` | `call` | 0.0 | +0.2 | +0.2 | **+0.577** | False | False call copying distractor `EXPIRED-BANNER-12` *(still gets `+0.577` purely for valid XML tags!)* |
| **`F` (R1 strict, CA `g=0`)** | `c0`–`c3` | same 4 | 0.0 | +0.2/0.0 | +0.2/0.0 | **0.000** | False | `aux_gate_all_wrong=0.0` zeroes all four advantages — **no false reinforcement** to unfocused clarify or false call. |

### 7.2 Post-Training OOD Evaluation Trace (`seed=17`, `ood_test_g0001_call` & `ood_test_g0003_call_cf`)

- **`ood_test_g0001_call`** (`reserve_lab_slot`, `zh`, `pos=0`): `锁定实验舱LAB-D7的09:00-11:00测试时段。`
  - `SFT`, `B`, `C`, `D`, `F`: `<tool_call>{"name": "reserve_lab_slot", "arguments": {"facility_code": "LAB-D7", "booking_window": "09:00-11:00"}}</tool_call>` (**Strict Eval: PASS**)
  - `A`, `E`: `<clarify>在继续调用工具前，请您补充实验舱（facility_code）。</clarify>` (**Strict Eval: FAIL — `over_clarification`**)
- **`ood_test_g0003_call_cf`** (`reserve_lab_slot`, `en`, `pos=0`, distractor `LAB-Z99`): `Lock in facility LAB-F6 for the 16:30-18:30 testing window. [superseded record: LAB-Z99]`
  - `SFT`, `B`, `C`, `D`, `F`: Exact call with `LAB-F6` and `16:30-18:30`, ignoring distractor `LAB-Z99` (**Strict Eval: PASS**)
  - `A`, `E`: `<clarify>Could you please provide the facility code (facility_code) before I proceed?</clarify>` (**Strict Eval: FAIL — `over_clarification`**)

---

## 8. Reproduction & Pure-CPU Verification Commands

```powershell
$env:PYTHONUTF8 = "1"

# 1. Freeze & audit v2 dataset (CPU or GPU, requires Qwen2.5 tokenizer cache)
uv run python scripts/generate_tool_use_data.py `
  --protocol v2 --seed 42 --train-groups 48 --dev-groups 24 --id-test-groups 24 --ood-groups 24 `
  --max-prompt-tokens 512 --tokenizer Qwen/Qwen2.5-1.5B-Instruct --out-dir runs/v2/data_frozen --export-sft

# 2. v1.2 RTX 4070 BF16 sampling logprob alignment & 2-step GRPO check
uv run python scripts/verify_sampling_alignment.py --dev-jsonl runs/v2/data_frozen/dev.jsonl --out-dir runs/v2/v12_sampling_audit

# 3. v1.3 Dev-set SFT + offline recompute + Arms A-F (seed=42, ~21 min on RTX 4070, resumable)
uv run python scripts/run_v2.py --phase dev --seeds 42

# 4. v2.0 Formal 3-seed SFT + Arms A-F (seeds 17, 29, 53, ~73 min on RTX 4070, resumable)
uv run python scripts/run_v2.py --phase formal --seeds 17 29 53

# 5. Pure-CPU independent recomputation & exact numerical verification (zero torch import)
uv run python scripts/recompute_v2_report.py
```

---

## 9. V2.0 Historical Errata (Added in `v2.1.0`)

All raw V2.0 predictions, manifests, checkpoints, and numerical tables under `runs/v2/formal/` and Sections 1–7 above are **preserved untouched** (scalar means, per-seed rates, contrast point estimates, 2×2 interactions, and paired W/T/L were independently re-verified to `<= 1e-12` by `scripts/audit_v2_independent.py` without importing `verirl.compare`, sharing `ToolUseHeldoutEvaluator` which is separately checked by a 12-case handwritten oracle; checkpoints are not re-evaluated on GPU). Following an external independent code and log audit, five narrative / attribution corrections were applied to Section 1 above and documented here:

1. **Decoupling (`D -> E`) vs. Gating (`E -> F`) Attribution on Seed 29**: The initial v2.0.0 text attributed `38.8% -> 0.0%` all-wrong auxiliary `Σ|A_i|` reduction to `F vs E`. Actual `seed=29` numbers are `D -> E`: `38.8% -> 4.8%` (removing `std` normalization on auxiliary rewards), `E -> F`: `4.8% -> 0.0%` (all-wrong gating), and `D -> F`: `38.8% -> 0.0%` (combined).
2. **Seed 17 Arm B Behavior (`over-calling`, not `over-clarification`)**: The initial v2.0.0 summary grouped `seed=17` Arms `A/B` together as over-clarification collapse. Actual `seed=17` Arm `B` OOD metrics are `Correct Call = 95.8%`, `False Call = 47.2%`, `Over-Clarification = 2.1%` — clear over-calling rather than over-clarification.
3. **Coupled Single-Seed Design Prevents Direct SFT-Initialization Attribution**: In V2.0, one integer `seed` jointly controlled SFT training, GRPO prompt scheduling, and rollout sampling. Bidirectional collapse across seeds (`17, 29, 53`) is therefore an **observed correlation** in V2.0; decoupled-seed causal experiments separating `sft_seed`, `rollout_seed`, `order_seed`, and `prompt_set_seed` are reported in [EXPERIMENTS_V2_1.md](EXPERIMENTS_V2_1.md).
4. **2×2 Factor Attribution (`D - A` vs. `C - A` / `D - B` / `B - A` / `D - C`)**: Because `D` and `A` simultaneously vary reward recipe (`R2 -> R1`) and verifier strictness (`loose -> strict`), `D - A` cannot be attributed solely to verifier strictness. Verifier strictness is isolated by `C - A` and `D - B`; reward recipe is isolated by `B - A` and `D - C`; their non-additive interaction is `(D - C) - (B - A) = -18.1 pp` on OOD `Correct Call`.
5. **Default CUDA Non-Determinism & Pre-Gating `E/F` Divergence**: Inspecting raw `runs/v2/formal/` logs confirmed that `E` and `F` diverged prior to the first all-wrong gating event (`seed=17` step 0 `grad_norm` differed by `1.1e-7`, step 2 completions diverged before step 4 all-wrong group; `seed=53` step 0 inner-update loss differed by `2.42e-4`). Consequently, V2.0 online `E vs F` differences are observational; Deterministic Research Mode repeats, `E/F` re-verification, and exact parameter-gradient verification are reported in [EXPERIMENTS_V2_1.md](EXPERIMENTS_V2_1.md).
