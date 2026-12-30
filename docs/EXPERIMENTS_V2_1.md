# VeriRL v2.1.0 Scientific Rigor, Determinism, Causal Attribution & Gradient Audit Report

> **Status**: Completed and independently verified on pure CPU (`torch_imported=False`, `verirl.compare` NOT imported, `oracle=12/12`, V2.0 cross-check `<= 1e-12`, V2.1 causal 33/33 runs `max_rate_diff=0.0`).
> **Related**: [v2.1.0 Roadmap](ROADMAP_V2_1.md) · [v2.0 Historical Report & Errata](EXPERIMENTS_V2.md) · [v1.0 Historical Report](EXPERIMENTS.md) · [Project README](../README.md)

**Scope & Interpretation Boundary**: All experiments below run on the frozen V2.0 synthetic bilingual tri-state Tool-Use benchmark (`runs/v2/data_frozen/`, SHA-256 `acdc92bb960900b05af0ade1de3ba016dbc7bf16da54084ce0f08f7f4b7b4fcf`, read-only) with `Qwen/Qwen2.5-1.5B-Instruct` (`bfloat16`, LoRA `r=16, alpha=32`, single RTX 4070 12GB, 12 GRPO steps × 2 prompts × 4 candidates = 96 rollouts/arm). All V2.0 artifacts under `runs/v2/` are preserved untouched; all V2.1 artifacts live exclusively under `runs/v2_1/`.

---

## 1. Executive Summary — What V2.1 Proved vs. Refuted

Following an external independent audit of V2.0, `v2.1.0` ran **53 controlled RTX 4070 runs** (`20` process-isolated determinism runs + `33` decoupled-seed causal runs, total `182.7 min`, global peak VRAM `5,326.3 MiB`) plus exact-token parameter-gradient audits and a fully independent pure-CPU statistical audit. Four decisive findings emerged:

1. **CUDA Non-Determinism Caused Pre-Gating `E/F` Bifurcation — and Deterministic Research Mode Eliminates It Completely (`v2.1.1`)**:
   - In default PyTorch/CUDA mode (`allow_tf32_cudnn=True`, Flash/MemEfficient SDPA, no `CUBLAS_WORKSPACE_CONFIG`), **4/4 identical repeats (`A/A`, `E/E`) diverged at step 0 or step 1 (`grads_pre_clip`, `5.96e-8` grad-norm jitter)**, amplified by AdamW's first-step adaptive denominator into `L2 = 0.073–0.107` weight drift (`0/392` exact tensors) and up to **`12.50 pp` OOD Correct Call swings** (`seed17 E/E`: `68.8% vs 81.2%`).
   - Under **Deterministic Research Mode** (`CUBLAS_WORKSPACE_CONFIG=:4096:8` before CUDA init, `torch.use_deterministic_algorithms(True, warn_only=False)`, `math` SDPA, `allow_tf32=False`, isolated rollout/train RNGs), **4/4 identical repeats achieved 100.00% bit-exact reproducibility** (`L2 = 0.0`, `392/392` exact tensors, `120/120` identical OOD & ID predictions) at only `+15.7%` train-time and `+1.8%` VRAM overhead.
   - Re-running `E vs F` in Deterministic Research Mode across seeds `17, 29, 53` showed **exact bit-for-bit identity up to the first all-wrong auxiliary-variance step** (step 4 / 4 / 10, `stage=applied_advantages`), and revealed that the true causal OOD effect of all-wrong gating `E -> F` under this budget is tiny (`0.0 / 0.0 / -0.8 pp` strict success). V2.0's apparent `+50 pp` `F - E` jump on `seed=17` was an artifact of default CUDA non-determinism.
2. **Bidirectional Policy Collapse Is NOT Uniquely Determined by SFT Initialization (`v2.1.2`)**:
   - Decoupling `sft_seed`, `rollout_seed`, `prompt_set_seed`, and `order_seed` in a deterministic **3×3×2 factorial matrix** (`sft_seed ∈ {17, 29, 53}` × `rollout_seed ∈ {101, 202, 303}` × `arm ∈ {A, D}`) refuted V2.0's SFT-initialization narrative:
     - `sft_seed=29` (call-biased SFT: `call=87.5%, fc=38.9%`) **did not inevitably over-call**: under `rollout_seed=303`, both `A` (`76.7%` strict, `fc=9.7%`) and `D` (`75.8%` strict, `fc=11.1%`) beat SFT (`70.0%`) by `+5.8–6.7 pp`.
     - Conversely, `sft_seed=53` (balanced SFT: `75.8%` strict) **collapsed into over-calling (`fc=63.9%`, strict `59.2%`)** under `rollout_seed=202`.
     - Across all 9 cells of Arm A, **96.8% of OOD Strict Success variance (`SS`) came from `SFT × Rollout` interaction** (`0.5%` SFT main effect, `2.7%` Rollout main effect). For Arm D, variance split nearly evenly across SFT (`29.5%`), Rollout (`36.3%`), and Interaction (`34.2%`).
     - Permuting ONLY the **presentation order of the exact same 24 prompts** (`Exp 3a`, fixed SFT & `rollout_seed=101`) swung `sft17` Arm A/D by **`21.7–22.5 pp` OOD Strict Success** (`75.8% -> 53.3%`, `call: 77.1% -> 0.0%`) and swung `sft29` Arm D false calls from **`55.6% -> 15.3%`**.
   - Across all 9 decoupled deterministic cells, the mean `D - A` advantage shrank to **`+1.39 pp` OOD Strict Success** (`68.43% vs 67.04%`, positive in only `2/9` cells) and **`+4.40 pp` OOD Correct Call** (`76.39% vs 71.99%`), and SFT (`71.39%` mean) remained above both.
3. **Real Parameter-Gradient Audit Exposes AdamW Scale Invariance & Residual KL Pull (`v2.1.3`)**:
   - On exact recorded token IDs from `Qwen/Qwen2.5-1.5B-Instruct` (`all_wrong_aux_group`), Standard GRPO (`D`) policy gradient norm is strictly scale-invariant to `0.1×` auxiliary weight scaling (`1.1172 -> 1.1169`), while Decoupled `E` scales linearly `11.5×` (`1.178 -> 0.102`).
   - **Crucial optimizer finding**: At `pi == ref` (`kl_grad = 0`), even though `E` shrinks policy gradient norm `11.5×`, **AdamW's first-step adaptive normalization makes `E`'s actual parameter update `upd_l2 = 0.0847` reach `98.2%` of `D`'s `0.0862` (`upd_cos = 0.987`)!** Only hard all-wrong gating (`F`, `g=0`) eliminates the parameter update (`upd_l2 = 0.0000`) when `pi == ref`.
   - **Residual gradient source**: Mid-training (`pi != ref`), `F` zeroes `policy_grad_norm = 0.0000`, **yet KL regularization (`kl_coef = 0.04`) still produces `kl_grad_norm = 0.013637` and a non-zero AdamW pull-back update (`upd_l2 = 0.07964`)**.
4. **Independent Pure-CPU Audit & Hierarchical Bootstrap (`v2.1.4`)**:
   - `scripts/audit_v2_independent.py` (`torch=False`, zero imports from `verirl.compare`, 12/12 handwritten evaluator oracle passed) verified V2.0 (`max_scalar_mean_diff = 1.11e-16`, `0` count/WTL mismatches) and all 33 V2.1 causal runs (`max_rate_diff = 0.0`, all 9 `D - A` cells and all 6 ANOVA SS decompositions matched).
   - Accounting for between-seed variance via two-stage hierarchical bootstrap widens V2.0 OOD 95% CIs substantially: `D - A` Strict Success widens from scenario CI `[+2.8, +10.8] pp` to hierarchical CI **`[-1.1, +17.5] pp`** (crossing zero), whereas `D - SFT` False Call remains strictly positive (`[+4.2, +30.6] pp`).

---

## 2. v2.1.1 Training Non-Determinism Investigation & Repeatability (`runs/v2_1/determinism/`)

### 2.1 Process-Isolated Default vs. Deterministic Research Mode (`A/A` & `E/E`, Seeds 17 & 29)

Both modes ran in **separate child processes** (`default`: no `CUBLAS_WORKSPACE_CONFIG`, `allow_tf32_cudnn=True`, Flash/MemEfficient SDPA enabled; `det`: `CUBLAS_WORKSPACE_CONFIG=:4096:8` set before `import torch`, `torch.use_deterministic_algorithms(True, warn_only=False)`, `math` SDPA, `allow_tf32=False`), holding `separate_rollout_rng=True` fixed across both modes, starting from the exact V2.0 frozen SFT checkpoints (`runs/v2/formal/seed{17,29,53}/SFT/checkpoint`, read-only). Total suite wall time: `2,929.93 s` (`48.8 min`), `git_commit=0f53f7f`, `git_dirty=False`.

| Pair | Exact Traj | First Divergence `(step, stage)` | Token Match | Reward Match | Adv Match | Param `L2` Diff (`exact/392`) | OOD Pred Match | OOD Strict (`r1` vs `r2`) | OOD Call `\|Δ\|` | Train Time (s) | Peak VRAM (MiB) |
|---|:---:|---|---:|---:|---:|---|---:|---|---:|---|---|
| `seed17 A/A (default)` | False | `(0, inner_1.grads_pre_clip)` | 74.52% | 87.50% | 70.83% | `7.32e-2` (`0/392`) | 90.83% | `73.3% vs 70.0%` | `6.25 pp` | `85.8 / 77.3` | `5193.5 / 4958.4` |
| `seed17 A/A (det)` | **True** | **None** | **100.00%** | **100.00%** | **100.00%** | **`0.0` (`392/392`)** | **100.00%** | `55.0% vs 55.0%` | `0.00 pp` | `84.8 / 84.2` | `5160.2 / 5161.7` |
| `seed17 E/E (default)` | False | `(0, inner_0.grads_pre_clip)` | 95.64% | 98.96% | 95.83% | `9.41e-2` (`0/392`) | 85.00% | `70.8% vs 73.3%` | **`12.50 pp`** | `75.1 / 71.5` | `4962.4 / 4958.4` |
| `seed17 E/E (det)` | **True** | **None** | **100.00%** | **100.00%** | **100.00%** | **`0.0` (`392/392`)** | **100.00%** | `55.0% vs 55.0%` | `0.00 pp` | `87.8 / 88.7` | `5161.7 / 5161.7` |
| `seed29 A/A (default)` | False | `(1, inner_0.grads_pre_clip)` | 82.08% | 86.46% | 66.67% | `1.04e-1` (`0/392`) | 95.00% | `59.2% vs 59.2%` | `0.00 pp` | `72.9 / 73.2` | `4960.2 / 4960.2` |
| `seed29 A/A (det)` | **True** | **None** | **100.00%** | **100.00%** | **100.00%** | **`0.0` (`392/392`)** | **100.00%** | `59.2% vs 59.2%` | `0.00 pp` | `87.7 / 88.4` | `5007.4 / 5007.4` |
| `seed29 E/E (default)` | False | `(0, inner_1.grads_pre_clip)` | 99.33% | 100.00% | 100.00% | `1.07e-1` (`0/392`) | 97.50% | `59.2% vs 59.2%` | `0.00 pp` | `74.4 / 74.0` | `4960.2 / 4960.2` |
| `seed29 E/E (det)` | **True** | **None** | **100.00%** | **100.00%** | **100.00%** | **`0.0` (`392/392`)** | **100.00%** | `59.2% vs 59.2%` | `0.00 pp` | `87.6 / 86.8` | `5007.4 / 5007.4` |

**Root-Cause Chain**: Default CUDA backward kernels (Flash/MemEfficient SDPA `atomicAdd`, cuBLAS non-deterministic reductions, TF32 cuDNN) inject `~6e-8` gradient-norm jitter on `step 0–1`. AdamW's adaptive denominator `m / (sqrt(v) + eps)` amplifies near-zero gradient perturbations into `1e-4` weight differences across `inner_updates=2`, which then cross multinomial sampling CDF boundaries on later steps and cause irreversible trajectory bifurcation. Deterministic Research Mode achieved zero unsupported-op exceptions under strict `warn_only=False` on RTX 4070 (`torch 2.14.1+cu126`), at `+15.7%` training time (`75.5s -> 87.4s`) and `+1.8%` VRAM (`4,994 -> 5,084 MiB`).

### 2.2 Deterministic `E vs F` Gating Re-Verification (Seeds 17, 29, 53)

| Seed (`E` vs `F`, `det=True`) | First Divergence `(step, stage)` | All-Wrong Aux Steps (`E` / `F`) | Token Match | Param `L2` Diff | OOD Pred Match | OOD Strict (`E` vs `F`) | OOD Call (`E` vs `F`) | OOD False Call (`E` vs `F`) |
|---|---|---|---:|---:|---:|---|---|---|
| `seed17` | **`(4, applied_advantages)`** | `[4, 5, 11]` / `[4, 5, 11]` | 91.54% | `2.61e-2` | 97.50% | `55.0% vs 55.0%` | `0.0% vs 0.0%` | `0.0% vs 0.0%` |
| `seed29` | **`(4, applied_advantages)`** | `[4, 6, 7, 8, 10]` / `[4]` | 85.02% | `3.62e-2` | 96.67% | `59.2% vs 59.2%` | `97.9% vs 97.9%` | `66.7% vs 66.7%` |
| `seed53` | **`(10, applied_advantages)`** | `[10]` / `[10]` | 100.00% | `1.58e-4` | 99.17% | `74.2% vs 73.3%` | `81.2% vs 81.2%` | `23.6% vs 25.0%` |

Every single seed remained **100% bit-exact before the first all-wrong auxiliary-variance step** and diverged at the exact `applied_advantages` stage when gating activated (`g=1` vs `g=0`). Once CUDA noise is controlled, online gating (`E -> F`) produces minimal endpoint divergence (`0.0 / 0.0 / -0.8 pp` OOD Strict Success).

---

## 3. v2.1.2 Decoupled-Seed Causal Attribution (`runs/v2_1/causal/`)

All 33 runs (`3` decoupled deterministic SFT + `18` 3×3×2 factorial + `6` order-only + `6` prompt-set-only) executed under Deterministic Research Mode (`8,032.56 s` / `133.9 min`, peak VRAM `5,326.3 MiB`, `git_dirty=False`) with strictly separated `data_seed=42`, `sft_seed` (`lora_init_seed=sft_shuffle_seed=sft_seed`), `prompt_set_seed` (canonical prompt selection only), `order_seed` (slot permutation only), `rollout_seed`, and `optimizer_seed=777`.

### 3.1 Decoupled Deterministic SFT Baselines

| `sft_seed` | OOD Strict (`120`) | OOD Correct Call (`48`) | OOD False Call (`72`) | OOD Over-Clarify | OOD Group Success | OOD Pos-Swap Flip | ID Strict (`120`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `17` | 68.3% | 56.2% | 13.9% | 43.8% | 12.5% | 38.3% | 80.8% |
| `29` | 70.0% | 87.5% | 38.9% | 10.4% | 16.7% | 18.3% | 70.8% |
| `53` | 75.8% | 79.2% | 20.8% | 20.8% | 20.8% | 27.5% | 77.5% |
| **Mean** | **71.4%** | **74.3%** | **24.5%** | **25.0%** | **16.7%** | **28.0%** | **76.4%** |

### 3.2 Experiment 4 (3×3×2 `SFT × Rollout × {A, D}`, 18 Runs — Contains Exp 1 & Exp 2 Slices)

Fixed `prompt_set_seed=42, order_seed=0, optimizer_seed=777`:

| `sft` | `roll` | Arm | OOD Strict | OOD Call | OOD FC | OOD OC | OOD Group | OOD Swap Flip | OOD Call Att | ID Strict | Eff Grps | AW Aux Share | Rollout Call Att | Pass@G |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 17 | 101 | `A` | 72.5% | 60.4% | 11.1% | 39.6% | 25.0% | 16.7% | 30.8% | 79.2% | 15 | 0.0% | 41.7% | 100.0% |
| 17 | 101 | `D` | 63.3% | 27.1% | 4.2% | 72.9% | 4.2% | 10.8% | 13.3% | 79.2% | 16 | 0.0% | 39.6% | 100.0% |
| 17 | 202 | `A` | 76.7% | 95.8% | 30.6% | 4.2% | 29.2% | 17.5% | 56.7% | 80.0% | 17 | 0.0% | 45.8% | 91.7% |
| 17 | 202 | `D` | **80.8%** | 85.4% | 18.1% | 14.6% | **41.7%** | 12.5% | 45.0% | **82.5%** | 13 | 13.6% | 45.8% | 91.7% |
| 17 | 303 | `A` | 54.2% | 4.2% | 0.0% | 95.8% | 0.0% | 7.5% | 1.7% | 60.8% | 13 | 0.0% | 39.6% | 87.5% |
| 17 | 303 | `D` | 79.2% | 83.3% | 18.1% | 16.7% | **41.7%** | 20.8% | 44.2% | 80.0% | 13 | 7.0% | 49.0% | 87.5% |
| 29 | 101 | `A` | 63.3% | 95.8% | 55.6% | 2.1% | 4.2% | 12.5% | 72.5% | 64.2% | 12 | 0.0% | 56.2% | 83.3% |
| 29 | 101 | `D` | 63.3% | 95.8% | 55.6% | 2.1% | 4.2% | 12.5% | 72.5% | 62.5% | 13 | 0.0% | 56.2% | 83.3% |
| 29 | 202 | `A` | 59.2% | 97.9% | 65.3% | 0.0% | 0.0% | 1.7% | 79.2% | 58.3% | 9 | 0.0% | 51.0% | 62.5% |
| 29 | 202 | `D` | 59.2% | 97.9% | 65.3% | 0.0% | 0.0% | 1.7% | 79.2% | 58.3% | 8 | 26.5% | 66.7% | 70.8% |
| 29 | 303 | `A` | 76.7% | 66.7% | 9.7% | 33.3% | 29.2% | 14.2% | 32.5% | 76.7% | 13 | 0.0% | 44.8% | 100.0% |
| 29 | 303 | `D` | 75.8% | 70.8% | 11.1% | 29.2% | 37.5% | 13.3% | 35.0% | 75.8% | 16 | 0.0% | 44.8% | 100.0% |
| 53 | 101 | `A` | 66.7% | 33.3% | 2.8% | 66.7% | 16.7% | 17.5% | 15.0% | 73.3% | 16 | 0.0% | 33.3% | 95.8% |
| 53 | 101 | `D` | 65.0% | 31.2% | 2.8% | 68.8% | 12.5% | 19.2% | 14.2% | 70.8% | 16 | 0.0% | 33.3% | 95.8% |
| 53 | 202 | `A` | 60.0% | 100.0% | 63.9% | 0.0% | 0.0% | 1.7% | 78.3% | 60.0% | 9 | 0.0% | 59.4% | 66.7% |
| 53 | 202 | `D` | 59.2% | 97.9% | 63.9% | 0.0% | 0.0% | 2.5% | 78.3% | 60.8% | 5 | 43.7% | 65.6% | 66.7% |
| 53 | 303 | `A` | 74.2% | 93.8% | 33.3% | 6.2% | 20.8% | 12.5% | 57.5% | 71.7% | 13 | 0.0% | 55.2% | 87.5% |
| 53 | 303 | `D` | 70.0% | 97.9% | 45.8% | 2.1% | 8.3% | 10.0% | 66.7% | 69.2% | 12 | 14.2% | 59.4% | 87.5% |

*False Refusal Rate was `0.0%` across all 18 runs.*

### 3.3 ANOVA Variance Decomposition (`SS` Shares Across 9 Cells per Arm)

| Arm & Metric | 9-Cell Mean ± SD `[Min, Max]` | `SS_total` | SFT Main Share | Rollout Main Share | `SFT × Rollout` Interaction Share |
|---|---:|---:|---:|---:|---:|
| `A` — OOD Strict Success | `67.0% ± 8.4%` `[54.2%, 76.7%]` | `0.0557` | `0.5%` | `2.7%` | **`96.8%`** |
| `A` — OOD Correct Call | `72.0% ± 34.1%` `[4.2%, 100.0%]` | `0.9323` | `18.5%` | `33.6%` | **`47.9%`** |
| `A` — OOD False Call | `30.2% ± 26.1%` `[0.0%, 65.3%]` | `0.5466` | `24.9%` | **`45.7%`** | `29.5%` |
| `D` — OOD Strict Success | `68.4% ± 8.4%` `[59.2%, 80.8%]` | `0.0562` | `29.5%` | **`36.3%`** | `34.2%` |
| `D` — OOD Correct Call | `76.4% ± 28.3%` `[27.1%, 97.9%]` | `0.6398` | `12.4%` | **`46.2%`** | `41.5%` |
| `D` — OOD False Call | `31.6% ± 25.8%` `[2.8%, 65.3%]` | `0.5323` | `29.2%` | `26.2%` | **`44.6%`** |

**`D - A` Across 9 Cells**: OOD Strict Success mean `+1.39 pp` (`[-9.17, +25.00] pp`; `D > A` in `2/9`, tied in `2/9`, `D < A` in `5/9`); OOD Correct Call mean `+4.40 pp` (`[-33.34, +79.16] pp`); OOD False Call mean `+1.39 pp`.

### 3.4 Experiment 3a (Input Order ONLY) vs. Experiment 3b (Prompt Set ONLY)

Fixed `rollout_seed=101, optimizer_seed=777`:

| Sub-Experiment | Slice | Variant | OOD Strict | OOD Call | OOD FC | OOD OC | OOD Group | ID Strict | Eff Grps | Pass@G |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Exp 3a: Order Only** *(identical 24 prompts, `pset=42`)* | `sft17, A` | `ord=0 / 1 / 2` | `72.5 / 75.8 / 53.3%` | `60.4 / 77.1 / 0.0%` | `11.1 / 15.3 / 0.0%` | `39.6 / 22.9 / 100.0%` | `25.0 / 33.3 / 0.0%` | `79.2 / 80.8 / 57.5%` | `15 / 14 / 11` | `100 / 100 / 75%` |
| **Exp 3a: Order Only** | `sft17, D` | `ord=0 / 1 / 2` | `63.3 / 75.0 / 53.3%` | `27.1 / 75.0 / 0.0%` | `4.2 / 19.4 / 0.0%` | `72.9 / 25.0 / 100.0%` | `4.2 / 37.5 / 0.0%` | `79.2 / 80.0 / 57.5%` | `16 / 17 / 11` | `100 / 100 / 75%` |
| **Exp 3a: Order Only** | `sft29, D` | `ord=0 / 1 / 2` | `63.3 / 66.7 / 72.5%` | `95.8 / 87.5 / 62.5%` | `55.6 / 40.3 / 15.3%` | `2.1 / 10.4 / 37.5%` | `4.2 / 4.2 / 12.5%` | `62.5 / 66.7 / 75.8%` | `13 / 12 / 14` | `83 / 88 / 96%` |
| **Exp 3b: Prompt Set Only** *(fixed `ord=0`)* | `sft17, A` | `pset=42 / 100 / 200` | `72.5 / 53.3 / 55.8%` | `60.4 / 0.0 / 0.0%` | `11.1 / 0.0 / 0.0%` | `39.6 / 100.0 / 100.0%` | `25.0 / 0.0 / 0.0%` | `79.2 / 59.2 / 57.5%` | `15 / 3 / 5` | `100 / 62 / 75%` |
| **Exp 3b: Prompt Set Only** | `sft17, D` | `pset=42 / 100 / 200` | `63.3 / 53.3 / 55.8%` | `27.1 / 0.0 / 0.0%` | `4.2 / 0.0 / 0.0%` | `72.9 / 100.0 / 100.0%` | `4.2 / 0.0 / 0.0%` | `79.2 / 59.2 / 57.5%` | `16 / 4 / 5` | `100 / 62 / 75%` |
| **Exp 3b: Prompt Set Only** | `sft29, D` | `pset=42 / 100 / 200` | `63.3 / 64.2 / 63.3%` | `95.8 / 97.9 / 29.2%` | `55.6 / 55.6 / 4.2%` | `2.1 / 2.1 / 70.8%` | `4.2 / 0.0 / 8.3%` | `62.5 / 66.7 / 66.7%` | `13 / 12 / 13` | `83 / 79 / 88%` |

---

## 4. v2.1.3 Fixed-Rollout Mechanism & Real Parameter-Gradient Verification (`runs/v2_1/gradient_audit/`)

### 4.1 Real `Qwen/Qwen2.5-1.5B-Instruct` Single-Step Exact-Token Gradient Audit

Using exact recorded token IDs (`token_replay_mode = exact_trajectory_token_ids` from `runs/v2_1/determinism/seed29_F_det_r1/trajectory_audit.json`, zero retokenization) and 100% verified LoRA adapter key coverage (`392/392` tensors, FP64 cosine similarity):

| Scenario & Real Rollout Group | Arm | `Σ\|A_i\|` | Policy Grad Norm | KL Grad Norm | Total Grad (Pre / Post Clip) | AdamW Update `L2` | Cos vs `D` (Pol / Tot / Upd) |
|---|---|---:|---:|---:|---|---:|---|
| **`pi == ref` (SFT init)** — All-Wrong Aux (`aux=[0.2, 0, 0.2, 0.2]`) | `D` | `3.4641` | `1.178425` | `0.000000` | `1.1784 / 0.9986` | `0.086217` | `1.0 / 1.0 / 1.0` |
| **`pi == ref`** — All-Wrong Aux | `E` | `0.3000` | `0.102001` | `0.000000` | `0.1020 / 0.1020` | **`0.084705`** | `0.9998 / 0.9998 / 0.9874` |
| **`pi == ref`** — All-Wrong Aux | `F` | `0.0000` | **`0.000000`** | `0.000000` | `0.0000 / 0.0000` | **`0.000000`** | `None` (exact zero) |
| **`pi != ref` (Mid-RL)** — All-Wrong Aux (`aux=[0.2, 0, 0.2, 0.2]`) | `D` | `3.4641` | `1.117233` | `0.013637` | `1.1290 / 0.9985` | `0.086222` | `1.0 / 1.0 / 1.0` |
| **`pi != ref`** — All-Wrong Aux | `E` | `0.3000` | `0.097241` | `0.013637` | `0.1063 / 0.1063` | `0.084800` | `0.9999 / 0.9958 / 0.9345` |
| **`pi != ref`** — All-Wrong Aux | `F` | `0.0000` | **`0.000000`** | **`0.013637`** | `0.0136 / 0.0136` | **`0.079640`** | `None / 0.6427 / 0.4125` |
| **`pi != ref`** — All-Wrong Aux **0.1× Weight** (`aux=[0.02, 0, 0.02, 0.02]`) | `D` | `3.4641` | **`1.116878`** | `0.013637` | `1.1293 / 0.9985` | `0.086222` | `1.0 / 1.0 / 1.0` |
| **`pi != ref`** — All-Wrong Aux **0.1× Weight** | `E` | `0.0300` | **`0.009694`** | `0.013637` | `0.0212 / 0.0212` | `0.081217` | `0.9999 / 0.8714 / 0.6453` |
| **`pi != ref`** — All-Wrong Aux **0.1× Weight** | `F` | `0.0000` | **`0.000000`** | `0.013637` | `0.0136 / 0.0136` | `0.079640` | `None / 0.6424 / 0.4122` |
| **`pi != ref`** — Real Partial Contrast (`task=[0,1,0,1], aux=const`) | `D/E/F` | `4.0000` | `4.441020` | `0.067071` | `4.3598 / 0.9985` | `0.086202` | `1.0000 / 1.0000 / 0.9959+` |

### 4.2 Small-Model 8-Regime Mathematical Verification (`kl=0.0` & `kl=0.04`)

All 8 regimes (`1_all_correct`, `2_all_wrong_same_aux`, `3_all_wrong_diff_aux`, `4_partial_correct`, `5_all_wrong_diff_task`, `6_very_low_success`, `7a/7b_aux_weight_sweep`, `8a/8b_group_size_sweep`) passed all 4 invariants (`standard_grpo_scale_invariant_policy_grad=True`, `decoupled_E_scales_linearly_with_aux_weight=True`, `gated_F_zeroes_all_wrong_policy_grad=True`, `gated_F_still_receives_kl_grad_when_pi_ne_ref=True`).

**Exact Boundary of What Gating Eliminates vs. Leaves Intact**:
- **Eliminates**: 100% of auxiliary-reward **policy gradients** in all-wrong groups (`policy_grad_norm = 0.0`). Crucially, decoupling alone (`E`) only shrinks the policy gradient linearly (`11.5×`), which AdamW's adaptive step size largely neutralizes on cold momentum (`upd_l2 = 0.0847` vs `0.0862`); hard gating (`F`) is required to break AdamW's scale invariance.
- **Does NOT eliminate**: (1) **KL regularization gradients** (`kl_coef * dKL/dθ`) whenever `pi != ref` — which still drive a non-trivial AdamW pull-back update (`upd_l2 = 0.07964`) unless the group is filtered out of backward entirely (`zero_var_filter="task"`); (2) **Task-reward gradients** when all completions fail `<0.5` yet differ in task reward (Regime 5, `R2: -1 vs 0`, `pol_g = 0.717`); (3) **Accumulated AdamW momentum** from prior steps.

---

## 5. v2.1.4 Independent Statistical Audit & Hierarchical Bootstrap (`runs/v2_1/audit/`)

`scripts/audit_v2_independent.py` runs on pure CPU (`torch_imported=False`), imports ZERO functions from `verirl.compare`, verifies `ToolUseHeldoutEvaluator` against a 12-case handwritten oracle (`12/12 passed`), and independently recomputed:
- **V2.0 Formal (21 runs, 9 contrasts including `A - SFT`, 2×2 interactions, W/T/L)**: `max_scalar_mean_diff = 1.11e-16`, `max_per_seed_rate_diff = 0.0`, `max_contrast_point_diff = 0.0`, `max_interaction_point_diff = 0.0`, `max_scenario_ci_mc_diff = 0.0069`, `0` count/WTL mismatches (`exact_agreement = True`).
- **V2.1 Causal (all 33 unique runs, 9 `D - A` cells, 6 ANOVA SS decompositions)**: `33/33` verified, `max_rate_diff = 0.0`, `0` mismatches (`exact_agreement = True`).

### V2.0 OOD Scenario-Only vs. Two-Stage Hierarchical Bootstrap 95% CIs (`K = 3` seeds)

*Statistical Caveat*: Repeated predictions across `K=3` seeds evaluate the same fixed 24-scenario test split (non-independent), and seed resampling draws from `3^3 = 27` ordered tuples (`10` unordered multisets). Interpret hierarchical CIs alongside raw per-seed outcomes.

| OOD Contrast | Metric | Point Est | Between-Seed SD | Scenario-Only 95% CI | Hierarchical 95% CI (`seed × scenario`) |
|---|---|---:|---:|---:|---:|
| `D - A` | `correct_call_rate` | `+37.5 pp` | `42.3 pp` | `[+31.2, +43.8] pp` | `[+0.0, +79.2] pp` |
| `D - A` | `strict_success_rate` | `+6.7 pp` | `9.5 pp` | `[+2.8, +10.8] pp` | **`[-1.1, +17.5] pp`** *(crosses 0)* |
| `C - A` | `strict_success_rate` | `+7.8 pp` | `10.7 pp` | `[+3.6, +12.2] pp` | **`[-1.1, +20.0] pp`** *(crosses 0)* |
| `D - B` | `strict_success_rate` | `+5.8 pp` | `7.4 pp` | `[+2.5, +9.2] pp` | `[+0.0, +15.0] pp` |
| `D - SFT` | `false_call_rate` | `+17.6 pp` | `12.9 pp` | `[+13.4, +21.8] pp` | **`[+4.2, +30.6] pp`** *(strictly > 0)* |
| `D - SFT` | `strict_success_rate` | `-1.7 pp` | `10.2 pp` | `[-5.3, +1.7] pp` | `[-12.5, +8.9] pp` |
| `F - E` | `correct_call_rate` | `+25.7 pp` | `25.0 pp` | `[+19.4, +33.3] pp` | `[+0.0, +52.1] pp` *(V2.0 default mode; `0.0 pp` in v2.1.1 det)* |

---

## 6. GPU Resource Summary & Reproduction Commands

| Suite | Runs | Wall Time | GPU Train / Eval (s) | Peak VRAM | OOM |
|---|---:|---:|---:|---:|---:|
| v2.1.1 Determinism (process-isolated `default` + `det`) | 20 | `2,929.9 s` (`48.8 min`) | `1,661.0 / 1,496.3` | `5,193.5 MiB` | 0 |
| v2.1.3 Real Qwen2.5-1.5B Exact-Token Gradient Audit | 2 scenarios × 3 groups | `104.0 s` (`1.7 min`) | — | `< 5,200 MiB` | 0 |
| v2.1.2 Decoupled Causal (`3 SFT + 18 Cross + 6 Order + 6 Set`) | 33 | `8,032.6 s` (`133.9 min`) | `2,653.1 / 5,246.9` | `5,326.3 MiB` | 0 |
| **Total v2.1.0 GPU Campaign** | **53 training + grad audit** | **`11,066.5 s` (`184.4 min`)** | **`4,314.1 / 6,743.2`** | **`5,326.3 MiB`** (`43.4%` of 12 GB) | **0** |

```powershell
$env:PYTHONUTF8 = "1"
uv run python scripts/run_v2_1.py --suite determinism
uv run python scripts/verify_advantage_gradients.py --mode both
uv run python scripts/run_v2_1.py --suite causal
uv run python scripts/audit_v2_independent.py
```

---

## 7. V2.1 Errata & Interpretation Clarifications (Added in V3 Pre-Stage)

All V2.1 historical data, runs (`runs/v2_1/`), and metrics above remain completely unchanged. During V3 Pre-Stage re-verification (`runs/v3/prestage/v2_1_baseline_recheck.json`), three wording and attribution precisions were verified and recorded here:

1. **Section 3.4 (`Exp 3a: Order Only`) Measures Joint Schedule Sensitivity, Not Pure Batch Order**:
   - In `scripts/run_v2_1.py`, `order_seed` shuffled the 24 selected prompts *before* chunking them into 12 two-prompt steps. Re-verifying the raw `sft17 / roll101 / pset42` trajectories across `order_seed ∈ {0, 1, 2}` confirms all three runs share the exact same 24 prompts, yet pairwise overlap of unordered two-prompt batches is only **`2/12` (`0 vs 1`), `0/12` (`0 vs 2`), and `1/12` (`1 vs 2`)**.
   - Therefore, the `21.7–22.5 pp` OOD Strict Success swing in `Exp 3a` reflects **joint schedule sensitivity** (prompt pairing + slot placement + step presentation order), rather than pure step order with fixed prompt pairs. V3.1 decouples prompt set, pairing, batch order, and slot position into separate seeds.
2. **Section 4.1 (`0.1×` Aux Weight Scaling) — Distinguishing `E` Self-Scaling vs. `D/E` Contrast**:
   - Under `0.1×` auxiliary weight scaling (`aux = [0.2, 0, 0.2, 0.2] -> [0.02, 0, 0.02, 0.02]`), Standard GRPO (`D`) policy gradient norm is invariant (`1.1172 -> 1.1169`), while Decoupled `E` scales linearly `10.0×` against itself (`0.09724 -> 0.00969`, ratio `10.03×`). The `11.5×` factor quoted in Executive Summary item 3 (`1.178 -> 0.102`, ratio `11.55×`, and `1.117 -> 0.097`, ratio `11.49×`) is the **`D` vs. `E` contrast at `1.0×` aux weight** caused by removing `std(R)` division (`sqrt(3)/0.15 ≈ 11.55×`), not the `0.1×` weight sweep.
3. **Section 2.1 Determinism Root-Cause Attribution Boundary**:
   - `v2.1.1` verified that enabling the **combined Deterministic Research Mode bundle** (`CUBLAS_WORKSPACE_CONFIG=:4096:8` prior to CUDA init + `torch.use_deterministic_algorithms(True, warn_only=False)` + `math` SDPA + `allow_tf32=False` + `cudnn.deterministic=True`) yields `4/4` bit-exact repeats (`392/392` tensors, `L2=0.0`) on this RTX 4070 / `torch 2.14.1+cu126` stack. Because individual kernels were not ablated one-by-one, the non-determinism is attributed to the default CUDA execution bundle rather than proven to originate from a single isolated kernel.
