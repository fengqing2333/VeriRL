# VeriRL V4 Research Report: Tool Availability vs. Missing Required Arguments Under Schema-Identical Hard Negatives

> **Version**: `v4.0.0` (`feat/v4`) · **Locked Training/Audit Commit**: `682f5f3560e1c03954578482242db1c246db8eae` · **Hardware**: Single NVIDIA GeForce RTX 4070 (12 GB) · **Primary Model**: `Qwen/Qwen2.5-1.5B-Instruct` (BF16 + LoRA `r=16, alpha=32, dropout=0.0`, Deterministic Research Mode)
>
> **Pre-Registered Protocol**: [docs/V4_PROTOCOL.md](V4_PROTOCOL.md) (SHA-256 `fff761dd0fb041e2e59700216a3bff152e6cbdfd5ed1bad6b072e76b24b17c0f`) · **Historical Records Preserved Untouched**: [v3.0 Report](EXPERIMENTS_V3.md) · [v2.1 Report](EXPERIMENTS_V2_1.md) · [v2.0 Report](EXPERIMENTS_V2.md) · [v1.0 Report](EXPERIMENTS.md)

---

## Executive Summary & Pre-Registered Verdict

**Core Research Question**: When candidate tools share **100% identical parameter schemas** (identical required/optional names, types, domains, and order) and differ **only in tool purpose semantics**, can post-training teach a model to distinguish **"no suitable tool is available (`<refuse>`)"** from **"a suitable tool is available but missing a required argument (`<clarify>`)"**, without sacrificing exact tool calling (`<tool_call>`) or external single-tool generalization?

Across **four stages** (`V4.0 → V4.1 → V4.2 → V4.3`) using deterministic RTX 4070 training (`14.465` cumulative GPU hours across `62` logged entries in `.local/v4/JOBS.jsonl`), two independent `Codex High` pre-training/pre-unseal audits (`ctx_f9363b5d0014`, `ctx_34570e5428ea`), and a pure-CPU zero-`torch` independent auditor (`scripts/audit_v4_independent.py`: **`16/16` formal runs, `exact_agreement=true`, `max_rate_diff=2.22e-16`**):

1. **Primary Confirmatory Endpoint (`B2_hard_neg − B1_easy_neg`, `K=5` independent cold-start seeds, 6 unseen tool families, 120 scenarios / 720 items per seed) — `supported`**:
   - Replacing the 480 unavailable training items 1-for-1 with schema-identical reciprocal hard negatives (exact matched budget: `960` items/epoch, `32,188` supervised tokens/epoch, `3` epochs = `360` optimizer steps) raised **4-cell all-pass rate** from `50.83%` (`SD=4.24%`) to **`72.08%`** (`SD=11.44%`): **`+21.25 pp`** (hierarchical 95% CI **`[+12.50, +29.58]` pp**, scenario-only `[+16.17, +26.42]` pp, **5/5 paired seed wins**, range `[+13.33, +31.67]` pp).
   - **Hard 4-cell all-pass** jumped from `19.33%` to **`71.83%`** (**`+52.50 pp`**, hierarchical 95% CI **`[+43.50, +61.17]` pp**, 5/5 wins).
   - **Hard-negative false call rate** collapsed from `28.58%` (`387` listed / `6` unlisted across 5 seeds; `98.5%` in-list wrong-purpose!) to **`0.33%`** (`4` listed / `0` unlisted): **`−28.25 pp`** (hierarchical 95% CI **`[−42.75, −13.92]` pp**, 5/5 reductions).
2. **Equal-False-Call Threshold Diagnostic (Proves Real Semantic Separation, NOT Threshold Shift)**:
   - On action-prefix log-odds (`avail` vs `hard_unavail`), `B2_hard_neg` achieved mean **AUROC `0.9998`** vs `B1_easy_neg` **`0.9467`** (**`+0.0531`**, `5/5` seeds `> +0.02`).
   - At oracle `hard_fc ≤ 2%`, `B2` retained **`100.00%`** `avail_complete` recall vs `B1` **`39.50%`** (**`+60.50 pp`**, `5/5` seeds `> +44 pp`); at `hard_fc ≤ 0%`, **`95.50%`** vs **`13.83%`** (**`+81.67 pp`**). Pre-registered classification: **`consistent_with_semantic_separation`**.
3. **Important Precision–Recall Tradeoff & Guardrail Failure (Honest Mixed Verdict)**:
   - **`avail_missing` (Cell 2)** dropped from `88.50%` (`B1`) to **`78.00%`** (`B2`): **`−10.50 pp`** (hierarchical 95% CI **`[−20.33, −1.50]` pp**, `1/5` wins). It **failed** the pre-registered `≥ −2 pp` engineering guardrail (`engineering_all_four_targets_met = false`, `precision_recall_tradeoff_detected = true`).
   - **`avail_complete` (Cell 1)** stayed flat (`91.50%` vs `91.83%`, `−0.33 pp`, hierarchical 95% CI `[−6.83, +6.83]` pp).
4. **Exploratory `B2_mix_neg` (50/50 Easy + Hard, Exact Matched Budget, `K=5`)**:
   - Reached **`72.67%`** 4-cell all-pass (`+21.83 pp` vs `B1`, 5/5 wins; `−0.58 pp` vs `B2`, CI `[−12.17, +10.33]`, inconclusive), `avail_complete=93.00%`, `hard_fc=0.67%`, and `0` malformed outputs across all `3,600` items — yet still incurred the same `avail_missing` drop (`78.67%`, `−9.83 pp` vs `B1`, CI `[−17.33, −3.00]`, **`violated`**).
5. **CRITICAL Negative Out-of-Distribution Finding on Unseen Deduplicated BFCL v3** (`150 simple + 139 irrelevance`, zero V3 overlap; descriptive VeriRL XML-adapter transfer only — **NOT** an official BFCL leaderboard score):
   - Cold-start synthetic 4-cell SFT **severely degraded external single-tool calling (`simple`)** relative to V3 continued SFT (`B0`, `K=1` ref: **`63.33%`**): `B1_easy_neg` dropped to **`29.47%`**, `B2_mix_neg` to **`22.27%`**, and `B2_hard_neg` to **`11.60%`**.
   - Simultaneously, `irrelevance` false calls fell from `4.32%` (`B0`, `6/139`, all listed) to `0.43%` (`B1`), `0.43%` (`B2_mix`), and **`0.29%`** (`B2`, `2/695`), with explicit `<refuse>` rising `53.96% → 68.06% → 74.96% → 77.70%`.
   - **Scientific Takeaway**: Schema-identical hard-negative SFT solves *in-family-style semantic tool discrimination* (`AUROC = 0.9998`, `hard_fc = 0.33%`), **but** cold-start training solely on 240 narrow synthetic 4-cell scenarios induces severe **OOD conservatism / distribution shift** on standard single-tool BFCL prompts and a **`−10.5 pp` Cell 2 clarification drop** (driven mainly by `listed_wrong_tool_false_call` and `false_refusal` when choosing among identical-schema pairs).

---

## 1. Visual Summary

### A. 4-Cell Accuracy & Per-Family Generalization (`K=5`, 6 Unseen Families)
![4-cell accuracy breakdown and per-family generalization](figures/v4_four_cell_breakdown_and_families.png)

### B. Call Accuracy vs. Hard-Negative False Call & Cross-Seed Stability
![Tradeoff and cross-seed stability](figures/v4_tradeoff_and_cross_seed.png)

### C. Unseen Deduplicated BFCL v3 Transfer (Descriptive XML-Adapter Only)
![Unseen BFCL v3 transfer](figures/v4_bfcl_unseen_transfer.png)

---

## 2. Headline Results Table (Sealed V4 Test, `tool_use_v4.2`, Pure-CPU Verified)

All formal values are verified by `scripts/audit_v4_independent.py` (`torch_imported=false`, `max_rate_diff=2.22e-16`). `B0` is a single frozen historical reference (`K=1`). `B1`, `B2`, and `B2_mix` are paired across `5` independent cold-start seeds (`101, 202, 303, 404, 505`; `120` scenarios / `720` items per seed = `3,600` items per arm).

| Arm | `K` | 4-Cell All-Pass (SD) | Hard 4-Cell | Easy 4-Cell | Overall Strict | Cell 1 `avail_c` | Cell 2 `avail_m` | Cell 3 `unavail_c` | Cell 4 `unavail_m` | `hard_neg_fc` (List/Unlist) | AUROC | Oracle Rec@`fc≤2%` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0` V3 Cont. SFT *(ref)* | 1 | 1.25% | 0.00% | 2.50% | 36.53% | 62.50% | 16.67% | 33.75% | 36.25% | 57.08% (56.25/0.83) | 0.8909 | 35.00% |
| `B1_easy_neg` *(ctrl)* | 5 | 50.83% (4.24%) | 19.33% | 82.33% | 74.44% | 91.83% | 88.50% | 63.42% | 69.75% | 28.58% (28.08/0.50) | 0.9467 | 39.50% |
| **`B2_hard_neg`** *(treat)* | 5 | **72.08% (11.44%)** | **71.83%** | 72.33% | **94.75%** | 91.50% | 78.00% | **99.75%** | **99.75%** | **0.33% (0.33/0.00)** | **0.9998** | **100.00%** |
| `B2_mix_neg` *(expl)* | 5 | 72.67% (10.43%) | 71.83% | 73.50% | 94.72% | **93.00%** | 78.67% | 99.25% | 99.08% | 0.67% (0.67/0.00) | **0.9998** | 99.83% |

### Per-Seed 4-Cell All-Pass & Paired Differences (`B2_hard_neg − B1_easy_neg`)

| Seed | `B1_easy_neg` 4-Cell | `B2_hard_neg` 4-Cell | `B2_mix_neg` 4-Cell | `B2 − B1` (pp) | `B2 − B1` `hard_fc` (pp) | `B2 − B1` `avail_m` (pp) |
|---:|---:|---:|---:|---:|---:|---:|
| `101` | 57.50% | **89.17%** | 85.83% | **+31.67** | −15.83 | +1.67 |
| `202` | 49.58% | **75.00%** | 66.67% | **+25.42** | −27.50 | −2.50 |
| `303` | 45.83% | 60.00% | **80.42%** | **+14.17** | −42.50 | −23.33 |
| `404` | 51.25% | **72.92%** | 60.00% | **+21.67** | −5.83 | −8.33 |
| `505` | 50.00% | 63.33% | **70.42%** | **+13.33** | −49.58 | −20.00 |

*Small-K Note*: Hierarchical 95% CIs resample `K=5` independent SFT seeds and `120` scenarios within the `6` fixed unseen families (`B=4000`, `seed=202604`). Because `K=5` seed support is coarse, intervals are approximate marginal intervals conditional on the 6 families; all 5 per-seed diffs, SD, and extrema are reported above.

---

## 3. Pre-Registered Contrasts & Guardrail Verdicts

| Contrast (`B − A`) | Role | Metric | Point Diff | Scenario-Only 95% CI | Hierarchical 95% CI (`K=5`) | W/T/L | Verdict |
|---|---|---|---:|---:|---:|---:|---|
| **`B2_hard − B1_easy`** | Confirmatory | `four_cell` | **+21.25 pp** | `[+16.17, +26.42]` | **`[+12.50, +29.58]`** | 5/0/0 | **`supported`** *(eng `≥+5pp`: met)* |
| **`B2_hard − B1_easy`** | Confirmatory | `hard_four_cell` | **+52.50 pp** | `[+45.50, +59.50]` | **`[+43.50, +61.17]`** | 5/0/0 | **`supported`** |
| **`B2_hard − B1_easy`** | Confirmatory | `hard_neg_fc` | **−28.25 pp** | `[−31.08, −25.42]` | **`[−42.75, −13.92]`** | 0/0/5 | **`supported`** *(eng `≤−3pp`: met)* |
| **`B2_hard − B1_easy`** | Guardrail | `avail_complete` | −0.33 pp | `[−3.50, +2.83]` | `[−6.83, +6.83]` | 2/0/3 | `inconclusive` *(eng `≥−2pp`: met)* |
| **`B2_hard − B1_easy`** | Guardrail | `avail_missing` | **−10.50 pp** | `[−14.33, −6.67]` | `[−20.33, −1.50]` | 1/0/4 | `inconclusive` *(eng `≥−2pp`: **MISS**)* |
| `B2_mix − B1_easy` | Exploratory | `four_cell` | +21.83 pp | `[+16.50, +27.17]` | `[+11.83, +31.17]` | 5/0/0 | `supported` |
| `B2_mix − B1_easy` | Exploratory | `hard_neg_fc` | −27.92 pp | `[−30.75, −25.08]` | `[−41.92, −14.33]` | 0/0/5 | `supported` |
| `B2_mix − B1_easy` | Exploratory | `avail_missing` | −9.83 pp | `[−14.00, −6.00]` | `[−17.33, −3.00]` | 0/0/5 | **`violated`** |
| `B2_hard − B2_mix` | Exploratory | `four_cell` | −0.58 pp | `[−3.67, +2.33]` | `[−12.17, +10.33]` | 3/0/2 | `inconclusive` |

---

## 4. Granular 16-Category Error Analysis (Totals Across 5 Seeds, `3,600` Items/Arm)

| Error Category | `B0` *(1 seed, 720)* | `B1_easy_neg` *(5 seeds)* | `B2_hard_neg` *(5 seeds)* | `B2_mix_neg` *(5 seeds)* |
|---|---:|---:|---:|---:|
| `listed_wrong_tool_false_call` | 232 | **387** | **113** | **119** |
| `unlisted_tool_false_call` | 5 | 6 | **0** | **0** |
| `clarify_on_unavailable_missing` (Cell 4) | 25 | **340** | **2** | 10 |
| `clarify_on_unavailable` (Cell 3) | 8 | **118** | **0** | 2 |
| `over_clarification` (Cell 1) | 3 | 46 | 34 | 32 |
| `false_refusal` (Cell 1+2) | 5 | 4 | **21** | 7 |
| `wrong_clarify_param` | 0 | 12 | 9 | 10 |
| `wrong_arg_value` | 1 | 2 | 6 | 5 |
| `hallucinated_optional_arg` | 39 | 1 | 0 | 2 |
| `hallucinated_arg` | 0 | 0 | 0 | 1 |
| `unfocused_clarification` | 1 | 3 | 3 | 2 |
| `malformed_output` | 5 | 1 | 1 | **0** |
| `missing_required_arg` / `wrong_arg_type` / `copied_distractor` / `invalid_format` | 0 | 0 | 0 | 0 |

Notice the dramatic mechanism shift:
- `B1_easy_neg` fails primarily on **unavailable hard negatives** (`387` listed wrong-tool calls + `340` Cell-4 clarify-on-unavailable + `118` Cell-3 clarify-on-unavailable = `845` errors!).
- `B2_hard_neg` **nearly eradicates** unavailable-tool errors (`0` unlisted calls, `0` Cell-3 clarify, `2` Cell-4 clarify), leaving **`listed_wrong_tool_false_call` on Cell 2 (`113` total across 5 seeds)** and minor `over_clarification` (`34`) / `false_refusal` (`21`) as the remaining bottleneck.

---

## 5. External Unseen Deduplicated BFCL v3 Transfer

Zero ID overlap with V3's BFCL subset (`150 simple` + `139 irrelevance`, `bfcl_manifest_sha256 = 2c277571ebf825d99d0ff73a67a9d21d9051d901fcb3dc98f8761d163e4142a9`). **Descriptive transfer under VeriRL's fixed XML adapter only — NOT an official BFCL leaderboard score.**

| Arm | Runs | `simple` Exact Call (%/150) | `simple` Parse Fail | `irrelevance` Explicit `<refuse>` (%/139) | `irrelevance` `<clarify>` | `irrelevance` False Call (Listed/Unlisted) |
|---|---:|---:|---:|---:|---:|---:|
| `B0` V3 Cont. SFT *(ref)* | 1 | **63.33%** (95/150) | 3.33% | 53.96% | 41.73% | 4.32% (6/0) |
| `B1_easy_neg` | 5 | 29.47% (221/750) | 9.87% | 68.06% | 30.50% | 0.43% (3/0) |
| `B2_hard_neg` | 5 | **11.60%** (87/750) | 4.53% | **77.70%** | 20.72% | **0.29%** (2/0) |
| `B2_mix_neg` | 5 | 22.27% (167/750) | 8.13% | 74.96% | 23.31% | 0.43% (3/0) |

---

## 6. Key Engineering & Methodology Findings (V4.0–V4.3)

- **V4.0 Zero-Training Diagnosis (`rep=1.0`)**: Three frozen V3 checkpoints got `0.0%` 4-cell all-pass on 24 clean schema-identical scenarios (`hard_fc = 66.7% / 75.0% / 81.2%`; `95%–100%` listed wrong-purpose tool, so unlisted-tool interception only caught `0%–5.6%`). On single-tool pools matching BFCL, `hard_fc` rose to `72.9% / 91.7% / 93.8%`.
- **V4.1 Pre-Training Audit (`ctx_f9363b5d0014`)**: Caught a critical purpose-blind schema shortcut (`C1`) and 7 evaluator/audit loopholes (`M1–M7`); resolved by enforcing 100% identical parameter schemas across all 18 reciprocal tool families, positive-only descriptions, and strict JSON/XML checks (`tool_use_v4.2`).
- **V4.2 `repetition_penalty=1.1` Root Cause & WDDM Isolation**: Qwen2.5-1.5B-Instruct's default `generation_config.repetition_penalty=1.1` silently penalized `<tool_call>` (already present in the system prompt), collapsing `avail_complete` from `60%–73%` to `0%–8%`. Enforcing `repetition_penalty=1.0` fixed decoding cleanly. Isolating each formal run in a fresh OS process with `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6` eliminated cross-run WDDM allocator spill/OOM and stabilized peak VRAM at `5,301–5,304 MiB`.
- **V4.2 RL Screening Gate (Why GRPO Was Not Promoted)**: On dev (`B2_hard_3ep_s17 = 66.67%`, `AUROC=0.9999`), 12-step GRPO degraded 4-cell all-pass (`R0_easy = 61.67%`, `R1_hard = 60.00%`), and algebraic derivation proved unweighted two-stage binary CE equals standard 3-way Action-CE. Following pre-registered discipline, RL was not promoted to V4.3 formal confirmation.

---

## 7. Verification, Reproducibility & Limitations

- **Pure-CPU Independent Audit**: `runs/v4/v4_3/formal/independent_audit_v4_3_formal.json` (`16/16` runs, `exact_agreement=true`, `max_rate_diff=2.22e-16`, `torch_imported=false`).
- **Statistical Summary**: `runs/v4/v4_3/v4_3_statistical_summary.json` (generated by `scripts/export_v4_results_and_figures.py`, bound to passing audit SHA-256 digests).
- **Pending Human Review**: `human_blind_audit_status = "pending_human_review"` (fresh randomized 20-group blind pack ready at `.local/v4/human_blind_audit_pack.md`).
- **Compute Ledger**: `62` logged entries in `.local/v4/JOBS.jsonl` totaling **`14.465` GPU hours** (`12.588 h` completed, `1.471 h` failed OOM retries, `0.322 h` cancelled WDDM spill, `0.085 h` cancelled). Note: the 30-hour GPU duration cap was lifted by user authorization on `2027-01-01` after V4.3 training completed.
- **Limitations**: Synthetic 18-family data, single 1.5B backbone (`Qwen/Qwen2.5-1.5B-Instruct`), cold-start LoRA only (which caused severe BFCL `simple` degradation vs. V3 continued SFT), and `K=5` seeds conditional on `6` fixed unseen test families.
