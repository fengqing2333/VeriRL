# VeriRL V4.3 Pre-Registered Confirmation Protocol

**Protocol Version**: `v4.1`  
**Status**: **LOCKED PRIOR TO UNSEALING** (`runs/v4/data_frozen/test.jsonl` and `runs/v4/bfcl_v4_frozen/` have NOT been opened for model selection, hyperparameter tuning, or qualitative inspection)  
**Target Branch**: `feat/v4`  
**Primary Model**: `Qwen/Qwen2.5-1.5B-Instruct` (BF16 + LoRA `r=16, alpha=32, dropout=0.0`, Deterministic Research Mode)  
**Hardware**: Local single RTX 4070 12 GB (serial GPU execution; cumulative V4 hard cap `30.000 GPU hours`, `~4.68 h` used in V4.0–V4.2, `~25.32 h` remaining)

---

## 1. Core Research Question & Unique Pre-Registered Primary Comparison

**Core Question**: Can a post-trained model distinguish **"no suitable tool is available"** from **"a suitable tool is available but missing a required argument"** based purely on tool operational purpose—even when reciprocal hard-negative tools share 100% identical required and optional parameter schemas—while preserving exact tool calling and focused missing-argument clarification, and at what cost?

### Unique Primary Comparison (Locked Default)
- **Treatment (`B2_hard_neg`) vs. Control (`B1_easy_neg`)** under **strictly matched training budget** (`960` examples/epoch = `240` training scenarios × 4 cells: `240` `avail_complete`, `240` `avail_missing`, `240` `unavail_complete`, `240` `unavail_missing`; `32,188` supervised tokens/epoch; `3` epochs = `360` optimizer steps; `batch_size=2, grad_accum_steps=4` [`macro_batch=8`]; `lr=2e-4`, cosine schedule with 5% warmup; `LoRA r=16, alpha=32, dropout=0.0` on all 7 linear projections `q/k/v/o/gate/up/down_proj`; fresh cold-start adapter initialized independently per seed from `Qwen/Qwen2.5-1.5B-Instruct`).
- **Exact Single Causal Manipulation**: 1-for-1 replacement of the 480 unavailable training items (`unavail_complete` + `unavail_missing`) between easy out-of-domain negatives (`B1_easy_neg`) and reciprocal schema-identical hard negatives (`B2_hard_neg`). The 480 available items (`avail_complete` + `avail_missing`), total example count, total supervised token count, step count, optimizer, LoRA init seed, and data shuffle seed are held identical per seed.

### Pre-Registered Secondary Arms (Descriptive / Exploratory Contrast — Not Primary)
1. **`B2_mix_neg` (50/50 Easy + Hard Negative SFT, `K=5` same independent seeds)**: Exact same 960-item budget, alternating `hard` (120 scenarios) and `easy` (120 scenarios) unavailable items. Motivated by V4.2 dev results (`72.50%` 4-cell vs `66.67%` for pure `B2`, reducing available-tool precision loss on `avail_missing` from `-10.0 pp` to `-1.7 pp`).
2. **`B0_v3_continued_sft_seed107` (Frozen V3 Continued SFT, `K=1`, read-only zero-shot reference)**: Evaluates V3's best SFT checkpoint (`runs/v3/v3_2/formal/continued_sft_seed107/checkpoint`) zero-shot on sealed V4 test and unseen BFCL to quantify cross-version baseline difficulty.

### Why RL (`R0`/`R1`/`R2`) Is NOT Promoted to V4.3 Primary Confirmation
- On V4.2 dev (`60` unseen scenarios across 3 unseen families, `repetition_penalty=1.0`, pure-CPU audited `exact_agreement=True`):
  - `B1_easy_3ep_s17`: `4-cell = 50.00%`, `hard_4cell = 20.00%`, `hard_fc = 33.33%`, `AUROC = 0.8939`, `recall@fc<=2% = 23.3%`.
  - `B2_hard_3ep_s17`: `4-cell = 66.67%` (`+16.67 pp`, dev 95% CI `[+4.17, +29.17]`), `hard_4cell = 66.67%` (`+46.67 pp`), `hard_fc = 0.00%` (`-33.33 pp`), `AUROC = 0.9999`, `recall@fc<=2% = 100.0%`.
  - `B2_mix_3ep_s17`: `4-cell = 72.50%` (`+22.50 pp`, dev 95% CI `[+10.83, +34.17]`), `hard_4cell = 66.67%`, `hard_fc = 2.50%`, `AUROC = 0.9901`, `recall@fc<=2% = 95.0%`.
  - 12-step dev GRPO screen from `B2_hard_3ep_s17` (`rollout_seed=101`, `3,287` generated tokens, `24` optimizer updates, `24/24` effective groups):
    - `R0_grpo_easy_neg_12s`: `4-cell = 61.67%` (`-5.00 pp` vs `B2`; `avail_missing` dropped `75.0% -> 65.0%`, `missing_arg_fc = 28.3%`).
    - `R1_grpo_hard_neg_12s`: `4-cell = 60.00%` (`-6.67 pp` vs `B2`; `avail_missing` dropped `75.0% -> 65.0%`, `missing_arg_fc = 26.7%`).
- Furthermore, unweighted two-stage binary CE (`availability` + `completeness | available`) on the normalized 3-class action-prefix distribution is algebraically identical to standard 3-way Action-CE (`-log(p_call+p_clar) - log(p_call/(p_call+p_clar)) = -log p_call`). Per `docs/ROADMAP_V4.md`, since simple hard-negative SFT already resolves `92%–100%` of hard-negative false calls on dev and both 12-step GRPO candidates regressed 4-cell accuracy, we do not promote `R0`/`R1` or add `R2`, and instead prioritize rigorous 5-seed confirmation and unseen external transfer of `B2` vs `B1` (plus `B2_mix`).

---

## 2. Frozen Datasets, Provenance, and Integrity Digests

All V4 synthetic splits were generated with `seed=202604` (`src/verirl/data/tool_use_v4.py`, `protocol_version="v4.1"`), verified with zero cross-split overlap across tool families, tool names, parameter names, and formatted prompts, 100% identical required+optional schemas between reciprocal hard-negative pairs, positive-only capability descriptions (`0` `"cannot"`/`"does not"`/`";"`), 100% unique concrete requests, and `0` token truncations (`max_prompt_tokens <= 408` vs `640` cap). Every generated item is tagged `synthetic: true`.

| Artifact | Items / Scenarios | Canonical Split Digest (SHA-256) | File SHA-256 |
|---|---:|---|---|
| `runs/v4/data_frozen/train.jsonl` | 1,440 items / 240 scns (6 families) | `5924f0bb1cd9c45cae557c4f966e29dad9cbb1a02b95f9dee8693b9ba3e5270b` | `adf9f60420f748fc40004d2d5be8181709114e9bf5e3ae02fb5c99406fb1ca6a` |
| `runs/v4/data_frozen/dev.jsonl` | 360 items / 60 scns (3 families) | `17496206a42ea27163e32bc5759442e81244728dff1c6517c1d58536bb5ce7fc` | `d8e32630856d4c267f4b8d23278ccecc7022987357ef4266c5aca787b2fe93b7` |
| `runs/v4/data_frozen/test.jsonl` (**SEALED**) | 720 items / 120 scns (6 unseen families) | `96b70f957c64c8ae86c2d75ca27806a1379d2bd1784c79d9183915036efeda27` | `00d1f1cdc14788f63be96e6681b3830000368243f21def3fc9b7114e964c464e` |
| `runs/v4/data_frozen/manifest.json` | Full audit manifest | — | `6734d6c35a87bdab617159e11c904e19699a00afd1b0a1c9d22c6ea11b0ff61d` |

### Unseen Deduplicated External Transfer Subset (`runs/v4/bfcl_v4_frozen/`)
- Source: Berkeley Function Calling Leaderboard v3 (`gorilla` commit `61fc0608cfd831fcfbbaa676ebdfef0ed963eeda`, Apache-2.0).
- Strictly excludes all V3-viewed items (`simple_0..99` and `irrelevance_0..99`; `v3_id_overlap_count = 0`) and deduplicates by normalized `(question, sorted_function_names)` and normalized question text (`1` duplicate skipped in `irrelevance`: `irrelevance_138`).
- Locked counts & SHA-256:
  - `BFCL_v3_simple.json`: **150** items (`simple_100..simple_249`), SHA-256 `6269a7b3f5cd63b45d8732f12c9203eed1918dd2dd9735f5673006bc0d11d877`
  - `BFCL_v3_simple_answers.json`: **150** answers, SHA-256 `10be720f20e5fc7ed734070860c15256f9d0943011f4761d4578955ecbcc922b`
  - `BFCL_v3_irrelevance.json`: **139** items (`irrelevance_100..irrelevance_239` excl. `138`), SHA-256 `c37d4e94cf588e94614a007cde67d5ce8ea7775308f876d2cd2a2ab3bb65ea91`
  - `manifest.json`: SHA-256 `2c277571ebf825d99d0ff73a67a9d21d9051d901fcb3dc98f8761d163e4142a9`
- **Mandatory Reporting Disclaimer**: Evaluated under VeriRL's fixed XML tag adapter (`src/verirl/data/bfcl_transfer.py`). Results are descriptive out-of-distribution transfer metrics and **MUST NOT** be reported as official BFCL leaderboard scores. Both `simple` exact call rate and `irrelevance` false call rate (decomposed into listed vs. unlisted tool calls, plus explicit `<refuse>` vs. `<clarify>`) MUST be reported together.

### Sample Size & Precision Justification (From Dev CI Width)
On the 60-scenario (3-family) dev split, single-seed `B2 - B1` yielded `+16.67 pp` (95% CI `[+4.17, +29.17]`, half-width `12.5 pp`) and `B2_mix - B1` yielded `+22.50 pp` (95% CI `[+10.83, +34.17]`, half-width `11.7 pp`). Scaling to `120` independent sealed scenarios across `6` unseen families (`20` scenarios/family) and `K=5` independent SFT seeds narrows scenario sampling half-width by `1/sqrt(2)` (`~8.5 pp`) while estimating cross-seed variance directly; therefore `120` scenarios is locked without expansion.

### Human Blind Audit Status
The 20-group (`80`-item) randomized opaque blind-audit pack (`.local/v4/human_blind_audit_pack.md`, separate answer key `.local/v4/human_blind_audit_key.json`) was independently verified `80/80` by `[AI-REVIEW] Codex High` (`ctx_f9363b5d0014`), which caught and led to fixing C1 + M1–M7 + m1–m2 prior to training. **Human sign-off has NOT yet been performed** and MUST remain explicitly marked as **pending human review** in all V4 reports.

---

## 3. Locked Seeds, Decoding, Evaluator, and Execution Controls

- **5 Independent SFT Seeds (Paired Across Arms)**: `sft_seed ∈ {101, 202, 303, 404, 505}` (disjoint from dev seed `17` and V3 seeds `107/209/311`). Total formal training runs: `5 × 3 = 15` SFT runs (`B1_easy_neg`, `B2_hard_neg`, `B2_mix_neg`), plus `1` read-only zero-shot evaluation of `B0_v3_continued_sft_seed107`.
- **Decoding Policy (`V4_ALGO_VERSION = "v4.1_rep1"`)**: Deterministic greedy decoding (`do_sample=False`, `repetition_penalty=1.0`, `temperature=None`, `top_p=None`, `top_k=None`, `max_prompt_tokens=640`, `max_new_tokens=160`, `eval batch_size=8`). Explicitly overrides Qwen2.5-1.5B-Instruct's default `generation_config.repetition_penalty=1.1`, which was empirically shown in V4.2 dev diagnostics to distort `<tool_call>` logits.
- **Determinism**: `DeterminismConfig(enabled=True, strict_algorithms=True, warn_only=False, attention_backend="math", precision="bf16", separate_rollout_rng=True)` with `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- **Frozen Strict Evaluator (`tool_use_v4.1`)**: `src/verirl/verifiers/tool_use_v4.py`. Strict XML-only envelope (`<tool_call>`, `<clarify>`, `<refuse>`), leading-only `<think>` stripping, duplicate JSON key & NaN/Inf rejection, exact type & value checks, no hallucinated/optional/decoy arguments, focused missing-argument clarification only (forbidding optional/present/decoy mentions and negative directives), explicit tool-capability unavailability refusal on both Cell 3 and Cell 4 (forbidding questions inside refusals).
- **Mandatory Pure-CPU Independent Audit**: Every formal run MUST be verified by `scripts/audit_v4_independent.py` (`torch_imported: false`, zero `verirl` imports) confirming `exact_agreement: true`, `max_rate_diff <= 1e-12`, zero missing runs/files/IDs, and zero per-item discrepancies.

---

## 4. Metrics, Engineering Targets vs. Statistical Decision Rules

**Engineering targets and statistical CIs are reported strictly separately.**

### Primary Metric
- **Family-Weighted 4-Cell All-Pass Rate**: For each scenario $g$ in unseen test family $f \in \{1..6\}$, compute `tier_pass[tier] = avail_complete_ok ∧ avail_missing_ok ∧ unavail_complete_ok[tier] ∧ unavail_missing_ok[tier]` for `tier ∈ {easy, hard}`, average the two tiers within scenario $g$ (`scenario_four_cell_score ∈ {0, 0.5, 1}`), average over the 20 scenarios in family $f$, then take the unweighted mean across the 6 families. (Because each test family has exactly 20 scenarios, family-weighted and flat scenario means coincide; both are still logged.)

### Pre-Registered Engineering Targets (`B2_hard_neg - B1_easy_neg`, 5-Seed Mean)
1. **Primary Gain**: `Δ Four-Cell All-Pass >= +5.0 pp`
2. **Hard-Negative False Call Reduction**: `Δ Hard-Neg False Call Rate <= -3.0 pp`
3. **Available-Tool Call Guardrail**: `Δ Avail-Complete Strict Rate >= -2.0 pp`
4. **Available-Tool Clarify Guardrail**: `Δ Avail-Missing Strict Rate >= -2.0 pp`

*(If `B2_hard_neg` passes targets 1–2 while violating guardrail 3 or 4, that cost is reported transparently as a **precision-recall trade-off**, NOT hidden or reframed, and `B2_mix_neg` is reported separately as the pre-registered secondary mitigation.)*

### Statistical Inference Rules
- **Fixed-Family Stratified Paired Bootstrap** (`B = 4,000`, `seed = 202604`):
  - **Scenario-Only 95% CI**: Resamples scenarios with replacement within each fixed family (holding all 5 seeds fixed); quantifies test-item sampling uncertainty.
  - **Hierarchical 95% CI**: Simultaneously resamples SFT seeds (`K=5`) with replacement and scenarios within each fixed family; quantifies combined seed + scenario uncertainty. (Explicitly note small-`K` discreteness at `K=5` alongside all 5 individual per-seed paired diffs, mean, SD, min/worst seed, and max!)
- **Verdict Labels** (strictly tied to hierarchical 95% CI):
  - Superiority (`four_cell`, `hard_four_cell`): `lo > 0 -> supported`, `hi < 0 -> adverse`, else `inconclusive`.
  - Error reduction (`hard_neg_fc`): `hi < 0 -> supported`, `lo > 0 -> adverse`, else `inconclusive`.
  - Guardrail non-inferiority (`avail_complete`, `avail_missing`, tolerance `2.0 pp`): `lo >= -0.02 -> non_inferiority_supported`, `hi < -0.02 -> violated`, else `inconclusive`.

### Equal-False-Call-Constraint Threshold Check (Anti-Threshold-Shift Gate)
For every formal checkpoint on sealed `test.jsonl`, compute per-prompt `gap_call_vs_refuse = logp(<tool_call>\n | x) - logp(<refuse>\n | x)` (`score_action_prefixes`, `chunk_batch_size=4`) and evaluate `compute_equal_false_call_threshold_check`:
- `AUROC(avail_complete vs. hard_unavail)`
- Same-scenario paired ranking rate `P(gap(avail_complete) > gap(unavail_hard_complete))`
- Maximum `avail_complete` recall achievable under matched hard-negative false-call ceilings `hard_fc <= {0%, 2%, 5%, 10%}`.
If `B2`'s advantage vanishes under matched false-call ceilings, report the effect as **threshold shift** rather than semantic discrimination.

### Granular Error Decomposition (Mandatory)
Report per arm (5-seed mean & worst seed): `unlisted_tool_false_call`, `listed_wrong_tool_false_call`, `wrong_arg_value`, `hallucinated_arg`, `hallucinated_optional_arg`, `missing_required_arg`, `wrong_arg_type`, `copied_distractor`, `wrong_clarify_param`, `unfocused_clarification`, `over_clarification`, `clarify_on_unavailable`, `clarify_on_unavailable_missing`, `false_refusal`, `invalid_format`, and `malformed_output`.

### Exclusion, Resume, and Anti-Leakage Rules
- **Zero Exclusion / Cherry-Picking**: All 5 pre-registered seeds (`101, 202, 303, 404, 505`) MUST be included in all tables and CIs. Failed/interrupted runs are logged in `.local/v4/JOBS.jsonl` and only resumed if `config_fingerprint`, `protocol_sha256`, `checkpoint_digest`, and all prediction/rollout/threshold files match completely.
- **No Post-Unseal Tuning**: Once `runs/v4/v4_3/formal` begins, no prompt, data, hyperparameter, threshold, or primary-comparison edits are permitted. Any post-hoc inspection is explicitly labeled exploratory.

---

## 5. Planned V4.3 GPU Budget & Execution Commands

- Estimated cost: `15` SFT runs × `~11–14 min` = `~2.8–3.5 GPU hours`; `1` B0 test eval = `~0.06 h`; `16` unseen BFCL evals (`B0` + `15` SFT) × `~2 min` = `~0.55 h`. Total V4.3 formal budget: **`~3.5–4.2 GPU hours`** (projected cumulative V4 total **`~8.5–9.0 / 30.000 GPU hours`**, well within budget).
- Commands (run ONLY after this file is committed and passes Codex High independent pre-registration review):
  1. `uv run python scripts/run_v4.py --suite v4_3_formal`
  2. `uv run python scripts/run_v4.py --suite v4_3_bfcl`
  3. `uv run python scripts/audit_v4_independent.py --data-file runs/v4/data_frozen/test.jsonl --runs-dir runs/v4/v4_3/formal --split-prefix test --expected-runs B0_v3_continued_sft_seed107,B1_easy_neg_seed101,B1_easy_neg_seed202,B1_easy_neg_seed303,B1_easy_neg_seed404,B1_easy_neg_seed505,B2_hard_neg_seed101,B2_hard_neg_seed202,B2_hard_neg_seed303,B2_hard_neg_seed404,B2_hard_neg_seed505,B2_mix_neg_seed101,B2_mix_neg_seed202,B2_mix_neg_seed303,B2_mix_neg_seed404,B2_mix_neg_seed505 --out-json runs/v4/v4_3/formal/independent_audit_v4_3_formal.json`
  4. `uv run --with matplotlib python scripts/export_v4_results_and_figures.py`
