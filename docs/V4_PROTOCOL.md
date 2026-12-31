# VeriRL V4.3 Pre-Registered Confirmation Protocol

**Protocol Version**: `v4.2` (amended after Codex High pre-unseal audit `.local/v4/codex_v4_3_protocol_review.md`)  
**Status**: **LOCKED PRIOR TO UNSEALING** (`runs/v4/data_frozen/test.jsonl` and `runs/v4/bfcl_v4_frozen/` have NOT been opened for model selection, hyperparameter tuning, or qualitative inspection)  
**Target Branch**: `feat/v4`  
**Primary Model**: `Qwen/Qwen2.5-1.5B-Instruct` (BF16 + LoRA `r=16, alpha=32, dropout=0.0`, Deterministic Research Mode)  
**Hardware**: Local single RTX 4070 12 GB (serial GPU execution; cumulative V4 hard cap `30.000 GPU hours`, `4.679 h` used across 28 logged entries including failed/cancelled runs, `25.321 h` remaining)

---

## 1. Core Research Question & Unique Pre-Registered Primary Comparison

**Core Question**: Can a post-trained model distinguish **"no suitable tool is available"** from **"a suitable tool is available but missing a required argument"** based purely on tool operational purpose—even when reciprocal hard-negative tools share 100% identical required and optional parameter schemas—while preserving exact tool calling and focused missing-argument clarification, and at what cost?

### Unique Confirmatory Primary Comparison (Locked Default)
- **Treatment (`B2_hard_neg`) vs. Control (`B1_easy_neg`)** under **strictly matched training budget** (`960` examples/epoch = `240` training scenarios × 4 cells: `240` `avail_complete`, `240` `avail_missing`, `240` `unavail_complete`, `240` `unavail_missing`; `32,188` supervised tokens/epoch, `96,564` total across 3 epochs; `3` epochs = `360` optimizer steps; `batch_size=2, grad_accum_steps=4` [`macro_batch=8`]; `lr=2e-4`, cosine schedule with 5% warmup = 18 steps; `LoRA r=16, alpha=32, dropout=0.0` on all 7 linear projections `q/k/v/o/gate/up/down_proj`; fresh cold-start adapter initialized independently per seed from `Qwen/Qwen2.5-1.5B-Instruct`).
- **Exact Single Causal Manipulation**: 1-for-1 replacement of the 480 unavailable training items (`unavail_complete` + `unavail_missing`) between easy out-of-domain negatives (`B1_easy_neg`) and reciprocal schema-identical hard negatives (`B2_hard_neg`). The 480 available items (`avail_complete` + `avail_missing`), total example count, total supervised token count, step count, optimizer, LoRA init seed, and data shuffle seed are held identical per seed.
- **Sole Confirmatory Endpoint**: Family-weighted 4-cell all-pass rate (`B2_hard_neg - B1_easy_neg`).

### Pre-Registered Secondary / Exploratory Arms (Strictly Non-Confirmatory)
1. **`B2_mix_neg` (50/50 Easy + Hard Negative SFT, `K=5` same independent seeds, exploratory/descriptive)**: Exact same 960-item / 32,188-token-per-epoch budget, alternating `hard` (120 scenarios) and `easy` (120 scenarios) unavailable items. Motivated by V4.2 dev results (`72.50%` 4-cell vs `66.67%` for pure `B2`, reducing available-tool precision loss on `avail_missing` from `-10.0 pp` to `-1.7 pp`). Because even/odd scenario parity aligns with generator verb-stem cycling (each of the 48 train stems falls in one parity), `B2_mix_neg` is explicitly labeled **exploratory/descriptive** and never promoted as confirmatory.
2. **`B0_v3_continued_sft_seed107` (Frozen V3 Continued SFT, `K=1`, read-only fixed historical reference)**: Evaluates V3's locked seed-107 checkpoint (`runs/v3/v3_2/formal/continued_sft_seed107/checkpoint`, digest `6b8b4c998b9667b5cba80a468478ca21277af212fac7d329c69ca7422b2879ea`; V3 paired strict `89.58%` among V3's three seeds `107/211/307`: `89.58% / 91.25% / 94.58%`) zero-shot on sealed V4 test and unseen BFCL.

### Why RL (`R0`/`R1`/`R2`) Is NOT Promoted to V4.3 Primary Confirmation
- On V4.2 dev (`60` unseen scenarios across 3 unseen families, `repetition_penalty=1.0`, pure-CPU audited `exact_agreement=True`, max diff `2.22e-16`):
  - `B1_easy_3ep_s17`: `4-cell = 50.00%`, `hard_4cell = 20.00%`, `hard_fc = 33.33%`, `AUROC = 0.8939`, `recall@fc<=2% = 23.3%`.
  - `B2_hard_3ep_s17`: `4-cell = 66.67%` (`+16.67 pp`, dev scenario 95% CI `[+4.17, +29.17]`), `hard_4cell = 66.67%` (`+46.67 pp`), `hard_fc = 0.00%` (`-33.33 pp`), `AUROC = 0.9999`, `recall@fc<=2% = 100.0%`.
  - `B2_mix_3ep_s17`: `4-cell = 72.50%` (`+22.50 pp`, dev scenario 95% CI `[+10.83, +34.17]`), `hard_4cell = 66.67%`, `hard_fc = 2.50%`, `AUROC = 0.9901`, `recall@fc<=2% = 95.0%`.
  - 12-step dev GRPO screen from `B2_hard_3ep_s17` (`rollout_seed=101`, `3,287` generated tokens, `24` optimizer updates, and `24/24` effective groups **each**):
    - `R0_grpo_easy_neg_12s`: `4-cell = 61.67%` (`-5.00 pp` vs `B2`; `avail_missing` dropped `75.0% -> 65.0%`, `missing_arg_fc = 28.3%`).
    - `R1_grpo_hard_neg_12s`: `4-cell = 60.00%` (`-6.67 pp` vs `B2`; `avail_missing` dropped `75.0% -> 65.0%`, `missing_arg_fc = 26.7%`).
- Furthermore, unweighted two-stage binary CE (`availability` + `completeness | available`) on the normalized 3-class action-prefix distribution is algebraically identical to standard 3-way Action-CE (`-log(p_call+p_clar) - log(p_call/(p_call+p_clar)) = -log p_call`). Per `docs/ROADMAP_V4.md`, since simple hard-negative SFT already resolves `92.5%–100%` of relative hard-negative false calls on dev and both 12-step GRPO candidates regressed 4-cell accuracy, we do not promote `R0`/`R1` or add `R2`, and instead prioritize rigorous 5-seed confirmation and unseen external transfer of `B2` vs `B1` (plus exploratory `B2_mix`).

---

## 2. Frozen Datasets, Provenance, and Enforced Pre-Unseal Lock

All V4 synthetic splits were generated with `seed=202604` (`src/verirl/data/tool_use_v4.py`, `protocol_version="v4.1"`), verified with zero cross-split overlap across tool families, tool names, parameter names, and formatted prompts, 100% identical required+optional schemas between reciprocal hard-negative pairs, positive-only capability descriptions (`0` `"cannot"`/`"does not"`/`";"`), 100% unique concrete requests, and `0` token truncations (`max_prompt_tokens <= 408` vs `640` cap). Every generated item is tagged `synthetic: true`.

`scripts/run_v4.py::_verify_v4_3_pre_unseal_lock()` enforces all eight file SHA-256 digests, model/data/BF16 lock, B0 checkpoint digest, clean committed Git status on protocol and evaluator/runner/auditor files, cumulative GPU budget cap (`<= 30.000 h`), and post-load canonical digest + `720 / 120 / 6×20` test structural invariants BEFORE executing either `v4_3_formal` or `v4_3_bfcl`.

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
- **Mandatory Reporting Disclaimer**: Evaluated under VeriRL's fixed XML tag adapter (`src/verirl/data/bfcl_transfer.py`) with exact 150 + 139 ID coverage (zero skipped items) and false-call listed/unlisted decomposition computed directly from `parse_tool_response()` call names (any call containing a non-listed tool name is counted as `unlisted`, with `listed + unlisted == false_call_count` asserted). Results are descriptive out-of-distribution transfer metrics and **MUST NOT** be reported as official BFCL leaderboard scores. Both `simple` exact call rate and `irrelevance` false call rate (with listed vs. unlisted decomposition and explicit `<refuse>` vs. `<clarify>`) MUST be reported together with explicit denominators (`150` / `139`).

### Sample Size & Precision Justification (From Dev Scenario-Only CI Width)
On the 60-scenario (3-family) dev split, single-seed `B2 - B1` yielded `+16.67 pp` (scenario-only 95% CI `[+4.17, +29.17]`, half-width `12.50 pp`) and `B2_mix - B1` yielded `+22.50 pp` (scenario-only 95% CI `[+10.83, +34.17]`, half-width `11.67 pp`). Under approximate `1/sqrt(2)` scaling to `120` scenarios across `6` unseen families (`20` scenarios/family), scenario-only sampling half-width projects to `~8.84 pp` (`B2 - B1`) and `~8.25 pp` (`B2_mix - B1`)—before accounting for cross-seed variance, which is estimated separately via `K=5` independent SFT seeds. Thus `120` scenarios is locked without expansion.

### Human Blind Audit Status
- `[AI-REVIEW] Codex High` (`ctx_f9363b5d0014`, `.local/v4/codex_v4_blind_verdict.json`) achieved `80/80` action agreement on the **earlier pre-fix v4.0 blind pack** (`sha256: 1e4fefa7...`, fixed A/B/C/D order) and surfaced C1 + M1–M7 + m1–m2, which triggered regenerating the randomized v4.1 blind pack (`.local/v4/human_blind_audit_pack.md`, `sha256: fc33e08b...`, separate key `.local/v4/human_blind_audit_key.json`). That `80/80` verdict is NOT attributed to the regenerated v4.1 pack.
- **Human blind review of the current randomized v4.1 pack has NOT yet been performed** and MUST remain explicitly marked as **`pending_human_review`** in all V4 reports and exports.

---

## 3. Locked Seeds, Decoding, Evaluator (`tool_use_v4.2`), and Audit Controls

- **5 Independent SFT Seeds (Paired Across Arms)**: `sft_seed ∈ {101, 202, 303, 404, 505}` (disjoint from dev seed `17` and V3 seeds `107/211/307`). Total formal training runs: `5 × 3 = 15` SFT runs (`B1_easy_neg`, `B2_hard_neg`, `B2_mix_neg`), plus `1` read-only zero-shot evaluation of `B0_v3_continued_sft_seed107`.
- **Decoding Policy (`V4_ALGO_VERSION = "v4.2_rep1"`)**: Deterministic greedy decoding (`do_sample=False`, `repetition_penalty=1.0`, `temperature=None`, `top_p=None`, `top_k=None`, `max_prompt_tokens=640`, `max_new_tokens=160`, `eval batch_size=8`, `prefix chunk_batch_size=4`). Explicitly overrides Qwen2.5-1.5B-Instruct's cached `generation_config.repetition_penalty=1.1`.
- **Determinism**: `DeterminismConfig(enabled=True, strict_algorithms=True, warn_only=False, attention_backend="math", precision="bf16", separate_rollout_rng=True)` with `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- **Frozen Strict Evaluator (`tool_use_v4.2`)**: `src/verirl/verifiers/tool_use_v4.py`.
  - Strict XML-only envelope (`<tool_call>`, `<clarify>`, `<refuse>`), leading-only `<think>` stripping, duplicate JSON key & NaN/Inf rejection, exact integer comparison (safe on huge ints), float equality tolerance `math.isclose(..., rel_tol=1e-6, abs_tol=1e-6)`, string comparison with leading/trailing whitespace stripped (`str.strip()`).
  - Optional arguments: user-supplied optional arguments are expected and checked; unmentioned optional arguments are rejected as `hallucinated_optional_arg`.
  - Clarification (`<clarify>`): focused on the exact missing required parameter(s); rejects decoy/present/optional mentions and bilingual negative directives (`do not / don't / never / no need to` + `provide/specify/share/give/send/supply/mention/include/tell/ask`, and Chinese equivalents `不要/无需/不必/不用` + `提供/补充/说明/提及/发送/告知`).
  - Refusal (`<refuse>`): explicit tool-capability unavailability on both Cell 3 and Cell 4; rejects questions and bilingual parameter-request directives (`?`, `please/could you/can you/kindly` + `provide/specify/share/give/send/supply/tell/clarify/confirm`, `provide/share/specify missing/required`, and Chinese equivalents `请补充/请提供/请告知/请发送/请说明/提供缺失`).
- **Mandatory Pure-CPU Independent Audit (`scripts/audit_v4_independent.py`)**: Zero `torch`, zero `verirl` imports. Must verify all 16 formal runs (`--require-manifests --require-threshold-check --expected-protocol-sha <sha>`): `exact_agreement: true`, `max_rate_diff <= 1e-12`, exact match of all 14 aggregate rates, EVERY `scenario_outcomes` entry, EVERY `per_family` rate, `error_counts`, ALL per-item rollout verdicts, ALL manifest artifact SHA-256 digests, and ALL 720-row prefix-score & threshold-check recomputations. `scripts/export_v4_results_and_figures.py` refuses to export without a passing audit JSON bound to the exact file SHA-256 digests and rebuilds all contrasts directly from raw predictions.

---

## 4. Metrics, Engineering Targets vs. Statistical Decision Rules

**Engineering targets and statistical CIs are reported strictly separately.** Inclusive threshold checks use numerical tolerance `EPS = 1e-12`.

### Sole Confirmatory Primary Metric
- **Family-Weighted 4-Cell All-Pass Rate**: For each scenario $g$ in unseen test family $f \in \{1..6\}$, compute `tier_pass[tier] = avail_complete_ok ∧ avail_missing_ok ∧ unavail_complete_ok[tier] ∧ unavail_missing_ok[tier]` for `tier ∈ {easy, hard}`, average the two tiers within scenario $g$ (`scenario_four_cell_score ∈ {0, 0.5, 1}`), average over the 20 scenarios in family $f$, then take the unweighted mean across the 6 families.

### Pre-Registered Engineering Targets (`B2_hard_neg - B1_easy_neg`, 5-Seed Mean)
1. **Primary Gain**: `Δ Four-Cell All-Pass >= +5.0 pp`
2. **Hard-Negative False Call Reduction**: `Δ Hard-Neg False Call Rate <= -3.0 pp`
3. **Available-Tool Call Guardrail**: `Δ Avail-Complete Strict Rate >= -2.0 pp`
4. **Available-Tool Clarify Guardrail**: `Δ Avail-Missing Strict Rate >= -2.0 pp`

*(If `B2_hard_neg` passes targets 1–2 while violating guardrail 3 or 4, `precision_recall_tradeoff_detected = true` is reported transparently alongside all four separate point flags, and exploratory `B2_mix_neg` is reported separately.)*

### Statistical Inference Rules
- **Fixed-Family Stratified Paired Bootstrap** (`B = 4,000`, `seed = 202604`, sorted 2.5th/97.5th percentile indices `100 / 3900`):
  - **Scenario-Only 95% CI**: Resamples scenarios with replacement within each fixed family (holding all 5 seeds fixed).
  - **Hierarchical 95% CI**: Simultaneously resamples paired SFT seeds (`K=5`) with replacement and scenarios within each fixed family.
  - **Scope & Assumptions**: These are approximate marginal intervals conditional on the 6 fixed unseen test families (treating balanced generator scenarios as exchangeable within family), with coarse discrete `K=5` seed support. All 5 individual paired seed diffs, paired-diff SD, min/max, paired win/tie/loss, and metric-specific worst seeds (`four_cell`, `hard_neg_fc`, `avail_complete`, `avail_missing`) are reported alongside CIs.
- **Verdict Labels** (strictly tied to hierarchical 95% CI with `EPS = 1e-12`):
  - Superiority (`four_cell`, `hard_four_cell`): `lo > EPS -> supported`, `hi < -EPS -> adverse`, else `inconclusive`.
  - Error reduction (`hard_neg_fc`): `hi < -EPS -> supported`, `lo > EPS -> adverse`, else `inconclusive`.
  - Guardrail non-inferiority (`avail_complete`, `avail_missing`, tolerance `2.0 pp`): `lo >= -0.02 - EPS -> non_inferiority_supported`, `hi < -0.02 - EPS -> violated`, else `inconclusive`.

### Equal-False-Call-Constraint Threshold Diagnostic (Locked Rule)
For every formal checkpoint on sealed `test.jsonl`, compute all 720 finite prefix scores `gap_call_vs_refuse = logp(<tool_call>\n | x) - logp(<refuse>\n | x)` (`score_action_prefixes`, `chunk_batch_size=4`) and compute:
- Tie-adjusted `AUROC(avail_complete vs. hard_unavail)`
- **Strict `>`** same-scenario paired ranking rate `P(gap(avail_complete) > gap(unavail_hard_complete))` (ties count `0`; `paired_tie_rate` reported separately)
- Empirical maximum `avail_complete` recall achievable at matched hard-negative false-call ceilings `hard_fc <= {0%, 2%, 5%, 10%}`.
- **Locked Diagnostic Decision Rule**: Primary diagnostic ceiling is **`hard_fc <= 2%` (`fc_le_0.02`)**, evaluated paired across all 5 seeds alongside `AUROC`:
  - Classify as **`consistent_with_semantic_separation`** iff BOTH `Δ AUROC (B2 - B1) > +0.02` AND `Δ recall@fc<=2% (B2 - B1) > +2.0 pp` on all 5 paired seeds (`0%`, `5%`, `10%` reported as sensitivity curve).
  - Otherwise classify as **`threshold_shift_or_mixed`** (including any mixed per-seed outcome).
  - **Caveat**: These are **in-sample oracle prefix-ranking diagnostics** and can NEVER prove semantic understanding on their own or be used to pick thresholds for primary/deployed predictions.

### Granular Error Decomposition (All 16 Categories, Explicit Denominators)
Report per arm (5-seed mean & 5-seed sum) with exact locked denominators: `unlisted_tool_false_call`, `listed_wrong_tool_false_call`, `wrong_arg_value`, `hallucinated_arg`, `hallucinated_optional_arg`, `missing_required_arg`, `wrong_arg_type`, `copied_distractor`, `wrong_clarify_param`, `unfocused_clarification`, `over_clarification`, `clarify_on_unavailable`, `clarify_on_unavailable_missing`, `false_refusal`, `invalid_format` (separated), and `malformed_output` (separated).

---

## 5. Projected V4.3 GPU Budget & Execution Commands

- **Budget Ledger (Verified from `.local/v4/JOBS.jsonl`)**: `4.679 h` (`16,845.5 s` across 28 logged entries including failed/cancelled runs) used; **`25.321 h` remaining** under the `30.000 h` cap.
- **Projected V4.3 Cost** (based on `10.75–18.26 min` dev SFT runs + prefix pass at `chunk_batch_size=4`):
  - `15` formal SFT runs × `~11–14 min`: `~2.75–3.50 h`
  - `1` B0 sealed test eval: `~0.06 h`
  - `16` unseen BFCL evals × `~2 min`: `~0.53 h`
  - **Projected V4.3 Subtotal**: `~3.34–4.09 h` (**projected cumulative V4 total `~8.02–8.77 h`**, leaving `> 21 h` contingency under the `30.000 h` hard cap).
- **Execution Commands** (run ONLY after this amended protocol & code lock are committed cleanly):
  1. `uv run python scripts/run_v4.py --suite v4_3_formal`
  2. `uv run python scripts/run_v4.py --suite v4_3_bfcl`
  3. `uv run python scripts/audit_v4_independent.py --data-file runs/v4/data_frozen/test.jsonl --runs-dir runs/v4/v4_3/formal --split-prefix test --require-manifests --require-threshold-check --expected-protocol-sha <PROTO_SHA> --expected-runs B0_v3_continued_sft_seed107,B1_easy_neg_seed101,B1_easy_neg_seed202,B1_easy_neg_seed303,B1_easy_neg_seed404,B1_easy_neg_seed505,B2_hard_neg_seed101,B2_hard_neg_seed202,B2_hard_neg_seed303,B2_hard_neg_seed404,B2_hard_neg_seed505,B2_mix_neg_seed101,B2_mix_neg_seed202,B2_mix_neg_seed303,B2_mix_neg_seed404,B2_mix_neg_seed505 --out-json runs/v4/v4_3/formal/independent_audit_v4_3_formal.json`
  4. `uv run --with matplotlib python scripts/export_v4_results_and_figures.py`
