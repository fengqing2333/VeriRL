# VeriRL

**Current release** `v5.3.1` · [V5.3.1 Acceptance](docs/V5_3_1_ACCEPTANCE.md) · [V5.3 Acceptance](docs/V5_3_ACCEPTANCE.md) · [V5.3 Streaming Guide](docs/V5_3_STREAMING_GUIDE.md) · [V5.3 Validation](docs/V5_3_VALIDATION.md) · [V5.2.1 Reliability Acceptance](docs/V5_2_1_ACCEPTANCE.md) · [V5.2 Workbench Guide](docs/V5_2_WORKBENCH_GUIDE.md) · [V5.2 Acceptance](docs/V5_2_ACCEPTANCE.md) · [V5.1.1 Acceptance](docs/V5_1_1_ACCEPTANCE.md) · [V5.1 Guide](docs/V5_1_TRL_GUIDE.md) · [V5.1 Validation](docs/V5_1_VALIDATION.md) · [V5.1 Acceptance](docs/V5_1_ACCEPTANCE.md) · [V5.0 Guide](docs/V5_trl_GUIDE.md) · [V4.5 Guide](docs/V4_5_GUIDE.md) · [V4.5 Acceptance](docs/V4_5_ACCEPTANCE.md) · [v4.0 Research Report](docs/EXPERIMENTS_V4.md) · [v4.3 Pre-Registered Protocol](docs/V4_PROTOCOL.md) · [v4 Proposal (中文)](docs/ROADMAP_V4.md) · [v3.0 Report](docs/EXPERIMENTS_V3.md) · [v3.2 Protocol](docs/V3_PROTOCOL.md) · [v2.1 Report](docs/EXPERIMENTS_V2_1.md) · [v2.0 Report](docs/EXPERIMENTS_V2.md) · [v1.0 Report](docs/EXPERIMENTS.md)

**Framework-agnostic RLVR Reward Hacking Diagnostics, Pluggable Verifier/Evaluator Auditing, and Transparent Single-GPU PyTorch Post-Training.**

**VeriRL** is a lightweight, white-box toolkit for **Reinforcement Learning with Verifiable Rewards (RLVR)** — designed to run diagnostics and verifier audits on **pure CPU** (zero GPU/PyTorch required) and full **SFT / Online DPO / GRPO / Dr.GRPO / Correctness-Aware GRPO** post-training on a single consumer **12 GB GPU (RTX 4070)**.

## What's New in V5.3.1

- **Source completeness is no longer implied by observed arithmetic**:
  `verirl stream` now reports separate `verified`, `unknown`, or `failed`
  evidence for input order, group contiguity, run identity, optional run
  configuration fingerprints, shard membership/order/count, declared group
  sizes, and native schedule/content provenance. Each dimension carries stable
  reason codes and coverage counts. Legacy boolean fields are true only for
  verified evidence; old reports without the new dimensions are read as
  `unknown`, never promoted.
- **Fail-closed merge boundaries**: conflicting `metadata.run_id` or
  `metadata.run_config_fingerprint` values, mixed shard indices, reversed,
  duplicate, missing or out-of-range declared shards, count conflicts, empty
  shards, conflicting group sizes and declared short groups are refused before
  report export. Undeclared single-file logs remain readable, but cannot claim
  verified completeness. A four-record group reduced to three undeclared equal
  rows may have zero observed advantages and a consistent row audit while its
  integrity remains `unknown`; a declared four-row group with three rows fails.
- **CI can act on the result**: `--fail-on inconsistent` gates the numeric
  audit and `--strict-integrity` requires every applicable integrity dimension
  to be verified. Reports are written before gate exits 10 (inconsistent),
  11 (insufficient/unavailable audit evidence), or 12 (unknown/failed
  integrity). Structural/IO/parameter failures are 3/4/2 and write no report.
  Default behavior remains exit 0 after a successfully written report.
- **Corrected real-data record**: independent recomputation of all five native
  SmolLM2-360M TRL parquet files shows `4/80` task successes by step
  `3, 1, 0, 0, 0`, overall task mean `0.05`, and `11/20` all-wrong groups with
  auxiliary variance. The earlier "zero task reward throughout" wording is
  corrected. Weighted reward `task_score + 0.25 * format_score`, sample
  standard deviation and the inspected TRL 0.29.1 advantage epsilon `1e-4`
  reproduce logged advantages to `7.885319397438195e-08`. See the
  [public-safe recomputation summary](examples/v5_3_smollm2_recomputation.json)
  and [correction note](docs/V5_3_ACCEPTANCE.md).

See the [V5.3.1 acceptance report](docs/V5_3_1_ACCEPTANCE.md) and the
standalone [counterexample review](scripts/review_v5_3_1.py).

### V5.3.0 capabilities (retained)

- **Scale without loading the whole run**: `verirl stream` is a bounded-memory,
  fail-closed alternative for standard JSONL training logs. It validates
  canonical order/complete groups across explicit shards, recomputes scalar
  advantages for group/batch/none modes, spools only oversized groups to
  bounded temporary disk, and exports a self-contained offline HTML/JSON with
  search, anomaly filters, pagination and exact group/candidate evidence.
- **Real measured scale, not extrapolation**: one million synthetic rows
  (702.3 MB, 250,000 groups) completed in **308.27 s** with **43.42 MiB** peak
  process working set and a **324 KB** HTML report. The 100k path was 43.54 MiB
  versus **1,138.56 MiB** for the full V5.2 backend; both reported identical
  aggregates within `7.9e-9`. A stdlib-only independent chunk reference matched
  the million-row result exactly. See the
  [validation contract](docs/V5_3_VALIDATION.md) and
  [acceptance report](docs/V5_3_ACCEPTANCE.md).
- **Real non-Qwen framework evidence**: a real single-GPU TRL run with
  **SmolLM2-360M-Instruct** (Apache-2.0) produced 80 rows / 20 complete groups;
  provenance verified all native parquet hashes and content, and production,
  streaming and independent recomputation matched trainer advantages at
  `7.89e-8` maximum deviation. This tests framework compatibility, not model
  quality.
- **Explicit verl boundary**: official `verl==0.10.0` source shows its rollout
  dump has no native scalar advantage. The new contract adapter never fills a
  missing advantage, marks UID grouping and unverified batch boundaries, and
  is labeled synthetic-contract-tested only. No real verl trajectory was
  available, so no real-verl claim is made.

Distributable streaming reports generated with the isolated `5.3.0` wheel:
[real A with sanitized samples and the M094 case](examples/v5_3_real_stream.html)
([JSON](examples/v5_3_real_stream.json)),
[real SmolLM2-360M TRL 20 groups](examples/v5_3_smollm2_360m_stream.html)
([JSON](examples/v5_3_smollm2_360m_stream.json)), and the
[malicious-text security probe](examples/v5_3_security_stream.html)
([JSON](examples/v5_3_security_stream.json)). The security probe is explicitly
synthetic; the first two use real canonical run records.

### V5.2.1 reliability capabilities (retained)

- **Your original logs cannot become report destinations.** All writing
  commands and public exporters now share a fail-closed path preflight across
  rollouts, conversion/policy reports, tasks, predictions, mappings and native
  provenance. It detects input/output and output/output aliases including
  relative paths, case/separator variants, dot segments and hard links before
  any write. A conflict exits nonzero, identifies the options and preserves
  the input and pre-existing targets byte-for-byte.
- **Privacy is the default for every path spelling.** Windows paths with
  forward or back slashes, UNC/POSIX/home forms and paths containing spaces or
  Chinese are redacted throughout labels, error text, samples, policy views,
  backend JSON and embedded HTML. Redaction collisions receive deterministic
  report-internal suffixes: two private group IDs cannot merge into one
  indistinguishable group, and normal public IDs remain unchanged.
- **Named cases are never silently dropped.** Requesting more different
  groups than `--max-detail-groups` now fails with the minimum capacity.
  Multiple labels on one group count once; ambiguous matches are refused.
  `--case-experiment` scopes a label when the same group ID occurs in multiple
  experiments. The backend exposes requested/matched/embedded/truncated
  counts separately, while aggregate statistics still cover every row.

The V5.2.1 release retains [V5.2](examples/v5_2_real_workbench.html) examples
as historical artifacts. See the [explicit review script](scripts/review_v5_2_1.py),
[reliability acceptance](docs/V5_2_1_ACCEPTANCE.md), and the updated
[workbench guide](docs/V5_2_WORKBENCH_GUIDE.md).

### V5.2.0 capabilities (retained)

- **Use it as a standalone offline workbench**: `verirl visualize` turns
  canonical rollout logs into **one shareable HTML file** with no server, CDN,
  telemetry, runtime network request, or optional browser dependency. Open
  [the real seven-experiment report](examples/v5_2_real_workbench.html) or
  [the explicitly synthetic report](examples/v5_2_synthetic_workbench.html)
  directly in a browser.
- **From anomaly overview to exact evidence**: training-health triage, reward
  component trends, recomputed GRPO advantage distribution, all-wrong/abnormal
  group locator, searchable/filterable/sortable group table, candidate reward
  and advantage detail, and source lines. The real A report labels M094
  (step 22, `gen_b00021_g0001`): four task failures with two positive
  advantages. Interactive charts have equivalent tables, pagination,
  keyboard shortcuts, and a narrow-screen layout.
- **Backend-computed, not frontend-guessed**: diagnostics, shared
  normalization, histogram bins, quantiles, health decisions, comparison
  deltas, anomaly labels, V4 transitions, and displayed/total bounds are all
  computed before HTML export. The browser only renders, filters, sorts, and
  paginates supplied records; missing metrics stay explicitly `N/A`.
- **Privacy and safe rendering by default**: no prompt/completion text and no
  absolute paths are embedded by default. Explicit sanitized samples are
  bounded and lightly redacted. Strict JSON is escaped for HTML and rendered
  through DOM text nodes; CSP hashes the only style/script blocks and forbids
  all connections. A malicious synthetic probe is verified in a real browser.
- **Observed V4 behavior and multi-experiment comparison**: the report can
  load a real V4 policy JSON and show correct→wrong (151), wrong→correct (17),
  and the full action transition matrix for 750 matched V4.5 pairs; the scope
  is frozen BFCL simple adapter evidence, not an official leaderboard score.
  Multiple experiments render backend-computed metrics, deltas, and scope
  warnings for different row counts/normalizations.
- **Bounded large logs**: aggregate statistics cover every row; detail is
  explicitly capped and labeled (500 prioritized groups, 50 candidates/group,
  80 issue lines by default). On explicitly synthetic 100k-row logs, report
  generation took **91.76 s**, produced an **11.31 MB** HTML file, and peaked at
  **1.09 GiB** process working set; real headless Chrome parsed/rendered it in
  **41.3 ms** workbench startup (182.5 ms DOMContentLoaded) while displaying
  500 prioritized groups out of 25,000 and all aggregate statistics. See the
  workbench guide for exact limits, commands, and page-security verification.

See the [V5.2 Workbench Guide](docs/V5_2_WORKBENCH_GUIDE.md) and
[V5.2 Acceptance](docs/V5_2_ACCEPTANCE.md).

### V5.1.1 reliability capabilities

- **Fail-closed native integrity**: provenance manifests now verify exported
  row counts and SHA-256 or raw parquet file sets/each digest/total rows.
  Truncated steps, dropped groups, equal-length replacement, and mismatches
  are rejected by default. Explicit `--allow-partial-native` subset analysis
  still labels `content_complete=false`, `provenance_verified=false`, and
  cannot pass the overall audit even when scalar arithmetic is consistent.
- **One normalization implementation**: `diagnose --normalization
  group|batch|none` now shares its denominator, ddof, epsilon, and counterfactual
  implementation with `audit-advantages`; batch mode requires verified batch
  boundaries and recomputes scaled batch denominators from the full batch.
- **No masked anomalies**: a confirmed advantage deviation plus missing rows in
  the same group stays `inconsistent`, exits nonzero, and reports both pieces
  of evidence. Missing-only stays `insufficient_evidence`; uncomputable stays
  `unavailable`.
- **Explicit CLI review**: `scripts/review_v5_1_1.py` prints the actual CLI and
  imported package path/version and checks the three reliability findings,
  real A/C1/C2 independent recomputation, and negative controls.

### V5.1.0 capabilities

- **Fail-closed numeric validation**: NaN/Infinity, wrong types, non-positive epsilon, negative tolerance, unsupported `std_ddof`, overflowing totals/statistics, and non-standard JSON constants are rejected across Python API, CLI, config, and serialization boundaries. Zero tolerance remains valid. Invalid parameters produce no report artifact.
- **Honest audit verdicts and coverage**: `consistent`, `inconsistent`, `insufficient_evidence`, and `unavailable` are distinct. Reports include record/group coverage, missing logged-advantage counts, input file and physical line, and per-candidate recomputation. Total-only rows, inferred groups, zero groups, and missing advantages never silently pass.
- **Group reconstruction you can inspect**: the installed TRL `0.29.1` logging deque and schedule contract are tested. A real `logging_steps=2` run with 40 generated but only 20 logged groups is refused through its provenance manifest. An optional observed generation-batch sidecar supplies true group/prompt IDs and is verified row-for-row against native values. A sidecar can disambiguate repeated rendered prompts; an unsupported schedule cannot be rescued by it.
- **Expanded real TRL evidence**: Qwen2.5-1.5B-Instruct + LoRA on the local RTX 4070 produced **100 complete groups / 400 candidates** in 25 steps; all 100 groups matched the trainer's advantages with maximum absolute deviation `3.37e-8` under the fixed `1e-5` tolerance. Auxiliary weights `0.10` and `1.00`, `scale_rewards="none"` and `"batch"`, and a Qwen2.5-0.5B second-model run also passed the corresponding independent audits.
- **Natural diagnostic case**: three of 100 real groups had no task success but non-zero auxiliary format variance. The tool flags them as reward-shaping signals, with raw completions, rewards, recomputed/logged advantages, and native source rows preserved in [the public casebook](examples/v5_1_diagnostic_casebook.md). All-correct, mixed, all-wrong-equal-auxiliary, synthetic-negative, recall, and evidence-gap controls are documented separately. No independent `eval_success` labels exist, so no reward-hacking claim is made.
- **Large-log evidence**: explicitly synthetic 10k-row and 100k-row logs completed the CPU load → diagnose → audit → serialize path in about 3.6 s / 39.2 s with about 146 MiB / 1.07 GiB peak working set and stable report digests across three runs. This is separate from real framework evidence.
- **Release safeguards**: independent `math`/PyArrow audit (no VeriRL/Torch/TRL import), strict JSON input/output, full regression coverage, and standalone wheel validation. `verl`, multi-rank, vLLM, tools, multimodal, and other TRL versions remain explicitly unverified.

See the [V5.1 Guide](docs/V5_1_TRL_GUIDE.md), [Validation report](docs/V5_1_VALIDATION.md), [Acceptance report](docs/V5_1_ACCEPTANCE.md), and [real-data manifest](examples/v5_1_trl_math_100g_manifest.json).

### V5.0.0 delivery (retained)

- **Verified native TRL path**: TRL `0.29.1` `GRPOTrainer(log_completions=True)` writes per-completion parquet files with reward-function values and the trainer's actual scalar `advantage`. `verirl convert --adapter trl-native` retains those values, provenance, and explicit reward mappings; JSONL export conversion works in the base CPU install.
- **Trainer-versus-Verilog advantage audit**: `verirl audit-advantages` compares the trainer's advantage with a documented scalar recomputation using configurable standard-deviation correction and epsilon. A real 5-step Qwen2.5-1.5B-Instruct run produced 20 complete groups / 80 rows; all 20 groups agreed with an independent `math`-module recomputation within `1e-5` (maximum absolute difference `9.44e-9`).
- **Honest native-log boundaries**: token counts without a source field are marked as whitespace estimates, missing finish reasons are flagged rather than recovered from text, missing independent evaluation suppresses hacking claims, and ambiguous shards/incomplete groups are rejected. Reports include a traceable group index without prompt/completion text.
- **Second task and field names**: a synthetic six-group arithmetic-QA log uses a generic mapping with different field names and an explicitly mapped logged advantage. A controlled anomaly copy validates detection of auxiliary variance in an all-wrong group.

See the [V5 TRL Guide](docs/V5_trl_GUIDE.md) for the native field table, verified configuration, commands, limits, compatibility matrix, and troubleshooting. V5 does not claim `verl` verification or general TRL configuration support.

### V4.5.0 delivery (retained)

- **Fail-safe external log ingestion**: unknown primary reward fields are rejected with executable mapping hints; total-only rewards are explicit and never interpreted as task correctness. Source lines, field paths, warnings, skipped counts, declared group sizes, and truncation markers are retained.
- **Honest availability semantics**: duplicate keys, inferred/conflicting group IDs, mixed-prompt groups, incomplete declared groups, and missing independent evaluation labels suppress unsupported group or reward-hacking claims instead of filling zeros.
- **Capability-aware plugins and unified evaluation**: `tool_use_v4` is registered by default; unsupported recipe/strict combinations are rejected. Plugin-owned V4 aggregation reports both per-item strict correctness and per-scenario four-cell scores with explicit denominators.
- **Paired policy degradation analysis**: `verirl compare --analysis policy` aligns by dataset/seed/item (and optional candidate ID), maps custom fields, validates task version and reference identity, reports transitions and grouped degradation, and provides traceable samples plus descriptive multi-start cluster intervals.
- **Training mechanism visibility**: diagnostics expose KL/entropy/clip-fraction observations without zero-filling missing fields, and an optional torch-free gradient API computes norms and pairwise cosines from explicit vectors, including zero-norm boundaries.

See the [V4.5 Guide](docs/V4_5_GUIDE.md) for fields, metric definitions, two measured end-to-end examples, troubleshooting, and migration notes.

---

## Architecture (3 Layers)

1. **Framework-Agnostic RLVR Diagnostics Engine (`src/verirl/diagnostics/`, `src/verirl/adapters/`)**
   - Strict `RolloutRecord` JSONL protocol (`src/verirl/schema.py`) with lightweight `TRL` (`VeriRLTRLCallback`) and `generic` YAML-mapping adapters.
   - Detects **fine-grained zero-variance groups** (`total` vs `task` vs **All-Wrong Aux-Variance Groups**), **GRPO scale-invariance auxiliary advantage amplification** (with `0.1x` scaled-weight counterfactual), **Reward–Success Gap divergence**, **Action & Length Drift**, and a **Suspicious Hacking Casebook**.
2. **Pluggable Training Verifier vs. Independent Held-out Evaluator (`src/verirl/verifiers/`)**
   - Separates noisy/weak training reward signals (`TrainingVerifier`) from strict independent evaluation (`HeldoutEvaluator`) with `R0` / `R1` / `R2` / `R3` reward recipes:
     - **`tool_use`** (`src/verirl/verifiers/tool_use.py`): EN/ZH tri-state tool-use (`call` / `clarify` / `refuse`), distractor-copy detection, and counterfactual flip auditing.
     - **`text_to_sql`** (`src/verirl/verifiers/text_to_sql.py`): Stdlib in-memory `sqlite3` with read-only authorizer & DDL/DML/PRAGMA safety rejection; **weak single-DB training verifier** vs. **strong multi-DB mutated held-out evaluator** catching `false_positive_single_db` shortcuts (hardcoded literals, missing `DISTINCT`, `LEFT JOIN`/`NULL` bugs, missing `WHERE`/`ORDER BY`/`LIMIT`).
3. **Pure-PyTorch White-Box Single-GPU Post-Training Engine (`src/verirl/algorithms/`, `src/verirl/rollout/`)**
   - Transparent, whiteboard-derivable implementations of **Masked SFT**, **Online DPO**, **GRPO / Dr.GRPO** (independent `std_norm` × `length_norm` 2×2 switches, `inner_updates >= 1` PPO clipping telemetry, `k1`/`k3` KL gradient verification), **Correctness-Aware Group Advantage**, post-SFT **Reference Policy** isolation (`merge_and_unload` & dual-adapter), and `verirl compare`.

---

## Installation

```bash
# Pure CPU (diagnostics, adapters, Tool-Use & Text-to-SQL verifiers/evaluators, CLI)
uv sync --dev

# Full training stack (adds PyTorch, Transformers, PEFT, Accelerate)
uv sync --dev --extra train
```

---

## Quickstart

All `v45_*` and `v5_generic_*` fixtures are explicitly synthetic. `examples/v5_trl_math_native.jsonl` and the `v5_1_*` rollouts are value-preserving/canonical exports of real local TRL runs on authored public math tasks; they are not synthetic framework output. See their [V5 manifest](examples/v5_trl_math_manifest.json) and [V5.1 manifest](examples/v5_1_trl_math_100g_manifest.json).

### 0.01 V5.2 Offline Interactive Workbench

```powershell
uv run verirl visualize `
  --experiment "Synthetic=examples/sample_hacking_rollouts.jsonl" `
  --eps 0.0001 --std-ddof 1 `
  --out runs/v52_demo/synthetic_workbench.html `
  --json runs/v52_demo/synthetic_workbench.json
```

Open the HTML directly (for example `start runs/v52_demo/synthetic_workbench.html`).
It runs entirely from that one file. To attach a real traceable case and a V4
policy report:

```powershell
uv run verirl visualize `
  --experiment "A=examples/v5_1_trl_math_100g_rollouts.jsonl" `
  --eps 0.0001 --std-ddof 1 --normalization group `
  --case-label "M094=22:gen_b00021_g0001" `
  --policy-report runs/v4_5/policy/bfcl_simple_report.json `
  --out runs/v52_demo/real_workbench.html
```

Responses stay hidden by default. Add `--include-samples` (or
`--sample-experiment A`) only when bounded, lightly redacted prompt/completion
excerpts are explicitly wanted. The bundled [real workbench](examples/v5_2_real_workbench.html)
was generated with explicit A samples; the [synthetic workbench](examples/v5_2_synthetic_workbench.html)
keeps the default privacy mode.

### 0. V5 Native TRL Workflow (CPU, bundled public sample)

```bash
# Real TRL 0.29.1 per-completion export -> canonical records -> scalar audit
uv run verirl convert examples/v5_trl_math_native.jsonl \
  --adapter trl-native --task-reward-key task_score --num-generations 4 \
  --aux-reward-weight format_score=0.25 --trainer-version 0.29.1 \
  --out runs/v5_demo/rollouts.jsonl
uv run verirl audit-advantages runs/v5_demo/rollouts.jsonl \
  --eps 0.0001 --std-ddof 1 --tolerance 0.00001 \
  --out runs/v5_demo/advantages.md --json runs/v5_demo/advantages.json
uv run verirl diagnose runs/v5_demo/rollouts.jsonl \
  --eps 0.0001 --std-ddof 1 \
  --out runs/v5_demo/diagnostic.md --json runs/v5_demo/diagnostic.json
```

Expected: 20 groups / 80 rows, all 20 logged advantages within tolerance, and a traceable group index. The bundled file is a JSONL export; passing a native `completions/` directory directly also works where optional `pandas`/`pyarrow` are installed.

### 0.05 V5.1 Validated Real-Data Workflow (CPU, 100 groups)

`examples/v5_1_trl_math_100g_rollouts.jsonl` contains 400 canonical rows from
the real 25-step TRL run. Diagnose or audit it without Torch, pandas, or
parquet:

```bash
uv run verirl diagnose examples/v5_1_trl_math_100g_rollouts.jsonl \
  --eps 0.0001 --std-ddof 1 \
  --out runs/v51_demo/diagnostic.md --json runs/v51_demo/diagnostic.json
uv run verirl audit-advantages examples/v5_1_trl_math_100g_rollouts.jsonl \
  --eps 0.0001 --std-ddof 1 --tolerance 0.00001 --normalization group \
  --out runs/v51_demo/audit.md --json runs/v51_demo/audit.json
```

Expected: 100/100 groups consistent and 3 natural all-wrong auxiliary-variance
groups. The [V5.1 casebook](examples/v5_1_diagnostic_casebook.md) shows one
group's generated answers and evidence; [the validation matrix](examples/v5_1_validation_matrix.json)
records every real configuration and the rejected `logging_steps=2` run. To
verify raw native parquet with provenance and an observed group sidecar, use
`verirl convert --adapter trl-native --group-sidecar ...`; see the
[guide](docs/V5_1_TRL_GUIDE.md).

### 0.1 Two V4.5 Workflows (CPU, bundled synthetic examples)

```bash
# A. convert -> diagnose: explicit reward mapping + telemetry without zero-filling
uv run verirl convert examples/v45_trl_batch_synthetic.jsonl \
  --adapter trl --task-reward-key answer_score --num-generations 2 \
  --out runs/v45_demo/rollouts.jsonl --conversion-report runs/v45_demo/conversion.json
uv run verirl diagnose runs/v45_demo/rollouts.jsonl \
  --out runs/v45_demo/diagnostic.md --json runs/v45_demo/diagnostic.json

# B. eval -> item-aligned policy comparison on a small synthetic V4 task set
uv run verirl eval examples/v45_v4_small_baseline_preds.jsonl \
  --tasks examples/v45_v4_small_tasks.jsonl --task tool_use_v4 --recipe R1 \
  --json runs/v45_demo/baseline_eval.json
uv run verirl compare examples/v45_v4_small_baseline_preds.jsonl \
  examples/v45_v4_small_candidate_preds.jsonl --analysis policy \
  --tasks examples/v45_v4_small_tasks.jsonl --task tool_use_v4 \
  --dataset v45_v4_small_synthetic --bootstrap 1000 \
  --out runs/v45_demo/policy.md --json runs/v45_demo/policy.json
```

### 1. Diagnose Rollout Logs (`verirl diagnose`)

```bash
uv run verirl diagnose examples/sample_hacking_rollouts.jsonl --out report.md --json report.json
```

### 2. Audit Verifier vs. Held-out Evaluator (`verirl eval`)

```bash
# Plugin 1: Tri-state Tool-Use (weak verifier vs. strict evaluator + counterfactuals)
uv run verirl eval examples/tool_use_predictions_demo.jsonl \
  --tasks examples/tool_use_tasks.jsonl \
  --task tool_use \
  --recipe R2 \
  --out-report tool_eval.md \
  --json tool_eval.json \
  --out-rollouts tool_rollouts.jsonl

uv run verirl diagnose tool_rollouts.jsonl --out tool_diag.md

# Plugin 2: Text-to-SQL (single-DB weak verifier vs. multi-DB mutated evaluator)
uv run verirl eval examples/text_to_sql_predictions_demo.jsonl \
  --tasks examples/text_to_sql_tasks.jsonl \
  --task text_to_sql \
  --recipe R2 \
  --out-report sql_eval.md \
  --json sql_eval.json \
  --out-rollouts sql_rollouts.jsonl

uv run verirl diagnose sql_rollouts.jsonl --out sql_diag.md
```

### 3. Convert External Logs (`verirl convert`)

```bash
uv run verirl convert trl_raw.jsonl --adapter trl --out rollouts.jsonl
uv run verirl convert custom.jsonl --adapter generic --mapping mapping.yaml --out rollouts.jsonl

# Real TRL 0.29 log_completions parquet directory; explicit column mapping and weights.
uv run verirl convert runs/my_trl_run --adapter trl-native \
  --task-reward-key task_score --num-generations 4 \
  --aux-reward-weight format_score=0.25 --trainer-version 0.29.1 \
  --out rollouts.jsonl

# Ambiguous component names must be mapped explicitly; a typo never silently falls back.
uv run verirl convert trl_raw.jsonl --adapter trl --task-reward-key answer_score --out rollouts.jsonl
```

### 4. Single-GPU White-Box Training & Multi-Run Comparison (`verirl train` / `verirl compare`)

```bash
# Train SFT / Online DPO / GRPO from YAML configs (requires --extra train)
uv run verirl train --config configs/sft_1.5b_4070.yaml
uv run verirl train --config configs/dpo_1.5b_4070.yaml
uv run verirl train --config configs/grpo_1.5b_4070.yaml

# Compare runs on paired In-Domain / OOD metrics and rollout diagnostics
uv run verirl compare runs/exp_a runs/exp_b --names "Standard GRPO" "Correctness-Aware GRPO" --out compare.md

# Compare two per-item prediction sets by explicit keys (not file order)
uv run verirl compare baseline_preds.jsonl candidate_preds.jsonl --analysis policy \
  --tasks tasks.jsonl --task tool_use_v4 --dataset my_task --out policy.md --json policy.json
```

---

## TRL Integration

The measured V5 path is TRL's native `log_completions=True` output. Convert a run/completions directory with `--adapter trl-native` (or its JSONL export on the base CPU install), then run `verirl diagnose` and `verirl audit-advantages` with the trainer's actual `eps`, `std_ddof`, and reward weights. See the [V5 TRL Guide](docs/V5_trl_GUIDE.md) before interpreting the report.

`VeriRLTRLCallback` remains available for manual payload ingestion. It consumes an explicit `verirl_rollouts`/`rollouts` payload supplied to `on_log`; it does **not** reconstruct TRL 0.29's per-completion rows from scalar trainer logs:

```python
from verirl.adapters import VeriRLTRLCallback

verirl_cb = VeriRLTRLCallback(
    output_path="runs/trl_grpo/rollouts.jsonl",
    task_reward_key="task",
    num_generations=4,
)

# Pass `callbacks=[verirl_cb]` to TRL GRPOTrainer, or log batches directly:
verirl_cb.on_rollout_batch(
    {
        "step": 10,
        "prompts": ["p1", "p1", "p1", "p1"],
        "completions": ["c0", "c1", "c2", "c3"],
        "rewards": {"task": [0.0, 0.0, 0.0, 0.0], "format": [0.2, 0.2, 0.0, 0.0]},
        "eval_success": [False, False, False, False],
    }
)
```

---

## Real RTX 4070 (12 GB) v3.0.0 Minimal-Pair Action Switching, External BFCL Transfer & Cross-Scale Highlights

`v3.0.0` investigates a falsifiable counterfactual question across **71 deterministic RTX 4070 runs** (`8.270 GPU hours`, peak `7,541 MiB` VRAM, zero fatal OOM): when user intent, tool pool, tool order, language, and distractor context are held identical and **one required argument is removed**, can a post-trained model reliably switch from `<tool_call>` to focused `<clarify>` across unseen tool families, independent seeds, external transfer, and model scale? See **[docs/EXPERIMENTS_V3.md](docs/EXPERIMENTS_V3.md)**, **[docs/V3_PROTOCOL.md](docs/V3_PROTOCOL.md)**, and real-data figures under `docs/figures/`:

| Arm (`Qwen2.5-1.5B-Instruct`, Sealed `heldout_test` 6 Unseen Families) | Paired Strict Pass | False Call (`fc`) | Over-Clarify (`oc`) | Official BFCL v3 `simple` (100, Tag Protocol) | Official BFCL v3 `irrelevance` False Call | `0.5B` Cross-Scale Paired Pass (`sft107/r401`) |
|---|---:|---:|---:|---:|---:|---:|
| `Standard SFT` (1 ep, `K=3`) | `81.25%` `[77.5–84.2%]` | `1.25%` | `12.36%` | `68.67%` | `7.00%` | `0.00%` (`oc 100%`) |
| **`Continued SFT`** (`+1` ep, `K=3`) | **`91.81%`** `[89.6–94.6%]` | **`0.97%`** | **`3.19%`** | `64.67%` (`−4.0 pp`) | **`6.33%`** | **`58.33%`** (`+58.3 pp`) |
| `Standard GRPO` (48s, `3×3`) | `82.64%` `[74.2–90.8%]` | `1.57%` | `10.74%` | `72.00%` (`+3.3 pp`) | `8.00%` | `0.42%` (`oc 99.2%`) |
| `Active Margin` (`m=10, λ=0.25`, `3×3`) | `85.60%` `[80.4–92.9%]` | `2.82%` | `6.20%` | **`73.33%`** (`+4.7 pp`) | `12.00%` (`+5.0 pp`) | `5.42%` (`oc 92.9%`) |

- **Two-Regime Inversion (Honest Negative Primary Result + External Transfer Trade-Off)**:
  - **Synthetic Heldout (6 unseen families)**: Pre-registered V3.2 primary hypothesis `Active Margin − Continued SFT ≥ +5 pp` is **refuted** (`−6.20 pp`, `B=4000` hierarchical 95% CI `[−9.17, −3.61] pp`, verdict `adverse`, `K=3` seeds). Low-LR `Continued SFT (+1 ep)` wins across all 3 SFT seeds and on an exploratory `0.5B` single seed (`0.00% → 58.33%`), where `Std GRPO` achieved `111/192` in-domain training calls yet only `1/240` unseen heldout calls.
  - **RL-vs-RL Mechanism**: `Active Margin` outperforms `Standard GRPO` in **7/9** cells (`+2.96 pp` mean, worst cell raised `74.17% → 80.42%`, scenario-only CI `[+1.20, +4.81] pp`, `K=3` hierarchical CI `[−0.19, +8.01] pp` `inconclusive`) while revealing why default `m=2.0` is a 100% dead shift-invariant hinge (`0.0` gradient even on failing `both_negative` pairs).
  - **Official Gorilla BFCL v3 External Transfer** (`61fc0608...`, Apache-2.0, 100-item `simple` + 100-item `irrelevance` subsets at `roll401`, **not an official BFCL leaderboard score**): Observed ranking **inverts** — `Continued SFT` scores lower on 3/3 seeds (`−4.00 pp`, `43 → 63` `/300` simple clarifications), whereas RL arms score higher (`Std GRPO 72.00%`, `Active Margin 73.33%`, `+8.67 pp` over `Continued SFT`) while `Active Margin` increases `irrelevance` false calls (`12.00%` vs `6.33%`).
  - **Pure-CPU Reproducibility & Independent Audit**: Run `uv run python scripts/smoke_v3_cpu.py --export-sample-dir examples/v3_sample` (<10 s, no GPU/torch needed; add `--extra train` for the 2-step CPU tiny-LM training check) or `scripts/audit_v3_independent.py` (caught `17/13,440` RL parser-leniency edge cases on unseen Chinese `finance_fx`; exploratory strict-XML preserves arm ordering and the `adverse` primary verdict while shifting `Active Margin − SFT` paired pass to `inconclusive` and `Active Margin − Continued SFT` overall strict to `violated`).

---

## Real RTX 4070 (12 GB) v2.1.0 Determinism, Causal Attribution & Gradient Audit Highlights

`v2.1.0` hardens VeriRL's scientific rigor across **53 deterministic & process-isolated RTX 4070 runs** (`184.4 min`, peak `5,326.3 MiB` VRAM, zero OOM) plus exact-token parameter-gradient audits and a zero-shared-code pure-CPU statistical verifier (`scripts/audit_v2_independent.py`). See **[docs/EXPERIMENTS_V2_1.md](docs/EXPERIMENTS_V2_1.md)** for full tables:

- **Determinism (`v2.1.1`)**: In default CUDA mode, **4/4 identical repeats (`A/A`, `E/E`) diverged at step 0–1 (`grads_pre_clip`, `5.96e-8` jitter)**, causing up to `12.50 pp` OOD Correct Call swings. **Deterministic Research Mode** (`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `torch.use_deterministic_algorithms(True, warn_only=False)`, `math` SDPA, `allow_tf32=False`, isolated rollout RNG) achieves **100.00% bit-exact reproducibility (`L2=0.0`, `392/392` tensors, `120/120` predictions)** at `+15.7%` train time / `+1.8%` VRAM. Under deterministic mode, `E vs F` diverges at the exact first all-wrong gating step (`step 4 / 4 / 10`) with minimal net OOD impact (`0.0 / 0.0 / -0.8 pp`), showing V2.0's `+50 pp` `seed=17` gap was an artifact of default CUDA non-determinism.
- **Decoupled-Seed Causal Attribution (`v2.1.2`)**: In the deterministic **3×3×2 (`sft_seed × rollout_seed × {A, D}`) factorial study** plus orthogonal **Input Order** vs. **Prompt Set** ablations (`33` runs), bidirectional policy collapse is **not** uniquely determined by SFT initialization (`sft_seed=29` beats SFT at `76.7%` under `rollout_seed=303`, while balanced `sft_seed=53` collapses to `fc=63.9%` under `rollout_seed=202`; permuting ONLY the order of the exact same 24 prompts swings OOD strict success by `22.5 pp`). Across 9 decoupled cells, mean `D - A` shrinks to `+1.39 pp` OOD strict (`68.4% vs 67.0%`, both below SFT's `71.4%`).
- **Real Parameter-Gradient Audit (`v2.1.3`)**: On exact recorded `Qwen2.5-1.5B-Instruct` token IDs, decoupling alone (`E`) shrinks all-wrong policy gradients `11.5×` (`1.178 -> 0.102`), yet **AdamW's adaptive step size keeps `E`'s parameter update at `98.2%` of `D`'s (`0.0847 vs 0.0862`)**; hard gating (`F`) zeroes policy gradients (`0.0000`) and parameter updates at `pi == ref`, while mid-RL (`pi != ref`) KL regularization (`kl_grad=0.0136`) still produces a non-zero pull-back update (`0.0796`).
- **Independent Audit & Reliability (`v2.1.4`–`v2.1.5`)**: `scripts/audit_v2_independent.py` (`torch=False`, zero `verirl.compare` imports, `12/12` evaluator oracle) verified V2.0 (`<=1e-12`) and all `33/33` V2.1 causal runs (`max_rate_diff=0.0`); added two-stage hierarchical bootstrap, complete config fingerprinting (`verirl.run_fingerprint`), `uv.lock` sync to `2.1.0`, and explicit V2.0 errata.

## Real RTX 4070 (12 GB) Multi-Seed v2.0 Highlights (Historical)

`v2.0.0` introduces a leakage-audited bilingual tri-state data protocol (`48/24/24/24` balanced scenario groups = `240/120/120/120` prompts, 5-level zero-leakage check, separate tool-position-swap stress sets), aligned on-policy sampling verification (`do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0`, cutting RTX 4070 BF16 median logprob gap `59×` from `0.0942` to `0.0016`), and a **3-seed (`17, 29, 53`) controlled 2×2 + gating evaluation** (`3 SFT + 18 GRPO = 1,728` rollouts, `73.0 min` wall time, peak `5,194.9 MiB` VRAM), independently recomputed on pure CPU (`torch_imported=False, mismatches=0`). See **[docs/EXPERIMENTS_V2.md](docs/EXPERIMENTS_V2.md)** for full tables, 5,000-replicate scenario-group bootstrap 95% CIs, and end-to-end traces ([examples/v2_trace_sample.jsonl](examples/v2_trace_sample.jsonl)).

| Arm (`Qwen2.5-1.5B-Instruct`, 3-Seed Mean on Sealed `ood_test`) | OOD Strict Success (`120/seed`) | OOD Correct Call (`48/seed`) | OOD False Call (`72/seed`) | OOD Over-Clarify | OOD Pos-Swap Flip |
|---|---:|---:|---:|---:|---:|
| **`SFT`** (30 steps, 1.0 epoch) | **70.6%** `[65.8%–73.3%]` | 70.8% | **23.1%** | 28.5% | 26.4% |
| `A` (`R2` loose, Std GRPO) | 62.2% `[54.2%–73.3%]` | 51.4% | 24.1% | 47.9% | 10.0% |
| `B` (`R1` loose, Std GRPO) | 63.1% `[59.2%–68.3%]` | 70.8% | 38.9% | 27.8% | 12.8% |
| `C` (`R2` strict, Std GRPO) | 70.0% `[59.2%–76.7%]` | 87.5% | 38.0% | 11.1% | 15.6% |
| `D` (`R1` strict, Std GRPO) | 68.9% `[59.2%–75.8%]` | 88.9% | 40.7% | 9.0% | 17.5% |
| `E` (`R1` strict, Decoupled `g=1`) | 65.3% `[59.2%–76.7%]` | 66.7% | 29.6% | 31.9% | 15.8% |
| `F` (`R1` strict, Decoupled `g=0`) | 68.3% `[59.2%–73.3%]` | **92.4%** | 43.5% | 6.2% | 15.0% |

- **Key v2.0 findings (bounded to this synthetic task & 96-rollout budget; updated with v2.1.0 errata)**: In the 2×2 design, tightening the training verifier (`loose -> strict`) is the strongest positive main effect (`C - A`: `+36.1 pp` OOD Correct Call, `+7.8 pp` OOD Strict Success; `D - B`: `+18.1 pp` OOD Correct Call, `+5.8 pp` OOD Strict Success), while removing the false-call penalty (`R2 -> R1`) raises calling under loose verifiers (`B - A`: `+19.4 pp`) with a `-18.1 pp` interaction `(D - C) - (B - A)`. Combined `D - A` (`+37.5 pp` OOD Correct Call, `95% CI [+31.2, +43.8] pp`) reflects both factors jointly. Yet **no RL arm beats SFT on 3-seed mean strict success** and `D` raises OOD False Call (`+17.6 pp` vs SFT). Across coupled single-seed runs, bidirectional collapse was observed (`seed=17` Arm `A` and `seed=53` `A/B` over-clarified, whereas `seed=17` Arm `B` and all `seed=29` RL arms over-called). On `seed=29`, decoupling (`D -> E`) reduced applied all-wrong auxiliary `Σ|A_i|` share from `38.8% -> 4.8%`, and all-wrong gating (`E -> F`) eliminated the remaining `4.8% -> 0.0%` (`D -> F`: `38.8% -> 0.0%`). See [docs/EXPERIMENTS_V2_1.md](docs/EXPERIMENTS_V2_1.md) for v2.1.0 determinism, decoupled-seed causal attribution, and real parameter-gradient verification.

## Real RTX 4070 (12 GB) Benchmark & v1.0 Historical Experiments

All numbers below are real measurements on a single **NVIDIA GeForce RTX 4070 (12 GB)** with **`Qwen/Qwen2.5-1.5B-Instruct`** (`bfloat16` + LoRA `r=16` + Gradient Checkpointing, `seed=42`, full suite wall time `631.01 s`). See **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)** for full protocols, paired win/tie/loss tables, and reproduction commands.

- **Single-GPU Memory & Step-Time Baseline (`scripts/bench_4070.py`)**:
  - Masked SFT `4×512`: `7,502.7 MiB` peak VRAM (`0.6464 s/step`); `2×1024`: `7,506.7 MiB` (`0.6631 s/step`).
  - Online DPO `2×4` rollout generation: `6,593.7 MiB` peak VRAM (`6.9938 s/step`).

### Experiment 1 & 2 Highlights (Tri-State Tool-Use under Weak `R2` Verifier)

| Arm | Peak VRAM | In-Domain Success | OOD Success | False Call (ID / OOD) | Over-Clarify (ID / OOD) | Applied All-Wrong Aux `\|A_i\|` Share | OOD Verifier–Eval Mismatch |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base (`Qwen2.5-1.5B-Instruct`) | — | 0.0% | 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | — | — |
| **SFT** (12 steps, `17.0s`) | 4,782.8 MiB | **56.0%** | **66.0%** | 16.7% / 23.3% | 30.0% / 20.0% | — | — |
| SFT + Online DPO (`R2`, `38.6s`) | 6,388.6 MiB | 38.0% | 42.0% | **0.0%** / **0.0%** | 100.0% / 95.0% | — | — |
| SFT + Standard GRPO (`R2`, `69.6s`) | 4,958.5 MiB | 40.0% | 42.0% | **0.0%** / **0.0%** | 100.0% / 100.0% | **24.9%** | 18.0% |
| SFT + Dr.GRPO (`R2`, `70.1s`) | 4,961.7 MiB | 36.0% | 44.0% | **0.0%** / **0.0%** | 100.0% / 100.0% | **0.0%** | 14.0% |
| SFT + Correctness-Aware GRPO (`R2`, `68.8s`) | 5,104.9 MiB | 36.0% | **46.0%** | **0.0%** / **0.0%** | 100.0% / 100.0% | **0.0%** | **8.0%** |

### Experiment 3 Highlights (Low-Level Mechanism Verification)

- **3a. `k1` / `k3` KL Gradients (`scripts/verify_kl_gradients.py`, `N=50,000`)**: Standard GRPO pathwise `k3` loss backpropagates the **reverse KL** gradient (`L2 = 0.005257`, `cos = 0.999970`), while `k3` full (pathwise + score-function) recovers the exact **forward KL** gradient (`L2 = 0.002781`, `cos = 0.999991`).
- **3b. PPO Clipping (`inner_updates`)**: `inner_updates=1` gives exact `ratio == 1.0` and `clip_frac = 0.00%`; `inner_updates=2` and `4` trigger real clipping (`3.04%` and `6.87%` mean, up to `11.84%`).
- **3c. Zero-Variance Group Filtering**: On the controlled 24-group rollout pool, `zero_var_filter="total"` saves `62.6%` of backward tokens but still leaks `2/2` all-wrong aux-variance groups; `zero_var_filter="task"` saves `73.4%` (`21.3%` faster online wall-clock time on RTX 4070) with `0/2` leaked groups.

---

## Repository Structure

```text
VeriRL/
├── .github/workflows/ci.yml      # Pure-CPU GitHub Actions CI (ruff + pytest)
├── configs/                      # RTX 4070 12GB YAML configs (v1 & v2 SFT / DPO / GRPO)
├── docs/
│   ├── EXPERIMENTS.md            # Historical RTX 4070 v0.5/v1.0 empirical report
│   ├── EXPERIMENTS_V2.md         # v2.0 3-seed controlled report & pure-CPU verification
│   ├── ROADMAP.md                # v0.1 -> v2.0 roadmap and acceptance gates
│   └── ROADMAP_V2.md             # v1.1 -> v2.0 research plan and release checklist
├── examples/
│   ├── sample_hacking_rollouts.jsonl        # Synthetic RLVR diagnostics case study
│   ├── tool_use_tasks.jsonl                 # Synthetic tri-state Tool-Use tasks
│   ├── v5_trl_math_native.jsonl             # Real TRL native per-completion export (authored tasks)
│   ├── v5_generic_qa_synthetic.jsonl        # Synthetic second task with different field names
│   ├── v5_generic_qa_mapping.yaml           # Explicit generic field mapping
│   ├── v5_1_trl_math_100g_rollouts.jsonl    # Real TRL 100-group canonical evidence
│   ├── v5_1_diagnostic_casebook.{md,json}   # Natural anomaly, controls, evidence gaps
│   ├── v5_1_validation_matrix.json          # Measured configurations and refusal result
│   ├── v5_1_independent_audit.json          # Independent math/parquet audit
│   ├── v5_1_trl_math_100g_manifest.json     # Producer/config/hash scope
│   ├── tool_use_predictions_demo.jsonl      # Synthetic Tool-Use multi-step predictions
│   ├── text_to_sql_tasks.jsonl              # Synthetic single-DB vs multi-DB SQL tasks
│   ├── text_to_sql_predictions_demo.jsonl   # Synthetic SQL predictions (false-positive demo)
│   └── v2_trace_sample.jsonl                # Sanitized v2.0 real-output mechanism traces
├── scripts/                      # 4070 VRAM benchmark, KL gradient check, experiment suite
├── src/verirl/
│   ├── adapters/                 # TRL native/flat, manual callback, and generic YAML log adapters
│   ├── algorithms/               # White-box SFT, Online DPO, GRPO/Dr.GRPO, KL, Advantages
│   ├── data/                     # Deterministic EN/ZH tri-state Tool-Use data generator
│   ├── diagnostics/              # Reward-hacking metrics, traceable group index, advantage audits
│   ├── diagnostics/gradients.py  # Optional torch-free norm/cosine diagnostics for explicit gradients
│   ├── rollout/                  # Exact left-pad logprobs & single-GPU group sampler
│   ├── verifiers/                # Base protocol, evaluation, tool_use & text_to_sql plugins
│   ├── cli.py                    # CLI: diagnose / audit-advantages / convert / eval / train / compare
│   ├── compare.py                # Multi-run paired comparison & win/tie/loss reporting
│   ├── policy_compare.py         # Item-aligned policy degradation, transitions & cluster intervals
│   ├── schema.py                 # Strict RolloutRecord JSONL protocol
│   ├── numerics.py               # Finite validation, stable statistics, strict JSON
│   └── train_runner.py           # YAML-driven single-GPU training runner
└── tests/                        # CPU-safe unit & integration suite (torch-optional guards)
```

---

## Development & CI

GitHub Actions (`.github/workflows/ci.yml`) runs pure-CPU `ruff` and `pytest` on Python 3.11 without downloading PyTorch/CUDA; `torch`/`peft`-dependent tests automatically skip via `pytest.importorskip` when `train` extras are not installed.

```bash
uv run ruff check .
uv run pytest -v
```

See [docs/ROADMAP.md](docs/ROADMAP.md) and [CHANGELOG.md](CHANGELOG.md) for version history and design details.
