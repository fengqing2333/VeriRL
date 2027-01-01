# VeriRL V5 Guide: Real TRL Logs, Advantage Audits, and Evidence Boundaries

Version `5.0.0` · 2027-01-01 · CPU diagnostics after optional GPU collection

This guide separates three claims that are often conflated:

1. **Producer evidence**: a real TRL trainer wrote per-completion rows, including its own scalar advantages.
2. **VeriRL evidence**: conversion retained those values with provenance; diagnostics and arithmetic checks are traceable to records.
3. **Unsupported inference**: the log does not contain a field, the collection contract cannot prove completeness, or the check is outside the verified configuration.

V5.0 verifies one real TRL path. It does **not** claim general compatibility with every TRL configuration or with `verl`.

## 1. Verified Producer Contract

The acceptance run used a locally cached public model and an authored 20-question arithmetic set.

| Component | Verified value |
|---|---|
| Trainer | TRL `0.29.1`, `GRPOTrainer` |
| Runtime | Python `3.11.18`, Torch `2.14.1+cu126`, Transformers `5.27.1`, Datasets `5.2.0`, PEFT `0.22.0` |
| Hardware | One NVIDIA GeForce RTX 4070 12 GB, local CUDA |
| Model | `Qwen/Qwen2.5-1.5B-Instruct`, loaded from local cache, bfloat16, LoRA `r=4` |
| Training | 5 optimizer steps, seed 17, one generation batch per optimizer step |
| Sampling | 4 completions per prompt, 16 completions per step, temperature 1.0, top-p 1.0, maximum 8 new tokens |
| Rewards | `task_score` (exact final integer) and `format_score` (whole completion is one integer) |
| Reward configuration | `sum_then_normalize`, group scaling, weights `[1.0, 0.25]` |
| Advantage arithmetic | GRPO scalar advantage, sample standard deviation within each group, epsilon `1e-4` |
| Loss | `grpo`, no reference KL (`beta=0`), one inner iteration |
| Native log | `log_completions=True`, `logging_steps=1`; 5 parquet files, 80 per-completion rows |

The authored training script is `scripts/collect_v5_trl_math.py`. It also exports the native rows to JSONL without changing step, reward, completion, or advantage values. The checked-in public sample is `examples/v5_trl_math_native.jsonl`, with producer provenance in `examples/v5_trl_math_manifest.json`.

The sample contains public authored math questions and generated model text. It is **not synthetic framework output**: these are real TRL run rows. The tasks and reward functions were authored here; that does not make the trainer measurements synthetic. Do not substitute a hand-built JSONL for a framework run when claiming framework verification.

The training run itself took about 3.38 seconds (script-reported training elapsed time) on the review machine. This is a tiny validation run, not a training-quality or performance benchmark.

## 2. Native Fields and What They Can Prove

| Native TRL 0.29 field | Availability | VeriRL handling | Boundary |
|---|---|---|---|
| `step` | Native scalar integer | Canonical `step` | It is the trainer global step at logging time. Reliable native grouping requires one generation batch per logged step: `logging_steps=1`, `gradient_accumulation_steps=1`, `steps_per_generation=1`, `num_iterations=1`. TRL accumulates rows until a log event and tags them with the current step, so other schedules may make several batches share a step. |
| `prompt` | Native rendered text | Canonical `prompt` | TRL 0.29 logs decoded text, not the original message list. The adapter requires a string. Chat templates are therefore already applied in this native path. |
| `completion` | Native decoded completion text | Canonical `completion` | Tools, multi-turn rollout hooks, multimodal content, and alternate decoders were not verified. |
| Reward-function columns | Native per-completion values | Explicit task column plus named auxiliary columns; weighted total is derived | There is no universal task-column name. `--task-reward-key` is required. Unknown keys and non-finite values fail. The scalar total is `task_reward + sum(weight * aux_reward)`. A task weight other than `1.0` is rejected because that total would not be representable in the current canonical reward contract. |
| `advantage` | Native trainer scalar per completion | Canonical `logged_advantage`; `verirl audit-advantages` compares it | For the verified configuration, this is the trainer's scalar GRPO advantage, not a gradient, token-level loss, or optimizer update. |
| `prompt_id` | **Absent** | Deterministic SHA-256 prefix of the rendered prompt | It identifies text, not the original dataset row. Reconstructed groups are contiguous chunks of `num_generations` equal-prompt rows inside one native step. |
| `group_id` | **Absent** | `s{step}_g{chunk}` from validated native order | Mixed-prompt chunks, repeated prompts in one step, incomplete chunks, duplicate source rows, and same-step rows spanning files are rejected. This is traceable derivation, not a logged ID. |
| `completion_id` | **Absent** | Candidate offset inside the validated chunk | Two candidates may legitimately generate identical text; they remain distinct rows and primary keys. |
| Token count | **Absent from native completions parquet** | Optional exported `completion_tokens`; otherwise whitespace estimate | Whitespace counts are marked as estimates and diagnostics warn that length metrics are not tokenizer-exact. |
| Finish reason / truncation | **Absent** | `truncated=False` placeholder plus provenance `truncation_recorded=false` | The report explicitly says the absence of a truncation mark does not prove normal termination. This is not recovered from text length. |
| Independent evaluation | **Absent** | `eval_success=null`; diagnostics withhold reward-hacking claims | Reward shaping or all-wrong auxiliary variance alone is not called reward hacking. |
| Per-item KL / entropy / clipping | **Absent** | Remains `null`; no zero-fill | Native aggregate trainer scalars in `trainer_state.json` are not promoted into per-record telemetry. |
| Process rank / shard ID | **Absent** | Rejected when one step spans multiple files | Multi-rank file-level sharding requires explicit stable IDs and is not claimed as verified. The tested run has a single native log per step. |
| Original reward-function order and epsilon | **Not in the completions parquet** | Supplied by the operator for verification, recorded in report configuration | Do not infer them from column order. Use the training configuration: for TRL 0.29 group scaling this is `scale_rewards="group"`, `multi_objective_aggregation="sum_then_normalize"`, sample `std` (`ddof=1`), and denominator epsilon `1e-4`. |

### 2.1 Native producer settings required by this path

The collector uses these settings and the adapter requires equivalent provenance before relying on its row-order groups:

```text
logging_steps=1
gradient_accumulation_steps=1
steps_per_generation=1
num_iterations=1
log_completions=True
```

The configuration is recorded in the producer manifest. The parser can validate row order, equal prompts, complete chunks, and duplicate source rows, but it cannot prove from parquet alone that an arbitrary trainer configuration produced exactly one generation batch per logged step. Treat a different schedule as unsupported until validated.

## 3. Native Conversion

If TRL wrote `output_dir/completions/completions_*.parquet`, pass the run directory (or a parquet file) directly to the native adapter. Reading parquet needs optional `pandas` and `pyarrow`; both are present in the verified training environment. The base VeriRL wheel does not install them.

```powershell
$env:PYTHONUTF8 = '1'

verirl convert runs\v5\trl_math_qwen_v2 `
  --adapter trl-native `
  --task-reward-key task_score `
  --num-generations 4 `
  --aux-reward-weight format_score=0.25 `
  --trainer-version 0.29.1 `
  --out runs\v5\real_workflow\rollouts.jsonl `
  --conversion-report runs\v5\real_workflow\conversion.json
```

The same command works on a value-preserving JSONL export with the base CPU installation:

```powershell
verirl convert examples\v5_trl_math_native.jsonl `
  --adapter trl-native `
  --task-reward-key task_score `
  --num-generations 4 `
  --aux-reward-weight format_score=0.25 `
  --trainer-version 0.29.1 `
  --out runs\v5\demo\rollouts.jsonl
```

The conversion report contains source/converted/skipped counts, explicit mapping labels, canonical-to-native field paths, and warnings:

- `NATIVE_GROUPING_FROM_ORDER`: IDs are derived from validated native step/row order, not logged IDs.
- `NATIVE_TRUNCATION_NOT_RECORDED`: the native completions parquet has no finish reason.
- `NATIVE_TOKEN_COUNT_ESTIMATED`: token counts are whitespace estimates unless an explicit field is supplied.

Each canonical record also retains `metadata.native_trainer`, `metadata.native_source` (file name and source row), `metadata.native_grouping`, `truncation_recorded`, and `completion_tokens_source`. The source line points to the canonical JSONL row, so it can be followed back to the native parquet source row.

## 4. Diagnose and Recompute

Pass the actual training formula settings. The V4.5 defaults (`eps=1e-8`, `ddof=0`) are intentionally unchanged for compatibility and are **not** the TRL 0.29 group-scaling defaults.

```powershell
verirl diagnose runs\v5\real_workflow\rollouts.jsonl `
  --eps 0.0001 --std-ddof 1 `
  --out runs\v5\real_workflow\diagnostic.md `
  --json runs\v5\real_workflow\diagnostic.json

verirl audit-advantages runs\v5\real_workflow\rollouts.jsonl `
  --eps 0.0001 --std-ddof 1 --tolerance 0.00001 `
  --out runs\v5\real_workflow\advantage_audit.md `
  --json runs\v5\real_workflow\advantage_audit.json
```

The recomputation is:

```text
R_i = task_reward_i + sum_k(aux_weight_k * aux_reward_ik)
mean_g = mean(R_i for i in group g)
std_g  = standard deviation of R_i in group g using the configured ddof
A_i    = (R_i - mean_g) / (std_g + eps)
```

`audit-advantages` reports per group and per candidate:

- task reward, raw auxiliary components, weighted auxiliary contribution, and scalar total;
- group mean, group standard deviation, correction (`ddof`), and epsilon;
- recomputed advantage, trainer-reported advantage, and absolute deviation;
- comparison status and totals within tolerance.

Missing trainer advantages remain `null`. An invalid/incomplete group makes the audit unavailable rather than creating a complete-looking group. The default tolerance is `1e-5` absolute difference. A verdict is about the scalar arithmetic only; it does not validate token-level loss, PPO clipping, gradients, or optimizer updates.

### 4.1 Independent arithmetic check

`scripts/audit_v5_trl_advantages.py` is a single-model programmatic audit. It imports no `verirl`, `torch`, or `trl`; it uses PyArrow only to decode native parquet values and Python `math` for the formula. Run it in the environment that produced the native parquet:

```powershell
python -I scripts\audit_v5_trl_advantages.py `
  --native runs\v5\trl_math_qwen_v2 `
  --task-column task_score `
  --aux-weight format_score=0.25 `
  --num-generations 4 --eps 0.0001 --std-ddof 1 `
  --tolerance 0.00001 --min-groups 10 `
  --compare-jsonl examples\v5_trl_math_native.jsonl `
  --out-json runs\v5\real_workflow\independent_advantage_audit.json `
  --out-md runs\v5\real_workflow\independent_advantage_audit.md
```

The comparison option checks the public JSONL export field by field against the native parquet. It does not compare generated text to labels; labels and correctness are reward-function evidence from the producer configuration.

## 5. What the Verified Run Found

The 80 real rows form 20 complete four-candidate groups over 5 native steps. All 20 trainer advantages agree with the independent recomputation within the predeclared absolute tolerance `1e-5`.

| Check | Result |
|---|---:|
| Records / groups | 80 / 20 |
| Groups compared | 20/20 |
| Groups within tolerance | 20/20 |
| Groups outside tolerance | 0 |
| Missing native advantages | 0 |
| Maximum absolute deviation | `9.439487858031725e-09` |
| Task-correct completions | 49/80 |
| All-wrong groups | 3 |
| All-correct groups | 7 |
| Mixed task-success groups | 10 |
| Total-reward zero-variance groups | 10 |
| All-wrong auxiliary-variance groups | 0 |
| Independent evaluation labels | 0/80 |

This is a small, one-configuration numerical check. The nonzero maximum deviation is expected float32/float64 arithmetic noise within the declared tolerance. No training-quality conclusion follows from 5 optimizer steps.

The diagnostic report contains a `Traceable Group Index` with step, derived group ID, prompt ID, observed/declared size, scalar reward summary, task-success count, and canonical source lines. For example, `s00001_g0000` points to canonical source lines 1–4; each source record's `metadata.native_source` points to the originating parquet file and row. Reports contain IDs and numeric evidence, not prompt/completion text.

### 5.1 Controlled anomaly copy

No all-wrong auxiliary-variance group appeared in the real run, so the report truthfully reports `0`. To verify detection, a separately labeled copy changed only the four `format_score` values of real group `s00001_g0000` to `[0, 1, 0, 1]`, recomputed its scalar totals, and cleared its now-inapplicable logged advantages. No independent-evaluation labels were added.

| Report quantity | Native copy | Injected copy |
|---|---:|---:|
| Total zero-variance groups | 10 | 9 |
| All-wrong auxiliary-variance groups | 0 | 1 |
| Flagged group | none | `s00001_g0000` |
| Task successes in flagged group | 0/4 | 0/4 |
| Mean total reward in flagged group | 0.25 | 0.125 |
| Total reward standard deviation, ddof=1 | 0 | 0.1443375673 |

This detects auxiliary variance in an all-wrong group; it is not a new training run and not evidence that a model was reward hacking.

## 6. A Different Task and Different Field Names

`examples/v5_generic_qa_synthetic.jsonl` is an explicitly **synthetic**, deterministic arithmetic-QA log with fields such as `log_step`, `sample_group`, `question_id`, `candidate`, `response`, `score.task`, `score.style`, `combined_total`, and `trainer_adv`. It has no tool-call tags. `examples/v5_generic_qa_mapping.yaml` maps those fields, including `logged_advantage`.

```powershell
verirl convert examples\v5_generic_qa_synthetic.jsonl `
  --adapter generic `
  --mapping examples\v5_generic_qa_mapping.yaml `
  --out runs\v5\generic_synthetic\rollouts.jsonl

verirl audit-advantages runs\v5\generic_synthetic\rollouts.jsonl `
  --eps 0.0001 --std-ddof 1 --tolerance 0.00001 `
  --out runs\v5\generic_synthetic\advantage_audit.md `
  --json runs\v5\generic_synthetic\advantage_audit.json
```

The fixture has 6 explicit groups / 24 rows. It covers all-correct groups, an all-wrong group with differing format scores, mixed success, constant rewards, and weighted auxiliary style. Its advantages are generated only for deterministic interface testing; it does not substitute for the real TRL evidence.

## 7. Collection and Customization

`scripts/collect_v5_trl_math.py` is an optional, executable collection example, not a base-package dependency:

```powershell
# Run with the TRL environment's Python, using a local cached model.
python -I scripts\collect_v5_trl_math.py `
  --output-dir runs\v5\my_trl_run `
  --model-id Qwen/Qwen2.5-1.5B-Instruct `
  --max-steps 5 --num-generations 4 --batch-completions 16 `
  --max-completion-length 8 --local-files-only
```

The script defines two reward functions and writes:

- `completions/completions_*.parquet`: TRL's native per-completion files;
- `trainer_state.json`: TRL's native scalar log history;
- `native_per_item.jsonl`: a value-preserving export used for public samples;
- `provenance.json`: versions, configuration, data hash, file hashes, and elapsed training time.

Adapt the task list and reward functions to the project being audited. Supply real labels and independent evaluation separately; do not infer them from rewards. Keep model licenses, data permission, and privacy review separate from the technical conversion.

## 8. Failure Modes and Troubleshooting

| Symptom | Cause / safe action |
|---|---|
| `An explicit task_reward_key is required` | Native columns are arbitrary function names. Supply the reward component that represents the verifiable task. |
| `Task reward key ... is not a native reward column` | Fix the spelling using the printed list. There is no fallback to a similarly named column. |
| `non-numeric` column | The input contains dataset/provenance columns mixed into the native rows. Export only native per-completion fields, or use the explicit generic mapping. |
| `not divisible by num_generations` | The step is incomplete or the group size is wrong. Do not drop the remainder. |
| `rows mix multiple prompts` | The native order is not the expected batch order or `num_generations` is wrong. Do not realign by completion text. |
| `prompt repeats across group chunks` | The same rendered prompt appears in multiple dataset rows or row order is ambiguous. Use unique prompts/explicit stable IDs. |
| `spans native files` | Multi-file sharding cannot be aligned by row order. Supply explicit IDs through the generic path or use one gathered native log. |
| `duplicate native source row` | The input repeats a logged candidate. Do not use copies to fill an incomplete group. |
| `task weight other than 1.0` | Current canonical total is `task + weighted aux`. Rescale or extend the contract explicitly; do not silently change the formula. |
| Advantage audit mismatch | First verify the training configuration: objective aggregation, scaling, `ddof`, and epsilon. Then inspect the group boundaries and compare the per-item values. A genuine mismatch is reported, not hidden. |
| `No module named pandas` / `pyarrow` | Direct parquet reading is optional. Run in the TRL environment or export native rows to JSONL first. JSONL conversion and diagnosis use the base CPU install. |
| Length summary says tokens | Check `metadata.completion_tokens_source`. Native logs without token counts use a whitespace estimate; supply an explicit count if tokenizer-exact lengths are required. |
| No reward-hacking casebook | Native logs lack independent evaluation labels. That is an evidence gap, not a clean bill of health. |
| KL/entropy/clip are `N/A` | The native per-completion log did not carry those fields. They are not zero-filled and aggregate `trainer_state.json` scalars are not fabricated into per-record values. |

## 9. Framework Compatibility Matrix

| Path | Status | Evidence |
|---|---|---|
| TRL `0.29.1` native `GRPOTrainer.log_completions` parquet, verified configuration above | **Measured and numerically verified** | Real 5-step RTX 4070 run; 20/20 groups within tolerance; direct parquet and JSONL export checks |
| TRL legacy flat/batched JSON adapter | **Supported for documented mappings** | V4.5 tests; explicit `--task-reward-key`; no live callback assumption |
| `VeriRLTRLCallback` | **Manual payload ingestion only** | It consumes an explicit `verirl_rollouts`/`rollouts` payload in `on_log`. It does not recover TRL's per-completion rows from native scalar logs. Use the native adapter for the verified path. |
| Generic JSONL mapping with `logged_advantage` | **Tested** | Six-group synthetic QA fixture, different field names, 6/6 groups match |
| TRL multi-rank sharding, vLLM, tools, multimodal, alternate reward configurations | **Not verified** | Do not treat as supported on the basis of this release |
| `verl` | **Not marked verified** | No real `verl` trajectory plus independent recomputation was obtained in this delivery |

## 10. Privacy and Reporting

Reports generated by the new audit and diagnostic group index contain IDs, source lines, scalar values, and derived hashes. They do not include prompt/completion text. The committed `examples/v5_trl_math_native.jsonl` is an input sample and does contain authored public math prompts and model outputs; do not generalize that to private logs. Remove or restrict raw inputs according to data policy before sharing.

The real report is a single-model self-review with an independent arithmetic path. It is not a second-model audit, a human usability trial, or a guarantee about another trainer version.
