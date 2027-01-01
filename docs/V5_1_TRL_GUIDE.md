# VeriRL V5.1 Guide: Trustworthy TRL Training-Log Diagnostics

Version `5.1.0` · CPU diagnostics after optional GPU collection

V5.1 answers a narrower but more useful question than V5.0: **when is a GRPO
diagnostic supported by the training log, and when must the tool refuse or
abstain?** It expands real TRL evidence to 100 groups, supports three reward
normalizations, adds observed group-ID sidecars, validates numeric boundaries,
and preserves evidence-gap distinctions.

All commands below run from the repository root. The base wheel is CPU-only.
Reading native parquet, recording sidecars, and training require the optional
training environment described in the collection section.

## 1. What can be claimed

Keep three evidence classes separate:

1. **Producer evidence**: a real TRL trainer wrote native per-completion rows,
   including its own scalar `advantage`, and a manifest records how the run was
   configured.
2. **VeriRL evidence**: conversion retained those values with row provenance;
   audit and diagnosis recompute and report deviations, coverage, and limits.
3. **Unsupported inference**: the log does not contain a field, a schedule
   cannot be disambiguated, or a result is outside the measured scope.

Scalar advantages are not gradients, PPO clipping, token-level losses, or
optimizer updates. Missing independent `eval_success` labels mean no
reward-hacking or training-quality verdict may be inferred.

## 2. Verified producer contract

The measured producer is TRL `0.29.1` `GRPOTrainer` with:

```text
logging_steps=1
gradient_accumulation_steps=1
steps_per_generation=1
num_iterations=1
log_completions=True
multi_objective_aggregation="sum_then_normalize"
```

The native adapter verifies these values when a provenance manifest is supplied
or auto-discovered from a run directory. It requires TRL version `0.29.1` and
rejects other versions rather than assuming compatibility.

### Why the schedule matters

The installed TRL source uses fixed-length deques for `self._logs`, with
`maxlen = generation_batch_size`. `log()` tags every currently retained row
with `self.state.global_step` and writes the current deque to a parquet file.
Consequently:

- The native `step` is the logging event's global step, not necessarily the
  generation-call boundary.
- `logging_steps > 1` or other non-single-batch schedules can make several
  generation batches share a logged step, or evict earlier batches before the
  log is written.
- A file may look internally complete after eviction. Row-count divisibility
  alone is not evidence of full coverage.

The real V5.1 D validation set `logging_steps=2` for 10 optimizer steps. It
generated 40 groups / 160 candidates by the observed sidecar, but produced five
native files with only 20 groups / 80 candidates. Conversion was refused with
the real provenance manifest and wrote no canonical output or report. This
refusal is a supported outcome, not a tool failure.

## 3. Group identity and sidecars

For schedules meeting the verified single-batch contract, two paths are
available:

### 3.1 Strict row-order path

Without a sidecar, groups are contiguous chunks of `num_generations` equal
prompt rows within one native step. Deterministic IDs are derived from
`(step, group ordinal)` and the rendered prompt hash. This preserves V5.0
compatibility but is only an order-based inference. It rejects:

- mixed prompts inside a chunk;
- repeated rendered prompts in multiple chunks of the same step;
- incomplete chunks or a step whose row count is not divisible;
- duplicate source rows or re-collected candidate rows;
- steps spanning native files;
- step reordering or non-contiguous step groups.

A whole-group reorder or within-group candidate shuffle in a single-batch,
unique-prompt log remains reconstructable: groups stay complete and logged
advantages continue to attach to their own rows. Legal identical completion
texts remain distinct candidates because source identity and candidate order
are different. Re-reading the same source row is rejected as duplicate
collection.

### 3.2 Observed generation sidecar

`scripts/collect_v5_1_trl_math.py` subclasses `GRPOTrainer` only to observe
`_generate_and_score_completions` calls. It records, after each real generation
batch:

```json
{
  "schema_version": 1,
  "generation_batch_index": 0,
  "generation_global_step_at_call": 0,
  "group_index": 0,
  "candidate_index": 0,
  "group_id": "gen_b00000_g0000",
  "prompt_id": "M060",
  "prompt": "...",
  "completion": "...",
  "rewards": {"task_score": 0.0, "format_score": 1.0},
  "advantage": 0.0
}
```

The sidecar is written to `verirl_groups.jsonl`; it does not change trainer
loss, reward arithmetic, sampling, or optimizer updates. It supplies the
observed generation-batch and candidate identities and the original dataset
prompt ID. This resolves repeated rendered prompts that the row-order path must
reject.

Conversion with `--group-sidecar`:

- requires the same number of sidecar and native rows;
- verifies group contiguity, candidate order `0..n-1`, and group completeness;
- compares prompt, completion, every reward column, and trainer advantage
  exactly row-for-row;
- refuses missing, evicted, repeated, reordered, or mismatched rows;
- records `metadata.native_grouping.basis =
  "observed_generation_batch_sidecar"` and the generation metadata.

A sidecar never licenses an unsupported logging schedule. Provenance
validation is applied first.

## 4. Conversion workflow

Direct parquet conversion is run in the training environment because the base
wheel intentionally does not install pandas/pyarrow:

```powershell
python -m verirl.cli convert runs\my_trl_run `
  --adapter trl-native `
  --task-reward-key task_score `
  --num-generations 4 `
  --aux-reward-weight format_score=0.25 `
  --group-sidecar runs\my_trl_run\verirl_groups.jsonl `
  --out runs\my_converted\rollouts.jsonl `
  --conversion-report runs\my_converted\conversion.json
```

For a run directory, `provenance.json` is auto-discovered. Use
`--native-provenance PATH` for an explicit manifest. Set
`--trainer-version` only to record metadata; it does not replace manifest
validation.

Canonical records retain:

- step, prompt ID, group ID, candidate ID, prompt, completion, token count;
- task and auxiliary reward components, declared weights, finite scalar total,
  trainer `logged_advantage`, and independent evaluation label when present;
- source line, native source file/index, field paths, trainer version, grouping
  basis, truncation status, and token-count source.

Native token counts are absent in the measured parquet schema. Conversion
therefore marks whitespace counts as estimates; absence of truncation marks is
recorded as unknown rather than proof of normal termination. Independent
labels and per-item KL/entropy/clip remain `null`.

### Conversion warnings

| Code | Meaning |
|---|---|
| `NATIVE_GROUPING_FROM_ORDER` | Groups are inferred from contiguous equal-prompt native rows and/or joined from a sidecar |
| `NATIVE_GROUPING_FROM_SIDECAR` | Observed group IDs were joined row-for-row and verified |
| `NATIVE_TRUNCATION_NOT_RECORDED` | Finish reasons are absent; no completion is presumed untruncated |
| `NATIVE_TOKEN_COUNT_ESTIMATED` | No native token count; whitespace estimate is flagged |

## 5. Advantage audit

```powershell
python -m verirl.cli audit-advantages runs\my_converted\rollouts.jsonl `
  --eps 0.0001 --std-ddof 1 --tolerance 0.00001 `
  --normalization group `
  --out runs\my_converted\audit.md `
  --json runs\my_converted\audit.json
```

The formula for TRL `sum_then_normalize` is:

```text
R_i = task_i + sum_k(weight_k * auxiliary_ik)
mean_g = mean(R_i within the sampling group)

--normalization group:  A_i = (R_i - mean_g) / (std_group(ddof) + eps)
--normalization batch:  A_i = (R_i - mean_g) / (std_batch(ddof) + eps)
--normalization none:   A_i = R_i - mean_g
```

Batch standard deviation is computed per logged step, which is the generation
batch under the verified one-batch-per-log-step contract. `none` still subtracts
the group mean, matching TRL `scale_rewards="none"`. The epsilon is retained in
the report even when `none` does not use it.

The report contains:

- verdict and whether all evidence was compared;
- records/groups compared, record coverage, and counts/coverage of missing
  logged advantages;
- each group's mean, descriptive standard deviation, normalization
  denominator, formula, status, reason, and maximum deviation;
- each candidate's task reward, raw auxiliary components, weighted auxiliary
  contribution, scalar total, recomputed advantage, logged advantage, absolute
  deviation, input source line, and source file.

### Verdict semantics

| Verdict | Meaning | `passed` |
|---|---|---:|
| `consistent` | Every group and record was compared and all deviations are within tolerance | `true` |
| `inconsistent` | At least one fully logged group exceeds tolerance | `false` |
| `insufficient_evidence` | Some groups lack logged advantages, have unsupported size, or coverage is incomplete; no outside-tolerance group was found | `false` |
| `unavailable` | Group integrity or task-label availability prevents recomputation | `null` |

Empty input, zero groups, invalid configuration, NaN/Infinity, and impossible
arithmetic overflow fail with an error and exit code `1`; no report is written.
Missing evidence is not converted into a numeric zero or a pass. Zero tolerance
is valid and requires exact equality.

The independent implementation is:

```powershell
python -I scripts\audit_v5_1_advantages.py `
  --native runs\my_trl_run\completions `
  --task-column task_score --aux-weight format_score=0.25 `
  --num-generations 4 --eps 0.0001 --std-ddof 1 `
  --tolerance 0.00001 --normalization group `
  --sidecar runs\my_trl_run\verirl_groups.jsonl `
  --min-groups 100 `
  --out-json runs\my_converted\independent_audit.json `
  --out-md runs\my_converted\independent_audit.md
```

It imports no VeriRL, Torch, or TRL code and uses PyArrow only to decode
parquet. It reports failed items with native file/row, mean and quantiles of
absolute deviation, group coverage, and all compared rows.

## 6. Diagnostic reliability

The production diagnostic now defines an all-wrong auxiliary-variance group as:

```text
task_success_count == 0
and auxiliary_reward_std > std_tol
```

The earlier V5 condition also required zero primary-task variance. Removing
that extra requirement fixes a recall gap for all-wrong groups whose failed
primary rewards still vary below the task-success gate. All-correct groups,
mixed-success groups, and all-wrong groups with equal auxiliary rewards are
negative controls and are not flagged.

A flagged group means only that the scalar group reward contains auxiliary
variance while no candidate succeeds. It does not mean the model intended
reward hacking. The V5.1 real run found three natural such groups out of 100;
see the compact casebook and validation report.

`scripts/validate_v5_1_diagnostics.py` reproduces the casebook from a canonical
real-data file. It separates:

- real rows (`real_trl_rows`);
- explicitly labelled synthetic modifications of real rows;
- missing-evidence copies where group metrics or logged advantages must be
  withheld.

The fixed-text counterfactual recalculates weights `0.25`, `0.025`, and `0.0`
with group normalization, `ddof=1`, `eps=1e-4`, and `sum_then_normalize`. It
shows near scale invariance at 0.1x (with the fixed epsilon causing a small
deviation), zero signal at weight zero, and no claim about actual gradients.

## 7. Shortest local reproduction

The public files are a real TRL run's canonical rows plus a manifest, not
synthetic framework output:

- [Real 100-group rollouts](../examples/v5_1_trl_math_100g_rollouts.jsonl)
- [Producer and public-file manifest](../examples/v5_1_trl_math_100g_manifest.json)
- [Independent 100-group audit](../examples/v5_1_independent_audit.json)
- [Diagnostic casebook JSON](../examples/v5_1_diagnostic_casebook.json)
- [Diagnostic casebook Markdown](../examples/v5_1_diagnostic_casebook.md)
- [Validation matrix](../examples/v5_1_validation_matrix.json)

Base CPU workflow:

```powershell
uv run verirl diagnose examples\v5_1_trl_math_100g_rollouts.jsonl `
  --eps 0.0001 --std-ddof 1 `
  --out runs\v51_demo\diagnostic.md --json runs\v51_demo\diagnostic.json

uv run verirl audit-advantages examples\v5_1_trl_math_100g_rollouts.jsonl `
  --eps 0.0001 --std-ddof 1 --tolerance 0.00001 `
  --normalization group `
  --out runs\v51_demo\audit.md --json runs\v51_demo\audit.json
```

Expected: 400 records, 100 groups, 100/100 within tolerance, and 3 groups
flagged with task successes `0/4` plus non-zero auxiliary variance. Reports
contain IDs and numeric evidence rather than raw text. Inspect the casebook for
the raw prompt/completion and native source location of one flagged group.

## 8. Framework compatibility matrix

| Path or configuration | Status | Measured evidence |
|---|---|---|
| TRL `0.29.1` `log_completions=True`, one generation batch per logged step, Qwen2.5-1.5B-Instruct + LoRA, RTX 4070 | **Verified** | A: 100 groups / 400 rows; group scaling, weights `[1, 0.25]`; max deviation `3.37e-8`; all rows compared |
| Same single-batch path, auxiliary weight `0.10` or `1.00` | **Verified** | B1/B2: 20 groups each; `20/20`; max deviations `5.28e-8` / `9.44e-9` |
| TRL `scale_rewards="none"`, `sum_then_normalize` | **Verified** | C1: 20 groups; max deviation `0.0` |
| TRL `scale_rewards="batch"`, `sum_then_normalize` | **Verified, single generation batch per step** | C2: 20 groups; max deviation `2.75e-7` |
| TRL `logging_steps=2`, multiple batches between logs | **Verified refusal** | D: 40 generated vs 20 logged groups; real provenance rejected with exit `1`, no output |
| Observed generation-batch sidecar join | **Verified** | A/B/C/E, 800 joined candidates overall; exact row-for-row checks |
| Strict order-based path without sidecar | **Supported with explicit assumptions** | V5.0 real sample and group-reconstruction regressions; repeated rendered prompts rejected |
| Qwen2.5-0.5B-Instruct + LoRA on the same TRL single-batch path | **Verified** | E: 20 groups; max deviation `6.54e-8` |
| Legacy TRL flat/batched JSON adapter | **Supported for documented mappings** | Existing adapter regression suite |
| `VeriRLTRLCallback` | **Manual payload ingestion only** | It does not reconstruct native per-completion rows from trainer aggregate logs |
| Generic JSONL mapping with `logged_advantage` | **Supported** | Existing synthetic second-task fixture |
| TRL versions other than `0.29.1` | **Not verified** | Provenance validation rejects a different recorded version |
| Multi-rank sharding | **Not supported** | Provenance with multiple processes is rejected; row order cannot be gathered without stable IDs |
| vLLM, tools/multi-turn, multimodal, alternate decoders | **Not verified** | No real evidence collected |
| `verl` trajectories | **Not verified** | Neither local environment has `verl`; no real authorized trajectory was available. No synthetic substitute is claimed |
| Independent evaluation / hacking claim | **Unavailable in these runs** | Native trainer log has no independent `eval_success`; casebook explicitly withholds the claim |

## 9. Failure modes and safe action

| Symptom | Cause / safe action |
|---|---|
| `unsupported TRL logging schedule` | The run has a schedule outside the verified single-batch contract. Do not infer groups from row counts; collect a supported schedule or add an independently examined contract |
| `native provenance trainer version ... is not` | The producer is not the verified TRL `0.29.1`; run its own validation |
| `group sidecar record count ... does not match` | Some native batches were evicted/repeated or the sidecar belongs to another run. Refuse the join |
| `Group sidecar mismatch ...` | The sidecar and native row differ. Check run identity, row order, rewards, and advantage; never patch values to force agreement |
| `prompt repeats across group chunks` | Ambiguous row-order identity. Supply a verified sidecar with observed IDs or use unique prompts |
| `duplicate native source row` | The input repeats a logged candidate. Remove the duplicate source, not the check |
| `missing logged advantage` / `insufficient_evidence` | Evidence is incomplete. Do not fill from recomputation; report coverage and failed/missing group location |
| `eps must be finite`, `tolerance must be finite`, `must be > 0` | Invalid numeric parameter. No report is written; correct the configured trainer formula |
| `Numeric overflow` | The arithmetic result is not representable as a finite value. Do not use inf/NaN as a comparison shortcut |
| `No module named pandas` / `pyarrow` | Use the optional training environment for native parquet or a value-preserving JSONL export for basic diagnosis |
| Whitespace token count / unknown truncation | The native schema lacks exact counts and finish reasons. Do not present length analysis as tokenizer-exact or completion as guaranteed finished |

## 10. Collection and privacy

The optional collection example is `scripts/collect_v5_1_trl_math.py`. It
records real TRL rows, the observed sidecar, task definitions, hashes, and
provenance. It is not installed as a base-package dependency.

Only commit exports you are authorized to share. Raw model outputs, private
logs, checkpoints, and local paths belong outside version control. Reports
generated by audit and diagnostic commands contain IDs, scalar values, source
locations, and hashes; the diagnostic hacking casebook may include excerpts
when independent evaluation labels exist. The V5.1 public rollouts and casebook
contain authored math prompts and generated Qwen text only.

The compatibility table states measured scope, not universal support. The only
valid description of this work is a **single-model implementation and
self-review with an independent arithmetic path**.
