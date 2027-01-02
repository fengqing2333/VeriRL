# Bring Your Own Logs to VeriRL V5.4

This guide is for a local installation of the `5.4.0` candidate wheel. It
describes the canonical JSONL contract, supported conversions, scalar
definitions, evidence limits and CI gates. Every command marked **Run** below
is executed in an empty temporary directory by the V5.4 documentation
regression.

## 1. Fastest executable path

Install the local wheel in a clean Python 3.11 environment, then from a new
working directory:

```powershell
verirl quickstart --out-dir verirl-demo
```

This creates synthetic inputs and five single-file reports. It uses no network,
server, repository fixture or source checkout. The two main samples are
`math.jsonl` and `tool_calls.jsonl`; the three `small_input.*` variants show a
clean report, one polluted logged advantage, and removed source declarations.
Open `verirl-demo/index.html`, then use **Inspect** on a group to reach a
candidate and its physical source line.

## 2. Required canonical fields

Each non-empty JSONL line is one candidate record. Field names and types:

| Field | Required | Contract |
|---|---|---|
| `step` | yes | Non-negative integer. |
| `prompt_id` | yes | Non-empty string; all candidates in one group must agree. |
| `group_id` | yes | Non-empty string; `(step, group_id)` is the group key. |
| `completion_id` | yes | Non-empty string; unique within a group. |
| `prompt`, `completion` | yes | Strings; may be empty. Responses stay out of reports unless sanitized samples are explicitly requested. |
| `completion_tokens` | yes | Non-negative integer. This does not prove how it was counted. |
| `task_reward` | yes | Finite number or `null`; `null` is missing task evidence, not zero. |
| `aux_rewards` | yes | Object mapping auxiliary names to finite numbers. |
| `total_reward` | yes | Finite scalar. By default it must equal the weighted reward formula below within `1e-5`. |
| `action_type` | yes | Non-empty string; use `answer` when there is no behavior taxonomy. |
| `error_tag` | yes | String; use `none` when there is no error taxonomy. |
| `eval_success` | no | Boolean or `null`; an independent held-out label. Never fill this from the training reward. |
| `logged_advantage` | no | Finite scalar from the trainer. Missing values yield `insufficient_evidence`, not zero-filled success. |
| `aux_weights` | no | Object mapping auxiliary names to finite weights. Omitted weights default to `1.0` for that record. |
| `group_size` | no | Positive integer declaration of the original group size. |
| `source_line` | no | Positive integer; the streamer uses the physical JSONL line for source detail. |
| `source_fields`, `truncated` | no | String mapping and boolean; defaults are `{}` and `false`. |
| `metadata` | no | Object. Only the specific evidence fields below have diagnostic meaning. |

The per-record reward contract is:

`total_reward = task_reward + sum(aux_weights[name] * aux_rewards[name])`

The contribution of a task reward other than `1.0` is not representable in this
canonical task field. Convert it into the named total contract explicitly and
document the mapping instead of silently changing the verifier.

## 3. Groups, order and one-run identity

- Sort records by nondecreasing `(step, group_id)`. All rows of a group must
  be contiguous, including when a group crosses an explicit shard boundary.
- The tool never sorts, auto-discovers files, merges directories or joins
  different runs.
- Pass shards in their declared order. Optional `metadata.shard_index` must be
  constant within each physical file and must equal the supplied position;
  optional `metadata.shard_count` must be constant and equal the supplied file
  count and `--expected-shards`, if given.
- Optional `metadata.run_id` must be one non-empty value for the entire input
  set. A value in another file, another group, or later in one file is refused
  with exit 3. `metadata.run_config_fingerprint` (alias
  `metadata.config_fingerprint`) is optional; two incompatible declarations
  are refused.
- `group_size`, when present, must agree across the group and with the complete
  observed count. A declared four-row group with three rows is refused.
- Missing or partial declarations are `unknown`; a conflict is refused. A
  single undeclared file is readable and numerically auditable, but cannot
  claim verified source completeness.
- There is no proof that a wholly absent step ever existed. `step` values need
  not be consecutive. Detect producer schedule problems through native
  provenance or explicit shard/group declarations; otherwise the report states
  only what the observed rows support.

Unrecognized ordinary metadata is ignored. It is not embedded in reports and
per-step observations such as loss do not create run conflicts.

## 4. Reward normalisation and epsilon

Let `R_i` be `total_reward`, `mean` the group/batch mean, `std` the selected
standard deviation and `epsilon > 0`. For an observed group:

| `--normalization` | Recomputed scalar advantage | Extra requirement |
|---|---|---|
| `group` (default) | `(R_i - group_mean) / (group_std + epsilon)` | none |
| `none` | `R_i - group_mean` | no standard-deviation scaling |
| `batch` | `(R_i - group_mean) / (batch_std + epsilon)` | complete verified generation-batch identity/boundaries in `metadata.native_grouping` |

`--std-ddof 0` is the population standard deviation; `--std-ddof 1` uses the
sample correction. **The stream CLI defaults are `--eps 1e-8` and
`--std-ddof 0`, which are not automatically TRL's defaults.** For the inspected
TRL 0.29.1 `sum_then_normalize` group path, use:

```powershell
--eps 0.0001 --std-ddof 1 --normalization group
```

TRL 0.29.1 uses the sample correction and hard-codes `std_rewards + 1e-4` in
its group-advantage denominator. Its `GRPOConfig.epsilon=0.2` is a PPO clipping
parameter, not this epsilon. The output `audit.verdict` concerns observed
scalar arithmetic only; scalar advantages are not gradients or parameter
updates.

## 5. Missing or incomplete evidence

| Missing item | Effect |
|---|---|
| Some `logged_advantage` values | Scalar audit is `insufficient_evidence`; `--fail-on inconsistent` exits 11. Observed recomputation remains visible. |
| All `logged_advantage` values | Same unavailable/insufficient gate outcome; Recompute is not promoted to a trainer match. |
| Some `task_reward` values | Task statistics and task-based group claims have missing evidence and are not zero-filled. |
| `run_id` or shard declarations | Run identity/shard dimensions become `unknown` (or partial), even if row arithmetic is consistent. `--strict-integrity` exits 12. |
| `group_size`, trailing rows | A missing declaration stays unknown. A conflicting declared size is refused. |
| A wholly absent step/group | Cannot be inferred from numeric gaps; use native provenance or explicit source-manifest evidence. |
| Invalid JSON, schema, ordering, duplicate ID, or conflicting run/shard metadata | Exit 3, no new report, inputs and existing outputs preserved. |

The default mode remains exit 0 after a report is safely written. The two
opt-in gates make CI decisions:

```powershell
# From the generated verirl-demo directory after quickstart.
verirl stream verirl-demo/small_input.clean.jsonl --out verirl-demo/recheck_clean.html --json verirl-demo/recheck_clean.json --eps 0.0001 --std-ddof 1 --fail-on inconsistent --strict-integrity
verirl stream verirl-demo/small_input.polluted.jsonl --out verirl-demo/recheck_polluted.html --json verirl-demo/recheck_polluted.json --eps 0.0001 --std-ddof 1 --fail-on inconsistent
verirl stream verirl-demo/small_input.missing_metadata.jsonl --out verirl-demo/recheck_missing.html --json verirl-demo/recheck_missing.json --eps 0.0001 --std-ddof 1 --strict-integrity
```

Expected exits are **0, 10 and 12**. The two failing reports are still written,
mark their gate as failed, and state the exit reason. For a CI shell, treat any
nonzero exit as failure and archive the JSON/HTML artifacts for diagnosis.

## 6. Unknown field layout: generic mapping

Start from the quickstart output. It contains `custom_input.jsonl` with
unfamiliar names and `mapping.yaml`. **Run:**

```powershell
verirl convert verirl-demo/custom_input.jsonl --adapter generic --mapping verirl-demo/mapping.yaml --out verirl-demo/custom_rollouts.jsonl
verirl stream verirl-demo/custom_rollouts.jsonl --out verirl-demo/custom.html --json verirl-demo/custom.json --eps 0.0001 --std-ddof 1 --fail-on inconsistent
```

The mapping uses these keys; nested paths use dot notation:

```yaml
field_map:
  step: training_step
  prompt_id: question_key
  group_id: rollout_group
  completion_id: candidate_key
  prompt: question
  completion: answer_text
  completion_tokens: tokens
  task_reward: verifier_score
  total_reward: combined_reward
  logged_advantage: trainer_advantage
  action_type: response_kind
  error_tag: error_name
  group_size: declared_group_size
aux_reward_fields:
  format: style_score
aux_reward_weights:
  format: 0.25
```

This synthetic custom input has no source declarations, so its report should be
audit-consistent and integrity-`unknown`. It is not a real framework run.
For source completeness, map/add `metadata` and the supported run/shard fields.
Use `verirl convert ... --conversion-report ...` to retain a local conversion
audit, and never map a guessed trainer advantage: omit it if the producer did
not record one.

## 7. TRL and verl boundaries

| Producer | Supported claim in this release |
|---|---|
| TRL `0.29.1`, `GRPOTrainer(log_completions=True)`, inspected `sum_then_normalize` configs | Real evidence exists for Qwen2.5-1.5B-Instruct group/none/batch configurations and SmolLM2-360M-Instruct group normalization. Use `--adapter trl-native --task-reward-key ... --num-generations 4 --aux-reward-weight ... --trainer-version 0.29.1`. Native parquet reading needs the declared `native` extra (`pandas`, `pyarrow`) or an existing TRL environment. |
| Other TRL versions/configs | Unverified. Use the generic adapter only after checking its schema and advantage definition; do not assume this release proves their arithmetic. |
| Official `verl==0.10.0` rollout dump | Format-contract adapter only: `verl-rollout` has no native scalar advantage, so it warns and leaves logged advantages missing. Synthetic contract-tested only; no real verl training verification. |
| Multi-rank, Ray, vLLM, multimodal or unknown trainers | Unverified. Produce canonical JSONL with an explicit mapping and documented logged-advantage semantics. |

For the native TRL path, in an environment with the native extra:

```powershell
verirl convert path\to\completions --adapter trl-native --task-reward-key task_score --num-generations 4 --aux-reward-weight format_score=0.25 --trainer-version 0.29.1 --out path\to\rollouts.jsonl
verirl stream path\to\rollouts.jsonl --out path\to\trl.html --json path\to\trl.json --eps 0.0001 --std-ddof 1 --normalization group --fail-on inconsistent
```

Use the trainer's actual epsilon, standard-deviation correction, reward
weights, generation count and normalization mode. `task_score`/`format_score`
above are examples from the verified arithmetic tasks, not universal names.
When the producer supplies explicit shard/run metadata, preserve it; otherwise
the report will correctly leave completeness unknown.

## 8. What “supported TRL 0.29.1” does not mean

- It does not mean every TRL 0.29.1 training configuration is verified:
  schedule and logged-completion settings are inspected explicitly.
- It does not mean the log contains all generated groups. A producer logging
  every second step can omit groups; the native provenance path rejects that
  schedule rather than silently assuming completeness.
- It does not validate model quality, independent task correctness or a
  reward-hacking outcome. Those require held-out labels and additional evidence.
