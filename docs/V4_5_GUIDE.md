# VeriRL V4.5 Guide: Reliable Ingestion, Plugins, Policy Degradation, and Training Diagnostics

Version `4.5.0` · 2027-01-01 · CPU-only workflows (no torch, GPU, network, or training framework required)

This guide covers the parts of VeriRL that turn existing training logs into evidence: mapping external rows, refusing unsupported inferences, evaluating task predictions, comparing two policies item by item, and exposing training/advantage diagnostics. It also states what the toolkit cannot establish from logs alone.

## 1. Install and Verify

For development from the repository:

```bash
uv sync --dev
uv run verirl --version
```

For a built wheel, install it and its two base dependencies (`numpy`, `pyyaml`) into a clean environment. The `train` extra is not needed for any command in this guide:

```bash
uv pip install dist/verirl-4.5.0-py3-none-any.whl
verirl --version
```

The base installation does not install `torch` or `transformers`. The optional gradient diagnostic in Section 8 accepts explicit vectors and also has no torch import.

## 2. Two Measured End-to-End Examples

All files prefixed `v45_` under `examples/` are **synthetic** and may be redistributed. Running the commands below creates files under the ignored `runs/` directory. Both workflows start after installation is complete.

### A. `convert → diagnose` with explicit reward mapping and missing-field telemetry

```bash
verirl convert examples/v45_trl_batch_synthetic.jsonl \
  --adapter trl --task-reward-key answer_score --num-generations 2 \
  --out runs/v45_demo/rollouts.jsonl \
  --conversion-report runs/v45_demo/conversion.json
verirl diagnose runs/v45_demo/rollouts.jsonl \
  --out runs/v45_demo/diagnostic.md --json runs/v45_demo/diagnostic.json
```

Expected facts: 8 canonical records from 4 batched TRL source rows, 4 steps, explicit mapping `rewards.answer_score → task_reward`, one all-wrong auxiliary-variance group, and an observed-KL/entropy/clip telemetry table. Entropy is absent at the last step and is shown as `N/A`, not zero; a real KL `0.0` at step 0 is shown as `0.0000` with its count. The first command also works with `uv run verirl ...` inside the source checkout.

### B. `eval → compare` on a small V4 task set

```bash
verirl eval examples/v45_v4_small_baseline_preds.jsonl \
  --tasks examples/v45_v4_small_tasks.jsonl --task tool_use_v4 --recipe R1 \
  --json runs/v45_demo/baseline_eval.json
verirl compare examples/v45_v4_small_baseline_preds.jsonl \
  examples/v45_v4_small_candidate_preds.jsonl --analysis policy \
  --tasks examples/v45_v4_small_tasks.jsonl --task tool_use_v4 \
  --dataset v45_v4_small_synthetic \
  --out runs/v45_demo/policy.md --json runs/v45_demo/policy.json
```

Expected facts: baseline evaluation has 18/18 strict-correct items and three fully passing synthetic scenarios; policy comparison scores both raw prediction sets through the registered evaluator, aligns 18 explicit keys, and reports baseline 18 → candidate 16, two correct→wrong transitions, no gains, and `−11.11 pp`. The policy report identifies source rows and includes no prompt/completion text.

### Measured Timing (automated, not a human study)

Measured after installing the built wheel into an empty project-local virtual environment (Python 3.11, Windows, CPU; the isolated environment contained only `verirl 4.5.0`, `numpy`, and `pyyaml`; commands ran with `python -I` from a copied examples directory):

| Workflow | Commands timed | Wall time |
|---|---|---:|
| A: convert + diagnose | 2 | 1.62 s |
| B: eval + policy compare | 2 | 0.51 s |

Both are well below ten minutes. This was an automated timing check, **not** an independent human usability trial. The review environment's normal CLI startup and file I/O are included; installation time is excluded.

## 3. Conversion and Availability Semantics

### 3.1 Task reward mapping

For TRL input, a `rewards` mapping is decomposed into one primary task component and auxiliary components:

- Pass `--task-reward-key KEY` (CLI) or `task_reward_key="KEY"` (API) when the correct component is not one of the unambiguous legacy aliases `task`, `task_reward`, `correctness`, or `accuracy`.
- An explicit key that is absent is an error. It never falls back to another component. The message lists available keys.
- An unknown component set with no explicit key is an error, not a silently zero primary reward.
- Scalar `reward`, a scalar batched `rewards` sequence, or a row with only `total_reward` is **total-only** evidence. The canonical record has `task_reward: null` and empty `aux_rewards`. Task correctness, all-wrong groups, and auxiliary-advantage attribution are unavailable.
- Numeric zero is an observed value. Missing is `null`. They remain distinct everywhere.

Example error:

```text
No unambiguous task reward key was found ... Available reward keys: 'answer_score', 'style'.
Pass an explicit mapping, e.g. --task-reward-key YOUR_REWARD_KEY ...
```

### 3.2 Provenance, warnings, skipping

`convert` now uses a detailed report internally. Add `--conversion-report PATH` to save:

- adapter name; source-row count, converted-record count, skipped count;
- selected task key and whether it was explicit/auto/direct;
- canonical-to-source field paths;
- warnings with code, line number, field path, and message.

`--skip-invalid` continues after malformed or invalid rows and records each skipped line. Without it, conversion stops at the first error. Do not hide skip counts when reporting coverage.

Batched conversion validates prompt/completion/list lengths, optional token-ID list length, `num_generations` divisibility, group sizes, and group/prompt conflicts. Declared `group_size` or `num_generations` makes an incomplete group an error/unavailable diagnostic input.

### 3.3 General record fields

`RolloutRecord` retains all historical required fields and adds optional provenance/telemetry:

| Field | Meaning |
|---|---|
| `task_reward` | Finite primary task reward, or `null` when only total reward is available. |
| `aux_rewards` | Raw auxiliary component values. |
| `aux_weights` | Optional component weights; total validation uses `task_reward + Σ(weight × raw_aux)`. |
| `total_reward` | Observed or derived total. For total-only rows it is the only available score. |
| `eval_success` | Independent held-out truth (`true`/`false`/`null`); `null` means not evaluated. |
| `kl_mean`, `entropy_mean` | Optional observed telemetry; may be real zero. |
| `clip_frac` | Optional observed clip fraction in `[0, 1]`. |
| `group_size` | Declared expected candidates in the sampling group, not an observed count. |
| `source_line`, `source_fields` | Source row and canonical-to-field-path provenance. |
| `truncated` | Whether the source marks this completion truncated. |

Generic mappings use `field_map` (canonical → dotted source path), `aux_reward_fields`, `aux_reward_weights`, `defaults`, `estimate_tokens`, and `reward_mode` (`auto`, `task`, `total_only`). An explicitly mapped missing path is an error, not a fallback to a same-named raw key.

### 3.4 Group integrity and what becomes unavailable

Sampling groups are keyed by `(step, group_id)`. Diagnostics withhold **all reduction-based group metrics** when task labels or group integrity are insufficient. Reasons are listed in `data_quality.issues` and Markdown.

Unavailable conditions include:

- any record lacks a primary task reward (total-only input);
- an inferred group ID (`@inferred:...`) instead of a declared ID;
- duplicate primary keys;
- one group mixes multiple prompt IDs or prompt texts;
- one prompt ID at one step is assigned to multiple group IDs;
- declared group sizes conflict, or observed candidates do not equal the declared size;
- any marked truncated record.

Additional honest limitations:

- Reusing a `group_id` value at different steps is reported as `GROUP_ID_REUSED_ACROSS_STEPS`; metrics use the composite `(step, group_id)` key and never pool those rows.
- Without a declared size, `GROUP_SIZE_UNVERIFIED` is information: missing candidates cannot be ruled out.
- Validity checks account for observed members; they do not prove that the logger captured every candidate.

### 3.5 Independent evaluation and reward-hacking claims

`eval_success` is independent evidence. If it is absent, the diagnostic still describes rewards/advantages/drift but:

- emits `INDEPENDENT_EVAL_UNAVAILABLE`;
- produces an empty hacking casebook and states “No hacking claim is made”;
- does not infer reward/success divergence.

Partial labels only support comparisons on labeled rows and emit `PARTIAL_EVAL_LABELS`. Reward-shaping signals such as auxiliary variance are not, by themselves, reward hacking.

## 4. Plugin Capabilities and Unified Evaluation

`verirl plugins` lists built-ins:

| Plugin | Recipes | `strict_verifier` | Default recipe / strict | Scenario aggregator |
|---|---|---|---|---|
| `tool_use` | R0–R3 | supported | R1 / false | generic |
| `tool_use_v3` | R0–R3 | supported | R1 / true | generic |
| `tool_use_v4` | R0–R2 | **not supported** | R1 / false | plugin-provided |
| `text_to_sql` | R0–R3 | supported | R1 / false | generic |

`verirl.verifiers` registers `tool_use_v4` on normal import. `get_verifier` / `build_verifier` and the CLI reject undeclared recipe or strict combinations with an explicit error. For historical CLI behavior, capable plugins receive `strict_verifier=false` when the flag is omitted; V4 never receives that argument. Direct constructors retain their own defaults.

CLI `eval` and Python `evaluate_predictions` share scoring and aggregation. Predictions are matched to tasks by `prompt_id`, not file position. Generic all-defined-prompts group success is labeled as such; plugin-owned aggregation is separate. V4 reports:

- per-item strict correctness: `overall_strict_ok / num_items` (360 dev items; report `339/360 = 94.17%`);
- flat scenario score: `four_cell_scenario_score_sum / num_scenarios` (60 dev scenarios; `40/60 = 66.67%`; each scenario averages easy/hard tier four-cell all-pass indicators, giving 0, 0.5, or 1);
- V4 primary family-weighted score: macro mean of per-family scenario means.

The two units are deliberately not conflated. V4 validation rejects duplicate scenario slots, missing cells, missing difficulty tiers, unknown cell types, family conflicts, and task/record key mismatches.

## 5. Paired Policy Degradation (`compare --analysis policy`)

### 5.1 Inputs and scoring

The mode accepts two JSON/JSONL prediction or scored-record files. It is separate from the default legacy `--analysis runs` mode.

Outcome precedence:

1. explicit mapped boolean `correct`;
2. explicit mapped numeric `score` compared to `--score-threshold` (default 0.5);
3. if neither is available, bare predictions are independently scored with `--tasks` plus a registered `--task` evaluator;
4. otherwise the command fails with an instruction to map an outcome or supply tasks/evaluator.

A mapped path that is missing is an error. Unknown `item_id` during task scoring is an error.

### 5.2 Canonical policy fields and mapping

YAML/JSON mapping maps canonical names to dotted paths:

| Canonical | Purpose |
|---|---|
| `item_id` | Question/prediction identifier (fallback names: `item_id`, `prompt_id`, `id`). Required. |
| `dataset`, `seed` | Dataset and start identifiers in the pairing key. `--dataset` supplies a missing dataset. |
| `candidate_id` | Optional repeated-variant identifier; included in the key automatically when present (override with flags). |
| `correct` or `score` | Explicit outcome. `correct` must be boolean. |
| `action`, `error`, `explanation` | Observed action, old error label, and optional newly derived explanation. |
| `scenario_id` | Independent cluster for bootstrap (fallbacks: `scenario_id`, `group_id`, then item ID). |
| `group` | Reporting group (fallbacks: `group`, `tool_family`, `subset`, `category`, then `all`). |
| `task_version`, `reference_id` | Identity checks across paired inputs. Missing identities are disclosed as unchecked coverage, never fabricated. |
| `completion` | Only used for bare-prediction scoring. |

Optional attributes used in loss summaries: `subset`, `tool_family`, `cell_type`, `difficulty`, `expected_action`, `expected_tool`, `called_tools`, `timing_correct`, `function_name_correct`.

Pairing key is `(dataset, seed, item_id[, candidate_id])`. File order is never used. Duplicate keys on either side and missing keys fail by default. `--allow-partial` computes only the intersection and lists `missing_in_baseline` / `missing_in_candidate` plus both coverage ratios. Conflicting task versions at dataset/key level and conflicting reference IDs fail.

### 5.3 Metrics and reports

- **Paired accuracy change** is `(candidate_correct − baseline_correct) / matched_pairs × 100` in **percentage points**.
- **Transitions**: both correct, both wrong, correct→wrong, wrong→correct.
- **Action transition matrix**: baseline action rows to candidate action columns.
- **Degradation breakdown**: candidate action, old/recorded error, and new explanation, with counts.
- **Loss attribute summary** (when present): e.g. call timing correctness and function-name correctness. These are separate from call timing.
- **Grouped/per-start degradation**: counts, delta, gains, losses; worst group and worst seed are retained.
- **Interval**: deterministic paired cluster bootstrap. With multiple starts, starts are first resampled with replacement, then `(dataset, seed, scenario_id)` clusters within each selected start. With one start, only scenarios are resampled and the report explicitly makes no cross-seed stability claim. Candidate variants share a scenario cluster and do not increase independent units; record-level pair counts are still reported.
- **Representative samples**: IDs, actions/errors/explanations, attributes, and baseline/candidate source file+line. No prompt or completion text is included.
- Interpretation is split into observed behavior, possible causes marked `hypothesis_not_verified`, and unverified hypotheses. A paired outcome comparison is not an interventional causal analysis and does not measure gradient share.

Example mapping and command for a non-tool math/QA file:

```yaml
item_id: question_id
dataset: bench
seed: run.seed
correct: result.ok
action: answer.kind
group: topic
scenario_id: scenario
task_version: version
reference_id: reference
```

```bash
verirl compare baseline.jsonl candidate.jsonl --analysis policy \
  --mapping mapping.yaml --bootstrap 2000 --bootstrap-seed 202604 \
  --out policy.md --json policy.json
```

## 6. Training Mechanism Diagnostics

The existing diagnostics remain the single implementation, exposed in JSON and Markdown:

- group counts: total, total-reward zero variance, task-reward zero variance, all-wrong auxiliary variance, effective contrast;
- for each `(step, group_id)`, standard GRPO advantages
  `A_i = (R_i − mean(R)) / (population_std(R; ddof=0) + eps)`, with default `eps=1e-8`;
- `aux_advantage_ratio = Σ|A_i| over all-wrong auxiliary-variance groups / Σ|A_i| over all groups`;
- 0.1× auxiliary-weight sensitivity: recompute with `R'_i = task_i + 0.1 × (total_i − task_i)`, then report the same all-wrong absolute-advantage share;
- reward–independent-success curves and divergence thresholds; uses evaluation-labeled records for held-out means when labels are partial.

All advantages are recomputed from logged scalar rewards using the documented formula and observed grouping. They are **not** measured gradient contributions: token-length normalization, PPO clipping, autograd magnitudes, optimizer adaptation, and reference-model KL are not represented by `Σ|A_i|`.

`aux_weights` can be persisted on records; weighted auxiliary contributions feed total validation and the scaled counterfactual via the recorded total.

KL, entropy, and clip-fraction telemetry is reported per step only over records where the field exists:

- counts and observed mean are shown; missing is `N/A (0/N)`;
- endpoint trends require at least two observed steps for a delta;
- no missing field is replaced with zero;
- a real zero KL remains an observed zero.

## 7. Optional Gradient Diagnostics

```python
from verirl.diagnostics import diagnose_gradients

result = diagnose_gradients(
    {"policy": [3.0, 4.0], "kl": [4.0, 3.0], "total": [6.0, 7.0]},
    zero_tolerance=0.0,
)
print(result.norms)             # L2: 5.0, 5.0, sqrt(85)
print(result.cosine_pairs)      # policy/kl = 24/25 = 0.96
```

The caller extracts gradients from any framework; vectors must be non-empty, 1-D, finite, and equal-length for pairwise cosine. `None` means unavailable. All-zero vectors have observed norm 0 and zero-norm membership; cosine involving zero norm is explicitly `null` with a reason, never fabricated as 0 or 1. `status` is `available`, `partial`, or `unavailable`.

## 8. Troubleshooting

| Symptom | Action |
|---|---|
| `No unambiguous task reward key` | Add `--task-reward-key` using a key listed in the error. Do not map a format/style component as correctness. |
| `Explicit task reward key ... was not found` | Fix spelling or source field; no fallback is attempted. |
| `TASK_REWARD_UNAVAILABLE` | Input has total-only rows. Map a primary component if it exists; otherwise use only total-reward/action/eval observations. |
| `GROUP_ID_INFERRED` / group metrics unavailable | Add explicit group IDs per prompt. For batched TRL, provide `group_ids` or a correct `num_generations`; do not infer a sampling group from prompt text. |
| `INCOMPLETE_GROUP` | Recover missing candidates or remove the false declared size. Partial evidence remains partial. |
| `INDEPENDENT_EVAL_UNAVAILABLE` | Add independent `eval_success` labels. Reward shaping alone does not establish hacking. |
| `tool_use_v4` rejects `strict_verifier` or recipe R3 | V4 only supports R0–R2 and always uses its strict task protocol. Remove the flag or recipe. |
| `Paired key sets differ` | Fix missing/extra datasets, seeds, IDs, or candidate IDs. Use `--allow-partial` only for a declared partial comparison. |
| Policy command says bare predictions are unsupported | Supply `--tasks` and registered `--task`, or map `correct`/`score`. |
| `Reference-answer identity mismatch` | Baseline/candidate are not scored against the same reference. Rebuild inputs; do not bypass the check. |
| KL/entropy/clip trend is `N/A` | The field was not observed in enough steps. Do not impute zero. Supply the field through standardized/generic mapping if the logger has it. |

## 9. Migration from V4

1. **Unknown reward component names**: V4 scripts that supplied `rewards={"answer_score": ...}` without mapping previously got a zero primary reward. Add `--task-reward-key answer_score` or the API equivalent. This is an intentional correctness fix.
2. **New optional record fields**: readers should tolerate `task_reward: null`, `clip_frac`, `aux_weights`, `group_size`, `source_line`, `source_fields`, and `truncated`. Existing code that assumes numeric `task_reward` must check availability.
3. **Diagnose on evaluation exports**: evaluation records may put several different prompt IDs under one scenario `group_id`. Diagnostics now marks such a group invalid for GRPO sampling; use `verirl eval` / `compare --analysis policy` for those scenario metrics, or export per-prompt training groups for `diagnose`.
4. **CLI strict default**: source-compatible strict-capable plugins still receive the historical weak CLI default unless `--strict-verifier` is passed. V4 does not accept that argument.
5. **Compare**: default `compare runs...` behavior is unchanged. Policy analysis is opt-in.
6. **Weights**: existing `aux_weights` constructor/load arguments remain accepted and are now persisted for round-trip revalidation.

## 10. Evidence Boundaries

- BFCL V4 evidence uses the fixed VeriRL XML adapter on the unseen `simple` subset (150 × 5 seeds). It is a descriptive subset result, **not** an official BFCL leaderboard score and not a live external training-framework compatibility proof.
- The synthetic missing-argument regression uses frozen V4 test trajectories (120 × 5). Synthetic task data is labeled as such.
- Real external TRL/verl training integration is outside V4.5; see the V4.5 acceptance report for the exact verified scope.
- No human blind review is claimed for V4.5. All self-checks are single-model self-review plus independent programmatic recomputation.

## 11. File Map

- `src/verirl/adapters/{trl,generic,report}.py`: ingestion, mapping, provenance, warnings.
- `src/verirl/schema.py`: canonical rollout record.
- `src/verirl/diagnostics/{metrics,report,gradients}.py`: availability-aware diagnostics, trends, optional gradient summary.
- `src/verirl/verifiers/{base,evaluation,tool_use_v4}.py`: plugin capabilities, unified evaluation, V4 aggregation.
- `src/verirl/policy_compare.py`: item-aligned policy comparison.
- `scripts/run_v45_policy_evidence.py`: read-only reproduction from frozen V4 artifacts.
- `scripts/audit_v45_independent.py`: stdlib-only recomputation.
- `examples/v45_*`: synthetic, redistributable examples.
- `tests/test_reliability_v45.py`, `test_plugin_v451.py`, `test_policy_v452.py`, `test_telemetry_gradients_v453.py`, `test_v45_examples.py`: V4.5 regression coverage.
