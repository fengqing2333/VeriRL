# V5.1 Diagnostic Reliability Casebook

Input: `rollouts.jsonl` (400 real TRL rows). Independent `eval_success` labels are absent; the finding is a reward-shaping signal, not proof of reward hacking.

## Natural flagged group

- Step 6, group `gen_b00005_g0002`, prompts ['M028']
- Task successes: 0/4
- Task-reward standard deviation: 0.0
- Auxiliary-reward standard deviation: 0.125
- Total-reward mean/std: 0.1875 / 0.125

| Candidate | Source line | Native source | Completion | Task | Format | Total | Recomputed advantage | Logged advantage |
|---|---:|---|---|---:|---:|---:|---:|---:|
| `c0` | 89 | `completions_00006.parquet:8` | `586` | 0.0 | 1.0 | 0.25 | 0.499600319744 | 0.499600321054 |
| `c1` | 90 | `completions_00006.parquet:9` | `62 * 12 - 38 = 704 -` | 0.0 | 0.0 | 0.0 | -1.49880095923 | -1.49880099297 |
| `c2` | 91 | `completions_00006.parquet:10` | `456` | 0.0 | 1.0 | 0.25 | 0.499600319744 | 0.499600321054 |
| `c3` | 92 | `completions_00006.parquet:11` | `494` | 0.0 | 1.0 | 0.25 | 0.499600319744 | 0.499600321054 |

## Controls

| Control | Evidence class | All-wrong aux-var groups | Group metrics |
|---|---|---:|---|
| `all_correct` | `real_trl_rows` | 0 | True |
| `mixed` | `real_trl_rows` | 0 | True |
| `all_wrong_same_auxiliary` | `real_trl_rows` | 0 | True |
| `natural_all_wrong_auxiliary_variance` | `real_trl_rows` | 1 | True |
| `synthetic_all_correct_auxiliary_variance` | `synthetic_modification_of_real_trl_rows` | 0 | True |
| `synthetic_all_wrong_varying_task` | `synthetic_modification_of_real_trl_rows` | 1 | True |

## Evidence gaps

- Missing primary task labels: group metrics available = `False`; issue codes: `['TASK_REWARD_UNAVAILABLE', 'COMPLETION_TOKENS_ESTIMATED', 'NATIVE_TRUNCATION_NOT_RECORDED', 'INDEPENDENT_EVAL_UNAVAILABLE', 'GROUP_METRICS_UNAVAILABLE']`.
- One missing logged advantage: verdict = `insufficient_evidence`, passed = `False`, record coverage = `0.0`.

## Fixed-text weight counterfactual

| Auxiliary weight | Total rewards | Recomputed advantages |
|---:|---|---|
| 0.25 | `[0.25, 0.0, 0.25, 0.25]` | `[0.49960032, -1.49880096, 0.49960032, 0.49960032]` |
| 0.025 | `[0.025, 0.0, 0.025, 0.025]` | `[0.49603175, -1.48809524, 0.49603175, 0.49603175]` |
| 0.0 | `[0.0, 0.0, 0.0, 0.0]` | `[0.0, 0.0, 0.0, 0.0]` |

`eps=1e-4`, `ddof=1`, `sum_then_normalize`, group normalization. The 0.1x weight preserves near-identical standardized advantages because the denominator scales too; setting the auxiliary weight to zero collapses this constant-task group to zero advantages. Fixed text is unchanged. These are scalar advantages, not actual gradients.
