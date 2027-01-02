# A Recomputable GRPO Case: Qwen2.5-1.5B-Instruct / M094

This is an analysis of an observed scalar-advantage log and a fixed-text
counterfactual. It is not a gradient measurement, a retraining experiment or
proof of reward hacking. Every number cited here is reproduced independently
by `scripts/recompute_v5_4_grpo_case.py` into
[the public case JSON](../examples/v5_4_grpo_case_recomputation.json).

## 1. Source, scope and denominator

- Public input: [V5.1 real canonical rollouts](../examples/v5_1_trl_math_100g_rollouts.jsonl),
  400 rows / 100 complete groups / 25 steps, SHA-256
  `0bb9d43dbbfee9f012094b3ad3eec054e0faf4ee7943530a50c6e1fe1323c6e6`.
- Model: `Qwen/Qwen2.5-1.5B-Instruct`; real local TRL `0.29.1`
  `GRPOTrainer` run on a single RTX 4070, 25 steps, four candidates per
  prompt. The producer configuration is in the
  [public manifest](../examples/v5_1_trl_math_100g_manifest.json).
- Reward functions: `task_score` (1 for the correct final integer) and
  `format_score` (1 for the required single-integer format). The weighted
  scalar reward is `task_score + 0.25 * format_score` (`reward_weights =
  [1.0, 0.25]`, `sum_then_normalize`, `scale_rewards = "group"`).
- Advantage definition: group mean subtraction, sample standard deviation
  (`ddof = 1`), and `R_i /` denominator `std + 1e-4`; task success threshold
  for anomaly classification is `0.5`.
- **No independent held-out `eval_success` labels** exist. The observed run
  has no basis here for a reward-hacking or model-quality verdict.

The denominator used in every “auxiliary advantage ratio” below is the sum of
absolute scalar advantages over **all 100 complete groups / 400 candidates**:

`D_all = sum over all 100 groups of sum_i |A_i| = 52.84081359055025`

The numerator is the same absolute-advantage sum over groups satisfying
`zero task successes in a complete group and auxiliary standard deviation >
1e-12`:

`N_aux = 9.456907113685784`

Therefore:

`N_aux / D_all = 0.17896974840253033` = **17.896974840253% ≈ 17.9%**.

This is the exact meaning of the roughly `17.9%` figure. It is a share of
absolute scalar advantages; these are not gradient contributions, parameter
updates, loss, tokens or model behavior.

## 2. Observed groups and the unfavourable base rates

The run has:

| Quantity | Count |
|---|---:|
| Complete groups / candidates | 100 / 400 |
| Total-reward zero-variance groups | 83/100 |
| Task-reward zero-variance groups | 86/100 |
| All-wrong task groups with auxiliary variance | **3/100** |
| Groups with effective task contrast | 14/100 |

The three all-wrong auxiliary-variance groups are:

| Step | Group | Source rows | Total abs. advantage | 0.1x-weight abs. advantage |
|---:|---|---:|---:|---:|
| 6 | `gen_b00005_g0002` | 89–92 | 2.9976019184652283 | 2.9761904761904763 |
| 15 | `gen_b00014_g0003` | 237–240 | 2.9976019184652283 | 2.9761904761904763 |
| 22 | `gen_b00021_g0001` (M094) | 341–344 | 3.461703276755328 | 3.440266747941656 |

All three groups have four task failures. Step 6 has format pattern
`[1, 0, 1, 1]` and totals `[0.25, 0.0, 0.25, 0.25]` (mean `0.1875`, sample
standard deviation `0.125`). Step 15 has format pattern `[1, 1, 1, 0]` and
totals `[0.25, 0.25, 0.25, 0.0]` (same mean and standard deviation). M094 has
format pattern `[0, 1, 1, 0]` and totals `[0.0, 0.25, 0.25, 0.0]` (mean
`0.125`, sample standard deviation `0.1443375673`). The differing pattern is
why the two earlier groups have the same absolute-advantage sum while M094
has a different sum. All source rewards are real; no row was injected.

These counts are deliberately included to bound the claim: only 3 of 100
groups fall into this category, and the run is dominated by zero-variance
groups. A larger ratio would be more concerning for reward-shaping exposure,
but even a larger scalar ratio would still not establish gradient share or
intent.

## 3. M094: standardization and epsilon

The M094 group is step `22`, group `gen_b00021_g0001`, with four real
candidates at physical lines 341–344:

| Candidate | Line | Task | Format | Weighted total | Logged advantage | Recomputed advantage |
|---|---:|---:|---:|---:|---:|---:|
| `c0` | 341 | 0 | 0 | 0.00 | -0.8654258251190186 | -0.865425819188832 |
| `c1` | 342 | 0 | 1 | 0.25 | 0.8654258251190186 | 0.865425819188832 |
| `c2` | 343 | 0 | 1 | 0.25 | 0.8654258251190186 | 0.865425819188832 |
| `c3` | 344 | 0 | 0 | 0.00 | -0.8654258251190186 | -0.865425819188832 |

The arithmetic is:

- all four task rewards are zero, so this is a complete all-wrong group;
- weighted totals are `[0.0, 0.25, 0.25, 0.0]`;
- mean = `(0 + 0.25 + 0.25 + 0) / 4 = 0.125`;
- sample variance with `ddof=1` = `4 * (0.125)^2 / 3 = 0.0208333333...`;
- sample standard deviation = `0.14433756729740643`;
- epsilon = `0.0001`, so the denominator is `0.14443756729740642`;
- each centered reward is `±0.125`, giving recomputed advantages
  `±0.865425819188832`;
- the maximum difference from the trainer's logged advantages is
  `5.930186564029327e-09` for this group, below the audit tolerance `1e-5`.

The `epsilon` is a numerical guard in the standardized denominator. It is
small relative to this group's standard deviation, so the two positive
advantages are close to the ±1 range. It is not a reward weight and not a
regularizer on the policy. In TRL 0.29.1 the group-advantage code adds the
hard-coded `1e-4`; `GRPOConfig.epsilon=0.2` is a separate PPO clipping
parameter. Treating `0.2` as the denominator epsilon would not reproduce the
logged trainer values.

The positive advantages for `c1` and `c2` are scalar consequences of the format
auxiliary reward, since all task rewards are zero. They are not evidence that
these completions were correct, nor that the model was rewarded for
“hacking” in a held-out sense.

## 4. The 0.1x auxiliary-weight counterfactual

Keep the four texts, task rewards, grouping, `ddof=1` and epsilon `1e-4` fixed.
Replace only the auxiliary contribution:

`R_i(0.1x) = task_reward_i + 0.1 * 0.25 * format_score_i`

This is an offline hypothetical re-computation, not a retraining run.

The all-wrong groups' absolute-advantage numerator becomes:

`N_aux(0.1x) = 9.392647700322609`

The total absolute advantage across all 100 groups becomes:

`D_all(0.1x) = 52.776554177187066`

Thus:

`N_aux(0.1x) / D_all(0.1x) = 0.17797008248754953`
= **17.797008248754953% ≈ 17.8%**.

Why is 17.8% not exactly 17.9%? For an all-wrong group with task reward zero,
scaling the total reward by 0.1 changes the ratio `std / (std + epsilon)`:
both the numerator and standard deviation shrink, while epsilon stays fixed.
The standardized advantage is therefore close to, but not exactly, invariant:
M094 changes from `±0.865425819188832` to `±0.860066686985414`. Across all 100
groups, groups containing task rewards contribute differently to the
denominator, so the denominator also changes. This is a fixed-formula
sensitivity check of the V5.1 configuration, not a new training result.

The ratio remains around 17.8–17.9% because standard GRPO group normalization
removes the auxiliary weight's scale in the all-wrong zero-task case to first
order while the fixed epsilon prevents exact scale invariance. Reducing the
weight alone is therefore not a reliable way to remove standardized
auxiliary-advantage exposure in such groups.

## 5. What is observed, what is counterfactual, and what remains a hypothesis

| Class | Claim | Status |
|---|---|---|
| Real training observation | 100 groups / 400 rows; task successes, format rewards and logged trainer scalar advantages; 3 all-wrong auxiliary-variance groups; M094 logged advantages | Observed in the public V5.1 canonical export of a real TRL 0.29.1 run; arithmetic independently reproduced. |
| Offline counterfactual | Recompute scalar advantages with only the auxiliary contribution at `0.1x`, fixed text/config | Defined and computed by the independent script; not a training run, gradient measurement or policy outcome. |
| Hypothesis requiring future experiment | Whether these standardized auxiliary advantages cause reward hacking, policy collapse, gradient/parameter changes or worse held-out task success | Not tested by this case analysis; would require controlled retraining and independent evaluation. |

Absolute advantage share is not gradient contribution. A scalar advantage
enters a loss with a policy-ratio, clipping, token mask and optimizer; its
actual gradient and parameter effect can differ by orders of magnitude. The
run also has no independent held-out success labels, so “reward hacking” is
not identified here. These limits are part of the result, not caveats to be
optimized away in the marketing copy.

## 6. Reproduction

From the repository root in PowerShell with `$env:PYTHONUTF8 = "1"`:

```powershell
uv run --offline --no-sync python scripts/recompute_v5_4_grpo_case.py `
  --rollouts examples/v5_1_trl_math_100g_rollouts.jsonl `
  --manifest examples/v5_1_trl_math_100g_manifest.json `
  --out examples/v5_4_grpo_case_recomputation.json
```

The script verifies the published input SHA-256, rejects unsorted or
non-contiguous groups, recomputes every group from the raw rows with only the
standard library, and checks the recorded ratio evidence. Its public output
contains aggregate and group evidence, not prompt or completion text.
