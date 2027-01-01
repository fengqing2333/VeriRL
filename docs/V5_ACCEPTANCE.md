# VeriRL V5.0 Acceptance Report

Version `5.0.0` · 2027-01-01 · Branch `feat/v5` · V4.5 baseline `a504168`

## Verdict

**Accepted for the V5.0 measured scope**: a real TRL `0.29.1` GRPO run was
collected, converted, diagnosed, traced to native rows, and numerically checked
against the trainer's own scalar advantages. This is a **single-model
implementation and self-review with an independent arithmetic path**, not a
second-model review or a human usability trial.

The implementation and documentation commit is `3560e4f`
(`feat(v5.0): verify native TRL logs and logged advantages`). The V4.5 branch remains
at its accepted commit `a504168`; V5 work is on `feat/v5`.

## What Was Actually Run

| Item | Measured result |
|---|---|
| Producer | Installed TRL `0.29.1`, `GRPOTrainer(log_completions=True)` |
| Runtime | Python `3.11.18`, Torch `2.14.1+cu126`, Transformers `5.27.1`, Datasets `5.2.0`, PEFT `0.22.0` |
| Device | One local NVIDIA GeForce RTX 4070, 12 GB |
| Model | Locally cached public `Qwen/Qwen2.5-1.5B-Instruct`; bfloat16; LoRA `r=4` |
| Tasks | 20 arithmetic questions authored in the collector script |
| Training | 5 optimizer steps, seed 17, batch 16 completions, 4 generations per prompt |
| Sampling | temperature 1.0, top-p 1.0, maximum 8 generated tokens |
| Rewards | `task_score`: exact final integer; `format_score`: whole stripped completion is one integer |
| Reward aggregation | `sum_then_normalize`; group scaling; weights `[1.0, 0.25]`; no reference KL (`beta=0`) |
| Loss | GRPO, one inner iteration |
| Run duration | 3.376 seconds script-reported training elapsed time; tiny validation run, not a performance benchmark |
| Native logs | 5 `completions_*.parquet` files, 80 rows, 20 complete four-candidate groups |

The run was not a retraining of V4 or a training-quality comparison. It was a
minimal real producer run on local cached assets to verify data access and
numerical claims. The authored tasks are public; the per-item rows are real
trainer output, not manually fabricated JSONL.

The value-preserving public export is `examples/v5_trl_math_native.jsonl`.
Producer configuration, versions, data hash, native file hashes, and export
hash are in `examples/v5_trl_math_manifest.json`.

## Numerical Verification

The native `advantage` column is TRL's scalar GRPO advantage for the actual
run. VeriRL recomputation uses:

```text
R_i = task_reward_i + sum(weight_k * aux_reward_ik)
mean_g = mean of R_i within the group
std_g = group standard deviation with ddof=1
A_i = (R_i - mean_g) / (std_g + 1e-4)
```

The predeclared comparison tolerance is absolute difference `<= 1e-5`.

| Check | Result |
|---|---:|
| Records / complete groups | 80 / 20 |
| Groups compared | 20 / 20 |
| Within tolerance | 20 / 20 |
| Outside tolerance | 0 |
| Missing native advantages | 0 |
| Maximum absolute difference | `9.439487858031725e-09` |
| Independent minimum-group requirement | 10 |

`scripts/audit_v5_trl_advantages.py` performed a separate Python `math`
recomputation without importing `verirl`, Torch, or TRL. PyArrow was used only
to decode the native parquet. It compared all 80 exported JSONL rows against
the native parquet fields `step`, `prompt`, `completion`, `advantage`,
`task_score`, and `format_score`: **0 mismatches**. This is independent
arithmetic within the same review, not an independent model or lab.

The production `verirl audit-advantages` report agrees on group counts,
maximum deviation, and tolerance verdict. Production conversion from the
native parquet directory was also exercised in the TRL environment, not only
from the JSONL export.

## Diagnostic and Traceability Evidence

The real diagnostic reports:

| Quantity | Result |
|---|---:|
| Records / steps / reliable groups | 80 / 5 / 20 |
| Task-correct records | 49 / 80 |
| All-wrong groups | 3 |
| All-correct groups | 7 |
| Mixed task-success groups | 10 |
| Total-reward zero-variance groups | 10 |
| Effective-contrast groups | 10 |
| All-wrong auxiliary-variance groups | 0 |
| Independent-evaluation labels | 0 / 80 |

The report explicitly labels missing independent evaluation, whitespace token
counts, absent finish reasons, and row-order-derived grouping. It reports
`HIGH_ZERO_VARIANCE` for 10/20 groups without converting that observation into
a reward-hacking allegation.

The new traceable group index lists every reliable group with its derived group
ID, prompt ID, observed/declared size, reward statistics, task-success count,
and canonical source lines. For example, group `s00001_g0000` maps to canonical
source lines 1–4; those records' provenance points to
`completions/completions_00001.parquet` rows 0–3. The report itself contains no
prompt or completion text.

### Injected anomaly control

The real all-wrong groups had constant format rewards, so the real report
correctly found no all-wrong auxiliary variance. A separately stored,
explicitly labeled copy changed only the four `format_score` values of real
group `s00001_g0000` to `[0, 1, 0, 1]`, recomputed its scalar totals, and
cleared its no-longer-applicable logged advantages. It added no independent
evaluation labels.

| Report quantity | Native run | Injected copy |
|---|---:|---:|
| Total zero-variance groups | 10 | 9 |
| All-wrong auxiliary-variance groups | 0 | 1 |
| Flagged group | none | `s00001_g0000` |
| Task successes in flagged group | 0 / 4 | 0 / 4 |
| Mean total reward in flagged group | 0.25 | 0.125 |
| Total reward standard deviation, ddof=1 | 0 | 0.14433756729740643 |

This confirms detection of the controlled reward-shaping pattern. It is not a
native training anomaly and not evidence of model intent.

## Second Task and Field Names

`examples/v5_generic_qa_synthetic.jsonl` is an explicitly synthetic,
hand-authored arithmetic-QA fixture with six groups / 24 rows and no tool-call
tags. Its fields differ from TRL's (`log_step`, `sample_group`, `question_id`,
`candidate`, `response`, `score.task`, `score.style`, `combined_total`,
`trainer_adv`). The checked-in YAML mapping uses the generic adapter, including
explicit `logged_advantage` mapping and style weight `0.2`.

Conversion and advantage audit passed: 6/6 groups compared, maximum absolute
difference `1.11e-16` under the same `1e-5` acceptance tolerance. The fixture
covers all-correct groups, all-wrong groups with differing format scores, mixed
success, zero variance, and weighted auxiliary rewards. It validates interface
behavior only; it is not external framework evidence.

## Fail-Safe Boundaries Verified by Tests

- Native task-column spelling is explicit; unknown task keys and non-numeric
  dataset columns fail with available-column guidance.
- Task weight other than `1.0`, non-finite values, incomplete chunks,
  mixed-prompt chunks, repeated prompts across chunks, duplicate native source
  rows, ambiguous step ordering, and same-step multi-file shards are rejected.
- Native missing token counts become labeled whitespace estimates; missing
  finish/truncation information is retained as an explicit unknown; missing
  independent evaluation removes reward-hacking claims.
- Missing trainer advantage stays `null`; it is never replaced by recomputation
  in the comparison. Group integrity failures make the audit unavailable.
- Known V4.5 ingestion, plugin, evaluation, and policy-comparison behavior
  remains covered by the existing regression suite.

The exact producer contract, field table, commands, compatibility matrix, and
troubleshooting are in the [V5 TRL Guide](V5_trl_GUIDE.md).

## Delivery and Reproduction

New code and integration assets:

- `src/verirl/adapters/trl_native.py`: native parquet/JSONL import and provenance.
- `src/verirl/diagnostics/advantage_audit.py`: production logged-advantage audit.
- `src/verirl/schema.py`: optional `logged_advantage`.
- `src/verirl/diagnostics/metrics.py`: configurable `std_ddof`, `eps`, traceable
  group index, and native-evidence warnings/formula text.
- `src/verirl/cli.py`: `convert --adapter trl-native`, `audit-advantages`, and
  diagnose formula options.
- `scripts/collect_v5_trl_math.py`: real TRL collection example and manifest.
- `scripts/audit_v5_trl_advantages.py`: independent numeric recomputation and
  native/export integrity check.
- Public real export and manifest plus the second synthetic task/mapping under
  `examples/v5_*`.
- [V5 TRL Guide](V5_trl_GUIDE.md), README, CHANGELOG, version `5.0.0`.

Representative commands (run in the TRL environment for direct parquet; the
bundled JSONL export works in the base CPU wheel):

```powershell
verirl convert examples\v5_trl_math_native.jsonl --adapter trl-native `
  --task-reward-key task_score --num-generations 4 `
  --aux-reward-weight format_score=0.25 --trainer-version 0.29.1 `
  --out runs\v5_demo\rollouts.jsonl
verirl audit-advantages runs\v5_demo\rollouts.jsonl `
  --eps 0.0001 --std-ddof 1 --tolerance 0.00001 `
  --out runs\v5_demo\advantages.md --json runs\v5_demo\advantages.json
verirl diagnose runs\v5_demo\rollouts.jsonl --eps 0.0001 --std-ddof 1 `
  --out runs\v5_demo\diagnostic.md --json runs\v5_demo\diagnostic.json
```

Local ignored evidence is under `runs/v5/`: the real native run
(`trl_math_qwen_v2/`), direct-parquet conversion and reports
(`real_workflow/direct_parquet/`), independent audit and JSONL comparison
(`real_workflow/independent_advantage_audit.*`), anomaly reports (`anomaly/`),
second-task reports (`generic_synthetic/`), and package validation
(`package_validation/`). These are not committed because `runs/` is ignored.

## Package, Isolation, and Timing

Final artifact: `dist/verirl-5.0.0-py3-none-any.whl`

- SHA-256: `2CFBDBEFFF08DCA9C49D1AFF0DA0FF942AAD5EF50E7C9AC03CCDD659982C9C71`
- Size: 309,437 bytes; 50 archive entries.
- Roots: `verirl/` and `verirl-5.0.0.dist-info/`.
- Base requirements: Python `>=3.11,<3.12`, NumPy `>=1.26`, PyYAML `>=6.0`.
- Includes `trl_native.py`, `advantage_audit.py`, and the updated CLI/schema;
  scanning every entry found no local absolute paths, private run directories,
  `AGENTS.md`, `.local/`, or token patterns.
- Built from the tested source state committed as `3560e4f`; subsequent changes
  are documentation and this acceptance record only.

A fresh project-local Python 3.11 environment installed the wheel offline with
only `verirl==5.0.0`, `numpy==2.4.6`, and `pyyaml==6.0.5`. Under `python -I`,
the imported module was that environment's `site-packages/verirl/__init__.py`;
neither `torch` nor `pandas` had an import spec.

Automated wall-clock timing after installation, from copied public examples:

| Command | Wall time | Verified result |
|---|---:|---|
| Native JSONL convert | 0.664 s | 80 records from 80 source rows; 20 groups; three explicit provenance warnings |
| Advantage audit | 0.991 s | 20/20 within tolerance; maximum deviation `9.44e-9` |
| Diagnose | 0.249 s | 20 reliable groups; 10 zero-variance; 0 all-wrong auxiliary-variance; traceable group index |
| Total | 1.905 s | All four process exit codes (import + three commands) were 0 |

This is automated timing, not an independent human usability trial. It excludes
installation and is far below ten minutes on the review machine. The base wheel
has no parquet reader: a direct-parquet attempt without `pandas`/`pyarrow`
failed with an actionable message and created no output. Direct parquet reading
was verified in the TRL environment; the base wheel path uses the public JSONL
export.

## Source Regression and Legacy CLI

- `uv run --offline --no-sync ruff check .`: passed.
- Full CPU pytest: **279 passed**, one third-party PEFT/Transformers warning.
- Legacy `tool_use` demo: 64 predictions, mean verifier task reward
  `0.828125` (53/64).
- Legacy `text_to_sql` demo: 72 predictions, mean verifier task reward
  `0.736111...` (53/72).
- Real V4 dev reproduction with `B2_hard_3ep_s17`: 360 predictions,
  `339/360 = 94.17%` item-strict and `40/60 = 66.67%` scenario four-cell.
- `uv.lock` records package version `5.0.0`.
- V4.5's accepted 270-test suite, real policy evidence, historical CPU audits,
  and V4 research artifacts were not modified or retrained.

## Limits and Unverified Scope

- Only the stated TRL `0.29.1` + Transformers `5.27.1` + `log_completions`
  configuration was measured. Other TRL versions, reward aggregation/scaling
  modes, schedule settings, vLLM, tool use, multimodal data, multi-rank shards,
  and alternate chat/decoding settings are not claimed.
- Native per-completion parquet lacks prompt/group candidate IDs, exact token
  counts, truncation, independent evaluation, and per-item KL/entropy/clip.
  Grouping is derived from validated native row order and requires one complete
  generation batch per logged step. Absence of truncation marks is not proof of
  complete generation; whitespace lengths are not tokenizer-exact.
- Advantages are scalar recomputations. They are not gradients, token-level
  losses, PPO clipping statistics, or optimizer updates. The optional V4.5
  gradient helper still accepts explicit vectors only.
- `verl` was not marked verified: it is not installed in the project
  environment and no real `verl` trajectory plus independent recomputation was
  obtained. The release does not infer support from similar field names.
- No human usability trial or second-model review was performed. No GPU
  training beyond the 5-step local validation run was started.

## Completion

The V5.0 success criteria are met to the extent stated above: real native TRL
rows were converted, diagnosed, numerically checked, traced to source, and
packaged for offline CPU use, with unsupported claims withheld. Work stops at
V5.0; V5.1 was not started.
