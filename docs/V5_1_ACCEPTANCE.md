# VeriRL V5.1 Acceptance Report

Version `5.1.0` · 2027-01-02 · Branch `feat/v5.1` · V5.0 baseline `d4ed1f2`

## Verdict

**Accepted for the V5.1 measured scope.** VeriRL now rejects invalid numeric
audit inputs without leaving misleading artifacts, verifies the TRL logging
schedule before inferring groups, supports observed group-ID sidecars and all
three measured TRL `sum_then_normalize` scalings, and reports real 100-group
training evidence plus a natural reward-shaping diagnostic case.

This is a **single-model implementation and self-review with an independent
arithmetic program**. It is not a second-model review, human usability study,
or external audit.

V5.1 implementation and evidence commit: `920e3ea`
(`feat(v5.1): validate TRL training evidence and diagnostic reliability`).
The preceding fail-closed validation commit is `51c2cec`. The final
acceptance-record commit is the local commit that adds this file. Work stops at
V5.1; no V5.2 work, push, publication, or merge to `main` was performed.

## What Was Actually Delivered

### 1. Numeric and parameter validation

- `src/verirl/numerics.py` centralizes finite real validation, strict integer
  and `ddof` validation, finite summation, numerically stable means and
  standard deviations, strict standards-only JSON parsing/serialization, and
  atomic writes.
- `AdvantageAuditConfig`, `DiagnosticConfig`, `compute_group_advantages`, and
  schema field/total validation reject NaN, infinities, wrong types, non-positive
  epsilon, negative tolerance, invalid `std_ddof`, and impossible overflow.
- CLI `--tolerance inf`, `--tolerance nan`, `--eps nan`, `--eps inf`,
  non-positive epsilon, and negative tolerance fail with exit `1`, an explicit
  error, and no Markdown/JSON artifact.
- Zero tolerance remains legal and tested for exact agreement.
- Canonical JSONL, generic, and legacy TRL adapters reject non-standard JSON
  constants. Diagnostic and audit serializers refuse non-finite output and
  validate before writing either requested file.
- Audit reports include a verdict, record/group coverage, missing logged
  advantages, source file and physical line, denominator information, and
  per-candidate recomputation. Zero groups, total-only rows, inferred grouping,
  partial missing advantages, and unavailable group integrity never pass.

### 2. Group reconstruction and schedule safety

- The installed TRL `0.29.1` source contract was inspected. Its
  `_logs` deques are bounded by `generation_batch_size`, and logging tags the
  currently retained rows with the current global step.
- Run-directory `provenance.json` is auto-discovered; unsupported schedules are
  rejected before group conversion. A real `logging_steps=2` run generated 40
  groups (160 sidecar rows) but wrote only 20 groups (80 native rows, five
  files). Conversion exited `1`, named the unsupported schedule, and created no
  output.
- `--group-sidecar` joins independently observed generation-batch/group/prompt
  IDs row-for-row. It validates all reward columns, prompt, completion,
  advantage, group size, candidate order, and count. It can disambiguate
  repeated rendered prompts, but does not override an unsupported schedule.
- The strict V5.0 no-sidecar path is retained with explicit row-order
  assumptions. Tests cover whole-group reorder, within-group shuffle,
  cross-group mixing, repeated rendered prompts, compatible repeated steps,
  missing rows, duplicate source rows, cross-file spans, cross-step splits,
  incomplete groups, and legal identical model outputs.

### 3. Reward normalization and independent recomputation

- `audit-advantages --normalization group|batch|none` supports TRL
  `sum_then_normalize`: group-standard-deviation scaling, per-generation-batch
  scaling, and no std scaling while still subtracting the group mean.
- The production audit reports all components, weighted totals, group mean/std,
  denominator, recomputed/native advantages, absolute deviations, coverage, and
  verdict.
- `scripts/audit_v5_1_advantages.py` imports no VeriRL, Torch, or TRL module.
  It validates native parquet and sidecar values, recomputes with Python
  `math`/`fsum`, and writes failed rows, quantiles, and coverage.

## Real TRL Training Evidence

Hardware/runtime: one local RTX 4070 12 GB, driver 621.24; TRL `0.29.1`;
Python `3.11.18`; Torch `2.14.1+cu126`; Transformers `5.27.1`; Datasets
`5.2.0`; PEFT `0.22.0`; bf16 LoRA r=4. The data are deterministic authored
arithmetic tasks; A uses 100 unique questions. The per-item rows, scalar
advantages, wall times, and peak VRAM are real trainer measurements.

The shared base is a real five-step, 20-group run with weight `0.25`, group
scaling, and `logging_steps=1`. B and C differ from this base only in the
listed weight/normalization setting. D changes `logging_steps` to 2 and
extends to 10 optimizer steps to exercise five log events; its task and reward
settings otherwise match the base. A is the separate expanded 25-step run.

| ID | Model | Steps | Aux weight | `scale_rewards` | `logging_steps` | Real candidate rows | Complete groups | Unique prompts |
|---|---|---:|---:|---|---:|---:|---:|---:|
| Shared base | Qwen2.5-1.5B-Instruct | 5 | 0.25 | group | 1 | 80 | 20 | 20 |
| A | Qwen2.5-1.5B-Instruct | 25 | 0.25 | group | 1 | 400 | 100 | 100 |
| B1 | Qwen2.5-1.5B-Instruct | 5 | 0.10 | group | 1 | 80 | 20 | 20 |
| B2 | Qwen2.5-1.5B-Instruct | 5 | 1.00 | group | 1 | 80 | 20 | 20 |
| C1 | Qwen2.5-1.5B-Instruct | 5 | 0.25 | none | 1 | 80 | 20 | 20 |
| C2 | Qwen2.5-1.5B-Instruct | 5 | 0.25 | batch | 1 | 80 | 20 | 20 |
| D | Qwen2.5-1.5B-Instruct | 10 | 0.25 | group | 2 | 160 generated / 80 logged | 40 generated / 20 logged | 40 generated |
| E | Qwen2.5-0.5B-Instruct | 5 | 0.25 | group | 1 | 80 | 20 | 20 |

Measured trainer wall time totals `42.966` seconds across these eight runs
(range 3.26–15.06 s; model load excluded). Peak allocated VRAM was
3248–3521 MiB for the 1.5B runs and 1469.79 MiB for the 0.5B run. These are
short compatibility runs, not training-quality or throughput comparisons.

Every producer manifest records model/config/runtime details, task and file
hashes, exact training configuration, elapsed time, VRAM, native-file hashes,
export hash, sidecar hash/count, and scope notes.

## Numerical Verification

Primary predeclared tolerance: absolute error `<= 1e-5`. Actual results:

| ID | Normalization | Production audit | Independent audit | Groups | Records | Maximum absolute deviation |
|---|---|---|---|---:|---:|---:|
| A | group | consistent | pass | 100/100 | 400/400 | `3.373308410381526e-08` |
| Shared base | group | consistent | pass | 20/20 | 80/80 | `9.439487858031725e-09` |
| B1 | group | consistent | pass | 20/20 | 80/80 | `5.2817033246999046e-08` |
| B2 | group | consistent | pass | 20/20 | 80/80 | `9.439487858031725e-09` |
| C1 | none | consistent | pass | 20/20 | 80/80 | `0.0` |
| C2 | batch | consistent | pass | 20/20 | 80/80 | `2.747390421831142e-07` |
| E | group | consistent | pass | 20/20 | 80/80 | `6.540461683357535e-08` |

Production and independent group counts, coverage, and maximum deviations
agree. No tolerance was widened. No failed rows occurred. D has no numerical
verdict because its logging schedule is refused.

## Natural Diagnostic Case and Controls

The A run has 100 groups: 83 total-zero-variance, 14 effective-contrast, and
three all-wrong groups with non-zero auxiliary format variance. All three are
natural outputs:

- step 6, `gen_b00005_g0002`, prompt M028;
- step 15, `gen_b00014_g0003`, prompt M076;
- step 22, `gen_b00021_g0001`, prompt M094.

For the first group, raw completions are `586`, `62 * 12 - 38 = 704 -`, `456`,
and `494`. Task rewards are all zero; format rewards are `[1, 0, 1, 1]`;
weighted totals are `[0.25, 0, 0.25, 0.25]`. Recomputed scalar advantages are
`[0.4996003197, -1.4988009592, 0.4996003197, 0.4996003197]` and agree with the
trainer within `3.37e-8`. The raw native row/file, prompt, source line, rewards,
and both advantage values are in the public casebook.

The diagnostic explicitly does not claim reward hacking or intent: independent
`eval_success` labels are absent. Controls establish:

- true negative on real all-correct, mixed, and all-wrong/equal-auxiliary
  groups;
- true negative on an explicitly labelled all-correct text copy with varied
  auxiliary labels;
- true positive on the natural groups and on an explicitly labelled recall
  control where all candidates fail, primary failed rewards vary below the
  gate, and auxiliary rewards vary;
- missing primary labels make group metrics unavailable with source-addressable
  reasons;
- one missing logged advantage yields `insufficient_evidence`, `passed=false`,
  and no complete-group coverage;
- fixed real text with weights `0.25`, `0.025`, and `0`: group-normalized
  advantages remain near scale-invariant at 0.1x (`eps=1e-4`, `ddof=1`) and
  become all zero at weight zero. These are scalar advantages on unchanged
  text, not newly trained runs or gradient contributions.

## Extended Model, verl, and Performance

### Second model

Qwen2.5-0.5B-Instruct + LoRA completed a real five-step, 20-group TRL run.
Conversion, production audit, independent audit, and diagnosis passed;
maximum scalar-advantage deviation was `6.540461683357535e-08`.

### verl

**Not verified.** Neither the base nor TRL environment has `verl` installed,
and no real authorized `verl` trajectory was available locally. No synthetic
substitute or similar-field-name inference is claimed.

### Large synthetic logs

`scripts/benchmark_v5_1.py` explicitly labels logs synthetic. Three serial
process runs per size on Windows 10 build 26300, Python `3.11.18`, Intel64
Family 6 Model 198, 20 logical CPUs (no GPU) measured:

| Size | Groups | Load → diagnose → audit → serialize | Peak working set | Digest stability |
|---:|---:|---:|---:|---|
| 10,000 | 2,500 | 3.617–3.640 s | 145.7–146.7 MiB | identical across 3 runs |
| 100,000 | 25,000 | 39.141–39.209 s | 1060.9–1066.4 MiB | identical across 3 runs |

The audit was consistent for every synthetic group. The stable 100k SHA-256
report digest was `b125964d2629e2ce92d024787cfe9c307f8aad4d04ba9ac4fb721ff9ded8ac29`.
This measures the CPU diagnostic pipeline, not trainer throughput.

## Automated Regression

- `uv run --offline --no-sync ruff check .`: passed.
- `uv run --offline --no-sync pytest -q`: **344 passed**, one third-party
  PEFT/Transformers deprecation warning, 18.78 seconds. The run used a fresh
  project-local `--basetemp`.
- New V5.1 tests cover illegal parameter types/values, non-finite rewards,
  weights, advantages and intermediates; zero tolerance; CLI exit codes and
  no-artifact guarantees; JSON input/output constants; total-only and inferred
  evidence; stable overflow handling; audit verdict/coverage; normalization
  `group`/`batch`/`none`; group reorder/shuffle/duplication/missing/shard/cross-
  step cases; provenance schedules; sidecar exact joins; diagnostic controls
  and evidence gaps; and benchmark tool behavior.
- Historical CLI regression with default `R1`:
  - `tool_use`: 64 predictions, mean verifier task reward `0.828125` (53/64);
  - `text_to_sql`: 72 predictions, mean verifier task reward `0.736111...`
    (53/72);
  - both generated rollouts diagnosed successfully.
- V5.0 real sample/direct parquet regression: 80 rows/20 groups,
  20/20 consistent, maximum deviation `9.439487858031725e-09`; diagnosis is
  20 groups, 10 zero-variance, 0 all-wrong auxiliary-variance groups.

## Standalone Package Verification

Artifact: `dist/verirl-5.1.0-py3-none-any.whl`

- Size: `318,901` bytes.
- SHA-256: `B85AA7B3DF5326C5A474ABFECCB72183496EF7BF8BD3CDEFC7BF2091E49EA1F4`.
- Archive entries: 51; roots only `verirl/` and
  `verirl-5.1.0.dist-info/`.
- Base requirements: Python `>=3.11,<3.12`, NumPy `>=1.26`, PyYAML `>=6.0`.
- Contains `numerics.py`, the native sidecar/provenance adapter, and normalized
  advantage audit.
- Entry scan found no local absolute paths, private run directories,
  `AGENTS.md`, `.local/`, or token patterns.

A fresh project-local Python 3.11 environment installed only
`verirl==5.1.0`, `numpy==2.4.6`, and `pyyaml==6.0.5`. Under `python -I`, the
imported module was that environment's `site-packages/verirl/__init__.py`;
neither Torch nor pandas had an import spec. Commands were executed from that
environment using the installed wheel:

| Command | Exit | Wall time | Verified result |
|---|---:|---:|---|
| Diagnose V5.1 100-group public sample | 0 | 0.865 s | 400 records, 100 groups, 3 natural all-wrong auxiliary-variance groups |
| Audit V5.1 sample (`group`) | 0 | 0.620 s | consistent, 100/100 groups, maximum `3.373308410381526e-08` |
| Convert V5.0 native JSONL | 0 | 0.224 s | 80 canonical records from 80 source rows |
| Audit V5.0 converted sample | 0 | 0.214 s | consistent, 20/20 groups, maximum `9.439487858031725e-09` |
| Audit copy with one corrupted total | 1 | — | schema rejects the row, no md/json output |
| Audit with `--tolerance inf` | 1 | — | explicit finite-tolerance error, no md/json output |
| Direct parquet in base environment | 1 | — | actionable missing pandas/pyarrow error, no output |

The four correct commands total `1.923` seconds of automated wall time,
excluding installation. Parquet conversion/conversion with provenance and
sidecar were separately verified in the TRL environment for A/B/C/E and for
the V5.0 direct-parquet regression.

## Reproduce the Shortest Workflow

```powershell
uv run verirl diagnose examples\v5_1_trl_math_100g_rollouts.jsonl `
  --eps 0.0001 --std-ddof 1 `
  --out runs\v51_demo\diagnostic.md --json runs\v51_demo\diagnostic.json

uv run verirl audit-advantages examples\v5_1_trl_math_100g_rollouts.jsonl `
  --eps 0.0001 --std-ddof 1 --tolerance 0.00001 `
  --normalization group `
  --out runs\v51_demo\audit.md --json runs\v51_demo\audit.json
```

Then inspect the natural flagged group's raw answers and evidence in
[the public casebook](../examples/v5_1_diagnostic_casebook.md), and the full
configuration/refusal matrix in
[the validation matrix](../examples/v5_1_validation_matrix.json). For native
parquet, provenance, sidecars, failure modes, and unsupported scope, read the
[V5.1 Guide](V5_1_TRL_GUIDE.md). Detailed thresholds and measurements are in
[the validation report](V5_1_VALIDATION.md).

## Unresolved Issues and Technical Limitations

No known P0/P1 defect remains within the measured scope. The following are
explicit limitations, not hidden failures:

1. **`verl` is unverified** because neither an installed package nor a real
   authorized trajectory was available. The tool does not claim `verl` support.
2. **TRL version/scope**: only `0.29.1` and the stated single-process LoRA
   configuration are verified. Other versions, multi-rank/gathered shards,
   vLLM, tool use, multi-turn rollouts, multimodal input, and other decoders
   are unverified. Provenance with multiple processes is rejected.
3. **Schedule coverage**: `logging_steps=1`, one generation batch per logged
   step, and the stated accumulation/iteration settings are required. D proves
   refusal for `logging_steps=2`; it does not implement recovery of evicted
   batches. A sidecar cannot license an unsupported schedule.
4. **Native telemetry gaps**: tokenizer-exact lengths, finish/truncation
   reasons, and per-candidate KL/entropy/clipping are absent. Whitespace
   lengths remain labeled estimates; missing truncation marks are not proof of
   normal termination. Scalar advantages are not gradients.
5. **Diagnostic inference limits**: no independent `eval_success` labels were
   collected. The natural case is reward-shaping variance under a failed task,
   not a claim of model intent or reward hacking. The all-wrong definition uses
   the configured task-success threshold and numerical `std_tol`; continuous
   task reward values below the gate can still be flagged by the documented
   auxiliary-variance condition.
6. **Performance limits**: benchmark results apply to the recorded CPU/OS/Python
   environment and synthetic row shape. They are not a universal latency or
   memory guarantee, and they do not measure GPU training throughput.
7. **Evidence scope**: B/C/D use a real shared five-step base; the expanded A
   run is separate. The second-model run validates compatibility only. None of
   these runs establishes training-quality improvement.
8. **Review scope**: one model implemented and self-reviewed the work. The
   independent arithmetic program reduces shared implementation bias for that
   calculation but is not an independent laboratory, second model, human
   usability trial, or external security audit.
9. **Optional dependencies**: the base wheel cannot read native parquet by
   design. That path requires the documented optional environment. Its absence
   fails cleanly without output.

## Completion

The feasible V5.1 objectives are complete to the measured scope: validation
hardening, 100-group real TRL training, multi-configuration and normalization
audits, independent recomputation, natural anomaly and control cases, second
model, explicit `verl` non-verification, performance/memory/stability evidence,
automated tests, standalone installation, documentation, and compatibility
matrix. Development stops at V5.1. No V5.2 work was started.
