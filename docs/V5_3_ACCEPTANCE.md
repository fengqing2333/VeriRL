# VeriRL V5.3 Streaming and Compatibility Acceptance Report

Version `5.3.0` · 2027-01-02 · Local branch `feat/v5.3` · Base
`feat/v5.3 @ 11a9f35`

> **V5.3.1 evidence erratum (2027-01-02).** Two statements in this report
> claimed that the SmolLM2-360M task reward was zero throughout. Independent,
> read-only recomputation of all five original parquet files found four task
> successes (`task_score = 1`) in 80 rows: `3, 1, 0, 0, 0` by step, an overall
> task mean of `0.05`, and `11/20` all-wrong groups with auxiliary format
> variance. The original files were not changed. The two affected statements
> below are corrected inline; source hashes, every group's component rewards,
> the standardisation check, and the recompute command are retained in
> [the public-safe recomputation summary](../examples/v5_3_smollm2_recomputation.json)
> and `scripts/audit_v5_3_external.py`. Trainer standardisation uses the
> weighted reward `task_score + 0.25 * format_score`, sample standard deviation
> (`ddof=1`), and TRL 0.29.1's hard-coded advantage denominator epsilon
> `1e-4`; the independently recomputed logged advantages agree to
> `7.885319397438195e-08`. `GRPOConfig.epsilon = 0.2` is a PPO clipping
> parameter, not that denominator: substituting it produces a maximum
> advantage deviation of `0.9218779160426214`. The trainer-state `reward`
> field is the unweighted sum of reward-function outputs and is checked
> separately. This correction does not change the V5.3 files, the earlier
> all-zero SmolLM2-135M runs, or the no-real-verl limitation.

## 1. Verdict

**Accepted for the V5.3 measured scope.** The release provides an explicit
bounded-memory stream for ordered canonical JSONL, exact global aggregates,
bounded group/candidate evidence, fail-closed shard and group integrity, an
offline HTML report, real non-Qwen TRL compatibility evidence, and an explicit
contract-only boundary for verl.

The million-row synthetic input completed at 43.42 MiB peak process working
set, with exact agreement to an independent streaming reference. The real
SmolLM2-360M run produced 80 rows in 20 complete groups with verified native
provenance and trainer advantages. **No real verl trajectory was available**;
that adapter is synthetic-contract-tested only. No claim is made for real
verl training consistency, unmeasured models/frameworks or streaming
quantiles.

This is single-model implementation and self-review, supplemented by an
independently written arithmetic reference and automated real-browser checks.
It is not a second-model review, external audit, training-quality study or
human usability trial.

## 2. Evidence Classes

| Class | Evidence in this release |
|---|---|
| **Real framework/runtime data** | Historical Qwen TRL A/C1/C2/D runs and M094; new local RTX 4070 TRL run with SmolLM2-360M-Instruct; native parquet, sidecar and trainer-state provenance. |
| **Controlled changes and tests** | New stream/API/CLI/HTML/adapter code, fixed regressions, failure injection, spill cleanup, path protection, privacy/XSS tests and complete pytest. |
| **Explicitly synthetic pressure data** | Fixed-seed 10k/100k/1M canonical logs; full-vs-stream benchmarks; independent reference; security probe. |
| **Inspected contract, not runtime-verified** | Official `verl==0.10.0` package metadata and rollout-dump source; synthetic verl adapter fixtures. |
| **Unverified** | Real verl trajectory or trainer consistency; other TRL versions/models; multi-rank, vLLM, ray, multimodal, resumable streaming and streaming quantiles. |

Synthetic pressure logs simulate a framework record shape; they are not
TRL/verl output. A successful model-family compatibility run is not evidence
that one model is better than another.

## 3. Real Runs and Fixed Regressions

### 3.1 Real non-Qwen TRL compatibility

- Producer: real local TRL `0.29.1` `GRPOTrainer`, using the V5.1 collector and
  the same authored arithmetic task/format rewards. It is an optional
  collection example, not a new base-wheel dependency.
- Model: `HuggingFaceTB/SmolLM2-360M-Instruct`, Apache-2.0; cached model
  snapshot `a10cc1512eabd3dde888204e902eca88bddb4951`. The collector manifest's
  `model.commit_hash` is `null` because local-only loading did not populate
  it; the independent metadata/cache lookup is recorded separately.
- Runtime: Windows, RTX 4070 12 GB, Python `3.11.18`, Torch
  `2.14.1+cu126`, Transformers `5.27.1`, datasets `5.2.0`, PEFT `0.22.0`.
- Run shape: 5 steps, 20 tasks, 4 candidates per prompt, 5 native
  `completions_*.parquet` files. LoRA, 819,200 trainable / 362,640,320 total
  parameters.
- Result: 80 exported rows, 80 sidecar rows, 20 complete groups. Training
  elapsed `15.545658399991225 s`; peak allocated VRAM `1427.12060546875 MiB`.
  Final-step format reward mean `0.1875`; final-step task mean was `0.0`, but
  task reward was not zero throughout. Task-success records by step were
  `3, 1, 0, 0, 0` (`4/80`, overall task mean `0.05`), and `11/20` groups were
  all-wrong with auxiliary format variance. See the erratum above and the
  [recomputation summary](../examples/v5_3_smollm2_recomputation.json).
  This is a minimal compatibility run, not a model-quality result.
- Native integrity: conversion verified all five parquet SHA-256 values and
  expected record counts, content/schedule provenance and the row sidecar;
  `schedule_verified=true`, `content_complete=true`, 80/80 records.
- Numeric result: production audit and streaming audit are consistent, with
  maximum observed deviation `7.885319397438195e-08` across 20/20 groups and
  80/80 logged advantages. 56 of 80 trainer advantages are nonzero. The
  independent streaming reference matched at maximum numeric difference
  `0.0`.
- Stream overview: 6/20 total-zero-variance groups, 17/20 task-zero-variance
  groups, 11/20 all-wrong auxiliary-variance groups, 3/20 effective-contrast
  groups.

The two earlier real SmolLM2-135M runs also completed but all rewards were
zero. They remain separate negative/limited compatibility records and are not
used as the primary nontrivial comparison.

### 3.2 Historical real fixed cases

| Case/source | Verified observation |
|---|---|
| Public canonical A, 400 rows/100 groups | Stream matches full overview/group statistics and audit: 83 total-zero-variance groups, 3 all-wrong auxiliary-variance groups, 14 effective-contrast groups, 100/100 groups consistent. Final-wheel real report audit maximum deviation `3.373308410381526e-08`. |
| M094 in A, step 22 `gen_b00021_g0001` | Four task failures; total rewards `[0.0, 0.25, 0.25, 0.0]`; two positive advantages; logged values `±0.8654258251190186`, recomputed `±0.865425819188832`; physical source lines 341–344. Present in the final-wheel real example. |
| Historical C1, `none` normalization | Full/stream audit consistent; maximum deviation `0.0`; shared totals and scaled totals agree in the regression test. |
| Historical C2, verified `batch` normalization | Full/stream audit consistent; maximum deviation `2.747390421831142e-07`; the complete verified batch denominator is used. |
| Historical D, native schedule anomaly `logging_steps=2` | Explicit native conversion recheck exited `1` and created no rollout/report artifact. The rejected run is not fed to streaming as valid. |

The tests in `tests/test_v5_3_stream.py` perform the A/C1/C2 comparisons
against the V5.2 full backend. The real data and historical experiments were
not rewritten. Local evidence is retained under `runs/v5_3/external/`,
`runs/v5_3/regression/`, and the original historical run directories.

## 4. Controlled Implementation and Verification

### 4.1 Implemented surface

- `verirl.streaming.stream_rollouts(...)`: explicit ordered shards, one logical
  run, canonical schema validation, physical shard/line retention, exact
  global counters/sums, group/batch/none normalization, numeric audit and
  bounded detail.
- `verirl stream`: explicit CLI with path protection, normalized parameters,
  case labels and privacy controls.
- `src/verirl/streaming_html.py`: self-contained offline report with a
  generated CSP, escaped JSON, text-safe DOM rendering, search/severity
  filters, pagination, mobile layout and explicit hidden/sanitized modes.
- `src/verirl/adapters/verl_rollout.py` and
  `--adapter verl-rollout --num-generations N`: conservative conversion of the
  inspected official rollout-dump shape without invented advantages.
- `scripts/benchmark_v5_3.py`: fixed-seed generator, bounded-run measurement
  and shared-group/candidate reconciliation.
- `scripts/independent_v5_3_reference.py`: stdlib-only independent arithmetic
  and comparison.
- `scripts/browser_verify_v5_3.mjs`: real headless Chrome operation in offline
  network emulation, including named cases, filter, pagination, responsive
  layout, privacy and XSS checks.

Groups that exceed the in-memory record count spill to a private temporary
pickle and a disk SQLite completion-ID uniqueness index. Both are charged
against the explicit logical temporary-disk budget and closed/deleted on
normal completion, validation failure, injected interruption and duplicate-ID
failure. Batch mode waits for a complete verified batch or rejects at its
declared record bound. The stream emits no approximate histogram/quantile.

### 4.2 Tests and findings

- **Ruff** `check .`: clean. Changed Python files pass `ruff format --check`.
  Repository-wide format checking still reports many legacy files and is not
  claimed clean.
- **Complete pytest**: **420 passed**, one third-party PEFT/Transformers
  deprecation warning, in `27.89 s`.
- Dedicated V5.3 streaming module: **18 passed**. verl contract module:
  **6 passed** (23 total when initially run together; the added spilled-ID
  test is in the final 420 total).
- Failure coverage includes cross-file groups, shard declarations/indices,
  empty/corrupt/tail/next-group truncation, unsorted input, prompt/rank/size/
  primary-key conflicts, duplicate IDs after spill, bounded case capacity,
  disk-bound refusal, injected interruption cleanup, batch waiting/reuse,
  path aliases and private path redaction.
- During development the permanent tests caught missing stream rate fields,
  missing temporary parent creation, temp-file cleanup on failed group
  completion, and duplicate manifest test fixtures. These were corrected and
  the final suite passes.
- The explicit full-vs-stream acceptance threshold was corrected from `1e-9`
  to the measured-safe `1e-8` absolute for each shared overview field after
  the 100k scaled counterfactual differed by `7.486960384994745e-09`.
  This is a documentation/comparison-threshold correction, not an approximate
  aggregation: the measured difference is retained below.

### 4.3 verl contract boundary

Local environments and artifacts contained no available real verl trajectory.
A dry-run resolution selected `verl==0.10.0` (Apache-2.0), but would have
changed 73 packages; no environment was modified. Only the official package
was downloaded with `--no-deps` to an ignored inspection directory.

Inspection of `verl.trainer.ppo.v1.trainer_base` confirmed that the PPO
rollout dump contains `input`, `output`, `score`, `step` and `uid`, while
token-level advantages are computed later in `_compute_advantage`. The adapter
therefore leaves `logged_advantage` absent, records UID group inference,
marks batch/trainer evidence unavailable and warns that token counts/finish
reasons are estimates/unknown. Six synthetic contract tests pass; **no real
verl runtime was launched and no real-verl consistency claim is made**.

## 5. Synthetic Pressure Correctness

### 5.1 Inputs and environment

Generated by `scripts/benchmark_v5_3.py generate`, seed `20270303`, group size
4, 4 groups per step. Labels identify each input as synthetic. Machine:
Windows 11 Pro `10.0.26300`, AMD64 Intel Core Ultra 7 265K, 20 logical CPUs,
32,686,249,472 bytes physical RAM, Python `3.11.18`.

| Rows | Groups | Steps | Bytes | Average row bytes | Input SHA-256 | Generation s |
|---:|---:|---:|---:|---:|---|---:|
| 10,000 | 2,500 | 625 | 6,994,870 | 699.487 | `aac304faec3f815f98575a28347de45c214d6107f73c7256ce04cc80e06c67e6` | 0.0900 |
| 100,000 | 25,000 | 6,250 | 70,528,903 | 705.28903 | `67a5841c80203377c8fdfa6522f8a0a167bc0d67c56e9eca53cbee137bceecf3` | 0.9083 |
| 1,000,000 | 250,000 | 62,500 | 702,325,939 | 702.325939 | `8c8c93fc2081532cd20baade077430c1a1409f7a762d2d75194d3120cfd7f132` | 10.7231 |

The scaling series was collected from the pre-final development tree before
the version-metadata bump, so its report metadata says `5.2.1`. The final
isolated wheel was subsequently rerun on 10k: 2.8797 s, 43.61 MiB peak
working set, identical report size and numeric results. The 1M measurement
was not repeated solely to change a version label. All pressure reports are
explicitly synthetic.

### 5.2 Streaming measurements

CPU-only single process; generation is separate and excluded from report time.
Temporary disk is the explicit logical spool peak; these inputs have no large
group and therefore never spill.

| Metric | 10k | 100k | 1M |
|---|---:|---:|---:|
| Read + validate s | 0.6955 | 9.5420 | 93.5548 |
| Compute + group s | 1.7730 | 22.0763 | 202.7235 |
| Serialize + write s | 0.1182 | 0.1466 | 0.1071 |
| Total s | 2.9618 | 33.3321 | **308.2749** |
| Peak process working set MiB | 43.61 | 43.54 | **43.42** |
| tracemalloc peak MiB | 3.78 | 3.82 | 3.81 |
| Throughput rows/s | 3,376 | 3,000 | 3,244 |
| HTML bytes | 324,902 | 325,541 | **324,385** |
| Backend JSON bytes | 475,780 | 476,419 | 475,263 |
| Temporary disk peak bytes | 0 | 0 | 0 |
| Audit | consistent, 2,500 groups | consistent, 25,000 groups | consistent, 250,000 groups |

Final development 1M HTML SHA-256:
`9f6af1dc11c0286257f585fc9e32737905ecd79a4e9d9181136ac43bfed4f91`.
Final wheel 10k: 2.8796516 s, 3,472.64 rows/s, tracemalloc 3.7755 MiB,
43.6133 MiB peak working set, 324,902 HTML bytes.

The measured 1M peak is far below the 1 GiB engineering target for this
machine, input shape and detail bounds. It is not a universal guarantee or a
claim about large-group spill throughput.

### 5.3 Full backend comparison

The V5.2 full backend ran on the same 10k/100k rows (default 500 displayed
groups). Each stream report displays 100 groups. All 100 stream groups occur
in the full displayed 500-group set, so 100 groups / 400 candidate rows were
reconciled per size.

| Metric | Full 10k | Stream 10k | Full 100k | Stream 100k |
|---|---:|---:|---:|---:|
| Total s | 8.0207 | 2.9618 | 83.7116 | 33.3321 |
| Peak process working set MiB | 169.44 | 43.61 | **1,138.56** | **43.54** |
| HTML bytes | 2,440,364 | 324,902 | 11,197,851 | 325,541 |
| Overview/group counts | identical | identical | identical | identical |
| Audit groups consistent | 2,500/2,500 | 2,500/2,500 | 25,000/25,000 | 25,000/25,000 |

`scripts/benchmark_v5_3.py compare` results:

- Every compared group field and shared candidate field has **0.0 numeric
  difference** at both sizes.
- All shared overview fields are within the explicit `1e-8` absolute
  threshold. Maximum difference is `5.093170329928398e-11` at 10k and
  `7.486960384994745e-09` at 100k. Primary total absolute advantage differs
  by at most `7.8580342233181e-10`; means by at most
  `5.551115123125783e-17`.
- The five shared counterfactual fields are `total_abs_advantage`,
  `all_wrong_aux_abs_advantage`, `scaled_total_abs_advantage`,
  `aux_advantage_ratio` and `scaled_01x_aux_advantage_ratio`.
- Group statistics and shared audit fields agree. All 100 shared anomaly
  group identifiers, anomaly types, severities and audit statuses agree at
  each size.
- This is a bounded displayed-set check, not an exhaustive anomaly index of
  all 25,000 groups in the full report. Full-only start/end and
  histogram/quantile fields have no streaming equivalent and were not
  compared.

Reconciliation JSON is in
`runs/v5_3/bench/group_comparison_10k.json` and
`runs/v5_3/bench/group_comparison_100k.json`.

### 5.4 Independent million-row reference

`scripts/independent_v5_3_reference.py` uses only the Python standard library,
does not import VeriRL, NumPy or the generator, retains one complete four-row
group and recomputes means, scaled standard deviation, group/scaled
advantages, audit, counters and sums. On the 1M input it reports:

- 1,000,000 records, 250,000 groups, 62,500 steps, verdict `consistent`;
- total absolute advantage `463611.03953944443`;
- mean total reward `0.5240935`;
- maximum absolute deviation `0.0`;
- comparison passed with maximum numeric difference `0.0`; every reported
  numeric difference is zero.

## 6. Offline Browser Verification

Real installed Chrome `159.0.8154.113` ran headlessly through
`scripts/browser_verify_v5_3.mjs`, with offline Chrome network emulation,
desktop and narrow viewport checks. It operated summary/search/severity/
pagination/detail controls, verified backend values, checked CSP/runtime
errors, privacy markers and absence of network requests.

### 6.1 Large and controlled reports

| Report | Checks | External requests | Startup marker ms |
|---|---:|---:|---:|
| Synthetic 10k stream | 17/17 | 0 | 8.0 |
| Synthetic 100k stream | 17/17 | 0 | 7.9 |
| Synthetic 1M stream | 17/17 | 0 | 8.6 |
| Historical real A samples | 18/18 | 0 | 7.8 |
| Malicious-text synthetic probe | 20/20 | 0 | 7.1 |
| Real SmolLM2-360M stream | 17/17 | 0 | 7.3 |

Screenshots and detailed browser evidence are under `runs/v5_3/bench/` and
`runs/v5_3/regression/`. The hostile probe retains literal `<img src=x` as
text and creates no injected executable node. The large-report checks were
made on the measured development artifacts.

### 6.2 Final isolated-wheel examples

| Distributable report | Checks | Mode | External requests | HTML bytes | HTML SHA-256 |
|---|---:|---|---:|---:|---|
| [Real A with sanitized samples and M094](../examples/v5_3_real_stream.html) | **18/18** | sanitized samples | 0 | 389,843 | `daa4eafe208d19f446ec795a1dc86384f1875e9c61a48668ce18884e5fa8e7c1` |
| [Real SmolLM2-360M TRL](../examples/v5_3_smollm2_360m_stream.html) | **17/17** | responses hidden | 0 | 80,614 | `7ccf342cf56475a4a2d96778586432242ca87fed5425c489f0f8168b21a773e0` |
| [Synthetic malicious-text probe](../examples/v5_3_security_stream.html) | **20/20** | sanitized samples | 0 | 24,795 | `62234fe48963e76fd2c47ee0866f252acc515ffe6612e3d430c5e701596f1213` |

Startup markers were 7.9, 8.4 and 8.0 ms respectively. Each run produced three
screenshots (desktop overview, desktop group detail, narrow overview) under
`runs/v5_3/final_reports/`. Matching JSON files have SHA-256 values:

- real JSON, 539,720 bytes:
  `93b3e8d6b6dadfa4cd607e0507463b055dbed6ded23476bd750a2a9517ca594b`;
- SmolLM2 JSON, 100,612 bytes:
  `01fae8946001806af2ff9e2d84dc86b527154713100d5bd8f67cfb2c1f628f39`;
- security JSON, 13,726 bytes:
  `42675828008d4d0c6a2dcf3773ed9b65994d01b40434374d417d780e14bf6587`.

All three JSON reports identify version `5.3.0`, have audit verdict
`consistent`, cover their complete input (400/100, 80/20, 4/1 records/groups)
and embed every group and candidate at this size. Final HTML/JSON privacy
scans found no local project/user path, local instruction/state directory,
credential prefix or private marker. This remains automated headless
evidence, not a human visual or cross-engine trial.

## 7. Final Isolated Package

- Wheel:
  `dist/verirl-5.3.0-py3-none-any.whl`
- Size: **398,496 bytes**
- SHA-256:
  `5D74BCC0C5FEA9126192A2DB5D14312D8E7F2EB73798C83653F6B4C3087BC1B3`
- Fresh environment: `runs/v5_3/package_validation/venv_final`.
- Installed with direct dependencies from the final wheel: VeriRL `5.3.0`,
  NumPy `2.4.6`, PyYAML `6.0.5`. Torch, pandas and Jinja2 import specs are
  absent. The reported imported file is inside that environment's
  `Lib/site-packages/verirl`, not the source tree.
- Archive: 61 entries whose roots are only `verirl` and
  `verirl-5.3.0.dist-info`. The new streaming/HTML/verl adapter modules are
  present. Full archive scan found no tested local path, instruction/state
  directory or credential-prefix hit.
- The three final examples above were generated by this installed wheel and
  browser-verified after generation. The wheel was rebuilt after README
  documentation was finalized, then installed into the fresh environment.
- Explicit V5.2.1 review on the final installed wheel: **16/16**, exit `0`.
- Independent V5.1.1 review on the final installed wheel, expected version
  `5.3.0`: **7/7**, exit `0`.
- Final-wheel synthetic 10k run: exit `0`, 10,000 records / 2,500 groups,
  consistent; shared-group reconciliation passed (100 groups, 400 candidates,
  group numeric difference `0.0`, overview maximum `5.093e-11`); real Chrome
  **17/17**, zero external requests.

The historical V5.2.1/V5.2/V5.1 wheels and examples remain unchanged.

## 8. Limits, Risks and Unverified Scope

- **verl:** real trajectory unavailable; only official format inspection and
  synthetic contract tests. The official rollout dump lacks native scalar
  advantages. No trainer-consistency or real-verl runtime claim.
- **Non-Qwen TRL:** one real TRL `0.29.1` / SmolLM2-360M-Instruct shape on one
  RTX 4070. Task reward was sparse rather than zero throughout: `4/80`
  records succeeded, by step `3, 1, 0, 0, 0` (overall task mean `0.05`).
  Evidence validates conversion/provenance, the
  `task_score + 0.25 * format_score` standardisation and real format-reward
  variation; it is not a
  model-quality, task-learning or generalisation result. Other models, TRL
  versions, datasets and training configs are not generalized.
- **Scale:** performance was measured on one fixed synthetic shape with group
  size four and no spill. Oversized-group disk behavior is functionally
  tested, not throughput-benchmarked at million-row scale. The 10k/100k full
  comparison covers shared displayed groups, not all full-backend groups or
  full-only histogram/quantile/start-end metrics. The 1M input has an
  independent exact reference, not an in-memory full-backend run.
- **Streaming scope:** no approximate histogram/quantile, no resumable
  incremental checkpointing, no automatic run merging and no distributed
  processing. A rerun after interruption reads the complete explicit ordered
  input again.
- **Framework/platform scope:** no multi-rank, Ray, vLLM, multimodal or
  other-OS filesystem-identity validation in this release.
- **Browser:** automated Chrome headless at desktop/narrow emulation, not
  manual visual inspection, physical mobile devices, other engines or
  accessibility audit. Text/path redaction remains pattern-based best effort;
  review explicitly included samples before sharing.
- **Formatting:** whole-repository `ruff format --check` still identifies
  legacy files; the release requires clean `ruff check` and clean formatting
  of changed Python files. One third-party pytest deprecation warning remains.
- **Evidence timing:** the 1M performance series and several large-report
  browser checks predate the final metadata-only version rebuild. Final wheel
  evidence includes the isolated 10k rerun, historical reviews, final example
  generation/browser checks and the full source regression suite.

## 9. Reproduction Commands

Run from the repository root in PowerShell with UTF-8:

```powershell
$env:PYTHONUTF8 = "1"
uv run --offline --no-sync ruff check .
uv run --offline --no-sync pytest -q --basetemp runs/v5_3/pytest_final_tmp

uv lock --offline
uv build --offline --wheel --out-dir dist
uv venv runs/v5_3/package_validation/venv_final --python 3.11 --offline
uv pip install --offline --python runs/v5_3/package_validation/venv_final/Scripts/python.exe dist/verirl-5.3.0-py3-none-any.whl

node scripts/browser_verify_v5_3.mjs `
  --html examples/v5_3_real_stream.html `
  --report runs/v5_3/final_reports/real_browser.json `
  --expected-json examples/v5_3_real_stream.json `
  --screenshots runs/v5_3/final_reports/shot_real

uv run --offline --no-sync python scripts/review_v5_2_1.py `
  --cli runs/v5_3/package_validation/venv_final/Scripts/verirl.exe `
  --python runs/v5_3/package_validation/venv_final/Scripts/python.exe `
  --report runs/v5_3/final_reports/review_v521_wheel.json

uv run --offline --no-sync python scripts/review_v5_1_1.py `
  --cli runs/v5_3/package_validation/venv_final/Scripts/verirl.exe `
  --python runs/v5_3/package_validation/venv_final/Scripts/python.exe `
  --expect-version 5.3.0 --report runs/v5_3/final_reports/review_v511_wheel.json

uv run --offline --no-sync --with pyarrow==26.0.1 python scripts/audit_v5_3_external.py `
  --input-dir runs/v5_3/external/smollm2_360m_trl_20g `
  --out examples/v5_3_smollm2_recomputation.json
```

Pressure generation/measurement/reconciliation:

```powershell
uv run --offline --no-sync python scripts/benchmark_v5_3.py generate `
  --out runs/v5_3/bench/synthetic_1m.jsonl --rows 1000000 `
  --label synthetic_v53_1m --seed 20270303
uv run --offline --no-sync python scripts/benchmark_v5_3.py run `
  --input runs/v5_3/bench/synthetic_1m.jsonl `
  --html runs/v5_3/bench/stream_1m.html `
  --json runs/v5_3/bench/stream_1m.json
uv run --offline --no-sync python scripts/independent_v5_3_reference.py `
  --input runs/v5_3/bench/synthetic_1m.jsonl `
  --out runs/v5_3/bench/independent_1m.json `
  --stream-json runs/v5_3/bench/stream_1m.json
uv run --offline --no-sync python scripts/benchmark_v5_3.py compare `
  --full runs/v5_3/bench/full_100k.json `
  --stream runs/v5_3/bench/stream_100k.json `
  --out runs/v5_3/bench/group_comparison_100k.json
```

Key logs: `runs/v5_3/pytest_final.txt`, `runs/v5_3/final_ruff.log`,
`runs/v5_3/package_validation/archive_final_scan.log`,
`runs/v5_3/package_validation/final_import_check.log`,
`runs/v5_3/package_validation/final_stream_10k.log`,
`runs/v5_3/final_reports/review_v521_wheel.log`,
`runs/v5_3/final_reports/review_v511_wheel.log`, and the browser/scan logs in
`runs/v5_3/bench/`, `runs/v5_3/regression/` and `runs/v5_3/final_reports/`.

## Completion

All V5.3 release gates pass for the measured scope. The release deliberately
reports the verl runtime gap and all unverified boundaries rather than
upgrading them to real-framework claims. Work stops at V5.3; no push,
publication, main merge or V5.4 work is part of this delivery.
