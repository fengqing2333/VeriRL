# VeriRL V5.1 Validation Protocol and Results

Version `5.1.0` · single-model implementation and self-review with an
independent arithmetic path

> Timing note: the public protocol file was consolidated after the local runs.
> The configuration axes, seed, stopping rules, and absolute tolerance were fixed
> operationally before the official matrix was launched and were not relaxed
> after seeing numerical differences. This is not a claim of external
> pre-registration.

## 1. Questions and stop rules

The validation asks four questions:

1. Does VeriRL reject malformed numeric parameters and non-finite evidence
   instead of producing a misleading pass?
2. Can reconstruction retain or deliberately refuse sampling groups under real
   TRL logging semantics?
3. Does the trainer's recorded scalar advantage agree with two independent
   recomputations across expanded sample size and supported reward modes?
4. Can the diagnostic distinguish natural reward-shaping signals, negative
   controls, and insufficient evidence without claiming reward hacking?

Stop rules:

- A: at least 100 complete groups, four candidates per group, 25 optimizer steps.
- B and the shared five-step base: 20 complete groups, changing only the
  auxiliary weight in `sum_then_normalize` group scaling.
- C: 20 complete groups for each of `scale_rewards="none"` and `"batch"`;
  only the normalization setting changes relative to the shared base.
- D: one intentionally unsupported schedule, `logging_steps=2`, with 10
  optimizer steps. A verified refusal is an acceptable and expected result; a
  result inferred only from divisible row counts is not.
- E: a second locally cached model for 20 groups, if it runs successfully.
- Abstain from adding more training merely to obtain a positive anomaly. The A
  run is inspected once after collection; any reported natural anomaly must come
  from those rows.
- No tolerance is widened after observing a deviation. The primary absolute
  tolerance is `1e-5`; maximum, mean, quantiles, coverage, and failed rows are
  reported separately.

## 2. Environment

| Item | Verified value |
|---|---|
| GPU | One local NVIDIA GeForce RTX 4070, 12 GB, driver 621.24 |
| Base training model | Public cached `Qwen/Qwen2.5-1.5B-Instruct`, bf16, LoRA r=4 |
| Second model | Public cached `Qwen/Qwen2.5-0.5B-Instruct`, bf16, LoRA r=4 |
| Trainer | TRL `0.29.1`, `GRPOTrainer`, `log_completions=True` |
| Runtime | Python `3.11.18`, Torch `2.14.1+cu126`, Transformers `5.27.1`, Datasets `5.2.0`, PEFT `0.22.0`, Accelerate `1.16.0` |
| Parquet readers | pandas `3.1.2`, PyArrow `27.0.0` |
| Data | Deterministic arithmetic tasks authored in `scripts/collect_v5_1_trl_math.py`; first 20 match V5.0; A uses 100 unique questions |
| Sampling | 4 candidates per prompt, 4 prompts per step (16 candidates), temperature 1.0, top-p 1.0, max 16 new tokens |
| Loss and reference | GRPO, one inner iteration, `beta=0`, `loss_type="grpo"`, `sum_then_normalize` |
| Optimization | `max_steps` controls run length; learning rate `1e-6`, seed 17, no checkpoint save |
| Group identity | Observed generation-batch sidecar (`verirl_groups.jsonl`) plus native parquet rows |

The model task and reward functions are authored here. The per-completion rows,
trainer advantages, timings, and GPU memory values are real local trainer
measurements, not synthetic framework output.

## 3. Configuration matrix

The shared base is the 5-step, 20-group calibration run with auxiliary weight
`0.25`, `scale_rewards="group"`, and `logging_steps=1`. B and C differ from that
base only in the listed weight/normalization setting. D sets
`logging_steps=2` and extends the run from 5 to 10 optimizer steps so that five
logging events occur; its task and reward settings otherwise match the base. A
is a separate expanded run with the same base settings but 25 steps and 100
training questions.

| ID | Model | Steps | Aux weight | `scale_rewards` | `logging_steps` | Complete groups | Unique questions | Purpose |
|---|---|---:|---:|---|---:|---:|---:|---|
| Shared base | Qwen2.5-1.5B-Instruct | 5 | 0.25 | group | 1 | 20 | 20 | 5-step reference for B/C/D |
| A | Qwen2.5-1.5B-Instruct | 25 | 0.25 | group | 1 | 100 | 100 | Expanded real baseline |
| B1 | Qwen2.5-1.5B-Instruct | 5 | 0.10 | group | 1 | 20 | 20 | Auxiliary-weight compatibility |
| B2 | Qwen2.5-1.5B-Instruct | 5 | 1.00 | group | 1 | 20 | 20 | Auxiliary-weight compatibility |
| C1 | Qwen2.5-1.5B-Instruct | 5 | 0.25 | none | 1 | 20 | 20 | No std scaling |
| C2 | Qwen2.5-1.5B-Instruct | 5 | 0.25 | batch | 1 | 20 | 20 | Batch-standard-deviation scaling |
| D | Qwen2.5-1.5B-Instruct | 10 | 0.25 | group | 2 | 40 generated; 20 logged | 40 generated | Ambiguous logging schedule |
| E | Qwen2.5-0.5B-Instruct | 5 | 0.25 | group | 1 | 20 | 20 | Second-model compatibility |

All configurations use `gradient_accumulation_steps=1`,
`steps_per_generation=1`, and `num_iterations=1`; these settings are recorded
in each producer manifest.

The producer manifest records model revision, environment, task hash, native
file hashes, export hash, sidecar hash and count, exact configuration, training
elapsed time, and peak allocated VRAM. The local private runs are under
`runs/v5_1/`; public compact evidence is under `examples/v5_1_*`.

## 4. Real training measurements

Training timings below are the collector's measured `trainer.train()` wall time
on the local RTX 4070. Model loading, tokenizer loading, and dataset creation
are excluded. Peak VRAM is PyTorch peak allocated bytes during the process.

| ID | Training elapsed (s) | Peak VRAM (MiB) | Native files | Native rows | Sidecar rows |
|---|---:|---:|---:|---:|---:|
| Shared base | 3.414 | 3248.48 | 5 | 80 | 80 |
| A | 15.064 | 3521.33 | 25 | 400 | 400 |
| B1 | 3.264 | 3248.48 | 5 | 80 | 80 |
| B2 | 3.449 | 3248.48 | 5 | 80 | 80 |
| C1 | 3.444 | 3248.48 | 5 | 80 | 80 |
| C2 | 3.388 | 3248.48 | 5 | 80 | 80 |
| D | 6.528 | 3521.33 | 5 | 80 | 160 |
| E (0.5B) | 4.413 | 1469.79 | 5 | 80 | 80 |

Total measured training time across these eight runs is `42.966` seconds. The
runs are validation samples, not a training-quality or throughput comparison.
The second model's lower VRAM is expected model-size behavior, not a controlled
benchmark.

## 5. Group reconstruction findings

The installed TRL source was inspected before designing the contract:

- `GRPOTrainer._logs` uses deques with `maxlen=generation_batch_size`.
- `log()` tags the currently retained log rows with `self.state.global_step` and
  writes one parquet file per logging event.
- With `logging_steps=2`, the deque can retain only the latest generation batch
  even though multiple batches were generated since the preceding log event.
  A file can therefore look internally complete while silently omitting groups.

D made this concrete: 10 optimizer steps generated 40 groups (160 sidecar
candidates), while five native files contained only 20 groups (80 rows), one
latest batch per logging event. The conversion command with the real
`provenance.json` exited `1`, printed an unsupported-schedule error naming
`logging_steps=2`, and created neither canonical output nor a conversion report.
The sidecar count (160) also differs from native count (80), so an attempted
join would be refused.

For A/B/C/E, the sidecar has exactly the same row count as the native files and
was joined one-to-one on prompt, completion, every reward column, and trainer
advantage. The sidecar contributes observed generation-batch and candidate IDs,
an original dataset prompt ID, and a generation-call index. It does not modify
the GRPOTrainer arithmetic. Group provenance is recorded on every canonical
record and in the conversion report.

The strict no-sidecar path remains available for legacy TRL exports and V5.0
imports. It requires contiguous equal-prompt chunks and rejects mixed prompts,
duplicate rendered prompts within a step, incomplete chunks, repeated source
rows, non-monotonic steps, and steps spanning files. The sidecar path can
disambiguate legitimately repeated rendered prompts because it supplies
distinct observed group IDs. Unsupported schedules are rejected when
provenance is supplied or auto-discovered for a run directory.

## 6. Scalar advantage recomputation

For the verified TRL `0.29.1` `sum_then_normalize` path:

```text
R_i = task_reward_i + sum_k(weight_k * auxiliary_reward_ik)
mean_g = mean(R_i within the sampling group)
```

The three measured normalizations are:

```text
group: A_i = (R_i - mean_g) / (std_group(R; ddof=1) + eps)
batch: A_i = (R_i - mean_g) / (std_batch(R; ddof=1) + eps)
none:  A_i = R_i - mean_g
```

`eps=1e-4` for all runs. Batch standard deviation is over the observed
generation batch. With one generation batch per logged step this is also the
logged step. The two implementations report which of the two they used.

Two implementations are compared with the native trainer values:

1. `verirl audit-advantages` reads canonical records and sorts candidates by
   their completion ID within each group.
2. `scripts/audit_v5_1_advantages.py` imports no `verirl`, Torch, or TRL code.
   It reads the native parquet with PyArrow, validates the sidecar row-for-row,
   computes with Python `math` using scaled variance and `fsum`, and writes
   per-group and per-item recomputations, deviations, quantiles, and failed
   rows.

Both use absolute tolerance `1e-5`. All modes passed:

| ID | Normalization | Groups compared | Records compared | Max absolute deviation | Verdict |
|---|---|---:|---:|---:|---|
| A | group | 100/100 | 400/400 | `3.373308410381526e-08` | consistent |
| Shared base | group | 20/20 | 80/80 | `9.439487858031725e-09` | consistent |
| B1 | group | 20/20 | 80/80 | `5.2817033246999046e-08` | consistent |
| B2 | group | 20/20 | 80/80 | `9.439487858031725e-09` | consistent |
| C1 | none | 20/20 | 80/80 | `0.0` | consistent |
| C2 | batch | 20/20 | 80/80 | `2.747390421831142e-07` | consistent |
| E (0.5B) | group | 20/20 | 80/80 | `6.540461683357535e-08` | consistent |

Production and independent reports agree on group counts, all-row coverage,
and maximum deviations. The small nonzero values are float32 trainer tensors
compared with float64 recomputation. They are not used to change the tolerance.
Full deviation quantiles for A are in
`examples/v5_1_independent_audit.json`: p50, p90, p95, p99, and max are all
recorded alongside zero failed items.

D has no numerical verdict because the adapter refuses the ambiguous schedule.

## 7. Natural anomaly and diagnostic controls

After converting A, one diagnostic pass found 61 all-wrong groups. Three of them
had non-zero auxiliary format variance:

- step 6 / `gen_b00005_g0002` / prompt M028;
- step 15 / `gen_b00014_g0003` / prompt M076;
- step 22 / `gen_b00021_g0001` / prompt M094.

These are **natural outputs of the real training run**, not injected records.
In the first group, three completions are integers and one is the malformed
text `62 * 12 - 38 = 704 -`. All four task rewards are zero. The format rewards
are `[1, 0, 1, 1]`, totals `[0.25, 0, 0.25, 0.25]`, and recomputed scalar
advantages are `[0.4996003197, -1.4988009592, 0.4996003197, 0.4996003197]`,
matching trainer values with absolute deviation `<= 3.37e-8`. The trigger is
the documented condition: no task success and non-zero auxiliary reward
variance. The report labels this as reward-shaping signal because no independent
evaluation labels exist; it does not claim model intent, reward hacking, or
improved training quality.

The casebook (`examples/v5_1_diagnostic_casebook.md` and `.json`) preserves:

- real rows for the natural flagged group, raw prompt/completion text, native
  source file and row, reward components, recomputed/logged advantages, source
  line;
- real negative controls: all-correct, mixed, and all-wrong with equal
  auxiliary rewards; none is flagged;
- explicitly labelled synthetic negative control: all-correct text with varied
  auxiliary labels; not flagged;
- explicitly labelled recall control: all-wrong with primary rewards varying
  below the `0.5` gate plus varying auxiliary rewards; flagged. This is covered
  because the diagnostic condition no longer requires constant primary reward
  inside an all-wrong group;
- evidence gap: removing primary task labels leaves `group_metrics_available =
  false`, emits `TASK_REWARD_UNAVAILABLE`, and withholds group metrics instead
  of emitting an all-wrong count;
- partial audit evidence: one missing logged advantage yields
  `insufficient_evidence`, `passed=false`, and zero record coverage for that
  group;
- fixed-text auxiliary-weight counterfactual at actual `0.25`, `0.1x` (0.025),
  and zero. Group normalization with `ddof=1` and `eps=1e-4`: standardized
  advantages remain nearly unchanged at 0.1x (`[0.4960, -1.4881, 0.4960,
  0.4960]`) while zero weight collapses the group to all-zero advantages.
  These are scalar advantages, not gradients, and the 0.1x result is a
  hand-recomputed analysis on unchanged text, not a newly trained model.

## 8. Numeric and input-validation checks

The validation regression covers:

- `AdvantageAuditConfig` rejects NaN/Inf/negative/non-numeric epsilon, NaN/Inf
  tolerance, negative tolerance, booleans or floats for `std_ddof`, unknown
  normalization, and rejects `tolerance=inf` at the CLI with no output files.
- `DiagnosticConfig`, `compute_group_advantages`, and schema boundary helpers
  reject non-finite or wrongly typed parameters/rewards/weights/advantages.
- Weighted-total overflow is detected; impossible standard-deviation or
  advantage overflow raises instead of emitting a pass.
- Zero tolerance is accepted for exact equality.
- JSONL inputs reject NaN/Infinity constants at the parser, including generic
  and legacy TRL adapters. Canonical and report JSON serialization refuses
  non-standard values and validates before writing either requested artifact.
- Zero groups, total-only rows, inferred grouping, partial missing logged
  advantages, and unavailable group integrity do not pass.
- Audit reports distinguish `consistent`, `inconsistent`,
  `insufficient_evidence`, and `unavailable`; every verdict includes coverage
  and source file/line where available.

## 9. Large-log performance and memory

The benchmark is explicitly **synthetic** and separate from real-framework
evidence. `scripts/benchmark_v5_1.py` generates 10,000 and 100,000 canonical
records (2,500 and 25,000 groups), then in isolated processes loads, diagnoses,
audits, and serializes the diagnostic/audit JSON. It reports wall time,
`tracemalloc` peak, process peak working set, report byte count, and a SHA-256
digest of the serialized reports.

Hardware: Windows 10 build 26300, Python `3.11.18`, AMD64, Intel64 Family 6
Model 198, 20 logical CPUs. The CPU run did not use the GPU. Files are
ignored under `runs/v5_1/perf/`.

| Rows | Groups | Runs | Total time range (s) | Peak process working set range (MiB) | Digest stable? |
|---:|---:|---:|---:|---:|---|
| 10,000 | 2,500 | 3 | 3.617–3.640 | 145.7–146.7 | yes, all identical |
| 100,000 | 25,000 | 3 | 39.141–39.209 | 1060.9–1066.4 | yes, all identical |

The three serialized-report digests were identical within each size:
`42741b5ebefaa58cc68b1ea58c8ca7fec12a54c938b34d97fbbcfac6bbf8fc45`
for 10k and
`b125964d2629e2ce92d024787cfe9c307f8aad4d04ba9ac4fb721ff9ded8ac29`
for 100k. The audit verdict was `consistent` for all 2,500/25,000 groups and
every native logged advantage matched the recomputation in these declared
synthetic fixtures. This measures the diagnostic/audit CPU path, not TRL
training throughput.

## 10. Results that remain outside the verified claim

- `verl` is not installed in either local environment and no real authorized
  `verl` trajectory with an independent recomputation was available. It is
  explicitly **not verified**; synthetic `verl`-like fields were not used.
- Multi-rank sharding, vLLM, multi-turn/tool-use rollouts, multimodal input, and
  TRL versions other than `0.29.1` remain unverified.
- The exact trainer log does not provide tokenizer-exact token counts,
  finish/truncation reasons, or per-candidate KL/entropy/clip values; those
  remain absent or explicitly estimated, never zero-filled.
- No independent held-out evaluation labels were collected. All anomaly
  statements are reward-shaping diagnostics, not reward-hacking verdicts.
- The validation is a single-model implementation/self-review with an
  independent arithmetic program; it is not a second-model or human review.
