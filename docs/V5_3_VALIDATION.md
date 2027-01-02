# VeriRL V5.3 Streaming Validation Contract

Version `5.3.0` · CPU · canonical JSONL · explicit shards

## 1. Purpose and scope

V5.3 introduces a bounded-memory path for large **standardized** rollout logs.
The V5.2 full backend remains the exact small-sample reference and the
interactive exporter for smaller datasets. V5.3 does not silently relabel a
new approximation as the V5.2 quantity, does not merge independent runs, and
does not give a trainer-advantage verdict when only a rollout dump exists.

The report has three independent evidence dimensions:

1. **Integrity/availability** — did the reader see a canonical, ordered,
   complete, unambiguous stream and which provenance claims are actually
   available?
2. **Numeric consistency** — does scalar recomputation agree with recorded
   advantages within the explicit tolerance?
3. **Evidence availability** — are trainer advantages, independent evaluation
   labels, schedule verification and content completeness present?

A clean numeric verdict cannot upgrade missing provenance. A complete
schedule cannot turn a missing trainer advantage into an observed one.

## 2. Input contract

### 2.1 Canonical records

Each non-empty physical JSONL line is one `RolloutRecord` validated by the
existing schema and shared finite-real rules. Required fields and reward
consistency are unchanged. Arbitrary metadata is accepted by the reader but is
not exported except through allowlisted fields. Original files are opened
read-only and are never rewritten or repaired.

The first stream contract accepts:

- fixed declared `group_size` per group (at least two when `std_ddof=1`),
  or an undeclared size that is defined by the observed group boundary;
- `normalization` in `group`, `batch`, `none`;
- finite total/task/auxiliary rewards; missing task labels suppress task-based
  classifications rather than being filled with zeros;
- arbitrary completion text/IDs, with privacy redaction only at export;
- optional `metadata.rank` (or `native_grouping.rank`) for conflict checks;
- optional `metadata.shard_index` and `metadata.shard_count` for explicit
  shard-completeness checks.

### 2.2 Order and grouping

One logical stream is a nondecreasing sequence by `(step, group_id)` using the
numeric step and exact raw group identifier. Equal keys form one contiguous
group; within a group records may appear in any order, but output candidate
detail uses their physical order. Records with the same primary key or a
duplicate `completion_id` inside one group are rejected.

All records in a group must agree on:

- raw `prompt_id`;
- declared `group_size`, if present;
- observed rank, if present;
- verified generation-batch ID in batch mode.

The actual group count must equal every present declaration. A missing tail,
a complete group followed by a short group, or a different group starting
before the declaration is met fails. Step or group interleaving, later return
to a closed group, and automatic discovery of unrelated files are rejected.

### 2.3 Explicit shards

An API call accepts an explicit ordered sequence; the CLI accepts positional
arguments. Supplying a directory, glob, directory scan or discovered file is
not part of this contract. Shards are one run only because the caller
explicitly declares them so.

A group may start in one shard and finish in the next. Records keep:

- one-based explicit shard order;
- the original basename as a sanitized display name;
- one-based physical line in that shard;
- the record's own original source-line field, when present.

`--expected-shards N` and/or metadata `shard_count=N` must match the explicit
count. Non-empty files receive projected indices from metadata
`shard_index`, otherwise their explicit order. Duplicate indices, missing
range members, conflicting counts or empty supplied shards fail. This detects
missing/duplicated declared shards, not an undeclared deletion that still
looks like a complete count.

## 3. Numeric reference definitions

For group `g`, let `R_i = total_reward_i`, `T_i = task_reward_i`, and
`A_i = aux_reward_total_i`.

`mean_g = fsum(R_i / n_g)`.

The standard deviation follows the shared stable scaled-centering definition:

```text
centered_i = R_i - mean_g
scale = max_i |centered_i|
std_g = scale * sqrt(fsum((centered_i / scale)^2) / (n_g - ddof))
```

with `scale=0` giving `std=0`. When `n_g=1`, effective group `ddof=0`, matching
the existing audit; `std_ddof=1` with `n_g<2` is refused by the streaming
contract rather than silently converted.

The recomputed scalar advantages are:

- `group`: `(R_i - mean_g) / (std_g + eps)`;
- `none`: `R_i - mean_g`;
- `batch`: `(R_i - mean_g) / (std_batch + eps)`, where `std_batch` uses all
  complete groups sharing the verified `advantage_batch_id` and the configured
  `std_ddof`.

The batch ID comes from the existing verified TRL evidence contract
(`metadata.native_grouping.advantage_batch_id`, or an allowed verified
generation index/step fallback). A group cannot span batches. Batch
normalization waits until the complete contiguous batch has arrived.
Non-contiguous reappearance of a closed batch ID is rejected.

The scaled counterfactual is computed afresh:

```text
S_i = task_i + 0.1 * (total_i - task_i)
scaled_adv_g,i = normalize_g,i(S; same normalization, eps, ddof, full batch)
```

For batch mode its denominator uses every row in the scaled full batch.
Missing task reward contributes zero to the scaled task part, matching V5.1.1;
the missing label still suppresses task-evidence claims.

Reported comparisons:

- total absolute scalar advantage: sum over **all candidates in all groups**;
- scaled counterfactual total absolute advantage;
- all-wrong auxiliary-variance total absolute advantage;
- auxiliary share = all-wrong absolute advantage / total absolute advantage;
- observed all-wrong groups: task success count zero **and** auxiliary-reward
  total standard deviation strictly greater than `std_tol`;
- effective contrast groups: strictly between zero and `n_g` task successes.

`std_tol=1e-12`, `task_success_threshold=0.5`, `eps=1e-4`, `ddof=1` and
`tolerance=1e-5` are used for the reported real/synthetic compatibility runs.
These settings are explicit in every JSON report.

## 4. Audit verdict and counter agreement

For every logged candidate, `deviation = abs(recomputed - logged)`.
The group status is:

- `outside_tolerance` if at least one logged deviation exceeds tolerance
  (even if other logged values are missing → also `mixed_evidence`);
- `missing_logged_advantage` if no deviation is confirmed but at least one
  trainer advantage is absent;
- `compared` only when every candidate has a logged advantage and all are
  within tolerance.

`max_abs_deviation` is over observed logged rows only. Record, group and
coverage counters match the V5.1.1 audit definition. Verdict precedence is
inconsistent → insufficient_evidence → consistent. `passed` additionally
requires that available schedule/content evidence is not false.

The independent reference is
`scripts/independent_v5_3_reference.py`. It imports only the Python standard
library, does not import VeriRL/NumPy or the generator, retains one complete
four-row group, and recomputes means, stable std, group and scaled advantages,
audit deviations, counts and sums. This is an independent arithmetic
implementation, not a second model or external review.

## 5. Streaming strategy and explicit bounds

| Quantity | V5.3 policy |
|---|---|
| Record count, group count, step count/range | Exact counters over all rows. |
| Global sums/means | Compensated online accumulation for means; sums of group contributions for absolute advantages. The explicit full-vs-stream comparison threshold is `1e-8` absolute for each shared overview field. Observed maxima at 10k/100k: total absolute advantage `7.86e-10`, scaled total `7.49e-9`, means `5.56e-17`. |
| Advantages and audit | Full per-group rewards are available while that group is active. For a group above the in-memory bound, its records spill to a private temporary pickle and are rescanned; the two-pass stable std and per-candidate recomputation retain the definition. |
| Batch mode | Complete verified batch is buffered; in-flight records above `max_batch_records` fail explicitly. The batch numeric denominator is computed only after the full batch. |
| Group/candidate detail | At most `max_detail_groups` (default 100) groups and `max_candidates_per_group` (default 50) rows per selected group. Named cases outrank summary selection and all requested groups must fit; a candidate limit never alters any aggregate. |
| Source-line detail | At most `max_source_lines_per_group` (default 40) lines per selected group; total and truncated flags remain. |
| Top-K | Exact bounded heap ordered by named-case status, audit severity, all-wrong signal, absolute advantage, negative step, stable display ID. Ties keep earlier input order. |
| Histogram/quantiles | **Not emitted by streaming v1.** No approximate bins/quantiles are silently substituted. V5.2 retains the exact-array histogram/quantile path for datasets that fit in memory. |
| Median/other full-only series | Not claimed by streaming v1. The report exposes only the exact global fields listed here and selected groups. |

Large-group temporary storage is charged against `max_temp_bytes` (default
2 GiB) and measured as a logical peak. Records use one private pickled spool;
completion-ID uniqueness uses one disk SQLite index, so even a single huge
group does not retain an unbounded in-memory ID set. Both are closed and
deleted after success or failure. `max_group_records_in_memory` defaults to
4096. Group and batch detail remains bounded independently of input row count.

Input is read with Python's text line iterator. The specified default is
group size four; reading chunks or files is never treated as a training batch.

## 6. Fixed regressions

| Case | Source/role | Required V5.3 observation |
|---|---|---|
| Real A | Public canonical 100-group TRL run | Stream overview/audit/group stats equal V5.2 full: 400 rows, 100 groups, 83 total-zero groups, 3 all-wrong auxiliary-variance groups, 100/100 audit consistent. |
| Real C1 `none` | Local historical canonical copy | Stream vs full audit consistent; max deviation `0.0`; scaled and total sums agree. |
| Real C2 `batch` | Local historical canonical copy with verified batch IDs | Stream vs full audit consistent; max deviation `2.747390421831142e-07`; full batch denominator is used. |
| Scheduling anomaly D | Original native run with `logging_steps=2` | Native conversion still exits nonzero and creates no output. Streaming never reads the rejected artifact as a valid run. |
| Real M094 | A, step 22, `gen_b00021_g0001` | Four task failures, totals `[0, .25, .25, 0]`, two positive advantages, physical lines 341–344; exact in streaming detail. |
| SmolLM2-360M | Real non-Qwen TRL run | 80 rows/20 complete groups, provenance verified, trainer advantages consistent at `7.885319397438195e-08`, 56/80 nonzero logged advantages. |

## 7. Performance protocol

`scripts/benchmark_v5_3.py generate` writes explicit synthetic rows using
Python `random.Random(20270303)`, fixed group size four, four groups per
training step. It records label, seed, group size, bytes, average row bytes
and SHA-256. The 1M file has 1,000,000 rows, 250,000 groups, 62,500 steps and
702,325,939 bytes. It is not a real framework run.

`run` measures one process on local Windows/AMD64, Python 3.11.18; generation
is a separate command. It separates parse/validate, group computation,
serialization/write, and total; records process peak working set and
tracemalloc peak. Temporary disk is the explicit logical peak charged to the
spool. No input is modified.

Full-versus-stream comparisons use the same rows with V5.2
`scripts/benchmark_v5_2.py` at runnable 10k/100k sizes. The million-row
comparison uses the independent reference above. Browser timing is measured
separately by real headless Chrome opening the local HTML with Chrome network
emulation offline. All figures apply only to this machine/shape; the <=1 GiB
goal is an engineering target, not a universal guarantee.

`scripts/benchmark_v5_3.py compare --full FULL.json --stream STREAM.json
--out RESULT.json` reconciles every shared displayed group and candidate,
anomaly identifiers/types/severities, audit counters, overview and
counterfactual fields with an explicit `1e-8` absolute default tolerance.
The full backend displays at most 500 groups in the benchmark; the stream
displays 100. The comparison therefore covers the shared displayed set (the
100 stream groups in each run), not an exhaustive anomaly index for all input
groups. Full-only start/end and histogram/quantile fields have no streaming
equivalent and are not compared.

## 8. Enablement and limitations

- `verirl stream` and `stream_rollouts` are explicit opt-in. Defaults for the
  existing `diagnose`, `audit-advantages`, `visualize`, conversion and
  comparison commands are unchanged.
- This is not a resumable incremental analysis service. Interrupted parsing
  leaves no report and cleans its temporary files; the complete run is
  re-read on retry.
- No automatic merging of separate runs. A caller must explicitly pass shards
  and their declared indices/count when using that contract.
- Approximate quantiles/histograms and unbounded per-step arrays are not
  promised in streaming v1. Full mode remains exact for those arrays.
- `verl==0.10.0` official rollout dumps contain no scalar advantages. Its
  adapter preserves missing values and supplies no verified batch evidence;
  only synthetic contract fixtures were run. This is not real verl validation.
