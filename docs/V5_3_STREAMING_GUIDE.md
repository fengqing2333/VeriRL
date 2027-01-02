# VeriRL V5.3 Streaming and External Compatibility Guide

Version `5.3.0` · CPU report path · optional real framework collection

## 1. Quick start

```powershell
uv run verirl stream examples/v5_1_trl_math_100g_rollouts.jsonl `
  --eps 0.0001 --std-ddof 1 --tolerance 0.00001 `
  --case-label M094=22:gen_b00021_g0001 `
  --out runs/v53_demo/real_stream.html `
  --json runs/v53_demo/real_stream.json
```

The input must be canonical VeriRL JSONL sorted nondecreasingly by
`(step, group_id)`. The command scans it once, holds one group at a time,
and writes an offline HTML report with exact global counts/sums and bounded
details. Responses are hidden unless `--include-samples` is explicit.
The original log is never a valid destination; common input/output path
protection from V5.2.1 is reused.

### Explicit shards of one run

```powershell
uv run verirl stream `
  runs/my_run/part-000.jsonl runs/my_run/part-001.jsonl runs/my_run/part-002.jsonl `
  --expected-shards 3 `
  --out runs/v53_demo/sharded.html --json runs/v53_demo/sharded.json
```

Shard order is the argument order. A group may cross a file boundary. There
is no directory discovery or automatic run concatenation. Optional
`metadata.shard_index`/`metadata.shard_count` are checked against the explicit
manifest. The displayed shard name is a sanitized basename; the backend keeps
the shard ordinal and physical one-based line for selected candidates.

Relevant bounds:

| Option | Default | Meaning |
|---|---:|---|
| `--max-detail-groups` | 100 | Embedded group details. Global statistics always cover all groups. All requested named groups must fit. |
| `--max-candidates-per-group` | 50 | Embedded candidate rows per selected group. |
| `--max-source-lines-per-group` | 40 | Source-line list per selected group. |
| `--max-group-records-in-memory` | 4096 | Records before one group spills to temporary disk. |
| `--max-batch-records` | 100000 | In-flight record bound for complete verified batch normalization. |
| `--max-temp-mib` | 2048 | Logical temporary disk bound for group spool + uniqueness index. |

`--normalization group|batch|none`, `--eps`, `--std-ddof`, `--tolerance`,
`--task-success-threshold` and `--std-tol` select the numeric definition.
`--title`, `--json` and `--case-label NAME=GROUP_OR_STEP:GROUP` are supported.
The report explicitly says it is streaming v1 and does not emit approximate
histogram or quantile results.

## 2. Python API

```python
from verirl.streaming import StreamingConfig, StreamingLimits, stream_rollouts
from verirl.streaming_html import export_stream_report

data = stream_rollouts(
    ["runs/my_run/part-000.jsonl", "runs/my_run/part-001.jsonl"],
    config=StreamingConfig(
        normalization="group", eps=1e-4, std_ddof=1, tolerance=1e-5
    ),
    limits=StreamingLimits(
        max_detail_groups=100,
        max_group_records_in_memory=4096,
    ),
    expected_shards=2,
    case_labels={"M094": "22:gen_b00021_g0001"},
)
export_stream_report(
    data,
    "runs/v53_demo/stream.html",
    json_path="runs/v53_demo/stream.json",
    protected_inputs=[("shard 1", "runs/my_run/part-000.jsonl")],
)
```

`stream_rollouts` returns a plain JSON-compatible model. `temp_dir` can place
private spool files under a caller-chosen existing/creatable parent. The
temporary subtree is removed after success or failure. JSON includes
`overview`, `group_stats`, `audit`, `groups`, `groups_total`,
`groups_displayed`, `groups_truncated`, `case_selection`, `source`,
`integrity`, `privacy` and `resources`; global fields use the same names and
definitions as the V5.2 backend for the supported quantities.

## 3. Integrity and numeric failures

The stream refuses, with nonzero CLI exit and no HTML/JSON artifact:

- blank/empty input or an empty supplied shard;
- invalid JSON, non-object rows, invalid schema/finite values;
- duplicate primary key/completion ID, conflicting prompt/size/rank/batch;
- unsorted step/group order or a group reappearing after it closed;
- short tail, short complete group before another group, declaration mismatch;
- missing/duplicate shard index or inconsistent shard count;
- batch ID reappearing after another batch closed, or excess batch records;
- temporary disk bound exceeded, named-case capacity/ambiguity/match failure;
- output aliasing an input or another output.

Global integrity, numeric audit and provenance availability are separate
report fields. `audit.verdict` describes scalar arithmetic; `schedule_verified`
and `content_complete` describe producer evidence and can be `null`. Missing
logged trainer advantages produce `insufficient_evidence`, never a silent
recomputed pass.

## 4. When to use full V5.2 instead

V5.3 streaming is for large canonical logs where global numeric coverage and a
bounded anomaly/detail view matter. Use V5.2 `visualize` for:

- exact advantage quantiles/histograms over all candidates;
- the full per-step, reward-component, behavior-drift, multi-experiment,
  V4-policy and all-group table presentation;
- datasets small enough for the full backend, or interactive work combining
  different runs.

V5.3 does not remove or change those V5.2 capabilities. The streaming HTML is
a different, simpler report and should not be mistaken for the eight-view
V5.2 workbench.

## 5. External compatibility matrix

| Producer/format | Evidence obtained | Claim strength | Limits |
|---|---|---|---|
| TRL 0.29.1 native `GRPOTrainer` per-completion parquet | Existing real Qwen runs in V5.0/V5.1; public canonical evidence retained | **Real trainer values + independent arithmetic verified** for recorded configs | Only verified schedule/config; parquet needs optional pandas/pyarrow; no new training in V5.3 for Qwen |
| Canonical VeriRL JSONL, group normalization | Real A V5.1/V5.2/V5.3 comparisons; independent reference | **Verified exact definitions**; stream vs full differences measured | Canonical sorted stream contract; no histogram/quantile in stream v1 |
| Canonical JSONL, `none` | Real C1 run compared full vs stream | **Verified** for the recorded run | Same |
| Canonical JSONL, `batch` | Real C2 run with verified sidecar/batch evidence | **Verified** waiting for full batch; stream/full max deviation measured | Verified batch records and contiguous batch order required; in-flight limit |
| TRL 0.29.1 with non-Qwen `SmolLM2-360M-Instruct` | Real five-step local RTX 4070 run, 80 rows/20 groups, five parquet hashes, sidecar, trainer advantages | **Real framework compatibility** (not model quality) | One small model/config; task scores zero, format rewards vary; no generalization claim |
| Official verl 0.10.0 rollout dump | Official package metadata/source inspected; no authorized trajectory found locally | **Format contract only; synthetic fixtures** | Dump has no native scalar advantage; UID grouping not a trainer group ID; no batch evidence; not real-verl verified |
| Multi-rank/other TRL/verl/vLLM/multimodal | None in this release | **Unverified** | Do not infer support from this matrix |

The matrix distinguishes real run evidence, documented conversion contracts,
synthetic stress data and unverified scope. A model-family check is not a
training-quality or model-ranking experiment.

## 6. Real non-Qwen collection

The local cache was populated only with Apache-2.0
`HuggingFaceTB/SmolLM2-360M-Instruct` files (metadata lookup and cached
snapshot `a10cc151...`; the collector manifest's model commit field is
`null` because local-only loading did not populate its Transformers hash).
The existing V5.1 collector ran real TRL 0.29.1 with:

```powershell
runs/v5/trl_env/Scripts/python.exe scripts/collect_v5_1_trl_math.py `
  --output-dir runs/v5_3/external/smollm2_360m_trl_20g `
  --model-id HuggingFaceTB/SmolLM2-360M-Instruct `
  --max-steps 5 --dataset-size 20 --num-generations 4 `
  --batch-completions 16 --max-completion-length 64 `
  --learning-rate 0.000001 --seed 29 --aux-weight 0.25 `
  --scale-rewards group --logging-steps 1 --local-files-only
```

The collector's own `provenance.json`, native parquet files, row sidecar,
trainer state and exported JSONL are the evidence. The local GPU measurement
was 15.55 s training, 1,427.12 MiB peak allocated VRAM, 360M parameters class
and LoRA target modules. It is a minimal compatibility run, not a benchmark of
model ability. Two earlier SmolLM2-135M runs were also real and completed, but
all rewards were zero; they are retained separately rather than used as the
primary nontrivial comparison.

## 7. verl 0.10.0 contract adapter

`verirl convert INPUT --adapter verl-rollout --num-generations 4 --out ...`
reads the dump written by official
`verl.trainer.ppo.v1.trainer_base._write_generations`: `input`, `output`,
`score`, `step`, `uid`. It:

- parses the UID suffix `sample_rollout_output` to reconstruct groups;
- requires complete fixed-size groups and unique UIDs;
- sets `task_reward=total_reward=score` and **never sets logged advantage**;
- marks token counts as whitespace estimates and finish reasons unknown;
- records inspection of `verl==0.10.0`, absence of native scalar advantage,
  unverified batch boundaries and unverified real trajectory;
- emits explicit warnings and lets audit report
  `insufficient_evidence`, never trainer consistency.

The official source independently inspected computes token-level
`batch["advantages"]` after rollout dumping and writes only the fields above
to its rollout JSONL. Therefore a different custom export would need a new,
separately labeled adapter. The package was downloaded read-only into an
ignored artifact directory for inspection; no environment was changed and no
real verl runtime was launched.

## 8. Reproduction and evidence

The [acceptance report](V5_3_ACCEPTANCE.md) lists exact commands, hashes,
memory, elapsed times, browser checks and independent-reference results.
Artifacts live under ignored `runs/v5_3/`. Distributable examples generated
from the isolated wheel are the
[real A report](../examples/v5_3_real_stream.html) with explicit sanitized samples,
[real SmolLM2-360M report](../examples/v5_3_smollm2_360m_stream.html) with responses
hidden, and the synthetic
[malicious-text probe](../examples/v5_3_security_stream.html). Matching backend JSON and
their privacy scans are recorded in the acceptance report. The million-row
input is locally generated from the recorded seed and is not committed.
