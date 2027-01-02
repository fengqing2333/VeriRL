# VeriRL

**Offline diagnostics for RLVR and GRPO logs: recompute scalar advantages, locate anomalous groups and candidates, separate numeric consistency from source completeness, and make CI decisions without a server.**

[中文入口](README.zh-CN.md) · [Quickstart](#one-copyable-path) · [Bring your own logs](docs/V5_4_BRING_YOUR_LOGS.md) · [Static demo](examples/v5_4_demo.html) · [GRPO case study](docs/V5_4_GRPO_CASE_ANALYSIS.md) · [V5.4 acceptance](docs/V5_4_ACCEPTANCE.md)

`v5.4.0` is a **local candidate** built and verified from this repository. It is not published to PyPI, deployed as a website, or presented as a GitHub release; no online badge or download-count claim is made.

## What VeriRL is for

**Applicable logs.** Canonical VeriRL JSONL (one logical run, sorted by `(step, group_id)`, contiguous groups), explicitly ordered shards of that run, and supported conversion inputs: TRL 0.29.1 native completion logs, flat TRL-style JSONL, generic field mappings, and the inspected verl rollout-dump shape. Training logs are the target; this is not an evaluator for arbitrary text corpora.

**Questions it answers.**

- Does each logged scalar advantage equal a documented recomputation from its rewards, group and normalization settings?
- Which complete groups are all-wrong on task reward yet have non-zero auxiliary-reward variance?
- Is the source evidence verified, merely absent/partial (`unknown`), or contradicted (`failed`)?
- Which group, candidate, shard and physical line support a finding?
- Should CI accept, warn, or return a specific nonzero gate code?

**Minimum input.** One JSON object per line with `step`, `prompt_id`, `group_id`, `completion_id`, `prompt`, `completion`, `completion_tokens`, `task_reward`, `aux_rewards`, `total_reward`, `action_type`, and `error_tag`. `logged_advantage` is optional, as are source declarations such as `group_size` and run metadata; missing advantages produce `insufficient_evidence`, not a silent pass. The full field table is in [Bring your own logs](docs/V5_4_BRING_YOUR_LOGS.md).

**Limits.** VeriRL audits observed scalar logs. It does not prove intent, gradient contribution, parameter change, reward-hacking causality or model quality, and it cannot recover rows that a producer never logged. `verl` support is format-contract-only and synthetic-tested; real verl training consistency is not verified. The detailed evidence classes and known gaps are listed below and in the acceptance reports.

## The pipeline

```text
raw trajectories / shards / framework logs
                │
                ▼
   convert (optional): TRL native, flat TRL, generic mapping, verl contract
                │
                ▼
   canonical JSONL: one run, ordered (step, group_id), contiguous groups
                │
                ▼
   validate: schema, run id, shard identity/order/count, declarations
                │
                ▼
   recompute: R = task + Σ(weight_k × aux_k)
              group/batch/none; mean; std(ddof); epsilon
                │
                ▼
   offline HTML + JSON ──► group / candidate / physical-line evidence
                │
                ▼
   CI decision: audit verdict + integrity status + opt-in nonzero gates
```

Observed-row arithmetic and source completeness are deliberately separate. Three remaining equal rows can have zero recomputed advantages while source completeness is still `unknown`.

## One copyable path

From a Python 3.11 environment where the local wheel is available:

```powershell
python -m pip install "path\to\verirl-5.4.0-py3-none-any.whl"
verirl quickstart --out-dir verirl-demo
start verirl-demo\index.html
```

No network is used by `quickstart`. It generates **synthetic** math and tool-call samples, three variants of one small input, single-file offline reports, and a landing page. It refuses to overwrite a non-empty directory. The clean-environment timing and exact commands are in [V5.4 acceptance](docs/V5_4_ACCEPTANCE.md).

Prefer the repository source?

```powershell
uv sync --dev
uv run verirl quickstart --out-dir verirl-demo
```

## Two samples and three outcomes

The generated files are also committed under [examples/v5_4](examples/v5_4/README.md):

| Input | Class | What it demonstrates | Audit | Integrity | Gate exit |
|---|---|---|---|---|---:|
| `math.jsonl` | synthetic | Two arithmetic groups; one all-wrong group with format variance | consistent | verified | 0 |
| `tool_calls.jsonl` | synthetic | Two tool-call groups with call/clarify/refuse actions | consistent | verified | 0 |
| `small_input.clean.jsonl` | synthetic | Normal four-row group | consistent | verified | 0 |
| `small_input.polluted.jsonl` | synthetic | One logged advantage changed to 9.0 | inconsistent | verified | 10 |
| `small_input.missing_metadata.jsonl` | synthetic | Run/shard/group-size declarations removed | consistent | unknown | 12 |

Open `math.html` and choose **Inspect** on `synthetic-math-g1`; candidates report `source_file = math.jsonl` and physical lines 1–4. For the polluted case, candidate `c0` is the inconsistent row at line 1. The failed-gate HTML/JSON reports are still written and state why the gate failed. Commands and expected results are in [the quickstart README](examples/v5_4/QUICKSTART.md).

## See it without installing first

Open the [V5.4 synthetic offline demo](examples/v5_4_demo.html) directly in a browser. It is one self-contained file with no CDN, telemetry, runtime network or server. It includes controls for search, severity, pagination and group inspection; the integrity table shows all evidence dimensions. The explicit samples include an inert hostile-looking marker to demonstrate text-safe rendering. The data are synthetic; the page is public-safe for review.

A concise entry and verification notes are in [Demo notes](docs/V5_4_DEMO.md). The HTML was checked in real offline headless Chrome at desktop and narrow widths with zero external requests and zero console/CSP errors.

## Use your own logs

- Start with [Bring Your Own Logs](docs/V5_4_BRING_YOUR_LOGS.md) for fields, grouping, ordering, weights, normalization, epsilon, missing evidence, supported TRL versions, unknown-framework mapping and CI examples.
- Use `verirl convert ... --adapter generic --mapping mapping.yaml --out rollouts.jsonl` for an unfamiliar flat schema.
- Use `--adapter trl-native` for inspected TRL 0.29.1 `log_completions=True` output; native parquet reading requires the declared optional extra `[native]` (`pandas`, `pyarrow`).
- Use `verirl stream` for canonical logs and ordered shards. The report defaults to exit 0 for compatibility; add CI gates explicitly:

| Gate flags | Passing condition | Nonzero outcome after report write |
|---|---|---:|
| `--fail-on inconsistent` | Numeric audit is `consistent` | 10 inconsistent; 11 missing/unavailable audit evidence |
| `--strict-integrity` | Every applicable integrity dimension is `verified` | 12 unknown or failed integrity |
| both | Both independent conditions hold | numeric audit (10/11) has priority |

Usage/parameter errors exit 2; structural/input/output conflicts exit 3; I/O failures exit 4 and write no new report. Inputs and pre-existing output files are preserved on structural failure.

## A recomputable GRPO case

The [V5.1 Qwen2.5-1.5B-Instruct / M094 case](docs/V5_4_GRPO_CASE_ANALYSIS.md) is independently recomputed from 400 public rows / 100 groups / 25 steps:

- 3/100 groups are all-wrong on task reward with auxiliary variance.
- The all-wrong absolute scalar-advantage sum is `9.456907113685784`; the denominator over **all 100 groups / 400 candidates** is `52.84081359055025`; the share is **17.8969748% ≈ 17.9%**.
- With only the auxiliary contribution reduced to 0.1x (`0.025` weight), keeping text, config, `ddof=1` and epsilon `1e-4` fixed, the share is `9.392647700322609 / 52.776554177187066` = **17.7970082% ≈ 17.8%**. This is an offline counterfactual, not a retraining result.
- M094 has totals `[0.0, 0.25, 0.25, 0.0]`, mean `0.125`, sample standard deviation `0.1443375673`, epsilon `1e-4`, and recomputed advantages `±0.865425819188832`; logged advantages agree within `5.93e-9`.
- These are absolute scalar-advantage shares, **not gradient contributions**, and do not prove reward hacking. No independent held-out labels exist for this log.

## Compatibility and evidence boundary

| Producer | Status | Evidence |
|---|---|---|
| TRL `0.29.1` native `GRPOTrainer(log_completions=True)` | Real trainer values and arithmetic verified for recorded Qwen and SmolLM2 configurations | V5.0/V5.1/V5.3 public logs and manifests; native parquet requires `[native]` |
| TRL other versions/configs | Unverified | Do not infer from 0.29.1; map explicitly and validate |
| Canonical JSONL, group/none/batch | Verified arithmetic and failures | V5.1/V5.2/V5.3 comparisons; batch requires verified boundaries |
| `verl==0.10.0` rollout dump | Contract-only | Official shape inspected; no native scalar advantage; synthetic adapter tests only, no real trajectory |
| Multi-rank / Ray / vLLM / multimodal / other frameworks | Unverified | Generic mapping is possible but not a framework guarantee |
| Rollup displays and scales | Synthetic stress-tested | No training or model download is required |

The real SmolLM2-360M TRL evidence is one five-step compatibility run, not a model-quality result. Its five raw parquet files were independently recomputed: 4/80 task successes (`3, 1, 0, 0, 0` by step), overall task mean `0.05`, and 11/20 all-wrong groups with format variance. The earlier wording that task reward was zero throughout is corrected with a dated erratum; the raw files and historical artifacts remain unchanged.

## Privacy and evidence classes

- Default reports hide prompt/completion text and embed no absolute local paths or arbitrary metadata. Explicit samples are opt-in, bounded and pattern-redacted; this is not an anonymity guarantee.
- Generated reports use strict finite JSON, script-safe escaping, hashed CSP in the interactive pages, DOM text nodes, and offline-only assets. Browser checks measure zero external requests.
- **Real evidence** includes historical Qwen TRL runs and the SmolLM2 compatibility run; **synthetic evidence** includes quickstart inputs, stress logs, the static demo and malicious-text probes; **contract-only evidence** includes verl. Never treat a synthetic fixture or model-family check as a real trainer result.

## Historical research and release index

- [V5.3.1 acceptance](docs/V5_3_1_ACCEPTANCE.md) and [V5.3 acceptance / SmolLM2 erratum](docs/V5_3_ACCEPTANCE.md)
- [V5.3 streaming and compatibility guide](docs/V5_3_STREAMING_GUIDE.md) · [V5.3 validation](docs/V5_3_VALIDATION.md)
- [V5.2.1 reliability acceptance](docs/V5_2_1_ACCEPTANCE.md) · [V5.2 workbench guide](docs/V5_2_WORKBENCH_GUIDE.md) · [V5.2 acceptance](docs/V5_2_ACCEPTANCE.md)
- [V5.1.1 acceptance](docs/V5_1_1_ACCEPTANCE.md) · [V5.1 TRL guide](docs/V5_1_TRL_GUIDE.md) · [V5.1 validation](docs/V5_1_VALIDATION.md) · [V5.1 acceptance](docs/V5_1_ACCEPTANCE.md)
- [V5.0 TRL guide](docs/V5_trl_GUIDE.md) · [V5 acceptance](docs/V5_ACCEPTANCE.md)
- [V4.5 guide](docs/V4_5_GUIDE.md) · [V4.5 acceptance](docs/V4_5_ACCEPTANCE.md) · [V4 research report](docs/EXPERIMENTS_V4.md) · [V4.3 protocol](docs/V4_PROTOCOL.md) · [V4 roadmap (中文)](docs/ROADMAP_V4.md)
- [V3 research report](docs/EXPERIMENTS_V3.md) · [V3.2 protocol](docs/V3_PROTOCOL.md) · [V3 roadmap](docs/ROADMAP_V3.md)
- [V2.1 research report](docs/EXPERIMENTS_V2_1.md) · [V2.1 roadmap](docs/ROADMAP_V2_1.md) · [V2.0 report](docs/EXPERIMENTS_V2.md) · [V2.0 roadmap](docs/ROADMAP_V2.md)
- [V1.0 report and protocols](docs/EXPERIMENTS.md) · [authoritative roadmap](docs/ROADMAP.md)
- Public evidence: [V5.1 real A 400 rows](examples/v5_1_trl_math_100g_rollouts.jsonl) · [V5.1 validation matrix](examples/v5_1_validation_matrix.json) · [V5.1 diagnostic casebook](examples/v5_1_diagnostic_casebook.md) · [SmolLM2 recomputation](examples/v5_3_smollm2_recomputation.json) · [GRPO case recomputation](examples/v5_4_grpo_case_recomputation.json)

## Repository map

```text
src/verirl/
  cli.py                 # diagnose, convert, audit, stream, visualize, quickstart, eval, train, compare
  quickstart.py          # installed-wheel synthetic samples and offline reports
  streaming.py           # bounded ordered-shard diagnostics, evidence dimensions and CI gates
  streaming_html.py      # self-contained streaming HTML
  schema.py              # canonical RolloutRecord JSONL contract
  diagnostics/           # metrics, advantage audit, evidence gaps
  adapters/              # TRL native/flat/manual, generic mapping, verl contract
  visualization/         # V5.2 full offline workbench
  algorithms/, rollout/  # optional white-box single-GPU training code
docs/                    # guides, acceptance reports, protocols, experiments
examples/                # public real/synthetic evidence and offline reports
scripts/                 # independent reviews, package checks and research tools
tests/                   # pure-CPU regressions
```

## Development and local CI

```powershell
$env:PYTHONUTF8 = "1"
uv sync --dev
uv run ruff check .
uv run pytest -q
uv run verirl quickstart --out-dir runs\my-quickstart
```

The GitHub Actions workflow (if run remotely) covers CPU lint/tests plus isolated wheel smoke, quickstart and gate checks. This repository records only **local** execution evidence in its acceptance reports; no remote CI run is claimed.

No external publication, push, tag or main merge is part of this local candidate.
