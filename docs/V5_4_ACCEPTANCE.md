# VeriRL V5.4 Local Candidate Acceptance Report

Version `5.4.0` · 2027-01-02 · Local branch `feat/v5.4` · Base
`feat/v5.3.1 @ 21056b3`

## 1. Verdict and scope

**Accepted as the V5.4 local candidate for an externally usable offline
diagnostic workflow.** It adds an installable, synthetic quickstart; a
user-first English and Chinese entry; an explicit log-onboarding guide; a
public-safe interactive demo; an independently reproducible GRPO case analysis;
and local package/CI guardrails. The final installed wheel passed the clean
environment workflow, the V5.3.1 counterexample review, historical reviews, the
documented exit-0/10/12 examples and the million-row synthetic measurement.
No push, tag, PyPI publication, website deployment, GitHub release or merge to
`main` was performed.

This report distinguishes:

- **real logged evidence**: recomputation from the existing public V5.1 real
  TRL/Qwen2.5-1.5B rows and the prior V5.3 SmolLM2 evidence. V5.4 did not run a
  new model training experiment;
- **synthetic evidence**: generated quickstart inputs, the static demo and the
  hash-checked 10k/100k/1M benchmark inputs;
- **contract tests**: field mappings, TRL/verl boundaries and CLI behavior;
- **not run**: remote GitHub Actions, a new real `verl` trajectory, new GPU
  training/model download, an external audit and a human usability trial.

The work was implemented and reviewed by a single executor. Independent
arithmetic references, isolated-wheel reviews and headless Chrome checks are
separate scripts, but they are not an independent human or second-model audit.

## 2. What a new user can do

The public entry points are the [English README](../README.md), the
[Chinese entry](../README.zh-CN.md), [Bring Your Own Logs](V5_4_BRING_YOUR_LOGS.md),
the [offline demo](V5_4_DEMO.md), the
[GRPO case analysis](V5_4_GRPO_CASE_ANALYSIS.md) and the
[compatibility table](V5_4_COMPATIBILITY.md).

`verirl quickstart --out-dir DIR` works from an installed wheel with no source
checkout, repository fixture, server or runtime network. It refuses an existing
non-empty directory and never overwrites its files. In a new directory it
writes six synthetic inputs, one generic field mapping, five interactive HTML
reports with backend JSON, `index.html`, `manifest.json` and `QUICKSTART.md`
(20 generated files).

The five reports are produced from the same package and show truthful distinct
outcomes:

| Report | Input | Observed-row audit | Source integrity | Report gate | Gate exit |
|---|---|---|---|---|---:|
| `math.html` | `math.jsonl` | consistent | verified | passed | 0 |
| `tool_calls.html` | `tool_calls.jsonl` | consistent | verified | passed | 0 |
| `small_clean.html` | `small_input.clean.jsonl` | consistent | verified | passed | 0 |
| `small_polluted.html` | `small_input.polluted.jsonl` | inconsistent | verified | failed | 10 |
| `small_missing_metadata.html` | `small_input.missing_metadata.jsonl` | consistent | unknown | failed | 12 |

The `small_polluted` input replaces one logged advantage; the
`small_missing_metadata` input removes source declarations. The `math` and
`tool_calls` samples contain several groups and demonstrate search, inspection,
candidate rows and physical source lines. All are marked synthetic. The
`custom_input.jsonl` plus `mapping.yaml` example uses unfamiliar field names
through the generic adapter; without source declarations its report is
consistent/unknown and the numeric-only gate passes as documented.

`verirl quickstart` itself exits 0 after writing all files; per-report gate
outcomes are recorded in the reports and manifest. Feeding the three small
inputs through the separately documented `stream` gate commands exits 0, 10
and 12. Without gate flags, `stream` retains its V5.3 compatibility behavior
and exits 0 after writing a truthful report.

The static [V5.4 demo](../examples/v5_4_demo.html) has 16 synthetic records in
four groups. It embeds sanitized samples explicitly and contains a harmless
literal `<img … onerror=…>` text probe. It is one offline HTML file with inline
data/CSS/JS and no external resource tags.

## 3. Clean installation and local timing

The candidate wheel is built locally and is not downloadable from a public
registry. From an empty working directory, using the local wheel and offline
package cache:

```powershell
uv venv .venv --python 3.11 --offline
uv pip install --offline --python .venv\Scripts\python.exe `
  dist\verirl-5.4.0-py3-none-any.whl
.\.venv\Scripts\verirl.exe quickstart --out-dir verirl-demo
```

The measured clean environment contains only `verirl 5.4.0`, NumPy `2.4.6`
and PyYAML `6.0.5`. The import probe resolves to the isolated environment's
`Lib\site-packages\verirl\__init__.py`, not the source checkout; the CLI
reports `verirl 5.4.0` and Python `3.11.18`. No pip module is required in that
environment.

One timed run on the acceptance machine:

| Step | Seconds |
|---|---:|
| Create fresh virtual environment | 0.2095 |
| Install the local wheel and declared dependencies | 1.4567 |
| Run the quickstart from an empty directory | 0.8648 |
| Open the generated math report in offline headless Chrome and pass 19 checks | 1.3700 |
| **Total, including process launch overhead** | **3.9011** |

The preconditions are Python 3.11.18 available through the uv cache, dependency
artifacts available offline, the local wheel, and Chrome 159 installed. This is
one local observation, not a guarantee for a cold machine or arbitrary network.
The quickstart and review scripts make no network requests. Local evidence:
`runs/v5_4/clean_quickstart_timing.json`, `clean_identity.log`,
`quickstart_browser.json`.

The optional `native` extra installs and imports offline from the same wheel in
a separate environment: pandas `3.1.2` and pyarrow `26.0.1` (with their declared
dependencies). This checks packaging and native parquet availability only; it
does not add a new training or model result. `train` remains a separate extra
and was not exercised by this acceptance beyond existing CPU-safe tests.

## 4. GRPO case: an independently reproduced real-log result

The public real input is
[V5.1 Qwen2.5-1.5B-Instruct rollouts](../examples/v5_1_trl_math_100g_rollouts.jsonl):
400 rows, 100 complete four-candidate groups, 25 steps, SHA-256
`0bb9d43dbbfee9f012094b3ad3eec054e0faf4ee7943530a50c6e1fe1323c6e6`.
It comes from a real local TRL `0.29.1` GRPO run with task and format reward
components and published producer configuration. There are **no independent
held-out correctness labels**.

`scripts/recompute_v5_4_grpo_case.py` uses only the Python standard library,
imports no VeriRL production aggregation, verifies the source SHA-256, rejects
unsorted/non-contiguous groups and regenerates
`examples/v5_4_grpo_case_recomputation.json` deterministically. Its results:

- total absolute logged scalar advantage: `52.84081359055025`;
- the three all-wrong-task groups with auxiliary variance contribute absolute
  advantage `9.456907113685784`, or **17.9%**
  (`0.17896974840253033`) of the total absolute scalar advantage;
- with the same text and a fixed auxiliary weight of 0.1x (0.025 absolute),
  the totals are `52.776554177187066` and `9.392647700322609`, or **17.8%**
  (`0.17797008248754953`). Group normalization divides by the reduced
  denominator, so merely reducing a non-zero weight does not remove the
  standardized contribution; setting the auxiliary weight to zero collapses
  the all-wrong constant-task group to zero advantage;
- maximum absolute difference between logged and recomputed advantages across
  all 400 rows is `3.373308410381526e-08`.

The three groups are step 6 `gen_b00005_g0002` (lines 89–92), step 15
`gen_b00014_g0003` (lines 237–240), and step 22 M094 `gen_b00021_g0001`
(lines 341–344). For M094, task rewards are `[0, 0, 0, 0]`, format rewards are
`[0, 1, 1, 0]`, total rewards are `[0, 0.25, 0.25, 0]`, mean is `0.125`,
sample standard deviation is `0.14433756729740643`, denominator is
`0.14443756740642`, recomputed advantages are `±0.865425819188832`, logged
advantages are `±0.8654258251190186`, and the absolute deviation is at most
`5.930186564029327e-09`.

These are scalar advantages under a declared normalization rule. They are not
gradient measurements, evidence of model intent, proof of reward hacking, or
model-quality claims. M094 is a chosen diagnostic label, not a held-out
label. The 0.1x calculation is an offline hypothetical re-computation using
fixed text, not a retraining experiment. Details and exact citations are in
the [case analysis](V5_4_GRPO_CASE_ANALYSIS.md).

## 5. Performance and independent agreement

The harness invokes the installed `verirl.exe` as a fresh child process and
measures wall time, exact input/output hashes, output sizes, temporary files
and peak working set. `verirl.exe` is a small Windows launcher, so the memory
measurement sums live working sets for it and recursively discovered
descendants at 20 ms intervals using `GetProcessMemoryInfo` and Toolhelp32.
This avoids the misleading launcher-only 5.5 MiB reading. The Python child is
the dominant process. The reported peak is a sampled process-tree value, not a
single-descriptor or job-object limit.

All inputs are the existing hash-checked V5.3 synthetic fixtures; each group
has four rows. Measurements were taken one at a time on the same Windows
machine, with default filesystem cache, no CPU pinning and no other deliberate
workload. The harness includes CLI startup, scanning, scalar auditing, bounded
report construction and writing; it excludes browser opening and harness
input-hash time.

| Rows | Groups | Wall seconds | Rows/second | Peak tree working set | Temp disk | HTML bytes | JSON bytes |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 2,500 | 0.8350 | 11,975.7 | 49.29 MiB | 0 | 330,096 | 480,627 |
| 100,000 | 25,000 | 5.2954 | 18,884.4 | 49.59 MiB | 0 | 330,747 | 481,278 |
| 1,000,000 | 250,000 | 54.1414 | 18,470.2 | 51.48 MiB | 0 | 329,602 | 480,133 |

These benchmarks target fixed four-record groups with short synthetic text.
They do not establish worst-case bounds:

- larger groups stay in memory up to the default 4096 records, then spill to
  bounded temporary storage (default logical cap 2048 MiB) and require rescan;
  large-group throughput and memory were not separately measured;
- long prompt/completion text is still part of the one-group working set even
  when the report hides responses. Explicit sanitized samples are normalized
  and bounded to 800 characters per field; the benchmark did not test extreme
  text lengths;
- group-key cardinality was exercised at 250,000 distinct groups, but
  exceptionally long identifiers, many auxiliary components, larger field
  sets and batch normalization were not stress-tested. Embedded detail is
  bounded to 100 groups / 50 candidates per group / 40 source lines by default,
  and callers can raise those limits; global counters remain exact.

The 1M input is 702,325,939 bytes (SHA-256
`8c8c93fc2081532cd20baade077430c1a1409f7a762d2d75194d3120cfd7f132`); the
10k and 100k input SHA-256 values are
`aac304faec3f815f98575a28347de45c214d6107f73c7256ce04cc80e06c67e6` and
`67a5841c80203377c8fdfa6522f8a0a167bc0d67c56e9eca53cbee137bceecf3`.
Every input hash was rechecked unchanged after its run. The 1M run produced
**62,500 steps**, 250,000 groups, an audit verdict of `consistent`,
and `unknown` integrity because these synthetic inputs declare no run or shard
identity. No gate was requested, so the compatibility exit is 0; this is not a
claim that completeness was verified. The report retains 100 groups / 400
candidate rows as bounded detail, while totals cover all one million records.
Output size is bounded rather than proportional to input.

The separate standard-library reference
`scripts/independent_v5_3_reference.py` reports
`imports_verirl: false` and agrees exactly on the 1M totals: 250,000 groups,
50,341 all-wrong auxiliary-variance groups, total absolute advantage
`463611.03953944443`, maximum numeric absolute difference `0.0`, and all
250,000 groups within tolerance. Its comparison block reports `passed: true`.
The 1M HTML also passes the headless offline browser review (19/19 checks).
Local evidence: `runs/v5_4/bench/final_measure_{10k,100k,1m}.json`,
`independent_1m.json`, `browser_1m.json`.

Machine/runtime for the measurement: Windows 10.0.26300, AMD64, 20 logical
CPUs, 33,686,249,472 bytes physical memory, harness Python 3.11.18, measured
CLI `verirl 5.4.0`. These are single-run observations; they are not a
statistical performance claim or a comparison against other tools.

## 6. Verification gates

### Source checks

- Ruff `check .`: clean.
- Changed Python files pass `ruff format --check`; historical formatting of
  untouched files is not claimed.
- Complete source pytest: **452 passed**, one third-party PEFT warning,
  in **54.92 s**. This includes the quickstart, custom mapping,
  installed-style review, documentation/case reproducibility and static-demo
  tests.

### Installed-wheel reviews

The final wheel was installed in the isolated environment described above.
The review scripts create their own fixtures in fresh temporary directories
and do not read repository examples for the gate matrix:

| Review | Result |
|---|---:|
| V5.3.1 diagnostic credibility / counterexamples | 30/30 |
| V5.4 identity, quickstart, refusal, mapping and 0/10/12 matrix | 8/8 |
| Historical V5.2.1 path/reliability review | 16/16 |
| Historical V5.1.1 normalization/integrity review, expected version 5.4.0 | 7/7 |

The V5.4 review checks actual CLI/package identity, the five quickstart
outcomes, absence of generated temporary/private absolute paths, non-empty
target refusal, the three documented gate exits and the generic mapping flow.
The V5.3.1 review preserves the earlier mixed-run-ID, reversed-shard,
undeclared-cut, conflicting-group-size, partial-metadata and damaged-advantage
counterexamples; all now produce the documented refusal, unknown or gate
result rather than a false acceptance.

### Offline browser checks

Headless Chrome 159 with offline emulation reports:

- static demo: **21/21** checks, including desktop and 390 px layouts, group
  inspection, pagination/search, gate/evidence display, sanitized samples,
  inert hostile text, no private-text rendering and no external requests;
- the clean quickstart math report: **19/19**, responses hidden;
- committed math, polluted and missing-metadata examples: **19/19** each;
- the 1M streaming report: **19/19**, responses hidden.

The browser runs record zero external requests/resource entries and zero
browser/console/CSP errors; screenshots were saved locally. These are automated
headless checks, not a manual visual review or a physical mobile-device test.
Evidence is under `runs/v5_4/*browser*.json` and `runs/v5_4/shot_*`.

### Packaging and local CI

- Wheel: `dist/verirl-5.4.0-py3-none-any.whl`, **401,023 bytes**, SHA-256
  `CC14B099A076DAD7DFCA75E9AB62D358E4A5BA42137E1A3B97067394C5C4DF36`.
  Its 62 entries are rooted only at `verirl/` and
  `verirl-5.4.0.dist-info/`; metadata declares version 5.4.0, Python
  `>=3.11,<3.12`, MIT license, NumPy/PyYAML runtime dependencies, the pinned
  native extra, the existing train extra and the README. It contains no
  `AGENTS.md`, `.local/`, `runs/` or local project/user path.
- The source distribution includes the public docs, tests, scripts and
  examples used by the reproduction commands, and excludes `runs/`, `.local/`,
  agent instructions and credentials. Its final SHA-256 is recorded in the
  delivery report after this acceptance file is included; a hash cannot be
  embedded in the archive that it hashes.
- `.github/workflows/ci.yml` parses locally with jobs `cpu-tests` and
  `package-smoke`. The second job builds the wheel/sdist, creates an isolated
  environment, installs only the wheel, checks import identity, and runs the
  V5.3.1 30-check and V5.4 8-check reviews. **The remote GitHub Actions workflow
  was not run**; local execution of its review commands is not represented as
  a remote CI result.

## 7. Privacy and history check

The publication scan covers the current tracked/untracked publish candidates
and every reachable pre-V5.4 commit's patch history, without printing matched
values. It checks credential/token forms, private-key blocks, user-home and
project paths, and agent/local-only paths. Results:

- no private-key block, GitHub/Hugging Face/OpenAI-like/Slack/AWS token pattern,
  local project path, `AGENTS.md`, `.env` or `.local/` entry in the publish
  candidates;
- only fictional user-home/private-directory placeholders occur in existing
  tests. They are test data, not the workspace or a real account;
- historical patch scan found no credential pattern or local project path; the
  only user-home-like strings are those same synthetic test fixtures.

No history rewrite was needed or performed. This is a mechanical pattern scan,
not a guarantee that no sensitive information could exist in an unknown form.
The final wheel and sdist are scanned after the final build.

## 8. Reproduce the local checks

PowerShell 5.1, `$env:PYTHONUTF8 = "1"`:

```powershell
uv run --offline --no-sync ruff check .
uv run --offline --no-sync pytest -q --basetemp runs\v5_4\pytest_final

uv run --offline --no-sync python scripts\review_v5_4.py `
  --cli runs\v5_4\clean_quickstart\.venv\Scripts\verirl.exe `
  --python runs\v5_4\clean_quickstart\.venv\Scripts\python.exe `
  --expect-version 5.4.0 --report runs\v5_4\review_v54_wheel.json

uv run --offline --no-sync python scripts\recompute_v5_4_grpo_case.py `
  --out examples\v5_4_grpo_case_recomputation.json
```

The exact local commands and logs for the benchmark, independent reference,
browser and wheel build are retained under the ignored `runs/v5_4/` evidence
directory. The benchmark harness records the CLI, input, output and sample
method explicitly, and refuses to overwrite existing report targets.

## 9. Remaining limits and release decisions

- Integrity is a declaration-and-observation contract. Missing run/shard
  declarations produce `unknown`; VeriRL cannot recover rows the producer
  never logged or prove that a producer recorded every original row.
- The default CLI remains compatible with V5.3: writing a truthful report does
  not fail unless a gate is requested. CI users must select
  `--fail-on inconsistent`, `--strict-integrity` or both and handle exits
  10/11/12.
- The quickstart and performance inputs are synthetic and use controlled field
  layouts. They establish mechanics, packaging and scale behavior, not the
  prevalence of reward hacking in real training.
- The real case is limited to one inspected model/GRPO configuration family.
  There are no independent held-out task-correctness labels, no gradient
  measurements and no new retraining after the weight counterfactual.
- Remote CI, public release, PyPI, website deployment, a second-model review,
  a formal human usability study, physical mobile testing, new model downloads
  and new real `verl` validation remain unrun. No claim is made for them.
- Native parquet support was exercised at install/import level in V5.4; the
  real SmolLM2/Qwen evidence remains the prior versioned public-safe evidence.
- The V5.3.0/V5.3.1 wheels, reports and historical research records were not
  rewritten. New code remains compatible with their reports where documented.

**Release decision:** hold this as a local, reproducible candidate. External
publication or merging requires separate authorization and, if GitHub Actions
is used as evidence, a confirmed remote run.
