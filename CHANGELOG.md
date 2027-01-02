# Changelog

All notable changes to `VeriRL` will be documented in this file.

## [5.4.0] - 2027-01-02

### Added
- **Installable offline quickstart**: `verirl quickstart --out-dir DIR` runs
  from the installed wheel without repository fixtures, network or a server.
  It generates explicitly synthetic math and tool-call inputs, clean/polluted/
  missing-declaration variants of one small input, five self-contained
  interactive reports, a landing page, a manifest and a generic-adapter
  mapping example. Non-empty targets are refused without overwriting files.
- **User-first documentation**: a rewritten English README and corresponding
  Chinese entry (`README.zh-CN.md`) explain applicable logs, questions, minimal
  fields, limits, the convert → validate → recompute → report/CI pipeline and
  one copyable installation path. Historical research/release links are
  retained. `docs/V5_4_BRING_YOUR_LOGS.md` covers fields, order, grouping,
  reward/normalization/epsilon definitions, missing evidence, TRL/verl
  boundaries, generic mapping and CI gates.
- **Public-safe offline static demo**: the synthetic single-file report
  `examples/v5_4_demo.html` has search/filter/pagination/group detail, renders
  all integrity dimensions and gates, includes explicit sanitized samples and
  an inert hostile-text probe, and was verified in offline Chrome at desktop
  and 390 px widths with zero external requests or runtime/CSP errors.
- **Recomputable GRPO case**: `scripts/recompute_v5_4_grpo_case.py` uses only
  the standard library on the public V5.1 Qwen2.5-1.5B / M094 log. It
  reproduces 3/100 all-wrong auxiliary-variance groups, the 17.9% and 17.8%
  absolute-advantage shares with explicit numerators/denominators, and the
  M094 standardization/epsilon arithmetic. The analysis separates observed
  trainer data, an offline fixed-text 0.1x counterfactual and unverified
  gradient/reward-hacking hypotheses.
- **Declared native extra**: `verirl[native]` declares `pandas==3.1.2` and
  `pyarrow==26.0.1` for TRL native parquet decoding; the base wheel remains
  NumPy + PyYAML only.

### Packaging and automation
- Version, changelog, roadmap, compatibility table, acceptance report, source
  distribution and wheel for the `5.4.0` local candidate. The wheel bundles
  only the package and metadata; generated synthetic examples are available
  in the source tree and through `verirl quickstart`.
- CPU GitHub Actions adds an isolated wheel job: import/version identity,
  clean-directory quickstart, the full documented gate matrix and the
  independent review matrix. Local execution evidence remains distinct from
  any future remote CI status.
- Final installed-wheel reruns cover the V5.3.1 counterexample review, historical
  V5.2.1/V5.1.1 reviews, documented quickstart exits 0/10/12, a million-row
  hash-checked synthetic input, the independent streaming reference and real
  offline-browser checks.

See [V5.4 Acceptance](docs/V5_4_ACCEPTANCE.md),
[Bring Your Own Logs](docs/V5_4_BRING_YOUR_LOGS.md) and
[Compatibility](docs/V5_4_COMPATIBILITY.md).

## [5.3.1] - 2027-01-02

### Fixed
- **Separated source integrity from numeric consistency**: streaming JSON,
  terminal output, and offline HTML now report independent `verified`,
  `unknown` or `failed` evidence for input order, group contiguity, run
  identity, optional configuration fingerprint, shard membership/order/count,
  declared group sizes, and native schedule/content provenance. Dimensions
  include stable reason codes and evidence coverage. Legacy booleans are true
  only when the corresponding evidence is verified; V5.3 reports missing the
  new dimensions are read conservatively as `unknown`.
- **Fail-closed one-run and shard boundaries**: conflicting `metadata.run_id`
  values across files, across groups or inside a file, incompatible
  `metadata.run_config_fingerprint`/`config_fingerprint` declarations,
  reversed/duplicate/missing/out-of-range shard indices, index changes within
  a file, contradictory shard counts, empty shards, conflicting group sizes,
  declared truncated groups and external shard-count mismatches are rejected
  before writing a report. Ordinary per-step metadata variation is ignored.
- **Explicit partial/unknown evidence**: logs with missing or partial source
  declarations remain readable with bounded memory, but are no longer called
  complete. Removing one row from four undeclared equal rows leaves three
  zero-advantage rows with a consistent observed-row audit and unknown source
  integrity; a declared four-row group with only three rows is refused.
  Physical shard positions and one-based lines remain traceable in details.
- **Truthful defaults and privacy**: `audit.passed` is true only for a clean
  numeric audit with verified integrity. Streaming structural errors and I/O
  failures use public-safe reason codes without raw ids, metadata values,
  prompt/completion text or local paths; failed structural runs preserve
  inputs and existing output files. Successful reports still default to exit
  zero for compatibility.

### Added
- **Streaming CI gates**: `verirl stream --fail-on inconsistent` requires a
  clean numeric audit; `--strict-integrity` requires verified applicable
  integrity. A producible report is persisted first, then exits 10 for numeric
  inconsistency, 11 for missing/unavailable audit evidence, or 12 for failed
  integrity-gate evidence. Usage/structural/I/O failures exit 2/3/4 without a
  new report. Both gates may be combined; audit exits take priority.
- **Independent V5.3.1 review**: `scripts/review_v5_3_1.py` builds temporary
  synthetic inputs, accepts explicit CLI/Python/version/report targets, prints
  the actual imported package location, and covers the counterexample matrix
  without `.local`, `runs`, old wheels or network access. Permanent semantic
  tests use synthetic fixtures only.
- **Independent real-data recomputation**: `scripts/audit_v5_3_external.py`
  reads the five original SmolLM2 parquet files without importing VeriRL,
  verifies native/sidecar hashes and every row against the sidecar, and
  recomputes weighted rewards, sample standard deviation, epsilon-normalised
  advantages and trainer-state component summaries. The public-safe output is
  [the recomputation summary](examples/v5_3_smollm2_recomputation.json).

### Corrected
- **SmolLM2 task-reward evidence**: independent recomputation found 4/80
  `task_score=1` records, by step `3, 1, 0, 0, 0` (overall mean `0.05`), not
  zero reward throughout. There are 11/20 all-wrong groups with format-reward
  variance. The weighted reward is `task_score + 0.25 * format_score`, the
  standard deviation uses `ddof=1`, and TRL 0.29.1 uses the hard-coded `1e-4`
  epsilon in the advantage denominator; `GRPOConfig.epsilon=0.2` is PPO clipping and
  produces a `0.9219` maximum deviation. The original parquet files and
  historical V5.3 artifacts are unchanged; the V5.3 acceptance report now
  carries an erratum.

See [V5.3.1 Acceptance](docs/V5_3_1_ACCEPTANCE.md) and
[V5.3 errata](docs/V5_3_ACCEPTANCE.md).

## [5.3.0] - 2027-01-02

### Added
- **Bounded-memory streaming diagnostics**: `verirl stream` and
  `stream_rollouts(...)` read explicit ordered JSONL shards as one logical run,
  require nondecreasing `(step, group_id)` and contiguous complete groups, and
  retain exact global counts/sums plus bounded group/candidate details.
  Cross-file groups, physical shard/line locations, missing tails, duplicate
  completion IDs, rank/prompt/size conflicts, corrupt rows, empty shards and
  shard-manifest gaps fail explicitly.
- **Disk-backed large groups and verified batch waits**: over-threshold groups
  spill records to a private temporary pickle and completion IDs to a disk
  SQLite uniqueness index, then use repeated scans for the same two-pass numeric
  definition. Temporary disk is bounded and cleaned after success/failure.
  Batch normalization buffers the entire verified batch or refuses at its
  declared in-flight limit; non-contiguous batch IDs are rejected.
- **Independent offline streaming report**: a new single-file HTML/JSON report
  has summary cards, anomaly/severity filtering, search, pagination, detail
  views, explicit privacy mode, hashed CSP and zero network requests. It emits
  exact global counters/sums and explicitly bounded details, with no invented
  histogram or quantile approximations.
- **Scale evidence**: fixed-seed synthetic logs at 10k, 100k and 1,000,000 rows
  (702,325,939 bytes at 1M, SHA-256
  `8c8c93fc2081532cd20baade077430c1a1409f7a762d2d75194d3120cfd7f132`).
  The million-row run covered 250,000 groups/62,500 steps in 308.27 s at
  43.42 MiB peak process working set and 324,385 HTML bytes; no temporary disk
  spill was needed at group size four. An independent stdlib-only reference
  recomputed the same global values with zero numeric difference.
- **Real non-Qwen TRL compatibility**: a local RTX 4070 run with
  `HuggingFaceTB/SmolLM2-360M-Instruct` (Apache-2.0, cached snapshot
  `a10cc151...`) produced five steps / 80 rows / 20 complete groups. Conversion
  verified all five native parquet files, content/schedule provenance, and the
  row sidecar. Production and independent audits agreed with the trainer at
  maximum absolute deviation `7.885319397438195e-08`; 56/80 logged advantages
  were nonzero. This is compatibility evidence, not a model-quality result.
- **verl boundary evidence**: official `verl==0.10.0` source/metadata was
  inspected; the PPO rollout dump has input/output/score/step/uid but no
  native scalar advantage. A clearly labeled `verl-rollout` adapter preserves
  missing advantages, marks group inference and absent batch evidence, and is
  tested only with synthetic contract fixtures. No real verl trajectory was
  available; no trainer-consistent or real-verl claim is made.

See [V5.3 Validation](docs/V5_3_VALIDATION.md),
[Streaming & Compatibility Guide](docs/V5_3_STREAMING_GUIDE.md), and
[V5.3 Acceptance](docs/V5_3_ACCEPTANCE.md).

## [5.2.1] - 2027-01-02

### Fixed
- **Original-log and destination protection**: a shared fail-closed path
  preflight now protects every read-side rollout, conversion report, policy
  report, task/prediction/mapping and native provenance/sidecar from being
  replaced by `visualize`, `diagnose`, `audit-advantages`, `convert`, `eval`
  or either `compare` mode. It checks all destinations before writing, covers
  relative/absolute/case/separator/dot aliases, existing file identity and
  hard links, and rejects duplicate HTML/JSON/report destinations. Public
  export helpers accept explicit protected inputs. Conflict failures return
  nonzero, name the options and preserve every byte.
- **Default privacy for all path spellings**: Windows drive paths with either
  slash, UNC, POSIX, home and quoted/URL forms are redacted, including spaces
  and non-ASCII path components. The complete exported object and HTML receive
  a defense-in-depth string/key privacy sweep. Distinct group, prompt,
  candidate, experiment, category, policy-action and case identifiers that
  collapse to the same redacted label receive deterministic internal suffixes,
  so filtering and exact case navigation remain unambiguous.
- **No silent named-case loss**: two different requested groups with capacity
  one now fail before export and report the minimum required capacity. Two
  labels on one group count as one target. Requests that match more than one
  group or experiment are rejected as ambiguous. New
  `--case-experiment LABEL=EXPERIMENT` scopes cross-experiment requests.
  `case_selection` explicitly distinguishes requested labels, matched labels,
  distinct requested groups, embedded groups and any truncated groups.

### Verification
- Added `scripts/review_v5_2_1.py`, accepting an explicit CLI and Python path,
  with synthetic-only temporary copies. The original hard-coded 5.2.0 probe
  remains an unchanged before-fix control.
- Added permanent tests for path identity and APIs, all path forms and fields,
  collision-safe identifiers, case scope/capacity/labels and all legacy
  writing commands. See [V5.2.1 Acceptance](docs/V5_2_1_ACCEPTANCE.md).

## [5.2.0] - 2027-01-02

### Added
- **Single-file offline interactive workbench**:
  - New `verirl visualize` command and Python API (`WorkbenchExperiment`,
    `WorkbenchLimits`, `build_workbench_data`, `render_workbench_html`,
    `export_workbench_html`) produce one self-contained HTML document with
    inline CSS/JavaScript/data. No server, CDN, telemetry, runtime network,
    or optional web dependency is used.
  - Eight linked views cover training-health triage, reward components and
    trends, GRPO advantage distribution, all-wrong/abnormal group locator,
    candidate responses/rewards/advantages/source lines, behavior degradation,
    data integrity/numeric audit, multi-experiment comparison, and observed
    historical V4 policy transitions.
  - Custom native SVG line/bar charts, equivalent tables, group/candidate
    detail, search, step/signal filters, sorting, pagination, experiment and
    component selectors, keyboard shortcuts, responsive narrow layout, and
    explicit empty/unavailable states.
  - Backend-only statistics: shared scalar normalization, histogram bins,
    quantiles, health decisions, comparison deltas, action transitions,
    bounded lists, and displayed/total counts are all computed before export.
    Frontend JavaScript only renders/filters/paginates supplied models.
- **Privacy and untrusted-log security**:
  - Default export embeds no prompt/completion text and strips absolute paths,
    non-allowlisted metadata, and source report paths.
  - Explicit `--include-samples` / `--sample-experiment` embeds bounded,
    lightly redacted excerpts (paths, URLs, secrets, emails, tokens, private
    key blocks, long hex identifiers); report states sanitization is
    best-effort, not a privacy guarantee.
  - All data is strict finite JSON, embedded with HTML-significant characters
    and line-separator characters escaped. The DOM renderer uses
    `textContent`/SVG text nodes; CSP uses hashes for the only style/script
    blocks, `default-src 'none'`, `connect-src 'none'`, and blocks external
    images/frames/workers/forms.
- **Observed V4 policy comparison**:
  - Accepts a real V4 policy report and renders backend-computed matched
    pairs, baseline/candidate correctness, correct→wrong and wrong→correct,
    complete action-transition matrix, loss/gain breakdown, coverage,
    reported interval, warnings, hypotheses, and explicitly selected sanitized
    samples. Missing reports are shown as unavailable, never fabricated.
  - The bundled real report uses V4.5 policy evidence: 750 matched pairs,
    221→87 correct, 151 correct→wrong, 17 wrong→correct, and a 750-pair action
    matrix; it is explicitly a frozen BFCL simple adapter subset result, not
    an official leaderboard score.
- **Real A/M094 evidence**:
  - The real TRL A workbench labels step 22 / `gen_b00021_g0001` as M094:
    four zero-task-reward candidates, two with positive scalar recomputed and
    logged advantages (+0.8654258), source lines 341–344. Scope labels retain
    that these are observed scalar reward-shaping signals, not gradients,
    intent, or reward-hacking verdicts.
- **Bounded large-log reports**:
  - Aggregates always cover every input row. Group summaries default to at
    most 500 prioritized groups (explicit labels retained first), candidate
    details at most 50/group, policy samples at most 12, and issue source-line
    lists at most 80; every bound reports displayed and total counts.
  - Added `scripts/benchmark_v5_2.py` and real Chrome DevTools Protocol
    verification script `scripts/browser_verify_v5_2.mjs`: actual file open,
    network offline emulation, CSP/runtime errors, DOM/data equality,
    keyboard/search/filter/pagination/experiment interactions, mobile
    overflow, XSS literal rendering, and screenshots.
- **Packaging and documentation**:
  - README, workbench guide, acceptance report, synthetic/real distributable
    HTML examples, final wheel, clean-environment generation, regression,
    historical CLI, performance/memory/page-load evidence, privacy and wheel
    scans. No V5.3 work was started.

## [5.1.1] - 2027-01-02

### Fixed
- **Native content integrity is checked, not inferred from schedule metadata**:
  - A TRL provenance manifest now verifies the supplied JSONL export's declared
    row count and SHA-256, or raw parquet file names, each file SHA-256, total
    row count, and file-set equality. Truncated steps, dropped groups,
    equal-length replacement, extra files, and native/export digest
    mismatches fail by default with expected/observed details and no output.
  - `allow_partial_native=True` / `--allow-partial-native` explicitly allows
    labeled subset analysis: schedule verification can remain true, while
    content completeness and provenance verification are false.
  - Missing declared expectations report only observed scope with
    `content_complete=None` and an `undeclared` warning. No complete-run claim
    is invented.
  - Conversion reports and every native record now expose schedule/content/
    integrity states; diagnostic data-quality issues and Markdown audit reports
    disclose them. An explicitly partial artifact can be numerically
    `consistent` but is never overall `passed`.
- **Diagnostics and audits share all scalar advantage normalization**:
  - `diagnose --normalization group|batch|none` now uses the same verified
    implementation as `audit-advantages`. Reports state epsilon, ddof,
    denominator std, normalization, configuration source, and per-group
    absolute advantage sums.
  - Batch normalization requires an explicit verified generation-batch ID
    (with a narrow legacy compatibility path for V5.1.0 sidecars and verified
    single-batch native order) and fails on mixed/unverified boundaries.
  - The 0.1x auxiliary counterfactual uses the same mode for the original and
    scaled values; batch denominators are recomputed from every candidate in
    the modified complete batch. The report exposes global and per-step scaled
    absolute advantage totals so denominator regressions cannot hide behind
    cancelling ratios.
- **Confirmed numeric inconsistency is no longer masked by missing values**:
  - A group with one advantage beyond tolerance and another missing is
    `outside_tolerance` and `inconsistent`, exits nonzero, and retains both
    the confirmed-deviation item and missing row/line. Group/API/JSON/Markdown
    counters agree and include mixed-evidence counts.
  - Missing-only groups remain `insufficient_evidence`; uncomputable groups
    remain `unavailable` with no invented anomaly counts.
- Added V5.1.1 public synthetic reliability tests, optional real-artifact
  independent recomputation tests, and `scripts/review_v5_1_1.py`, which accepts
  an explicit CLI or source module and prints the executable, package version,
  Python version, and import path. `.local/review_51.py` remains the old release
  comparison.

## [5.1.0] - 2027-01-02

### Added
- **Fail-closed numeric and evidence boundaries**:
  - Added `verirl.numerics` with finite real/integer validation, strict standard
    error correction, stable group mean/std, finite summation, standards-only
    JSON parsing/serialization, and atomic writes.
  - `audit-advantages` and diagnostics now reject NaN/Infinity, invalid types,
    non-positive epsilon, negative tolerance, unsupported `std_ddof`,
    impossible arithmetic overflow, and non-standard JSON constants. Zero
    tolerance remains valid. Invalid parameters leave no report artifacts.
  - Audit reports distinguish `consistent`, `inconsistent`,
    `insufficient_evidence`, and `unavailable`, report record/group coverage
    and missing logged advantages, and include physical input lines plus source
    file. Schema weighted totals are checked for finite intermediates.
  - Numeric input constants are rejected in canonical JSONL, generic mapping,
    and legacy TRL adapters. Report JSON is validated before either artifact is
    written.
- **TRL 0.29.1 grouping contract and sidecars**:
  - Documented/tested the native `_logs` deque and logging schedule behavior.
    Provenance manifests are auto-discovered for run directories and verified;
    schedules other than one generation batch per logged step are refused.
  - Added `--native-provenance` and `--group-sidecar`. The optional observed
    generation-batch sidecar supplies group ID, prompt ID, batch/group/candidate
    indices and is validated one-to-one against native prompts, completions,
    every reward, and trainer advantages. It can disambiguate repeated rendered
    prompts; it cannot override an unsupported schedule.
  - Diagnostics disclose sidecar grouping and withhold assurance when no
    provenance verified the schedule.
- **Reward normalization coverage**:
  - `audit-advantages --normalization group|batch|none` supports the verified
    TRL 0.29.1 `sum_then_normalize` modes. Batch mode uses per-step (generation
    batch) standard deviation; `none` still subtracts the group mean.
  - Added independent `scripts/audit_v5_1_advantages.py` using only Python
    `math` and PyArrow, validating sidecars and reporting per-item deviations,
    quantiles, failed rows, and coverage.
- **Real training evidence**:
  - Added `scripts/collect_v5_1_trl_math.py`: 100 deterministic authored
    questions (first 20 match V5.0), explicit weight/scaling/logging controls,
    real TRL training, observed sidecar, hashes, and expanded provenance.
  - A: Qwen2.5-1.5B-Instruct + LoRA, RTX 4070, 25 steps, 100 groups/400 rows;
    both production and independent audits agree 100/100, maximum absolute
    deviation `3.373308410381526e-08`.
  - B1/B2: auxiliary weights `0.10`/`1.00`, 20 groups each, both consistent.
    C1/C2: `none`/`batch` scaling, 20 groups each, both consistent.
  - D: real `logging_steps=2`, 10 steps, 40 generated vs only 20 logged groups;
    the real provenance manifest is refused (exit 1, no output).
  - E: real Qwen2.5-0.5B-Instruct + LoRA, 20 groups, independent audit
    consistent with maximum deviation `6.540461683357535e-08`.
  - Public compact evidence: `examples/v5_1_trl_math_100g_rollouts.jsonl`,
    producer manifest, independent audit, validation matrix, and diagnostic
    casebook.
- **Diagnostic recall and controls**:
  - All-wrong auxiliary-variance detection now covers varying failed primary
    rewards below the success gate, not only constant-zero task rewards.
  - `scripts/validate_v5_1_diagnostics.py` documents a natural flagged group
    with raw completions/rewards/advantages/source, real and synthetic negative
    controls, a recall regression, missing-label evidence gaps, partial
    advantage evidence, and fixed-text weight `0.25 → 0.025 → 0` counterfactuals.
- **Performance and release validation**:
  - `scripts/benchmark_v5_1.py` benchmarks explicitly synthetic 10k/100k logs.
    Three runs each yielded stable report digests; 100k rows take about 39.2 s
    with about 1.07 GiB peak working set on the recorded local CPU environment.
  - Added `docs/V5_1_VALIDATION.md`, `docs/V5_1_TRL_GUIDE.md`, and
    `docs/V5_1_ACCEPTANCE.md`; updated README and version to `5.1.0`.

### Limits
- `verl`, multi-rank/vLLM/tools/multimodal paths, and TRL versions other than
  `0.29.1` remain unverified. No real authorized `verl` trajectory was
  available; no synthetic substitute is claimed.
- Native completions still lack tokenizer-exact counts, finish/truncation
  reasons, independent evaluation labels, and per-candidate
  KL/entropy/clipping. Scalar advantages are not gradients.

### Tests
- Full CPU regression: **344 passed**, one third-party PEFT/Transformers warning;
  Ruff passed. Added reject-before-write numeric/parameter/serialization tests,
  parity against an independent expected implementation, normalization-mode
  tests, group reconstruction/provenance/sidecar tests, TRL schedule rejection,
  diagnostic sensitivity/specificity/evidence-gap tests, benchmark tool tests,
  and installed-wheel correctness/corruption/invalid-parameter checks.

## [5.0.0] - 2027-01-01

### Added
- **Native TRL per-completion import (`src/verirl/adapters/trl_native.py`, `verirl convert --adapter trl-native`)**:
  - Reads TRL `0.29.1` `GRPOTrainer(log_completions=True)` `completions_*.parquet` rows or value-preserving JSONL exports. Parquet reading is optional (`pandas`/`pyarrow`); base CPU conversion uses JSONL.
  - Requires an explicit task reward column and `num_generations`; preserves reward components, weighted totals, trainer-reported `advantage`, native file/row provenance, and documented assumptions. Task weights other than `1.0`, non-finite/missing values, incomplete or mixed-prompt chunks, duplicate prompts/source rows, ambiguous multi-file steps, and reordered ambiguous inputs fail safely.
  - Adds optional canonical `logged_advantage`. Native log exports provide tokenizer counts only when explicitly present (otherwise whitespace estimates), flag missing truncation/finish-reason data, and do not fabricate independent evaluation or per-item KL/entropy/clip fields.
- **Advantage verification (`verirl audit-advantages`, `src/verirl/diagnostics/advantage_audit.py`)**:
  - Compares trainer-reported advantages with per-group recomputation using explicit task/aux components, optional weights, configurable `eps`, and `std_ddof`; reports per-group/per-item components, total reward, mean, standard deviation, recomputed/native values, absolute deviations, exclusions, and tolerance verdict.
  - `compute_group_advantages` and `DiagnosticConfig` gain configurable `ddof`/`std_ddof` while preserving V4.5 population-std defaults. Diagnostics render the actual formula and add `--eps`/`--std-ddof` CLI options.
  - Reports add a traceable reliable-group index with IDs, scalar evidence, and source lines but no prompt/completion text. Native provenance emits explicit token-estimate, truncation-not-recorded, and reconstructed-grouping warnings.
- **Real TRL evidence and public sample**:
  - `scripts/collect_v5_trl_math.py` ran real `GRPOTrainer` on a locally cached public `Qwen/Qwen2.5-1.5B-Instruct` with LoRA on an RTX 4070, producing 5 native parquet files / 20 complete groups / 80 rows for an authored arithmetic task set.
  - `examples/v5_trl_math_native.jsonl` and its manifest preserve the real export. The diagnostic locates 3 all-wrong, 7 all-correct, and 10 mixed groups (49/80 task-correct), with 10 total-zero-variance groups and no independent evaluation labels.
  - A separately labeled injection into one real all-wrong group changes its format scores to `[0,1,0,1]` and raises detected all-wrong auxiliary-variance groups from `0` to `1`.
- **Independent arithmetic audit and second mapping**:
  - `scripts/audit_v5_trl_advantages.py` imports no VeriRL/Torch/TRL code, recomputes with Python `math` (PyArrow only decodes parquet), verifies the JSONL export against native values, and checks at least 10 complete groups. The real run's 20/20 groups agreed within the declared `1e-5` absolute tolerance; maximum deviation was `9.439487858031725e-09`.
  - An explicitly synthetic six-group arithmetic-QA fixture (`examples/v5_generic_qa_synthetic.jsonl`) with different field names and `examples/v5_generic_qa_mapping.yaml` exercises generic conversion and logged-advantage mapping without tool-call tags.
- Documentation: [V5 TRL Guide](docs/V5_trl_GUIDE.md) with native field table, exact collection/verification commands, privacy boundaries, failure modes, and compatibility matrix; [V5 Acceptance](docs/V5_ACCEPTANCE.md). Version metadata is `5.0.0`.

### Limits
- Only the stated TRL/Torch/Transformers/TRL configuration was measured. Multi-rank sharding, vLLM, tools, multimodal inputs, other reward aggregation/scaling modes, and other TRL versions are not marked verified. `verl` is not marked verified because no real trajectory plus independent recomputation was obtained.

### Tests
- Added V4.5-compatible sample-std/weighted-advantage tests, mismatch/missing/integrity tests, native converter boundary tests, real-export workflow tests, second-task generic tests, and installed-wheel checks. Existing 270-test suite retained.

## [4.5.0] - 2027-01-01

### Added
- **Rollout conversion and diagnostic availability layer (`src/verirl/adapters/`, `src/verirl/diagnostics/`, `src/verirl/schema.py`)**:
  - TRL flat/batched/callback and generic/CLI conversions now report source lines, field paths, task-key mapping, warnings, and skipped counts (`--conversion-report`, `--skip-invalid`).
  - Records persist declared `group_size`, source provenance, truncation, component weights, and optional `clip_frac`. `task_reward=None` explicitly represents total-only evidence.
  - Diagnostics assess duplicate keys, task-label availability, inferred/conflicting group IDs, mixed-prompt groups, incomplete declared groups, cross-step group-ID reuse, truncation, and evaluation-label coverage. Unsupported group/hacking metrics are `None`/unavailable with source-addressable reasons.
  - Added observed-only KL/entropy/clip-fraction per-step telemetry and endpoint trends; missing fields are never zero-filled. Added optional torch-free `diagnose_gradients()` for explicit gradient L2 norms and pairwise cosines, including zero-norm boundaries.
- **Capability-aware verifier plugins and plugin-owned aggregation (`src/verirl/verifiers/`)**:
  - Built-in `tool_use_v4` is registered on normal import. Plugins declare supported recipes and strict-verifier support; CLI/API reject unsupported combinations without swallowing `TypeError`.
  - Unified CLI/API evaluation invokes plugin aggregation (`compute_v4_metrics` for V4) and reports per-item strict correctness separately from the 60-scenario four-cell score and denominator. Regression reproduces the frozen V4 dev reference (`339/360=94.17%` per-item; `40/60=66.67%` scenario mean; family-weighted `66.67%`).
- **Paired policy degradation analysis (`src/verirl/policy_compare.py`, `verirl compare --analysis policy`)**:
  - Explicit field mapping, pre-scored boolean/score inputs, and bare-prediction scoring through `--tasks` + a registered evaluator.
  - Key-based alignment by `(dataset, seed, item_id[, candidate_id])`; rejects silent missing/duplicate pairing, validates task-version/reference identity, and supports explicit partial comparison with coverage and exclusions.
  - Reports accuracy deltas in percentage points, 2×2 transitions, action-transition matrix, old error labels plus new explanation fields, grouped and per-start degradation, worst group/seed, source-addressable samples, and deterministic hierarchical start/scenario cluster bootstrap intervals. Variants share a scenario cluster; single-start reports do not claim cross-seed stability.
  - Real frozen V4 regression evidence: BFCL simple 150 items × 5 seeds under the fixed VeriRL XML adapter (not an official leaderboard score) `221→87`, gains `17`, losses `151` (`clarify 132`, `malformed 18`, `refuse 1`); synthetic `avail_missing` 120 × 5, gains `14`, losses `77` (`67` target-function-name-correct premature calls, `10` refusals; call timing incorrect on all 77, function name correct on all 67 call losses).
- **V4.5 distributable examples, docs, and independent audit tooling**:
  - Bundled synthetic examples for `convert → diagnose` and `eval → compare`; task-agnostic math/QA pair tests; field/metric/troubleshooting/migration guide; acceptance report.
  - `scripts/audit_v45_independent.py` uses only the Python standard library and no `verirl`/`torch` imports to recompute group advantage counts/shares, telemetry means/trends, and policy transitions/group counts from raw records.

### Fixed
- Unknown TRL reward components no longer default `task_reward` to `0` (which mislabeled a correct 1/1 group as all-wrong); explicit misspelled keys no longer silently fall back.
- `tool_use_v4` no longer fails in a clean CLI process due to missing default registration or an unconditional `strict_verifier` argument.
- V4 evaluation reports now include the four-cell metric rather than only generic all-defined-prompts group success.

### Tests
- Added fail-first regression suites for ingestion availability, plugin capabilities/clean subprocesses, policy symmetry/order/partial/multi-start intervals, and telemetry/gradient boundaries. Historical V4 artifacts and research protocols were not modified or retrained.

## [4.0.0] - 2027-01-01

### Added
- **V4.0 Zero-Training Diagnosis & Hardened V3 Auditor (`scripts/audit_v3_independent.py`, `runs/v4/v4_0/`)**:
  - Verified V3 baseline (`28/28` runs exact, 17 `finance_fx` itemized) and added 4 TDD hardening tests covering empty dirs, missing files, duplicate/missing IDs, and offsetting per-item errors.
  - Executed clean `repetition_penalty=1.0` V4.0 24-scenario 5-factor zero-training diagnostic across three frozen V3 checkpoints (`0.0%` 4-cell all-pass on schema-identical `base_2tools`; `hard_fc = 66.7% / 75.0% / 81.2%`, with `95%–100%` being in-list wrong-purpose calls).
- **V4.1 Zero-Shortcut Reciprocal Data Generator & Strict Evaluator (`src/verirl/data/tool_use_v4.py`, `src/verirl/verifiers/tool_use_v4.py`, `scripts/audit_v4_independent.py`)**:
  - Resolved Codex High pre-training audit (`ctx_f9363b5d0014`: C1 purpose-blind schema shortcut + M1–M7 + m1–m2) by enforcing 100% identical parameter schemas across 18 disjoint reciprocal tool families, positive-only descriptions, zero cross-split leakage, and strict `tool_use_v4.2` scoring (leading `<think>` only, strict JSON keys/types/overflow checks, 16-category error taxonomy, pure-CPU zero-`torch` independent auditor).
- **V4.2 Root-Cause Fixes, Dev Screening & Equal-FC Threshold Diagnostic (`scripts/run_v4.py`)**:
  - Diagnosed and fixed Qwen2.5-1.5B-Instruct's inherited `generation_config.repetition_penalty=1.1` greedy-decoding collapse (enforcing `repetition_penalty=1.0`) and RTX 4070 WDDM spill (`batch_size=2, grad_accum_steps=4`, `5.3 GiB` peak).
  - Screened 12-step GRPO (`R0=61.67%`, `R1=60.00%` vs `B2=66.67%`) and derived algebraic equivalence of unweighted two-stage binary CE vs. 3-way Action-CE; kept RL out of formal confirmation.
- **V4.3 Pre-Registered 5-Seed Formal Confirmation, Unseen BFCL v3 Transfer & Report (`docs/V4_PROTOCOL.md`, `docs/EXPERIMENTS_V4.md`, `scripts/export_v4_results_and_figures.py`, `docs/figures/v4_*.png`)**:
  - Resolved Codex High pre-unseal audit (`ctx_34570e5428ea`: C1–C2, M1–M6) with cryptographic SHA-256 pre-unseal locking at `682f5f3` (`docs/V4_PROTOCOL.md` SHA-256 `fff761dd...`).
  - Executed `16/16` formal runs (`B0` ref + `5` seeds × `{B1_easy_neg, B2_hard_neg, B2_mix_neg}`, `exact_agreement=true`, `max_rate_diff=2.22e-16`) plus `16/16` unseen deduplicated BFCL v3 evals (`150 simple + 139 irrelevance`, zero V3 overlap):
    - **Confirmatory `B2_hard − B1_easy`**: 4-cell **`+21.25 pp`** (`72.08% vs 50.83%`, hierarchical 95% CI `[+12.50, +29.58]`, 5/5 wins, `supported`), `hard_4cell +52.50 pp`, `hard_fc −28.25 pp` (`0.33% vs 28.58%`), oracle `AUROC 0.9998 vs 0.9467` & `rec@fc<=2% 100.0% vs 39.5%` (`consistent_with_semantic_separation`).
    - **Honest Tradeoffs & Negative OOD Finding**: `avail_missing` dropped `−10.50 pp` (`78.00% vs 88.50%`, misses `≥ −2 pp` guardrail); cold-start 4-cell SFT severely degraded unseen BFCL `simple` (`B0 63.33% → B1 29.47% / B2_mix 22.27% / B2 11.60%`) while suppressing `irrelevance` false calls (`4.32% → 0.29%–0.43%`).

### Changed
- Removed the hard `V4_GPU_BUDGET_CAP_SECONDS` cap in `scripts/run_v4.py` (set to `None`) per explicit user request (`2027-01-01`).
- Updated `v4_tradeoff_and_cross_seed.png` Panel A legend placement to `lower left` so `B0` is unoccluded.

## [3.0.0] - 2026-12-31

### Added
- **V3.0 Anti-Shortcut Minimal-Pair Data Protocol, Hardened Verifier & Simple Baselines (`src/verirl/data/tool_use_v3.py`, `src/verirl/verifiers/tool_use_v3.py`, `src/verirl/algorithms/action_margin.py`, `scripts/run_v3.py`)**:
  - Built a 15-family strictly disjoint counterfactual minimal-pair dataset (`6 train / 3 dev / 6 heldout`: `train=1,020`, `dev=240+30`, `heldout_test=480+60`, `0` overlaps across 7 leakage levels including raw entities and `Qwen2.5` truncated tokens, `0` truncations, `synthetic=true`) with 5 anti-shortcut counterexample subtypes (`standard`, `optional_omitted`, `length_inversion`, `synonym_paraphrase`, `distractor_inversion`).
  - Hardened strict evaluator `tool_use_v3.1` against blanket parameter dumps, declarative assertions, ambiguous aliases, JSON `null` optional args, bare JSON, and incomplete 4-slot scenarios after independent pre-freeze Codex High blind review (`[AI-REVIEW]`).
  - Implemented Qwen2.5 BPE boundary-audited action-prefix logprob diagnostic, two-stage action-bias decoding with zero-bias control, and 6-way orthogonal schedule decoupling (`prompt_set_seed`, `pair_seed`, `batch_order_seed`, `slot_seed`, `rollout_seed`, `optimizer_seed`).
  - Verified V3.0 baselines on RTX 4070 (`dev`, `seed=17`): refuting H0 global scalar bias on the 13-point grid (120/120 directional separation yet observed grid max `66.67%` at `b=-1.0`, off-grid `b=-0.8` reaches `67.50%` with infeasible `fc=16.67%`; zero-bias exposes 2-vs-4 tag-length call shift `fc: 12.5% → 21.7%`).
- **V3.1 Unconfounded Schedule Ablations, Candidate Screening & Real 1.5B Gradient Audit (`scripts/verify_v3_gradients.py`)**:
  - Demonstrated under strict 1:1 action-balanced steps that pure `batch_order_seed` (`1.67 pp` range) and `rollout_seed` (`1.67 pp` range) compress V2.1's `22.5 pp` swing while `fc`/`oc` still trade off `~10.8 pp`; refuted H1 (`same_scenario λ=0` does not beat `stratified_derangement`).
  - Exposed the dead-hinge & shift-invariance defect of default `paired_margin (m=2.0)` (`0.0` gradient on 12/12 steps and on failing `both_negative` `cloud_ops` pairs) via real cold-start vs. 4-step warm-history `Qwen2.5-1.5B-Instruct` parameter-gradient audits; active `m=10.0, λ=0.25` became #1 RL candidate at 48 steps (`68.33%` vs `Std GRPO 65.83%`, `Action-CE 65.00%`).
- **V3.2 Pre-Registered Formal Confirmation & Official Gorilla BFCL v3 External Transfer (`docs/V3_PROTOCOL.md`, `src/verirl/data/bfcl_transfer.py`, `scripts/audit_v3_independent.py`)**:
  - Locked `docs/V3_PROTOCOL.md` (with independent Codex High pre-registration review resolving 4 Major & 3 Minor items) prior to unsealing `heldout_test` and executed 28 deterministic RTX 4070 runs (`3×3` new SFT `{107, 211, 307}` × rollout `{401, 503, 607}` + 4 order checks) plus 12 official BFCL v3 transfer evals (`61fc0608...`, Apache-2.0, `100 simple + 100 irrelevance`, `bfcl_v3_transfer_adapter_v1.1`).
  - Documented the two-regime inversion: on sealed V3 heldout, `Continued SFT (+1 ep)` reaches `91.81%` vs `Active Margin 85.60%` (`−6.20 pp`, hierarchical 95% CI `[−9.17, −3.61] pp`, primary hypothesis refuted), while `Active Margin` beats `Std GRPO` (`82.64%`) in 7/9 cells (`+2.96 pp`, worst cell `74.17% → 80.42%`, `K=3` hierarchical CI `[−0.19, +8.01] pp`); on external BFCL v3 `simple`, `Continued SFT` drops on 3/3 seeds (`68.67% → 64.67%`) while KL-regularized RL rises (`Std GRPO 72.00%`, `Active Margin 73.33%`) at higher `irrelevance` false calls (`12.00%` vs `6.33%`).
  - Pure-CPU zero-`torch` independent auditor (`scripts/audit_v3_independent.py`) verified 99.874% (`13,423/13,440`) exact item agreement and surfaced `17` RL parser-leniency edge cases on Chinese `finance_fx` (exploratory strict-XML preserves arm ordering and the `adverse` primary verdict while shifting `Active Margin − SFT` paired pass to `inconclusive` and `Active Margin − Continued SFT` overall strict to `violated`).
- **V3.3 Exploratory Cross-Scale Verification, Reproducibility Pack & Report (`scripts/run_v3_cross_scale.py`, `scripts/export_v3_results_and_figures.py`, `scripts/smoke_v3_cpu.py`, `docs/EXPERIMENTS_V3.md`, `docs/figures/`, `examples/v3_sample/`)**:
  - Verified single-seed (`sft107/roll401`) 4-arm contrast on `Qwen/Qwen2.5-0.5B-Instruct` (`4/4` pure-CPU exact, `max_rate_diff=1.11e-16`), confirming the same ordering (`Continued SFT 58.33% >> Active Margin 5.42% > Std GRPO 0.42% >= SFT 0.00%`) and uncovering an in-domain vs. unseen-family transfer gap (`Std GRPO` achieved `111/192` in-domain training calls yet `1/240` unseen heldout calls).
  - Delivered 4 real-data figures (`docs/figures/v3_*.png`), sanitized public sample (`examples/v3_sample/`), pure-CPU 2-step smoke script, curated 9-case failure casebook, and full V3 test suite.

## [2.1.0] - 2026-12-30

### Added
- **v2.1.1 Training Non-Determinism Investigation & Deterministic Research Mode (`src/verirl/rollout/determinism.py`, `src/verirl/algorithms/grpo.py`, `src/verirl/algorithms/sft.py`, `tests/test_determinism.py`)**:
  - Added `StepTrajectoryRecorder` and `compare_trajectories()` logging per-step & per-inner-update Python/NumPy/Torch/CUDA RNG digests, prompt/input/generated token IDs, rewards, applied advantages, old/ref/current logprobs, KL, loss, pre/post-clip grad norms, parameter/gradient/optimizer digests, and exact first-divergence localization.
  - Added optional `DeterminismConfig` & `apply_determinism_mode()` managing `CUBLAS_WORKSPACE_CONFIG=:4096:8` pre-CUDA-init validation, `torch.use_deterministic_algorithms`, SDPA attention backend (`math`/`eager`), TF32/cuDNN switches, and isolated rollout vs. training RNG streams.
  - Executed 20 process-isolated RTX 4070 runs (`runs/v2_1/determinism/`): 4/4 `default` repeats diverged at step 0–1 (`grads_pre_clip`, up to `12.50 pp` OOD Call swing), whereas 4/4 Deterministic Research Mode repeats achieved 100.00% bit-exact reproducibility (`L2=0.0`, `392/392` tensors, `120/120` predictions) at `+15.7%` train time / `+1.8%` VRAM; deterministic `E vs F` (seeds `17, 29, 53`) diverged strictly at the first all-wrong gating step (`step 4 / 4 / 10`) with minimal net OOD impact (`0.0 / 0.0 / -0.8 pp`).
- **v2.1.2 Decoupled-Seed Causal Attribution (`scripts/run_v2_1.py`)**:
  - Explicitly decoupled `data_seed`, `sft_seed` (`lora_init_seed`, `sft_shuffle_seed`), orthogonal `prompt_set_seed` vs. `order_seed`, `rollout_seed`, `optimizer_seed`, and `bootstrap_seed`.
  - Executed 33 deterministic RTX 4070 runs (`3 SFT + 18 3×3×2 SFT×Rollout×{A,D} + 6 Order-Only + 6 Prompt-Set-Only`, `133.9 min`, peak `5,326.3 MiB` VRAM), demonstrating that `SFT × Rollout` interaction (`96.8%` of Arm A OOD strict SS), `rollout_seed`, and presentation order alone (`22.5 pp` strict swing) drive bidirectional collapse alongside SFT initialization.
- **v2.1.3 Fixed-Rollout Mechanism & Real Parameter-Gradient Verification (`src/verirl/algorithms/gradient_audit.py`, `scripts/verify_advantage_gradients.py`, `tests/test_advantage_gradients.py`)**:
  - Verified D/E/F across 8 controlled regimes on toy FP32 models and exact recorded `Qwen/Qwen2.5-1.5B-Instruct` token IDs (`FP64` cosine similarity), proving Standard GRPO scale invariance, AdamW first-step adaptive neutralization of `E`'s linear decay (`98.2%` of `D`'s update L2), exact zeroing of policy gradients by `F`, and residual KL regularization pull-back updates when `pi != ref`.
- **v2.1.4 Independent Pure-CPU Audit, Hierarchical Bootstrap & Complete Config Fingerprinting (`scripts/audit_v2_independent.py`, `src/verirl/compare.py`, `src/verirl/run_fingerprint.py`, `tests/test_resume_fingerprint.py`)**:
  - Added standalone pure-CPU `scripts/audit_v2_independent.py` (zero `torch`, zero `verirl.compare` imports, 12-case handwritten evaluator oracle) independently confirming V2.0 (`<=1e-12`, `0` W/T/L mismatches) and all 33/33 V2.1 causal runs + ANOVA SS (`max_rate_diff=0.0`).
  - Added `compute_v2_1_extended_multiseed_stats()` in `src/verirl/compare.py` with within-seed vs. between-seed SE decomposition, two-stage hierarchical bootstrap, and small-K non-independence disclosures.
  - Added `src/verirl/run_fingerprint.py` covering all training hyperparameters, revisions, digests, seeds, schedules, and artifact row/checksum integrity across `scripts/run_v2.py` and `scripts/run_v2_1.py` with 22-parameter regression tests.
- **v2.1.5 V2.0 Historical Errata & Report (`docs/EXPERIMENTS_V2_1.md`, `docs/ROADMAP_V2_1.md`, `docs/EXPERIMENTS_V2.md`)**:
  - Preserved all V2.0 historical numbers/artifacts untouched while publishing 5 explicit errata correcting Seed 29 `D -> E -> F` attribution (`38.8% -> 4.8% -> 0.0%`), Seed 17 Arm B over-calling (`call=95.8%, fc=47.2%, oc=2.1%`), coupled single-seed correlation vs. causation, 2×2 factor attribution (`C - A` / `D - B` vs `B - A` / `D - C`), and default CUDA non-determinism caveats.

### Fixed
- Synced `uv.lock` package version from stale `0.2.0` to `2.1.0` matching `pyproject.toml` and `src/verirl/__init__.py`.
- Fixed dual-adapter checkpoint loading (`checkpoint/policy/adapter_model.safetensors`), `group_success_rate` key resolution, GRPO `checkpoint_digest` persistence in `scripts/run_v2.py`, process isolation for default vs. deterministic CUDA baselines, and FP64 cosine accumulation over 18.5M-parameter gradient vectors.

## [2.0.0] - 2026-12-30

### Added
- **v1.1 Balanced Data Protocol & 5-Level Zero-Leakage Audit (`src/verirl/data/tool_use_v2.py`, `scripts/generate_tool_use_data.py --protocol v2`)**:
  - Preserves legacy v1 generators bit-for-bit while adding a frozen 4-split v2 protocol (`train=48`, `dev=24`, `id_test=24`, `ood_test=24` scenario groups = `240/120/120/120` prompts) with exact `tool × language (en/zh) × target_tool_position (0/1)` cross-coverage, 130 aligned language-independent refusal scenario pairs, counterfactual tool-order preservation, and separate paired position-swap stress sets (`*_pos_swap.jsonl`).
  - Enforces 5-level deduplication and cross-split leakage checks (`scenario_signature` covering call args + visible-arg clarifications + language-independent refusal IDs, decoy-independent `prompt_text_only`, `order_invariant`, `formatted_input`, and actual tokenizer `truncated_tokens`) with whole-group resampling and SHA-256 frozen manifests (`Audit: PASS`, `0` overlaps, `0` truncations under `Qwen/Qwen2.5-1.5B-Instruct` tokenizer).
  - Split `clarify_on_refuse` (should refuse -> clarify) from `over_clarification` (should call -> clarify) in `src/verirl/verifiers/tool_use.py` and `evaluation.py`, enforced strict JSON type checking before value comparison, strengthened multi-action output detection, removed overly broad `"to"`/`"from"` aliases, and added independent handwritten boundary and anti-leakage tests.
- **v1.2 Sampling Logprob Alignment & Offline Recomputation (`src/verirl/rollout/sampling_audit.py`, `src/verirl/algorithms/offline_recompute.py`, `scripts/verify_sampling_alignment.py`)**:
  - Added explicit `top_k`, `repetition_penalty`, `typical_p=1.0`, `min_p=None` propagation in `sampler.py` and `grpo.py`, plus `false_call_penalty`/`over_clarify_reward`/`format_weight` passthrough in `train_runner.py`.
  - Verified FP32 no-dropout step-by-step generation logprobs vs pre-update `old_logps` (`max_abs_err <= 1e-5` across left-padding, EOS, truncation, and batch sizes 1/2/4; counterexamples with temperature/top-p/repetition-penalty diverging > `1e-2`–`1e-3`). Measured RTX 4070 BF16 error quantiles (`p50=0.0016, p95=0.1027, max=0.2503` aligned vs `p50=0.0942, max=0.5338` legacy).
  - Added offline reward & advantage recomputation on cached prompt rollout groups (explicitly separated from 5-prompt scenario groups) and unified `>= task_success_threshold` across `advantages.py`.
- **v1.3 & v2.0 Multi-Seed Controlled Experiments, Paired Bootstrap & Pure-CPU Verification (`configs/v2/`, `scripts/run_v2.py`, `scripts/recompute_v2_report.py`, `src/verirl/compare.py`, `docs/EXPERIMENTS_V2.md`, `examples/v2_trace_sample.jsonl`)**:
  - Extended `src/verirl/compare.py` with strict split-digest & content-fingerprint verification, fixed lower-is-better paired win polarity for `false_call_rate`, 5,000-replicate scenario-group paired bootstrap 95% CIs (shared resample indices across all arms & seeds), 2×2 interaction contrast `(D-C)-(B-A)`, and pre-locked OOD decision verdicts.
  - Executed resumable dev (`seed=42`, `20.9 min`) and formal 3-seed (`17, 29, 53`, `73.0 min`, 3 SFT + 18 GRPO = `1,728` rollouts, peak `5,194.9 MiB` VRAM) experiments on local RTX 4070.
  - Independently recomputed all formal tables and CIs on pure CPU (`scripts/recompute_v2_report.py`: `torch_imported=False, matches_gpu_summary=True, mismatches=0`).

### Fixed
- Fixed cross-decoy clarification and cross-lingual refusal scenario leakage caught during independent cross-model review before formal data freeze.
- Fixed `_trim_generated_tokens` in `src/verirl/rollout/sampler.py` so non-EOS pad tokens inside sequences are never prematurely truncated.
- Unified `task_rewards >= task_success_threshold` gating boundary in `src/verirl/algorithms/advantages.py`.
- Fixed `strict=True` parameter type check ordering in `src/verirl/verifiers/tool_use.py` so mismatched JSON types consistently report `wrong_arg_type`.

## [1.0.0] - 2026-12-30

### Added
- **Text-to-SQL Second Verifier/Evaluator Plugin (`src/verirl/verifiers/text_to_sql.py`)**:
  - Built on stdlib in-memory `sqlite3` with read-only authorizer and DDL/DML/PRAGMA safety rejection (`unsafe_sql`).
  - `TextToSQLVerifier` (weak single-DB execution matching `train_db_sql` with `R0`/`R1`/`R2`/`R3` recipes and `strict_verifier` toggle) vs. `TextToSQLHeldoutEvaluator` (multi-DB mutated execution across `eval_dbs_sql` catching `false_positive_single_db` shortcuts such as hardcoded literals, missing `DISTINCT`, `NULL`/empty-table edge cases, and wrong predicates).
  - Bundled synthetic demo datasets (`examples/text_to_sql_tasks.jsonl`, `examples/text_to_sql_predictions_demo.jsonl`, marked `metadata.synthetic = true`) verifying `verirl eval --task text_to_sql` → `verirl diagnose` and cross-task `Correctness-Aware Group Advantage` transfer.
- **CPU-Only GitHub Actions CI (`.github/workflows/ci.yml`) & `torch`-Optional Test Hygiene**:
  - Added pure-CPU CI workflow (`uv sync --dev`, `uv run ruff check .`, `uv run pytest -v` on Python 3.11) and `pytest.importorskip("torch"|"peft")` guards across training test modules so CPU-only environments pass cleanly without CUDA dependencies.
- **Open-Source Release Polish (`README.md`)**:
  - Updated `README.md` with 3-layer architecture overview, full 5-CLI quickstart (`diagnose` / `convert` / `eval` / `train` / `compare`), `TRL` `VeriRLTRLCallback` integration snippet, and real RTX 4070 benchmark & Experiments 1–3 highlights.
- **Tests**:
  - Added `tests/test_text_to_sql.py` and end-to-end Text-to-SQL CLI tests in `tests/test_cli.py` (158/158 tests passing with `--extra train`; 124 passed / 10 skipped on pure CPU).

## [0.5.0] - 2026-12-30

### Added
- **Correctness-Aware Group Advantage (`src/verirl/algorithms/advantages.py`, `grpo.py`, `train_runner.py`)**:
  - Decouples task advantage (`A_task`) from un-std-normalized auxiliary advantage (`A_aux = r_aux - mean(r_aux)`) and gates `A_aux` by group completion status (`aux_gate_all_wrong`, `aux_gate_partial`, `aux_gate_all_correct`, `aux_advantage_weight`), eliminating scale-invariance amplification in all-wrong groups.
- **Paired Multi-Run Comparison CLI (`src/verirl/compare.py`, `src/verirl/cli.py`)**:
  - Implemented `verirl compare <run_a> <run_b> ... [--names ...] [--out compare.md] [--json compare.json]` reporting generation token budget, GPU wall-clock time, in-domain & OOD unseen-schema held-out success, action breakdown, diagnostics, and paired per-prompt win/tie/loss deltas.
- **3 Controlled Core Experiments on Local RTX 4070 (`scripts/run_experiments.py`, `docs/EXPERIMENTS.md`)**:
  - End-to-end reproducible evaluation on `Qwen/Qwen2.5-1.5B-Instruct` (BF16 + LoRA `r=16` + GC, 10.5 min total, peak `6.4 GiB` VRAM):
    - Exp 1 (Base vs SFT vs Online DPO vs Standard GRPO): exposed real `R2` over-clarification collapse (`False Call` `16.7% → 0.0%` at cost of `100%` over-clarification).
    - Exp 2 (Standard GRPO vs Dr.GRPO vs Correctness-Aware GRPO): cut actual applied all-wrong aux `|A_i|` share from `24.9%` to `0.0%`, lifted OOD success to `46.0%` (`+4.0%` paired vs Standard GRPO), and lowered counterfactual flip rate (`5.0%` ID / `10.0%` OOD), while honestly documenting task-reward asymmetry and cold-start boundaries.
    - Exp 3: verified `k3` pathwise reverse-KL gradient (`cos 0.99997`) vs full forward-KL gradient (`cos 0.99999`), monotonic `inner_updates=1/2/4` clipping (`0.00% / 3.04% / 6.87%`), and zero-var task filtering (`73.4%` backward token savings, `21.3%` faster online).
- **Tests**:
  - Added mathematical unit tests for Correctness-Aware Group Advantage (`tests/test_advantages.py`), `verirl compare` (`tests/test_compare.py`), GRPO integration (`tests/test_grpo.py`), and CLI tests (`tests/test_cli.py`) — 130/130 tests passing.

### Fixed
- Explicitly pinned `repetition_penalty=1.0` during rollout sampling (`src/verirl/rollout/sampler.py`, `src/verirl/algorithms/dpo.py`) to prevent `Qwen2.5` default `generation_config.json` (`repetition_penalty=1.1`) from biasing `<tool_call>` vs `<clarify>` logits and breaking on-policy alignment.

## [0.4.0] - 2026-12-30

### Added
- **Batched Rollout Sampler (`src/verirl/rollout/sampler.py`)**:
  - Single-GPU left-padded batched generation with KV cache (`sample_group_rollouts`), explicit memory phase separation (`eval()`, `no_grad()`, CPU detachment, `torch.cuda.empty_cache()`), automatic `TrainingVerifier`/`HeldoutEvaluator` scoring, and standard `v0.1` `RolloutRecord` JSONL persistence (`append_rollouts`).
- **2×2 Normalization Group Advantages & Zero-Variance Filtering (`src/verirl/algorithms/advantages.py`)**:
  - `AdvantageConfig`, `GroupAdvantageOutput`, and `compute_group_advantages` supporting standard GRPO (`std_norm=True`), Dr.GRPO (`std_norm=False`), independent `length_norm` switch, and fine-grained `zero_var_filter` (`none | total | task`).
- **KL Estimators & Discrete Gradient Verification (`src/verirl/algorithms/kl.py`, `scripts/verify_kl_gradients.py`)**:
  - Pure-PyTorch `compute_kl_penalty` (`k1` and non-negative `k3` via `expm1`) and `compare_discrete_kl_gradients` verifying value unbiasedness (`k3`: `0.7182` vs exact `0.7188`, 5.4× lower std than `k1`) and backpropagation gradient alignment (`k3` pathwise matches reverse KL grad, `k3` full matches forward KL grad).
- **Pure-PyTorch White-Box GRPO / Dr.GRPO (`src/verirl/algorithms/grpo.py`)**:
  - Explicit three-policy separation (`Reference Policy`, frozen `Old Policy`, updated `Current Policy`), clipped PPO/GRPO surrogate loss with `inner_updates >= 1`, per-step `ratio` / `clip_frac` / `entropy_mean` / `kl_mean` / `effective_groups` logging, and automatic `v0.1` `rollouts.jsonl` output.
- **Training Runner, CLI & 4070 Configs (`src/verirl/train_runner.py`, `src/verirl/cli.py`, `configs/`)**:
  - Wired `verirl train --config <yaml>` supporting `algorithm: sft | dpo | grpo` and added RTX 4070 (12GB) YAML configs (`configs/sft_1.5b_4070.yaml`, `configs/dpo_1.5b_4070.yaml`, `configs/grpo_1.5b_4070.yaml`).
  - Verified live RTX 4070 `Qwen/Qwen2.5-1.5B-Instruct` SFT → GRPO → `verirl diagnose` end-to-end loop (`4684.9 MiB` SFT / `4960.3 MiB` GRPO peak VRAM).
- **Tests**:
  - Added `tests/test_advantages.py`, `tests/test_kl.py`, `tests/test_sampler.py`, `tests/test_grpo.py`, and `verirl train` end-to-end CLI tests in `tests/test_cli.py` (120/120 tests passing).

## [0.3.0] - 2026-12-29

### Added
- **Pure-PyTorch Logprob Alignment (`src/verirl/rollout/logprobs.py`)**:
  - `build_prompt_completion_tensors`, `compute_position_ids`, `forward_causal_lm_logits`, `gather_logprobs_and_entropy` (optional chunked float32 log-softmax + entropy), and `compute_completion_logprobs` with exact left-padding invariance and zero off-by-one shift errors.
- **Explicit Post-SFT Reference Policy Management (`src/verirl/algorithms/reference.py`)**:
  - `merge_sft_lora_and_init_rl_lora` (`MergedSFTReferenceManager`) using `merge_and_unload()` so the frozen base weights equal the post-SFT policy before attaching a fresh RL LoRA adapter.
  - `setup_dual_adapter_policy` (`DualAdapterReferenceManager` + `reference_policy_context`) and `FrozenModelReferenceManager`, preventing accidental fallback to raw pre-SFT base weights via `disable_adapter()`.
- **Pure-PyTorch White-Box SFT & Online DPO (`src/verirl/algorithms/sft.py`, `src/verirl/algorithms/dpo.py`)**:
  - Assistant-only Masked Cross-Entropy (`compute_masked_sft_loss`) with exact macro-batch valid-token normalized gradient accumulation, LR scheduling, and checkpoint export (`train_sft`).
  - Hand-written DPO loss (`compute_dpo_loss`) with reward margin & accuracy metrics, on-policy preference pair builder (`build_preference_pairs_from_rollouts`), and `train_online_dpo` loop.
- **Deterministic Tool-Use Tri-State Dataset Generator (`src/verirl/data/tool_use_gen.py`, `scripts/generate_tool_use_data.py`)**:
  - Seeded bilingual (EN/ZH) tri-state (`call`/`clarify`/`refuse`) generator with strictly disjoint in-domain (`train`/`val`) vs OOD (`ood_test`) schemas, distractor literals, counterfactual pairs, and 100% evaluator-verified `gold_completion` targets.
- **RTX 4070 (12GB) Memory & Throughput Benchmark (`scripts/bench_4070.py`)**:
  - Measured `Qwen/Qwen2.5-1.5B-Instruct` (BF16 + LoRA `r=16` + Gradient Checkpointing): SFT `4x512` at `7502.7 MiB` alloc (`0.6464 s/step`, `3168.3 tok/s`), `2x1024` at `7506.7 MiB` alloc (`0.6631 s/step`), Online DPO (`2x4` gens, `256+128` tokens) at `6593.7 MiB` alloc (`6.9938 s/step`).
- **Tests**:
  - Added `tests/test_logprobs.py`, `tests/test_sft.py`, `tests/test_dpo.py`, `tests/test_tool_use_data.py`, and CPU-only tiny LM fixture `tests/_tiny_lm.py` (104/104 tests passing).

## [0.2.0] - 2026-12-29

### Added
- **Pluggable Verifier / Evaluator Protocol & Registry (`src/verirl/verifiers/base.py`)**:
  - Immutable, validated `TaskExample`, `VerifierResult`, and `EvalResult` dataclasses.
  - Abstract base classes `TrainingVerifier` and `HeldoutEvaluator` with registry API (`register_verifier`, `get_verifier`, `register_evaluator`, `get_evaluator`, `list_verifiers`, `list_evaluators`).
  - `load_task_examples` JSONL loader and `to_rollout_record` bridge producing strictly validated `v0.1` `RolloutRecord` objects.
- **Tri-State Tool-Use Plugin (`src/verirl/verifiers/tool_use.py`)**:
  - Deterministic bilingual (EN/ZH) response parser (`parse_tool_response`) supporting `<tool_call>`, `<clarify>`, `<refuse>`, fenced JSON blocks, bare JSON, and `<think>` stripping.
  - Distractor literal/ID copy detector (`detect_copied_distractors`).
  - `ToolUseVerifier` supporting `R0` (pure task correctness), `R1` (ungated format reward), `R2` (asymmetric false-call penalty vs over-clarification reward + format reward), and `R3` (correctness-gated auxiliary reward), with explicit `strict_verifier` toggle (default `False` to expose weak-verifier vs strong-evaluator gaps).
  - Strict independent `ToolUseHeldoutEvaluator` auditing exact tool/argument schemas, hallucinated args, distractor copies, focused missing-argument clarification, and explicit refusal explanations.
- **Aggregated Evaluation & Counterfactual Audit (`src/verirl/verifiers/evaluation.py`)**:
  - `PredictionRecord`, `load_predictions`, `EvalSummary`, `evaluate_predictions`, `render_eval_markdown`, and `write_eval_report`.
  - Computes verifier-vs-evaluator mismatch rate, correct call / false call / over-clarification / false refusal rates, tri-state `group_success_rate`, `distractor_copy_rate`, and paired `counterfactual_flip_rate`.
- **CLI & Synthetic Demo**:
  - Added `verirl eval <predictions.jsonl> --tasks <tasks.jsonl> --task tool_use --recipe R0|R1|R2|R3 [--out-report eval.md] [--json eval.json] [--out-rollouts rollouts.jsonl] [--strict-verifier]`.
  - Added synthetic demo datasets `examples/tool_use_tasks.jsonl` and `examples/tool_use_predictions_demo.jsonl`.
- **Tests**:
  - Added `tests/test_verifiers_base.py`, `tests/test_tool_use.py`, end-to-end `verirl eval -> verirl diagnose` test in `tests/test_cli.py`, and regression test for `VeriRLTRLCallback.on_log` sequence counters in `tests/test_adapters.py`.

### Fixed
- `VeriRLTRLCallback.on_log` in `src/verirl/adapters/trl.py` now reuses instance `_prompt_counter` / `_group_counter` when processing sequence payloads, preventing duplicate auto-generated primary keys across repeated same-step callbacks.

## [0.1.0] - 2026-12-29

### Added
- **Standard Rollout Log Protocol (`src/verirl/schema.py`)**:
  - Immutable, strongly validated `RolloutRecord` dataclass with required and optional fields (`eval_success`, `logprob_mean`, `entropy_mean`, `kl_mean`, `metadata`).
  - Strict JSONL validation via `load_rollouts` / `dump_rollouts` rejecting missing fields, invalid types (including booleans for numeric fields), negative counts, `NaN`/`Inf`, inconsistent `total_reward` sums (configurable tolerance and optional `aux_weights`), and duplicate `(step, group_id, completion_id)` keys with line numbers.
  - Deterministic grouping helpers `group_by_step` and `group_by_step_and_group`.
- **Framework-Agnostic RLVR Diagnostics Engine (`src/verirl/diagnostics/`)**:
  - Fine-grained zero-variance group classification (total zero-var, task zero-var, all-wrong auxiliary-variance, and effective contrast groups).
  - GRPO group-normalized advantage computation and `Auxiliary Advantage Ratio` metric with explicit scale-invariance diagnostic comparison (`0.1x` scaled auxiliary weight).
  - `Reward-Success Gap` tracking with held-out denominator reporting and automatic divergence inflection-step detection.
  - Action distribution, error tag, and response token length drift tracking (split by `eval_success` or `task_reward`).
  - `Hacking Casebook` extracting Top-K suspicious samples (verifier/eval mismatches, high-reward eval failures, all-wrong-group positive-advantage completions, and length outliers).
  - Markdown and structured JSON report exporters (`render_markdown_report`, `write_report`).
- **External Framework Adapters (`src/verirl/adapters/`)**:
  - Lightweight `TRL` adapter supporting both flat and batched `GRPOTrainer` rollout dicts plus duck-typed `VeriRLTRLCallback` (zero dependency on `trl`).
  - Configurable `generic` field-mapping adapter supporting YAML/JSON/dict dot-path mappings and token count estimation.
- **CLI & Synthetic Case Study**:
  - `verirl diagnose <rollouts.jsonl> [--out report.md] [--json report.json] [--top-k N] [--task-success-threshold X]`
  - `verirl convert <input.jsonl> --adapter trl|generic --out <rollouts.jsonl> [--mapping map.yaml] [--task-reward-key KEY]`
  - `examples/sample_hacking_rollouts.jsonl` (explicitly labeled **Synthetic Case Study**).
- **Tests (`tests/`)**:
  - Unit and integration tests covering schema validation, GRPO scale-invariance math assertions, divergence/drift/casebook diagnostics, TRL/generic adapters, and CLI end-to-end flows.
