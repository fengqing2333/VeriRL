# VeriRL V5.1.1 Acceptance Report

Version `5.1.1` · 2027-01-02 · Branch `feat/v5.1.1`

## Verdict

**Accepted for the V5.1.1 populated-cycle scope.** All three independent
V5.1.0 findings were reproduced, captured as failing tests, fixed, and checked
through the Python API, CLI, JSON, Markdown, real A/C1/C2 evidence, an
independent arithmetic path, and a freshly installed isolated wheel.

Base: `feat/v5.1 @ 4879237` (V5.1.0 complete and clean). Implementation commit:
`c77d6f1 fix(v5.1.1): verify native integrity and unify advantage normalization`.
The acceptance-record commit is the subsequent local commit adding this file.
No historical training output was edited, no training was rerun for this
fix, and no push, publication, main merge, or V5.2 implementation occurred
before this acceptance.

## 1. Reproduction Before the Fix

The old `.local/review_51.py` was preserved unchanged and run against the old
V5.1.0 installed wheel. Output is in `runs/v5_1_1/repro/review_51_before.txt`.

| Finding | Old V5.1.0 behavior |
|---|---|
| Last 16 rows removed from A native 400-row export, original provenance | `convert` exit 0, `provenance_verified=True`; audit `96/96 consistent`, `passed=true` |
| `diagnose` normalization | No option; always group-scaled. A/C1/C2 reported 52.84081359055 / 5.99880023995 / 5.99880023995 |
| One row +9 advantage and another missing in one complete group | Second audit reported only `insufficient_evidence`, hiding the confirmed outside-tolerance count |

The new tests `test_v5_1_1_reliability.py` and
`test_v5_1_1_real_evidence.py` first ran as **14 failed, 1 passed**. The passing
case was the pre-existing missing-only control. Real-artifact tests skip when
local `runs/v5_1` evidence is absent; public CI depends only on small synthetic
fixtures.

## 2. Delivered Fixes

### Native content integrity

- For a JSONL export, the manifest-declared row count and raw exported SHA-256
  are checked. For raw parquet/file/directory input, the actual file set,
  per-file SHA-256, total declared rows, and observed rows are checked.
- Missing steps, dropped whole groups, last-step loss, and equal-length
  replacement fail by default before output is written, with expected/observed
  details.
- `allow_partial_native=True` / `--allow-partial-native` explicitly enables
  subset analysis. It preserves `schedule_verified=true`, marks
  `content_complete=false` and `provenance_verified=false`, and issues a
  mismatch warning.
- With no declared count or digest, `content_complete=None` and an undeclared
  warning are reported; no full-run completeness is invented.
- Conversion report, per-record metadata, audit JSON/Markdown, and diagnostic
  data-quality issues all disclose the states.
- A numerically consistent explicitly partial artifact remains
  `verdict=consistent` but has `passed=false` and exits nonzero.

Concrete extra checks:

- Real raw TRL parquet with its matching manifest but one declared SHA-256
  mutated: exit 1, no output.
- Real A export with an equal-length completion replacement: exit 1, no output.
- Synthetic public tests separately cover middle-step, one-group, last-step,
  equal-length replacement, extra parquet file, declared digest mismatch, and
  a complete normal input.

### Shared normalization

- `diagnose --normalization group|batch|none` and `audit-advantages` share
  `diagnostics/advantages.py` for group mean, ddof, epsilon, denominator, and
  scalar advantage arithmetic.
- `batch` requires an explicit verified `advantage_batch_id` and
  `batch_boundaries_verified=true`. A narrow compatibility path handles
  V5.1.0 verified sidecars via `generation_batch_index` and verified
  single-batch native order via the logged step. Unknown/unverified boundaries
  fail.
- Reports expose normalization, ddof, epsilon, configuration source
  (`api_default`, `cli:diagnose`, `cli:audit-advantages`, or an explicit API
  value), group denominator std, and per-group absolute advantage sum.
- The 0.1x auxiliary counterfactual uses the same normalization. In batch
  mode its denominator is recomputed from every modified candidate in the
  complete batch. Global and per-step scaled absolute advantage totals are
  explicit in the report, avoiding tests that only use cancelling ratios.
- Real A/C1/C2 are recomputed independently from raw canonical rows, not only
  asserted by aggregate constants. Independent and CLI totals:
  - A, group: `52.8408135905506...`
  - C1, none: `3.0000000000...`
  - C2, batch: `9.130344358065699...` (stable statistics, stdlib statistics,
    and NumPy agree; this is the current exact value from the raw records,
    within the instructed approximate 9.13034475).

### Combined anomaly priority

- A group with a confirmed deviation beyond tolerance and another missing
  advantage is `outside_tolerance`, overall `inconsistent`, exit 1.
- `inconsistent_records=1`, `missing_logged_advantage_records=1`,
  `groups_outside_tolerance=1`, `groups_missing_logged_advantage=1`, and
  `groups_with_mixed_evidence=1` persist through API, JSON, and Markdown.
- The missing item retains its recomputed value and null deviation/source line.
  The confirmed item retains its deviation; neither evidence type masks the
  other.
- Missing-only remains `insufficient_evidence`, exit 1. Uncomputability
  (missing task labels) remains `unavailable`, passed null, no anomaly counts.

## 3. Independent Review Script

`scripts/review_v5_1_1.py` is new and explicitly targets either an executable
or the source module. It prints the Python executable/version, imported
`verirl.__file__`, package version, and actual CLI executable/version. It
checks:

1. environment/CLI version;
2. default rejection of truncated A and explicit partial/normal integrity
   states;
3. independent group/none/batch recomputation and per-group agreement for real
   A/C1/C2, plus audit agreement;
4. unverified batch-boundary negative control;
5. combined, missing-only, and unavailable audit behavior.

Source result: **7/7 passed**, import
`src/verirl/__init__.py`, version `5.1.1`, review log
`runs/v5_1_1/repro/review_source_final.txt`.

Fresh isolated wheel result: **7/7 passed**, import from the new isolated
environment's `site-packages`, package and CLI `5.1.1`, review log
`runs/v5_1_1/package_validation/review_wheel.txt`, JSON report
`runs/v5_1_1/package_validation/review_wheel.json`.

## 4. Regression and Compatibility

| Check | Result |
|---|---|
| Ruff | Clean |
| Full pytest | **362 passed**, 1 non-project dependency warning |
| Full regression log | `runs/v5_1_1/repro/pytest_final_20270102_105408.log` |
| V5.1.1 artifact/API tests | 18 passed |
| Historical `tool_use` CLI, R1 | 64 predictions, mean verifier task reward `0.828125` |
| Historical `text_to_sql` CLI, R1 | 72 predictions, mean verifier task reward `0.7361111111111112` |
| V5.0 direct raw TRL parquet | Re-converted with matching manifest; audit 20/20 consistent, max deviation `9.439487858031725e-09`, provenance schedule/content both true/matched |
| Missing optional parquet reader | Base wheel correctly refuses raw parquet with an explicit optional-dependency error |

Regression artifacts are under `runs/v5_1_1/regression/`; detailed CLI review
environment output is under `runs/v5_1_1/repro/` and
`runs/v5_1_1/package_validation/`.

## 5. Package

- Artifact: `dist/verirl-5.1.1-py3-none-any.whl`
- Size: 325,725 bytes
- SHA-256:
  `A91BC035BCC87D50253FA07B2F492C4E8C88F9E6AB2FB2687156488B283AC462`
- Fresh environment: `runs/v5_1_1/package_validation/venv`
- Installed version/import: `5.1.1` from that environment's `site-packages`
- Base dependency check: Torch absent, pandas absent; review of all three
  findings and CPU normalization paths passed without them.
- Wheel content scan: only `verirl` and `verirl-5.1.1.dist-info`; no local
  absolute path, `.local`, private key/token, or AGENTS content hits.

## 6. Scope and Limits

- This release fixes the three reviewed reliability findings and does not add
  new training evidence. Historical V5.1.0 results and files remain unchanged.
- Content verification proves equality to declared manifest expectations for
  the supplied artifact. It does not prove a manifest itself was honest,
  reviewed, or generated independently of the artifact.
- Scalar advantages are not gradients, token losses, PPO clipping, optimizer
  updates, held-out reward-hacking labels, or training-quality claims.
- V5.1 limitations remain: verified TRL 0.29.1 single-process scope, no real
  `verl` verification, no independent labels in the native runs, and no
  second-model or human review.

## Completion

V5.1.1 acceptance is complete to this scope. Work may now start V5.2 from the
accepted commit; V5.3 is not authorized.
