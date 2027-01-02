# VeriRL V5.3.1 Diagnostic Credibility Acceptance Report

Version `5.3.1` · 2027-01-02 · Local branch `feat/v5.3.1` · Base
`feat/v5.3 @ 01ae51c`

## 1. Verdict

**Accepted for the V5.3.1 local diagnostic-credibility scope.** The release
separates observed-row numerical auditing from source-log completeness, fails
closed on conflicting run/shard metadata and declared short groups, exposes
stable evidence statuses and coverage, offers opt-in numeric and integrity CI
gates, and corrects the SmolLM2 task-reward evidence. No external publication,
push, tag or main merge was performed.

This report records single-executor implementation and self-review plus an
independent stdlib arithmetic reference, an independently written real-parquet
recomputation, a separate explicit CLI review script, historical reviews on
the installed wheel, and automated offline Chrome operation. It is not an
external audit, second-model review or human usability trial. V5.4 work starts
after this milestone's local commit; the V5.4 acceptance is separate.

## 2. Baseline Before the Fix

- Clean `feat/v5.3 @ 01ae51c`; created `feat/v5.3.1`.
- Baseline Ruff `check .` exit 0 (`runs/v5_3_1/baseline_ruff.log`).
- Baseline complete pytest: **420 passed, 1 third-party warning in 33.92 s**
  (`runs/v5_3_1/baseline_pytest.log`), matching the historical reference.
- The untouched `.local/rev53/probe.py` was run against the installed 5.3.0
  wheel at `runs/v5_3/package_validation/venv_final`. Its log is
  `runs/v5_3_1/baseline_old_probe.log`; the probe remains byte-identical.

| Old probe input | 5.3.0 CLI exit | 5.3.0 JSON audit | Old integrity result | Evidence verdict |
|---|---:|---|---|---|
| Two ordered shards, normal | 0 | consistent | all legacy booleans true | baseline control |
| Same group across files with `run_id=A/B` | 0 | consistent | merged, all true | **false acceptance** |
| Declared shard indices reversed `1,0` | 0 | consistent | merged in supplied order | **false acceptance** |
| Three undeclared equal rows cut from four | 0 | consistent | declared sizes and shards claimed verified | **unknown promoted** |
| Declared shard count 3 but only 2 supplied | 1 | no report | refused | correct refusal (only case) |
| One `logged_advantage` replaced by 9.0 | 0 | inconsistent | all true; no gate | default must stay 0, gate must fail |

## 3. Integrity Contract

### 3.1 Separate dimensions

The report retains `schema_version = verirl.stream.v1` and adds
`integrity.schema_version = verirl.integrity.v1`. Every dimension has
`status` (`verified`, `unknown`, `failed`), `applicable`, stable
`reason_codes`, and a `coverage` object containing evidence counts.

Supported optional input metadata:

| Field | Scope and support | `verified` requires | Missing/partial/conflict |
|---|---|---|---|
| `metadata.run_id` | One non-empty string for the entire explicit input set; this is one logical run. | Every record declares the same value. | Absent → `run_identity_missing`; some records absent → `run_identity_partial`; two values anywhere (cross-file group, other group, or mid-file) → `run_identity_conflict`, no report. |
| `metadata.run_config_fingerprint` (alias `metadata.config_fingerprint`) | Optional opaque non-empty string; both spellings on one record must agree. | Every record declares one value, or the field is absent on every record (not applicable). | Partial coverage → unknown; two incompatible declarations → `run_config_fingerprint_conflict`, no report. VeriRL compares declarations; it does not recompute the producer's fingerprint. |
| `metadata.shard_index` | Optional non-negative integer, record-scoped but constant on every record of one physical shard. | Every supplied file has a complete index; indices in supplied order are exactly `0..N-1`. | All absent or any partial/mixed file → membership and/or order unknown; change inside one file → `shard_index_conflict`; duplicate → index collision; gap/out-of-range or noncanonical order → refused. |
| `metadata.shard_count` | Optional positive integer, constant on every record of one physical shard and across files. | Every file and record declares it; one value equals supplied shard count (and `--expected-shards` when supplied). | Absent/partial → unknown; conflicting values or a value different from supplied count → refused. |
| `group_size` | Optional positive integer at record level. | Every record of every group declares it and the value equals the complete observed group count. | Absent/partial → unknown; conflicting values inside a group → refused; any declaration differing from the group's actual count → `group_size_mismatch`, refused. |
| `metadata.native_grouping` schedule/content evidence | Optional. Applicable only when native grouping evidence is present. Existing producer semantics are retained. | All records carry native evidence and the producer flags are true. | Absent native evidence → not applicable and excluded from summary; partial/unproven → unknown; explicit false → failed (strict gate exits 12). |

`--expected-shards` is an external claim about the number of explicit files.
It is checked against the supplied count and declared metadata, but it cannot
invent per-file shard identity. With no declared `shard_index`, membership and
order remain unknown; with count-only evidence, count may be verified while
identity/order stay unknown. Inputs are never sorted by the tool.

Additional always-observed dimensions are `input_order` (the nondecreasing
`(step, group_id)` check actually performed on every accepted row) and
`group_contiguity` (the enforced contiguous-group contract). They do not assert
that the source supplied every original row.

### 3.2 Summary

Among applicable dimensions: any `failed` → overall `failed`; otherwise any
`unknown` → overall `unknown`; only all-verified → overall `verified`.
Non-applicable native evidence does not force unknown. Optional absent
configuration fingerprint is likewise non-applicable. A missing optional
declaration never proves completeness.

Legacy fields remain present:
`sorted_input_verified`, `group_contiguity_verified`,
`declared_group_sizes_verified`, `shard_membership_verified`,
`physical_file_and_line_retained_for_details`, `schedule_verified`, and
`content_complete`. Booleans are true only for verified evidence; unknown and
failed both map to false. `audit.passed` is true only when the observed-row
verdict is consistent **and** overall integrity is verified. `audit.verdict`
remains explicitly limited to observed scalar arithmetic.

`normalize_integrity_evidence(report)` / `stream_integrity_view` is the
compatibility reader. A pre-5.3.1 report with no `integrity.dimensions` is
reported as legacy: all dimensions unknown, with reason
`legacy_report_missing_dimensions`; old booleans are ignored. Reports with
missing individual dimensions get `dimension_missing_from_report`.

### 3.3 Bounded groups, traceability and privacy

- One group is held in memory; oversized groups still spill to bounded private
  storage and rescan. No new unbounded per-record store was added.
- Group/candidate details retain sanitized physical filename, one-based shard
  index and one-based line. Inputs are never written. Source hashes are
  checked unchanged in review and subprocess tests.
- Structural conflicts, empty/corrupt input, path aliases, invalid parameters
  and I/O failures never export a new report; existing output bytes remain
  unchanged. Successful gate evaluation happens before export so terminal,
  JSON and HTML carry the same persisted gate result.
- Streaming exceptions use stable codes without raw group/completion IDs,
  metadata values, prompt/completion text, temporary paths or local input
  paths. Raw run IDs/fingerprints are not embedded in reports. Private sample
  redaction remains pattern-based and explicit opt-in; filenames are
  sanitized basenames.

## 4. CI Contract

| Situation | Exit | Report artifact | Priority / notes |
|---|---:|---|---|
| Report written, no gate requested | 0 | Yes | Compatibility default even if audit is inconsistent or integrity unknown. |
| Report written, requested gates pass | 0 | Yes | `gates.status = passed`. |
| Bad parameter/gate option/config | 2 | No | Includes non-positive epsilon, invalid limits/count expectations, malformed/duplicate case-label arguments. |
| Structural/input/output-path conflict | 3 | No | Conflicting run/fingerprint, bad/reordered/duplicate shard metadata, count mismatch, empty/corrupt/schema/order/group-size failure, output/input alias. |
| I/O failure | 4 | No | Missing/unreadable input or unwritable output/temp location; messages omit local paths. |
| Numeric audit inconsistent, `--fail-on inconsistent` | 10 | Yes | Numeric priority over integrity. |
| Audit unavailable or insufficient, e.g. missing `logged_advantage`, `--fail-on inconsistent` | 11 | Yes | Includes `logged_advantage_or_audit_evidence_missing` or `audit_unavailable`; priority over integrity. |
| Strict integrity gate fails, `--strict-integrity` | 12 | Yes | Unknown or failed applicable dimensions; does not mask an audit exit 10/11. |

`--fail-on inconsistent` locks the numeric gate: only `consistent` passes.
The strict integrity gate does not make an audit insufficient-evidence result
pass. Both flags may be combined. Gate failures print that the report was
persisted before the exit code. No `unavailable` path is currently produced by
the streamer's own valid-input flow, but the API mapping is tested directly.

## 5. Counterexamples After the Fix

The standalone `scripts/review_v5_3_1.py` creates new synthetic fixtures only
and reports **30/30** checks on both source and the installed 5.3.1 wheel.

| Counterexample | Result |
|---|---|
| Complete single file with all declarations | exit 0, audit consistent, integrity verified, both gates pass |
| Legitimate four-row group split 2+2 across `shard_index 0,1` | exit 0, one group, verified, physical shard/line retained |
| Same group across files with `run_id=A/B` | exit 3, no report, generic code, no values/paths leaked |
| Different-group or mid-file `run_id` switch | exit 3, no report |
| Incompatible explicit configuration fingerprints | exit 3, no report |
| Reversed declared indices `1,0` | exit 3, no report, no silent sorting |
| Duplicate, missing/out-of-range indices | exit 3, no report |
| `shard_index` changes inside one physical file | exit 3, no report |
| Conflicting `shard_count`, count 3 with 2 files, empty shard | exit 3, no report |
| Normal per-step metadata observations differing by step | accepted; not treated as run conflict |
| Partial group-size declaration over a complete observed group | report readable, integrity unknown, strict fails |
| Contradictory `group_size` inside a group | exit 3, no report |
| Declared last group 4 with only 3 rows | exit 3, no report |
| Four equal rows with declarations removed, one removed, three left | exit 0; scalar audit consistent, both gate paths/statuses show integrity unknown; strict exit 12 but report persisted |
| Three equal rows declared as four | exit 3, no report |
| Single-file four-row log with no source metadata | readable compatibility report, audit consistent, integrity unknown, strict exit 12 |
| Count-only shard evidence | count verified, membership/order unknown, overall unknown |
| One `logged_advantage` replaced by 9.0 | default exit 0 with `inconsistent`; numeric gate exit 10; both flags still 10; HTML/JSON gate agrees; original line/file visible |
| One `logged_advantage` missing | default exit 0 with `insufficient_evidence`; numeric gate exit 11; integrity stays verified |
| Structural failure over an existing report | exit 3, input hash unchanged, both old sentinel files byte-identical |
| Private path in group/prompt/completion/fingerprint samples | absent from HTML/JSON; `[REDACTED_PATH]` present |
| Private IDs in a structural failure | no private marker or temporary path in stderr |
| Old V5.3 report read directly from `examples/` | reader returns unknown/legacy; legacy true booleans do not survive |

Additional permanent tests cover partial shard index/count evidence, expected
shard count versus claimed identity, count/alias fingerprint conflict, batch
waiting, spill cleanup, duplicate-after-spill, path/output collisions and API
gate mapping. No named failure case was removed or weakened.

## 6. Real SmolLM2 Evidence Correction

The five original files in
`runs/v5_3/external/smollm2_360m_trl_20g/completions/` were read-only and
independently recomputed by `scripts/audit_v5_3_external.py`, which imports no
VeriRL production module. It:

1. verifies all five native SHA-256 values and the sidecar hash against the
   provenance manifest;
2. decodes 80 raw rows, groups by `step` and contiguous four-candidate order,
   and verifies every prompt/completion, component reward, candidate/group/
   batch index, group ID and logged advantage against the sidecar;
3. recomputes `task_score + 0.25 * format_score`, sample standard deviation
   (`ddof=1`), and advantages with epsilon `1e-4`;
4. joins the trainer-state component summaries separately (trainer `reward`
   is the unweighted raw component sum, not the weighted advantage scalar).

Result (`examples/v5_3_smollm2_recomputation.json`, **passed**, no errors):

- 80 records, 20 groups, five steps.
- 4/80 task successes (`task_score=1`), per step **3, 1, 0, 0, 0**; overall
  task mean **0.05**. This is not zero task reward throughout.
- 11/20 all-wrong groups have auxiliary format variance; 17/20 groups have
  zero task-reward standard deviation; 6/20 have zero total-reward standard
  deviation; 3/20 have effective task contrast. 56/80 logged advantages are
  nonzero.
- Independent maximum logged-advantage deviation:
  `7.885319397438195e-08`.
- The inspected TRL 0.29.1 `sum_then_normalize` implementation uses the
  weighted reward, default sample correction, and hard-coded denominator
  epsilon `1e-4`. `GRPOConfig.epsilon=0.2` is PPO clipping; substituting it
  yields maximum deviation `0.9218779160426214`.
- Trainer-state component checks agree within `1.8147130020906843e-08`.

The V5.3 acceptance report's two zero-task-reward statements were corrected
inline and carry a dated erratum. The retained local V5.3 state and issue
records carry the same correction. Raw files were not changed. The earlier
SmolLM2-135M all-zero runs are separate genuine negative records and are
unchanged. `verl` remains synthetic-contract-only; no real verl trajectory
exists in this work.

## 7. Verification and Package

- Ruff `check .`: clean.
- Changed Python files pass `ruff format --check`; whole-repository historical
  formatting remains out of scope.
- Final V5.3.1 source complete pytest: **443 passed**, one third-party PEFT
  warning, in `42.10 s` (`runs/v5_3_1/final_pytest.log`). This is 23
  additional tests over the 420 baseline and includes the review entry point.
- Source review `scripts/review_v5_3_1.py`: **30/30**, exit 0
  (`runs/v5_3_1/review_step2.log`); the wrapper is permanently tested.
- Isolated wheel path:
  `runs/v5_3_1/package_validation/venv_final`; Python 3.11.18; only VeriRL
  5.3.1, NumPy 2.4.6 and PyYAML 6.0.5 are installed. Torch, pandas and Jinja2
  are absent. The import probe reports the module under that venv's
  `Lib/site-packages/verirl`, not the source tree; `verirl --version` is
  `5.3.1` (`runs/v5_3_1/package_validation/import_identity.log`).
- Installed-wheel review: **30/30**, exit 0
  (`runs/v5_3_1/package_validation/review_v531_wheel.log`).
- Installed-wheel historical V5.2.1 review: **16/16**, exit 0. Installed-wheel
  independent V5.1.1 review with explicit `--expect-version 5.3.1`: **7/7**,
  exit 0.
- Installed-wheel Chrome 159.0.8154.113, offline emulation:
  three reports × **19/19**, zero external requests/performance resources/
  runtime errors: both gates passing (exit 0), damaged advantage (gate exit 10,
  report retained), and three-row removed-declaration integrity unknown
  (strict exit 12, report retained). Each has desktop/narrow screenshots and a
  browser JSON under `runs/v5_3_1/final_reports/`.
- Wheel: `dist/verirl-5.3.1-py3-none-any.whl`, 405,603 bytes,
  SHA-256
  `A36BC313E2B20CD433F918E38A29790094D3CDF37A08CF2802074E04333090EB`.
  Archive has 61 entries rooted only at `verirl/` and
  `verirl-5.3.1.dist-info/`; metadata version and MIT license are present and
  README metadata contains the V5.3.1 notice. Wheel scan found no local
  project/user path, instruction/state directory, credential prefix or
  `AGENTS.md`.
- Source distribution includes docs, tests, scripts and the public-safe
  recomputation JSON; it contains no `runs/` or `.local/` entries and no
  agent-local file. Its scan has only illustrative local-directory *names* in
  historical documentation (`runs/`, `.local/`, synthetic placeholder paths),
  not local contents or credentials; the final sdist hash is recorded in the
  delivery report after the acceptance file is included.

## 8. Commands

PowerShell 5.1, `$env:PYTHONUTF8 = "1"`, offline caches where available:

```powershell
uv run --offline --no-sync ruff check .
uv run --offline --no-sync pytest -q --basetemp runs/v5_3_1/pytest_recheck

uv run --offline --no-sync python scripts/review_v5_3_1.py `
  --report runs/v5_3_1/review_recheck.json
uv run --offline --no-sync python scripts/review_v5_3_1.py `
  --cli runs/v5_3_1/package_validation/venv_final/Scripts/verirl.exe `
  --python runs/v5_3_1/package_validation/venv_final/Scripts/python.exe `
  --expect-version 5.3.1 --report runs/v5_3_1/review_wheel_recheck.json

uv run --offline --no-sync --with pyarrow==26.0.1 python scripts/audit_v5_3_external.py `
  --input-dir runs/v5_3/external/smollm2_360m_trl_20g `
  --out examples/v5_3_smollm2_recomputation.json

uv run --offline --no-sync python scripts/review_v5_2_1.py `
  --cli runs/v5_3_1/package_validation/venv_final/Scripts/verirl.exe `
  --python runs/v5_3_1/package_validation/venv_final/Scripts/python.exe
uv run --offline --no-sync python scripts/review_v5_1_1.py `
  --cli runs/v5_3_1/package_validation/venv_final/Scripts/verirl.exe `
  --python runs/v5_3_1/package_validation/venv_final/Scripts/python.exe `
  --expect-version 5.3.1

node scripts/browser_verify_v5_3.mjs `
  --html runs/v5_3_1/final_reports/complete.html `
  --report runs/v5_3_1/final_reports/complete_browser.json `
  --expected-json runs/v5_3_1/final_reports/complete.json
```

## 9. Remaining Limits

- This remains a declaration-and-observation contract: it can distinguish
  missing evidence from conflicting declarations, but cannot reconstruct
  unlogged rows or prove a producer wrote every original record.
- `run_id` and fingerprint formats/namespaces are producer-defined; no
  cross-producer registry or cryptographic compatibility is claimed.
- Native schedule/content `failed` values can still produce a truthful report
  with overall integrity failed; strict gate exits 12, default stays 0 for
  compatibility. Group-size conflicts and shard-structure conflicts always
  refuse.
- No distributed/resumable streaming, approximate quantile, cross-run merge
  or Windows symlink-identity claim beyond the shared path preflight. Streaming
  remains scalar-advantage, ordered-JSONL, single process.
- No new real verl trajectory, training run, paid service, model download or
  external publication occurred. Browser validation is headless automated at
  desktop/narrow emulation, not manual visual or physical-device testing.
- The historical V5.3.0 wheel/examples and the V5.3.0 records were not rewritten.
  Old reports therefore remain structurally legacy and are read as unknown
  through the documented compatibility reader.
