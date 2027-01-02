# VeriRL V5.2.1 Reliability Acceptance Report

Version `5.2.1` · 2027-01-02 · Branch `feat/v5.2.1` · Base
`feat/v5.2 @ cd3c2d7`

## 1. Verdict

**Accepted for the V5.2.1 measured scope.** The three independently reproduced
failures are fixed at their shared causes, with permanent regression tests,
source and isolated-wheel probes, a fresh CPU-only wheel, historical numeric
checks and real Chrome verification. Original inputs and pre-existing distinct
destinations are protected by a fail-closed preflight shared by all writing
commands. Default privacy redacts the tested Windows/UNC/POSIX/home path
families, and named cases are either completely embedded or the export fails
before writing with the required capacity.

This is single-model implementation and self-review with independent
arithmetic/path probes and automated browser checks. It is not a second-model
review, external penetration audit, human usability trial or official
benchmark result.

## 2. Reproduced Baseline

The previous V5.2.0 isolated environment was left untouched and used as the
before-fix control. Its version/import identity was `5.2.0` from its own
`site-packages`.

| Check | Before-fix result |
|---|---|
| Unmodified original V5.2.0 local review probe | `--out=input` overwrote the synthetic log with HTML; `--out=--json` exited 0; only one of two requested cases was retained; a forward-slash Windows prompt path remained in default HTML |
| New explicit probe on 5.2.0 | exit 1, **6/16** checks passed |
| Ruff baseline | clean |
| Full pytest baseline | **373 passed** |
| New permanent V5.2.1 tests on unfixed source | **9 failed** |

The old probe remains unchanged. The new
`scripts/review_v5_2_1.py --cli ... --python ...` uses explicit executable
paths, prints the actual version/import location, creates only fresh temporary
synthetic copies and reports pass/fail plus exit status.

## 3. File Protection

`src/verirl/path_safety.py` is the shared preflight. It treats every supplied
read-side path as protected and every destination as untrusted until checked:

- Existing paths are compared with file identity, including hard links;
  not-yet-existing paths are compared by resolved parent/name and normalized
  case.
- Relative/absolute spellings, forward/back slashes, dot segments and Windows
  case variants converge to the same identity.
- Input/output collisions and output/output collisions fail before a directory
  or file is created. The error names the options and paths, returns nonzero
  and leaves input and existing target bytes unchanged.
- Symbolic-link destinations, dangling links and destination directories are
  rejected as unsafe rather than interpreted ambiguously. Existing distinct
  files may still be replaced as outputs; there is no force option that
  bypasses input protection.

The preflight covers positional rollouts, every `--experiment`, conversion
reports, V4 policy reports, native provenance/group sidecars, mapping files,
predictions/tasks and all HTML/Markdown/JSON/rollout outputs. It is applied by
`visualize`, `diagnose`, `audit-advantages`, `convert`, `eval`, both `compare`
modes and their report/rollout writers. Public report, rollout and workbench
export helpers accept explicit `protected_inputs`; `export_workbench_html`
also detects duplicate HTML/JSON targets without callers supplying inputs.
Conversion JSON is now written atomically. Report writers validate and
serialize before writing, and no conflict check happens after a write.

Permanent tests include existing and missing targets, a hard link, case and
separator aliases, a `parent\\..\\name` alias, distinct existing-output
replacement, destination directory rejection, direct public exporters, and
normal non-conflicting writes. The explicit probe rechecks input SHA-256
before/after.

## 4. Default Privacy and Safe Identity

The sanitizer now recognizes:

- Windows drive paths with either `\\` or `/`;
- UNC as well as POSIX absolute paths;
- home-relative, file-URL and general nested paths; and
- spaces and non-ASCII components in directory/filename contexts.

Whole-field labels use a conservative path-to-delimiter rule. Free text uses
a segment-aware matcher so it can redact spaced directory/file names without
swallowing unrelated prose; a final spaced filename extension is supported.
Pattern-based redaction remains best-effort and is not an anonymity proof.

Every exported object key and value passes a final privacy sweep in addition
to field allowlists. The tests inject a unique synthetic marker/path into
prompt ID, group ID, candidate ID, prompt/completion, experiment label, case
label, source name, action/error field, auxiliary component, conversion
status/check, and policy names, actions, errors, scope, warnings, interval,
interpretation and representative samples. With samples both hidden and
explicitly enabled, neither marker nor path appears in backend JSON or HTML
source. Arbitrary metadata and policy `source_path` are absent rather than
passed through. Untrusted text rendering, JSON escaping, hashes, CSP and
zero-request behavior remain verified in Chrome.

When different raw identifiers collapse to one redacted label, a deterministic
`[id N]` suffix is assigned from sorted raw values. Tests verify two private
group IDs, two prompt IDs, eight candidate IDs, two experiment labels and two
case labels remain distinct. Normal public group IDs `alpha`/`beta` survive
unchanged; no original log is rewritten.

## 5. Named-Case Completeness

Named cases are matched using raw values before display redaction. The
selected groups are:

- rejected with a nonzero exit and minimum required capacity if the number of
  distinct requested groups in an experiment exceeds
  `--max-detail-groups`;
- counted by distinct `(step, group)` target, so several labels on one group
  consume one unit;
- rejected as ambiguous if one label matches multiple groups, or matches
  several experiments without an explicit scope;
- either matched exactly or reported as unmatched; and
- all embedded when export succeeds, with no silent labeled-first truncation.

`--case-experiment CASE_LABEL=EXPERIMENT_LABEL` and the Python API
`case_experiments={...}` select one experiment for a reused group ID.
`case_selection` separately reports requested labels, matched labels, distinct
requested groups, embedded distinct groups, truncated groups and the
per-experiment capacity.

The final named-case report requests four labels on two groups with capacity
two. Backend counts are requested labels 4, matched labels 4, distinct
requested groups 2, embedded groups 2 and truncated groups 0. Both groups
retain both labels, and the browser opens **every retained case shortcut**,
checking its exact group, all labels and candidate-row count. Candidate and
sample bounds continue to affect only detail; aggregate statistics still cover
all rows.

## 6. Regression and Historical Numerics

| Check | Result |
|---|---|
| Ruff | Clean |
| Full pytest with final code/version | **396 passed**, one third-party dependency warning |
| New V5.2.1 tests | 23 passed in the dedicated module |
| Explicit V5.2.1 probe on fixed source | **16/16**, exit 0 |
| Explicit V5.2.1 probe on installed 5.2.1 wheel | **16/16**, exit 0 |
| V5.1.1 explicit review on installed 5.2.1 wheel | **7/7**, exit 0 |
| V5.1 real 100-group audit through 5.2.1 wheel | consistent, 100/100 within tolerance, max deviation `3.373308410381526e-08` |
| V5.0 public native conversion + audit through 5.2.1 wheel | consistent, 20/20, max deviation `9.439487858031725e-09` |
| Historical `tool_use` R1 CLI | 64 predictions, mean verifier task reward `0.828125` |
| Historical `text_to_sql` R1 CLI | 72 predictions, mean verifier task reward `0.7361111111111112` |

Logs: `runs/v5_2_1/repro/pytest_after_fixes.txt`,
`runs/v5_2_1/repro/pytest_prepackage.txt`,
`runs/v5_2_1/package_validation/review_source.txt`,
`runs/v5_2_1/package_validation/review_wheel.txt`,
`runs/v5_2_1/package_validation/review_v511_wheel.txt`, and
`runs/v5_2_1/regression/`. Historical V5.1/V5.2 experiment files were not
edited.

## 7. Real Browser Verification

Installed Chrome `159.0.8154.113` was driven headlessly through the existing
audit script in offline network emulation at 1440×1000 desktop and 390×844
narrow emulation. The script now also traverses every retained named-case
shortcut.

| V5.2.1 report from isolated wheel | Checks | Privacy mode | External requests | Resource entries |
|---|---:|---|---:|---:|
| Seven real experiments | **29/29** | explicit sanitized A samples | 0 | 0 |
| Default synthetic | **26/26** | responses hidden | 0 | 0 |
| Malicious text probe | **29/29** | explicit sanitized samples | 0 | 0 |
| Four labels / two named cases | **28/28** | responses hidden | 0 | 0 |

All four reported zero CSP/runtime errors. Startup markers were 10.3–14.5 ms.
Screenshots, per-check details, network evidence and browser JSON are under
`runs/v5_2_1/final_reports/`. The malicious probe's literal XSS text still
renders as text and creates no executable node.

The real report contains seven experiments and the same observed evidence:
A 400 records/100 groups; the other six 80 records/20 groups each. M094 remains
step 22 `gen_b00021_g0001`, four task failures, reward vector
`[0.0, 0.25, 0.25, 0.0]`, two positive scalar advantages. V4 retains 750
matched pairs including 151 correct→wrong and 17 wrong→correct. This is
compatibility evidence, not retraining, new model-quality evidence or an
official BFCL score.

## 8. Isolated Package

- Wheel: `dist/verirl-5.2.1-py3-none-any.whl`
- Size: **375,963 bytes**
- SHA-256:
  `902E212893055B115DED8927598B9F95056EE2C5AFF85DDF3D0507C72F80E270`
- Fresh environment: `runs/v5_2_1/package_validation/venv`
- Under isolated Python the imported package was 5.2.1 from that environment's
  `site-packages`; Torch, pandas and Jinja2 import specs were absent.
- Archive: 58 entries, roots only `verirl` and `verirl-5.2.1.dist-info`.
- Wheel scan found no local project/user absolute path, local-only
  instruction/state directory, or credential prefix. Final new report and
  fixture scans found no synthetic-local-path or credential marker.
- Real, synthetic, malicious and named-case reports were generated by this
  installed wheel and then browser verified.

Distributable V5.2.1 reports:

| File | Bytes | SHA-256 |
|---|---:|---|
| [real workbench](../examples/v5_2_1_real_workbench.html) | 964,379 | `B4F9F3771E601F9C1B65EBEB7D447E1D66BA10EC2915D7AF395A3D42E029AC97` |
| [default synthetic workbench](../examples/v5_2_1_synthetic_workbench.html) | 226,939 | `5D9702177ABE63EC91B50D7BA5951B619BEB86100E75015218E48462EBFE8AFA` |
| [security probe](../examples/v5_2_1_security_probe.html) | 114,588 | `78737E0D5FBF635C5CC953DD22605C60AA04708BB8F841C06426FC6BE6566738` |
| [named cases](../examples/v5_2_1_named_cases.html) | 115,484 | `B0612F57DAA6FA01864A4A641DA816723B6C4D94330309CF15DA3F6E7019278F` |

The V5.2.0 reports and wheel remain historical artifacts. V5.2.1 adds the new
examples above; the old explicit 5.2.0 probe is retained as a control.

## 9. Limits

- Text sanitization remains pattern-based best effort. Ambiguous free-text
  path filename boundaries cannot be solved universally; non-path personal
  data written in arbitrary prose is not guaranteed to be detected. Review
  explicit samples before sharing.
- Path safety is tested on this Windows filesystem, including real hard links.
  Symbolic-link and directory destinations are refused. Filesystem-specific
  identities on other operating systems or remote mounts were not tested.
- Browser evidence is automated Chrome headless, not manual mobile-device,
  other-engine or human usability verification.
- Scalar advantages and reported anomalies retain their V5.1.1 scope: no
  gradient, intent, reward-hacking-proof or training-quality claim.
- V5.2.1 uses CPU only and performs no new training or historical experiment
  rewrite.

## Completion

All three V5.2.1 reliability findings are closed for the measured scope and all
key source, wheel, privacy, browser, historical numeric and regression gates
pass. This acceptance is the gate for beginning V5.3; it does not itself
claim any V5.3 streaming or external-framework result.
