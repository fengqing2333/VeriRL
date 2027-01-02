# VeriRL V5.2 Acceptance Report

Version `5.2.0` · 2027-01-02 · Branch `feat/v5.2`

## 1. Verdict

**Accepted for the V5.2 measured scope.** VeriRL now emits a single-file,
offline, interactive diagnostic workbench from canonical rollout logs, keeps
existing JSON/Markdown workflows, adds explicit privacy/security boundaries,
supports backend-computed multi-experiment and observed V4 policy comparison,
and was opened and exercised in a real Chrome browser for real, synthetic,
malicious-text, and large-log reports.

V5.1.1 was completed and accepted before this branch started:

- implementation `c77d6f1` (native integrity, shared normalization, combined
  anomaly priority);
- acceptance record `6ddf0e1`;
- accepted V5.1.1 wheel SHA-256
  `A91BC035BCC87D50253FA07B2F492C4E8C88F9E6AB2FB2687156488B283AC462`.

V5.2 base is `feat/v5.1.1 @ 6ddf0e1`. V5.2 implementation commit is
`2a61311 feat(v5.2): add offline interactive diagnostic workbench`; the local
commit adding this acceptance record is subsequent. No push, publication,
main merge, historical experiment edit, new training, or V5.3 work occurred.

This is a single-model implementation/self-review with independent arithmetic
checks and automated real-browser verification. It is not a second-model
review, human usability trial, external security audit, or official benchmark
submission.

## 2. What Was Delivered

### Backend-first workbench model

`src/verirl/visualization/` contains:

- `data.py` — load-independent model builder, shared diagnostic/audit use,
  backend health decisions, reward components, advantage histogram/quantiles,
  anomaly classification, explicit bounds, comparisons, and V4 allowlisting;
- `html.py` — one-document HTML renderer, strict finite JSON embedding,
  HTML-character escaping, CSP script/style hashing, atomic output;
- `assets.py` — self-contained CSS and JavaScript, no dependencies/CDN;
- `sanitize.py` — bounded display strings and best-effort pattern redaction.

The frontend only renders, searches, filters, sorts, paginates, and draws
geometry from supplied results. It does not compute means, quantiles,
histogram bins, comparison deltas, transition counts, or inferred missing
metrics. Missing values remain JSON null and render as `N/A`.

### Interactive views

Eight linked views deliver the requested scope:

1. training-health overview and named cases;
2. reward components and trends;
3. shared-normalization GRPO advantage distribution;
4. group anomaly locator with step/signal/search filters, sorting, paging and
   exact candidate inspection;
5. policy behavior degradation (training observations, held-out availability,
   action/error drift and telemetry);
6. provenance, data quality and logged-advantage numeric audit;
7. multi-experiment comparison with backend values/deltas and scope warnings;
8. observed V4 policy transitions, breakdowns, hypotheses and optional samples.

Native inline SVG charts have equivalent tables. The interface includes
responsive layout, keyboard shortcuts, focus states, pagination, explicit
empty states, experiment/component/metric selectors, and displayed/total notes
for every bound.

### CLI and Python API

- CLI: `verirl visualize ...`, with explicit experiment labels, per-experiment
  normalization, conversion provenance, V4 policy report, named case labels,
  explicit sanitized sampling, and detail limits.
- Python API: `WorkbenchExperiment`, `WorkbenchLimits`,
  `build_workbench_data`, `render_workbench_html`, and
  `export_workbench_html`.
- Existing diagnostic/audit Markdown and JSON APIs remain available.

## 3. Real Evidence and M094

The final seven-experiment report was generated from **new canonical copies**
of the original real TRL runs (historical V5.1 directories unchanged), with
their provenance manifests and observed group sidecars. It contains:

| Label | Rows | Normalization | Observed review status |
|---|---:|---|---|
| A | 400 | group | signals need review (3 all-wrong auxiliary-variance groups) |
| SharedBase | 80 | group | observed checks consistent |
| B1_w010 | 80 | group | observed checks consistent |
| B2_w100 | 80 | group | observed checks consistent |
| C1_none | 80 | none | observed checks consistent |
| C2_batch | 80 | batch | observed checks consistent |
| E_qwen05b | 80 | group | signals need review |

All seven were audit-consistent under their recorded formula/config source;
the report exposes differing row counts and normalizations rather than hiding
them. Source content/schedule verification is shown per conversion report.

### Exact A / M094 case

- prompt label **M094**, step **22**, group **`gen_b00021_g0001`**;
- four candidates, completion IDs `c0..c3`, source lines **341–344**;
- all task rewards `0.0`, total rewards `[0.0, 0.25, 0.25, 0.0]`;
- record auxiliary format rewards `[0.0, 1.0, 1.0, 0.0]`, weight `0.25`;
- logged and recomputed advantages: c0/c3 negative, c1/c2 positive
  (`±0.8654258...` in the report), within the configured tolerance;
- two **positive advantage values for wrong answers**.

This is a real observed all-wrong auxiliary-variance group, not an injected
case. It is labeled a scalar reward-shaping signal. It is not a gradient,
token loss, clipping measurement, training-quality claim, or proof of model
intent/reward hacking. The real run has no independent `eval_success` labels.

## 4. Observed V4 Policy Evidence

The real report loads the observed V4.5 policy JSON:

- **750** matched pairs;
- baseline correct **221**, candidate correct **87**;
- correct→wrong **151**, wrong→correct **17**;
- both correct **70**, both wrong **512**;
- reported accuracy delta **−17.87 pp**;
- action matrix actions `call`, `clarify`, `malformed`, `refuse`; all matrix
  counts sum to 750;
- correct→wrong actions: `clarify=132`, `malformed=18`, `refuse=1`;
- source scope: frozen unseen BFCL v3 simple subset, 150 items × 5 starts,
  fixed XML adapter exact-match; **not an official BFCL leaderboard score**.

The workbench preserves the source's observed/hypothesis/unverified
distinction, warnings, coverage and reported interval. It excludes source
paths from its data model. Samples are hidden unless explicit sampling is
selected. With no policy report the view states a missing-data reason.

## 5. Real Browser Verification

Environment: installed Google Chrome `159.0.8154.113`, headless mode, Node
built-ins/Chrome DevTools Protocol, 1440×1000 desktop and 390×844 narrow
emulation. Chrome page network emulation was **offline** during navigation
and all interactions. `scripts/browser_verify_v5_2.mjs` opened the local HTML,
recorded runtime/CSP/network events, compared parsed model JSON with backend
JSON, exercised controls, and saved three screenshots per report.

| Final report | Chrome checks | Privacy mode | Startup | External requests | Resource entries |
|---|---:|---|---:|---:|---:|
| Real seven-experiment | 28/28 | sanitized explicit A samples | 14.3 ms | 0 | 0 |
| Synthetic default | 26/26 | responses hidden | 11.4 ms | 0 | 0 |
| Synthetic malicious-text probe | 28/28 | sanitized explicit samples | 10.2 ms | 0 | 0 |
| 10k synthetic benchmark | 26/26 | responses hidden | 17.5 ms | 0 | 0 |
| 100k synthetic benchmark | 26/26 | responses hidden | 41.3 ms | 0 | 0 |

The 100k page's Chrome navigation timing was **182.5 ms DOMContentLoaded**,
**185.6 ms load event end**; 10k was 77.9 ms/78.4 ms. The workbench's own
parse/build/render marker was 41.3 ms for 100k. These are local headless
Chrome measurements for the recorded documents/hardware, not universal
browser guarantees.

Interaction checks included:

- real navigation-button clicks; all required views rendered;
- case shortcut/M094 opened the exact group and 4 candidate cards;
- explicit A prompt/completion excerpts rendered in sanitized mode;
- default synthetic report rendered privacy notices instead of text;
- search empty state, matching group, step/signal filters, sort and paging;
- `/`, `G`, `?`, `Esc`, and focusable group rows/Enter/Space behavior;
- experiment selector switched the active backend model in the seven-run
  report; comparison view rendered all metric rows and chart;
- V4 matrix/transition view rendered the observed 750-pair data;
- reward/advantage/behavior charts and equivalent tables existed and updated;
- 390 px layout had no horizontal document overflow;
- no runtime exception, console error, CSP violation, external page request,
  external script/link/image/iframe, or HTTP performance resource entry.

### Escaping/security probe

A deliberately synthetic probe contains literal
`</script><script>window.__pwned=1</script>` and
`<img src=x onerror="...">`, plus synthetic token/path/email/URL patterns.
The explicit-sample report:

- rendered the malicious strings as literal candidate text;
- created no injected image/script and did not define `window.__pwned`;
- embedded JSON with `<`, `>`, `&`, U+2028/U+2029 escaped;
- used only two allowed inline scripts (data + app), no script `src`, and
  CSP SHA-256 hashes for the only style/script blocks;
- CSP includes `default-src 'none'`, `connect-src 'none'`, and no
  `unsafe-inline`;
- reported zero external requests/resource entries.

Final screenshots are retained under the local V5.2 acceptance evidence
directories. This is automated layout/security verification, not a human
visual-design or usability study.

## 6. Privacy Review

- Default reports contain no prompt/completion values, no absolute source
  paths, no arbitrary metadata, and no V4 sample records.
- Explicit samples are normalized, bounded to 800 characters, and redacted
  for private-key blocks, common token prefixes/bearers, URLs, Windows/UNC/
  POSIX paths, emails, long hex strings, and Chinese mobile numbers.
- Sanitization is explicitly described as best-effort redaction, not a
  guarantee about arbitrary free-form text.
- The real report contains explicit sanitized A samples (required to inspect
  real candidate responses); synthetic default keeps responses hidden.
- The malicious probe's final HTML contains no raw synthetic host path or
  secret-shaped token; it still contains the intended literal XSS text, which
  is safe under JSON escaping, textContent rendering, and CSP.
- Final wheel/report scans found no local absolute project/user path,
  local-only instruction/state directory inclusion, credential-prefix pattern,
  or extra wheel root. The wheel contains only `verirl` and its
  `5.2.0.dist-info`.

## 7. Large-Log Performance

`scripts/benchmark_v5_2.py` generated explicitly synthetic V5.1-format logs
and generated reports through the installed isolated 5.2.0 wheel on the local
AMD64 Windows environment (Python 3.11.18, 20 logical CPUs). Each input run is
a single process.

| Metric | 10k rows | 100k rows |
|---|---:|---:|
| Synthetic input size | 7.35 MB | 74.13 MB |
| Steps / all groups | 625 / 2,500 | 6,250 / 25,000 |
| Load seconds | 0.852 | 12.272 |
| Workbench build seconds | 4.981 | 74.961 |
| Serialize + write seconds | 0.942 | 4.527 |
| **Total generation seconds** | **6.776** | **91.759** |
| **Final HTML size** | **2,452,415 bytes** | **11,308,340 bytes** |
| Backend JSON size | 4,148,024 bytes | 19,821,449 bytes |
| **Peak process working set** | **167.25 MiB** | **1,115.65 MiB (1.09 GiB)** |
| Tracemalloc peak | 56.25 MiB | 447.04 MiB |
| Embedded groups | 500 / 2,500 | 500 / 25,000 |
| Embedded candidate rows | 2,000 | 2,000 |
| Audit verdict | consistent | consistent |
| Chrome startup marker | 17.5 ms | 41.3 ms |
| Chrome DOMContentLoaded / load | 77.9 / 78.4 ms | 182.5 / 185.6 ms |
| Browser checks | 26/26 | 26/26 |

All aggregate statistics, audit counters and comparison calculations cover
all rows. Detail lists are explicitly bounded; totals/displayed counts are
shown. The final HTML SHA-256 values were stable across repeated final
generation at that size shape and source; this is not a cross-machine
performance claim.

## 8. Regression and Compatibility

| Check | Result |
|---|---|
| Ruff | Clean |
| Full pytest | **373 passed**, 1 non-project dependency warning |
| Final full log | `runs/v5_2/repro/pytest_final_20270102_113446.log` |
| V5.2 workbench/real/benchmark tests | 11 passed in targeted suite |
| V5.1.1 explicit review script against installed 5.2.0 wheel | **7/7 passed** |
| Historical `tool_use` R1 CLI | 64 predictions, mean verifier task reward `0.828125` |
| Historical `text_to_sql` R1 CLI | 72 predictions, mean verifier task reward `0.7361111111111112` |
| V5.0 raw TRL parquet compatibility | Converted with matching manifest; audit 20/20 consistent, max deviation `9.439487858031725e-09`, schedule/content true |
| Final reports from isolated wheel | Real, synthetic-default and security probe generated with installed wheel, then browser verified |
| Existing V5.0/V5.1 public samples | Unchanged historical experiment files; V5.2 adds new workbench examples and isolated conversions |

Public V5.2 tests use only minimal synthetic records and require no optional
web/ML dependency. Real artifact tests skip if local `runs/v5_1` evidence is
absent. The browser script is stored as an auditable independent check and is
not part of the base Python wheel's runtime.

## 9. Package and Deliverables

- **Wheel**: `dist/verirl-5.2.0-py3-none-any.whl`
- **Size**: 369,309 bytes
- **SHA-256**:
  `4B832379A68452DF6B106B62D34D19C4D8C0B5521AE2285F8FDC23C3330FF5D3`
- Fresh isolated environment:
  `runs/v5_2/package_validation/venv`
- Installed import:
  `5.2.0` from that environment's `site-packages`
- Base dependency audit: Torch, pandas, and even Jinja2 are absent; the
  workbench and core CPU paths passed there.
- Final explicit review log:
  `runs/v5_2/package_validation/review_wheel_v52.txt`

Final distributable HTML:

| File | Bytes | SHA-256 |
|---|---:|---|
| `examples/v5_2_real_workbench.html` | 964,190 | `ADFC5F3D6735C0FC84DAADEC96D68969C25DF637F9015A7495904D886BD44F5C` |
| `examples/v5_2_synthetic_workbench.html` | 226,750 | `D68CBCC07DD3B81CFD38862AB88E3DE87B8CB9925C9FD2856C6DDE6E79EE9822` |
| `examples/v5_2_security_probe.html` | 114,399 | `4EE5A3E660CC61FF1CAD4C01D935CEDFD7AE7CD62FE49A115C18C62E96DF50C5` |

The real report includes explicit sanitized A samples; the default synthetic
report hides responses; the security probe is explicitly synthetic and
intentionally contains malicious literal text. The synthetic probe JSONL is
included so the security check is reproducible.

## 10. Limits and Unverified Scope

- No human usability trial, visual designer review, second online model
  review, or external penetration/security audit was performed. Browser
  verification used installed headless Chrome with automated DOM/CSP/network
  assertions and saved screenshots; other browser engines and manual mobile
  devices are unverified.
- Sanitization is pattern-based and best-effort; documents containing
  explicit samples still require review before external sharing. CSP hashes
  and modal `<dialog>` require a modern browser.
- V4 policy evidence is one observed frozen BFCL simple adapter subset
  report; the workbench does not rerun policy inference or claim official
  benchmark status, causal explanations, or cross-population generalization.
- Scalar advantages and auxiliary reward variance are not gradients, measured
  training-quality changes, verifier hacking proof, or model intent.
- Performance numbers are for the local CPU/Windows/Python/headless-Chrome
  environment and the recorded synthetic size/shape, not arbitrary logs or
  other hardware. Detail bounds intentionally limit embedded rows; aggregate
  statistics remain complete and displayed totals are explicit.
- No new GPU training or historical experiment rewrite was performed for
  V5.2. Historical V5.1 directories remain untouched; fresh canonical copies
  under ignored `runs/v5_2/` were used for final report generation.
- V5.3 was not started.

## Completion

V5.2's requested interactive offline workbench, real/ synthetic reports,
offline browser interaction, security/privacy checks, large-log measurements,
tests, wheel, examples, and acceptance record are complete to the measured
scope. Work stops at V5.2.
