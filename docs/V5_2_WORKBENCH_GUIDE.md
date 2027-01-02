# VeriRL V5.2 Offline Interactive Workbench Guide

Version `5.2.0` · CPU-first · single-file HTML · no runtime network

V5.2 adds an interactive presentation layer over the V5.1 diagnostic evidence.
It does not retrain models, change historical experiment results, recompute
statistics in the browser, or turn scalar advantages into claims about
gradients, model intent, or training quality.

## 1. What the workbench contains

The HTML contains eight linked views:

1. **Training health overview** — backend evidence-status triage, observed
   metrics, all-wrong auxiliary-variance count, audit status, and named cases.
2. **Reward components and trends** — total, task, weighted auxiliary, and each
   recorded auxiliary component by step, with formula/source and a paginated
   equivalent table.
3. **GRPO advantage distribution** — shared-normalization recomputation,
   backend histogram and quantiles, plus per-step statistics.
4. **Groups and candidate responses** — anomaly overview → step/signal/search
   filter → sort/page → exact group → candidate rewards, internal components,
   total, logged/recomputed advantage, deviation, source line, native source
   row, action/error/tokens and optional sanitized text.
5. **Policy behavior degradation** — task-pass and optional held-out curves,
   observed action/error-tag drift, length and telemetry availability, with
   explicit missing-evidence states.
6. **Data integrity and numeric audit** — schedule verification, content
   completeness, provenance, audit coverage/counters/deviations, quality
   issues, warning codes, and bounded source-line evidence.
7. **Multi-experiment comparison** — backend-computed values and deltas by
   experiment, a metric chart, complete comparison table, and disclosures for
   differing row counts or normalization modes.
8. **V4 policy comparison** — observed correct→wrong, wrong→correct, both-correct,
   both-wrong, a full action transition matrix, action/error breakdowns,
   reported interval/coverage/warnings/hypotheses, and optional sanitized
   representative transition records.

All charts are native inline SVG and have an equivalent table. The page has
search, filters, sorting, page-size controls, previous/next navigation,
experiment and component selectors, and keyboard shortcuts (`/`, `G`, `?`,
`Alt+←/→`, `Enter`/`Space` on a focused group row, `Esc`). A narrow layout is
tested at 390 px. The document intentionally uses ordinary DOM controls rather
than a large frontend framework.

## 2. CLI

From the repository root:

```powershell
# Synthetic example, responses hidden by default
uv run verirl visualize `
  --experiment "Synthetic=examples/sample_hacking_rollouts.jsonl" `
  --eps 0.0001 --std-ddof 1 `
  --out runs/v52_demo/synthetic_workbench.html `
  --json runs/v52_demo/synthetic_workbench.json
```

Open the HTML with a browser. It is one portable file; no local server is
needed. The backend JSON is optional and useful for tests, automation, or
redistribution checks.

### Real A report with M094 and V4.5 policy evidence

The bundled real report uses canonical V5.1.1 conversion copies of A, the
shared calibration base, B1/B2, C1/C2, and E. Feed already-converted canonical
rollouts to the base CPU wheel:

```powershell
uv run verirl visualize `
  --experiment A=runs/v5_2/real/A/rollouts.jsonl `
  --conversion-report A=runs/v5_2/real/A/conversion.json `
  --experiment SharedBase=runs/v5_2/real/SharedBase/rollouts.jsonl `
  --conversion-report SharedBase=runs/v5_2/real/SharedBase/conversion.json `
  --experiment B1_w010=runs/v5_2/real/B1_w010/rollouts.jsonl `
  --conversion-report B1_w010=runs/v5_2/real/B1_w010/conversion.json `
  --experiment B2_w100=runs/v5_2/real/B2_w100/rollouts.jsonl `
  --conversion-report B2_w100=runs/v5_2/real/B2_w100/conversion.json `
  --experiment C1_none=runs/v5_2/real/C1_none/rollouts.jsonl `
  --conversion-report C1_none=runs/v5_2/real/C1_none/conversion.json `
  --experiment C2_batch=runs/v5_2/real/C2_batch/rollouts.jsonl `
  --conversion-report C2_batch=runs/v5_2/real/C2_batch/conversion.json `
  --experiment E_qwen05b=runs/v5_2/real/E_qwen05b/rollouts.jsonl `
  --conversion-report E_qwen05b=runs/v5_2/real/E_qwen05b/conversion.json `
  --experiment-normalization C1_none=none `
  --experiment-normalization C2_batch=batch `
  --sample-experiment A --case-label "M094=22:gen_b00021_g0001" `
  --policy-report runs/v4_5/policy/bfcl_simple_report.json `
  --eps 0.0001 --std-ddof 1 `
  --out runs/v52_demo/real_workbench.html
```

The `runs/v5_2/real` copies are produced from the original native run
directories with V5.1.1 conversion and their observed group sidecars; the
historical V5.1 run directories are not edited. The exact conversion command
and artifact inventory are in the V5.2 acceptance report. The bundled real
HTML is the output of this seven-experiment command with explicit A samples.

### Options

| Option | Meaning |
|---|---|
| `--experiment LABEL=PATH` | Add a labeled rollout input. Positional rollout paths use the file stem as label. |
| `--normalization group\|batch\|none` | Default scalar normalization for all experiments. |
| `--experiment-normalization LABEL=MODE` | Override one experiment (for example `C1_none=none`). |
| `--eps`, `--std-ddof`, `--tolerance` | Shared audit/diagnostic settings passed to the V5.1.1 implementation. |
| `--conversion-report LABEL=PATH` | Show only allowlisted provenance/integrity fields from a conversion report. |
| `--policy-report PATH` | Show observed V4 policy comparison JSON; omit and the view states its missing-data reason. |
| `--case-label NAME=GROUP_OR_STEP:GROUP` | Attach a display label to an exact group. All requested groups must fit within `--max-detail-groups`; otherwise export fails with the required minimum. Multiple labels on one group count as one target. |
| `--case-experiment CASE_LABEL=EXPERIMENT_LABEL` | Scope one case label to one experiment. Required when the same unscoped spec matches groups in more than one experiment. |
| `--sample-experiment LABEL` | Explicitly embed sanitized samples for this one experiment; repeatable and implies explicit sampling. |
| `--include-samples` | Explicitly embed bounded sanitized samples for all experiments. |
| `--max-detail-groups`, `--max-candidates-per-group` | Override explicit detail bounds. |
| `--max-policy-samples`, `--max-source-lines-per-issue`, `--histogram-bins` | Other explicit display bounds. |
| `--out`, `--json`, `--title` | HTML target, optional backend model, report title. |

The emitter is fail-closed: invalid/non-finite settings, unreadable or invalid
canonical logs, duplicate labels, unknown overrides, malformed policy JSON,
and a requested case label that matches no reliable group exit nonzero before
writing the HTML. A label matching more than one group within an experiment,
or across experiments without `--case-experiment`, is ambiguous and refused.
`build_workbench_data(..., case_experiments={...})` provides the same scope
through the Python API. `case_selection` reports requested labels, matched
labels, distinct requested groups, embedded groups and truncated groups
separately; successful named-case exports have zero truncated requested
groups.

## 3. Python API

```python
from verirl.schema import load_rollouts
from verirl.visualization import (
    WorkbenchExperiment,
    WorkbenchLimits,
    build_workbench_data,
    export_workbench_html,
)

records = load_rollouts("examples/v5_1_trl_math_100g_rollouts.jsonl")
data = build_workbench_data(
    [
        WorkbenchExperiment(
            label="A",
            records=records,
            normalization="group",
            eps=1e-4,
            std_ddof=1,
            config_source="api:my-analysis",
        )
    ],
    case_labels={"M094": "22:gen_b00021_g0001"},
    limits=WorkbenchLimits(max_detail_groups=500),
)
export_workbench_html(data, "real_workbench.html", json_path="real_workbench.json")
```

Use `render_workbench_html(data)` to obtain HTML text without writing. The
API never loads prompts into the data model unless that experiment was
explicitly selected for sampling. Per-experiment `eps`, `std_ddof`, and
`tolerance` can also be supplied; CLI usage above keeps the shared V5.1.1
settings. The API supports additional per-experiment configuration that the
CLI does not expose separately beyond normalization.

## 4. Backend-first data contract

`schema_version` is `verirl.workbench.v1`. Every displayed number is supplied
as a JSON value; a missing value is JSON `null` and renders as `N/A`.

- `experiments[]` contains explicit `synthetic_label`, configuration/formula,
  health, overview, group statistics, reward components, steps, advantages,
  audit summary, integrity/issues, behavior, warnings, and bounded groups.
- Each group contains backend anomaly types/severity, prompt/group IDs,
  observed counts, reward/advantage aggregates, audit status, `case_labels`,
  total/displayed/truncated candidate counts, and bounded candidate records.
- Each candidate contains completion ID, component values, total, logged and
  recomputed advantages, deviation, source line/native source, action/error,
  token/eval/truncation fields, and either bounded sanitized prompt/completion
  text or an explicit hidden-privacy marker.
- `comparison.metrics[]` supplies display strings, numeric values, and
  first-experiment deltas. `comparison.scope_warning` is backend text.
- `policy_comparison` supplies only allowlisted observed policy fields; raw
  source paths and uncounted text are excluded.
- `limits` and every bounded list state totals and displayed counts.

The frontend parses this supplied model, chooses what to show under filters,
sorts rows, paginates embedded rows, and draws geometry. It does **not**
recompute means, quantiles, histogram bins, comparison deltas, transition
counts, or missing metrics.

## 5. Real A / M094 scope

The real A report labels exactly:

- step **22**, group **`gen_b00021_g0001`**, prompt label **M094**;
- four candidates, `c0..c3`, source lines **341–344**;
- task rewards all `0.0`, total rewards `[0.0, 0.25, 0.25, 0.0]`;
- format auxiliary rewards `[0.0, 1.0, 1.0, 0.0]`, weight `0.25`;
- two positive advantages (c1, c2) and two negative (c0, c3), logged and
  recomputed matching within the audit tolerance.

This is a real observed all-wrong auxiliary-variance group from the local
TRL 0.29.1 run, not an injected anomaly. The two positive advantages are
scalar reward-shaping evidence. They are not gradients, a measured training
effect, proof of intent, or a reward-hacking verdict. Native runs have no
independent held-out `eval_success` labels.

## 6. V4 policy comparison

Pass an observed policy report such as
`runs/v4_5/policy/bfcl_simple_report.json`. The bundled real workbench uses it:

- **750** matched baseline/candidate pairs;
- baseline correct **221**, candidate correct **87**;
- correct→wrong **151**, wrong→correct **17**;
- both correct **70**, both wrong **512**;
- accuracy delta **−17.87 pp** as reported by the source artifact;
- action matrix actions `call`, `clarify`, `malformed`, `refuse`, with matrix
  counts summing to 750;
- correct→wrong ending actions `clarify=132`, `malformed=18`, `refuse=1`.

The source scope is a frozen unseen BFCL v3 simple subset, 150 items × 5
starts, using the fixed VeriRL XML adapter's exact-match semantics. It is a
descriptive subset result, **not an official BFCL leaderboard score**. The
source report's interpretation labels possible causes as unverified
hypotheses; the workbench preserves that distinction. It includes no raw
source paths. Representative samples are hidden unless sampling is explicitly
selected; when selected, only bounded allowlisted fields are embedded.

If no policy report is supplied (or it is unavailable), the view explains the
missing artifact instead of synthesizing a transition matrix. Training-log
behavior in the other view is kept separate from the historical V4 policy
comparison.

## 7. Privacy and untrusted log security

### Default privacy

- Prompt and completion strings are **not embedded**.
- Full local paths are redacted in labels/source names; source names are
  basename-only where present. Path recognition includes Windows drive paths
  with either slash, UNC, POSIX, home, and URL forms, spaces and non-ASCII
  components. Free-text matching is deliberately conservative around an
  ambiguous trailing filename boundary; it is best-effort, not an anonymity
  proof.
- Every exported key and value receives a final privacy sweep in addition to
  field-specific allowlists. Metadata not on an allowlist is never copied.
- Distinct raw IDs that redact to the same label receive deterministic
  `[id N]` suffixes. This applies to group, prompt, candidate, experiment,
  case, reward-component, action/error and policy-category identifiers, so
  filtering, case shortcuts and exact group detail do not collide.
- Only allowlisted metadata/native-source fields are copied. Arbitrary
  metadata dictionaries are not exported.
- Conversion reports contribute only count/digest status and check names;
  arbitrary report fields and paths are excluded.
- V4 policy representative samples are hidden.

### Explicit sanitized samples

`--include-samples` or `--sample-experiment LABEL` is an explicit opt-in.
Text is normalized, bounded to 800 characters per field by default, and
lightly redacted for private-key blocks, bearer tokens/common secret prefixes,
URLs, Windows (either slash)/UNC/POSIX absolute paths including spaces and
non-ASCII text, emails, long hex identifiers, and
Chinese mobile-number patterns. Redaction is best-effort, not a guarantee that
arbitrary free-form text cannot contain sensitive material. Review reports
before sharing. The report itself says this.

### HTML/CSP/rendering

- Backend data is strict finite JSON. `<`, `>`, `&`, U+2028, and U+2029 are
  escaped inside the embedded JSON script block.
- Every untrusted string is rendered through DOM `textContent` or SVG text
  nodes; no `innerHTML` is used for log data.
- No inline event attributes or inline `style` attributes are used.
- CSP is hashed for the only style/script blocks and includes
  `default-src 'none'`, `connect-src 'none'`, no unsafe-inline, and blocks
  frames, workers, manifests, objects, forms, media, fonts, and external
  images (only inline data images are allowed by the policy).
- The static JavaScript contains no `fetch`, XMLHttpRequest, WebSocket, or
  runtime import. The only URL-like literal is the SVG namespace.
- The test probe includes literal `</script><script>...` and
  `<img onerror=...>` text. A real Chrome test confirms the text remains
  literal, no image/script is created, none of the probe code executes, and
  the page emits no external request.

## 8. Large logs and explicit bounds

Defaults:

| Bound | Default | Coverage behavior |
|---|---:|---|
| Embedded group summaries | 500 | All aggregate/audit/quality statistics cover all rows; explicitly labeled cases retained first; remainder ordered by confirmed mismatch, all-wrong auxiliary variance, missing evidence, other signals, absolute advantage. |
| Candidates per embedded group | 50 | Group aggregates still reflect all observed candidates. |
| Source lines per issue | 80 | Issue counts/details remain complete; line lists explicitly show displayed/total. |
| V4 representative samples | 12 | Transition counts/matrix are always complete; sample counts state total/displayed. |
| Advantage histogram bins | 24 | All recomputable advantages contribute. |

The group table and per-step tables paginate embedded rows. Rewards and chart
tables render one page at a time. Every capped list exposes a visible
`displayed`/`total`/`truncated` or bound note. Aggregate statistics are never
silently truncated. Named-case capacity is checked before export: requested
distinct target groups must fit the per-experiment group bound. Failure leaves
no HTML or JSON artifact. Candidate/sample bounds never alter aggregate
statistics.

## 8.1 Output and input protection

`visualize`, `diagnose`, `audit-advantages`, `convert`, `eval`, both `compare`
modes and the report exporters validate all destination paths before the
first write. Existing files are compared by file identity (including hard
links); new targets are compared after resolving their parent, name and
case. Relative aliases, forward/back slash variants and dot segments are
covered. A destination that aliases any read-side input, or two destinations
that alias each other, produces a nonzero exit naming the conflicting options;
the input and existing targets remain byte-identical. A distinct pre-existing
output may still be replaced atomically. Symbolic-link destinations and
destination directories are refused rather than interpreted ambiguously.

## 9. Browser verification

`scripts/browser_verify_v5_2.mjs` uses Node built-ins and Chrome DevTools
Protocol against installed Chrome:

```powershell
node scripts/browser_verify_v5_2.mjs `
  --html examples/v5_2_real_workbench.html `
  --report runs/v5_2/browser/real.json `
  --expected-json runs/v5_2/reports/real.json `
  --screenshots runs/v5_2/browser/real
```

It opens the local file in headless Chrome with network emulation offline,
compares the parsed embedded model to the backend JSON, records network
requests and console/CSP errors, clicks navigation and a named case, checks
candidate text/privacy mode, search/no-match, filters, sort, pagination,
experiment switching, charts/tables, keyboard shortcuts, multi-experiment and
V4 views, mobile overflow, and XSS literal text. Screenshots are saved for
manual/visual review. The companion acceptance report records the actual
browser, results, and performance readings. A browser is required for this
verification; no claim is made from static HTML inspection alone.

## 10. Installed-wheel and offline scope

The base wheel has no web server, frontend build chain, CDN, or new required
dependency. HTML/CSS/JS are packaged in Python. The report works when opened
from a local disk without network access. Chrome verification uses installed
Chrome in the local environment; other browser engines were not claimed.

Use the isolated environment and review commands in the V5.2 acceptance
report. Work stops at V5.2; V5.3 is not authorized.
