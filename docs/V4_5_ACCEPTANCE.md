# VeriRL V4.5 Acceptance Report

Release `4.5.0` · 2027-01-01 · Branch `feat/v4.5` · Baseline `feat/v4` @ `e28a81b`

## Verdict

**Accepted for the V4.5 scope**, subject to the stated limits. All four incremental
milestones are implemented, tested, documented, and deliverable as one wheel. This
is a single-model implementation and self-review with programmatic recomputation;
it is **not** an independent-model or human review. V5.0 was not part of this
acceptance and starts only after this record.

The package version is `4.5.0` for the combined delivery; the four milestone
commits below are development stages, not four package releases.

| Milestone | Commit | Delivered scope |
|---|---|---|
| V4.5.0 | `720857d` | Fail-safe ingestion, provenance, availability diagnostics, explicit total-only rewards |
| V4.5.1 | `a780147` | Capability-aware plugins, clean registration, unified CLI/API evaluation, V4 four-cell aggregation |
| V4.5.2 | `c78f902` | Explicitly aligned paired policy degradation comparison and real regression evidence |
| V4.5.3 | `9312181` | Telemetry trends, optional gradient diagnostics, examples, independent audit, guide, and final delivery |
| Acceptance record | This document | Final verification record; no further V4.5 behavior changes |

## Acceptance Evidence

| Requirement | Observed result | Status |
|---|---|---|
| Unknown reward components cannot silently become zero task reward | Explicit mapping is required for ambiguous components; missing explicit keys fail with available-key hints; total-only input uses `task_reward=null` | Pass |
| Unsupported diagnostic claims are withheld | Group reductions are unavailable for missing task labels, duplicate/mixed/incomplete/inferred groups, and truncation; missing eval labels suppress reward/success divergence and hacking claims | Pass |
| Plugins declare and enforce capabilities | All four built-ins pass clean-subprocess tests; unsupported recipe/strict combinations are rejected instead of silently coerced | Pass |
| One evaluation path | CLI and API share `evaluate_predictions`; V4 reports item strict correctness separately from four-cell scenario aggregation via plugin-owned aggregation | Pass |
| Real V4 dev reproduction | `339/360 = 94.17%` strict-correct; scenario sum `40/60 = 66.67%`; family-weighted score `66.67%` | Pass |
| Policy comparison is key-aligned and auditable | Explicit mappings, duplicate/missing-key rejection, opt-in partial coverage, version/reference checks, action transitions, grouped degradation, cluster intervals, and source-addressable samples | Pass |
| Real BFCL simple paired degradation | `221/750 → 87/750`, delta `−17.87 pp`; 17 gains and 151 losses (clarify 132, malformed 18, refuse 1) | Pass |
| Real synthetic missing-argument paired degradation | `531/600 → 468/600`; 14 gains and 77 losses: 67 premature calls with the correct target function name and 10 refusals; timing was wrong in all 77 losses | Pass, synthetic only |
| Training telemetry separates missing from zero | Observed KL/entropy/clip per-step means, counts, and endpoint trends; missing stays `null`/`N/A` and observed zero is retained | Pass |
| Gradient diagnostic is optional and torch-free | `diagnose_gradients()` accepts explicit vectors, reports L2 norms, defined/undefined pairwise cosines, and zero-norm boundaries; missing components remain unavailable; subprocess check confirms no torch import | Pass |
| Reproducible examples and field/metric documentation | Two redistributable synthetic workflows plus `docs/V4_5_GUIDE.md`, README, and CHANGELOG; packaged examples execute from the installed wheel | Pass |
| Source quality | Ruff passes; full CPU regression **270 passed**, with one third-party PEFT/Transformers warning | Pass |
| Final artifact hygiene | Offline wheel build and isolated CPU install; only `verirl`, `numpy`, and `pyyaml` installed; no torch resolvable; package scan found no private paths, private run directories, or token patterns | Pass |

### Real-policy evidence

The checked-in reproduction script `scripts/run_v45_policy_evidence.py` reads the
frozen V4 artifacts and reproduces both comparisons. The real BFCL subset uses the
fixed `bfcl_v3_transfer_adapter_v1.1` XML adapter. It is a descriptive subset
result, not an official BFCL leaderboard score and not a new training result.

`scripts/audit_v45_independent.py` recomputes the comparison inputs with only the
Python standard library, without importing `verirl` or `torch`. It independently
recounts the 750 BFCL pairs and 600 synthetic pairs, all transition counts, and
the reported loss categories. Both audits passed. This is independent numerical
recomputation within the same single-model review, not a second-model opinion.

The primary dev reproduction used
`runs/v4/v4_2/dev_sft_3ep_clean/B2_hard_3ep_s17/eval_dev_preds.jsonl` against
`runs/v4/data_frozen/dev.jsonl`. The similarly named
`dev_sft/B1_easy_neg_sft_seed17` artifact is a different model and scores
`205/360`; it was not used for the `339/360` claim.

### Historical compatibility and independent recomputation

- The existing stdlib V4 auditor rechecked all 16 formal V4 runs in the local
  research artifact directory: `exact_agreement=true`,
  `max_rate_diff=2.22e-16`, no integrity errors, no metric mismatches, no
  item-level discrepancies, and `torch_imported=false`. This reused frozen
  predictions and rollouts; it did not retrain a model or modify V4.
- The separate external-prediction review recomputed all 4,624 matched V4
  items and reproduced the BFCL and synthetic policy transitions.
- Legacy `tool_use` demo: 53/64 correct (`82.8125%`); legacy `text_to_sql`
  demo: 53/72 correct (`73.6111%`). Both CLI runs exited successfully.
- A historical V2 rollout log (96 records, 12 steps) produced observed KL and
  entropy telemetry. Its absent clip field remained `None`, while observed KL
  zeros remained numeric zeros. This is evidence about log diagnostics, not a
  new training run or a measured gradient attribution.

## Packaging and CPU-only Delivery

Final artifact: `dist/verirl-4.5.0-py3-none-any.whl`

- SHA-256: `1A372BA11BAD2BA13EDDAF98446C5BEFEC77BED4E757C70DF609DC1D1B8A8BAC`
- Size: 296,329 bytes; 48 archive entries.
- Archive roots: `verirl/` and `verirl-4.5.0.dist-info/`.
- Metadata: Python `>=3.11,<3.12`; base dependencies `numpy>=1.26` and
  `pyyaml>=6.0`; training dependencies remain an optional extra.
- A fresh project-local Python 3.11 environment installed the wheel offline with
  only `verirl==4.5.0`, `numpy==2.4.6`, and `pyyaml==6.0.5`. An isolated
  `python -I` check imported `verirl` from that environment's `site-packages`
  and found no `torch` module spec.
- Privacy scan covered every archive entry. It found no local absolute paths,
  `AGENTS.md`, `.local/`, private run inputs, or token-like strings.

The wheel is a local build output and is intentionally ignored by Git rather
than committed. The final wheel was built from the tested source state; after
the source regression and build, only documentation and this acceptance record
were added.

Measured with `python -I` from copied examples **after installation**, in that
isolated environment on Windows CPU. Times are wall-clock automated checks, not
human usability trials; installation is excluded.

| Workflow | Commands | Wall time | Verified outcome |
|---|---:|---:|---|
| Convert synthetic TRL batch → diagnose | 2 | 1.62 s | 8 records from 4 source rows; 4 steps; group metrics available; one all-wrong auxiliary-variance group; KL 4 observed steps, entropy 3, clip 2 |
| Evaluate V4 baseline → paired policy comparison | 2 | 0.51 s | 18/18 strict-correct; 3 fully passed scenarios; policy baseline 18 → candidate 16; 2 losses, 0 gains; `−11.11 pp` |

Both workflows are far below ten minutes on the review machine. Timing excludes
process start outside the timed commands and installation, and does not imply
performance on other hardware.

## Limits and Unresolved Conditions

- No new GPU training, model download, remote execution, or external-service
  validation was performed. Real evidence consists of frozen local artifacts
  re-evaluated by the new code; synthetic examples are explicitly labeled and
  are not external validation.
- Telemetry trends describe logged per-record or per-step means. They do not
  prove the trainer's actual KL regularizer, clipping frequency, gradient, or
  optimizer contribution when those quantities were not logged by the producer.
- The gradient helper diagnoses caller-supplied vectors only. It has small
  numerical tests and no autograd, model, or GPU dependency; it does not replace
  a framework-level gradient audit.
- V4.5's acceptance does not establish real TRL callback behavior, real native
  GRPO log compatibility, or a `verl` integration. Those are V5.0 questions and
  require producer-specific fixtures and provenance.
- The policy intervals are descriptive for the available starts and scenarios.
  Single-start evidence is not presented as cross-seed stability.

## Proceeding

V4.5 is accepted. The next version is V5.0 only: verify producer contracts,
obtain real traceable native training logs where available, implement explicit
mappings and group recomputation, and state unsupported integrations rather than
inferring them from similar field names.
