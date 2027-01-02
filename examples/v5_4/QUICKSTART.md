# VeriRL V5.4 synthetic quickstart

Everything in this directory was generated locally from synthetic data. It is
not TRL output, real model behavior, or evidence about a trained model.

Open `math.html`, `tool_calls.html`, or one of the `small_*.html` reports in a
browser. Each HTML file is self-contained and requires no server or network.
Use **Inspect** on a group to see candidates, logged/recomputed advantages,
source filename, and original line numbers.

## Expected reports

| File | Audit | Source integrity | Gate result | Exit when reproduced |
|---|---|---|---|---:|
| `math.html` | consistent | verified | passed | 0 |
| `tool_calls.html` | consistent | verified | passed | 0 |
| `small_clean.html` | consistent | verified | passed | 0 |
| `small_polluted.html` | inconsistent | verified | failed | 10 |
| `small_missing_metadata.html` | consistent | unknown | failed | 12 |

`small_polluted.jsonl` changes one logged advantage to 9.0. Its scalar audit is
`inconsistent` and the numeric gate fails. `small_missing_metadata.jsonl` removes
`run_id`, the configuration fingerprint, shard declarations and `group_size`;
the observed-row arithmetic stays consistent but source completeness is
`unknown` and the strict integrity gate fails. These failed-gate reports were
written before the gate exit code by design.

## Reproduce the exits (PowerShell)

```powershell
verirl stream small_input.clean.jsonl --out small_clean_recheck.html --json small_clean_recheck.json --eps 0.0001 --std-ddof 1 --fail-on inconsistent --strict-integrity
verirl stream small_input.polluted.jsonl --out small_polluted_recheck.html --json small_polluted_recheck.json --eps 0.0001 --std-ddof 1 --fail-on inconsistent
verirl stream small_input.missing_metadata.jsonl --out small_missing_metadata_recheck.html --json small_missing_metadata_recheck.json --eps 0.0001 --std-ddof 1 --strict-integrity
```

The three commands exit 0, 10 and 12 respectively. The default report mode
without gate flags still exits 0 after writing a truthful report, for V5.3
compatibility.

## Bring a different field layout

`custom_input.jsonl` uses non-VerirRL field names. The paired `mapping.yaml`
maps them to the canonical JSONL contract with `verirl convert`:

```powershell
verirl convert custom_input.jsonl --adapter generic --mapping mapping.yaml --out custom_rollouts.jsonl
verirl stream custom_rollouts.jsonl --out custom.html --json custom.json --eps 0.0001 --std-ddof 1 --fail-on inconsistent
```

The generic input carries no source run or shard declarations, so its report
is expected to have a consistent observed-row audit and `unknown` source
integrity. This is a synthetic mapping demo, not real framework verification.
