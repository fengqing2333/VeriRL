# V5.4 Offline Static Demo

Open [the V5.4 synthetic demo](../examples/v5_4_demo.html) by double-clicking
the file. It is one self-contained HTML document with no server, CDN,
telemetry, external font, image or runtime network request.

## What to inspect

1. Use the search box to find `demo-all-wrong`, then choose **Inspect**.
2. Compare the logged and recomputed scalar advantages for candidates `c0`–`c3`.
3. Open **Integrity and evidence** to see the `verified` status, reason codes and
   coverage for input order, group contiguity, run identity, configuration
   fingerprint, shard membership/order/count and declared group sizes.
4. Filter by severity, change page size, and open a candidate card. The source
   file and physical line are shown with each candidate.
5. Narrow the window below 600 px. The document has no horizontal overflow;
   tables scroll inside their container.

The four groups cover an all-wrong auxiliary-variance group, a mixed group,
an all-correct group and an all-wrong equal-auxiliary group. The data are
synthetic. The explicit sanitized samples include the inert literal string
`<img src=x onerror=window.__pwned=1>` to verify that untrusted text is rendered
through text nodes and cannot create executable DOM or set the probe global.

## Public-safety and regeneration

The source is
[the explicitly synthetic demo input](../examples/v5_4_demo_source_synthetic.jsonl).
Regenerate the report with the candidate CLI:

```powershell
verirl stream examples/v5_4_demo_source_synthetic.jsonl `
  --out examples/v5_4_demo.html `
  --json examples/v5_4_demo.json `
  --eps 0.0001 --std-ddof 1 --include-samples `
  --fail-on inconsistent --strict-integrity `
  --title "VeriRL V5.4 synthetic offline demo"
```

The generated data/JSON/HTML were scanned for absolute local paths,
credential prefixes and arbitrary private metadata. Samples are bounded,
pattern-redacted and explicitly labelled sanitized best effort, not an
anonymity guarantee. Only this small synthetic example is published; no
website is deployed.

## Measured browser verification

Local installed Chrome `159.0.8154.113` ran headlessly with offline network
emulation. Evidence is under the ignored local `runs/v5_4/` directory:

- **21/21 checks** passed, including exact backend-model equality, filters,
  group/candidate inspection, integrity-dimension rendering, visible gate
  status, mobile narrow layout, CSP/runtime errors, private-text rendering and
  the harmless malicious marker;
- **0 external requests**, **0 external resource performance entries**, and
  **0 console/CSP errors**;
- desktop overview, inspected group and 390 px mobile screenshots were saved.

This is automated headless evidence, not a claim of manual visual review or a
physical mobile-device test.
