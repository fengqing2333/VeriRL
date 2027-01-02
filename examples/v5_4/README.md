# V5.4 Synthetic Quickstart Examples

This directory is the committed output of:

```powershell
verirl quickstart --out-dir examples/v5_4
```

All rows and reports are **synthetic**. They are not TRL output, real model
behavior or model-quality evidence. The matching inputs and offline reports
can be opened directly:

- [Landing page](index.html)
- [Math sample input](math.jsonl) → [report](math.html) / [JSON](math.json)
- [Tool-call sample input](tool_calls.jsonl) → [report](tool_calls.html) / [JSON](tool_calls.json)
- [Clean small input](small_input.clean.jsonl) → [report](small_clean.html) / [JSON](small_clean.json)
- [Polluted logged advantage](small_input.polluted.jsonl) → [report](small_polluted.html) / [JSON](small_polluted.json), gate exit 10
- [Removed source declarations](small_input.missing_metadata.jsonl) → [report](small_missing_metadata.html) / [JSON](small_missing_metadata.json), strict gate exit 12
- [Unfamiliar field names](custom_input.jsonl) + [mapping](mapping.yaml) demonstrate the generic adapter
- [Expected outcomes and reproduction commands](QUICKSTART.md) and [machine-readable manifest](manifest.json)

For a single-file public demo with explicit sanitized samples and a hostile
text-safety probe, open [the V5.4 static demo](../v5_4_demo.html) directly.
