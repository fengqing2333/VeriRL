# Changelog

All notable changes to `VeriRL` will be documented in this file.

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
