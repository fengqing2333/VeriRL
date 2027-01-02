# VeriRL V5.4 Compatibility Table

This table describes what the local `5.4.0` candidate actually verifies. It
separates real logged evidence, documented contracts, synthetic tests and
unverified scope.

| Input or producer | Supported path | Verified scope | Known boundary |
|---|---|---|---|
| Canonical VeriRL JSONL, one file | `verirl stream` / `stream_rollouts` | Schema, ordered contiguous groups, group/none normalization, scalar audit, bounded offline report | Must already satisfy canonical source ordering; no auto-sort or merge |
| Explicit ordered JSONL shards | `verirl stream shard0 shard1 ...` | Cross-shard groups, declared shard index/count/order, run id/fingerprint, `--expected-shards`, exact declared group size | Undeclared/partial evidence is `unknown`; conflicting declarations refuse; no directory discovery |
| `normalization=batch` | Stream or full backend with verified native batch metadata | Complete verified batch wait, batch standard deviation, non-contiguous/reappearing batch refusal | Requires producer-verified batch boundaries; general arbitrary logs are not recognized |
| TRL `0.29.1` `GRPOTrainer(log_completions=True)` | `convert --adapter trl-native`, then diagnose/audit/stream | Real Qwen2.5-1.5B group/none/batch configurations and SmolLM2-360M group run; trainer scalar advantages recomputed | Only inspected schedule/config; native parquet needs optional `native` extra; no other TRL version claim |
| TRL native parquet files | `verirl[native]` (`pandas==3.1.2`, `pyarrow==26.0.1` in this lock) | Five SmolLM2 native parquet/sidecar/provenance files read and recomputed independently | Base CPU install does not include native parquet readers |
| Flat TRL-style JSONL | `convert --adapter trl` with explicit task key/weights | Documented synthetic and historical public fixtures | Arbitrary layouts still need explicit mapping; no invented task reward |
| Unknown flat field layout | `convert --adapter generic --mapping mapping.yaml` | Explicit fields, auxiliary mappings/weights, logged advantage; installed-wheel quickstart example | Requires explicit group/order semantics and verified or honestly missing advantage fields |
| `verl==0.10.0` rollout dump | `convert --adapter verl-rollout --num-generations N` | UID suffix grouping, preserving missing scalar advantage, explicit warnings; synthetic contract tests | No real verl trajectory; dump has no native scalar advantage; batch boundaries unverified; no trainer-consistency claim |
| Other TRL versions | Generic mapping only | No compatibility claim | No verified schedule-arithmetic pair; inspect producer source and state assumptions |
| Multi-rank / Ray / vLLM / multimodal | None claimed | No real evidence | Do not infer from single-process text-only runs |
| Python / platform | Python `3.11.x`, local Windows environment | Local tests, wheel install, PowerShell commands, offline Chrome | Linux/macOS/py3.12 runtime not part of this release's local evidence; CI configuration is separate |
| Browser | Generated single-file HTML in Chrome 159 offline emulation | Desktop and 390 px layout, filters, group/candidate detail, CSP, no network, text-safe hostile marker | Automated headless evidence; not manual visual, physical mobile, Firefox/Safari or accessibility audit |
| Training stack | Optional `train` extra | White-box code remains present | V5.4 acceptance does not retrain models, verify new GPU runs or change historical experiment results |

## Scalar definitions

- Reward: `task_reward + Σ(aux_weight_k × aux_reward_k)`.
- `group`: `(R_i - group_mean) / (group_std + eps)`.
- `none`: `R_i - group_mean`.
- `batch`: `(R_i - group_mean) / (batch_std + eps)` with verified complete
  generation-batch boundaries.
- `--std-ddof 1` is sample correction; `--std-ddof 0` is population correction.
- The inspected TRL 0.29.1 group path uses `ddof=1`, epsilon `1e-4` and
  `reward_weights` on components. `GRPOConfig.epsilon=0.2` is not that epsilon.
- `audit.verdict` is observed-row scalar arithmetic. `integrity.status` is
  source evidence. Neither is a gradient, intent, or reward-hacking verdict.

## Platform and dependency notes

The core CPU path requires Python 3.11, NumPy and PyYAML. The optional `native`
extra is locked to `pandas==3.1.2` and `pyarrow==26.0.1` for reproducible local
parquet decoding. `train` remains a separate optional extra and was not
exercised by the V5.4 acceptance beyond existing CPU-safe regressions.

Offline HTML pages contain inline CSS/JS/data with CSP and no external resource
element. The static demo and quickstart reports are public synthetic evidence;
real SmolLM2/Qwen datasets remain documented public safe summaries rather than
raw text.
