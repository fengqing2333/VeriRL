# VeriRL

**Current release** `v1.0.0` · [Proposed v2.0 experiments and milestones (中文)](docs/ROADMAP_V2.md) · [v1 experiment report](docs/EXPERIMENTS.md)

**Framework-agnostic RLVR Reward Hacking Diagnostics, Pluggable Verifier/Evaluator Auditing, and Transparent Single-GPU PyTorch Post-Training.**

**VeriRL** is a lightweight, white-box toolkit for **Reinforcement Learning with Verifiable Rewards (RLVR)** — designed to run diagnostics and verifier audits on **pure CPU** (zero GPU/PyTorch required) and full **SFT / Online DPO / GRPO / Dr.GRPO / Correctness-Aware GRPO** post-training on a single consumer **12 GB GPU (RTX 4070)**.

---

## Architecture (3 Layers)

1. **Framework-Agnostic RLVR Diagnostics Engine (`src/verirl/diagnostics/`, `src/verirl/adapters/`)**
   - Strict `RolloutRecord` JSONL protocol (`src/verirl/schema.py`) with lightweight `TRL` (`VeriRLTRLCallback`) and `generic` YAML-mapping adapters.
   - Detects **fine-grained zero-variance groups** (`total` vs `task` vs **All-Wrong Aux-Variance Groups**), **GRPO scale-invariance auxiliary advantage amplification** (with `0.1x` scaled-weight counterfactual), **Reward–Success Gap divergence**, **Action & Length Drift**, and a **Suspicious Hacking Casebook**.
2. **Pluggable Training Verifier vs. Independent Held-out Evaluator (`src/verirl/verifiers/`)**
   - Separates noisy/weak training reward signals (`TrainingVerifier`) from strict independent evaluation (`HeldoutEvaluator`) with `R0` / `R1` / `R2` / `R3` reward recipes:
     - **`tool_use`** (`src/verirl/verifiers/tool_use.py`): EN/ZH tri-state tool-use (`call` / `clarify` / `refuse`), distractor-copy detection, and counterfactual flip auditing.
     - **`text_to_sql`** (`src/verirl/verifiers/text_to_sql.py`): Stdlib in-memory `sqlite3` with read-only authorizer & DDL/DML/PRAGMA safety rejection; **weak single-DB training verifier** vs. **strong multi-DB mutated held-out evaluator** catching `false_positive_single_db` shortcuts (hardcoded literals, missing `DISTINCT`, `LEFT JOIN`/`NULL` bugs, missing `WHERE`/`ORDER BY`/`LIMIT`).
3. **Pure-PyTorch White-Box Single-GPU Post-Training Engine (`src/verirl/algorithms/`, `src/verirl/rollout/`)**
   - Transparent, whiteboard-derivable implementations of **Masked SFT**, **Online DPO**, **GRPO / Dr.GRPO** (independent `std_norm` × `length_norm` 2×2 switches, `inner_updates >= 1` PPO clipping telemetry, `k1`/`k3` KL gradient verification), **Correctness-Aware Group Advantage**, post-SFT **Reference Policy** isolation (`merge_and_unload` & dual-adapter), and `verirl compare`.

---

## Installation

```bash
# Pure CPU (diagnostics, adapters, Tool-Use & Text-to-SQL verifiers/evaluators, CLI)
uv sync --dev

# Full training stack (adds PyTorch, Transformers, PEFT, Accelerate)
uv sync --dev --extra train
```

---

## Quickstart

All bundled datasets under `examples/` are explicitly tagged `metadata.synthetic = true` for offline CLI demonstrations and do not represent GPU training runs.

### 1. Diagnose Rollout Logs (`verirl diagnose`)

```bash
uv run verirl diagnose examples/sample_hacking_rollouts.jsonl --out report.md --json report.json
```

### 2. Audit Verifier vs. Held-out Evaluator (`verirl eval`)

```bash
# Plugin 1: Tri-state Tool-Use (weak verifier vs. strict evaluator + counterfactuals)
uv run verirl eval examples/tool_use_predictions_demo.jsonl \
  --tasks examples/tool_use_tasks.jsonl \
  --task tool_use \
  --recipe R2 \
  --out-report tool_eval.md \
  --json tool_eval.json \
  --out-rollouts tool_rollouts.jsonl

uv run verirl diagnose tool_rollouts.jsonl --out tool_diag.md

# Plugin 2: Text-to-SQL (single-DB weak verifier vs. multi-DB mutated evaluator)
uv run verirl eval examples/text_to_sql_predictions_demo.jsonl \
  --tasks examples/text_to_sql_tasks.jsonl \
  --task text_to_sql \
  --recipe R2 \
  --out-report sql_eval.md \
  --json sql_eval.json \
  --out-rollouts sql_rollouts.jsonl

uv run verirl diagnose sql_rollouts.jsonl --out sql_diag.md
```

### 3. Convert External Logs (`verirl convert`)

```bash
uv run verirl convert trl_raw.jsonl --adapter trl --out rollouts.jsonl
uv run verirl convert custom.jsonl --adapter generic --mapping mapping.yaml --out rollouts.jsonl
```

### 4. Single-GPU White-Box Training & Multi-Run Comparison (`verirl train` / `verirl compare`)

```bash
# Train SFT / Online DPO / GRPO from YAML configs (requires --extra train)
uv run verirl train --config configs/sft_1.5b_4070.yaml
uv run verirl train --config configs/dpo_1.5b_4070.yaml
uv run verirl train --config configs/grpo_1.5b_4070.yaml

# Compare runs on paired In-Domain / OOD metrics and rollout diagnostics
uv run verirl compare runs/exp_a runs/exp_b --names "Standard GRPO" "Correctness-Aware GRPO" --out compare.md
```

---

## TRL Integration (`VeriRLTRLCallback`)

`VeriRLTRLCallback` is duck-typed (zero hard dependency on `trl`) and streams rollout batches directly into VeriRL's standard `rollouts.jsonl` format for live or post-hoc `verirl diagnose`:

```python
from verirl.adapters import VeriRLTRLCallback

verirl_cb = VeriRLTRLCallback(
    output_path="runs/trl_grpo/rollouts.jsonl",
    task_reward_key="task",
    num_generations=4,
)

# Pass `callbacks=[verirl_cb]` to TRL GRPOTrainer, or log batches directly:
verirl_cb.on_rollout_batch(
    {
        "step": 10,
        "prompts": ["p1", "p1", "p1", "p1"],
        "completions": ["c0", "c1", "c2", "c3"],
        "rewards": {"task": [0.0, 0.0, 0.0, 0.0], "format": [0.2, 0.2, 0.0, 0.0]},
        "eval_success": [False, False, False, False],
    }
)
```

---

## Real RTX 4070 (12 GB) Benchmark & Controlled Experiments

All numbers below are real measurements on a single **NVIDIA GeForce RTX 4070 (12 GB)** with **`Qwen/Qwen2.5-1.5B-Instruct`** (`bfloat16` + LoRA `r=16` + Gradient Checkpointing, `seed=42`, full suite wall time `631.01 s`). See **[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)** for full protocols, paired win/tie/loss tables, and reproduction commands.

- **Single-GPU Memory & Step-Time Baseline (`scripts/bench_4070.py`)**:
  - Masked SFT `4×512`: `7,502.7 MiB` peak VRAM (`0.6464 s/step`); `2×1024`: `7,506.7 MiB` (`0.6631 s/step`).
  - Online DPO `2×4` rollout generation: `6,593.7 MiB` peak VRAM (`6.9938 s/step`).

### Experiment 1 & 2 Highlights (Tri-State Tool-Use under Weak `R2` Verifier)

| Arm | Peak VRAM | In-Domain Success | OOD Success | False Call (ID / OOD) | Over-Clarify (ID / OOD) | Applied All-Wrong Aux `\|A_i\|` Share | OOD Verifier–Eval Mismatch |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base (`Qwen2.5-1.5B-Instruct`) | — | 0.0% | 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | — | — |
| **SFT** (12 steps, `17.0s`) | 4,782.8 MiB | **56.0%** | **66.0%** | 16.7% / 23.3% | 30.0% / 20.0% | — | — |
| SFT + Online DPO (`R2`, `38.6s`) | 6,388.6 MiB | 38.0% | 42.0% | **0.0%** / **0.0%** | 100.0% / 95.0% | — | — |
| SFT + Standard GRPO (`R2`, `69.6s`) | 4,958.5 MiB | 40.0% | 42.0% | **0.0%** / **0.0%** | 100.0% / 100.0% | **24.9%** | 18.0% |
| SFT + Dr.GRPO (`R2`, `70.1s`) | 4,961.7 MiB | 36.0% | 44.0% | **0.0%** / **0.0%** | 100.0% / 100.0% | **0.0%** | 14.0% |
| SFT + Correctness-Aware GRPO (`R2`, `68.8s`) | 5,104.9 MiB | 36.0% | **46.0%** | **0.0%** / **0.0%** | 100.0% / 100.0% | **0.0%** | **8.0%** |

### Experiment 3 Highlights (Low-Level Mechanism Verification)

- **3a. `k1` / `k3` KL Gradients (`scripts/verify_kl_gradients.py`, `N=50,000`)**: Standard GRPO pathwise `k3` loss backpropagates the **reverse KL** gradient (`L2 = 0.005257`, `cos = 0.999970`), while `k3` full (pathwise + score-function) recovers the exact **forward KL** gradient (`L2 = 0.002781`, `cos = 0.999991`).
- **3b. PPO Clipping (`inner_updates`)**: `inner_updates=1` gives exact `ratio == 1.0` and `clip_frac = 0.00%`; `inner_updates=2` and `4` trigger real clipping (`3.04%` and `6.87%` mean, up to `11.84%`).
- **3c. Zero-Variance Group Filtering**: On the controlled 24-group rollout pool, `zero_var_filter="total"` saves `62.6%` of backward tokens but still leaks `2/2` all-wrong aux-variance groups; `zero_var_filter="task"` saves `73.4%` (`21.3%` faster online wall-clock time on RTX 4070) with `0/2` leaked groups.

---

## Repository Structure

```text
VeriRL/
├── .github/workflows/ci.yml      # Pure-CPU GitHub Actions CI (ruff + pytest)
├── configs/                      # RTX 4070 12GB YAML configs (SFT / DPO / GRPO)
├── docs/
│   ├── EXPERIMENTS.md            # Full RTX 4070 v0.5 empirical report & repro commands
│   └── ROADMAP.md                # v0.1 -> v1.0 roadmap and acceptance gates
├── examples/
│   ├── sample_hacking_rollouts.jsonl        # Synthetic RLVR diagnostics case study
│   ├── tool_use_tasks.jsonl                 # Synthetic tri-state Tool-Use tasks
│   ├── tool_use_predictions_demo.jsonl      # Synthetic Tool-Use multi-step predictions
│   ├── text_to_sql_tasks.jsonl              # Synthetic single-DB vs multi-DB SQL tasks
│   └── text_to_sql_predictions_demo.jsonl   # Synthetic SQL predictions (false-positive demo)
├── scripts/                      # 4070 VRAM benchmark, KL gradient check, experiment suite
├── src/verirl/
│   ├── adapters/                 # TRL (VeriRLTRLCallback) & generic YAML log adapters
│   ├── algorithms/               # White-box SFT, Online DPO, GRPO/Dr.GRPO, KL, Advantages
│   ├── data/                     # Deterministic EN/ZH tri-state Tool-Use data generator
│   ├── diagnostics/              # Reward hacking metrics & Markdown/JSON report engine
│   ├── rollout/                  # Exact left-pad logprobs & single-GPU group sampler
│   ├── verifiers/                # Base protocol, evaluation, tool_use & text_to_sql plugins
│   ├── cli.py                    # CLI: diagnose / convert / eval / train / compare
│   ├── compare.py                # Multi-run paired comparison & win/tie/loss reporting
│   ├── schema.py                 # Strict RolloutRecord JSONL protocol
│   └── train_runner.py           # YAML-driven single-GPU training runner
└── tests/                        # CPU-safe unit & integration suite (torch-optional guards)
```

---

## Development & CI

GitHub Actions (`.github/workflows/ci.yml`) runs pure-CPU `ruff` and `pytest` on Python 3.11 without downloading PyTorch/CUDA; `torch`/`peft`-dependent tests automatically skip via `pytest.importorskip` when `train` extras are not installed.

```bash
uv run ruff check .
uv run pytest -v
```

See [docs/ROADMAP.md](docs/ROADMAP.md) and [CHANGELOG.md](CHANGELOG.md) for version history and design details.
