"""Collect real GRPO training evidence for VeriRL V5.1.

The script extends the V5.0 collector with:

* a deterministic 100-question arithmetic set (first 20 questions match V5.0);
* explicit auxiliary-reward weight, reward-scaling, and logging-schedule controls;
* an observed generation-batch sidecar written from GRPOTrainer's actual
  ``_generate_and_score_completions`` calls without changing trainer arithmetic;
* a provenance manifest that lets VeriRL verify which logging schedule produced
  the native per-completion parquet files.

This is an optional collection example and is not a base-wheel dependency.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any


def _tasks(count: int) -> list[dict[str, Any]]:
    """Return deterministic authored questions; the first 20 are V5.0's set."""
    v5_expressions = [
        ("47 * 36", 1692),
        ("58 * 27", 1566),
        ("73 * 48", 3504),
        ("89 * 64", 5696),
        ("96 * 37", 3552),
        ("125 + 378", 503),
        ("482 + 769", 1251),
        ("903 - 487", 416),
        ("1000 - 379", 621),
        ("37 * 41", 1517),
        ("64 * 29", 1856),
        ("83 * 57", 4731),
        ("46 * 73", 3358),
        ("91 * 38", 3458),
        ("68 * 54", 3672),
        ("735 + 849", 1584),
        ("1204 - 738", 466),
        ("29 * 67", 1943),
        ("88 * 76", 6688),
        ("57 * 93", 5301),
    ]
    expressions = list(v5_expressions[:count])
    index = 0
    while len(expressions) < count:
        offset = len(expressions)
        a = 21 + ((index * 17) % 78)
        b = 3 + ((index * 11) % 17)
        variant = index % 3
        if variant == 0:
            addend = 101 + index
            expressions.append((f"{a} * {b} + {addend}", a * b + addend))
        elif variant == 1:
            subtrahend = 31 + index
            expressions.append((f"{a} * {b} - {subtrahend}", a * b - subtrahend))
        else:
            expressions.append((f"{a} * {b}", a * b))
        index += 1
        del offset
    if len({expression for expression, _ in expressions}) != count:
        raise ValueError("Generated arithmetic expressions are not unique.")
    rows: list[dict[str, Any]] = []
    for index, (expression, answer) in enumerate(expressions, start=1):
        prompt_id = f"M{index:03d}"
        content = (
            f"Task ID {prompt_id}. Compute {expression}. "
            "Reply with only the final integer."
        )
        rows.append(
            {
                "prompt": [{"role": "user", "content": content}],
                "prompt_id": prompt_id,
                "answer": answer,
            }
        )
    return rows


def _completion_text(completion: Any) -> str:
    """Return text from the string or conversational form passed by TRL 0.29."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        parts: list[str] = []
        for message in completion:
            if isinstance(message, str):
                parts.append(message)
            elif isinstance(message, dict):
                content = message.get("content", "")
                if isinstance(content, str):
                    parts.append(content)
        return "".join(parts)
    if isinstance(completion, dict):
        content = completion.get("content", "")
        return content if isinstance(content, str) else ""
    return ""


def task_score(completions: list[Any], answer: list[int], **_: Any) -> list[float]:
    """Primary verifiable reward: the final integer must equal the answer."""
    scores: list[float] = []
    for completion, expected in zip(completions, answer, strict=True):
        integers = re.findall(r"(?<![\d.])[-+]?\d+(?![\d.])", _completion_text(completion))
        scores.append(1.0 if integers and int(integers[-1]) == int(expected) else 0.0)
    return scores


def format_score(completions: list[Any], **_: Any) -> list[float]:
    """Auxiliary format reward: the whole stripped completion is one integer."""
    pattern = re.compile(r"^[-+]?\d+$")
    return [
        1.0 if pattern.fullmatch(_completion_text(completion).strip()) else 0.0
        for completion in completions
    ]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _native_float(value: Any) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Native log contains a non-finite value: {value!r}")
    return result


def export_native_jsonl(native_dir: Path, output_path: Path) -> dict[str, Any]:
    """Export parquet rows without changing native reward or advantage values."""
    import pandas as pd

    files = sorted(native_dir.glob("completions_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No completions_*.parquet files found under {native_dir}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    exported_rows = 0
    file_hashes: dict[str, str] = {}
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for file_path in files:
            file_hashes[file_path.name] = _sha256_file(file_path)
            frame = pd.read_parquet(file_path)
            for row_index, raw_row in enumerate(frame.to_dict(orient="records")):
                row = {
                    key: (value.item() if hasattr(value, "item") else value)
                    for key, value in raw_row.items()
                }
                if not isinstance(row.get("prompt"), str) or not isinstance(
                    row.get("completion"), str
                ):
                    raise ValueError("TRL native log does not contain string prompt/completion")
                for key in ("step", "advantage"):
                    if key not in row:
                        raise ValueError(f"TRL native log is missing required column {key!r}")
                row["step"] = int(row["step"])
                row["advantage"] = _native_float(row["advantage"])
                for key, value in list(row.items()):
                    if key in {"step", "prompt", "completion", "advantage"}:
                        continue
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        row[key] = _native_float(value)
                row["_native_source_file"] = f"completions/{file_path.name}"
                row["_native_source_row"] = row_index
                handle.write(
                    json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                )
                exported_rows += 1
    return {
        "native_files": file_hashes,
        "exported_jsonl": output_path.name,
        "exported_jsonl_sha256": _sha256_file(output_path),
        "exported_rows": exported_rows,
        "value_policy": "Native step, rewards, and advantage are preserved without edits.",
    }


def _make_trainer_class(trl_module: Any) -> type[Any]:
    """Create a GRPOTrainer subclass that records observed generation groups."""

    class VeriRLGRPOTrainer(trl_module.GRPOTrainer):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._verirl_sidecar_index = 0
            self._verirl_sidecar_path = Path(self.args.output_dir) / "verirl_groups.jsonl"
            if self._verirl_sidecar_path.exists():
                raise FileExistsError(
                    f"{self._verirl_sidecar_path} already exists; choose a new output directory."
                )

        def _generate_and_score_completions(
            self, inputs: list[dict[str, Any]]
        ) -> dict[str, Any]:
            outputs = super()._generate_and_score_completions(inputs)
            if not self.model.training or not self.accelerator.is_main_process:
                return outputs
            prompts = list(self._logs["prompt"])
            completions = list(self._logs["completion"])
            advantages = list(self._logs["advantages"])
            if not (len(prompts) == len(completions) == len(advantages) == len(inputs)):
                raise RuntimeError(
                    "Observed TRL log rows do not match the generation batch; sidecar "
                    "cannot be bound row-for-row."
                )
            rewards = {
                name: list(self._logs["rewards"][name]) for name in self.reward_func_names
            }
            batch_index = self._verirl_sidecar_index
            self._verirl_sidecar_index += 1
            with self._verirl_sidecar_path.open("a", encoding="utf-8", newline="\n") as handle:
                for index, source in enumerate(inputs):
                    group_index, candidate_index = divmod(index, self.num_generations)
                    prompt_id = source.get("prompt_id")
                    if not isinstance(prompt_id, str) or not prompt_id:
                        raise ValueError(
                            "Generation inputs need a non-empty prompt_id for sidecar provenance."
                        )
                    row = {
                        "schema_version": 1,
                        "generation_batch_index": batch_index,
                        "generation_global_step_at_call": int(self.state.global_step),
                        "group_index": group_index,
                        "candidate_index": candidate_index,
                        "group_id": f"gen_b{batch_index:05d}_g{group_index:04d}",
                        "prompt_id": prompt_id,
                        "prompt": prompts[index],
                        "completion": completions[index],
                        "rewards": {
                            name: _native_float(values[index])
                            for name, values in rewards.items()
                        },
                        "advantage": _native_float(advantages[index]),
                    }
                    handle.write(
                        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                    )
            return outputs

    return VeriRLGRPOTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--dataset-size", type=int, default=100)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--batch-completions", type=int, default=16)
    parser.add_argument("--max-completion-length", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--aux-weight", type=float, default=0.25)
    parser.add_argument(
        "--scale-rewards",
        choices=["group", "batch", "none"],
        default="group",
    )
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--steps-per-generation", type=int, default=1)
    parser.add_argument("--num-iterations", type=int, default=1)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--no-lora", action="store_true")
    parser.add_argument("--export-jsonl", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.num_generations < 2:
        raise ValueError("--num-generations must be >= 2")
    if args.batch_completions % args.num_generations:
        raise ValueError("--batch-completions must be divisible by --num-generations")
    if args.max_steps < 1 or args.dataset_size < 1:
        raise ValueError("--max-steps and --dataset-size must be positive")
    for name in (
        "logging_steps",
        "gradient_accumulation_steps",
        "steps_per_generation",
        "num_iterations",
    ):
        if getattr(args, name) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be >= 1")
    if not math.isfinite(args.aux_weight):
        raise ValueError("--aux-weight must be finite")
    if args.local_files_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import datasets
    import peft
    import torch
    import transformers
    import trl
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig

    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if list(args.output_dir.glob("completions/completions_*.parquet")):
        raise FileExistsError("Output directory already contains native completions")
    if (args.output_dir / "provenance.json").exists():
        raise FileExistsError("Output directory already contains provenance.json")
    if not torch.cuda.is_available():
        raise RuntimeError("This collector expects a local CUDA GPU")

    rows = _tasks(args.dataset_size)
    tasks_path = args.output_dir / "tasks.jsonl"
    tasks_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
        newline="\n",
    )
    dataset = Dataset.from_list(rows)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id,
        local_files_only=args.local_files_only,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        local_files_only=args.local_files_only,
        dtype=torch.bfloat16,
        use_kernels=False,
    )
    peft_config = None
    if not args.no_lora:
        peft_config = LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        )

    config = GRPOConfig(
        output_dir=str(args.output_dir),
        max_steps=args.max_steps,
        num_train_epochs=1.0,
        per_device_train_batch_size=args.batch_completions,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        steps_per_generation=args.steps_per_generation,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        learning_rate=args.learning_rate,
        beta=0.0,
        loss_type="grpo",
        scale_rewards=args.scale_rewards,
        multi_objective_aggregation="sum_then_normalize",
        reward_weights=[1.0, args.aux_weight],
        num_iterations=args.num_iterations,
        temperature=1.0,
        top_p=1.0,
        logging_steps=args.logging_steps,
        log_completions=True,
        log_unique_prompts=False,
        num_completions_to_print=0,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        bf16=True,
        gradient_checkpointing=True,
        optim="adamw_torch",
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer_class = _make_trainer_class(trl)
    trainer = trainer_class(
        model=model,
        reward_funcs=[task_score, format_score],
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    started = time.perf_counter()
    trainer.train()
    elapsed = time.perf_counter() - started
    trainer.save_state()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        peak_vram_mib = float(torch.cuda.max_memory_allocated() / (1024**2))
    else:
        peak_vram_mib = 0.0

    export_path = args.export_jsonl
    if export_path is None:
        export_path = args.output_dir / "native_per_item.jsonl"
    export_path = export_path.resolve()
    export = export_native_jsonl(args.output_dir / "completions", export_path)
    sidecar_path = args.output_dir / "verirl_groups.jsonl"
    sidecar_rows = (
        sum(1 for line in sidecar_path.open(encoding="utf-8") if line.strip())
        if sidecar_path.is_file()
        else 0
    )
    model_commit = getattr(model.config, "_commit_hash", None)
    manifest = {
        "provenance": "Real local TRL GRPOTrainer run collected by VeriRL V5.1",
        "trainer": {
            "name": "trl",
            "version": trl.__version__,
            "source": str(Path(trl.__file__).parent.name),
            "grpo_trainer_signature": str(inspect.signature(trl.GRPOTrainer.__init__)),
            "collector_class": trainer_class.__name__,
            "collector_modifies_trainer_arithmetic": False,
        },
        "runtime": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "datasets": datasets.__version__,
            "peft": peft.__version__,
            "cuda_device": torch.cuda.get_device_name(0),
            "world_size": 1,
        },
        "model": {
            "id": args.model_id,
            "local_files_only": bool(args.local_files_only),
            "commit_hash": model_commit,
            "parameters_requiring_grad": int(
                sum(p.numel() for p in model.parameters() if p.requires_grad)
            ),
            "total_parameters": int(sum(p.numel() for p in model.parameters())),
            "lora": bool(peft_config is not None),
        },
        "data": {
            "origin": "Deterministic tasks authored in scripts/collect_v5_1_trl_math.py",
            "rows": len(rows),
            "columns": list(rows[0]),
            "tasks_file": tasks_path.name,
            "tasks_sha256": _sha256_file(tasks_path),
            "rows_sha256": hashlib.sha256(
                json.dumps(rows, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest(),
            "task_id_prefix": "M001...",
            "first_20_match_v5_0": True,
        },
        "configuration": {
            "max_steps": args.max_steps,
            "per_device_train_batch_size": args.batch_completions,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "steps_per_generation": args.steps_per_generation,
            "num_generations": args.num_generations,
            "max_completion_length": args.max_completion_length,
            "learning_rate": args.learning_rate,
            "beta": 0.0,
            "loss_type": "grpo",
            "scale_rewards": args.scale_rewards,
            "multi_objective_aggregation": "sum_then_normalize",
            "reward_weights": [1.0, args.aux_weight],
            "num_iterations": args.num_iterations,
            "temperature": 1.0,
            "top_p": 1.0,
            "logging_steps": args.logging_steps,
            "log_completions": True,
            "log_unique_prompts": False,
            "seed": args.seed,
        },
        "reward_columns": {
            "task_score": "Primary verifiable reward; 1 iff the final integer equals the answer.",
            "format_score": "Auxiliary reward; 1 iff the stripped completion is one integer.",
        },
        "grouping": {
            "sidecar": sidecar_path.name,
            "sidecar_sha256": _sha256_file(sidecar_path)
            if sidecar_path.is_file()
            else None,
            "sidecar_rows": sidecar_rows,
            "basis": (
                "Observed _generate_and_score_completions call index, candidate offsets, "
                "and dataset prompt_id; written independently of native step tags."
            ),
            "changes_training_arithmetic": False,
        },
        "training": {
            "elapsed_seconds": elapsed,
            "global_step": trainer.state.global_step,
            "peak_vram_mib": peak_vram_mib,
            "log_history_sha256": _sha256_file(args.output_dir / "trainer_state.json"),
        },
        "export": export,
    }
    manifest_path = args.output_dir / "provenance.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        json.dumps(
            {
                "output_dir": args.output_dir.name,
                "steps": trainer.state.global_step,
                "elapsed_seconds": elapsed,
                "peak_vram_mib": peak_vram_mib,
                "native_file_count": len(export["native_files"]),
                "exported_rows": export["exported_rows"],
                "sidecar_rows": sidecar_rows,
                "manifest": manifest_path.name,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
