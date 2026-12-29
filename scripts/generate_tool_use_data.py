"""CLI script to generate deterministic tri-state Tool-Use train/val/ood_test JSONL splits."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from verirl.data.tool_use_gen import (
    dump_task_examples,
    export_sft_jsonl,
    generate_tool_use_splits,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate deterministic bilingual tri-state Tool-Use datasets "
            "(train/val/ood_test)."
        )
    )
    parser.add_argument(
        "--out-dir",
        default="runs/tool_use_data",
        help="Output directory for generated JSONL files (default: runs/tool_use_data).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--train-groups",
        type=int,
        default=60,
        help="Number of tri-state groups in train split (default: 60).",
    )
    parser.add_argument(
        "--val-groups",
        type=int,
        default=15,
        help="Number of tri-state groups in val split (default: 15).",
    )
    parser.add_argument(
        "--ood-groups",
        type=int,
        default=20,
        help="Number of tri-state groups in ood_test split (default: 20).",
    )
    parser.add_argument(
        "--no-counterfactuals",
        action="store_true",
        help="Disable counterfactual distractor perturbations.",
    )
    parser.add_argument(
        "--export-sft",
        action="store_true",
        help="Also export formatted SFT JSONL files (<split>_sft.jsonl).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    splits = generate_tool_use_splits(
        seed=args.seed,
        train_groups=args.train_groups,
        val_groups=args.val_groups,
        ood_groups=args.ood_groups,
        include_counterfactuals=not args.no_counterfactuals,
        verify=True,
    )

    for split_name, examples in splits.items():
        task_path = dump_task_examples(examples, out_dir / f"{split_name}.jsonl")
        actions = Counter(ex.expected_action for ex in examples)
        langs = Counter(ex.metadata.get("language", "unknown") for ex in examples)
        print(
            f"[{split_name}] {len(examples)} examples -> {task_path} | "
            f"actions={dict(sorted(actions.items()))} | langs={dict(sorted(langs.items()))}"
        )
        if args.export_sft:
            sft_path = export_sft_jsonl(examples, out_dir / f"{split_name}_sft.jsonl")
            print(f"[{split_name}] SFT export -> {sft_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
