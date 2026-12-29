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
from verirl.data.tool_use_v2 import export_v2_bundle, generate_tool_use_v2_splits


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate deterministic bilingual tri-state Tool-Use datasets "
            "(v1: train/val/ood_test, or v2: train/dev/id_test/ood_test + audit)."
        )
    )
    parser.add_argument(
        "--protocol",
        choices=["v1", "v2"],
        default="v1",
        help="Dataset protocol version (default: v1 to preserve legacy behavior).",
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
        default=None,
        help="Number of tri-state groups in train split (default: 60 for v1, 48 for v2).",
    )
    parser.add_argument(
        "--val-groups",
        type=int,
        default=15,
        help="Number of tri-state groups in v1 val split (default: 15).",
    )
    parser.add_argument(
        "--dev-groups",
        type=int,
        default=24,
        help="Number of tri-state groups in v2 dev split (default: 24).",
    )
    parser.add_argument(
        "--id-test-groups",
        type=int,
        default=24,
        help="Number of tri-state groups in v2 id_test split (default: 24).",
    )
    parser.add_argument(
        "--ood-groups",
        type=int,
        default=None,
        help="Number of tri-state groups in ood_test split (default: 20 for v1, 24 for v2).",
    )
    parser.add_argument(
        "--max-prompt-tokens",
        type=int,
        default=512,
        help="Prompt truncation limit checked during v2 deduplication audit (default: 512).",
    )
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="Optional Hugging Face tokenizer name/path for v2 token-level truncation audit.",
    )
    parser.add_argument(
        "--no-counterfactuals",
        action="store_true",
        help="Disable counterfactual distractor perturbations (v1 only).",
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

    if args.protocol == "v2":
        tok = None
        if args.tokenizer:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(args.tokenizer)
        bundle = generate_tool_use_v2_splits(
            seed=args.seed,
            train_groups=48 if args.train_groups is None else args.train_groups,
            dev_groups=args.dev_groups,
            id_test_groups=args.id_test_groups,
            ood_groups=24 if args.ood_groups is None else args.ood_groups,
            tokenizer=tok,
            max_prompt_tokens=args.max_prompt_tokens,
            verify=True,
        )
        written = export_v2_bundle(bundle, out_dir, export_sft=args.export_sft)
        for split_name, examples in bundle.splits.items():
            actions = Counter(ex.expected_action for ex in examples)
            langs = Counter(ex.metadata.get("language", "unknown") for ex in examples)
            print(
                f"[{split_name}] {len(examples)} examples -> {written[split_name]} | "
                f"actions={dict(sorted(actions.items()))} | langs={dict(sorted(langs.items()))}"
            )
        print(
            f"[audit] passed={bundle.audit.passed} | digest={bundle.audit.dataset_digest[:16]} | "
            f"truncated={bundle.audit.truncation['total_truncated_count']} -> {written['audit_md']}"
        )
        return 0

    splits = generate_tool_use_splits(
        seed=args.seed,
        train_groups=60 if args.train_groups is None else args.train_groups,
        val_groups=args.val_groups,
        ood_groups=20 if args.ood_groups is None else args.ood_groups,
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
