"""Command-line entry point for VeriRL."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

import yaml

from verirl import __version__
from verirl.adapters import convert_generic_jsonl, convert_trl_jsonl
from verirl.diagnostics import DiagnosticConfig, analyze_rollouts, write_report
from verirl.schema import RolloutValidationError, load_rollouts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="verirl",
        description=(
            "Framework-agnostic RLVR reward hacking diagnostics "
            "and transparent single-GPU post-training."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command")

    diag_parser = subparsers.add_parser(
        "diagnose",
        help="Analyze standardized rollout JSONL logs and generate a reward-hacking report.",
    )
    diag_parser.add_argument("rollouts", help="Path to standardized rollout JSONL file.")
    diag_parser.add_argument("--out", default=None, help="Optional Markdown report output path.")
    diag_parser.add_argument(
        "--json",
        dest="json_out",
        default=None,
        help="Optional structured JSON report output path.",
    )
    diag_parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Maximum number of suspicious samples in the Hacking Casebook (default: 10).",
    )
    diag_parser.add_argument(
        "--task-success-threshold",
        type=float,
        default=0.5,
        help="Threshold above which task_reward counts as task success (default: 0.5).",
    )

    conv_parser = subparsers.add_parser(
        "convert",
        help="Convert external framework rollout JSONL logs into VeriRL standard format.",
    )
    conv_parser.add_argument("input", help="Path to input JSONL file.")
    conv_parser.add_argument(
        "--adapter",
        choices=["trl", "generic"],
        required=True,
        help="Adapter format to read from.",
    )
    conv_parser.add_argument(
        "--out",
        required=True,
        help="Output path for standardized rollouts.jsonl.",
    )
    conv_parser.add_argument(
        "--mapping",
        default=None,
        help="Optional YAML/JSON field mapping file for the generic adapter.",
    )
    conv_parser.add_argument(
        "--task-reward-key",
        default="task",
        help="Reward dictionary key representing task correctness for the trl adapter.",
    )
    conv_parser.add_argument(
        "--num-generations",
        type=int,
        default=None,
        help="Optional group size (completions per prompt) for the trl adapter.",
    )

    train_parser = subparsers.add_parser(
        "train",
        help="Run single-GPU white-box post-training (SFT / DPO / GRPO) from a YAML config.",
    )
    train_parser.add_argument("--config", required=True, help="Path to YAML training config.")

    cmp_parser = subparsers.add_parser(
        "compare",
        help="Compare multiple training runs on paired evaluation metrics.",
    )
    cmp_parser.add_argument("runs", nargs="+", help="Run directories or evaluation JSONL paths.")

    return parser


def _cmd_diagnose(args: argparse.Namespace) -> int:
    try:
        records = load_rollouts(args.rollouts)
        config = DiagnosticConfig(
            top_k=args.top_k,
            task_success_threshold=args.task_success_threshold,
        )
        report = analyze_rollouts(records, config=config)
        markdown = write_report(report, md_path=args.out, json_path=args.json_out)
    except (FileNotFoundError, RolloutValidationError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.out is None:
        print(markdown, end="")
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:
    try:
        if args.adapter == "trl":
            records = convert_trl_jsonl(
                args.input,
                args.out,
                task_reward_key=args.task_reward_key,
                num_generations=args.num_generations,
            )
        else:
            records = convert_generic_jsonl(
                args.input,
                args.out,
                mapping=args.mapping,
            )
    except (
        FileNotFoundError,
        RolloutValidationError,
        ValueError,
        TypeError,
        yaml.YAMLError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"Converted {len(records)} rollout records to {args.out}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "diagnose":
        return _cmd_diagnose(args)

    if args.command == "convert":
        return _cmd_convert(args)

    raise NotImplementedError(
        f"Command '{args.command}' is scheduled in docs/ROADMAP.md and not implemented yet."
    )


if __name__ == "__main__":
    raise SystemExit(main())
