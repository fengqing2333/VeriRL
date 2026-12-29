"""Command-line entry point for VeriRL."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from verirl import __version__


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


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    raise NotImplementedError(
        f"Command '{args.command}' is scheduled in docs/ROADMAP.md and not implemented yet."
    )


if __name__ == "__main__":
    raise SystemExit(main())
