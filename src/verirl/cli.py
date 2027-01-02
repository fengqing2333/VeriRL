"""Command-line entry point for VeriRL."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import yaml

from verirl import __version__
from verirl.adapters import (
    convert_generic_jsonl_with_report,
    convert_trl_jsonl_with_report,
    convert_trl_native_with_report,
)
from verirl.adapters.verl_rollout import convert_verl_rollout_jsonl_with_report
from verirl.compare import compare_runs, write_compare_report
from verirl.diagnostics import (
    AdvantageAuditConfig,
    DiagnosticConfig,
    analyze_rollouts,
    audit_logged_advantages,
    write_advantage_audit,
    write_report,
)
from verirl.numerics import atomic_write_text, strict_json_loads
from verirl.path_safety import ensure_safe_output_paths
from verirl.policy_compare import (
    PolicyCompareConfig,
    compare_policy_files,
    write_policy_comparison,
)
from verirl.quickstart import write_quickstart
from verirl.schema import (
    RolloutValidationError,
    dump_rollouts,
    load_rollouts,
    load_rollouts_with_locations,
)
from verirl.streaming import (
    STREAM_EXIT_IO,
    STREAM_EXIT_STRUCTURE,
    STREAM_EXIT_USAGE,
    StreamingConfig,
    StreamingLimits,
    stream_rollouts,
)
from verirl.streaming_html import export_stream_report
from verirl.verifiers import (
    VALID_RECIPES,
    build_verifier,
    evaluate_predictions,
    get_aggregator,
    get_evaluator,
    get_plugin_capabilities,
    list_plugin_capabilities,
    load_predictions,
    load_task_examples,
    write_eval_report,
)
from verirl.visualization import (
    WorkbenchExperiment,
    WorkbenchLimits,
    build_workbench_data,
    export_workbench_html,
)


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

    quickstart_parser = subparsers.add_parser(
        "quickstart",
        help=(
            "Generate synthetic sample logs and self-contained offline reports in a new directory."
        ),
    )
    quickstart_parser.add_argument(
        "--out-dir",
        default="verirl-demo",
        help="New or empty directory for generated synthetic files (default: verirl-demo).",
    )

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
    diag_parser.add_argument(
        "--eps",
        type=float,
        default=1e-8,
        help="Advantage denominator epsilon; use the trainer's configured value.",
    )
    diag_parser.add_argument(
        "--std-ddof",
        type=int,
        choices=[0, 1],
        default=0,
        help="Standard-deviation correction: 0 population or 1 sample (default: 0).",
    )
    diag_parser.add_argument(
        "--normalization",
        choices=["group", "batch", "none"],
        default="group",
        help=(
            "TRL sum_then_normalize scalar mode: group std, verified generation-batch "
            "std, or no std scaling after group mean subtraction (default: group)."
        ),
    )

    conv_parser = subparsers.add_parser(
        "convert",
        help="Convert external framework rollout JSONL logs into VeriRL standard format.",
    )
    conv_parser.add_argument(
        "input",
        help="Input JSONL file, native TRL parquet file, or run/completions directory.",
    )
    conv_parser.add_argument(
        "--adapter",
        choices=["trl", "trl-native", "generic", "verl-rollout"],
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
        default=None,
        help=(
            "Explicit reward dictionary key representing task correctness for the trl adapter. "
            "If omitted, only unambiguous legacy aliases (task/task_reward/correctness/accuracy) "
            "are auto-detected; otherwise conversion fails with a mapping hint."
        ),
    )
    conv_parser.add_argument(
        "--num-generations",
        type=int,
        default=None,
        help="Optional group size (completions per prompt) for the trl adapter.",
    )
    conv_parser.add_argument(
        "--skip-invalid",
        action="store_true",
        help="Skip malformed source rows, report them with line numbers, and continue.",
    )
    conv_parser.add_argument(
        "--conversion-report",
        default=None,
        help="Optional JSON path for mapping, warnings, skipped count, and field paths.",
    )
    conv_parser.add_argument(
        "--aux-reward-weight",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help=(
            "Repeatable native-TRL auxiliary reward weight. The task weight must be 1.0; "
            "unlisted auxiliary columns default to 1.0."
        ),
    )
    conv_parser.add_argument(
        "--trainer-version",
        default=None,
        help="Optional native TRL version recorded in per-record provenance metadata.",
    )
    conv_parser.add_argument(
        "--native-provenance",
        default=None,
        help=(
            "TRL provenance JSON used to verify the single-generation-batch logging "
            "schedule. Auto-discovered as provenance.json for directory inputs."
        ),
    )
    conv_parser.add_argument(
        "--group-sidecar",
        default=None,
        help=(
            "Optional JSONL of observed generation-batch group IDs for native TRL rows; "
            "validated one-to-one against prompts, completions, rewards, and advantages."
        ),
    )
    conv_parser.add_argument(
        "--allow-partial-native",
        action="store_true",
        help=(
            "Allow an explicitly partial native artifact whose rows/hash mismatch "
            "the provenance manifest; results retain schedule verification but mark "
            "content completeness and provenance verification false."
        ),
    )

    adv_parser = subparsers.add_parser(
        "audit-advantages",
        help="Compare logged trainer advantages with scalar group recomputation.",
    )
    adv_parser.add_argument("rollouts", help="Standardized rollout JSONL with logged_advantage.")
    adv_parser.add_argument("--out", default=None, help="Optional Markdown audit output path.")
    adv_parser.add_argument(
        "--json",
        dest="json_out",
        default=None,
        help="Optional structured JSON audit output path.",
    )
    adv_parser.add_argument(
        "--eps",
        type=float,
        default=1e-8,
        help="Advantage denominator epsilon (default: 1e-8; TRL 0.29 uses 1e-4).",
    )
    adv_parser.add_argument(
        "--std-ddof",
        type=int,
        choices=[0, 1],
        default=0,
        help="Standard-deviation correction (default: 0; TRL 0.29 group std uses 1).",
    )
    adv_parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-5,
        help="Maximum absolute numeric difference treated as agreement (default: 1e-5).",
    )
    adv_parser.add_argument(
        "--normalization",
        choices=["group", "batch", "none"],
        default="group",
        help=(
            "TRL sum_then_normalize reward scaling: group std, batch std, or none "
            "(group mean is still subtracted in all modes; default: group)."
        ),
    )

    eval_parser = subparsers.add_parser(
        "eval",
        help="Audit model predictions with paired Training Verifier and Held-out Evaluator.",
    )
    eval_parser.add_argument("predictions", help="Path to model predictions JSONL file.")
    eval_parser.add_argument("--tasks", required=True, help="Path to task examples JSONL file.")
    eval_parser.add_argument(
        "--task",
        default="tool_use",
        help="Registered verifier/evaluator plugin name (default: tool_use).",
    )
    eval_parser.add_argument(
        "--recipe",
        choices=list(VALID_RECIPES),
        default="R1",
        help="Training reward recipe for the verifier (default: R1).",
    )
    eval_parser.add_argument(
        "--out-report",
        default=None,
        help="Optional Markdown evaluation report output path.",
    )
    eval_parser.add_argument(
        "--json",
        dest="json_out",
        default=None,
        help="Optional structured JSON evaluation summary output path.",
    )
    eval_parser.add_argument(
        "--out-rollouts",
        default=None,
        help="Optional path to export standardized rollouts.jsonl for 'verirl diagnose'.",
    )
    eval_parser.add_argument(
        "--strict-verifier",
        action="store_true",
        help="Use strict mode inside the Training Verifier instead of default weak verifier.",
    )

    train_parser = subparsers.add_parser(
        "train",
        help="Run single-GPU white-box post-training (SFT / DPO / GRPO) from a YAML config.",
    )
    train_parser.add_argument("--config", required=True, help="Path to YAML training config.")

    cmp_parser = subparsers.add_parser(
        "compare",
        help=(
            "Compare runs (default) or two per-item prediction sets with "
            "'--analysis policy' for paired policy-degradation analysis."
        ),
    )
    cmp_parser.add_argument(
        "runs",
        nargs="+",
        help="Run directories or evaluation/summary JSON/JSONL paths.",
    )
    cmp_parser.add_argument(
        "--names",
        nargs="+",
        default=None,
        help="Optional display names matching each run path.",
    )
    cmp_parser.add_argument(
        "--out",
        default=None,
        help="Optional Markdown comparison report output path.",
    )
    cmp_parser.add_argument(
        "--json",
        dest="json_out",
        default=None,
        help="Optional structured JSON comparison output path.",
    )
    cmp_parser.add_argument(
        "--analysis",
        choices=["runs", "policy"],
        default="runs",
        help=(
            "Comparison mode: legacy multi-run summaries ('runs') or item-aligned policy "
            "degradation ('policy')."
        ),
    )
    cmp_parser.add_argument(
        "--mapping",
        default=None,
        help="Policy mode: YAML/JSON field mapping applied to both inputs.",
    )
    cmp_parser.add_argument(
        "--baseline-mapping",
        default=None,
        help="Policy mode: optional mapping overriding --mapping for the baseline.",
    )
    cmp_parser.add_argument(
        "--candidate-mapping",
        default=None,
        help="Policy mode: optional mapping overriding --mapping for the candidate.",
    )
    cmp_parser.add_argument(
        "--tasks",
        default=None,
        help="Policy mode: task JSONL for independently scoring bare predictions.",
    )
    cmp_parser.add_argument(
        "--task",
        default=None,
        help="Policy mode: registered evaluator plugin used with --tasks.",
    )
    cmp_parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.5,
        help="Policy mode: threshold when the outcome is mapped from a numeric score field.",
    )
    cmp_parser.add_argument(
        "--dataset",
        default=None,
        help="Policy mode: dataset label when inputs do not contain a dataset field.",
    )
    cmp_parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Policy mode: report only the intersection and list all excluded keys.",
    )
    cmp_group = cmp_parser.add_mutually_exclusive_group()
    cmp_group.add_argument(
        "--pair-by-candidate-id",
        dest="pair_by_candidate_id",
        action="store_true",
        default=None,
        help="Policy mode: include candidate_id in the pairing key.",
    )
    cmp_group.add_argument(
        "--ignore-candidate-id",
        dest="pair_by_candidate_id",
        action="store_false",
        help="Policy mode: ignore candidate_id when pairing.",
    )
    cmp_parser.add_argument(
        "--bootstrap",
        type=int,
        default=2000,
        help="Policy mode: number of paired bootstrap resamples (default: 2000).",
    )
    cmp_parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=202604,
        help="Policy mode: deterministic bootstrap RNG seed (default: 202604).",
    )
    cmp_parser.add_argument(
        "--max-samples",
        type=int,
        default=2,
        help="Policy mode: representative samples retained per transition bucket (default: 2).",
    )
    cmp_parser.add_argument(
        "--scope-note",
        default="",
        help="Policy mode: provenance/subset note printed in the report and JSON.",
    )
    subparsers.add_parser(
        "plugins",
        help="List registered verifier plugins, supported recipes, strict modes, and aggregators.",
    )

    visual_parser = subparsers.add_parser(
        "visualize",
        help="Build a single-file offline interactive HTML diagnostic workbench.",
    )
    visual_parser.add_argument(
        "rollouts",
        nargs="*",
        help="Canonical rollout JSONL file(s); labels default to file stems.",
    )
    visual_parser.add_argument(
        "--experiment",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="Explicitly labeled rollout input; repeatable.",
    )
    visual_parser.add_argument("--out", required=True, help="Output offline HTML report path.")
    visual_parser.add_argument(
        "--json",
        dest="json_out",
        default=None,
        help="Optional backend workbench model JSON path (separate from the HTML).",
    )
    visual_parser.add_argument(
        "--title",
        default="VeriRL Diagnostic Workbench",
        help="Report title.",
    )
    visual_parser.add_argument(
        "--normalization",
        choices=["group", "batch", "none"],
        default="group",
        help="Default advantage normalization for all experiments (default: group).",
    )
    visual_parser.add_argument(
        "--experiment-normalization",
        action="append",
        default=[],
        metavar="LABEL=MODE",
        help="Per-experiment normalization override; repeatable.",
    )
    visual_parser.add_argument("--eps", type=float, default=1e-8)
    visual_parser.add_argument("--std-ddof", type=int, choices=[0, 1], default=0)
    visual_parser.add_argument("--tolerance", type=float, default=1e-5)
    visual_parser.add_argument(
        "--conversion-report",
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help="Conversion report JSON whose provenance should be shown; repeatable.",
    )
    visual_parser.add_argument(
        "--policy-report",
        default=None,
        help="Observed V4 policy comparison JSON; unavailable transitions are not fabricated.",
    )
    visual_parser.add_argument(
        "--case-label",
        action="append",
        default=[],
        metavar="NAME=GROUP_OR_STEP:GROUP",
        help="Attach a display label such as M094 to one exact group; repeatable.",
    )
    visual_parser.add_argument(
        "--case-experiment",
        action="append",
        default=[],
        metavar="CASE_LABEL=EXPERIMENT_LABEL",
        help=(
            "Scope one --case-label to an experiment. Required when that label would "
            "otherwise match groups in multiple experiments; repeatable."
        ),
    )
    visual_parser.add_argument(
        "--include-samples",
        action="store_true",
        help="Embed bounded, lightly redacted prompt/completion excerpts.",
    )
    visual_parser.add_argument(
        "--sample-experiment",
        action="append",
        default=[],
        help=(
            "Restrict explicit sample embedding to this experiment label; repeatable. "
            "Implies explicit sample selection."
        ),
    )
    visual_parser.add_argument("--max-detail-groups", type=int, default=500)
    visual_parser.add_argument("--max-candidates-per-group", type=int, default=50)
    visual_parser.add_argument("--max-policy-samples", type=int, default=12)
    visual_parser.add_argument("--max-source-lines-per-issue", type=int, default=80)
    visual_parser.add_argument("--histogram-bins", type=int, default=24)

    stream_parser = subparsers.add_parser(
        "stream",
        help="Bounded-memory diagnostics for explicitly ordered JSONL shards of one run.",
    )
    stream_parser.add_argument(
        "inputs",
        nargs="+",
        help="Explicitly ordered shards of one logical run; never auto-discover other runs.",
    )
    stream_parser.add_argument("--out", required=True, help="Output offline HTML report path.")
    stream_parser.add_argument("--json", dest="json_out", default=None)
    stream_parser.add_argument(
        "--normalization", choices=["group", "batch", "none"], default="group"
    )
    stream_parser.add_argument("--eps", type=float, default=1e-8)
    stream_parser.add_argument("--std-ddof", type=int, choices=[0, 1], default=0)
    stream_parser.add_argument("--tolerance", type=float, default=1e-5)
    stream_parser.add_argument("--task-success-threshold", type=float, default=0.5)
    stream_parser.add_argument("--std-tol", type=float, default=1e-12)
    stream_parser.add_argument("--expected-shards", type=int, default=None)
    stream_parser.add_argument(
        "--case-label", action="append", default=[], metavar="NAME=GROUP_OR_STEP:GROUP"
    )
    stream_parser.add_argument(
        "--include-samples", action="store_true", help="Embed bounded sanitized excerpts."
    )
    stream_parser.add_argument("--title", default="VeriRL Streaming Diagnostics")
    stream_parser.add_argument("--max-detail-groups", type=int, default=100)
    stream_parser.add_argument("--max-candidates-per-group", type=int, default=50)
    stream_parser.add_argument("--max-source-lines-per-group", type=int, default=40)
    stream_parser.add_argument("--max-group-records-in-memory", type=int, default=4096)
    stream_parser.add_argument("--max-batch-records", type=int, default=100_000)
    stream_parser.add_argument("--max-temp-mib", type=int, default=2048)
    stream_parser.add_argument("--temp-dir", default=None)
    stream_parser.add_argument(
        "--fail-on",
        choices=["inconsistent"],
        default=None,
        help=(
            "Enable the numeric audit CI gate. Only a clean 'consistent' audit passes; "
            "inconsistency exits 10, missing/unavailable audit evidence exits 11."
        ),
    )
    stream_parser.add_argument(
        "--strict-integrity",
        action="store_true",
        help=(
            "Enable the source-integrity CI gate: every applicable integrity dimension "
            "must be verified; otherwise the report is written and the command exits 12."
        ),
    )

    return parser


def _cmd_diagnose(args: argparse.Namespace) -> int:
    try:
        ensure_safe_output_paths(
            [("rollout input", args.rollouts)],
            {"--out": args.out, "--json": args.json_out},
        )
        records = load_rollouts(args.rollouts)
        config = DiagnosticConfig(
            top_k=args.top_k,
            task_success_threshold=args.task_success_threshold,
            eps=args.eps,
            std_ddof=args.std_ddof,
            normalization=args.normalization,
            config_source="cli:diagnose",
        )
        report = analyze_rollouts(records, config=config)
        markdown = write_report(
            report,
            md_path=args.out,
            json_path=args.json_out,
            protected_inputs=[("rollout input", args.rollouts)],
        )
    except (FileNotFoundError, RolloutValidationError, ValueError, OverflowError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.out is None:
        print(markdown, end="")
    return 0


def _parse_aux_reward_weights(items: Sequence[str]) -> dict[str, float]:
    weights: dict[str, float] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--aux-reward-weight must be NAME=VALUE, got {item!r}.")
        name, raw_value = item.split("=", 1)
        if not name.strip():
            raise ValueError(f"--aux-reward-weight has an empty name: {item!r}.")
        weights[name.strip()] = float(raw_value)
    return weights


def _cmd_convert(args: argparse.Namespace) -> int:
    try:
        protected_inputs: list[tuple[str, object]] = [
            ("rollout input", args.input),
        ]
        for label, value in (
            ("mapping file", args.mapping),
            ("native provenance", args.native_provenance),
            ("group sidecar", args.group_sidecar),
        ):
            if value is not None:
                protected_inputs.append((label, value))
        ensure_safe_output_paths(
            protected_inputs,
            {"--out": args.out, "--conversion-report": args.conversion_report},
        )
        if args.adapter == "trl":
            result = convert_trl_jsonl_with_report(
                args.input,
                args.out,
                task_reward_key=args.task_reward_key,
                num_generations=args.num_generations,
                skip_invalid=args.skip_invalid,
            )
        elif args.adapter == "trl-native":
            if args.skip_invalid:
                raise ValueError(
                    "--skip-invalid is not supported for native TRL logs: dropping rows "
                    "would invalidate group reconstruction."
                )
            if args.mapping is not None:
                raise ValueError(
                    "--mapping belongs to the generic adapter; native TRL uses the "
                    "explicit reward columns present in the log."
                )
            result = convert_trl_native_with_report(
                args.input,
                args.out,
                task_reward_key=args.task_reward_key,
                num_generations=args.num_generations,
                aux_reward_weights=_parse_aux_reward_weights(args.aux_reward_weight),
                trainer_version=args.trainer_version,
                provenance_path=args.native_provenance,
                sidecar_path=args.group_sidecar,
                allow_partial_native=args.allow_partial_native,
            )
        elif args.adapter == "verl-rollout":
            if args.skip_invalid:
                raise ValueError(
                    "--skip-invalid is not supported for verl rollout dumps: dropping "
                    "rows would invalidate group reconstruction."
                )
            if args.mapping is not None or args.aux_reward_weight:
                raise ValueError(
                    "verl v0.10.0 rollout dumps provide one score only; mapping and "
                    "auxiliary reward weights are not supported."
                )
            if args.native_provenance is not None or args.group_sidecar is not None:
                raise ValueError(
                    "--native-provenance/--group-sidecar are TRL-native options and do not "
                    "apply to verl rollout dumps."
                )
            if args.num_generations is None:
                raise ValueError("--adapter verl-rollout requires --num-generations.")
            result = convert_verl_rollout_jsonl_with_report(
                args.input,
                args.out,
                num_generations=args.num_generations,
                trainer_version=args.trainer_version,
            )
        else:
            if args.native_provenance is not None or args.group_sidecar is not None:
                raise ValueError(
                    "--native-provenance and --group-sidecar apply only to --adapter trl-native."
                )
            result = convert_generic_jsonl_with_report(
                args.input,
                args.out,
                mapping=args.mapping,
                skip_invalid=args.skip_invalid,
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

    report = result.report
    if args.conversion_report is not None:
        target = Path(args.conversion_report)
        atomic_write_text(
            target,
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n",
        )
    mapping_label = report.task_reward_key or "total-only/unavailable"
    print(
        f"Converted {len(result.records)} records from {report.source_records} source rows to "
        f"{args.out} "
        f"(skipped={report.skipped_records}, task_reward_mapping={mapping_label}, "
        f"mapping_source={report.task_reward_key_source})."
    )
    for warning in report.warnings:
        location = f"line {warning.line_number}" if warning.line_number is not None else "input"
        field = f" [{warning.field_path}]" if warning.field_path else ""
        print(f"warning [{warning.code}] {location}{field}: {warning.message}", file=sys.stderr)
    return 0


def _cmd_audit_advantages(args: argparse.Namespace) -> int:
    try:
        ensure_safe_output_paths(
            [("rollout input", args.rollouts)],
            {"--out": args.out, "--json": args.json_out},
        )
        records, input_lines = load_rollouts_with_locations(args.rollouts)
        config = AdvantageAuditConfig(
            eps=args.eps,
            std_ddof=args.std_ddof,
            tolerance=args.tolerance,
            normalization=args.normalization,
            config_source="cli:audit-advantages",
        )
        report = audit_logged_advantages(
            records,
            config=config,
            source_file=Path(args.rollouts),
            input_lines=input_lines,
        )
        markdown = write_advantage_audit(
            report,
            md_path=args.out,
            json_path=args.json_out,
            protected_inputs=[("rollout input", args.rollouts)],
        )
    except (FileNotFoundError, RolloutValidationError, ValueError, OverflowError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.out is None:
        print(markdown, end="")
    return 0 if report.passed is True else 1


def _named_cli_pairs(items: Sequence[str], option: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"{option} must be LABEL=VALUE, got {item!r}.")
        label, value = item.split("=", 1)
        if not label.strip() or not value:
            raise ValueError(f"{option} requires a non-empty label and value: {item!r}.")
        pairs.append((label, value))
    return pairs


def _cmd_visualize(args: argparse.Namespace) -> int:
    try:
        entries: list[tuple[str, Path]] = []
        for index, raw_path in enumerate(args.rollouts):
            path = Path(raw_path)
            entries.append((path.stem or f"Experiment {index + 1}", path))
        entries.extend(
            (label, Path(path)) for label, path in _named_cli_pairs(args.experiment, "--experiment")
        )
        if not entries:
            raise ValueError(
                "visualize requires at least one rollout file or --experiment LABEL=PATH."
            )
        labels = [label for label, _ in entries]
        if len(set(labels)) != len(labels):
            raise ValueError("Experiment labels must be unique.")
        normalization_overrides: dict[str, str] = {}
        for label, mode in _named_cli_pairs(
            args.experiment_normalization, "--experiment-normalization"
        ):
            if label in normalization_overrides:
                raise ValueError(f"Duplicate normalization override for {label!r}.")
            if label not in labels:
                raise ValueError(f"Normalization override refers to unknown experiment {label!r}.")
            normalization_overrides[label] = mode
        conversion_paths = dict(_named_cli_pairs(args.conversion_report, "--conversion-report"))
        unknown_conversion = set(conversion_paths) - set(labels)
        if unknown_conversion:
            raise ValueError(
                "Conversion reports refer to unknown experiment labels: "
                f"{sorted(unknown_conversion)}."
            )
        case_labels: dict[str, str] = {}
        for name, spec in _named_cli_pairs(args.case_label, "--case-label"):
            if name in case_labels:
                raise ValueError(f"Duplicate case label {name!r}.")
            case_labels[name] = spec
        case_experiments: dict[str, str] = {}
        for name, experiment_label in _named_cli_pairs(args.case_experiment, "--case-experiment"):
            if name in case_experiments:
                raise ValueError(f"Duplicate case experiment scope for {name!r}.")
            if name not in case_labels:
                raise ValueError(f"--case-experiment refers to unknown case label {name!r}.")
            case_experiments[name] = experiment_label
        experiments: list[WorkbenchExperiment] = []
        for label, path in entries:
            records = load_rollouts(path)
            conversion_provenance = None
            if label in conversion_paths:
                conversion_payload = strict_json_loads(
                    Path(conversion_paths[label]).read_text(encoding="utf-8")
                )
                if not isinstance(conversion_payload, dict):
                    raise ValueError(f"Conversion report for {label!r} must be a JSON object.")
                provenance = conversion_payload.get("provenance")
                conversion_provenance = provenance if isinstance(provenance, dict) else None
            experiments.append(
                WorkbenchExperiment(
                    label=label,
                    records=records,
                    normalization=normalization_overrides.get(label, args.normalization),
                    eps=args.eps,
                    std_ddof=args.std_ddof,
                    tolerance=args.tolerance,
                    config_source="cli:visualize",
                    source_name=path.name,
                    conversion_provenance=conversion_provenance,
                )
            )
        policy_report = None
        if args.policy_report is not None:
            payload = strict_json_loads(Path(args.policy_report).read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("--policy-report must contain a JSON object.")
            policy_report = payload
        protected_inputs: list[tuple[str, object]] = []
        for index, (label, path) in enumerate(entries):
            option = "--experiment" if index >= len(args.rollouts) else "rollout input"
            protected_inputs.append((f"{option} {label}", path))
        for label, raw in _named_cli_pairs(args.conversion_report, "--conversion-report"):
            protected_inputs.append((f"--conversion-report {label}", raw))
        if args.policy_report is not None:
            protected_inputs.append(("--policy-report", args.policy_report))
        # Checkpoint every visible input before loading or writing any report.
        ensure_safe_output_paths(protected_inputs, {"--out": args.out, "--json": args.json_out})
        limits = WorkbenchLimits(
            max_detail_groups=args.max_detail_groups,
            max_candidates_per_group=args.max_candidates_per_group,
            max_policy_samples=args.max_policy_samples,
            max_source_lines_per_issue=args.max_source_lines_per_issue,
            histogram_bins=args.histogram_bins,
        )
        data = build_workbench_data(
            experiments,
            eps=args.eps,
            std_ddof=args.std_ddof,
            tolerance=args.tolerance,
            include_samples=args.include_samples,
            sample_experiments=args.sample_experiment,
            case_labels=case_labels,
            case_experiments=case_experiments,
            policy_report=policy_report,
            policy_source_name=(
                None if args.policy_report is None else Path(args.policy_report).name
            ),
            limits=limits,
            title=args.title,
            config_source="cli:visualize",
        )
        target = export_workbench_html(
            data,
            args.out,
            json_path=args.json_out,
            protected_inputs=protected_inputs,
        )
    except (
        OSError,
        RolloutValidationError,
        ValueError,
        TypeError,
        OverflowError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(
        f"Wrote offline workbench {target} ({target.stat().st_size} bytes, "
        f"{len(data['experiments'])} experiment(s), {data['version']})."
    )
    for experiment in data["experiments"]:
        print(
            f"  {experiment['id']}: {experiment['label']} "
            f"· {experiment['overview']['total_records']} records · "
            f"{experiment['groups_displayed']}/{experiment['groups_total']} groups embedded "
            f"· {experiment['health']['status']}"
        )
    print(
        "Privacy: "
        + (
            "bounded sanitized samples explicitly enabled"
            if data["privacy"]["include_samples"]
            else "prompt/response text hidden by default"
        )
        + "; absolute paths are not embedded."
    )
    return 0


def _cmd_stream(args: argparse.Namespace) -> int:
    protected_inputs = [(f"shard {index + 1}", path) for index, path in enumerate(args.inputs)]
    try:
        ensure_safe_output_paths(
            protected_inputs,
            {"--out": args.out, "--json": args.json_out},
        )
    except (ValueError, TypeError, OSError):
        print(
            "error[stream_output_conflict]: --out or --json conflicts with a protected "
            "input or another output; no files were written.",
            file=sys.stderr,
        )
        return STREAM_EXIT_STRUCTURE
    try:
        if args.expected_shards is not None and args.expected_shards < 1:
            raise ValueError("--expected-shards must be at least 1.")
        case_labels: dict[str, str] = {}
        try:
            raw_pairs = _named_cli_pairs(args.case_label, "--case-label")
        except ValueError:
            raise ValueError("--case-label must be NAME=GROUP or NAME=STEP:GROUP.") from None
        for name, spec in raw_pairs:
            if name in case_labels:
                raise ValueError("Duplicate --case-label name.")
            case_labels[name] = spec
        config = StreamingConfig(
            normalization=args.normalization,
            eps=args.eps,
            std_ddof=args.std_ddof,
            tolerance=args.tolerance,
            task_success_threshold=args.task_success_threshold,
            std_tol=args.std_tol,
            config_source="cli:stream",
        )
        limits = StreamingLimits(
            max_detail_groups=args.max_detail_groups,
            max_candidates_per_group=args.max_candidates_per_group,
            max_source_lines_per_group=args.max_source_lines_per_group,
            max_group_records_in_memory=args.max_group_records_in_memory,
            max_batch_records=args.max_batch_records,
            max_temp_bytes=args.max_temp_mib * 1024 * 1024,
        )
    except (ValueError, TypeError, OverflowError) as exc:
        message = str(exc)
        print(f"error[stream_parameters]: {message}", file=sys.stderr)
        return STREAM_EXIT_USAGE
    try:
        data = stream_rollouts(
            args.inputs,
            config=config,
            limits=limits,
            case_labels=case_labels,
            include_samples=args.include_samples,
            expected_shards=args.expected_shards,
            title=args.title,
            temp_dir=args.temp_dir,
            fail_on=args.fail_on,
            strict_integrity=args.strict_integrity,
        )
    except OSError:
        print(
            "error[stream_io]: unable to read an input shard or use its temporary "
            "directory; no report was written.",
            file=sys.stderr,
        )
        return STREAM_EXIT_IO
    except (
        RolloutValidationError,
        ValueError,
        TypeError,
        OverflowError,
    ) as exc:
        print(f"error[stream_structure]: {exc}", file=sys.stderr)
        return STREAM_EXIT_STRUCTURE
    try:
        target = export_stream_report(
            data,
            args.out,
            json_path=args.json_out,
            protected_inputs=protected_inputs,
        )
    except (ValueError, TypeError):
        print(
            "error[stream_output_conflict]: --out or --json conflicts with a protected "
            "input or another output; no report was written by this export step.",
            file=sys.stderr,
        )
        return STREAM_EXIT_STRUCTURE
    except OSError:
        print(
            "error[stream_io]: unable to write the requested report; inspect existing "
            "output files before retrying.",
            file=sys.stderr,
        )
        return STREAM_EXIT_IO
    audit = data["audit"]
    print(
        f"Wrote streaming report {target} "
        f"({target.stat().st_size} bytes, VeriRL {data['version']})."
    )
    print(
        f"  {data['total_records']} records · {data['total_groups']} groups · "
        f"{data['num_steps']} steps · audit {audit['verdict']} · "
        f"integrity {data['integrity']['status']} · "
        f"{data['groups_displayed']}/{data['total_groups']} groups embedded"
    )
    if data["integrity"]["status"] != "verified":
        print(
            "  Integrity reasons: " + (", ".join(data["integrity"]["reasons"]) or "none recorded")
        )
    print(
        "Privacy: "
        + (
            "bounded sanitized samples explicitly enabled"
            if data["privacy"]["include_samples"]
            else "prompt/response text hidden by default"
        )
    )
    gate = data["gates"]
    if gate["status"] != "not_requested":
        reasons = ", ".join(gate["reasons"]) or "none"
        print(
            f"  CI gate: {gate['status']} · code {gate['exit_code']} · "
            f"fail_on={gate['fail_on']} · strict_integrity={gate['strict_integrity']} · "
            f"reasons={reasons}"
        )
        if gate["status"] == "failed":
            print("  Report was persisted before the gate exit code was returned.")
    else:
        print("  CI gate: not requested (compatibility default).")
    return int(gate["exit_code"])


def _cmd_quickstart(args: argparse.Namespace) -> int:
    try:
        manifest = write_quickstart(args.out_dir)
    except ValueError as exc:
        print(f"error[quickstart_target]: {exc}", file=sys.stderr)
        return 2
    except OSError:
        print(
            "error[quickstart_io]: unable to create the requested quickstart directory or files.",
            file=sys.stderr,
        )
        return 4
    print(
        f"Wrote VeriRL {manifest['version']} synthetic quickstart to {args.out_dir} "
        f"({len(manifest['inputs'])} inputs, {len(manifest['reports'])} offline reports)."
    )
    for report in manifest["reports"]:
        print(
            f"  {report['html']}: audit {report['audit_verdict']} · integrity "
            f"{report['integrity_status']} · gate {report['gate_status']} "
            f"(exit {report['gate_exit_code']}) · group {report['example_group_id']}"
        )
    print("  Open index.html, or inspect a report's group/candidate source line fields.")
    print("  All rows are explicitly synthetic; no server or network is needed.")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    try:
        protected_inputs = [("predictions input", args.predictions), ("tasks input", args.tasks)]
        ensure_safe_output_paths(
            protected_inputs,
            {
                "--out-report": args.out_report,
                "--json": args.json_out,
                "--out-rollouts": args.out_rollouts,
            },
        )
        tasks = load_task_examples(args.tasks)
        predictions = load_predictions(args.predictions)
        capabilities = get_plugin_capabilities(args.task)
        if args.strict_verifier:
            strict_value: bool | None = True
        elif capabilities.declared and capabilities.supports_strict_verifier:
            # Preserve the historical CLI default (weak verifier) for capable plugins.
            strict_value = False
        else:
            strict_value = None
        verifier = build_verifier(
            args.task,
            recipe=args.recipe,
            strict_verifier=strict_value,
        )
        evaluator = get_evaluator(args.task)
        summary, rollouts = evaluate_predictions(tasks, predictions, verifier, evaluator)
        if args.out_rollouts is not None:
            dump_rollouts(
                rollouts,
                args.out_rollouts,
                protected_inputs=protected_inputs,
            )
        markdown = write_eval_report(
            summary,
            md_path=args.out_report,
            json_path=args.json_out,
            protected_inputs=protected_inputs,
        )
    except (FileNotFoundError, KeyError, RolloutValidationError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.out_report is None:
        print(markdown, end="")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    try:
        from verirl.train_runner import run_training_from_config

        summary = run_training_from_config(args.config)
    except (
        FileNotFoundError,
        ImportError,
        KeyError,
        RolloutValidationError,
        ValueError,
        TypeError,
        yaml.YAMLError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    algo = summary.get("algorithm", "unknown")
    steps = summary.get("total_steps", 0)
    out_dir = summary.get("output_dir", "")
    elapsed = summary.get("elapsed_sec", 0.0)
    extra = ""
    if "peak_vram_mib" in summary:
        extra += f" | peak_vram={summary['peak_vram_mib']:.1f} MiB"
    if summary.get("rollouts_path"):
        extra += f" | rollouts={summary['rollouts_path']}"
    print(
        f"Completed {algo.upper()} training: steps={steps}, elapsed={elapsed:.2f}s"
        f"{extra} -> {out_dir}"
    )
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    protected_inputs: list[tuple[str, object]] = [("run input", run) for run in args.runs]
    if args.tasks is not None:
        protected_inputs.append(("tasks input", args.tasks))
    for label, value in (
        ("mapping file", args.mapping),
        ("baseline mapping", args.baseline_mapping),
        ("candidate mapping", args.candidate_mapping),
    ):
        if value is not None:
            protected_inputs.append((label, value))
    try:
        ensure_safe_output_paths(
            protected_inputs,
            {"--out": args.out, "--json": args.json_out},
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.analysis == "policy":
        return _cmd_compare_policy(args)
    try:
        report = compare_runs(args.runs, names=args.names)
        markdown = write_compare_report(
            report,
            md_path=args.out,
            json_path=args.json_out,
            protected_inputs=protected_inputs,
        )
    except (
        FileNotFoundError,
        RolloutValidationError,
        ValueError,
        TypeError,
        json.JSONDecodeError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.out is None:
        print(markdown, end="")
    return 0


def _cmd_compare_policy(args: argparse.Namespace) -> int:
    try:
        if len(args.runs) != 2:
            raise ValueError(
                "Policy comparison requires exactly two inputs: baseline and candidate."
            )
        if args.names is not None and len(args.names) != 2:
            raise ValueError("--names must provide exactly two labels in policy mode.")
        if args.task is not None and args.tasks is None:
            raise ValueError("--task requires --tasks in policy mode.")
        tasks = None
        evaluator = None
        if args.tasks is not None:
            tasks = load_task_examples(args.tasks)
            if args.task is None:
                raise ValueError(
                    "Bare-prediction scoring requires --task together with --tasks; otherwise "
                    "map an explicit boolean 'correct' or numeric 'score' field."
                )
            evaluator = get_evaluator(args.task)
        baseline_mapping = args.baseline_mapping or args.mapping
        candidate_mapping = args.candidate_mapping or args.mapping
        config = PolicyCompareConfig(
            allow_partial=args.allow_partial,
            pair_by_candidate_id=args.pair_by_candidate_id,
            bootstrap_resamples=args.bootstrap,
            bootstrap_seed=args.bootstrap_seed,
            max_samples_per_bucket=args.max_samples,
            scope_note=args.scope_note,
        )
        baseline_name = args.names[0] if args.names is not None else None
        candidate_name = args.names[1] if args.names is not None else None
        comparison = compare_policy_files(
            args.runs[0],
            args.runs[1],
            baseline_mapping=baseline_mapping,
            candidate_mapping=candidate_mapping,
            baseline_name=baseline_name,
            candidate_name=candidate_name,
            dataset=args.dataset,
            tasks=tasks,
            evaluator=evaluator,
            score_threshold=args.score_threshold,
            config=config,
        )
        markdown = write_policy_comparison(
            comparison,
            md_path=args.out,
            json_path=args.json_out,
            protected_inputs=[("run input", run) for run in args.runs]
            + ([("tasks input", args.tasks)] if args.tasks is not None else []),
        )
    except (
        FileNotFoundError,
        RolloutValidationError,
        ValueError,
        json.JSONDecodeError,
        yaml.YAMLError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.out is None:
        print(markdown, end="")
    return 0


def _cmd_plugins() -> int:
    rows = [
        "| Task | Recipes | Strict verifier | Default recipe | Default strict | "
        "Scenario aggregator |",
        "|---|---|---|---:|---:|---|",
    ]
    for capabilities in list_plugin_capabilities():
        if not capabilities.declared:
            continue
        rows.append(
            f"| `{capabilities.name}` | {', '.join(capabilities.recipes)} | "
            f"{capabilities.supports_strict_verifier} | "
            f"{capabilities.default_recipe or '—'} | "
            f"{capabilities.default_strict_verifier} | "
            f"{'plugin-provided' if get_aggregator(capabilities.name) else 'generic'} |"
        )
    print("\n".join(rows))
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

    if args.command == "audit-advantages":
        return _cmd_audit_advantages(args)

    if args.command == "visualize":
        return _cmd_visualize(args)

    if args.command == "stream":
        return _cmd_stream(args)

    if args.command == "quickstart":
        return _cmd_quickstart(args)

    if args.command == "eval":
        return _cmd_eval(args)

    if args.command == "train":
        return _cmd_train(args)

    if args.command == "compare":
        return _cmd_compare(args)

    if args.command == "plugins":
        return _cmd_plugins()

    raise NotImplementedError(
        f"Command '{args.command}' is scheduled in docs/ROADMAP.md and not implemented yet."
    )


if __name__ == "__main__":
    raise SystemExit(main())
