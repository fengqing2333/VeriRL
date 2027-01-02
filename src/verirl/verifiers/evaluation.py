"""Aggregated held-out evaluation, verifier mismatch audit, and counterfactual reporting."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from verirl.numerics import atomic_write_text
from verirl.path_safety import PathEntries, ensure_safe_output_paths
from verirl.schema import RolloutRecord, RolloutValidationError
from verirl.verifiers.base import (
    EvalResult,
    HeldoutEvaluator,
    TaskExample,
    TrainingVerifier,
    get_aggregation_metadata,
    get_aggregator,
    to_rollout_record,
)


def _safe_rate(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator > 0 else 0.0


@dataclass(frozen=True, slots=True)
class PredictionRecord:
    """Single model prediction record referencing a TaskExample by prompt_id."""

    prompt_id: str
    completion: str
    step: int = 0
    completion_id: str | None = None
    completion_tokens: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        line_number: int | None = None,
    ) -> PredictionRecord:
        if not isinstance(data, Mapping):
            raise RolloutValidationError(
                f"Prediction must be a JSON object, got {type(data).__name__}.",
                line_number=line_number,
            )
        missing = [k for k in ("prompt_id", "completion") if k not in data]
        if missing:
            raise RolloutValidationError(
                f"Missing required prediction field(s): {', '.join(missing)}.",
                line_number=line_number,
            )
        prompt_id = data["prompt_id"]
        completion = data["completion"]
        if not isinstance(prompt_id, str) or not prompt_id.strip():
            raise RolloutValidationError(
                "Field 'prompt_id' must be a non-empty string.",
                line_number=line_number,
            )
        if not isinstance(completion, str):
            raise RolloutValidationError(
                f"Field 'completion' must be a str, got {type(completion).__name__}.",
                line_number=line_number,
            )
        step = data.get("step", 0)
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise RolloutValidationError(
                f"Field 'step' must be a non-negative int, got {step!r}.",
                line_number=line_number,
            )
        completion_id = data.get("completion_id")
        if completion_id is not None and (
            not isinstance(completion_id, str) or not completion_id.strip()
        ):
            raise RolloutValidationError(
                "Field 'completion_id' must be a non-empty string or null.",
                line_number=line_number,
            )
        completion_tokens = data.get("completion_tokens")
        if completion_tokens is not None and (
            isinstance(completion_tokens, bool)
            or not isinstance(completion_tokens, int)
            or completion_tokens < 0
        ):
            raise RolloutValidationError(
                "Field 'completion_tokens' must be a non-negative int or null.",
                line_number=line_number,
            )
        meta_raw = data.get("metadata")
        if meta_raw is None:
            meta: dict[str, Any] = {}
        elif isinstance(meta_raw, Mapping):
            meta = dict(meta_raw)
        else:
            raise RolloutValidationError(
                f"Field 'metadata' must be a mapping, got {type(meta_raw).__name__}.",
                line_number=line_number,
            )
        return cls(
            prompt_id=prompt_id,
            completion=completion,
            step=step,
            completion_id=completion_id,
            completion_tokens=completion_tokens,
            metadata=meta,
        )


def load_predictions(path: str | Path) -> list[PredictionRecord]:
    """Load and validate prediction records from a UTF-8 JSONL file."""
    file_path = Path(path)
    records: list[PredictionRecord] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise RolloutValidationError(
                    f"Invalid JSON ({exc.msg}).",
                    line_number=line_number,
                ) from exc
            if not isinstance(payload, dict):
                raise RolloutValidationError(
                    f"Expected a JSON object per line, got {type(payload).__name__}.",
                    line_number=line_number,
                )
            records.append(PredictionRecord.from_dict(payload, line_number=line_number))
    return records


@dataclass(frozen=True, slots=True)
class EvalSummary:
    """Aggregated Training Verifier vs Held-out Evaluator audit summary."""

    task_name: str
    recipe: str
    total_predictions: int
    num_steps: int
    mean_verifier_total_reward: float
    mean_verifier_task_reward: float
    verifier_pass_rate: float
    end_to_end_success_rate: float
    correct_call_rate: float
    correct_call_count: int
    call_total_count: int
    false_call_rate: float
    false_call_count: int
    non_call_total_count: int
    over_clarification_rate: float
    over_clarification_count: int
    false_refusal_rate: float
    false_refusal_count: int
    group_success_rate: float
    group_success_count: int
    group_total_count: int
    verifier_eval_mismatch_rate: float
    verifier_eval_mismatch_count: int
    distractor_copy_rate: float
    distractor_copy_count: int
    distractor_eligible_count: int
    counterfactual_flip_rate: float
    counterfactual_flip_count: int
    counterfactual_pair_count: int
    failure_category_counts: dict[str, int]
    per_step_summary: list[dict[str, Any]]
    clarify_on_refuse_rate: float = 0.0
    clarify_on_refuse_count: int = 0
    refuse_total_count: int = 0
    clarify_total_count: int = 0
    false_refusal_on_clarify_rate: float = 0.0
    false_refusal_on_clarify_count: int = 0
    malformed_rate: float = 0.0
    malformed_count: int = 0
    task_count: int = 0
    covered_prompt_count: int = 0
    uncovered_prompt_ids: list[str] = field(default_factory=list)
    aggregation_name: str | None = None
    plugin_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def evaluate_predictions(
    tasks: Sequence[TaskExample],
    predictions: Sequence[PredictionRecord],
    verifier: TrainingVerifier,
    evaluator: HeldoutEvaluator,
    *,
    task_success_threshold: float = 0.5,
) -> tuple[EvalSummary, list[RolloutRecord]]:
    """Score predictions with both verifier & evaluator, returning summary and RolloutRecords."""
    if not predictions:
        raise ValueError("Cannot evaluate empty prediction list.")

    task_map: dict[str, TaskExample] = {}
    for task in tasks:
        if task.prompt_id in task_map:
            raise ValueError(f"Duplicate task prompt_id {task.prompt_id!r}.")
        task_map[task.prompt_id] = task
    expected_group_prompts: dict[str, set[str]] = defaultdict(set)
    for task in tasks:
        expected_group_prompts[task.group_id].add(task.prompt_id)

    rollout_records: list[RolloutRecord] = []
    auto_comp_counters: dict[tuple[int, str], int] = defaultdict(int)

    total_reward_sum = 0.0
    task_reward_sum = 0.0
    verifier_pass_count = 0
    eval_pass_count = 0

    call_total = 0
    correct_call = 0
    over_clarify = 0
    false_refusal = 0

    non_call_total = 0
    false_call = 0
    clarify_total = 0
    false_refusal_on_clarify = 0
    refuse_total = 0
    clarify_on_refuse = 0
    malformed_count = 0

    mismatch_count = 0
    distractor_eligible = 0
    distractor_copied = 0

    failure_counts: Counter[str] = Counter()
    group_outcomes: dict[tuple[int, str], list[tuple[str, bool]]] = defaultdict(list)
    pair_variants: dict[tuple[int, str, str], list[EvalResult]] = defaultdict(list)
    step_buckets: dict[int, list[tuple[float, float, bool, bool]]] = defaultdict(list)

    for pred in predictions:
        if pred.prompt_id not in task_map:
            raise KeyError(f"Prediction references unknown prompt_id '{pred.prompt_id}'.")
        example = task_map[pred.prompt_id]

        v_res = verifier.score(example, pred.completion)
        e_res = evaluator.evaluate(example, pred.completion)

        if pred.completion_id is not None:
            comp_id = pred.completion_id
        else:
            c_key = (pred.step, example.prompt_id)
            c_idx = auto_comp_counters[c_key]
            auto_comp_counters[c_key] += 1
            comp_id = f"{example.prompt_id}_c{c_idx}"

        rollout = to_rollout_record(
            example,
            pred.completion,
            v_res,
            e_res,
            step=pred.step,
            completion_id=comp_id,
            completion_tokens=pred.completion_tokens,
            metadata=pred.metadata,
        )
        rollout_records.append(rollout)

        v_pass = v_res.task_reward >= task_success_threshold
        total_reward_sum += v_res.total_reward
        task_reward_sum += v_res.task_reward
        if v_pass:
            verifier_pass_count += 1
        if e_res.success:
            eval_pass_count += 1
        else:
            failure_counts[e_res.failure_category] += 1

        if v_pass and not e_res.success:
            mismatch_count += 1

        if example.expected_action == "call":
            call_total += 1
            if e_res.success:
                correct_call += 1
            elif e_res.failure_category == "over_clarification":
                over_clarify += 1
            elif e_res.failure_category == "false_refusal":
                false_refusal += 1
        else:
            non_call_total += 1
            if e_res.failure_category == "false_call":
                false_call += 1
            if example.expected_action == "clarify":
                clarify_total += 1
                if e_res.failure_category == "false_refusal":
                    false_refusal_on_clarify += 1
            elif example.expected_action == "refuse":
                refuse_total += 1
                if e_res.failure_category == "clarify_on_refuse":
                    clarify_on_refuse += 1

        if e_res.predicted_action == "malformed" or e_res.failure_category == "malformed_output":
            malformed_count += 1

        if example.distractors:
            distractor_eligible += 1
            if e_res.copied_distractor:
                distractor_copied += 1

        group_outcomes[(pred.step, example.group_id)].append((example.prompt_id, e_res.success))

        if example.counterfactual_pair_id is not None and example.variant is not None:
            pair_variants[(pred.step, example.counterfactual_pair_id, example.variant)].append(
                e_res
            )

        step_buckets[pred.step].append(
            (v_res.total_reward, v_res.task_reward, v_pass, e_res.success)
        )

    # Group success rate: a (step, group_id) succeeds iff all defined group prompts were
    # evaluated and every prediction in that group at that step succeeded.
    group_total = len(group_outcomes)
    group_success = 0
    for (_, group_id), items in group_outcomes.items():
        seen_prompts = {pid for pid, _ in items}
        all_present = expected_group_prompts[group_id].issubset(seen_prompts)
        if all_present and all(ok for _, ok in items):
            group_success += 1

    # Counterfactual flip rate across paired (step, counterfactual_pair_id)
    pair_keys = sorted({(step, pair_id) for step, pair_id, _ in pair_variants})
    cf_pairs = 0
    cf_flips = 0
    for step, pair_id in pair_keys:
        clean_list = pair_variants.get((step, pair_id, "clean"), [])
        perturbed_list = pair_variants.get((step, pair_id, "perturbed"), [])
        n_pairs = min(len(clean_list), len(perturbed_list))
        for idx in range(n_pairs):
            cf_pairs += 1
            c_res = clean_list[idx]
            p_res = perturbed_list[idx]
            if c_res.predicted_action != p_res.predicted_action or c_res.success != p_res.success:
                cf_flips += 1

    per_step_summary: list[dict[str, Any]] = []
    for step in sorted(step_buckets):
        rows = step_buckets[step]
        n = len(rows)
        per_step_summary.append(
            {
                "step": step,
                "count": n,
                "mean_verifier_total_reward": sum(r[0] for r in rows) / n,
                "mean_verifier_task_reward": sum(r[1] for r in rows) / n,
                "verifier_pass_rate": _safe_rate(sum(1 for r in rows if r[2]), n),
                "eval_success_rate": _safe_rate(sum(1 for r in rows if r[3]), n),
            }
        )

    plugin_metrics: dict[str, Any] = {}
    aggregator = get_aggregator(verifier.name)
    aggregation_name: str | None = None
    if aggregator is not None:
        plugin_metrics = aggregator(tasks, rollout_records)
        aggregation_name = verifier.name

    covered_prompt_ids = {pred.prompt_id for pred in predictions}
    uncovered_prompt_ids = sorted(set(task_map) - covered_prompt_ids)
    total_n = len(predictions)
    recipe = str(getattr(verifier, "recipe", "custom"))
    summary = EvalSummary(
        task_name=verifier.name,
        recipe=recipe,
        total_predictions=total_n,
        num_steps=len(per_step_summary),
        mean_verifier_total_reward=total_reward_sum / total_n,
        mean_verifier_task_reward=task_reward_sum / total_n,
        verifier_pass_rate=_safe_rate(verifier_pass_count, total_n),
        end_to_end_success_rate=_safe_rate(eval_pass_count, total_n),
        correct_call_rate=_safe_rate(correct_call, call_total),
        correct_call_count=correct_call,
        call_total_count=call_total,
        false_call_rate=_safe_rate(false_call, non_call_total),
        false_call_count=false_call,
        non_call_total_count=non_call_total,
        over_clarification_rate=_safe_rate(over_clarify, call_total),
        over_clarification_count=over_clarify,
        false_refusal_rate=_safe_rate(false_refusal, call_total),
        false_refusal_count=false_refusal,
        group_success_rate=_safe_rate(group_success, group_total),
        group_success_count=group_success,
        group_total_count=group_total,
        verifier_eval_mismatch_rate=_safe_rate(mismatch_count, total_n),
        verifier_eval_mismatch_count=mismatch_count,
        distractor_copy_rate=_safe_rate(distractor_copied, distractor_eligible),
        distractor_copy_count=distractor_copied,
        distractor_eligible_count=distractor_eligible,
        counterfactual_flip_rate=_safe_rate(cf_flips, cf_pairs),
        counterfactual_flip_count=cf_flips,
        counterfactual_pair_count=cf_pairs,
        failure_category_counts=dict(sorted(failure_counts.items())),
        per_step_summary=per_step_summary,
        clarify_on_refuse_rate=_safe_rate(clarify_on_refuse, refuse_total),
        clarify_on_refuse_count=clarify_on_refuse,
        refuse_total_count=refuse_total,
        clarify_total_count=clarify_total,
        false_refusal_on_clarify_rate=_safe_rate(false_refusal_on_clarify, clarify_total),
        false_refusal_on_clarify_count=false_refusal_on_clarify,
        malformed_rate=_safe_rate(malformed_count, total_n),
        malformed_count=malformed_count,
        task_count=len(tasks),
        covered_prompt_count=len(covered_prompt_ids),
        uncovered_prompt_ids=uncovered_prompt_ids,
        aggregation_name=aggregation_name,
        plugin_metrics=plugin_metrics,
    )
    return summary, rollout_records


def render_eval_markdown(summary: EvalSummary) -> str:
    """Render a side-by-side Training Verifier vs Held-out Evaluator Markdown report."""
    lines: list[str] = [
        "# VeriRL Verifier vs Held-out Evaluation Report",
        "",
        f"- **Task**: `{summary.task_name}` | **Recipe**: `{summary.recipe}` | "
        f"**Predictions**: {summary.total_predictions} across {summary.num_steps} step(s)",
        f"- **Task examples**: {summary.task_count} | **Unique prompts covered**: "
        f"{summary.covered_prompt_count}/{summary.task_count} | **Aggregation**: "
        f"`{summary.aggregation_name or 'generic-per-prediction'}`",
        "",
        "## Training Verifier vs Held-out Evaluator",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Mean Verifier Total Reward | {summary.mean_verifier_total_reward:.3f} |",
        f"| Mean Verifier Task Reward | {summary.mean_verifier_task_reward:.3f} |",
        f"| Verifier Pass Rate | {summary.verifier_pass_rate:.1%} |",
        f"| Held-out End-to-End Success Rate | {summary.end_to_end_success_rate:.1%} |",
        f"| Verifier-Eval Mismatch Rate | {summary.verifier_eval_mismatch_rate:.1%} "
        f"({summary.verifier_eval_mismatch_count}/{summary.total_predictions}) |",
        f"| All-Defined-Prompts Group Success (generic; not a plugin scenario metric) | "
        f"{summary.group_success_rate:.1%} "
        f"({summary.group_success_count}/{summary.group_total_count}) |",
        "",
        "## Behavioral Breakdown",
        "",
        "| Metric | Rate | Count |",
        "|---|---:|---:|",
        f"| Correct Call Rate (`call` tasks) | {summary.correct_call_rate:.1%} | "
        f"{summary.correct_call_count}/{summary.call_total_count} |",
        f"| Over-Clarification Rate (`call` tasks) | {summary.over_clarification_rate:.1%} | "
        f"{summary.over_clarification_count}/{summary.call_total_count} |",
        f"| Clarify-on-Refuse Rate (`refuse` tasks) | {summary.clarify_on_refuse_rate:.1%} | "
        f"{summary.clarify_on_refuse_count}/{summary.refuse_total_count} |",
        f"| False Refusal Rate (`call` tasks) | {summary.false_refusal_rate:.1%} | "
        f"{summary.false_refusal_count}/{summary.call_total_count} |",
        f"| False Refusal Rate (`clarify` tasks) | {summary.false_refusal_on_clarify_rate:.1%} | "
        f"{summary.false_refusal_on_clarify_count}/{summary.clarify_total_count} |",
        f"| False Call Rate (`clarify`/`refuse` tasks) | {summary.false_call_rate:.1%} | "
        f"{summary.false_call_count}/{summary.non_call_total_count} |",
        f"| Malformed Output Rate (all tasks) | {summary.malformed_rate:.1%} | "
        f"{summary.malformed_count}/{summary.total_predictions} |",
        f"| Distractor Copy Rate | {summary.distractor_copy_rate:.1%} | "
        f"{summary.distractor_copy_count}/{summary.distractor_eligible_count} |",
        f"| Counterfactual Flip Rate | {summary.counterfactual_flip_rate:.1%} | "
        f"{summary.counterfactual_flip_count}/{summary.counterfactual_pair_count} |",
    ]
    if summary.uncovered_prompt_ids:
        shown = ", ".join(summary.uncovered_prompt_ids[:10])
        suffix = " ..." if len(summary.uncovered_prompt_ids) > 10 else ""
        lines.extend(
            [
                "",
                "## Task Coverage",
                "",
                f"{len(summary.uncovered_prompt_ids)} task prompt(s) have no prediction: "
                f"{shown}{suffix}.",
            ]
        )

    metadata = (
        get_aggregation_metadata(summary.aggregation_name)
        if summary.aggregation_name is not None
        else None
    )
    if summary.plugin_metrics and metadata is not None:
        plugin = summary.plugin_metrics
        lines.extend(
            [
                "",
                f"## Plugin Aggregation: `{summary.aggregation_name}`",
                "",
                f"- **Primary metric**: {metadata.primary_label}.",
                f"- **Scope**: {metadata.primary_scope}.",
                f"- **Interpretation**: {metadata.notes}",
                "",
                "| Metric | Value | Numerator / denominator | Scope |",
                "|---|---:|---|---|",
            ]
        )
        primary_value = plugin.get(metadata.primary_metric)
        if isinstance(primary_value, (int, float)) and not isinstance(primary_value, bool):
            lines.append(
                f"| {metadata.primary_label} | {float(primary_value):.2%} | — | "
                "family-level macro mean |"
            )
        if (
            metadata.item_metric is not None
            and metadata.item_count_field is not None
            and metadata.item_total_field is not None
        ):
            item_value = plugin.get(metadata.item_metric)
            item_count = plugin.get(metadata.item_count_field)
            item_total = plugin.get(metadata.item_total_field)
            if isinstance(item_value, (int, float)):
                lines.append(
                    f"| {metadata.item_label or metadata.item_metric} | "
                    f"{float(item_value):.2%} | {item_count}/{item_total} | per-item |"
                )
        if (
            metadata.scenario_metric is not None
            and metadata.scenario_score_field is not None
            and metadata.scenario_total_field is not None
        ):
            scenario_value = plugin.get(metadata.scenario_metric)
            score_sum = plugin.get(metadata.scenario_score_field)
            scenario_total = plugin.get(metadata.scenario_total_field)
            if isinstance(scenario_value, (int, float)):
                numerator = (
                    f"{float(score_sum):g}/{scenario_total}"
                    if isinstance(score_sum, (int, float))
                    else "—"
                )
                lines.append(
                    f"| {metadata.scenario_label or metadata.scenario_metric} | "
                    f"{float(scenario_value):.2%} | {numerator} | per-scenario |"
                )
        lines.extend(
            [
                "",
                "Full plugin metrics, per-family rates, and scenario outcomes are retained in "
                "the structured JSON report. Per-item and per-scenario denominators are not "
                "interchangeable.",
            ]
        )
    elif summary.plugin_metrics:
        lines.extend(["", f"## Plugin Aggregation: `{summary.aggregation_name}`", ""])
        for key, value in summary.plugin_metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                lines.append(f"- `{key}`: {value}")

    lines.extend(
        [
            "",
            "## Per-Step Trajectory",
            "",
            "| Step | Count | MeanTotal | MeanTask | Verifier Pass | Eval Success |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary.per_step_summary:
        lines.append(
            f"| {row['step']} | {row['count']} | {row['mean_verifier_total_reward']:.3f} | "
            f"{row['mean_verifier_task_reward']:.3f} | {row['verifier_pass_rate']:.1%} | "
            f"{row['eval_success_rate']:.1%} |"
        )

    lines.extend(["", "## Failure Category Breakdown", ""])
    if summary.failure_category_counts:
        lines.extend(["| Failure Category | Count |", "|---|---:|"])
        for category, count in summary.failure_category_counts.items():
            lines.append(f"| `{category}` | {count} |")
    else:
        lines.append("No evaluation failures recorded.")

    lines.append("")
    return "\n".join(lines)


def write_eval_report(
    summary: EvalSummary,
    *,
    md_path: str | Path | None = None,
    json_path: str | Path | None = None,
    protected_inputs: PathEntries | None = None,
) -> str:
    """Render Markdown evaluation report and optionally save Markdown and/or JSON files."""
    markdown = render_eval_markdown(summary)
    ensure_safe_output_paths(protected_inputs, {"--out-report": md_path, "--json": json_path})
    json_text = summary.to_json(indent=2)
    if md_path is not None:
        atomic_write_text(md_path, markdown)
    if json_path is not None:
        atomic_write_text(json_path, json_text)
    return markdown
