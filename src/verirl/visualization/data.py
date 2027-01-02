"""Build a bounded, privacy-aware backend model for the offline workbench.

All statistical summaries, comparative deltas, health decisions, histogram
bins, anomaly labels, and audit counts are computed here.  The browser only
renders or filters these supplied records; it does not infer missing metrics.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np

from verirl.diagnostics import (
    AdvantageAuditConfig,
    DiagnosticConfig,
    analyze_rollouts,
    audit_logged_advantages,
)
from verirl.diagnostics.advantages import validate_normalization
from verirl.numerics import finite_fsum, stable_mean
from verirl.schema import RolloutRecord
from verirl.visualization.sanitize import (
    sanitize_identifier_map,
    sanitize_label,
    sanitize_text,
)


@dataclass(frozen=True, slots=True)
class WorkbenchExperiment:
    """One loaded rollout set with explicit diagnostic configuration."""

    label: str
    records: Sequence[RolloutRecord]
    normalization: str = "group"
    eps: float | None = None
    std_ddof: int | None = None
    tolerance: float | None = None
    config_source: str = "api:workbench"
    source_name: str | None = None
    conversion_provenance: Mapping[str, Any] | None = None
    synthetic: bool | None = None


@dataclass(frozen=True, slots=True)
class WorkbenchLimits:
    """Explicit bounds for embedded details; aggregate statistics stay complete."""

    max_detail_groups: int = 500
    max_candidates_per_group: int = 50
    max_source_lines_per_issue: int = 80
    max_policy_samples: int = 12
    histogram_bins: int = 24

    def __post_init__(self) -> None:
        for name in (
            "max_detail_groups",
            "max_candidates_per_group",
            "max_source_lines_per_issue",
            "max_policy_samples",
            "histogram_bins",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")

    def to_dict(self) -> dict[str, int]:
        return {
            "max_detail_groups": self.max_detail_groups,
            "max_candidates_per_group": self.max_candidates_per_group,
            "max_source_lines_per_issue": self.max_source_lines_per_issue,
            "max_policy_samples": self.max_policy_samples,
            "histogram_bins": self.histogram_bins,
        }


def _number(value: Any) -> float | int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _sanitize_nested(value: Any) -> Any:
    """Defense-in-depth privacy sweep over every exported key and value."""
    if isinstance(value, str):
        return sanitize_text(value, max_chars=1_000_000)
    if isinstance(value, Mapping):
        displays = sanitize_identifier_map(value.keys(), max_chars=200)
        return {displays[str(key)]: _sanitize_nested(entry) for key, entry in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_nested(entry) for entry in value]
    return value


def _clean_counts(
    values: Mapping[str, float | int],
    displays: Mapping[str, str] | None = None,
) -> dict[str, float | int]:
    """Sanitize log category names while merging any redaction collision."""
    result: dict[str, float | int] = {}
    for key, value in values.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if isinstance(value, float) and not math.isfinite(value):
                continue
            label = (
                displays.get(str(key), sanitize_label(key, max_chars=100))
                if displays is not None
                else sanitize_label(key, max_chars=100)
            )
            result[label] = result.get(label, 0) + value
    return result


def _stats(values: Sequence[float]) -> dict[str, Any] | None:
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError("Cannot summarize non-finite advantage values.")
    mean = stable_mean(list(values), name="workbench advantage statistics")
    return {
        "count": len(values),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "mean": mean,
        "std": float(np.std(array, ddof=0)),
        "q01": float(np.quantile(array, 0.01)),
        "q25": float(np.quantile(array, 0.25)),
        "median": float(np.median(array)),
        "q75": float(np.quantile(array, 0.75)),
        "q99": float(np.quantile(array, 0.99)),
        "abs_sum": finite_fsum([abs(value) for value in values], "absolute advantages"),
        "positive": sum(value > 0 for value in values),
        "negative": sum(value < 0 for value in values),
        "zero": sum(value == 0 for value in values),
    }


def _series_trend(series: Sequence[Mapping[str, Any]]) -> tuple[Any, Any, Any]:
    observed = [point for point in series if point.get("value") is not None]
    if not observed:
        return None, None, None
    start = observed[0]["value"]
    end = observed[-1]["value"]
    return start, end, float(end) - float(start)


def _series(step_values: Sequence[tuple[int, float]]) -> list[dict[str, Any]]:
    return [{"step": step, "value": value} for step, value in step_values]


def _bounded_lines(lines: Sequence[int], limit: int) -> tuple[list[int], int]:
    ordered = sorted(int(line) for line in lines)
    return ordered[:limit], len(ordered)


def _quality_issues(diagnostic: Any, limits: WorkbenchLimits) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for issue in diagnostic.data_quality.issues:
        shown, total = _bounded_lines(issue.source_lines, limits.max_source_lines_per_issue)
        issues.append(
            {
                "code": sanitize_label(issue.code),
                "severity": sanitize_label(issue.severity),
                "detail": sanitize_text(issue.detail, max_chars=700),
                "source_lines": shown,
                "source_lines_total": total,
                "source_lines_truncated": total > len(shown),
            }
        )
    return issues


def _provenance_summary(value: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if value is None:
        return None
    checks: list[dict[str, Any]] = []
    raw_checks = value.get("content_checks")
    if isinstance(raw_checks, list):
        for check in raw_checks[:200]:
            if not isinstance(check, Mapping):
                continue
            checks.append(
                {
                    "check": sanitize_label(check.get("check", "check"), max_chars=160),
                    "matched": check.get("matched")
                    if isinstance(check.get("matched"), bool)
                    else None,
                }
            )
    return {
        "schedule_verified": (
            value.get("schedule_verified")
            if isinstance(value.get("schedule_verified"), bool)
            else None
        ),
        "content_complete": (
            value.get("content_complete")
            if isinstance(value.get("content_complete"), bool)
            or value.get("content_complete") is None
            else None
        ),
        "provenance_verified": (
            value.get("provenance_verified")
            if isinstance(value.get("provenance_verified"), bool)
            else None
        ),
        "integrity_status": sanitize_label(value.get("integrity_status", "unknown")),
        "expected_records": (
            value.get("expected_records")
            if isinstance(value.get("expected_records"), int)
            and not isinstance(value.get("expected_records"), bool)
            else None
        ),
        "observed_records": (
            value.get("observed_records")
            if isinstance(value.get("observed_records"), int)
            and not isinstance(value.get("observed_records"), bool)
            else None
        ),
        "checks": checks,
        "checks_total": len(raw_checks) if isinstance(raw_checks, list) else 0,
        "checks_displayed": len(checks),
    }


def _synthetic_label(records: Sequence[RolloutRecord], declared: bool | None) -> str:
    if declared is True:
        return "synthetic"
    if declared is False:
        return "not_marked_synthetic"
    flags = [record.metadata.get("synthetic") is True for record in records]
    if flags and all(flags):
        return "synthetic"
    if any(flags):
        return "mixed"
    return "not_marked_synthetic"


def _reward_components(
    records: Sequence[RolloutRecord], step_ids: Sequence[int]
) -> list[dict[str, Any]]:
    by_step: dict[int, list[RolloutRecord]] = defaultdict(list)
    for record in records:
        by_step[record.step].append(record)
    component_names = sorted({name for record in records for name in record.aux_rewards})
    component_displays = sanitize_identifier_map(component_names, max_chars=100)
    component_by_id = {f"aux:{index}": name for index, name in enumerate(component_names)}
    definitions: list[tuple[str, str, str]] = [
        ("total_reward", "Total reward", "total"),
        ("task_reward", "Task reward", "task"),
        ("aux_reward_total", "Weighted auxiliary total", "aux_total"),
    ]
    definitions.extend(
        (component_id, f"aux · {component_displays[name]}", "aux_component")
        for component_id, name in component_by_id.items()
    )
    components: list[dict[str, Any]] = []
    for component_id, label, kind in definitions:
        series: list[dict[str, Any]] = []
        for step in step_ids:
            rows = by_step.get(step, [])
            values: list[float] = []
            for record in rows:
                if component_id == "total_reward":
                    values.append(record.total_reward)
                elif component_id == "task_reward":
                    if record.task_reward is not None:
                        values.append(record.task_reward)
                elif component_id == "aux_reward_total":
                    values.append(record.aux_reward_total)
                else:
                    name = component_by_id[component_id]
                    if name in record.aux_rewards:
                        values.append(record.aux_rewards[name])
            value = stable_mean(values, name=f"reward component {component_id}") if values else None
            series.append(
                {"step": step, "value": value, "count": len(values), "total_records": len(rows)}
            )
        start, end, delta = _series_trend(series)
        components.append(
            {
                "id": component_id,
                "label": sanitize_label(label),
                "kind": kind,
                "series": series,
                "start": start,
                "end": end,
                "delta": delta,
                "observed": any(point["value"] is not None for point in series),
            }
        )
    return components


def _step_rows(
    records: Sequence[RolloutRecord],
    diagnostic: Any,
    audit_items: Mapping[int, Sequence[Mapping[str, Any]]],
    config: DiagnosticConfig,
    std_tol: float,
    action_displays: Mapping[str, str],
    error_displays: Mapping[str, str],
) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    telemetry_by_step = {row.step: row for row in diagnostic.training_telemetry.per_step}
    for metric in diagnostic.step_metrics:
        step = metric.step
        items = list(audit_items.get(step, []))
        recomputed = [item["recomputed_advantage"] for item in items]
        logged = [
            item["logged_advantage"] for item in items if item["logged_advantage"] is not None
        ]
        deviations = [item["deviation"] for item in items if item["deviation"] is not None]
        stats = _stats(recomputed)
        step_records = [record for record in records if record.step == step]
        group_count = len({record.group_id for record in step_records})
        task_values = [
            record.task_reward for record in step_records if record.task_reward is not None
        ]
        task_pass = (
            sum(value >= config.task_success_threshold for value in task_values) / len(step_records)
            if diagnostic.data_quality.task_metrics_available
            else None
        )
        telemetry = telemetry_by_step.get(step)
        action_counts = _clean_counts(metric.action_counts, action_displays)
        action_rates = _clean_counts(metric.action_rates, action_displays)
        error_counts = _clean_counts(metric.error_tag_counts, error_displays)
        error_rates = _clean_counts(metric.error_tag_rates, error_displays)
        steps.append(
            {
                "step": step,
                "num_records": metric.num_records,
                "group_count": group_count,
                "mean_total_reward": metric.mean_total_reward,
                "mean_task_reward": metric.mean_task_reward,
                "mean_aux_reward": metric.mean_aux_reward,
                "task_pass_rate": task_pass,
                "group_stats": (
                    metric.group_stats.to_dict() if metric.group_stats is not None else None
                ),
                "total_abs_advantage": metric.total_abs_advantage,
                "scaled_total_abs_advantage": metric.scaled_total_abs_advantage,
                "all_wrong_aux_abs_advantage": metric.all_wrong_aux_abs_advantage,
                "aux_advantage_ratio": metric.aux_advantage_ratio,
                "scaled_01x_aux_advantage_ratio": metric.scaled_01x_aux_advantage_ratio,
                "mean_recomputed_advantage": stats["mean"] if stats else None,
                "advantage_std": stats["std"] if stats else None,
                "advantage_abs_sum": stats["abs_sum"] if stats else None,
                "logged_advantage_count": len(logged),
                "missing_logged_advantage_count": max(0, metric.num_records - len(logged)),
                "max_abs_deviation": max(deviations) if deviations else None,
                "action_counts": action_counts,
                "action_rates": action_rates,
                "error_tag_counts": error_counts,
                "error_tag_rates": error_rates,
                "mean_completion_tokens": metric.length_stats.overall_mean,
                "median_completion_tokens": metric.length_stats.overall_median,
                "eval_success_rate": metric.eval_success_rate,
                "telemetry": {
                    "kl_mean": telemetry.kl_mean if telemetry is not None else None,
                    "kl_count": telemetry.kl_count if telemetry is not None else 0,
                    "entropy_mean": (telemetry.entropy_mean if telemetry is not None else None),
                    "entropy_count": (telemetry.entropy_count if telemetry is not None else 0),
                    "clip_frac": telemetry.clip_frac if telemetry is not None else None,
                    "clip_count": telemetry.clip_count if telemetry is not None else 0,
                },
                "primary_action": (
                    max(action_counts, key=lambda key: (action_counts[key], key))
                    if action_counts
                    else None
                ),
                "primary_error_tag": (
                    max(error_counts, key=lambda key: (error_counts[key], key))
                    if error_counts
                    else None
                ),
            }
        )
    return steps


def _histogram(values: Sequence[float], bins: int) -> dict[str, Any]:
    if not values:
        return {"available": False, "bins": [], "min": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    minimum = float(np.min(array))
    maximum = float(np.max(array))
    if minimum == maximum:
        minimum -= 0.5
        maximum += 0.5
    edges = np.linspace(minimum, maximum, bins + 1)
    counts, _ = np.histogram(array, bins=edges)
    rows = []
    for index, count in enumerate(counts):
        rows.append(
            {
                "lower": float(edges[index]),
                "upper": float(edges[index + 1]),
                "count": int(count),
            }
        )
    return {
        "available": True,
        "bins": rows,
        "min": float(edges[0]),
        "max": float(edges[-1]),
        "count": len(values),
        "note": "Recomputed scalar advantages from the shared normalization; all compared and missing rows included when recomputable.",
    }


def _candidate(
    record: RolloutRecord,
    item: Mapping[str, Any] | None,
    *,
    include_samples: bool,
    tolerance: float,
    completion_displays: Mapping[str, str],
    auxiliary_displays: Mapping[str, str],
    action_displays: Mapping[str, str],
    error_displays: Mapping[str, str],
) -> dict[str, Any]:
    native = record.metadata.get("native_source")
    native_file = None
    native_row = None
    if isinstance(native, Mapping):
        raw_file = native.get("file")
        if isinstance(raw_file, str):
            native_file = sanitize_label(raw_file.replace("\\", "/").split("/")[-1])
        raw_row = native.get("row_index")
        if isinstance(raw_row, int) and not isinstance(raw_row, bool):
            native_row = raw_row
    deviation = item.get("deviation") if item is not None else None
    logged = item.get("logged_advantage") if item is not None else record.logged_advantage
    auxiliary: dict[str, float] = {}
    for raw_name, value in sorted(record.aux_rewards.items()):
        name = auxiliary_displays[raw_name]
        auxiliary[name] = value
    return {
        "completion_id": completion_displays[record.completion_id],
        "task_reward": record.task_reward,
        "aux_rewards": auxiliary,
        "total_reward": record.total_reward,
        "logged_advantage": logged,
        "recomputed_advantage": (item.get("recomputed_advantage") if item is not None else None),
        "deviation": deviation,
        "confirmed_inconsistent": (deviation is not None and float(deviation) > tolerance),
        "action_type": action_displays[record.action_type],
        "error_tag": error_displays[record.error_tag],
        "completion_tokens": record.completion_tokens,
        "truncated": record.truncated,
        "eval_success": record.eval_success,
        "source_line": (
            item.get("source_line")
            if item is not None and item.get("source_line") is not None
            else record.source_line
        ),
        "native_file": native_file,
        "native_row": native_row,
        "prompt": sanitize_text(record.prompt) if include_samples else None,
        "completion": sanitize_text(record.completion) if include_samples else None,
        "text_hidden": not include_samples,
        "text_policy": "sanitized_sample" if include_samples else "hidden_by_default",
    }


def _group_rows(
    records: Sequence[RolloutRecord],
    diagnostic: Any,
    audit: Any,
    case_labels: Mapping[str, str],
    case_displays: Mapping[str, str],
    *,
    include_samples: bool,
    tolerance: float,
    limits: WorkbenchLimits,
    group_displays: Mapping[str, str],
    prompt_displays: Mapping[str, str],
    completion_displays: Mapping[str, str],
    auxiliary_displays: Mapping[str, str],
    action_displays: Mapping[str, str],
    error_displays: Mapping[str, str],
) -> tuple[list[dict[str, Any]], dict[str, set[tuple[int, str]]]]:
    grouped: dict[tuple[int, str], list[RolloutRecord]] = defaultdict(list)
    for record in records:
        grouped[(record.step, record.group_id)].append(record)
    audit_groups = {(group.step, group.group_id): group for group in audit.groups}
    matched_targets: dict[str, set[tuple[int, str]]] = defaultdict(set)
    candidates: list[dict[str, Any]] = []
    for inspection in diagnostic.group_index:
        key = (inspection.step, inspection.group_id)
        group_records = grouped[key]
        audit_group = audit_groups.get(key)
        item_map = (
            {item.completion_id: item.to_dict() for item in audit_group.items}
            if audit_group is not None
            else {}
        )
        detail_candidates = [
            _candidate(
                record,
                item_map.get(record.completion_id),
                include_samples=include_samples,
                tolerance=tolerance,
                completion_displays=completion_displays,
                auxiliary_displays=auxiliary_displays,
                action_displays=action_displays,
                error_displays=error_displays,
            )
            for record in group_records[: limits.max_candidates_per_group]
        ]
        all_recomputed = [
            item.recomputed_advantage
            for item in (audit_group.items if audit_group is not None else [])
        ]
        positive_advantage_count = 0
        if inspection.task_success_count == 0 and all_recomputed:
            positive_advantage_count = sum(value > 0 for value in all_recomputed)
        anomaly_types: list[str] = []
        if audit_group is not None and (
            audit_group.status == "outside_tolerance" or audit_group.inconsistent_records > 0
        ):
            anomaly_types.append("confirmed_audit_mismatch")
        if audit_group is not None and audit_group.missing_logged_advantage_records > 0:
            anomaly_types.append("missing_logged_advantage")
        if inspection.all_wrong_aux_variance:
            anomaly_types.append("all_wrong_aux_variance")
        if (
            inspection.observed_records > 0
            and inspection.task_success_count == inspection.observed_records
        ):
            anomaly_types.append("all_task_success")
        if inspection.total_reward_std == 0.0:
            anomaly_types.append("zero_total_variance")
        if not inspection.effective_contrast:
            anomaly_types.append("no_task_contrast")
        if positive_advantage_count:
            anomaly_types.append("positive_advantage_without_task_success")
        if "confirmed_audit_mismatch" in anomaly_types:
            severity, rank = "critical", 3
        elif any(
            value in anomaly_types
            for value in (
                "missing_logged_advantage",
                "all_wrong_aux_variance",
            )
        ):
            severity, rank = "attention", 2
        elif anomaly_types:
            severity, rank = "review", 1
        else:
            severity, rank = "normal", 0
        matching_labels = [
            label
            for label, spec in case_labels.items()
            if _case_spec_matches(spec, inspection.step, inspection.group_id)
        ]
        labels = [case_displays[label] for label in matching_labels]
        for label in matching_labels:
            matched_targets[label].add(key)
        shown_lines, total_lines = _bounded_lines(
            inspection.source_lines, min(40, limits.max_candidates_per_group)
        )
        candidates.append(
            {
                "step": inspection.step,
                "group_id": group_displays[inspection.group_id],
                "prompt_ids": [prompt_displays[value] for value in inspection.prompt_ids[:20]],
                "observed_records": inspection.observed_records,
                "declared_group_size": inspection.declared_group_size,
                "mean_total_reward": inspection.mean_total_reward,
                "total_reward_std": inspection.total_reward_std,
                "task_success_count": inspection.task_success_count,
                "task_reward_std": inspection.task_reward_std,
                "aux_reward_std": inspection.aux_reward_std,
                "all_wrong_aux_variance": inspection.all_wrong_aux_variance,
                "effective_contrast": inspection.effective_contrast,
                "source_lines": shown_lines,
                "source_lines_total": total_lines,
                "source_lines_truncated": total_lines > len(shown_lines),
                "normalization": sanitize_label(inspection.normalization),
                "denominator_std": inspection.denominator_std,
                "total_abs_advantage": inspection.total_abs_advantage,
                "positive_advantage_without_success": positive_advantage_count,
                "anomaly_types": anomaly_types,
                "severity": severity,
                "severity_rank": rank,
                "case_labels": labels,
                "audit_status": audit_group.status if audit_group is not None else None,
                "audit_reason": (
                    sanitize_text(audit_group.reason, max_chars=500)
                    if audit_group is not None and audit_group.reason
                    else None
                ),
                "audit_inconsistent_records": (
                    audit_group.inconsistent_records if audit_group is not None else None
                ),
                "audit_missing_records": (
                    audit_group.missing_logged_advantage_records
                    if audit_group is not None
                    else None
                ),
                "candidates": detail_candidates,
                "candidates_total": inspection.observed_records,
                "candidates_displayed": len(detail_candidates),
                "candidates_truncated": inspection.observed_records > len(detail_candidates),
            }
        )
    ambiguous = sorted(label for label, targets in matched_targets.items() if len(targets) > 1)
    if ambiguous:
        raise ValueError(
            f"Ambiguous --case-label values match more than one group in this experiment: "
            f"{ambiguous}. Use step:GROUP and, across experiments, --case-experiment "
            "LABEL=EXPERIMENT; no report was written."
        )
    required = len({target for targets in matched_targets.values() for target in targets})
    if required > limits.max_detail_groups:
        raise ValueError(
            f"Requested --case-label targets require at least {required} distinct group "
            f"details, but --max-detail-groups is {limits.max_detail_groups}. Increase "
            f"--max-detail-groups to at least {required}; no report was written."
        )
    # All requested cases are retained once the capacity gate passes. Remaining
    # capacity is filled by severity, all-wrong signal, then absolute advantage.
    labeled = [group for group in candidates if group["case_labels"]]
    remaining = sorted(
        (group for group in candidates if not group["case_labels"]),
        key=lambda group: (
            -group["severity_rank"],
            -int(group["all_wrong_aux_variance"]),
            -float(group["total_abs_advantage"]),
            group["step"],
            group["group_id"],
        ),
    )
    selected = (
        sorted(
            labeled, key=lambda group: (-group["severity_rank"], group["step"], group["group_id"])
        )
        + remaining
    )[: limits.max_detail_groups]
    for index, group in enumerate(selected):
        group["key"] = f"g{index}"
        group.pop("severity_rank", None)
    return selected, dict(matched_targets)


def _case_spec_matches(spec: str, step: int, group_id: str) -> bool:
    if ":" in spec:
        raw_step, expected = spec.split(":", 1)
        if raw_step.isdigit():
            return int(raw_step) == step and expected == group_id
    return spec == group_id


def _health(
    diagnostic: Any,
    audit: Any,
    group_stats: Any,
    provenance: Mapping[str, Any] | None,
) -> dict[str, Any]:
    reasons: list[dict[str, str]] = []
    if not diagnostic.data_quality.task_metrics_available:
        status, label = "blocked", "Blocked by missing task labels"
        reasons.append(
            {
                "severity": "critical",
                "code": "TASK_REWARD_UNAVAILABLE",
                "text": "Primary task rewards are missing; group and policy metrics are intentionally withheld.",
            }
        )
    elif audit.verdict == "inconsistent":
        status, label = "numeric_mismatch", "Confirmed numeric mismatch"
        reasons.append(
            {
                "severity": "critical",
                "code": "AUDIT_INCONSISTENT",
                "text": f"{audit.groups_outside_tolerance} group(s) have confirmed advantage deviations beyond tolerance.",
            }
        )
    elif audit.content_complete is False or audit.schedule_verified is False:
        status, label = "provenance_limitation", "Provenance limitation"
        reasons.append(
            {
                "severity": "warning",
                "code": "PROVENANCE_NOT_COMPLETE",
                "text": "The source artifact is explicitly partial or did not verify its producer schedule; complete-run claims are withheld.",
            }
        )
    elif audit.verdict in {"insufficient_evidence", "unavailable"}:
        status, label = "evidence_limited", "Limited evidence"
        reasons.append(
            {
                "severity": "warning",
                "code": "AUDIT_INSUFFICIENT",
                "text": f"Advantage audit verdict is {audit.verdict}; a clean complete comparison is not available.",
            }
        )
    elif group_stats is not None and group_stats.all_wrong_aux_var_groups > 0:
        status, label = "signals_attention", "Observable signals need review"
        reasons.append(
            {
                "severity": "warning",
                "code": "ALL_WRONG_AUX_VARIANCE",
                "text": f"{group_stats.all_wrong_aux_var_groups} all-wrong group(s) have auxiliary reward variance. This is a reward-shaping signal, not a hacking claim.",
            }
        )
    else:
        status, label = "consistent_observed", "Observed checks consistent"
        reasons.append(
            {
                "severity": "ok",
                "code": "OBSERVED_CHECKS_CONSISTENT",
                "text": "No configured anomaly threshold was triggered in the observed scalar log metrics.",
            }
        )
    if diagnostic.data_quality.eval_labeled_records == 0:
        reasons.append(
            {
                "severity": "info",
                "code": "INDEPENDENT_EVAL_UNAVAILABLE",
                "text": "No independent eval_success labels; held-out behavior and verifier-eval mismatch claims are unavailable.",
            }
        )
    if provenance is None:
        reasons.append(
            {
                "severity": "info",
                "code": "CONVERSION_PROVENANCE_NOT_SUPPLIED",
                "text": "No conversion report was supplied to this workbench; native metadata status is shown separately.",
            }
        )
    if audit.content_complete is None:
        reasons.append(
            {
                "severity": "info",
                "code": "CONTENT_COMPLETENESS_UNKNOWN",
                "text": "No declared count/digest established content completeness for this artifact.",
            }
        )
    return {
        "status": status,
        "label": label,
        "reasons": reasons,
        "scope": "Observed-log review only; not a training-quality, gradient, or intent verdict.",
    }


def _audit_summary(audit: Any) -> dict[str, Any]:
    payload = audit.to_dict()
    for key in ("groups", "quality"):
        payload.pop(key, None)
    if isinstance(payload.get("reason"), str):
        payload["reason"] = sanitize_text(payload["reason"], max_chars=700)
    if isinstance(payload.get("source_file"), str):
        payload["source_file"] = sanitize_label(payload["source_file"])
    config = payload.get("config")
    if isinstance(config, dict) and isinstance(config.get("config_source"), str):
        config["config_source"] = sanitize_label(config["config_source"])
    return payload


def _behavior(
    diagnostic: Any,
    action_displays: Mapping[str, str],
    error_displays: Mapping[str, str],
) -> dict[str, Any]:
    gap = diagnostic.reward_success_gap.to_dict()
    drift = diagnostic.drift.to_dict()
    for key in (
        "action_trends",
        "drifted_actions",
        "error_tag_trends",
        "drifted_error_tags",
    ):
        displays = (
            action_displays if key in {"action_trends", "drifted_actions"} else error_displays
        )
        drift[key] = [
            {
                **row,
                "name": displays.get(
                    str(row.get("name", "")), sanitize_label(row.get("name", ""), max_chars=100)
                ),
            }
            for row in drift.get(key, [])
        ]
    telemetry = diagnostic.training_telemetry.to_dict()
    flags: list[dict[str, str]] = []
    if diagnostic.data_quality.eval_labeled_records == 0:
        flags.append(
            {
                "severity": "info",
                "code": "HELD_OUT_EVAL_UNAVAILABLE",
                "text": "No independent eval_success labels; held-out degradation is not inferred from training rewards.",
            }
        )
    elif gap.get("divergence_detected"):
        flags.append(
            {
                "severity": "warning",
                "code": "REWARD_SUCCESS_DIVERGENCE",
                "text": f"Reward-success divergence detected at step {gap.get('inflection_step')}.",
            }
        )
    if drift.get("drifted_actions"):
        flags.append(
            {
                "severity": "info",
                "code": "ACTION_DISTRIBUTION_DRIFT",
                "text": f"{len(drift['drifted_actions'])} action category trend(s) crossed the configured drift threshold.",
            }
        )
    if drift.get("drifted_error_tags"):
        flags.append(
            {
                "severity": "info",
                "code": "ERROR_TAG_DRIFT",
                "text": f"{len(drift['drifted_error_tags'])} error-tag trend(s) crossed the configured drift threshold.",
            }
        )
    return {
        "held_out_available": diagnostic.data_quality.eval_labeled_records > 0,
        "eval_labeled_records": diagnostic.data_quality.eval_labeled_records,
        "declared_expansion_available": False,
        "declared_expansion_missing_reason": "No model-generated action expansion was run for this workbench; behavior uses observed training-log categories and telemetry only.",
        "reward_success_gap": gap,
        "drift": drift,
        "training_telemetry": telemetry,
        "flags": flags,
    }


def _diagnostic_warnings(diagnostic: Any) -> list[dict[str, Any]]:
    return [
        {
            "code": sanitize_label(warning.code),
            "severity": sanitize_label(warning.severity),
            "title": sanitize_text(warning.title, max_chars=240),
            "detail": sanitize_text(warning.detail, max_chars=800),
        }
        for warning in diagnostic.warnings
    ]


def _build_experiment(
    index: int,
    experiment: WorkbenchExperiment,
    *,
    defaults: Mapping[str, Any],
    include_samples: bool,
    case_labels: Mapping[str, str],
    case_displays: Mapping[str, str],
    case_experiments: Mapping[str, str],
    display_label: str,
    limits: WorkbenchLimits,
) -> tuple[dict[str, Any], dict[str, set[tuple[int, str]]]]:
    if not experiment.records:
        raise ValueError(f"Experiment {experiment.label!r} has no records.")
    normalization = validate_normalization(experiment.normalization)
    eps = defaults["eps"] if experiment.eps is None else experiment.eps
    std_ddof = defaults["std_ddof"] if experiment.std_ddof is None else experiment.std_ddof
    tolerance = defaults["tolerance"] if experiment.tolerance is None else experiment.tolerance
    config_source = experiment.config_source or defaults["config_source"]
    diagnostic_config = DiagnosticConfig(
        eps=eps,
        std_ddof=std_ddof,
        normalization=normalization,
        config_source=config_source,
    )
    audit_config = AdvantageAuditConfig(
        eps=eps,
        std_ddof=std_ddof,
        tolerance=tolerance,
        normalization=normalization,
        config_source=config_source,
    )
    diagnostic = analyze_rollouts(experiment.records, diagnostic_config)
    audit = audit_logged_advantages(experiment.records, audit_config)
    group_displays = sanitize_identifier_map(
        {record.group_id for record in experiment.records}, max_chars=200
    )
    prompt_displays = sanitize_identifier_map(
        {record.prompt_id for record in experiment.records}, max_chars=100
    )
    completion_displays = sanitize_identifier_map(
        {record.completion_id for record in experiment.records}, max_chars=100
    )
    auxiliary_displays = sanitize_identifier_map(
        {name for record in experiment.records for name in record.aux_rewards},
        max_chars=100,
    )
    action_displays = sanitize_identifier_map(
        {record.action_type for record in experiment.records}, max_chars=80
    )
    error_displays = sanitize_identifier_map(
        {record.error_tag for record in experiment.records}, max_chars=80
    )
    provenance = _provenance_summary(experiment.conversion_provenance)
    audit_items_by_step: dict[int, list[dict[str, Any]]] = defaultdict(list)
    all_recomputed: list[float] = []
    for group in audit.groups:
        for item in group.items:
            payload = item.to_dict()
            audit_items_by_step[item.step].append(payload)
            all_recomputed.append(item.recomputed_advantage)
    histogram = _histogram(all_recomputed, limits.histogram_bins)
    step_ids = [metric.step for metric in diagnostic.step_metrics]
    active_cases = {
        label: spec
        for label, spec in case_labels.items()
        if case_experiments.get(label) in (None, experiment.label)
    }
    groups, matched_targets = _group_rows(
        experiment.records,
        diagnostic,
        audit,
        active_cases,
        case_displays,
        include_samples=include_samples,
        tolerance=tolerance,
        limits=limits,
        group_displays=group_displays,
        prompt_displays=prompt_displays,
        completion_displays=completion_displays,
        auxiliary_displays=auxiliary_displays,
        action_displays=action_displays,
        error_displays=error_displays,
    )
    group_stats = diagnostic.group_stats
    step_rows = _step_rows(
        experiment.records,
        diagnostic,
        audit_items_by_step,
        diagnostic_config,
        diagnostic_config.std_tol,
        action_displays,
        error_displays,
    )
    task_values = [
        record.task_reward for record in experiment.records if record.task_reward is not None
    ]
    mean_task = stable_mean(task_values, name="task rewards") if task_values else None
    task_pass_rate = (
        sum(value >= diagnostic_config.task_success_threshold for value in task_values)
        / len(experiment.records)
        if diagnostic.data_quality.task_metrics_available
        else None
    )
    start_task = step_rows[0]["task_pass_rate"] if step_rows else None
    end_task = step_rows[-1]["task_pass_rate"] if step_rows else None
    start_total = step_rows[0]["mean_total_reward"] if step_rows else None
    end_total = step_rows[-1]["mean_total_reward"] if step_rows else None
    start_all_wrong = (
        step_rows[0]["group_stats"]["all_wrong_aux_var_groups"]
        if step_rows and step_rows[0]["group_stats"] is not None
        else None
    )
    end_all_wrong = (
        step_rows[-1]["group_stats"]["all_wrong_aux_var_groups"]
        if step_rows and step_rows[-1]["group_stats"] is not None
        else None
    )
    label = display_label
    source_name = sanitize_label(experiment.source_name or f"experiment-{index + 1}.jsonl")
    experiment_id = f"e{index}"
    payload = {
        "id": experiment_id,
        "label": label,
        "source_name": source_name,
        "synthetic_label": _synthetic_label(experiment.records, experiment.synthetic),
        "config": {
            "normalization": normalization,
            "eps": diagnostic_config.eps,
            "std_ddof": diagnostic_config.std_ddof,
            "tolerance": audit_config.tolerance,
            "std_tol": diagnostic_config.std_tol,
            "config_source": config_source,
            "formula": _formula(normalization, diagnostic_config.std_ddof, diagnostic_config.eps),
        },
        "health": _health(diagnostic, audit, group_stats, provenance),
        "overview": {
            "total_records": diagnostic.total_records,
            "num_steps": diagnostic.num_steps,
            "step_min": diagnostic.step_range[0],
            "step_max": diagnostic.step_range[1],
            "mean_total_reward": diagnostic.mean_total_reward,
            "mean_task_reward": mean_task,
            "task_pass_rate": task_pass_rate,
            "mean_aux_reward": stable_mean(
                [record.aux_reward_total for record in experiment.records],
                name="auxiliary rewards",
            ),
            "total_groups": len(groups) if group_stats is None else group_stats.total_groups,
            "task_zero_var_groups": (
                group_stats.task_zero_var_groups if group_stats is not None else None
            ),
            "total_zero_var_groups": (
                group_stats.total_zero_var_groups if group_stats is not None else None
            ),
            "all_wrong_aux_var_groups": (
                group_stats.all_wrong_aux_var_groups if group_stats is not None else None
            ),
            "effective_contrast_groups": (
                group_stats.effective_contrast_groups if group_stats is not None else None
            ),
            "total_abs_advantage": diagnostic.total_abs_advantage,
            "scaled_total_abs_advantage": diagnostic.scaled_total_abs_advantage,
            "all_wrong_aux_abs_advantage": diagnostic.all_wrong_aux_abs_advantage,
            "aux_advantage_ratio": diagnostic.aux_advantage_ratio,
            "scaled_01x_aux_advantage_ratio": diagnostic.scaled_01x_aux_advantage_ratio,
            "start_task_pass_rate": start_task,
            "end_task_pass_rate": end_task,
            "task_pass_rate_delta": (
                float(end_task) - float(start_task)
                if start_task is not None and end_task is not None
                else None
            ),
            "start_mean_total_reward": start_total,
            "end_mean_total_reward": end_total,
            "mean_total_reward_delta": (
                float(end_total) - float(start_total)
                if start_total is not None and end_total is not None
                else None
            ),
            "start_all_wrong_aux_var_groups": start_all_wrong,
            "end_all_wrong_aux_var_groups": end_all_wrong,
            "eval_labeled_records": diagnostic.data_quality.eval_labeled_records,
            "eval_label_coverage": (
                diagnostic.data_quality.eval_labeled_records / diagnostic.total_records
            ),
        },
        "group_stats": group_stats.to_dict() if group_stats is not None else None,
        "reward_components": _reward_components(experiment.records, step_ids),
        "steps": step_rows,
        "advantages": {
            "normalization": normalization,
            "formula": _formula(normalization, diagnostic_config.std_ddof, diagnostic_config.eps),
            "eps": diagnostic_config.eps,
            "std_ddof": diagnostic_config.std_ddof,
            "config_source": config_source,
            "summary": _stats(all_recomputed),
            "histogram": histogram,
            "logged_records": audit.records_with_logged_advantage,
            "missing_records": audit.records_missing_logged_advantage,
            "max_abs_deviation": audit.max_abs_deviation,
            "note": "Scalar advantages only; not gradients, token losses, clipping statistics, or optimizer updates.",
        },
        "audit": _audit_summary(audit),
        "integrity": {
            "provenance": provenance,
            "metadata_schedule_verified": audit.schedule_verified,
            "metadata_content_complete": audit.content_complete,
            "quality": {
                **diagnostic.data_quality.to_dict(),
                "cross_step_group_ids": [
                    group_displays.get(str(value), sanitize_label(value, max_chars=160))
                    for value in diagnostic.data_quality.cross_step_group_ids
                ],
            },
            "issues": _quality_issues(diagnostic, limits),
        },
        "behavior": _behavior(diagnostic, action_displays, error_displays),
        "warnings": _diagnostic_warnings(diagnostic),
        "groups_total": len(diagnostic.group_index),
        "groups": groups,
        "groups_displayed": len(groups),
        "groups_truncated": len(diagnostic.group_index) > len(groups),
        "groups_selection": (
            "Explicitly labeled cases are retained first; remaining capacity is ordered by "
            "confirmed audit mismatch, all-wrong auxiliary variance, missing evidence, other "
            "contrast signals, then absolute advantage. Aggregate statistics cover all rows."
        ),
        "candidate_rows_total": sum(group["candidates_total"] for group in groups),
        "candidate_rows_displayed": sum(group["candidates_displayed"] for group in groups),
    }
    return payload, matched_targets


def _formula(normalization: str, ddof: int, eps: float) -> str:
    if normalization == "group":
        return f"(total_reward - group_mean) / (std_group(ddof={ddof}) + eps={eps:g})"
    if normalization == "batch":
        return f"(total_reward - group_mean) / (std_batch(ddof={ddof}) + eps={eps:g})"
    return "total_reward - group_mean"


def _display(value: Any, unit: str) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, str):
        return value
    if unit == "rate":
        return f"{float(value):.2%}"
    if unit == "pp":
        return f"{float(value):+.2f} pp"
    if unit == "seconds":
        return f"{float(value):.3g} s"
    if unit == "scientific":
        return f"{float(value):.3e}"
    if unit == "integer":
        return f"{int(value):,}"
    return f"{float(value):.6g}"


def _comparison_row(
    metric_id: str,
    label: str,
    unit: str,
    values: Sequence[Any],
    experiment_ids: Sequence[str],
    experiment_labels: Sequence[str],
    *,
    numeric: bool = True,
) -> dict[str, Any]:
    first = values[0] if values else None
    cells: list[dict[str, Any]] = []
    for index, value in enumerate(values):
        delta = None
        delta_display = None
        if numeric and isinstance(first, (int, float)) and not isinstance(first, bool):
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                delta = value - first
                if unit == "rate":
                    delta_display = f"{delta * 100:+.2f} pp"
                elif unit in {"integer", "records"}:
                    delta_display = f"{delta:+,g}"
                else:
                    delta_display = f"{delta:+.6g}"
        cells.append(
            {
                "experiment_id": experiment_ids[index],
                "experiment_label": experiment_labels[index],
                "value": value,
                "display": _display(value, unit),
                "delta_from_first": delta if index > 0 else None,
                "delta_display": delta_display if index > 0 else None,
            }
        )
    return {
        "id": metric_id,
        "label": label,
        "unit": unit,
        "numeric": numeric,
        "values": cells,
    }


def _comparisons(experiments: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if len(experiments) < 2:
        return {
            "available": False,
            "missing_reason": "Only one experiment was supplied. Multi-experiment comparison requires at least two inputs; no comparison is fabricated.",
            "metrics": [],
            "scope_warning": None,
        }
    ids = [experiment["id"] for experiment in experiments]
    labels = [experiment["label"] for experiment in experiments]
    rows: list[dict[str, Any]] = []

    def get(experiment: Mapping[str, Any], path: Sequence[str]) -> Any:
        value: Any = experiment
        for key in path:
            if not isinstance(value, Mapping) or key not in value:
                return None
            value = value[key]
        return value

    def add(
        metric_id: str,
        label: str,
        unit: str,
        path: Sequence[str],
        *,
        numeric: bool = True,
    ) -> None:
        rows.append(
            _comparison_row(
                metric_id,
                label,
                unit,
                [get(experiment, path) for experiment in experiments],
                ids,
                labels,
                numeric=numeric,
            )
        )

    add("records", "Records", "integer", ("overview", "total_records"))
    add("steps", "Steps", "integer", ("overview", "num_steps"))
    add("groups", "Sampling groups", "integer", ("overview", "total_groups"))
    add("task_pass_rate", "Overall task pass rate", "rate", ("overview", "task_pass_rate"))
    add(
        "mean_total_reward",
        "Mean total reward",
        "number",
        ("overview", "mean_total_reward"),
    )
    add(
        "task_pass_rate_delta",
        "Task pass-rate change (last − first)",
        "rate",
        ("overview", "task_pass_rate_delta"),
    )
    add(
        "mean_total_reward_delta",
        "Mean total-reward change (last − first)",
        "number",
        ("overview", "mean_total_reward_delta"),
    )
    add(
        "all_wrong_aux_var_groups",
        "All-wrong auxiliary-variance groups",
        "integer",
        ("overview", "all_wrong_aux_var_groups"),
    )
    add(
        "all_wrong_aux_ratio",
        "All-wrong absolute-advantage share",
        "rate",
        ("overview", "aux_advantage_ratio"),
    )
    add(
        "total_abs_advantage",
        "Total absolute scalar advantage",
        "number",
        ("overview", "total_abs_advantage"),
    )
    add(
        "scaled_total_abs_advantage",
        "0.1× auxiliary counterfactual absolute advantage",
        "number",
        ("overview", "scaled_total_abs_advantage"),
    )
    add("audit_verdict", "Advantage audit verdict", "string", ("audit", "verdict"), numeric=False)
    add("audit_passed", "Advantage audit passed", "boolean", ("audit", "passed"), numeric=False)
    add(
        "audit_max_abs_deviation",
        "Audit maximum absolute deviation",
        "scientific",
        ("audit", "max_abs_deviation"),
    )
    add(
        "source_schedule",
        "Source schedule verified",
        "boolean",
        ("audit", "schedule_verified"),
        numeric=False,
    )
    add(
        "source_content",
        "Source content complete",
        "boolean",
        ("audit", "content_complete"),
        numeric=False,
    )
    add(
        "eval_coverage",
        "Independent eval-label coverage",
        "rate",
        ("overview", "eval_label_coverage"),
    )
    add(
        "health_label",
        "Observed-log review status",
        "string",
        ("health", "label"),
        numeric=False,
    )
    counts = {experiment["overview"]["total_records"] for experiment in experiments}
    warning = None
    if len(counts) > 1:
        warning = (
            "Experiments contain different row counts. Treat deltas as descriptive; "
            "sample size and training configuration are not matched."
        )
    normalizations = {experiment["config"]["normalization"] for experiment in experiments}
    if len(normalizations) > 1:
        extra = (
            "Experiments use different advantage normalizations "
            f"({', '.join(sorted(normalizations))}); normalized advantage totals are not "
            "directly comparable without checking each formula."
        )
        warning = extra if warning is None else warning + " " + extra
    return {
        "available": True,
        "missing_reason": None,
        "metrics": rows,
        "scope_warning": warning,
    }


def _policy_safe_side(
    value: Any,
    action_displays: Mapping[str, str],
    error_displays: Mapping[str, str],
) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    return {
        "correct": value.get("correct") if isinstance(value.get("correct"), bool) else None,
        "action": action_displays.get(
            str(value.get("action", "unknown")),
            sanitize_label(value.get("action", "unknown"), max_chars=80),
        ),
        "error": error_displays.get(
            str(value.get("error", "unknown")),
            sanitize_label(value.get("error", "unknown"), max_chars=100),
        ),
        "explanation": (
            sanitize_text(value.get("explanation"), max_chars=300)
            if value.get("explanation") is not None
            else None
        ),
        "source_line": (
            value.get("source_line")
            if isinstance(value.get("source_line"), int)
            and not isinstance(value.get("source_line"), bool)
            else None
        ),
    }


def _policy_comparison(
    report: Mapping[str, Any] | None,
    *,
    source_name: str | None,
    include_samples: bool,
    limits: WorkbenchLimits,
) -> dict[str, Any]:
    if report is None:
        return {
            "available": False,
            "missing_reason": "No V4 policy report was supplied. Policy transitions are not inferred or fabricated; pass --policy-report with an observed V4 policy comparison artifact.",
            "source_name": None,
        }
    if not isinstance(report, Mapping):
        raise ValueError("Policy report must be a JSON object.")
    overall = report.get("overall")
    transitions = report.get("action_transition_matrix")
    if not isinstance(overall, Mapping) or not isinstance(transitions, Mapping):
        raise ValueError(
            "Policy report must contain observed 'overall' and 'action_transition_matrix' objects."
        )
    allowed_overall = {
        key: overall.get(key)
        for key in (
            "pairs",
            "baseline_correct",
            "candidate_correct",
            "baseline_accuracy",
            "candidate_accuracy",
            "delta_pp",
            "gains",
            "losses",
            "both_correct",
            "both_wrong",
        )
    }
    transition_actions = transitions.get("actions", [])
    if not isinstance(transition_actions, list):
        raise ValueError("Policy action_transition_matrix.actions must be a list.")
    raw_actions = [value for value in transition_actions if isinstance(value, str)]
    transition_action_count = len(raw_actions)
    raw_errors: list[str] = []
    for field in ("loss_breakdown", "gain_breakdown"):
        rows = report.get(field)
        if isinstance(rows, list):
            for entry in rows[:100]:
                if isinstance(entry, Mapping):
                    if isinstance(entry.get("action"), str):
                        raw_actions.append(entry["action"])
                    if isinstance(entry.get("error"), str):
                        raw_errors.append(entry["error"])
    raw_samples = report.get("representative_samples", [])
    if isinstance(raw_samples, list):
        for entry in raw_samples[: limits.max_policy_samples]:
            if not isinstance(entry, Mapping):
                continue
            for side in ("baseline", "candidate"):
                item = entry.get(side)
                if isinstance(item, Mapping):
                    if isinstance(item.get("action"), str):
                        raw_actions.append(item["action"])
                    if isinstance(item.get("error"), str):
                        raw_errors.append(item["error"])
    action_displays = sanitize_identifier_map(raw_actions, max_chars=80)
    error_displays = sanitize_identifier_map(raw_errors, max_chars=100)
    actions = [action_displays[value] for value in raw_actions[:transition_action_count]]
    matrix = []
    raw_matrix = transitions.get("matrix", [])
    if isinstance(raw_matrix, list):
        for row in raw_matrix[:50]:
            if isinstance(row, list):
                matrix.append([int(value) for value in row[:50] if isinstance(value, int)])
    breakdown_keys = ("action", "error", "explanation", "count")

    def breakdown(value: Any) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        if isinstance(value, list):
            for entry in value[:100]:
                if not isinstance(entry, Mapping):
                    continue
                item: dict[str, Any] = {}
                for key in breakdown_keys:
                    if key == "count":
                        item[key] = entry.get(key) if isinstance(entry.get(key), int) else None
                    elif entry.get(key) is None:
                        item[key] = None
                    else:
                        if key == "action":
                            item[key] = action_displays.get(
                                str(entry.get(key)), sanitize_label(entry.get(key), max_chars=240)
                            )
                        elif key == "error":
                            item[key] = error_displays.get(
                                str(entry.get(key)), sanitize_label(entry.get(key), max_chars=240)
                            )
                        else:
                            item[key] = sanitize_label(entry.get(key), max_chars=240)
                result.append(item)
        return result

    samples: list[dict[str, Any]] = []
    if include_samples and isinstance(raw_samples, list):
        for entry in raw_samples[: limits.max_policy_samples]:
            if not isinstance(entry, Mapping):
                continue
            samples.append(
                {
                    "transition": sanitize_label(entry.get("transition", "unknown")),
                    "dataset": sanitize_label(entry.get("dataset", "unknown"), max_chars=120),
                    "seed": sanitize_label(entry.get("seed", "")),
                    "item_id": sanitize_label(entry.get("item_id", "")),
                    "scenario_id": sanitize_label(entry.get("scenario_id", "")),
                    "group": sanitize_label(entry.get("group", "")),
                    "baseline": _policy_safe_side(
                        entry.get("baseline"), action_displays, error_displays
                    ),
                    "candidate": _policy_safe_side(
                        entry.get("candidate"), action_displays, error_displays
                    ),
                }
            )
    interpretation = report.get("interpretation")
    observed = []
    causes = []
    hypotheses = []
    if isinstance(interpretation, Mapping):
        raw_observed = interpretation.get("observed", [])
        if isinstance(raw_observed, list):
            observed = [
                sanitize_text(value, max_chars=500)
                for value in raw_observed[:50]
                if isinstance(value, str)
            ]
        raw_causes = interpretation.get("possible_causes", [])
        if isinstance(raw_causes, list):
            for entry in raw_causes[:50]:
                if isinstance(entry, Mapping):
                    causes.append(
                        {
                            "statement": sanitize_text(entry.get("statement", ""), max_chars=500),
                            "status": sanitize_label(
                                entry.get("status", "unverified"), max_chars=80
                            ),
                        }
                    )
        raw_hypotheses = interpretation.get("unverified_hypotheses", [])
        if isinstance(raw_hypotheses, list):
            hypotheses = [
                sanitize_text(value, max_chars=500)
                for value in raw_hypotheses[:50]
                if isinstance(value, str)
            ]
    warnings = report.get("warnings", [])
    raw_warnings = warnings if isinstance(warnings, list) else []
    coverage = report.get("coverage")
    coverage_safe = None
    if isinstance(coverage, Mapping):
        coverage_safe = {
            key: coverage.get(key)
            for key in (
                "baseline_records",
                "candidate_records",
                "matched_pairs",
                "baseline_coverage",
                "candidate_coverage",
            )
            if isinstance(coverage.get(key), (int, float))
            and not isinstance(coverage.get(key), bool)
        }
    interval = report.get("interval")
    interval_safe = None
    if isinstance(interval, Mapping):
        interval_safe = {
            key: interval.get(key)
            for key in (
                "method",
                "level",
                "bootstrap_resamples",
                "rng_seed",
                "lower_pp",
                "upper_pp",
                "start_count",
                "scope",
            )
            if key in interval
            and (
                isinstance(interval.get(key), (str, int, float))
                and not isinstance(interval.get(key), bool)
            )
        }
        if isinstance(interval_safe.get("method"), str):
            interval_safe["method"] = sanitize_text(interval_safe["method"], max_chars=500)
    return {
        "available": True,
        "missing_reason": None,
        "source_name": sanitize_label(source_name or "policy_report.json"),
        "baseline_name": sanitize_label(report.get("baseline_name", "baseline")),
        "candidate_name": sanitize_label(report.get("candidate_name", "candidate")),
        "overall": allowed_overall,
        "action_transition_matrix": {"actions": actions, "matrix": matrix},
        "loss_breakdown": breakdown(report.get("loss_breakdown")),
        "gain_breakdown": breakdown(report.get("gain_breakdown")),
        "loss_action_counts": {
            action_displays.get(str(key), sanitize_label(key)): int(value)
            for key, value in (report.get("loss_action_counts") or {}).items()
            if isinstance(value, int) and not isinstance(value, bool)
        },
        "coverage": coverage_safe,
        "interval": interval_safe,
        "scope_note": sanitize_text(report.get("scope_note", ""), max_chars=900),
        "warnings": [
            sanitize_text(value, max_chars=700)
            for value in raw_warnings[:50]
            if isinstance(value, str)
        ],
        "observed": observed,
        "possible_causes": causes,
        "unverified_hypotheses": hypotheses,
        "samples": samples,
        "samples_total": len(raw_samples) if isinstance(raw_samples, list) else 0,
        "samples_displayed": len(samples),
        "samples_truncated": (isinstance(raw_samples, list) and len(raw_samples) > len(samples)),
        "samples_policy": "sanitized_explicit_selection"
        if include_samples
        else "hidden_by_default",
    }


def build_workbench_data(
    experiments: Sequence[WorkbenchExperiment],
    *,
    eps: float = 1e-8,
    std_ddof: int = 0,
    tolerance: float = 1e-5,
    include_samples: bool = False,
    sample_experiments: Sequence[str] | None = None,
    case_labels: Mapping[str, str] | None = None,
    case_experiments: Mapping[str, str] | None = None,
    policy_report: Mapping[str, Any] | None = None,
    policy_source_name: str | None = None,
    limits: WorkbenchLimits | None = None,
    title: str = "VeriRL Diagnostic Workbench",
    generated_at: str | None = None,
    config_source: str = "api:workbench",
) -> dict[str, Any]:
    """Build all backend statistics and bounded display details for one HTML report."""
    if not experiments:
        raise ValueError("At least one rollout experiment is required.")
    limits = WorkbenchLimits() if limits is None else limits
    labels = [experiment.label for experiment in experiments]
    if any(not isinstance(label, str) or not label.strip() for label in labels):
        raise ValueError("Experiment labels must be non-empty strings.")
    if len(set(labels)) != len(labels):
        raise ValueError("Experiment labels must be unique.")
    selected_samples = set(sample_experiments or [])
    unknown_samples = selected_samples - set(labels)
    if unknown_samples:
        raise ValueError(f"sample_experiments refers to unknown labels: {sorted(unknown_samples)}.")
    if selected_samples:
        include_samples = True
    case_labels = dict(case_labels or {})
    case_experiments = dict(case_experiments or {})
    unknown_case_scopes = set(case_experiments) - set(case_labels)
    if unknown_case_scopes:
        raise ValueError(
            f"Case experiment scopes refer to unknown case labels: {sorted(unknown_case_scopes)}."
        )
    for label, experiment_label in case_experiments.items():
        if experiment_label not in labels:
            raise ValueError(
                f"Case {label!r} is scoped to unknown experiment {experiment_label!r}."
            )
    for label, spec in case_labels.items():
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Case label names must be non-empty strings.")
        if not isinstance(spec, str) or not spec:
            raise ValueError("Case label specs must be non-empty group identifiers.")
    display_labels = sanitize_identifier_map(labels, max_chars=100)
    case_displays = sanitize_identifier_map(case_labels.keys(), max_chars=100)
    defaults = {
        "eps": eps,
        "std_ddof": std_ddof,
        "tolerance": tolerance,
        "config_source": config_source,
    }
    payloads: list[dict[str, Any]] = []
    requested_targets: dict[str, set[tuple[int, int, str]]] = defaultdict(set)
    for index, experiment in enumerate(experiments):
        use_samples = include_samples and (
            not selected_samples or experiment.label in selected_samples
        )
        payload, matched = _build_experiment(
            index,
            experiment,
            defaults=defaults,
            include_samples=use_samples,
            case_labels=case_labels,
            case_displays=case_displays,
            case_experiments=case_experiments,
            display_label=display_labels[experiment.label],
            limits=limits,
        )
        payloads.append(payload)
        for label, targets in matched.items():
            requested_targets[label].update((index, step, group) for step, group in targets)
    missing_labels = sorted(set(case_labels) - set(requested_targets))
    if missing_labels:
        raise ValueError(f"Case labels did not match any reliable group: {missing_labels}.")
    ambiguous_labels = sorted(
        label for label, targets in requested_targets.items() if len(targets) > 1
    )
    if ambiguous_labels:
        raise ValueError(
            f"Ambiguous --case-label values match groups in more than one experiment: "
            f"{ambiguous_labels}. Use --case-experiment LABEL=EXPERIMENT (and step:GROUP) "
            "to select one target; no report was written."
        )
    requested_group_keys = {target for targets in requested_targets.values() for target in targets}
    embedded_requested_groups = sum(
        1 for payload in payloads for group in payload["groups"] if group["case_labels"]
    )
    case_selection = {
        "requested_labels": len(case_labels),
        "matched_labels": len(requested_targets),
        "requested_distinct_groups": len(requested_group_keys),
        "embedded_distinct_groups": embedded_requested_groups,
        "truncated_distinct_groups": len(requested_group_keys) - embedded_requested_groups,
        "detail_capacity_per_experiment": limits.max_detail_groups,
    }
    timestamp = generated_at or datetime.now(UTC).isoformat(timespec="seconds")
    import verirl

    data = {
        "schema_version": "verirl.workbench.v1",
        "generated_at": timestamp,
        "title": sanitize_label(title, max_chars=140),
        "version": verirl.__version__,
        "offline": True,
        "settings": {
            "eps": eps,
            "std_ddof": std_ddof,
            "tolerance": tolerance,
            "config_source": config_source,
        },
        "privacy": {
            "include_samples": include_samples,
            "sample_experiments": (
                [display_labels[label] for label in sorted(selected_samples)]
                if selected_samples
                else ([display_labels[label] for label in labels] if include_samples else [])
            ),
            "default_policy": "Full prompts, raw responses, absolute paths, and non-allowlisted metadata are not embedded. Explicit samples are bounded and lightly redacted before embedding.",
            "sampling_note": "Sanitization is best-effort pattern redaction, not a guarantee that free-form text contains no sensitive information. Review before sharing.",
            "html_serialization": "All log text is JSON-embedded with HTML-significant characters escaped and rendered through DOM textContent/SVG text nodes.",
        },
        "limits": limits.to_dict(),
        "case_selection": case_selection,
        "experiments": payloads,
        "comparison": _comparisons(payloads),
        "policy_comparison": _policy_comparison(
            policy_report,
            source_name=policy_source_name,
            include_samples=include_samples,
            limits=limits,
        ),
        "scope": {
            "summary": "Observed RLVR training-log diagnostics. Scalar advantages are not gradients, token losses, PPO clipping, optimizer updates, or proof of model intent.",
            "no_held_out_claim": "Unless eval_success labels are supplied, no held-out policy quality or reward-hacking claim is available.",
            "synthetic_marking": "Each experiment and the policy artifact is marked from its declared metadata; synthetic examples are never presented as real training runs.",
        },
    }
    return _sanitize_nested(data)
