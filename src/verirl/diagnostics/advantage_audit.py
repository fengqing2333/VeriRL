"""Compare trainer-reported advantages with a documented scalar recomputation.

The recomputation uses observed group membership, logged rewards, and declared
weights. It does not claim to reproduce token-level loss, clipping, or gradients.
Missing trainer advantages stay missing and are never replaced by recomputed ones.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from verirl.diagnostics.metrics import (
    DataQualitySummary,
    assess_data_quality,
)
from verirl.numerics import (
    atomic_write_text,
    group_statistics,
    require_ddof,
    require_integer,
    require_nonnegative_finite,
    require_positive_finite,
    stable_mean,
    stable_mean_std,
    strict_json_dumps,
)
from verirl.schema import RolloutRecord


@dataclass(frozen=True, slots=True)
class AdvantageAuditConfig:
    """Formula settings that must match the trainer configuration being checked."""

    eps: float = 1e-8
    std_ddof: int = 0
    tolerance: float = 1e-5
    normalization: str = "group"

    def __post_init__(self) -> None:
        require_positive_finite(self.eps, "eps")
        require_ddof(self.std_ddof, "std_ddof")
        require_nonnegative_finite(self.tolerance, "tolerance")
        if self.normalization not in ("group", "batch", "none"):
            raise ValueError(
                "normalization must be one of 'group', 'batch', or 'none', "
                f"got {self.normalization!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AdvantageItem:
    """One candidate's components, scalar total, recomputation, and trainer value."""

    step: int
    group_id: str
    completion_id: str
    source_line: int | None
    task_reward: float | None
    aux_rewards: dict[str, float]
    aux_reward_total: float
    total_reward: float
    recomputed_advantage: float
    logged_advantage: float | None
    deviation: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AdvantageGroup:
    """Group summary and per-candidate comparison."""

    step: int
    group_id: str
    prompt_id: str
    group_size: int
    reward_mean: float
    reward_std: float
    denominator_std: float | None
    std_ddof: int
    eps: float
    status: str
    reason: str | None
    max_abs_deviation: float | None
    within_tolerance: bool | None
    items: list[AdvantageItem]

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "items": [item.to_dict() for item in self.items]}


@dataclass(frozen=True, slots=True)
class AdvantageAuditReport:
    """Available comparisons, exclusions, and aggregate deviations."""

    available: bool
    reason: str | None
    config: AdvantageAuditConfig
    quality: DataQualitySummary
    total_records: int
    total_groups: int
    compared_records: int
    records_with_logged_advantage: int
    records_missing_logged_advantage: int
    record_coverage: float | None
    compared_groups: int
    within_tolerance_groups: int
    groups_outside_tolerance: int
    groups_missing_logged_advantage: int
    groups_insufficient_size: int
    max_abs_deviation: float | None
    source_file: str | None
    groups: list[AdvantageGroup]

    @property
    def verdict(self) -> str:
        """One of consistent, inconsistent, insufficient_evidence, or unavailable."""
        if not self.available:
            return "unavailable"
        if self.groups_outside_tolerance > 0:
            return "inconsistent"
        if self.groups_missing_logged_advantage or self.groups_insufficient_size:
            return "insufficient_evidence"
        if (
            self.compared_groups == self.total_groups
            and self.compared_groups > 0
            and self.compared_records == self.total_records
        ):
            return "consistent"
        return "insufficient_evidence"

    @property
    def passed(self) -> bool | None:
        verdict = self.verdict
        if verdict == "unavailable":
            return None
        return verdict == "consistent"

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "reason": self.reason,
            "config": self.config.to_dict(),
            "quality": self.quality.to_dict(),
            "total_records": self.total_records,
            "total_groups": self.total_groups,
            "compared_records": self.compared_records,
            "records_with_logged_advantage": self.records_with_logged_advantage,
            "records_missing_logged_advantage": self.records_missing_logged_advantage,
            "record_coverage": self.record_coverage,
            "compared_groups": self.compared_groups,
            "within_tolerance_groups": self.within_tolerance_groups,
            "groups_outside_tolerance": self.groups_outside_tolerance,
            "groups_missing_logged_advantage": self.groups_missing_logged_advantage,
            "groups_insufficient_size": self.groups_insufficient_size,
            "max_abs_deviation": self.max_abs_deviation,
            "source_file": self.source_file,
            "verdict": self.verdict,
            "passed": self.passed,
            "groups": [group.to_dict() for group in self.groups],
        }


def audit_logged_advantages(
    records: Sequence[RolloutRecord],
    config: AdvantageAuditConfig | None = None,
    *,
    source_file: str | Path | None = None,
    input_lines: Sequence[int] | None = None,
) -> AdvantageAuditReport:
    """Recompute scalar advantages and compare them with ``logged_advantage``."""
    if not records:
        raise ValueError("Cannot audit advantages: no records or complete groups were supplied.")
    cfg = AdvantageAuditConfig() if config is None else config
    if input_lines is not None:
        if len(input_lines) != len(records):
            raise ValueError(
                "input_lines must contain exactly one physical line number per record; "
                f"got {len(input_lines)} for {len(records)} records."
            )
        for index, line in enumerate(input_lines, start=1):
            require_integer(line, f"input_lines[{index - 1}]", minimum=1)
        record_lines = {
            id(record): int(line)
            for record, line in zip(records, input_lines, strict=True)
        }
    else:
        record_lines = {
            id(record): record.source_line
            if record.source_line is not None
            else i + 1
            for i, record in enumerate(records)
        }
    source_label = None if source_file is None else str(source_file)
    logged_records = sum(record.logged_advantage is not None for record in records)
    quality = assess_data_quality(records)
    if not quality.group_metrics_available:
        reasons = "; ".join(
            f"{issue.code}: {issue.detail}" for issue in quality.issues
        )
        return AdvantageAuditReport(
            available=False,
            reason=(
                "Group integrity or task-label availability prevents a reliable "
                f"advantage recomputation. {reasons}"
            ),
            config=cfg,
            quality=quality,
            total_records=len(records),
            total_groups=len({(r.step, r.group_id) for r in records}),
            compared_records=0,
            records_with_logged_advantage=logged_records,
            records_missing_logged_advantage=len(records) - logged_records,
            record_coverage=None,
            compared_groups=0,
            within_tolerance_groups=0,
            groups_outside_tolerance=0,
            groups_missing_logged_advantage=0,
            groups_insufficient_size=0,
            max_abs_deviation=None,
            source_file=source_label,
            groups=[],
        )

    grouped: dict[tuple[int, str], list[RolloutRecord]] = defaultdict(list)
    for record in records:
        grouped[(record.step, record.group_id)].append(record)
    batch_std_by_step: dict[int, float] = {}
    if cfg.normalization == "batch":
        rewards_by_step: dict[int, list[float]] = defaultdict(list)
        for record in records:
            rewards_by_step[record.step].append(record.total_reward)
        for step, rewards_in_step in rewards_by_step.items():
            if cfg.std_ddof == 1 and len(rewards_in_step) < 2:
                raise ValueError(
                    f"Batch normalization with ddof=1 is undefined for step {step} "
                    f"with {len(rewards_in_step)} record(s)."
                )
            _, batch_std_by_step[step] = stable_mean_std(
                rewards_in_step,
                ddof=cfg.std_ddof,
                name=f"batch rewards at step {step}",
            )

    group_rows: list[AdvantageGroup] = []
    compared = within = outside = missing = insufficient = 0
    compared_records = 0
    deviations: list[float] = []
    for (step, group_id), records_in_group in sorted(grouped.items()):
        records_in_group.sort(key=lambda record: record.completion_id)
        total_rewards = [record.total_reward for record in records_in_group]
        mean = stable_mean(total_rewards, name="group total rewards")
        if cfg.std_ddof == 1 and len(records_in_group) < 2:
            group_rows.append(
                AdvantageGroup(
                    step=step,
                    group_id=group_id,
                    prompt_id=records_in_group[0].prompt_id,
                    group_size=len(records_in_group),
                    reward_mean=mean,
                    reward_std=0.0,
                    denominator_std=None,
                    std_ddof=cfg.std_ddof,
                    eps=cfg.eps,
                    status="insufficient_size",
                    reason=(
                        f"Sample standard deviation (ddof={cfg.std_ddof}) is undefined "
                        f"for {len(records_in_group)} record(s)."
                    ),
                    max_abs_deviation=None,
                    within_tolerance=None,
                    items=[],
                )
            )
            insufficient += 1
            continue

        group_ddof = cfg.std_ddof if len(records_in_group) > 1 else 0
        _, reward_std, _ = group_statistics(
            total_rewards,
            eps=cfg.eps,
            ddof=group_ddof,
            name="total rewards",
        )
        if cfg.normalization == "group":
            denominator_std: float | None = reward_std
            recomputed_values = [
                (value - mean) / (reward_std + cfg.eps) for value in total_rewards
            ]
        elif cfg.normalization == "none":
            denominator_std = None
            recomputed_values = [value - mean for value in total_rewards]
        else:
            denominator_std = batch_std_by_step[step]
            recomputed_values = [
                (value - mean) / (denominator_std + cfg.eps)
                for value in total_rewards
            ]
        if not all(math.isfinite(value) for value in recomputed_values):
            raise ValueError("Numeric overflow while recomputing group advantages.")
        items: list[AdvantageItem] = []
        logged_values: list[float | None] = []
        deviations_in_group: list[float] = []
        for record, recomputed in zip(records_in_group, recomputed_values, strict=True):
            logged = record.logged_advantage
            deviation = None if logged is None else abs(recomputed - logged)
            if deviation is not None:
                deviations_in_group.append(deviation)
                deviations.append(deviation)
            logged_values.append(logged)
            items.append(
                AdvantageItem(
                    step=record.step,
                    group_id=record.group_id,
                    completion_id=record.completion_id,
                    source_line=record_lines[id(record)],
                    task_reward=record.task_reward,
                    aux_rewards=dict(record.aux_rewards),
                    aux_reward_total=record.aux_reward_total,
                    total_reward=record.total_reward,
                    recomputed_advantage=recomputed,
                    logged_advantage=logged,
                    deviation=deviation,
                )
            )
        max_deviation = max(deviations_in_group) if deviations_in_group else None
        if any(value is None for value in logged_values):
            status = "missing_logged_advantage"
            reason_text: str | None = (
                "At least one candidate has no trainer-reported advantage; no complete "
                "group comparison is claimed."
            )
            group_within: bool | None = None
            missing += 1
        else:
            assert max_deviation is not None
            group_within = max_deviation <= cfg.tolerance
            status = "compared" if group_within else "outside_tolerance"
            reason_text = None
            compared += 1
            within += int(group_within)
            outside += int(not group_within)
            compared_records += len(records_in_group)
        group_rows.append(
            AdvantageGroup(
                step=step,
                group_id=group_id,
                prompt_id=records_in_group[0].prompt_id,
                group_size=len(records_in_group),
                reward_mean=mean,
                reward_std=reward_std,
                denominator_std=denominator_std,
                std_ddof=group_ddof,
                eps=cfg.eps,
                status=status,
                reason=reason_text,
                max_abs_deviation=max_deviation,
                within_tolerance=group_within,
                items=items,
            )
        )

    return AdvantageAuditReport(
        available=True,
        reason=None,
        config=cfg,
        quality=quality,
        total_records=len(records),
        total_groups=len(group_rows),
        compared_records=compared_records,
        records_with_logged_advantage=logged_records,
        records_missing_logged_advantage=len(records) - logged_records,
        record_coverage=float(compared_records / len(records)) if records else None,
        compared_groups=compared,
        within_tolerance_groups=within,
        groups_outside_tolerance=outside,
        groups_missing_logged_advantage=missing,
        groups_insufficient_size=insufficient,
        max_abs_deviation=max(deviations) if deviations else None,
        source_file=source_label,
        groups=group_rows,
    )


def render_advantage_audit_markdown(report: AdvantageAuditReport) -> str:
    """Render group and per-item recomputations without prompt/completion text."""
    if report.config.normalization == "group":
        formula = (
            f"(total_reward - group_mean) / "
            f"(std_group(ddof={report.config.std_ddof}) + eps={report.config.eps:g})"
        )
    elif report.config.normalization == "batch":
        formula = (
            f"(total_reward - group_mean) / "
            f"(std_batch(ddof={report.config.std_ddof}) + eps={report.config.eps:g})"
        )
    else:
        formula = "total_reward - group_mean"
    lines = [
        "# VeriRL Logged Advantage Audit",
        "",
        f"- **Available**: {report.available}",
        f"- **Normalization**: `{report.config.normalization}`",
        f"- **Formula**: `{formula}`",
        f"- **Tolerance**: absolute difference `<= {report.config.tolerance:g}`",
        f"- **Verdict**: `{report.verdict}`",
        f"- **Source file**: `{report.source_file}`"
        if report.source_file is not None
        else "- **Source file**: N/A",
        f"- **Records compared**: {report.compared_records}/{report.total_records}",
        "- **Record coverage**: "
        + (
            f"{report.record_coverage:.1%}"
            if report.record_coverage is not None
            else "N/A"
        ),
        f"- **Records with logged advantage**: {report.records_with_logged_advantage}/"
        f"{report.total_records}; missing: {report.records_missing_logged_advantage}",
        f"- **Groups compared**: {report.compared_groups}/{report.total_groups}",
        f"- **Within tolerance**: {report.within_tolerance_groups}",
        f"- **Outside tolerance**: {report.groups_outside_tolerance}",
        f"- **Missing logged advantage**: {report.groups_missing_logged_advantage}",
        f"- **Insufficient group size**: {report.groups_insufficient_size}",
        f"- **Maximum absolute deviation**: {report.max_abs_deviation}",
        f"- **Passed**: {report.passed}",
        "",
        "The comparison checks scalar advantage recomputation only. It is not a "
        "measurement of gradients, clipping, token-level loss, or optimizer updates.",
    ]
    if reason := report.reason:
        lines.extend(["", f"**Unavailable**: {reason}"])
    for group in report.groups:
        lines.extend(
            [
                "",
                f"## Step {group.step}, group `{group.group_id}`",
                "",
                f"- Prompt ID: `{group.prompt_id}`",
                f"- Group size: {group.group_size}",
                f"- Mean total reward: {group.reward_mean:.9g}",
                f"- Standard deviation: {group.reward_std:.9g} "
                f"(ddof={group.std_ddof})",
                "- Normalization denominator std: "
                + (
                    f"{group.denominator_std:.9g}"
                    if group.denominator_std is not None
                    else "N/A (not applied)"
                ),
                f"- Epsilon: {group.eps:g}",
                f"- Status: `{group.status}`",
                f"- Maximum absolute deviation: {group.max_abs_deviation}",
            ]
        )
        if group.reason:
            lines.append(f"- Reason: {group.reason}")
        if group.items:
            lines.extend(
                [
                    "",
                    "| Completion | Source line | Task | Aux components | Aux weighted | "
                    "Total | Recomputed | Logged | Abs deviation |",
                    "|---|---:|---:|---|---:|---:|---:|---:|---:|",
                ]
            )
            for item in group.items:
                aux = strict_json_dumps(item.aux_rewards, context="aux rewards", indent=None)
                logged = "N/A" if item.logged_advantage is None else (
                    f"{item.logged_advantage:.9g}"
                )
                deviation = "N/A" if item.deviation is None else f"{item.deviation:.3e}"
                task = "N/A" if item.task_reward is None else f"{item.task_reward:.9g}"
                lines.append(
                    f"| `{item.completion_id}` | "
                    f"{item.source_line if item.source_line is not None else 'N/A'} | "
                    f"{task} | `{aux}` | {item.aux_reward_total:.9g} | "
                    f"{item.total_reward:.9g} | {item.recomputed_advantage:.9g} | "
                    f"{logged} | {deviation} |"
                )
    lines.append("")
    return "\n".join(lines)


def write_advantage_audit(
    report: AdvantageAuditReport,
    *,
    md_path: str | Path | None = None,
    json_path: str | Path | None = None,
) -> str:
    """Render Markdown and optionally write Markdown/JSON audit artifacts."""
    json_text = strict_json_dumps(report.to_dict(), context="advantage audit report") + "\n"
    markdown = render_advantage_audit_markdown(report)
    # Serialization is validated before either artifact is created.
    if md_path is not None:
        atomic_write_text(md_path, markdown)
    if json_path is not None:
        atomic_write_text(json_path, json_text)
    return markdown
