"""Compare trainer-reported advantages with a documented scalar recomputation.

The recomputation uses observed group membership, logged rewards, and declared
weights. It does not claim to reproduce token-level loss, clipping, or gradients.
Missing trainer advantages stay missing and are never replaced by recomputed ones.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from verirl.diagnostics.metrics import (
    DataQualitySummary,
    assess_data_quality,
    compute_group_advantages,
)
from verirl.schema import RolloutRecord


@dataclass(frozen=True, slots=True)
class AdvantageAuditConfig:
    """Formula settings that must match the trainer configuration being checked."""

    eps: float = 1e-8
    std_ddof: int = 0
    tolerance: float = 1e-5

    def __post_init__(self) -> None:
        if self.eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {self.eps}.")
        if self.std_ddof not in (0, 1):
            raise ValueError(f"std_ddof must be 0 or 1, got {self.std_ddof}.")
        if self.tolerance < 0.0:
            raise ValueError(f"tolerance must be >= 0, got {self.tolerance}.")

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
    compared_groups: int
    within_tolerance_groups: int
    groups_outside_tolerance: int
    groups_missing_logged_advantage: int
    groups_insufficient_size: int
    max_abs_deviation: float | None
    groups: list[AdvantageGroup]

    @property
    def passed(self) -> bool | None:
        if not self.available:
            return None
        if self.groups_missing_logged_advantage or self.groups_insufficient_size:
            return False
        return self.compared_groups > 0 and self.groups_outside_tolerance == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "reason": self.reason,
            "config": self.config.to_dict(),
            "quality": self.quality.to_dict(),
            "total_records": self.total_records,
            "total_groups": self.total_groups,
            "compared_groups": self.compared_groups,
            "within_tolerance_groups": self.within_tolerance_groups,
            "groups_outside_tolerance": self.groups_outside_tolerance,
            "groups_missing_logged_advantage": self.groups_missing_logged_advantage,
            "groups_insufficient_size": self.groups_insufficient_size,
            "max_abs_deviation": self.max_abs_deviation,
            "passed": self.passed,
            "groups": [group.to_dict() for group in self.groups],
        }


def audit_logged_advantages(
    records: Sequence[RolloutRecord],
    config: AdvantageAuditConfig | None = None,
) -> AdvantageAuditReport:
    """Recompute scalar advantages and compare them with ``logged_advantage``."""
    if not records:
        raise ValueError("Cannot audit advantages for empty records.")
    cfg = AdvantageAuditConfig() if config is None else config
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
            compared_groups=0,
            within_tolerance_groups=0,
            groups_outside_tolerance=0,
            groups_missing_logged_advantage=0,
            groups_insufficient_size=0,
            max_abs_deviation=None,
            groups=[],
        )

    grouped: dict[tuple[int, str], list[RolloutRecord]] = defaultdict(list)
    for record in records:
        grouped[(record.step, record.group_id)].append(record)

    group_rows: list[AdvantageGroup] = []
    compared = within = outside = missing = insufficient = 0
    deviations: list[float] = []
    for (step, group_id), records_in_group in sorted(grouped.items()):
        records_in_group.sort(key=lambda record: record.completion_id)
        total_rewards = [record.total_reward for record in records_in_group]
        mean = sum(total_rewards) / len(total_rewards)
        if cfg.std_ddof == 1 and len(records_in_group) < 2:
            group_rows.append(
                AdvantageGroup(
                    step=step,
                    group_id=group_id,
                    prompt_id=records_in_group[0].prompt_id,
                    group_size=len(records_in_group),
                    reward_mean=mean,
                    reward_std=0.0,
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
        recomputed_values = compute_group_advantages(
            total_rewards,
            eps=cfg.eps,
            ddof=group_ddof,
        )
        squared = sum((value - mean) ** 2 for value in total_rewards)
        variance = squared / (len(total_rewards) - group_ddof)
        reward_std = variance**0.5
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
                    source_line=record.source_line,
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
        group_rows.append(
            AdvantageGroup(
                step=step,
                group_id=group_id,
                prompt_id=records_in_group[0].prompt_id,
                group_size=len(records_in_group),
                reward_mean=mean,
                reward_std=reward_std,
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
        compared_groups=compared,
        within_tolerance_groups=within,
        groups_outside_tolerance=outside,
        groups_missing_logged_advantage=missing,
        groups_insufficient_size=insufficient,
        max_abs_deviation=max(deviations) if deviations else None,
        groups=group_rows,
    )


def render_advantage_audit_markdown(report: AdvantageAuditReport) -> str:
    """Render group and per-item recomputations without prompt/completion text."""
    lines = [
        "# VeriRL Logged Advantage Audit",
        "",
        f"- **Available**: {report.available}",
        f"- **Formula**: `(total_reward - group_mean) / "
        f"(std(ddof={report.config.std_ddof}) + eps={report.config.eps:g})`",
        f"- **Tolerance**: absolute difference `<= {report.config.tolerance:g}`",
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
                aux = json.dumps(item.aux_rewards, sort_keys=True)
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
    markdown = render_advantage_audit_markdown(report)
    if md_path is not None:
        target = Path(md_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(markdown, encoding="utf-8", newline="\n")
    if json_path is not None:
        target = Path(json_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    return markdown
