"""Compare trainer-reported advantages with a documented scalar recomputation.

The recomputation uses observed group membership, logged rewards, and declared
weights. It does not claim to reproduce token-level loss, clipping, or gradients.
Missing trainer advantages stay missing and are never replaced by recomputed ones.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from verirl.diagnostics.advantages import (
    compute_normalized_advantages,
    validate_normalization,
    verified_batch_ids,
)
from verirl.diagnostics.metrics import (
    DataQualitySummary,
    assess_data_quality,
)
from verirl.numerics import (
    atomic_write_text,
    require_ddof,
    require_integer,
    require_nonnegative_finite,
    require_positive_finite,
    stable_mean,
    strict_json_dumps,
)
from verirl.path_safety import PathEntries, ensure_safe_output_paths
from verirl.schema import RolloutRecord


@dataclass(frozen=True, slots=True)
class AdvantageAuditConfig:
    """Formula settings that must match the trainer configuration being checked."""

    eps: float = 1e-8
    std_ddof: int = 0
    tolerance: float = 1e-5
    normalization: str = "group"
    config_source: str = "api_default"

    def __post_init__(self) -> None:
        require_positive_finite(self.eps, "eps")
        require_ddof(self.std_ddof, "std_ddof")
        require_nonnegative_finite(self.tolerance, "tolerance")
        validate_normalization(self.normalization)
        if not isinstance(self.config_source, str) or not self.config_source:
            raise ValueError("config_source must be a non-empty string.")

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
    inconsistent_records: int
    missing_logged_advantage_records: int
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
    groups_with_mixed_evidence: int
    groups_insufficient_size: int
    max_abs_deviation: float | None
    source_file: str | None
    schedule_verified: bool | None
    content_complete: bool | None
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
        return bool(
            verdict == "consistent"
            and self.schedule_verified is not False
            and self.content_complete is not False
        )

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
            "groups_with_mixed_evidence": self.groups_with_mixed_evidence,
            "groups_insufficient_size": self.groups_insufficient_size,
            "max_abs_deviation": self.max_abs_deviation,
            "source_file": self.source_file,
            "schedule_verified": self.schedule_verified,
            "content_complete": self.content_complete,
            "verdict": self.verdict,
            "passed": self.passed,
            "groups": [group.to_dict() for group in self.groups],
        }


def _aggregate_evidence(
    records: Sequence[RolloutRecord],
) -> tuple[bool | None, bool | None]:
    """Aggregate native provenance flags without upgrading legacy unknowns."""
    native_groups = [
        record.metadata["native_grouping"]
        for record in records
        if isinstance(record.metadata.get("native_grouping"), dict)
    ]
    if not native_groups:
        return None, None

    def schedule(grouping: dict[str, Any]) -> bool | None:
        if grouping.get("integrity_status") == "no_provenance":
            # No manifest was supplied, so schedule verification was never
            # attempted. This is unknown evidence, not a failed check.
            return None
        if "schedule_verified" in grouping:
            value = grouping["schedule_verified"]
            return value if isinstance(value, bool) else None
        legacy = grouping.get("provenance_verified")
        return legacy if isinstance(legacy, bool) else None

    def content(grouping: dict[str, Any]) -> bool | None:
        value = grouping.get("content_complete")
        return value if isinstance(value, bool) else None

    schedule_values = [schedule(grouping) for grouping in native_groups]
    content_values = [content(grouping) for grouping in native_groups]
    schedule_result: bool | None
    if any(value is False for value in schedule_values):
        schedule_result = False
    elif all(value is True for value in schedule_values):
        schedule_result = True
    else:
        schedule_result = None
    content_result: bool | None
    if any(value is False for value in content_values):
        content_result = False
    elif all(value is True for value in content_values):
        content_result = True
    else:
        content_result = None
    return schedule_result, content_result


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
            id(record): int(line) for record, line in zip(records, input_lines, strict=True)
        }
    else:
        record_lines = {
            id(record): record.source_line if record.source_line is not None else i + 1
            for i, record in enumerate(records)
        }
    source_label = None if source_file is None else str(source_file)
    logged_records = sum(record.logged_advantage is not None for record in records)
    schedule_verified, content_complete = _aggregate_evidence(records)
    batch_ids = verified_batch_ids(records) if cfg.normalization == "batch" else None
    quality = assess_data_quality(records)
    if not quality.group_metrics_available:
        reasons = "; ".join(f"{issue.code}: {issue.detail}" for issue in quality.issues)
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
            groups_with_mixed_evidence=0,
            groups_insufficient_size=0,
            max_abs_deviation=None,
            source_file=source_label,
            schedule_verified=schedule_verified,
            content_complete=content_complete,
            groups=[],
        )

    grouped: dict[tuple[int, str], list[RolloutRecord]] = defaultdict(list)
    for record in records:
        grouped[(record.step, record.group_id)].append(record)
    eligible: dict[tuple[int, str], list[float]] = {}
    effective_ddofs: dict[tuple[int, str], int] = {}
    for key, records_in_group in grouped.items():
        if cfg.std_ddof == 1 and len(records_in_group) < 2:
            continue
        eligible[key] = [record.total_reward for record in records_in_group]
        effective_ddofs[key] = cfg.std_ddof if len(records_in_group) > 1 else 0
    normalized = compute_normalized_advantages(
        eligible,
        normalization=cfg.normalization,
        eps=cfg.eps,
        std_ddof=cfg.std_ddof,
        batch_ids=batch_ids,
        effective_group_ddofs=effective_ddofs,
        name="total rewards",
    )

    group_rows: list[AdvantageGroup] = []
    compared = within = outside = missing = insufficient = mixed = 0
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
                    inconsistent_records=0,
                    missing_logged_advantage_records=sum(
                        record.logged_advantage is None for record in records_in_group
                    ),
                    items=[],
                )
            )
            insufficient += 1
            continue

        group_ddof = effective_ddofs[(step, group_id)]
        normalized_group = normalized[(step, group_id)]
        reward_std = normalized_group.std
        denominator_std = normalized_group.denominator_std
        recomputed_values = list(normalized_group.advantages)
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
        missing_count = sum(value is None for value in logged_values)
        inconsistent_records = sum(
            item.deviation is not None and item.deviation > cfg.tolerance for item in items
        )
        confirmed_inconsistent = inconsistent_records > 0
        if missing_count:
            missing += 1
        if confirmed_inconsistent:
            outside += 1
            group_within: bool | None = False
            status = "outside_tolerance"
            if missing_count:
                mixed += 1
                reason_text = (
                    f"Confirmed {inconsistent_records} candidate(s) outside tolerance "
                    f"and {missing_count} candidate(s) with no logged advantage. "
                    "Both evidence gaps and the confirmed deviation are retained."
                )
            else:
                reason_text = f"Confirmed {inconsistent_records} candidate(s) outside tolerance."
            if not missing_count:
                compared += 1
                compared_records += len(records_in_group)
        elif missing_count:
            status = "missing_logged_advantage"
            reason_text = (
                "At least one candidate has no trainer-reported advantage; no complete "
                "group comparison is claimed. No deviation beyond tolerance was "
                "confirmed among the logged rows."
            )
            group_within = None
        else:
            assert max_deviation is not None
            group_within = True
            status = "compared"
            reason_text = None
            compared += 1
            within += 1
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
                inconsistent_records=inconsistent_records,
                missing_logged_advantage_records=missing_count,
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
        groups_with_mixed_evidence=mixed,
        groups_insufficient_size=insufficient,
        max_abs_deviation=max(deviations) if deviations else None,
        source_file=source_label,
        schedule_verified=schedule_verified,
        content_complete=content_complete,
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
        f"- **Configuration source**: `{report.config.config_source}`",
        f"- **Tolerance**: absolute difference `<= {report.config.tolerance:g}`",
        f"- **Verdict**: `{report.verdict}`",
        f"- **Source schedule verified**: {report.schedule_verified}",
        f"- **Source content complete**: {report.content_complete}",
        f"- **Source file**: `{report.source_file}`"
        if report.source_file is not None
        else "- **Source file**: N/A",
        f"- **Records compared**: {report.compared_records}/{report.total_records}",
        "- **Record coverage**: "
        + (f"{report.record_coverage:.1%}" if report.record_coverage is not None else "N/A"),
        f"- **Records with logged advantage**: {report.records_with_logged_advantage}/"
        f"{report.total_records}; missing: {report.records_missing_logged_advantage}",
        f"- **Groups compared**: {report.compared_groups}/{report.total_groups}",
        f"- **Within tolerance**: {report.within_tolerance_groups}",
        f"- **Outside tolerance**: {report.groups_outside_tolerance}",
        f"- **Missing logged advantage**: {report.groups_missing_logged_advantage}",
        f"- **Groups with confirmed deviation and missing evidence**: "
        f"{report.groups_with_mixed_evidence}",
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
                f"- Standard deviation: {group.reward_std:.9g} (ddof={group.std_ddof})",
                "- Normalization denominator std: "
                + (
                    f"{group.denominator_std:.9g}"
                    if group.denominator_std is not None
                    else "N/A (not applied)"
                ),
                f"- Epsilon: {group.eps:g}",
                f"- Status: `{group.status}`",
                f"- Maximum absolute deviation: {group.max_abs_deviation}",
                f"- Inconsistent candidates: {group.inconsistent_records}",
                f"- Missing logged advantages in group: {group.missing_logged_advantage_records}",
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
                logged = (
                    "N/A" if item.logged_advantage is None else (f"{item.logged_advantage:.9g}")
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
    protected_inputs: PathEntries | None = None,
) -> str:
    """Render Markdown and optionally write Markdown/JSON audit artifacts."""
    json_text = strict_json_dumps(report.to_dict(), context="advantage audit report") + "\n"
    markdown = render_advantage_audit_markdown(report)
    ensure_safe_output_paths(protected_inputs, {"--out": md_path, "--json": json_path})
    # Serialization is validated before either artifact is created.
    if md_path is not None:
        atomic_write_text(md_path, markdown)
    if json_path is not None:
        atomic_write_text(json_path, json_text)
    return markdown
