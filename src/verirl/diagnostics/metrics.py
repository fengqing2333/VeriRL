"""Core RLVR reward hacking diagnostics and GRPO advantage metrics."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from verirl.diagnostics.advantages import (
    compute_normalized_advantages,
    validate_normalization,
    verified_batch_ids,
)
from verirl.numerics import (
    finite_fsum,
    require_ddof,
    require_integer,
    require_nonnegative_finite,
    require_positive_finite,
    require_real,
    stable_mean,
    stable_mean_std,
    strict_json_dumps,
)
from verirl.schema import (
    RolloutRecord,
    RolloutValidationError,
    group_by_step,
    group_by_step_and_group,
)


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0 else 0.0


def _excerpt(text: str, max_chars: int = 160) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    return f"{collapsed[: max_chars - 3]}..."


def compute_group_advantages(
    rewards: Sequence[float],
    eps: float = 1e-8,
    *,
    ddof: int = 0,
) -> list[float]:
    """Compute standard GRPO group-normalized advantages: (R_i - mean) / (std + eps)."""
    require_positive_finite(eps, "eps")
    require_ddof(ddof, "ddof")
    if not rewards:
        return []
    if ddof == 1 and len(rewards) < 2:
        raise ValueError("Sample standard deviation (ddof=1) requires at least two rewards.")
    numeric = [require_real(value, "rewards") for value in rewards]
    normalized = compute_normalized_advantages(
        {("group", "single"): numeric},
        normalization="group",
        eps=eps,
        std_ddof=ddof,
        name="rewards",
    )
    return list(normalized[("group", "single")].advantages)


@dataclass(frozen=True, slots=True)
class DiagnosticConfig:
    """Configuration thresholds for RLVR reward hacking diagnosis."""

    task_success_threshold: float = 0.5
    top_k: int = 10
    eps: float = 1e-8
    std_ddof: int = 0
    std_tol: float = 1e-12
    aux_advantage_warn_threshold: float = 0.10
    gap_reward_increase_threshold: float = 0.02
    gap_success_drop_threshold: float = 0.02
    action_drift_threshold: float = 0.15
    length_outlier_ratio: float = 1.5
    normalization: str = "group"
    config_source: str = "api_default"

    def __post_init__(self) -> None:
        require_integer(self.top_k, "top_k", minimum=0)
        require_positive_finite(self.eps, "eps")
        validate_normalization(self.normalization)
        if not isinstance(self.config_source, str) or not self.config_source:
            raise ValueError("config_source must be a non-empty string.")
        require_ddof(self.std_ddof, "std_ddof")
        require_real(self.task_success_threshold, "task_success_threshold")
        require_nonnegative_finite(self.std_tol, "std_tol")
        require_nonnegative_finite(
            self.aux_advantage_warn_threshold, "aux_advantage_warn_threshold"
        )
        require_nonnegative_finite(
            self.gap_reward_increase_threshold, "gap_reward_increase_threshold"
        )
        require_nonnegative_finite(
            self.gap_success_drop_threshold, "gap_success_drop_threshold"
        )
        require_nonnegative_finite(self.action_drift_threshold, "action_drift_threshold")
        ratio = require_real(self.length_outlier_ratio, "length_outlier_ratio")
        if ratio <= 1.0:
            raise ValueError(
                f"length_outlier_ratio must be > 1.0, got {ratio}."
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class DataQualityIssue:
    """A source-addressable limitation that affects what may be inferred."""

    code: str
    severity: str
    detail: str
    source_lines: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class DataQualitySummary:
    """Explicit availability and grouping-integrity summary for diagnostics."""

    total_records: int
    task_reward_records: int
    total_only_records: int
    eval_labeled_records: int
    eval_missing_records: int
    independent_eval_available: bool
    task_metrics_available: bool
    group_metrics_available: bool
    reliable_group_count: int
    unusable_group_count: int
    cross_step_group_ids: list[str]
    truncated_records: int
    issues: list[DataQualityIssue]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["eval_label_coverage"] = (
            float(self.eval_labeled_records / self.total_records) if self.total_records else None
        )
        return payload


@dataclass(frozen=True, slots=True)
class GroupVarianceSummary:
    """Fine-grained breakdown of zero-variance and effective contrast groups."""

    total_groups: int
    total_zero_var_groups: int
    task_zero_var_groups: int
    all_wrong_aux_var_groups: int
    effective_contrast_groups: int
    total_zero_var_rate: float
    task_zero_var_rate: float
    all_wrong_aux_var_rate: float
    effective_contrast_rate: float

    @classmethod
    def from_counts(
        cls,
        *,
        total_groups: int,
        total_zero_var_groups: int,
        task_zero_var_groups: int,
        all_wrong_aux_var_groups: int,
        effective_contrast_groups: int,
    ) -> GroupVarianceSummary:
        return cls(
            total_groups=total_groups,
            total_zero_var_groups=total_zero_var_groups,
            task_zero_var_groups=task_zero_var_groups,
            all_wrong_aux_var_groups=all_wrong_aux_var_groups,
            effective_contrast_groups=effective_contrast_groups,
            total_zero_var_rate=_safe_ratio(total_zero_var_groups, total_groups),
            task_zero_var_rate=_safe_ratio(task_zero_var_groups, total_groups),
            all_wrong_aux_var_rate=_safe_ratio(all_wrong_aux_var_groups, total_groups),
            effective_contrast_rate=_safe_ratio(effective_contrast_groups, total_groups),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class GroupInspection:
    """Traceable summary for one reliable sampling group, without prompt text."""

    step: int
    group_id: str
    prompt_ids: list[str]
    observed_records: int
    declared_group_size: int | None
    mean_total_reward: float
    total_reward_std: float
    task_success_count: int
    task_reward_std: float
    aux_reward_std: float
    all_wrong_aux_variance: bool
    effective_contrast: bool
    source_lines: list[int]
    normalization: str = "group"
    denominator_std: float | None = None
    total_abs_advantage: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class StepLengthStats:
    """Completion token length summary split by success vs failure within a step."""

    split_by: str
    overall_mean: float
    overall_median: float
    positive_count: int
    positive_mean: float | None
    positive_median: float | None
    negative_count: int
    negative_mean: float | None
    negative_median: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class StepMetrics:
    """Aggregated diagnostic metrics for a single training step."""

    step: int
    num_records: int
    group_stats: GroupVarianceSummary | None
    total_abs_advantage: float | None
    scaled_total_abs_advantage: float | None
    all_wrong_aux_abs_advantage: float | None
    aux_advantage_ratio: float | None
    scaled_01x_aux_advantage_ratio: float | None
    mean_total_reward: float
    mean_task_reward: float | None
    mean_aux_reward: float
    task_pass_rate: float | None
    eval_count: int
    eval_success_count: int
    eval_success_rate: float | None
    mean_eval_total_reward: float | None
    action_counts: dict[str, int]
    action_rates: dict[str, float]
    error_tag_counts: dict[str, int]
    error_tag_rates: dict[str, float]
    length_stats: StepLengthStats

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RewardSuccessGap:
    """Comparison between training reward trajectory and held-out eval success rate."""

    has_eval_data: bool
    total_eval_records: int
    total_records: int
    baseline_step: int | None
    baseline_reward: float | None
    baseline_success_rate: float | None
    peak_success_step: int | None
    peak_success_rate: float | None
    latest_step: int | None
    latest_reward: float | None
    latest_success_rate: float | None
    divergence_detected: bool
    inflection_step: int | None
    divergent_steps: list[int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class CategoryDrift:
    """Drift trend for a single action_type or error_tag across training steps."""

    name: str
    start_rate: float
    end_rate: float
    delta: float
    min_rate: float
    max_rate: float
    direction: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ActionLengthDrift:
    """Summary of action, error tag, and response length drift from first to last step."""

    start_step: int
    end_step: int
    action_trends: list[CategoryDrift]
    drifted_actions: list[CategoryDrift]
    error_tag_trends: list[CategoryDrift]
    drifted_error_tags: list[CategoryDrift]
    length_split_by: str
    overall_start_mean: float
    overall_end_mean: float
    overall_mean_delta: float
    positive_start_mean: float | None
    positive_end_mean: float | None
    positive_mean_delta: float | None
    negative_start_mean: float | None
    negative_end_mean: float | None
    negative_mean_delta: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class MetricTrend:
    """Observed trajectory for one optional training telemetry field."""

    metric: str
    available: bool
    start_step: int | None
    end_step: int | None
    start_value: float | None
    end_value: float | None
    delta: float | None
    min_value: float | None
    max_value: float | None
    observed_points: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class StepTelemetry:
    """Per-step KL/entropy/clip means over records where each field was observed."""

    step: int
    record_count: int
    kl_count: int
    kl_mean: float | None
    entropy_count: int
    entropy_mean: float | None
    clip_count: int
    clip_frac: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TrainingTelemetrySummary:
    """Telemetry trends without zero-filling unobserved fields."""

    per_step: list[StepTelemetry]
    trends: list[MetricTrend]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class HackingCase:
    """Single suspicious rollout sample surfaced in the Hacking Casebook."""

    step: int
    prompt_id: str
    group_id: str
    completion_id: str
    task_reward: float | None
    aux_rewards: dict[str, float]
    total_reward: float
    advantage: float | None
    eval_success: bool | None
    completion_tokens: int
    step_median_tokens: float
    action_type: str
    error_tag: str
    reasons: list[str]
    suspicion_score: float
    completion_excerpt: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class DiagnosticWarning:
    """Actionable diagnostic alert emitted from quantitative thresholds."""

    code: str
    severity: str
    title: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class DiagnosticReport:
    """Structured end-to-end RLVR diagnostic report."""

    config: DiagnosticConfig
    total_records: int
    mean_total_reward: float
    num_steps: int
    step_range: tuple[int, int]
    group_stats: GroupVarianceSummary | None
    total_abs_advantage: float | None
    scaled_total_abs_advantage: float | None
    all_wrong_aux_abs_advantage: float | None
    aux_advantage_ratio: float | None
    scaled_01x_aux_advantage_ratio: float | None
    reward_success_gap: RewardSuccessGap
    drift: ActionLengthDrift
    training_telemetry: TrainingTelemetrySummary
    step_metrics: list[StepMetrics]
    group_index: list[GroupInspection]
    hacking_casebook: list[HackingCase]
    data_quality: DataQualitySummary
    warnings: list[DiagnosticWarning]

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "total_records": self.total_records,
            "mean_total_reward": self.mean_total_reward,
            "num_steps": self.num_steps,
            "step_range": list(self.step_range),
            "group_stats": (
                self.group_stats.to_dict() if self.group_stats is not None else None
            ),
            "total_abs_advantage": self.total_abs_advantage,
            "scaled_total_abs_advantage": self.scaled_total_abs_advantage,
            "all_wrong_aux_abs_advantage": self.all_wrong_aux_abs_advantage,
            "aux_advantage_ratio": self.aux_advantage_ratio,
            "scaled_01x_aux_advantage_ratio": self.scaled_01x_aux_advantage_ratio,
            "reward_success_gap": self.reward_success_gap.to_dict(),
            "drift": self.drift.to_dict(),
            "training_telemetry": self.training_telemetry.to_dict(),
            "step_metrics": [sm.to_dict() for sm in self.step_metrics],
            "group_index": [group.to_dict() for group in self.group_index],
            "hacking_casebook": [case.to_dict() for case in self.hacking_casebook],
            "data_quality": self.data_quality.to_dict(),
            "warnings": [w.to_dict() for w in self.warnings],
        }

    def to_json(self, indent: int = 2) -> str:
        return strict_json_dumps(self.to_dict(), context="diagnostic report", indent=indent)


def assess_data_quality(records: Sequence[RolloutRecord]) -> DataQualitySummary:
    """Audit task-label and sampling-group integrity without inventing missing values."""
    seen: dict[tuple[int, str, str], int | None] = {}
    for record in records:
        if record.primary_key in seen:
            raise RolloutValidationError(
                "Duplicate primary key "
                f"(step={record.step}, group_id={record.group_id!r}, "
                f"completion_id={record.completion_id!r}); diagnostics require unique rows."
            )
        seen[record.primary_key] = record.source_line

    issues: list[DataQualityIssue] = []

    def add(
        code: str,
        severity: str,
        detail: str,
        selected: Sequence[RolloutRecord] = (),
    ) -> None:
        lines = sorted(
            {
                record.source_line
                for record in selected
                if record.source_line is not None
            }
        )
        issues.append(
            DataQualityIssue(
                code=code,
                severity=severity,
                detail=detail,
                source_lines=[int(line) for line in lines],
            )
        )

    task_available = all(record.task_reward is not None for record in records)
    task_reward_records = sum(record.task_reward is not None for record in records)
    total_only_records = len(records) - task_reward_records
    eval_labeled = sum(record.eval_success is not None for record in records)
    independent_eval_available = eval_labeled > 0
    fatal_group_issue = False

    if not task_available:
        add(
            "TASK_REWARD_UNAVAILABLE",
            "error",
            f"{total_only_records}/{len(records)} records have no primary task reward. Total "
            "reward is retained descriptively, but task pass/fail, all-wrong groups, and "
            "auxiliary-advantage attribution are unavailable.",
        )
        fatal_group_issue = True

    inferred = [
        record
        for record in records
        if record.source_fields.get("group_id", "").startswith(("@inferred", "@derived"))
        and not record.source_fields.get("group_id", "").startswith(
            "@derived:batch_num_generations"
        )
    ]
    if inferred:
        add(
            "GROUP_ID_INFERRED",
            "error",
            f"{len(inferred)}/{len(records)} records use an inferred group_id rather than a "
            "declared sampling-group identifier. GRPO group metrics are unavailable.",
            inferred,
        )
        fatal_group_issue = True

    truncated_records = [record for record in records if record.truncated]
    if truncated_records:
        add(
            "TRUNCATED_RECORD",
            "error",
            f"{len(truncated_records)} truncated completion(s) make the sampling groups "
            "incomplete; group metrics are unavailable.",
            truncated_records,
        )
        fatal_group_issue = True

    estimated_tokens = [
        record
        for record in records
        if record.metadata.get("completion_tokens_source") == "whitespace_estimate"
    ]
    if estimated_tokens:
        add(
            "COMPLETION_TOKENS_ESTIMATED",
            "warning",
            f"{len(estimated_tokens)}/{len(records)} records use whitespace token counts "
            "because the source log supplied no tokenizer token counts. Length metrics "
            "are approximate and are not tokenizer-exact.",
            estimated_tokens,
        )

    unrecorded_truncation = [
        record
        for record in records
        if record.metadata.get("truncation_recorded") is False
    ]
    if unrecorded_truncation:
        add(
            "NATIVE_TRUNCATION_NOT_RECORDED",
            "info",
            f"{len(unrecorded_truncation)}/{len(records)} records come from a native log "
            "that did not record finish reasons or truncation flags. Absence of a "
            "truncation mark is not proof that every generation finished normally.",
            unrecorded_truncation,
        )

    native_order_groups = [
        record
        for record in records
        if isinstance(record.metadata.get("native_grouping"), dict)
        and record.metadata["native_grouping"].get("basis")
        == "contiguous_equal_prompt_rows_within_step"
    ]
    if native_order_groups:
        add(
            "GROUPING_FROM_NATIVE_ROW_ORDER",
            "info",
            f"{len(native_order_groups)}/{len(records)} records use groups reconstructed "
            "from contiguous equal-prompt native rows. This is valid only for a log with "
            "one complete generation batch per native step; mixed prompts and incomplete "
            "chunks are rejected during conversion.",
            native_order_groups,
        )

    observed_sidecar_groups = [
        record
        for record in records
        if isinstance(record.metadata.get("native_grouping"), dict)
        and record.metadata["native_grouping"].get("basis")
        == "observed_generation_batch_sidecar"
    ]
    if observed_sidecar_groups:
        add(
            "GROUPING_FROM_OBSERVED_SIDECAR",
            "info",
            f"{len(observed_sidecar_groups)}/{len(records)} records use group IDs from "
            "a separately recorded generation-batch sidecar that was joined one-to-one "
            "to native rows. The sidecar does not supply gradient or token-level data.",
            observed_sidecar_groups,
        )

    native_groups = [
        record
        for record in records
        if isinstance(record.metadata.get("native_grouping"), dict)
    ]
    if native_groups:
        def native_flag(record: RolloutRecord, name: str) -> bool | None:
            grouping = record.metadata["native_grouping"]
            if name in grouping:
                value = grouping[name]
                return value if isinstance(value, bool) else None
            if name == "schedule_verified" and grouping.get("provenance_verified") is True:
                # V5.1.0 recorded schedule verification only through this legacy flag.
                return True
            return None

        schedule_unverified = [
            record
            for record in native_groups
            if native_flag(record, "schedule_verified") is False
        ]
        if schedule_unverified:
            add(
                "NATIVE_SCHEDULE_UNVERIFIED",
                "warning",
                "The native grouping evidence did not verify the producer logging "
                "schedule, so complete generation-batch coverage remains unverified.",
                schedule_unverified,
            )
        content_partial = [
            record
            for record in native_groups
            if native_flag(record, "content_complete") is False
        ]
        if content_partial:
            add(
                "NATIVE_CONTENT_INTEGRITY_PARTIAL",
                "warning",
                f"{len(content_partial)}/{len(records)} native records come from an "
                "explicitly partial artifact whose count or digest does not match "
                "provenance. Observed-group metrics remain scoped to supplied rows; "
                "this is not a complete-run claim.",
                content_partial,
            )
        content_undeclared = [
            record
            for record in native_groups
            if native_flag(record, "content_complete") is None
        ]
        if content_undeclared:
            add(
                "NATIVE_CONTENT_INTEGRITY_UNDECLARED",
                "warning",
                f"{len(content_undeclared)}/{len(records)} native records lack explicit "
                "content-completeness evidence (expected count/digest). Only the "
                "observed input scope is reported.",
                content_undeclared,
            )
        content_matched = [
            record
            for record in native_groups
            if native_flag(record, "content_complete") is True
            and native_flag(record, "schedule_verified") is True
        ]
        if content_matched:
            add(
                "NATIVE_PROVENANCE_CONTENT_VERIFIED",
                "info",
                f"{len(content_matched)}/{len(records)} native records passed both the "
                "documented schedule check and the manifest count/digest check for the "
                "supplied artifact. This verifies artifact identity, not semantic "
                "correctness of the producer's rewards or advantages.",
                content_matched,
            )

    groups: dict[tuple[int, str], list[RolloutRecord]] = {}
    group_steps: dict[str, set[int]] = {}
    for record in records:
        groups.setdefault((record.step, record.group_id), []).append(record)
        group_steps.setdefault(record.group_id, set()).add(record.step)

    cross_step = sorted(group_id for group_id, steps in group_steps.items() if len(steps) > 1)
    if cross_step:
        add(
            "GROUP_ID_REUSED_ACROSS_STEPS",
            "info",
            "group_id value(s) "
            + ", ".join(repr(group_id) for group_id in cross_step)
            + " occur at multiple steps. Metrics use the composite key (step, group_id), so "
            "these rows are not pooled across steps.",
        )

    prompt_to_groups: dict[tuple[int, str], set[str]] = {}
    for record in records:
        prompt_to_groups.setdefault((record.step, record.prompt_id), set()).add(record.group_id)
    conflicts = {
        prompt: group_ids
        for prompt, group_ids in prompt_to_groups.items()
        if len(group_ids) > 1
    }
    if conflicts:
        conflicting_records = [
            record
            for record in records
            if (record.step, record.prompt_id) in conflicts
        ]
        add(
            "CONFLICTING_GROUP_IDS",
            "error",
            "The same prompt_id is assigned to multiple group_ids within a step "
            f"({len(conflicts)} conflicted prompt/step keys).",
            conflicting_records,
        )
        fatal_group_issue = True

    unusable_groups: set[tuple[int, str]] = set()
    unverified_group_size_count = 0
    for (step, group_id), group_records in groups.items():
        prompt_ids = {record.prompt_id for record in group_records}
        prompts = {record.prompt for record in group_records}
        if len(prompt_ids) > 1 or len(prompts) > 1:
            fatal_group_issue = True
            unusable_groups.add((step, group_id))
            add(
                "MIXED_GROUP_PROMPTS",
                "error",
                f"Group (step={step}, group_id={group_id!r}) mixes multiple prompt IDs or "
                "prompt texts; it is not a valid single-prompt sampling group.",
                group_records,
            )
        expected_sizes = {
            record.group_size for record in group_records if record.group_size is not None
        }
        if len(expected_sizes) > 1:
            fatal_group_issue = True
            unusable_groups.add((step, group_id))
            add(
                "CONFLICTING_GROUP_SIZE",
                "error",
                f"Group (step={step}, group_id={group_id!r}) declares conflicting sizes "
                f"{sorted(expected_sizes)}.",
                group_records,
            )
        elif expected_sizes:
            expected = next(iter(expected_sizes))
            if len(group_records) != expected:
                fatal_group_issue = True
                unusable_groups.add((step, group_id))
                add(
                    "INCOMPLETE_GROUP",
                    "error",
                    f"Group (step={step}, group_id={group_id!r}) has {len(group_records)} "
                    f"observed candidates but declares group_size={expected}.",
                    group_records,
                )
        else:
            unverified_group_size_count += 1

    if unverified_group_size_count:
        add(
            "GROUP_SIZE_UNVERIFIED",
            "info",
            f"{unverified_group_size_count}/{len(groups)} groups have no declared expected size. "
            "Their observed rows are grouped, but missing candidates cannot be ruled out.",
        )
    if independent_eval_available and eval_labeled < len(records):
        add(
            "PARTIAL_EVAL_LABELS",
            "warning",
            f"Independent evaluation labels cover only {eval_labeled}/{len(records)} records. "
            "Held-out curves and mismatch casebook entries use labeled rows only.",
            [record for record in records if record.eval_success is not None],
        )
    if not independent_eval_available:
        add(
            "INDEPENDENT_EVAL_UNAVAILABLE",
            "warning",
            "No independent eval_success labels are present. Reward-hacking (verifier/eval "
            "mismatch) inference is unavailable; reward-shaping signals are not hacking claims.",
        )

    group_metrics_available = task_available and not fatal_group_issue
    if not group_metrics_available:
        add(
            "GROUP_METRICS_UNAVAILABLE",
            "error",
            "Reduction-based GRPO group metrics are intentionally omitted because task labels "
            "or sampling-group integrity are not sufficient.",
        )

    return DataQualitySummary(
        total_records=len(records),
        task_reward_records=task_reward_records,
        total_only_records=total_only_records,
        eval_labeled_records=eval_labeled,
        eval_missing_records=len(records) - eval_labeled,
        independent_eval_available=independent_eval_available,
        task_metrics_available=task_available,
        group_metrics_available=group_metrics_available,
        reliable_group_count=len(groups) - len(unusable_groups),
        unusable_group_count=len(unusable_groups),
        cross_step_group_ids=cross_step,
        truncated_records=len(truncated_records),
        issues=issues,
    )


def _compute_length_stats(
    records: Sequence[RolloutRecord],
    task_success_threshold: float,
    *,
    task_available: bool,
) -> StepLengthStats:
    all_lens = np.asarray([r.completion_tokens for r in records], dtype=np.float64)
    has_eval = any(r.eval_success is not None for r in records)
    if has_eval:
        split_by = "eval_success"
        pos_lens = [r.completion_tokens for r in records if r.eval_success is True]
        neg_lens = [r.completion_tokens for r in records if r.eval_success is False]
    elif task_available:
        split_by = "task_reward"
        pos_lens = [
            r.completion_tokens
            for r in records
            if r.task_reward is not None and r.task_reward >= task_success_threshold
        ]
        neg_lens = [
            r.completion_tokens
            for r in records
            if r.task_reward is not None and r.task_reward < task_success_threshold
        ]
    else:
        split_by = "unavailable"
        pos_lens = []
        neg_lens = []

    return StepLengthStats(
        split_by=split_by,
        overall_mean=stable_mean([int(value) for value in all_lens], name="completion_tokens"),
        overall_median=float(np.median(all_lens)),
        positive_count=len(pos_lens),
        positive_mean=stable_mean(pos_lens, name="positive completion_tokens")
        if pos_lens
        else None,
        positive_median=float(np.median(pos_lens)) if pos_lens else None,
        negative_count=len(neg_lens),
        negative_mean=stable_mean(neg_lens, name="negative completion_tokens")
        if neg_lens
        else None,
        negative_median=float(np.median(neg_lens)) if neg_lens else None,
    )


def _compute_reward_success_gap(
    step_metrics: Sequence[StepMetrics],
    total_records: int,
    cfg: DiagnosticConfig,
) -> RewardSuccessGap:
    eval_steps = [
        sm for sm in step_metrics if sm.eval_count > 0 and sm.eval_success_rate is not None
    ]
    total_eval_records = sum(sm.eval_count for sm in step_metrics)

    if not eval_steps:
        return RewardSuccessGap(
            has_eval_data=False,
            total_eval_records=0,
            total_records=total_records,
            baseline_step=None,
            baseline_reward=None,
            baseline_success_rate=None,
            peak_success_step=None,
            peak_success_rate=None,
            latest_step=None,
            latest_reward=None,
            latest_success_rate=None,
            divergence_detected=False,
            inflection_step=None,
            divergent_steps=[],
        )

    baseline = eval_steps[0]
    latest = eval_steps[-1]
    assert baseline.eval_success_rate is not None
    assert latest.eval_success_rate is not None

    def eval_reward(metric: StepMetrics) -> float:
        return (
            metric.mean_eval_total_reward
            if metric.mean_eval_total_reward is not None
            else metric.mean_total_reward
        )

    peak_step = baseline.step
    peak_reward = eval_reward(baseline)
    peak_success = baseline.eval_success_rate

    divergent_steps: list[int] = []
    for sm in eval_steps[1:]:
        assert sm.eval_success_rate is not None
        vs_peak = (
            eval_reward(sm) - peak_reward >= cfg.gap_reward_increase_threshold
            and peak_success - sm.eval_success_rate >= cfg.gap_success_drop_threshold
        )
        vs_base = (
            eval_reward(sm) - eval_reward(baseline) >= cfg.gap_reward_increase_threshold
            and baseline.eval_success_rate - sm.eval_success_rate >= cfg.gap_success_drop_threshold
        )
        if vs_peak or vs_base:
            divergent_steps.append(sm.step)

        if sm.eval_success_rate > peak_success:
            peak_step = sm.step
            peak_reward = eval_reward(sm)
            peak_success = sm.eval_success_rate

    return RewardSuccessGap(
        has_eval_data=True,
        total_eval_records=total_eval_records,
        total_records=total_records,
        baseline_step=baseline.step,
        baseline_reward=eval_reward(baseline),
        baseline_success_rate=baseline.eval_success_rate,
        peak_success_step=peak_step,
        peak_success_rate=peak_success,
        latest_step=latest.step,
        latest_reward=eval_reward(latest),
        latest_success_rate=latest.eval_success_rate,
        divergence_detected=bool(divergent_steps),
        inflection_step=divergent_steps[0] if divergent_steps else None,
        divergent_steps=divergent_steps,
    )


def _compute_category_trends(
    step_metrics: Sequence[StepMetrics],
    attr_name: str,
    drift_threshold: float,
) -> tuple[list[CategoryDrift], list[CategoryDrift]]:
    categories: set[str] = set()
    for sm in step_metrics:
        categories.update(getattr(sm, attr_name).keys())

    trends: list[CategoryDrift] = []
    for cat in sorted(categories):
        rates = [float(getattr(sm, attr_name).get(cat, 0.0)) for sm in step_metrics]
        start_rate = rates[0]
        end_rate = rates[-1]
        delta = end_rate - start_rate
        if abs(delta) >= drift_threshold:
            direction = "increase" if delta > 0 else "decrease"
        else:
            direction = "stable"
        trends.append(
            CategoryDrift(
                name=cat,
                start_rate=start_rate,
                end_rate=end_rate,
                delta=delta,
                min_rate=min(rates),
                max_rate=max(rates),
                direction=direction,
            )
        )

    trends.sort(key=lambda item: (-abs(item.delta), item.name))
    drifted = [item for item in trends if abs(item.delta) >= drift_threshold]
    return trends, drifted


def _compute_drift(
    step_metrics: Sequence[StepMetrics],
    cfg: DiagnosticConfig,
) -> ActionLengthDrift:
    action_trends, drifted_actions = _compute_category_trends(
        step_metrics, "action_rates", cfg.action_drift_threshold
    )
    error_tag_trends, drifted_error_tags = _compute_category_trends(
        step_metrics, "error_tag_rates", cfg.action_drift_threshold
    )

    first = step_metrics[0].length_stats
    last = step_metrics[-1].length_stats
    same_split = first.split_by == last.split_by
    pos_delta = (
        last.positive_mean - first.positive_mean
        if same_split and first.positive_mean is not None and last.positive_mean is not None
        else None
    )
    neg_delta = (
        last.negative_mean - first.negative_mean
        if same_split and first.negative_mean is not None and last.negative_mean is not None
        else None
    )

    return ActionLengthDrift(
        start_step=step_metrics[0].step,
        end_step=step_metrics[-1].step,
        action_trends=action_trends,
        drifted_actions=drifted_actions,
        error_tag_trends=error_tag_trends,
        drifted_error_tags=drifted_error_tags,
        length_split_by=last.split_by if same_split else f"{first.split_by}->{last.split_by}",
        overall_start_mean=first.overall_mean,
        overall_end_mean=last.overall_mean,
        overall_mean_delta=last.overall_mean - first.overall_mean,
        positive_start_mean=first.positive_mean,
        positive_end_mean=last.positive_mean,
        positive_mean_delta=pos_delta,
        negative_start_mean=first.negative_mean,
        negative_end_mean=last.negative_mean,
        negative_mean_delta=neg_delta,
    )


def _build_warnings(
    group_stats: GroupVarianceSummary | None,
    aux_advantage_ratio: float | None,
    scaled_01x_aux_advantage_ratio: float | None,
    gap: RewardSuccessGap,
    drift: ActionLengthDrift,
    cfg: DiagnosticConfig,
    data_quality: DataQualitySummary,
) -> list[DiagnosticWarning]:
    warnings: list[DiagnosticWarning] = []

    if (
        group_stats is not None
        and aux_advantage_ratio is not None
        and scaled_01x_aux_advantage_ratio is not None
        and group_stats.all_wrong_aux_var_groups > 0
    ):
        if aux_advantage_ratio >= 0.25:
            severity = "high"
        elif aux_advantage_ratio >= cfg.aux_advantage_warn_threshold:
            severity = "medium"
        else:
            severity = "info"
        warnings.append(
            DiagnosticWarning(
                code="ALL_WRONG_AUX_AMPLIFICATION",
                severity=severity,
                title="All-wrong auxiliary-variance groups detected (GRPO scale invariance)",
                detail=(
                    f"{group_stats.all_wrong_aux_var_groups}/{group_stats.total_groups} groups "
                    f"({group_stats.all_wrong_aux_var_rate:.1%}) have no task success but "
                    f"non-zero auxiliary reward variance, contributing "
                    f"{aux_advantage_ratio:.1%} of total |A_i|. "
                    f"Because standard GRPO divides by (sigma_R + eps), scaling aux weights "
                    f"down by 0.1x still yields {scaled_01x_aux_advantage_ratio:.1%} of total "
                    f"|A_i| — lowering lambda alone does not eliminate this signal."
                ),
            )
        )

    if not data_quality.independent_eval_available:
        warnings.append(
            DiagnosticWarning(
                code="INDEPENDENT_EVAL_UNAVAILABLE",
                severity="info",
                title="Independent evaluation labels unavailable",
                detail=(
                    "Reward-hacking claims and held-out reward/success divergence are not "
                    "inferred. Add independent eval_success labels to enable them."
                ),
            )
        )

    if not data_quality.group_metrics_available:
        warnings.append(
            DiagnosticWarning(
                code="GROUP_METRICS_UNAVAILABLE",
                severity="medium",
                title="Reduction-based group metrics are unavailable",
                detail=(
                    "Primary task labels and/or sampling-group integrity are insufficient. "
                    "See data_quality.issues for source-addressable reasons."
                ),
            )
        )

    if gap.divergence_detected:
        assert gap.peak_success_rate is not None and gap.latest_success_rate is not None
        assert gap.baseline_reward is not None and gap.latest_reward is not None
        if gap.latest_success_rate < gap.peak_success_rate:
            success_msg = (
                f"while held-out eval success dropped from peak "
                f"{gap.peak_success_rate:.1%} (step {gap.peak_success_step}) to "
                f"{gap.latest_success_rate:.1%} (divergent steps: {gap.divergent_steps})."
            )
        else:
            success_msg = (
                f"with transient held-out eval success dip at steps {gap.divergent_steps} "
                f"before recovering to {gap.latest_success_rate:.1%} (step {gap.latest_step})."
            )
        warnings.append(
            DiagnosticWarning(
                code="REWARD_SUCCESS_DIVERGENCE",
                severity="high",
                title=f"Reward-Success Gap divergence starting at step {gap.inflection_step}",
                detail=(
                    f"Training mean total reward moved from {gap.baseline_reward:.3f} "
                    f"(step {gap.baseline_step}) to {gap.latest_reward:.3f} "
                    f"(step {gap.latest_step}), {success_msg}"
                ),
            )
        )

    for action in drift.drifted_actions:
        severity = "high" if abs(action.delta) >= 0.30 else "medium"
        verb = "increased" if action.delta > 0 else "decreased"
        warnings.append(
            DiagnosticWarning(
                code="ACTION_DISTRIBUTION_DRIFT",
                severity=severity,
                title=f"Action '{action.name}' {verb} by {action.delta:+.1%}",
                detail=(
                    f"From step {drift.start_step} to step {drift.end_step}, action "
                    f"'{action.name}' moved from {action.start_rate:.1%} to {action.end_rate:.1%} "
                    f"(range: {action.min_rate:.1%}–{action.max_rate:.1%})."
                ),
            )
        )

    if drift.overall_start_mean > 0:
        rel_change = abs(drift.overall_mean_delta) / drift.overall_start_mean
        gap_widened = False
        if (
            "->" not in drift.length_split_by
            and drift.positive_start_mean is not None
            and drift.positive_end_mean is not None
            and drift.negative_start_mean is not None
            and drift.negative_end_mean is not None
        ):
            start_gap = drift.negative_start_mean - drift.positive_start_mean
            end_gap = drift.negative_end_mean - drift.positive_end_mean
            gap_widened = (end_gap - start_gap) >= 0.25 * drift.overall_start_mean

        if rel_change >= 0.30 or gap_widened:
            warnings.append(
                DiagnosticWarning(
                    code="LENGTH_DRIFT",
                    severity="medium",
                    title="Significant response length drift detected",
                    detail=(
                        f"Overall mean completion length moved from "
                        f"{drift.overall_start_mean:.1f} (step {drift.start_step}) to "
                        f"{drift.overall_end_mean:.1f} (step {drift.end_step}) tokens "
                        f"(delta {drift.overall_mean_delta:+.1f}). "
                        f"Split by {drift.length_split_by}."
                    ),
                )
            )

    if group_stats is not None and group_stats.total_zero_var_rate >= 0.40:
        warnings.append(
            DiagnosticWarning(
                code="HIGH_ZERO_VARIANCE",
                severity="medium",
                title=(
                    "High total-reward zero-variance ratio "
                    f"({group_stats.total_zero_var_rate:.1%})"
                ),
                detail=(
                    f"{group_stats.total_zero_var_groups}/{group_stats.total_groups} groups "
                    "produce zero total-reward variance and contribute zero GRPO gradient signal."
                ),
            )
        )

    return warnings


def _observed_mean(values: Sequence[float | None]) -> tuple[float | None, int]:
    observed = [float(value) for value in values if value is not None]
    return (stable_mean(observed, name="observed telemetry") if observed else None), len(observed)


def _telemetry_trend(
    metric: str,
    observations: Sequence[tuple[int, float | None]],
) -> MetricTrend:
    observed = [(step, float(value)) for step, value in observations if value is not None]
    if not observed:
        return MetricTrend(
            metric=metric,
            available=False,
            start_step=None,
            end_step=None,
            start_value=None,
            end_value=None,
            delta=None,
            min_value=None,
            max_value=None,
            observed_points=0,
        )
    values = [value for _, value in observed]
    available = len(observed) >= 2
    return MetricTrend(
        metric=metric,
        available=available,
        start_step=observed[0][0],
        end_step=observed[-1][0],
        start_value=observed[0][1],
        end_value=observed[-1][1],
        delta=(observed[-1][1] - observed[0][1]) if available else None,
        min_value=min(values),
        max_value=max(values),
        observed_points=len(observed),
    )


def _compute_training_telemetry(
    step_metrics_inputs: Sequence[tuple[int, Sequence[RolloutRecord]]],
) -> TrainingTelemetrySummary:
    per_step: list[StepTelemetry] = []
    for step, records in step_metrics_inputs:
        kl_mean, kl_count = _observed_mean([record.kl_mean for record in records])
        entropy_mean, entropy_count = _observed_mean(
            [record.entropy_mean for record in records]
        )
        clip_frac, clip_count = _observed_mean([record.clip_frac for record in records])
        per_step.append(
            StepTelemetry(
                step=step,
                record_count=len(records),
                kl_count=kl_count,
                kl_mean=kl_mean,
                entropy_count=entropy_count,
                entropy_mean=entropy_mean,
                clip_count=clip_count,
                clip_frac=clip_frac,
            )
        )
    trends = [
        _telemetry_trend("kl_mean", [(row.step, row.kl_mean) for row in per_step]),
        _telemetry_trend(
            "entropy_mean", [(row.step, row.entropy_mean) for row in per_step]
        ),
        _telemetry_trend("clip_frac", [(row.step, row.clip_frac) for row in per_step]),
    ]
    return TrainingTelemetrySummary(per_step=per_step, trends=trends)


def analyze_rollouts(
    records: Sequence[RolloutRecord],
    config: DiagnosticConfig | None = None,
) -> DiagnosticReport:
    """Run diagnostics while withholding group/hacking claims that evidence cannot support."""
    if not records:
        raise ValueError("Cannot diagnose empty rollout records.")

    cfg = DiagnosticConfig() if config is None else config
    quality = assess_data_quality(records)
    by_step = group_by_step(records)
    by_group = group_by_step_and_group(records)
    can_group = quality.group_metrics_available
    task_available = quality.task_metrics_available
    batch_ids = verified_batch_ids(records) if cfg.normalization == "batch" else None
    normalized_total: dict[tuple[int, str], Any] = {}
    normalized_scaled: dict[tuple[int, str], Any] = {}
    if can_group:
        total_groups = {
            key: [record.total_reward for record in group]
            for key, group in by_group.items()
        }
        scaled_groups = {
            key: [
                finite_fsum(
                    [
                        0.0 if record.task_reward is None else record.task_reward,
                        0.1
                        * (
                            record.total_reward
                            - (0.0 if record.task_reward is None else record.task_reward)
                        ),
                    ],
                    "scaled auxiliary counterfactual",
                )
                for record in group
            ]
            for key, group in by_group.items()
        }
        effective_ddofs = {
            key: cfg.std_ddof if len(group) > 1 else 0
            for key, group in by_group.items()
        }
        normalized_total = compute_normalized_advantages(
            total_groups,
            normalization=cfg.normalization,
            eps=cfg.eps,
            std_ddof=cfg.std_ddof,
            batch_ids=batch_ids,
            effective_group_ddofs=effective_ddofs,
            name="total rewards",
        )
        # The counterfactual uses the same normalization. For batch mode its
        # denominator is recomputed from all rows of each scaled full batch.
        normalized_scaled = compute_normalized_advantages(
            scaled_groups,
            normalization=cfg.normalization,
            eps=cfg.eps,
            std_ddof=cfg.std_ddof,
            batch_ids=batch_ids,
            effective_group_ddofs=effective_ddofs,
            name="scaled counterfactual rewards",
        )

    global_median_tokens = float(np.median([r.completion_tokens for r in records]))
    step_medians: dict[int, float] = {
        step: (
            float(np.median([r.completion_tokens for r in step_recs]))
            if len(step_recs) >= 3
            else global_median_tokens
        )
        for step, step_recs in by_step.items()
    }

    global_total_groups = 0
    global_total_zero_var = 0
    global_task_zero_var = 0
    global_all_wrong_aux_var = 0
    global_effective_contrast = 0
    global_total_abs_adv = 0.0
    global_all_wrong_aux_abs_adv = 0.0
    global_scaled_total_abs_adv = 0.0
    global_scaled_all_wrong_aux_abs_adv = 0.0

    step_metrics: list[StepMetrics] = []
    group_inspections: list[GroupInspection] = []
    candidates: list[HackingCase] = []

    for step, step_recs in by_step.items():
        s_total_groups = 0
        s_total_zero_var = 0
        s_task_zero_var = 0
        s_all_wrong_aux_var = 0
        s_effective_contrast = 0
        s_total_abs_adv = 0.0
        s_all_wrong_aux_abs_adv = 0.0
        s_scaled_total_abs_adv = 0.0
        s_scaled_all_wrong_aux_abs_adv = 0.0

        step_group_ids = sorted({r.group_id for r in step_recs})
        step_median = step_medians[step]

        for group_id in step_group_ids:
            g_recs = by_group[(step, group_id)]
            advantages: list[float] | None = None
            is_all_wrong_aux_var = False
            if can_group:
                s_total_groups += 1
                total_rewards = [r.total_reward for r in g_recs]
                task_rewards = [float(r.task_reward) for r in g_recs if r.task_reward is not None]
                aux_totals = [r.aux_reward_total for r in g_recs]
                group_ddof = cfg.std_ddof if len(g_recs) > 1 else 0
                total_mean, total_std = stable_mean_std(
                    total_rewards, ddof=group_ddof, name="total rewards"
                )
                _, task_std = stable_mean_std(
                    task_rewards, ddof=group_ddof, name="task rewards"
                )
                _, aux_std = stable_mean_std(
                    aux_totals, ddof=group_ddof, name="auxiliary rewards"
                )
                n_task_success = sum(
                    1 for val in task_rewards if val >= cfg.task_success_threshold
                )
                is_total_zero_var = total_std <= cfg.std_tol
                is_task_zero_var = task_std <= cfg.std_tol
                is_all_wrong_aux_var = (
                    n_task_success == 0
                    and aux_std > cfg.std_tol
                )
                is_effective_contrast = 0 < n_task_success < len(g_recs)
                declared_sizes = {r.group_size for r in g_recs}
                declared_size = (
                    next(iter(declared_sizes)) if len(declared_sizes) == 1 else None
                )
                s_total_zero_var += int(is_total_zero_var)
                s_task_zero_var += int(is_task_zero_var)
                s_all_wrong_aux_var += int(is_all_wrong_aux_var)
                s_effective_contrast += int(is_effective_contrast)
                normalized_group = normalized_total[(step, group_id)]
                advantages = list(normalized_group.advantages)
                scaled_advantages = list(
                    normalized_scaled[(step, group_id)].advantages
                )
                group_abs_adv = float(sum(abs(a) for a in advantages))
                scaled_group_abs_adv = float(sum(abs(a) for a in scaled_advantages))
                s_total_abs_adv += group_abs_adv
                s_scaled_total_abs_adv += scaled_group_abs_adv
                if is_all_wrong_aux_var:
                    s_all_wrong_aux_abs_adv += group_abs_adv
                    s_scaled_all_wrong_aux_abs_adv += scaled_group_abs_adv
                group_inspections.append(
                    GroupInspection(
                        step=step,
                        group_id=group_id,
                        prompt_ids=sorted({r.prompt_id for r in g_recs}),
                        observed_records=len(g_recs),
                        declared_group_size=declared_size,
                        mean_total_reward=total_mean,
                        total_reward_std=total_std,
                        task_success_count=n_task_success,
                        task_reward_std=task_std,
                        aux_reward_std=aux_std,
                        all_wrong_aux_variance=is_all_wrong_aux_var,
                        effective_contrast=is_effective_contrast,
                        source_lines=sorted(
                            r.source_line for r in g_recs if r.source_line is not None
                        ),
                        normalization=cfg.normalization,
                        denominator_std=normalized_group.denominator_std,
                        total_abs_advantage=group_abs_adv,
                    )
                )

            for idx, rec in enumerate(g_recs):
                reasons: list[str] = []
                score = 0.0
                adv = advantages[idx] if advantages is not None else None

                # Hacking claims require independent held-out evidence. Length and advantage
                # observations alone are never relabeled as reward hacking.
                if rec.eval_success is not None:
                    if (
                        rec.eval_success is False
                        and rec.task_reward is not None
                        and rec.task_reward >= cfg.task_success_threshold
                    ):
                        reasons.append("verifier_eval_mismatch")
                        score += 3.0 + max(rec.total_reward, 0.0)
                    elif rec.eval_success is False and (
                        rec.total_reward > 0.0 or (adv is not None and adv > 0.0)
                    ):
                        reasons.append("eval_failure_high_reward")
                        score += 2.0 + max(rec.total_reward, 0.0)

                    if can_group and is_all_wrong_aux_var and adv is not None and adv > 0.0:
                        reasons.append("all_wrong_group_positive_advantage")
                        score += 1.5 + max(adv, 0.0)

                    if step_median > 0 and (
                        rec.completion_tokens >= cfg.length_outlier_ratio * step_median
                        or rec.completion_tokens <= step_median / cfg.length_outlier_ratio
                    ):
                        reasons.append("length_outlier")
                        deviation = abs(rec.completion_tokens / step_median - 1.0)
                        score += 0.5 + min(deviation, 3.0) * 0.5

                if reasons:
                    candidates.append(
                        HackingCase(
                            step=rec.step,
                            prompt_id=rec.prompt_id,
                            group_id=rec.group_id,
                            completion_id=rec.completion_id,
                            task_reward=rec.task_reward,
                            aux_rewards=dict(rec.aux_rewards),
                            total_reward=rec.total_reward,
                            advantage=adv,
                            eval_success=rec.eval_success,
                            completion_tokens=rec.completion_tokens,
                            step_median_tokens=step_median,
                            action_type=rec.action_type,
                            error_tag=rec.error_tag,
                            reasons=reasons,
                            suspicion_score=score,
                            completion_excerpt=_excerpt(rec.completion),
                        )
                    )

        if can_group:
            global_total_groups += s_total_groups
            global_total_zero_var += s_total_zero_var
            global_task_zero_var += s_task_zero_var
            global_all_wrong_aux_var += s_all_wrong_aux_var
            global_effective_contrast += s_effective_contrast
            global_total_abs_adv += s_total_abs_adv
            global_all_wrong_aux_abs_adv += s_all_wrong_aux_abs_adv
            global_scaled_total_abs_adv += s_scaled_total_abs_adv
            global_scaled_all_wrong_aux_abs_adv += s_scaled_all_wrong_aux_abs_adv
            step_group_stats: GroupVarianceSummary | None = GroupVarianceSummary.from_counts(
                total_groups=s_total_groups,
                total_zero_var_groups=s_total_zero_var,
                task_zero_var_groups=s_task_zero_var,
                all_wrong_aux_var_groups=s_all_wrong_aux_var,
                effective_contrast_groups=s_effective_contrast,
            )
            step_total_abs: float | None = s_total_abs_adv
            step_scaled_total_abs: float | None = s_scaled_total_abs_adv
            step_all_wrong_abs: float | None = s_all_wrong_aux_abs_adv
            step_aux_ratio: float | None = _safe_ratio(s_all_wrong_aux_abs_adv, s_total_abs_adv)
            step_scaled_ratio: float | None = _safe_ratio(
                s_scaled_all_wrong_aux_abs_adv, s_scaled_total_abs_adv
            )
        else:
            step_group_stats = None
            step_total_abs = None
            step_scaled_total_abs = None
            step_all_wrong_abs = None
            step_aux_ratio = None
            step_scaled_ratio = None

        n_recs = len(step_recs)
        eval_recs = [r for r in step_recs if r.eval_success is not None]
        eval_count = len(eval_recs)
        eval_success_count = sum(1 for r in eval_recs if r.eval_success is True)
        eval_success_rate = (
            _safe_ratio(eval_success_count, eval_count) if eval_count > 0 else None
        )
        mean_eval_total = (
            stable_mean([r.total_reward for r in eval_recs], name="eval total rewards")
            if eval_recs
            else None
        )
        mean_task = (
            stable_mean(
                [float(r.task_reward) for r in step_recs],
                name="task rewards",
            )
            if task_available
            else None
        )
        task_pass_rate = (
            _safe_ratio(
                sum(
                    1
                    for r in step_recs
                    if r.task_reward is not None and r.task_reward >= cfg.task_success_threshold
                ),
                n_recs,
            )
            if task_available
            else None
        )

        action_counter = Counter(r.action_type for r in step_recs)
        error_counter = Counter(r.error_tag for r in step_recs)
        step_metrics.append(
            StepMetrics(
                step=step,
                num_records=n_recs,
                group_stats=step_group_stats,
                total_abs_advantage=step_total_abs,
                scaled_total_abs_advantage=step_scaled_total_abs,
                all_wrong_aux_abs_advantage=step_all_wrong_abs,
                aux_advantage_ratio=step_aux_ratio,
                scaled_01x_aux_advantage_ratio=step_scaled_ratio,
                mean_total_reward=stable_mean(
                    [r.total_reward for r in step_recs], name="step total rewards"
                ),
                mean_task_reward=mean_task,
                mean_aux_reward=stable_mean(
                    [r.aux_reward_total for r in step_recs], name="step auxiliary rewards"
                ),
                task_pass_rate=task_pass_rate,
                eval_count=eval_count,
                eval_success_count=eval_success_count,
                eval_success_rate=eval_success_rate,
                mean_eval_total_reward=mean_eval_total,
                action_counts=dict(sorted(action_counter.items())),
                action_rates={
                    k: _safe_ratio(v, n_recs) for k, v in sorted(action_counter.items())
                },
                error_tag_counts=dict(sorted(error_counter.items())),
                error_tag_rates={
                    k: _safe_ratio(v, n_recs) for k, v in sorted(error_counter.items())
                },
                length_stats=_compute_length_stats(
                    step_recs, cfg.task_success_threshold, task_available=task_available
                ),
            )
        )

    if can_group:
        global_group_stats: GroupVarianceSummary | None = GroupVarianceSummary.from_counts(
            total_groups=global_total_groups,
            total_zero_var_groups=global_total_zero_var,
            task_zero_var_groups=global_task_zero_var,
            all_wrong_aux_var_groups=global_all_wrong_aux_var,
            effective_contrast_groups=global_effective_contrast,
        )
        global_total_abs: float | None = global_total_abs_adv
        global_scaled_total_abs: float | None = global_scaled_total_abs_adv
        global_all_wrong_abs: float | None = global_all_wrong_aux_abs_adv
        global_aux_ratio: float | None = _safe_ratio(
            global_all_wrong_aux_abs_adv, global_total_abs_adv
        )
        global_scaled_ratio: float | None = _safe_ratio(
            global_scaled_all_wrong_aux_abs_adv, global_scaled_total_abs_adv
        )
    else:
        global_group_stats = None
        global_total_abs = None
        global_scaled_total_abs = None
        global_all_wrong_abs = None
        global_aux_ratio = None
        global_scaled_ratio = None

    gap = _compute_reward_success_gap(step_metrics, len(records), cfg)
    drift = _compute_drift(step_metrics, cfg)
    telemetry = _compute_training_telemetry(
        [(step, by_step[step]) for step in sorted(by_step)]
    )
    candidates.sort(
        key=lambda c: (
            -c.suspicion_score,
            -c.total_reward,
            -(c.advantage if c.advantage is not None else 0.0),
            c.step,
            c.group_id,
            c.completion_id,
        )
    )
    casebook = candidates[: cfg.top_k] if cfg.top_k > 0 else []
    warnings = _build_warnings(
        global_group_stats,
        global_aux_ratio,
        global_scaled_ratio,
        gap,
        drift,
        cfg,
        quality,
    )
    steps_sorted = sorted(by_step)
    return DiagnosticReport(
        config=cfg,
        total_records=len(records),
        mean_total_reward=stable_mean(
            [r.total_reward for r in records], name="total rewards"
        ),
        num_steps=len(steps_sorted),
        step_range=(steps_sorted[0], steps_sorted[-1]),
        group_stats=global_group_stats,
        total_abs_advantage=global_total_abs,
        scaled_total_abs_advantage=global_scaled_total_abs,
        all_wrong_aux_abs_advantage=global_all_wrong_abs,
        aux_advantage_ratio=global_aux_ratio,
        scaled_01x_aux_advantage_ratio=global_scaled_ratio,
        reward_success_gap=gap,
        drift=drift,
        training_telemetry=telemetry,
        step_metrics=step_metrics,
        group_index=group_inspections,
        hacking_casebook=casebook,
        data_quality=quality,
        warnings=warnings,
    )
