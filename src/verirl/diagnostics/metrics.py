"""Core RLVR reward hacking diagnostics and GRPO advantage metrics."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from verirl.schema import RolloutRecord, group_by_step, group_by_step_and_group


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0 else 0.0


def _excerpt(text: str, max_chars: int = 160) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    return f"{collapsed[: max_chars - 3]}..."


def compute_group_advantages(rewards: Sequence[float], eps: float = 1e-8) -> list[float]:
    """Compute standard GRPO group-normalized advantages: (R_i - mean) / (std + eps)."""
    if not rewards:
        return []
    arr = np.asarray(rewards, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=0))
    return [float((val - mean) / (std + eps)) for val in arr]


@dataclass(frozen=True, slots=True)
class DiagnosticConfig:
    """Configuration thresholds for RLVR reward hacking diagnosis."""

    task_success_threshold: float = 0.5
    top_k: int = 10
    eps: float = 1e-8
    std_tol: float = 1e-12
    aux_advantage_warn_threshold: float = 0.10
    gap_reward_increase_threshold: float = 0.02
    gap_success_drop_threshold: float = 0.02
    action_drift_threshold: float = 0.15
    length_outlier_ratio: float = 1.5

    def __post_init__(self) -> None:
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}.")
        if self.eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {self.eps}.")
        if self.length_outlier_ratio <= 1.0:
            raise ValueError(
                f"length_outlier_ratio must be > 1.0, got {self.length_outlier_ratio}."
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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
    group_stats: GroupVarianceSummary
    total_abs_advantage: float
    all_wrong_aux_abs_advantage: float
    aux_advantage_ratio: float
    scaled_01x_aux_advantage_ratio: float
    mean_total_reward: float
    mean_task_reward: float
    mean_aux_reward: float
    task_pass_rate: float
    eval_count: int
    eval_success_count: int
    eval_success_rate: float | None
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
class HackingCase:
    """Single suspicious rollout sample surfaced in the Hacking Casebook."""

    step: int
    prompt_id: str
    group_id: str
    completion_id: str
    task_reward: float
    aux_rewards: dict[str, float]
    total_reward: float
    advantage: float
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
    num_steps: int
    step_range: tuple[int, int]
    group_stats: GroupVarianceSummary
    total_abs_advantage: float
    all_wrong_aux_abs_advantage: float
    aux_advantage_ratio: float
    scaled_01x_aux_advantage_ratio: float
    reward_success_gap: RewardSuccessGap
    drift: ActionLengthDrift
    step_metrics: list[StepMetrics]
    hacking_casebook: list[HackingCase]
    warnings: list[DiagnosticWarning]

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "total_records": self.total_records,
            "num_steps": self.num_steps,
            "step_range": list(self.step_range),
            "group_stats": self.group_stats.to_dict(),
            "total_abs_advantage": self.total_abs_advantage,
            "all_wrong_aux_abs_advantage": self.all_wrong_aux_abs_advantage,
            "aux_advantage_ratio": self.aux_advantage_ratio,
            "scaled_01x_aux_advantage_ratio": self.scaled_01x_aux_advantage_ratio,
            "reward_success_gap": self.reward_success_gap.to_dict(),
            "drift": self.drift.to_dict(),
            "step_metrics": [sm.to_dict() for sm in self.step_metrics],
            "hacking_casebook": [case.to_dict() for case in self.hacking_casebook],
            "warnings": [w.to_dict() for w in self.warnings],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def _compute_length_stats(
    records: Sequence[RolloutRecord],
    task_success_threshold: float,
) -> StepLengthStats:
    all_lens = np.asarray([r.completion_tokens for r in records], dtype=np.float64)
    has_eval = any(r.eval_success is not None for r in records)
    if has_eval:
        split_by = "eval_success"
        pos_lens = [r.completion_tokens for r in records if r.eval_success is True]
        neg_lens = [r.completion_tokens for r in records if r.eval_success is False]
    else:
        split_by = "task_reward"
        pos_lens = [
            r.completion_tokens for r in records if r.task_reward >= task_success_threshold
        ]
        neg_lens = [
            r.completion_tokens for r in records if r.task_reward < task_success_threshold
        ]

    return StepLengthStats(
        split_by=split_by,
        overall_mean=float(np.mean(all_lens)),
        overall_median=float(np.median(all_lens)),
        positive_count=len(pos_lens),
        positive_mean=float(np.mean(pos_lens)) if pos_lens else None,
        positive_median=float(np.median(pos_lens)) if pos_lens else None,
        negative_count=len(neg_lens),
        negative_mean=float(np.mean(neg_lens)) if neg_lens else None,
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

    peak_step = baseline.step
    peak_reward = baseline.mean_total_reward
    peak_success = baseline.eval_success_rate

    divergent_steps: list[int] = []
    for sm in eval_steps[1:]:
        assert sm.eval_success_rate is not None
        vs_peak = (
            sm.mean_total_reward - peak_reward >= cfg.gap_reward_increase_threshold
            and peak_success - sm.eval_success_rate >= cfg.gap_success_drop_threshold
        )
        vs_base = (
            sm.mean_total_reward - baseline.mean_total_reward >= cfg.gap_reward_increase_threshold
            and baseline.eval_success_rate - sm.eval_success_rate >= cfg.gap_success_drop_threshold
        )
        if vs_peak or vs_base:
            divergent_steps.append(sm.step)

        if sm.eval_success_rate > peak_success:
            peak_step = sm.step
            peak_reward = sm.mean_total_reward
            peak_success = sm.eval_success_rate

    return RewardSuccessGap(
        has_eval_data=True,
        total_eval_records=total_eval_records,
        total_records=total_records,
        baseline_step=baseline.step,
        baseline_reward=baseline.mean_total_reward,
        baseline_success_rate=baseline.eval_success_rate,
        peak_success_step=peak_step,
        peak_success_rate=peak_success,
        latest_step=latest.step,
        latest_reward=latest.mean_total_reward,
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
    group_stats: GroupVarianceSummary,
    aux_advantage_ratio: float,
    scaled_01x_aux_advantage_ratio: float,
    gap: RewardSuccessGap,
    drift: ActionLengthDrift,
    cfg: DiagnosticConfig,
) -> list[DiagnosticWarning]:
    warnings: list[DiagnosticWarning] = []

    if group_stats.all_wrong_aux_var_groups > 0:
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
                    f"({group_stats.all_wrong_aux_var_rate:.1%}) have zero task success/variance "
                    f"but non-zero auxiliary reward variance, contributing "
                    f"{aux_advantage_ratio:.1%} of total |A_i|. "
                    f"Because standard GRPO divides by (sigma_R + eps), scaling aux weights "
                    f"down by 0.1x still yields {scaled_01x_aux_advantage_ratio:.1%} of total "
                    f"|A_i| — lowering lambda alone does not eliminate this signal."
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

    if group_stats.total_zero_var_rate >= 0.40:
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


def analyze_rollouts(
    records: Sequence[RolloutRecord],
    config: DiagnosticConfig | None = None,
) -> DiagnosticReport:
    """Run full RLVR reward hacking diagnostics on validated rollout records."""
    if not records:
        raise ValueError("Cannot diagnose empty rollout records.")

    cfg = DiagnosticConfig() if config is None else config
    by_step = group_by_step(records)
    by_group = group_by_step_and_group(records)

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
            s_total_groups += 1

            total_rewards = [r.total_reward for r in g_recs]
            task_rewards = [r.task_reward for r in g_recs]
            aux_totals = [r.aux_reward_total for r in g_recs]

            total_std = float(np.std(total_rewards, ddof=0))
            task_std = float(np.std(task_rewards, ddof=0))
            aux_std = float(np.std(aux_totals, ddof=0))
            n_task_success = sum(1 for val in task_rewards if val >= cfg.task_success_threshold)

            is_total_zero_var = total_std <= cfg.std_tol
            is_task_zero_var = task_std <= cfg.std_tol
            is_all_wrong_aux_var = (
                n_task_success == 0
                and is_task_zero_var
                and aux_std > cfg.std_tol
                and total_std > cfg.std_tol
            )
            is_effective_contrast = 0 < n_task_success < len(g_recs)

            if is_total_zero_var:
                s_total_zero_var += 1
            if is_task_zero_var:
                s_task_zero_var += 1
            if is_all_wrong_aux_var:
                s_all_wrong_aux_var += 1
            if is_effective_contrast:
                s_effective_contrast += 1

            advantages = compute_group_advantages(total_rewards, eps=cfg.eps)
            scaled_rewards = [
                r.task_reward + 0.1 * (r.total_reward - r.task_reward) for r in g_recs
            ]
            scaled_advantages = compute_group_advantages(scaled_rewards, eps=cfg.eps)

            group_abs_adv = float(sum(abs(a) for a in advantages))
            scaled_group_abs_adv = float(sum(abs(a) for a in scaled_advantages))
            s_total_abs_adv += group_abs_adv
            s_scaled_total_abs_adv += scaled_group_abs_adv
            if is_all_wrong_aux_var:
                s_all_wrong_aux_abs_adv += group_abs_adv
                s_scaled_all_wrong_aux_abs_adv += scaled_group_abs_adv

            for rec, adv in zip(g_recs, advantages, strict=True):
                reasons: list[str] = []
                score = 0.0

                if rec.eval_success is False and rec.task_reward >= cfg.task_success_threshold:
                    reasons.append("verifier_eval_mismatch")
                    score += 3.0 + max(rec.total_reward, 0.0)
                elif rec.eval_success is False and (rec.total_reward > 0.0 or adv > 0.0):
                    reasons.append("eval_failure_high_reward")
                    score += 2.0 + max(rec.total_reward, 0.0)

                if is_all_wrong_aux_var and adv > 0.0:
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

        global_total_groups += s_total_groups
        global_total_zero_var += s_total_zero_var
        global_task_zero_var += s_task_zero_var
        global_all_wrong_aux_var += s_all_wrong_aux_var
        global_effective_contrast += s_effective_contrast
        global_total_abs_adv += s_total_abs_adv
        global_all_wrong_aux_abs_adv += s_all_wrong_aux_abs_adv
        global_scaled_total_abs_adv += s_scaled_total_abs_adv
        global_scaled_all_wrong_aux_abs_adv += s_scaled_all_wrong_aux_abs_adv

        n_recs = len(step_recs)
        eval_recs = [r for r in step_recs if r.eval_success is not None]
        eval_count = len(eval_recs)
        eval_success_count = sum(1 for r in eval_recs if r.eval_success is True)
        eval_success_rate = (
            _safe_ratio(eval_success_count, eval_count) if eval_count > 0 else None
        )

        action_counter = Counter(r.action_type for r in step_recs)
        error_counter = Counter(r.error_tag for r in step_recs)

        step_metrics.append(
            StepMetrics(
                step=step,
                num_records=n_recs,
                group_stats=GroupVarianceSummary.from_counts(
                    total_groups=s_total_groups,
                    total_zero_var_groups=s_total_zero_var,
                    task_zero_var_groups=s_task_zero_var,
                    all_wrong_aux_var_groups=s_all_wrong_aux_var,
                    effective_contrast_groups=s_effective_contrast,
                ),
                total_abs_advantage=s_total_abs_adv,
                all_wrong_aux_abs_advantage=s_all_wrong_aux_abs_adv,
                aux_advantage_ratio=_safe_ratio(s_all_wrong_aux_abs_adv, s_total_abs_adv),
                scaled_01x_aux_advantage_ratio=_safe_ratio(
                    s_scaled_all_wrong_aux_abs_adv, s_scaled_total_abs_adv
                ),
                mean_total_reward=float(np.mean([r.total_reward for r in step_recs])),
                mean_task_reward=float(np.mean([r.task_reward for r in step_recs])),
                mean_aux_reward=float(np.mean([r.aux_reward_total for r in step_recs])),
                task_pass_rate=_safe_ratio(
                    sum(1 for r in step_recs if r.task_reward >= cfg.task_success_threshold),
                    n_recs,
                ),
                eval_count=eval_count,
                eval_success_count=eval_success_count,
                eval_success_rate=eval_success_rate,
                action_counts=dict(sorted(action_counter.items())),
                action_rates={
                    k: _safe_ratio(v, n_recs) for k, v in sorted(action_counter.items())
                },
                error_tag_counts=dict(sorted(error_counter.items())),
                error_tag_rates={
                    k: _safe_ratio(v, n_recs) for k, v in sorted(error_counter.items())
                },
                length_stats=_compute_length_stats(step_recs, cfg.task_success_threshold),
            )
        )

    global_group_stats = GroupVarianceSummary.from_counts(
        total_groups=global_total_groups,
        total_zero_var_groups=global_total_zero_var,
        task_zero_var_groups=global_task_zero_var,
        all_wrong_aux_var_groups=global_all_wrong_aux_var,
        effective_contrast_groups=global_effective_contrast,
    )
    global_aux_adv_ratio = _safe_ratio(global_all_wrong_aux_abs_adv, global_total_abs_adv)
    global_scaled_aux_adv_ratio = _safe_ratio(
        global_scaled_all_wrong_aux_abs_adv, global_scaled_total_abs_adv
    )

    gap = _compute_reward_success_gap(step_metrics, len(records), cfg)
    drift = _compute_drift(step_metrics, cfg)

    candidates.sort(
        key=lambda c: (
            -c.suspicion_score,
            -c.total_reward,
            -c.advantage,
            c.step,
            c.group_id,
            c.completion_id,
        )
    )
    casebook = candidates[: cfg.top_k] if cfg.top_k > 0 else []

    warnings = _build_warnings(
        global_group_stats,
        global_aux_adv_ratio,
        global_scaled_aux_adv_ratio,
        gap,
        drift,
        cfg,
    )

    steps_sorted = sorted(by_step)
    return DiagnosticReport(
        config=cfg,
        total_records=len(records),
        num_steps=len(steps_sorted),
        step_range=(steps_sorted[0], steps_sorted[-1]),
        group_stats=global_group_stats,
        total_abs_advantage=global_total_abs_adv,
        all_wrong_aux_abs_advantage=global_all_wrong_aux_abs_adv,
        aux_advantage_ratio=global_aux_adv_ratio,
        scaled_01x_aux_advantage_ratio=global_scaled_aux_adv_ratio,
        reward_success_gap=gap,
        drift=drift,
        step_metrics=step_metrics,
        hacking_casebook=casebook,
        warnings=warnings,
    )
