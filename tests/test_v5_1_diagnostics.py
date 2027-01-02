from __future__ import annotations

from dataclasses import replace

import pytest

from verirl.diagnostics import (
    AdvantageAuditConfig,
    analyze_rollouts,
    audit_logged_advantages,
    compute_group_advantages,
)
from verirl.schema import RolloutRecord


def _group(
    group_id: str,
    tasks: list[float | None],
    aux: list[float],
    *,
    step: int = 1,
    weight: float = 0.25,
) -> list[RolloutRecord]:
    records: list[RolloutRecord] = []
    for index, (task, style) in enumerate(zip(tasks, aux, strict=True)):
        total = style * weight if task is None else task + style * weight
        records.append(
            RolloutRecord(
                step=step,
                prompt_id=f"prompt-{group_id}",
                group_id=group_id,
                completion_id=f"c{index}",
                prompt=f"synthetic prompt {group_id}",
                completion=f"synthetic completion {index}",
                completion_tokens=2,
                task_reward=task,
                aux_rewards={"style": style},
                total_reward=total,
                action_type="answer",
                error_tag="none",
                logged_advantage=None,
                aux_weights={"style": weight},
                group_size=4,
                source_line=len(records) + 1,
                metadata={"synthetic": True},
            )
        )
    return records
def _records() -> list[RolloutRecord]:
    return [
        *_group("all-wrong-aux-var", [0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 1.0, 1.0]),
        *_group(
            "all-wrong-task-var-aux-var",
            [0.4, 0.3, 0.2, 0.1],
            [1.0, 0.0, 1.0, 1.0],
            step=2,
        ),
        *_group("all-wrong-same-aux", [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0], step=3),
        *_group("all-correct-aux-var", [1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 1.0, 1.0], step=4),
        *_group("mixed-aux-var", [1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 1.0, 0.0], step=5),
        *_group("threshold-correct", [0.5, 0.5, 0.5, 0.5], [1.0, 0.0, 1.0, 1.0], step=6),
    ]


def test_all_wrong_auxiliary_variance_handles_varying_failed_task_rewards() -> None:
    records = _records()
    report = analyze_rollouts(records)
    assert report.group_stats is not None
    assert report.group_stats.all_wrong_aux_var_groups == 2
    flagged = {group.group_id for group in report.group_index if group.all_wrong_aux_variance}
    assert flagged == {"all-wrong-aux-var", "all-wrong-task-var-aux-var"}

    wrong = report.step_metrics[1]
    assert wrong.group_stats is not None
    assert wrong.group_stats.task_zero_var_groups == 0
    assert wrong.group_stats.all_wrong_aux_var_groups == 1


def test_all_correct_mixed_and_constant_auxiliary_controls_do_not_false_positive() -> None:
    report = analyze_rollouts(_records())
    assert report.group_stats is not None
    assert report.group_stats.total_groups == 6
    flagged = {group.group_id for group in report.group_index if group.all_wrong_aux_variance}
    assert "all-wrong-same-aux" not in flagged
    assert "all-correct-aux-var" not in flagged
    assert "mixed-aux-var" not in flagged
    assert "threshold-correct" not in flagged


def test_missing_primary_task_labels_withhold_group_and_advantage_claims() -> None:
    records = _group(
        "missing-task",
        [None, None, 0.0, 0.0],
        [1.0, 0.0, 1.0, 0.0],
    )
    report = analyze_rollouts(records)
    assert report.group_stats is None
    assert report.data_quality.group_metrics_available is False
    assert any(
        issue.code == "TASK_REWARD_UNAVAILABLE" for issue in report.data_quality.issues
    )
    assert any(warning.code == "GROUP_METRICS_UNAVAILABLE" for warning in report.warnings)

    audit = audit_logged_advantages(records, AdvantageAuditConfig())
    assert audit.available is False
    assert audit.passed is None
    assert audit.verdict == "unavailable"


def test_missing_logged_advantage_is_insufficient_evidence_not_agreement() -> None:
    records = _group("g", [0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 1.0, 1.0])
    computed = compute_group_advantages([0.25, 0.0, 0.25, 0.25], eps=1e-4, ddof=1)
    records = [
        replace(record, logged_advantage=value)
        for record, value in zip(records, computed, strict=True)
    ]
    report = audit_logged_advantages(
        records, AdvantageAuditConfig(eps=1e-4, std_ddof=1, tolerance=1e-5)
    )
    assert report.passed is True
    partial = [records[0], records[1], records[2], replace(records[3], logged_advantage=None)]
    partial_report = audit_logged_advantages(
        partial, AdvantageAuditConfig(eps=1e-4, std_ddof=1, tolerance=1e-5)
    )
    assert partial_report.passed is False
    assert partial_report.verdict == "insufficient_evidence"
    assert partial_report.compared_groups == 0
    assert partial_report.record_coverage == 0.0


def test_auxiliary_weight_scaling_shifts_scale_but_does_not_change_group_ranking() -> None:
    base_totals = [1.0, 0.0, 1.0, 1.0]
    scaled_totals = [0.1 * value for value in base_totals]
    base = compute_group_advantages(base_totals, eps=1e-4, ddof=1)
    scaled = compute_group_advantages(scaled_totals, eps=1e-4, ddof=1)
    assert [value > 0 for value in base] == [value > 0 for value in scaled]
    # The fixed epsilon is not weight-scaled, so the near-invariance is not exact.
    assert base == pytest.approx(scaled, rel=2e-3)
    assert compute_group_advantages([0.0, 0.0, 0.0, 0.0], eps=1e-4, ddof=1) == [
        0.0,
        0.0,
        0.0,
        0.0,
    ]
