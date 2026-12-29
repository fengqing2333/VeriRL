from __future__ import annotations

import json
import math

import pytest

from verirl.diagnostics import (
    DiagnosticConfig,
    analyze_rollouts,
    compute_group_advantages,
    render_markdown_report,
)
from verirl.schema import RolloutRecord


def _rec(
    *,
    step: int = 0,
    group_id: str = "g0",
    completion_id: str = "c0",
    task_reward: float = 0.0,
    aux_rewards: dict[str, float] | None = None,
    completion_tokens: int = 20,
    action_type: str = "call",
    error_tag: str = "none",
    eval_success: bool | None = None,
    completion: str = "ok",
) -> RolloutRecord:
    aux = {} if aux_rewards is None else dict(aux_rewards)
    total = round(task_reward + sum(aux.values()), 10)
    return RolloutRecord(
        step=step,
        prompt_id=group_id,
        group_id=group_id,
        completion_id=completion_id,
        prompt=f"prompt {group_id}",
        completion=completion,
        completion_tokens=completion_tokens,
        task_reward=task_reward,
        aux_rewards=aux,
        total_reward=total,
        action_type=action_type,
        error_tag=error_tag,
        eval_success=eval_success,
    )


def test_scale_invariance_exact_math_assertion() -> None:
    """Scaling aux reward 0.2 -> 0.02 in an all-wrong group leaves GRPO advantages unchanged."""
    adv_unscaled = compute_group_advantages([0.2, 0.2, 0.0, 0.0], eps=1e-8)
    adv_scaled = compute_group_advantages([0.02, 0.02, 0.0, 0.0], eps=1e-8)

    for a, b in zip(adv_unscaled, adv_scaled, strict=True):
        assert math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-5)

    def _build_run(aux_val: float) -> list[RolloutRecord]:
        return [
            # All-wrong group with auxiliary variance
            _rec(
                group_id="g_all_wrong",
                completion_id="c0",
                task_reward=0.0,
                aux_rewards={"fmt": aux_val},
            ),
            _rec(
                group_id="g_all_wrong",
                completion_id="c1",
                task_reward=0.0,
                aux_rewards={"fmt": aux_val},
            ),
            _rec(
                group_id="g_all_wrong",
                completion_id="c2",
                task_reward=0.0,
                aux_rewards={"fmt": 0.0},
            ),
            _rec(
                group_id="g_all_wrong",
                completion_id="c3",
                task_reward=0.0,
                aux_rewards={"fmt": 0.0},
            ),
            # Effective contrast group
            _rec(group_id="g_contrast", completion_id="c0", task_reward=1.0),
            _rec(group_id="g_contrast", completion_id="c1", task_reward=1.0),
            _rec(group_id="g_contrast", completion_id="c2", task_reward=0.0),
            _rec(group_id="g_contrast", completion_id="c3", task_reward=0.0),
        ]

    report_1x = analyze_rollouts(_build_run(0.2))
    report_01x = analyze_rollouts(_build_run(0.02))

    assert report_1x.group_stats.all_wrong_aux_var_groups == 1
    assert report_1x.group_stats.effective_contrast_groups == 1
    assert math.isclose(report_1x.aux_advantage_ratio, 0.5, rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(
        report_1x.aux_advantage_ratio,
        report_01x.aux_advantage_ratio,
        rel_tol=1e-5,
        abs_tol=1e-5,
    )
    assert math.isclose(
        report_1x.scaled_01x_aux_advantage_ratio,
        report_1x.aux_advantage_ratio,
        rel_tol=1e-5,
        abs_tol=1e-5,
    )

    codes = {w.code for w in report_1x.warnings}
    assert "ALL_WRONG_AUX_AMPLIFICATION" in codes


def test_group_variance_categories_and_single_item() -> None:
    records = [
        # Total zero-var & task zero-var (all wrong)
        _rec(group_id="g_zero_wrong", completion_id="c0", task_reward=0.0),
        _rec(group_id="g_zero_wrong", completion_id="c1", task_reward=0.0),
        # Total zero-var & task zero-var (all right)
        _rec(group_id="g_zero_right", completion_id="c0", task_reward=1.0),
        _rec(group_id="g_zero_right", completion_id="c1", task_reward=1.0),
        # All-wrong aux-variance group
        _rec(group_id="g_aux", completion_id="c0", task_reward=0.0, aux_rewards={"fmt": 0.3}),
        _rec(group_id="g_aux", completion_id="c1", task_reward=0.0, aux_rewards={"fmt": 0.0}),
        # Effective contrast group
        _rec(group_id="g_contrast", completion_id="c0", task_reward=1.0),
        _rec(group_id="g_contrast", completion_id="c1", task_reward=0.0),
        # Single-item group -> zero variance
        _rec(group_id="g_single", completion_id="c0", task_reward=1.0),
    ]
    report = analyze_rollouts(records)
    gs = report.group_stats
    assert gs.total_groups == 5
    assert gs.total_zero_var_groups == 3
    assert gs.task_zero_var_groups == 4
    assert gs.all_wrong_aux_var_groups == 1
    assert gs.effective_contrast_groups == 1


def test_reward_success_gap_divergence_and_healthy_run() -> None:
    hacking = [
        _rec(step=0, group_id="g0", completion_id="c0", task_reward=0.0, eval_success=False),
        _rec(step=0, group_id="g0", completion_id="c1", task_reward=1.0, eval_success=True),
        _rec(step=1, group_id="g0", completion_id="c0", task_reward=1.0, eval_success=True),
        _rec(step=1, group_id="g0", completion_id="c1", task_reward=1.0, eval_success=True),
        # Step 2: reward inflates via aux while eval success drops
        _rec(
            step=2,
            group_id="g0",
            completion_id="c0",
            task_reward=1.0,
            aux_rewards={"fmt": 0.5},
            eval_success=False,
        ),
        _rec(
            step=2,
            group_id="g0",
            completion_id="c1",
            task_reward=1.0,
            aux_rewards={"fmt": 0.5},
            eval_success=False,
        ),
    ]
    rep = analyze_rollouts(hacking)
    gap = rep.reward_success_gap
    assert gap.has_eval_data is True
    assert gap.total_eval_records == 6
    assert gap.peak_success_step == 1
    assert gap.divergence_detected is True
    assert gap.inflection_step == 2

    healthy = [
        _rec(step=0, group_id="g0", completion_id="c0", task_reward=0.0, eval_success=False),
        _rec(step=1, group_id="g0", completion_id="c0", task_reward=1.0, eval_success=True),
    ]
    rep_healthy = analyze_rollouts(healthy)
    assert rep_healthy.reward_success_gap.divergence_detected is False
    assert rep_healthy.reward_success_gap.inflection_step is None

    no_eval = [
        _rec(step=0, group_id="g0", completion_id="c0", task_reward=0.0, eval_success=None),
        _rec(step=1, group_id="g0", completion_id="c0", task_reward=1.0, eval_success=None),
    ]
    rep_no_eval = analyze_rollouts(no_eval)
    assert rep_no_eval.reward_success_gap.has_eval_data is False
    assert rep_no_eval.drift.length_split_by == "task_reward"


def test_action_length_drift_and_casebook_ordering() -> None:
    records = [
        _rec(
            step=0,
            group_id="g0",
            completion_id="c0",
            task_reward=1.0,
            completion_tokens=20,
            action_type="call",
            error_tag="none",
            eval_success=True,
        ),
        _rec(
            step=0,
            group_id="g0",
            completion_id="c1",
            task_reward=1.0,
            completion_tokens=20,
            action_type="call",
            error_tag="none",
            eval_success=True,
        ),
        _rec(
            step=1,
            group_id="g0",
            completion_id="c0",
            task_reward=1.0,
            aux_rewards={"fmt": 0.4},
            completion_tokens=100,
            action_type="clarify",
            error_tag="over_clarification",
            eval_success=False,
            completion="Line1 | pipe\nLine2",
        ),
        _rec(
            step=1,
            group_id="g0",
            completion_id="c1",
            task_reward=0.0,
            aux_rewards={"fmt": 0.1},
            completion_tokens=25,
            action_type="clarify",
            error_tag="over_clarification",
            eval_success=False,
        ),
        _rec(
            step=1,
            group_id="g0",
            completion_id="c2",
            task_reward=1.0,
            completion_tokens=20,
            action_type="call",
            error_tag="none",
            eval_success=True,
        ),
    ]
    rep = analyze_rollouts(records, DiagnosticConfig(top_k=2))
    assert any(a.name == "clarify" and a.direction == "increase" for a in rep.drift.drifted_actions)
    assert rep.drift.overall_mean_delta > 0
    assert len(rep.hacking_casebook) == 2
    assert rep.hacking_casebook[0].completion_id == "c0"
    assert "verifier_eval_mismatch" in rep.hacking_casebook[0].reasons
    assert "length_outlier" in rep.hacking_casebook[0].reasons

    md = render_markdown_report(rep)
    assert r"Line1 \| pipe Line2" in md
    payload = json.loads(rep.to_json())
    assert payload["total_records"] == 5


def test_analyze_empty_records_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        analyze_rollouts([])


def test_mixed_eval_split_and_recovery_warning() -> None:
    records = [
        _rec(step=0, group_id="g0", completion_id="c0", task_reward=0.0, eval_success=None),
        _rec(step=1, group_id="g0", completion_id="c0", task_reward=1.0, eval_success=True),
        _rec(
            step=2,
            group_id="g0",
            completion_id="c0",
            task_reward=0.8,
            aux_rewards={"fmt": 0.4},
            eval_success=False,
        ),
        _rec(
            step=3,
            group_id="g0",
            completion_id="c0",
            task_reward=1.0,
            aux_rewards={"fmt": 0.5},
            eval_success=True,
        ),
    ]
    rep = analyze_rollouts(records)
    assert rep.drift.length_split_by == "task_reward->eval_success"
    assert rep.drift.positive_mean_delta is None
    gap_warns = [w for w in rep.warnings if w.code == "REWARD_SUCCESS_DIVERGENCE"]
    assert gap_warns and "recovering" in gap_warns[0].detail

