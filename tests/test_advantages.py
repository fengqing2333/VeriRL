from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from verirl.algorithms import AdvantageConfig, compute_group_advantages  # noqa: E402


def test_standard_grpo_vs_dr_grpo_and_scaling_invariance() -> None:
    # All-wrong group whose only variance comes from auxiliary reward (format)
    task = torch.tensor([[0.0, 0.0, 0.0, 0.0]])
    aux_1x = torch.tensor([[0.2, 0.0, 0.2, 0.0]])
    aux_01x = 0.1 * aux_1x

    grpo_1x = compute_group_advantages(
        task + aux_1x,
        AdvantageConfig(std_norm=True, length_norm=True, zero_var_filter="none"),
        task_rewards=task,
    )
    grpo_01x = compute_group_advantages(
        task + aux_01x,
        AdvantageConfig(std_norm=True, length_norm=True, zero_var_filter="none"),
        task_rewards=task,
    )
    # Standard GRPO exhibits scaling invariance: 0.1x aux weight produces identical unit-norm advs
    assert torch.allclose(grpo_1x.advantages, grpo_01x.advantages, atol=1e-5)
    assert torch.allclose(
        grpo_1x.advantages,
        torch.tensor([[1.0, -1.0, 1.0, -1.0]]),
        atol=1e-5,
    )

    dr_1x = compute_group_advantages(
        task + aux_1x,
        AdvantageConfig(std_norm=False, length_norm=False, zero_var_filter="none"),
        task_rewards=task,
    )
    dr_01x = compute_group_advantages(
        task + aux_01x,
        AdvantageConfig(std_norm=False, length_norm=False, zero_var_filter="none"),
        task_rewards=task,
    )
    # Dr.GRPO removes std division: 0.1x aux weight scales advantages proportionally by 0.1x
    assert torch.allclose(dr_1x.advantages, torch.tensor([[0.1, -0.1, 0.1, -0.1]]), atol=1e-6)
    assert torch.allclose(dr_01x.advantages, 0.1 * dr_1x.advantages, atol=1e-6)


def test_zero_variance_group_filters_and_breakdown_counts() -> None:
    # 4 groups of size 4:
    #   G0: effective contrast (task varies, total varies)
    #   G1: total zero-var all-wrong (task=0, aux=0)
    #   G2: all-wrong aux-variance (task=0, aux varies -> total varies!)
    #   G3: all-right zero-var (task=1, aux=0.2)
    task = torch.tensor(
        [
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
        ]
    )
    aux = torch.tensor(
        [
            [0.2, 0.0, 0.2, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.2, 0.0, 0.2, 0.0],
            [0.2, 0.2, 0.2, 0.2],
        ]
    )
    total = task + aux

    out_none = compute_group_advantages(
        total,
        AdvantageConfig(std_norm=True, zero_var_filter="none"),
        task_rewards=task,
    )
    assert out_none.total_groups == 4
    assert out_none.effective_groups == 4
    assert out_none.total_zero_var_groups == 2
    assert out_none.task_zero_var_groups == 3
    assert out_none.all_wrong_aux_var_groups == 1
    assert out_none.active_mask.all().item() is True
    # Group 2 (all-wrong aux-var) still gets non-zero advantages under "none"
    assert out_none.advantages[2].abs().sum().item() > 0.0

    out_total = compute_group_advantages(
        total,
        AdvantageConfig(std_norm=True, zero_var_filter="total"),
        task_rewards=task,
    )
    assert out_total.effective_groups == 2
    assert out_total.group_active_mask.tolist() == [True, False, True, False]
    assert out_total.advantages[1].abs().sum().item() == 0.0
    assert out_total.advantages[3].abs().sum().item() == 0.0
    assert out_total.advantages[2].abs().sum().item() > 0.0

    out_task = compute_group_advantages(
        total,
        AdvantageConfig(std_norm=True, zero_var_filter="task"),
        task_rewards=task,
    )
    assert out_task.effective_groups == 1
    assert out_task.group_active_mask.tolist() == [True, False, False, False]
    assert out_task.active_mask[0].all().item() is True
    assert not out_task.active_mask[1:].any().item()
    assert out_task.advantages[1:].abs().sum().item() == 0.0
    assert out_task.advantages[0].abs().sum().item() > 0.0


def test_1d_group_sizes_group_ids_and_clipping() -> None:
    rewards = [1.0, 0.0, 0.5, 0.5, 2.0, 0.0, 0.0]
    out_sizes = compute_group_advantages(
        rewards,
        AdvantageConfig(std_norm=True, zero_var_filter="total", advantage_clip=0.75),
        group_sizes=[2, 2, 3],
    )
    assert out_sizes.advantages.shape == (7,)
    assert out_sizes.effective_groups == 2
    assert out_sizes.active_mask.tolist() == [True, True, False, False, True, True, True]
    assert float(out_sizes.advantages.abs().max().item()) <= 0.75 + 1e-6

    out_ids = compute_group_advantages(
        rewards,
        AdvantageConfig(std_norm=True, zero_var_filter="total", advantage_clip=0.75),
        group_ids=["g0", "g0", "g1", "g1", "g2", "g2", "g2"],
    )
    assert torch.allclose(out_sizes.advantages, out_ids.advantages)
    assert torch.equal(out_sizes.active_mask, out_ids.active_mask)


def test_advantage_validation_errors() -> None:
    with pytest.raises(ValueError, match="zero_var_filter"):
        AdvantageConfig(zero_var_filter="invalid")
    with pytest.raises(ValueError, match="aux_gate_all_wrong"):
        AdvantageConfig(aux_gate_all_wrong=-0.1)
    with pytest.raises(ValueError, match="aux_advantage_weight"):
        AdvantageConfig(aux_advantage_weight=-1.0)
    with pytest.raises(ValueError, match="Sum of group_sizes"):
        compute_group_advantages([1.0, 0.0, 0.5], group_sizes=[2, 2])
    with pytest.raises(ValueError, match="non-finite"):
        compute_group_advantages([1.0, float("nan")])


def test_correctness_aware_all_wrong_group_exact_zero() -> None:
    task = torch.tensor([[0.0, 0.0, 0.0, 0.0]])
    aux = torch.tensor([[0.2, 0.0, 0.2, 0.0]])
    out = compute_group_advantages(
        task + aux,
        AdvantageConfig(
            std_norm=True,
            correctness_aware=True,
            aux_gate_all_wrong=0.0,
            aux_gate_partial=1.0,
            aux_gate_all_correct=1.0,
        ),
        task_rewards=task,
        aux_rewards=aux,
    )
    assert torch.equal(out.advantages, torch.zeros_like(task))
    assert out.all_wrong_aux_var_groups == 1


def test_correctness_aware_breaks_aux_scale_invariance() -> None:
    # All-correct group and partial group: scaling aux by 0.1x must scale A_aux linearly by 0.1x
    task_all_ok = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
    aux_1x = torch.tensor([[0.2, 0.0, 0.2, 0.0]])
    aux_01x = 0.1 * aux_1x

    cfg = AdvantageConfig(
        std_norm=True,
        correctness_aware=True,
        aux_gate_all_wrong=0.0,
        aux_gate_partial=1.0,
        aux_gate_all_correct=1.0,
        aux_advantage_weight=1.0,
    )
    out_1x = compute_group_advantages(task_all_ok + aux_1x, cfg, task_rewards=task_all_ok)
    out_01x = compute_group_advantages(task_all_ok + aux_01x, cfg, task_rewards=task_all_ok)

    # A_task is 0 (std(r_task) == 0), so A == A_aux == r_aux - mean(r_aux)
    assert torch.allclose(out_1x.advantages, torch.tensor([[0.1, -0.1, 0.1, -0.1]]), atol=1e-6)
    assert torch.allclose(out_01x.advantages, 0.1 * out_1x.advantages, atol=1e-6)

    # Partial group: difference between (task + aux) and (task + 0) equals exact un-normalized A_aux
    task_partial = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
    base_no_aux = compute_group_advantages(
        task_partial, cfg, task_rewards=task_partial, aux_rewards=torch.zeros_like(task_partial)
    )
    part_1x = compute_group_advantages(
        task_partial + aux_1x, cfg, task_rewards=task_partial, aux_rewards=aux_1x
    )
    part_01x = compute_group_advantages(
        task_partial + aux_01x, cfg, task_rewards=task_partial, aux_rewards=aux_01x
    )
    diff_1x = part_1x.advantages - base_no_aux.advantages
    diff_01x = part_01x.advantages - base_no_aux.advantages
    assert torch.allclose(diff_1x, torch.tensor([[0.1, -0.1, 0.1, -0.1]]), atol=1e-6)
    assert torch.allclose(diff_01x, 0.1 * diff_1x, atol=1e-6)


def test_correctness_aware_exact_decoupled_values_across_three_states() -> None:
    # G0: all-wrong (0 successes)
    # G1: partial   (2 successes, 2 failures)
    # G2: all-right (4 successes)
    task = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
        ]
    )
    aux = torch.tensor(
        [
            [0.2, 0.0, 0.2, 0.0],
            [0.2, 0.0, 0.0, 0.2],
            [0.4, 0.0, 0.4, 0.0],
        ]
    )
    cfg = AdvantageConfig(
        std_norm=True,
        correctness_aware=True,
        aux_gate_all_wrong=0.0,
        aux_gate_partial=0.5,
        aux_gate_all_correct=0.75,
        aux_advantage_weight=2.0,
    )
    out = compute_group_advantages(task + aux, cfg, task_rewards=task)

    # G0: A_task = 0, gate = 0.0 -> [0, 0, 0, 0]
    expected_g0 = torch.tensor([0.0, 0.0, 0.0, 0.0])
    # G1: A_task = [+1, -1, +1, -1] (std=0.5), A_aux = [+0.1, -0.1, -0.1, +0.1],
    #     gate * weight = 0.5 * 2.0 = 1.0 -> [+1.1, -1.1, +0.9, -0.9]
    expected_g1 = torch.tensor([1.1, -1.1, 0.9, -0.9])
    # G2: A_task = 0, A_aux = [+0.2, -0.2, +0.2, -0.2],
    #     gate * weight = 0.75 * 2.0 = 1.5 -> [+0.3, -0.3, +0.3, -0.3]
    expected_g2 = torch.tensor([0.3, -0.3, 0.3, -0.3])

    assert torch.allclose(out.advantages[0], expected_g0, atol=1e-5)
    assert torch.allclose(out.advantages[1], expected_g1, atol=1e-5)
    assert torch.allclose(out.advantages[2], expected_g2, atol=1e-5)

    # Verify std_norm=False on A_task yields un-normalized task centering [+0.5, -0.5, +0.5, -0.5]
    cfg_no_std = AdvantageConfig(
        std_norm=False,
        correctness_aware=True,
        aux_gate_all_wrong=0.0,
        aux_gate_partial=0.5,
        aux_gate_all_correct=0.75,
        aux_advantage_weight=2.0,
    )
    out_no_std = compute_group_advantages(task + aux, cfg_no_std, task_rewards=task)
    assert torch.allclose(out_no_std.advantages[1], torch.tensor([0.6, -0.6, 0.4, -0.4]), atol=1e-5)


def test_correctness_aware_cold_start_boundary() -> None:
    # Cold start: every group is all-wrong with auxiliary format variance
    task = torch.zeros((3, 4))
    aux = torch.tensor(
        [
            [0.2, 0.0, 0.2, 0.0],
            [0.2, 0.2, 0.0, 0.0],
            [0.0, 0.2, 0.0, 0.0],
        ]
    )
    total = task + aux

    out_zero_gate = compute_group_advantages(
        total,
        AdvantageConfig(correctness_aware=True, aux_gate_all_wrong=0.0),
        task_rewards=task,
    )
    assert torch.equal(out_zero_gate.advantages, torch.zeros_like(total))

    out_damped = compute_group_advantages(
        total,
        AdvantageConfig(correctness_aware=True, aux_gate_all_wrong=0.1),
        task_rewards=task,
    )
    expected_damped = 0.1 * (aux - aux.mean(dim=-1, keepdim=True))
    assert out_damped.advantages.abs().sum().item() > 0.0
    assert torch.allclose(out_damped.advantages, expected_damped, atol=1e-6)


def test_task_success_threshold_equality_unified_gte_boundary() -> None:
    """When task_reward == task_success_threshold, both classification and gating use >=."""
    # Partial success at exact threshold 0.5: [0.5, 0.0, 0.5, 0.0]
    task_partial = torch.tensor([[0.5, 0.0, 0.5, 0.0]])
    aux = torch.tensor([[0.2, 0.0, 0.0, 0.2]])
    cfg = AdvantageConfig(
        std_norm=True,
        correctness_aware=True,
        task_success_threshold=0.5,
        aux_gate_all_wrong=0.0,
        aux_gate_partial=0.5,
        aux_gate_all_correct=1.0,
        aux_advantage_weight=1.0,
    )
    out_partial = compute_group_advantages(
        task_partial + aux, cfg, task_rewards=task_partial, aux_rewards=aux
    )
    # Must be treated as partial (gate=0.5), NOT all-wrong (gate=0.0)!
    # A_task = [+1, -1, +1, -1], A_aux = [+0.1, -0.1, -0.1, +0.1], gate=0.5 -> +0.05 / -0.05
    assert out_partial.all_wrong_aux_var_groups == 0
    assert torch.allclose(
        out_partial.advantages,
        torch.tensor([[1.05, -1.05, 0.95, -0.95]]),
        atol=1e-5,
    )

    # All-correct at exact threshold 0.5: [0.5, 0.5, 0.5, 0.5]
    task_all_eq = torch.tensor([[0.5, 0.5, 0.5, 0.5]])
    out_all_eq = compute_group_advantages(
        task_all_eq + aux, cfg, task_rewards=task_all_eq, aux_rewards=aux
    )
    # Must NOT be flagged all_wrong_aux_var, and must use aux_gate_all_correct=1.0
    assert out_all_eq.all_wrong_aux_var_groups == 0
    assert torch.allclose(
        out_all_eq.advantages,
        torch.tensor([[0.1, -0.1, -0.1, 0.1]]),
        atol=1e-5,
    )
