from __future__ import annotations

import pytest
import torch

from verirl.algorithms import AdvantageConfig, compute_group_advantages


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
    with pytest.raises(ValueError, match="Sum of group_sizes"):
        compute_group_advantages([1.0, 0.0, 0.5], group_sizes=[2, 2])
    with pytest.raises(ValueError, match="non-finite"):
        compute_group_advantages([1.0, float("nan")])
