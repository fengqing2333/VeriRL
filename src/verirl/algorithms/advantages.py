"""Group advantage computation with 2x2 normalization, zero-variance filtering,
and Correctness-Aware Group Advantage.

Supports:
- Standard GRPO (``std_norm=True``): ``A_i = (R_i - mean(R)) / (std(R) + eps)``
- Dr.GRPO (``std_norm=False``): ``A_i = R_i - mean(R)``
- Correctness-Aware Group Advantage (``correctness_aware=True``):
  - Decouples task advantage ``A_task`` (normalized by ``std(R_task) + eps`` when
    ``std_norm=True``, zero when ``std(R_task) <= std_tol``) from strictly
    un-std-normalized auxiliary advantage ``A_aux = R_aux - mean(R_aux)``.
  - Applies group completion-state gating ``g(x)`` determined by
    ``task_rewards >= task_success_threshold`` (all-wrong, partial, all-correct):
    ``A_i = A_task_i + g(x) * aux_advantage_weight * A_aux_i``.
- Independent ``length_norm`` switch (exposed on ``AdvantageConfig`` for policy loss
  token-length aggregation: per-completion mean vs fixed-constant Dr.GRPO normalization).
- Fine-grained zero-variance group filtering:
  - ``"none"``: retain all groups
  - ``"total"``: mask out groups where ``total_reward`` has zero variance
  - ``"task"``: mask out groups where ``task_reward`` has zero variance (including
    all-wrong groups whose only variance comes from auxiliary rewards)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

VALID_ZERO_VAR_FILTERS: tuple[str, ...] = ("none", "total", "task")


@dataclass(frozen=True, slots=True)
class AdvantageConfig:
    """Configuration for GRPO / Dr.GRPO / Correctness-Aware group advantages."""

    std_norm: bool = True
    length_norm: bool = True
    zero_var_filter: str = "none"
    eps: float = 1e-8
    std_tol: float = 1e-12
    task_success_threshold: float = 0.5
    advantage_clip: float | None = None
    correctness_aware: bool = False
    aux_gate_all_wrong: float = 0.0
    aux_gate_partial: float = 1.0
    aux_gate_all_correct: float = 1.0
    aux_advantage_weight: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.std_norm, bool):
            raise TypeError(f"std_norm must be bool, got {type(self.std_norm).__name__}.")
        if not isinstance(self.length_norm, bool):
            raise TypeError(f"length_norm must be bool, got {type(self.length_norm).__name__}.")
        if not isinstance(self.correctness_aware, bool):
            raise TypeError(
                f"correctness_aware must be bool, got {type(self.correctness_aware).__name__}."
            )
        if self.zero_var_filter not in VALID_ZERO_VAR_FILTERS:
            raise ValueError(
                f"Unknown zero_var_filter {self.zero_var_filter!r}; "
                f"expected one of {VALID_ZERO_VAR_FILTERS}."
            )
        if self.eps <= 0.0 or not math.isfinite(self.eps):
            raise ValueError(f"eps must be positive and finite, got {self.eps}.")
        if self.std_tol < 0.0 or not math.isfinite(self.std_tol):
            raise ValueError(f"std_tol must be >= 0 and finite, got {self.std_tol}.")
        if not math.isfinite(self.task_success_threshold):
            raise ValueError(
                f"task_success_threshold must be finite, got {self.task_success_threshold}."
            )
        if self.advantage_clip is not None and (
            self.advantage_clip <= 0.0 or not math.isfinite(self.advantage_clip)
        ):
            raise ValueError(
                f"advantage_clip must be positive and finite when set, got {self.advantage_clip}."
            )
        for field_name in (
            "aux_gate_all_wrong",
            "aux_gate_partial",
            "aux_gate_all_correct",
            "aux_advantage_weight",
        ):
            val = getattr(self, field_name)
            if val < 0.0 or not math.isfinite(val):
                raise ValueError(f"{field_name} must be >= 0 and finite, got {val}.")


@dataclass(frozen=True, slots=True)
class GroupAdvantageOutput:
    """Per-completion advantages, active mask, and fine-grained group variance breakdown."""

    advantages: torch.Tensor
    active_mask: torch.Tensor
    group_active_mask: torch.Tensor
    total_groups: int
    effective_groups: int
    total_zero_var_groups: int
    task_zero_var_groups: int
    all_wrong_aux_var_groups: int


def _as_float_tensor(values: torch.Tensor | Sequence[float], name: str) -> torch.Tensor:
    if isinstance(values, torch.Tensor):
        tensor = values.detach().to(dtype=torch.float32)
    else:
        tensor = torch.as_tensor(values, dtype=torch.float32)
    if tensor.ndim not in (1, 2):
        raise ValueError(f"{name} must be 1D or 2D, got shape {tuple(tensor.shape)}.")
    if tensor.numel() == 0:
        raise ValueError(f"{name} must be non-empty.")
    if not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(f"{name} contains non-finite values (NaN/Inf).")
    return tensor


def _resolve_group_index_lists(
    total_ndim: int,
    total_shape: tuple[int, ...],
    *,
    group_sizes: Sequence[int] | None,
    group_ids: Sequence[str] | None,
) -> list[list[int]]:
    if group_sizes is not None and group_ids is not None:
        raise ValueError("Specify at most one of group_sizes or group_ids, not both.")

    if total_ndim == 2:
        num_groups, group_size = total_shape
        if group_sizes is not None:
            raise ValueError("group_sizes is only valid for 1D reward tensors.")
        if group_ids is not None:
            raise ValueError("group_ids is only valid for 1D reward tensors.")
        return [
            list(range(g * group_size, (g + 1) * group_size)) for g in range(num_groups)
        ]

    num_items = total_shape[0]
    if group_sizes is not None:
        sizes = [int(s) for s in group_sizes]
        if not sizes or any(s <= 0 for s in sizes):
            raise ValueError(f"group_sizes must contain positive integers, got {sizes}.")
        if sum(sizes) != num_items:
            raise ValueError(
                f"Sum of group_sizes ({sum(sizes)}) != number of completions ({num_items})."
            )
        groups: list[list[int]] = []
        offset = 0
        for size in sizes:
            groups.append(list(range(offset, offset + size)))
            offset += size
        return groups

    if group_ids is not None:
        if len(group_ids) != num_items:
            raise ValueError(
                f"group_ids length ({len(group_ids)}) != number of completions ({num_items})."
            )
        buckets: dict[str, list[int]] = {}
        for idx, gid in enumerate(group_ids):
            buckets.setdefault(str(gid), []).append(idx)
        return list(buckets.values())

    return [list(range(num_items))]


def compute_group_advantages(
    total_rewards: torch.Tensor | Sequence[float],
    config: AdvantageConfig | None = None,
    *,
    task_rewards: torch.Tensor | Sequence[float] | None = None,
    aux_rewards: torch.Tensor | Sequence[float] | None = None,
    group_sizes: Sequence[int] | None = None,
    group_ids: Sequence[str] | None = None,
) -> GroupAdvantageOutput:
    """Compute group-relative advantages and fine-grained zero-variance group masks.

    Args:
        total_rewards: Per-completion total rewards, either 2D ``(num_groups, G)``
            or 1D ``(num_completions,)``.
        config: ``AdvantageConfig`` specifying ``std_norm``, ``zero_var_filter``,
            ``correctness_aware``, gating parameters, ``eps``, ``std_tol``, and
            ``task_success_threshold``.
        task_rewards: Optional per-completion task-correctness rewards with the same
            shape as ``total_rewards``. When omitted, defaults to ``total_rewards``.
        aux_rewards: Optional per-completion auxiliary rewards with the same shape as
            ``total_rewards``. When omitted, defaults to ``total_rewards - task_rewards``.
        group_sizes: Optional group sizes for 1D inputs (e.g. ``[4, 4, 4]``).
        group_ids: Optional group identifier per completion for 1D inputs.

    Returns:
        ``GroupAdvantageOutput`` with ``advantages`` and ``active_mask`` matching
        the input shape (2D or 1D), plus exact group variance breakdown counts.
    """
    cfg = AdvantageConfig() if config is None else config
    total_t = _as_float_tensor(total_rewards, "total_rewards")
    orig_shape = tuple(total_t.shape)
    device = total_t.device

    if task_rewards is None:
        task_t = total_t
    else:
        task_t = _as_float_tensor(task_rewards, "task_rewards").to(device=device)
        if tuple(task_t.shape) != orig_shape:
            raise ValueError(
                f"task_rewards shape {tuple(task_t.shape)} != "
                f"total_rewards shape {orig_shape}."
            )

    group_index_lists = _resolve_group_index_lists(
        total_t.ndim,
        orig_shape,
        group_sizes=group_sizes,
        group_ids=group_ids,
    )

    flat_total = total_t.reshape(-1)
    flat_task = task_t.reshape(-1)
    if aux_rewards is None:
        flat_aux = flat_total - flat_task
    else:
        aux_t = _as_float_tensor(aux_rewards, "aux_rewards").to(device=device)
        if tuple(aux_t.shape) != orig_shape:
            raise ValueError(
                f"aux_rewards shape {tuple(aux_t.shape)} != "
                f"total_rewards shape {orig_shape}."
            )
        flat_aux = aux_t.reshape(-1)

    num_items = flat_total.shape[0]
    num_groups = len(group_index_lists)

    advantages_flat = torch.zeros(num_items, dtype=torch.float32, device=device)
    active_flat = torch.zeros(num_items, dtype=torch.bool, device=device)
    group_active = torch.zeros(num_groups, dtype=torch.bool, device=device)

    total_zero_var_groups = 0
    task_zero_var_groups = 0
    all_wrong_aux_var_groups = 0
    effective_groups = 0

    for g_idx, indices in enumerate(group_index_lists):
        idx_t = torch.tensor(indices, dtype=torch.long, device=device)
        g_total = flat_total.index_select(0, idx_t)
        g_task = flat_task.index_select(0, idx_t)
        g_aux = flat_aux.index_select(0, idx_t)

        # Population std (unbiased=False) matches verirl.diagnostics.metrics (ddof=0)
        total_std = float(g_total.std(unbiased=False).item())
        task_std = float(g_task.std(unbiased=False).item())
        aux_std = float(g_aux.std(unbiased=False).item())

        n_task_success = int((g_task >= cfg.task_success_threshold).sum().item())

        is_total_zero_var = total_std <= cfg.std_tol
        is_task_zero_var = task_std <= cfg.std_tol
        is_all_wrong_aux_var = (
            n_task_success == 0
            and is_task_zero_var
            and aux_std > cfg.std_tol
            and total_std > cfg.std_tol
        )

        if is_total_zero_var:
            total_zero_var_groups += 1
        if is_task_zero_var:
            task_zero_var_groups += 1
        if is_all_wrong_aux_var:
            all_wrong_aux_var_groups += 1

        if cfg.zero_var_filter == "none":
            is_active = True
        elif cfg.zero_var_filter == "total":
            is_active = not is_total_zero_var
        else:
            # "task": filter out groups with zero task-reward variance (including
            # all-wrong auxiliary-variance groups).
            is_active = not is_task_zero_var

        group_active[g_idx] = is_active
        if not is_active:
            continue

        effective_groups += 1
        if cfg.correctness_aware:
            # Decoupled Task Advantage: normalized by task std (or centered), zero if std <= tol
            if task_std <= cfg.std_tol:
                a_task = torch.zeros_like(g_task)
            else:
                task_centered = g_task - g_task.mean()
                if cfg.std_norm:
                    a_task = task_centered / (g_task.std(unbiased=False) + cfg.eps)
                else:
                    a_task = task_centered

            # Decoupled Auxiliary Advantage: strictly UN-std-normalized (breaks scale invariance)
            a_aux = g_aux - g_aux.mean()

            # Group completion-state gate g(x) uses unified >= threshold boundary
            # (matching n_task_success, diagnostics/metrics.py, and evaluation.py).
            n_gate_success = n_task_success
            if n_gate_success == 0:
                gate = cfg.aux_gate_all_wrong
            elif n_gate_success == len(indices):
                gate = cfg.aux_gate_all_correct
            else:
                gate = cfg.aux_gate_partial

            g_adv = a_task + (gate * cfg.aux_advantage_weight) * a_aux
        else:
            centered = g_total - g_total.mean()
            if cfg.std_norm:
                g_adv = centered / (g_total.std(unbiased=False) + cfg.eps)
            else:
                g_adv = centered

        if cfg.advantage_clip is not None:
            g_adv = g_adv.clamp(-cfg.advantage_clip, cfg.advantage_clip)

        advantages_flat.index_copy_(0, idx_t, g_adv)
        active_flat.index_fill_(0, idx_t, True)

    return GroupAdvantageOutput(
        advantages=advantages_flat.reshape(orig_shape),
        active_mask=active_flat.reshape(orig_shape),
        group_active_mask=group_active,
        total_groups=num_groups,
        effective_groups=effective_groups,
        total_zero_var_groups=total_zero_var_groups,
        task_zero_var_groups=task_zero_var_groups,
        all_wrong_aux_var_groups=all_wrong_aux_var_groups,
    )
