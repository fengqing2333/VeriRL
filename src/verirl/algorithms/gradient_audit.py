"""Fixed-rollout reward/advantage mechanism & real parameter-gradient verification (v2.1.3).

Directly separates and measures on identical initial weights, identical fixed rollouts,
and identical loss aggregation:
  - Advantage decomposition (task / aux / total advantage & absolute share)
  - Policy gradient norm (from ``policy_loss`` alone)
  - KL regularization gradient norm (from ``kl_loss`` alone)
  - Combined total gradient norm (pre-clip and post-clip)
  - Pairwise gradient cosine similarity and L2 distance across arms D, E, F
  - Actual optimizer (AdamW) parameter update L2 / Linf norms and cosine similarity

Covers all 8 required regimes:
  1. ``all_correct``
  2. ``all_wrong_same_aux``
  3. ``all_wrong_diff_aux``
  4. ``partial_correct``
  5. ``all_wrong_diff_task``
  6. ``very_low_success``
  7. ``aux_weight_sweep``
  8. ``group_size_sweep``
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn

from verirl.algorithms.advantages import AdvantageConfig, compute_group_advantages
from verirl.algorithms.grpo import compute_grpo_loss
from verirl.rollout.logprobs import (
    build_prompt_completion_tensors,
    compute_completion_logprobs,
)


@dataclass(frozen=True, slots=True)
class RegimeSpec:
    """One controlled fixed-rollout group regime for D/E/F mechanism & gradient comparison."""

    name: str
    description: str
    task_rewards: tuple[float, ...]
    aux_rewards: tuple[float, ...]
    group_sizes: tuple[int, ...]
    aux_weight_scale: float = 1.0


def default_v2_1_gradient_regimes() -> list[RegimeSpec]:
    """Return the 8 controlled regimes required by VeriRL v2.1.3."""
    return [
        RegimeSpec(
            name="1_all_correct",
            description="All 4 completions task-correct with differing auxiliary format rewards.",
            task_rewards=(1.0, 1.0, 1.0, 1.0),
            aux_rewards=(0.2, 0.2, 0.0, 0.0),
            group_sizes=(4,),
        ),
        RegimeSpec(
            name="2_all_wrong_same_aux",
            description="All 4 completions task-wrong with identical auxiliary rewards.",
            task_rewards=(0.0, 0.0, 0.0, 0.0),
            aux_rewards=(0.2, 0.2, 0.2, 0.2),
            group_sizes=(4,),
        ),
        RegimeSpec(
            name="3_all_wrong_diff_aux",
            description="All 4 completions task-wrong with differing aux rewards (scale-inv).",
            task_rewards=(0.0, 0.0, 0.0, 0.0),
            aux_rewards=(0.2, 0.2, 0.0, 0.0),
            group_sizes=(4,),
        ),
        RegimeSpec(
            name="4_partial_correct",
            description="Partial success (2 correct, 2 wrong) with mixed auxiliary rewards.",
            task_rewards=(1.0, 1.0, 0.0, 0.0),
            aux_rewards=(0.2, 0.0, 0.2, 0.0),
            group_sizes=(4,),
        ),
        RegimeSpec(
            name="5_all_wrong_diff_task",
            description="All completions fail task (<0.5) but task rewards differ (R2: -1 vs 0).",
            task_rewards=(-1.0, 0.0, 0.0, 0.0),
            aux_rewards=(0.2, 0.2, 0.2, 0.0),
            group_sizes=(4,),
        ),
        RegimeSpec(
            name="6_very_low_success",
            description="Very low success rate (1 of 8 correct) with noisy auxiliary rewards.",
            task_rewards=(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            aux_rewards=(0.2, 0.2, 0.2, 0.2, 0.0, 0.0, 0.0, 0.0),
            group_sizes=(8,),
        ),
        RegimeSpec(
            name="7a_aux_weight_0.02",
            description="All-wrong differing aux with 0.1x auxiliary weight (0.02 vs 0.0).",
            task_rewards=(0.0, 0.0, 0.0, 0.0),
            aux_rewards=(0.02, 0.02, 0.0, 0.0),
            group_sizes=(4,),
            aux_weight_scale=0.1,
        ),
        RegimeSpec(
            name="7b_aux_weight_0.002",
            description="All-wrong differing aux with 0.01x auxiliary weight (0.002 vs 0.0).",
            task_rewards=(0.0, 0.0, 0.0, 0.0),
            aux_rewards=(0.002, 0.002, 0.0, 0.0),
            group_sizes=(4,),
            aux_weight_scale=0.01,
        ),
        RegimeSpec(
            name="8a_group_size_2",
            description="Small group size G=2 all-wrong with differing aux rewards.",
            task_rewards=(0.0, 0.0),
            aux_rewards=(0.2, 0.0),
            group_sizes=(2,),
        ),
        RegimeSpec(
            name="8b_group_size_8",
            description="Larger group size G=8 all-wrong with differing aux rewards.",
            task_rewards=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            aux_rewards=(0.2, 0.2, 0.2, 0.2, 0.0, 0.0, 0.0, 0.0),
            group_sizes=(8,),
        ),
    ]


def default_def_advantage_configs() -> dict[str, AdvantageConfig]:
    """Return the exact D (Standard), E (Decoupled g=1), F (Decoupled g=0) advantage configs."""
    return {
        "D": AdvantageConfig(
            std_norm=True,
            length_norm=True,
            zero_var_filter="none",
            correctness_aware=False,
        ),
        "E": AdvantageConfig(
            std_norm=True,
            length_norm=True,
            zero_var_filter="none",
            correctness_aware=True,
            aux_gate_all_wrong=1.0,
            aux_gate_partial=1.0,
            aux_gate_all_correct=1.0,
            aux_advantage_weight=1.0,
        ),
        "F": AdvantageConfig(
            std_norm=True,
            length_norm=True,
            zero_var_filter="none",
            correctness_aware=True,
            aux_gate_all_wrong=0.0,
            aux_gate_partial=1.0,
            aux_gate_all_correct=1.0,
            aux_advantage_weight=1.0,
        ),
    }


def _flatten_grads(params: Sequence[nn.Parameter]) -> torch.Tensor:
    parts: list[torch.Tensor] = []
    for p in params:
        if p.grad is None:
            parts.append(torch.zeros(p.numel(), dtype=torch.float32))
        else:
            parts.append(p.grad.detach().cpu().float().reshape(-1))
    return torch.cat(parts) if parts else torch.zeros(1, dtype=torch.float32)


def _flatten_params(params: Sequence[nn.Parameter]) -> torch.Tensor:
    parts = [p.detach().cpu().float().reshape(-1) for p in params]
    return torch.cat(parts) if parts else torch.zeros(1, dtype=torch.float32)


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float | None:
    a64 = a.to(dtype=torch.float64)
    b64 = b.to(dtype=torch.float64)
    na = float(torch.linalg.vector_norm(a64).item())
    nb = float(torch.linalg.vector_norm(b64).item())
    if na == 0.0 or nb == 0.0:
        return None
    val = float(torch.dot(a64, b64).item() / (na * nb))
    return max(-1.0, min(1.0, val))


@dataclass(frozen=True, slots=True)
class ArmGradientMeasurement:
    """Exact advantage, loss, policy/KL/total gradient, and optimizer-step metrics for one arm."""

    arm: str
    task_advantages: list[float]
    aux_advantages: list[float]
    total_advantages: list[float]
    abs_adv_sum: float
    all_wrong_aux_var_groups: int
    policy_loss: float
    kl_loss: float
    total_loss: float
    policy_grad_norm: float
    kl_grad_norm: float
    total_grad_norm_pre_clip: float
    total_grad_norm_post_clip: float
    grad_cos_policy_vs_kl: float | None
    param_update_l2: float
    param_update_linf: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def measure_single_step_gradients(
    base_model: nn.Module,
    *,
    prompt_ids: Sequence[Sequence[int]],
    completion_ids: Sequence[Sequence[int]],
    pad_token_id: int,
    task_rewards: Sequence[float],
    aux_rewards: Sequence[float],
    group_sizes: Sequence[int],
    arm_configs: Mapping[str, AdvantageConfig] | None = None,
    ref_model: nn.Module | None = None,
    ref_logps_override: torch.Tensor | None = None,
    kl_coef: float = 0.04,
    kl_estimator: str = "k3",
    clip_eps: float = 0.2,
    length_norm: bool = True,
    max_completion_length: int = 128,
    learning_rate: float = 2e-5,
    max_grad_norm: float = 1.0,
    bf16: bool = False,
    chunk_size: int | None = 128,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Measure exact D/E/F advantages, policy/KL/total gradients, and AdamW updates on one batch.

    All arms start from the EXACT cloned initial trainable weights of ``base_model``,
    process the EXACT same ``(prompt_ids, completion_ids)`` and ``(old_logps, ref_logps)``,
    and apply the EXACT same GRPO loss aggregation and AdamW single-step update.
    """
    configs = dict(arm_configs) if arm_configs is not None else default_def_advantage_configs()
    n_seqs = len(prompt_ids)
    if not (len(completion_ids) == len(task_rewards) == len(aux_rewards) == n_seqs):
        raise ValueError("All sequence and reward inputs must have identical length.")
    total_rewards = [float(t) + float(a) for t, a in zip(task_rewards, aux_rewards, strict=True)]

    if device is None:
        first_p = next(base_model.parameters(), None)
        target_device = first_p.device if first_p is not None else torch.device("cpu")
    else:
        target_device = torch.device(device)

    use_bf16 = bool(bf16 and target_device.type == "cuda")
    input_ids, attn_mask, comp_mask = build_prompt_completion_tensors(
        prompt_ids,
        completion_ids,
        pad_token_id,
        left_pad_prompts=True,
        device=target_device,
    )

    # Snapshot initial trainable weights so we can reset cleanly without duplicating base weights
    init_trainable: dict[str, torch.Tensor] = {
        name: param.detach().cpu().clone()
        for name, param in base_model.named_parameters()
        if param.requires_grad
    }
    if not init_trainable:
        raise ValueError("base_model must have at least one trainable parameter.")

    # Compute detached old_logps and ref_logps once on the identical initial weights
    was_training = base_model.training
    base_model.eval()
    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
    )
    with torch.no_grad(), autocast_ctx:
        old_out = compute_completion_logprobs(
            base_model,
            input_ids,
            attn_mask,
            comp_mask,
            chunk_size=chunk_size,
            use_cache=False,
        )
        old_logps = old_out.token_logprobs.detach()

        if ref_logps_override is not None:
            ref_logps = ref_logps_override.to(target_device).detach()
        elif ref_model is not None:
            ref_was_train = ref_model.training
            ref_model.eval()
            try:
                ref_out = compute_completion_logprobs(
                    ref_model,
                    input_ids,
                    attn_mask,
                    comp_mask,
                    chunk_size=chunk_size,
                    use_cache=False,
                )
                ref_logps = ref_out.token_logprobs.detach()
            finally:
                ref_model.train(ref_was_train)
        else:
            ref_logps = old_logps.clone()

    def _restore_init() -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        with torch.no_grad():
            for name, param in base_model.named_parameters():
                if name in init_trainable:
                    param.copy_(init_trainable[name].to(device=param.device, dtype=param.dtype))
                    param.grad = None
                    params.append(param)
        return params

    arm_results: dict[str, ArmGradientMeasurement] = {}
    policy_grad_vecs: dict[str, torch.Tensor] = {}
    total_grad_vecs: dict[str, torch.Tensor] = {}
    update_vecs: dict[str, torch.Tensor] = {}

    try:
        for arm_name, adv_cfg in configs.items():
            if adv_cfg.advantage_clip is not None and not adv_cfg.correctness_aware:
                raise ValueError(
                    "Linear task/aux decomposition for standard GRPO does not support "
                    "advantage_clip; set advantage_clip=None or correctness_aware=True."
                )
            adv_out = compute_group_advantages(
                total_rewards,
                adv_cfg,
                task_rewards=task_rewards,
                aux_rewards=aux_rewards,
                group_sizes=list(group_sizes),
            )
            # Exact additive decomposition: total_adv == task_adv + aux_adv
            if adv_cfg.correctness_aware:
                task_only_cfg = AdvantageConfig(
                    std_norm=adv_cfg.std_norm,
                    length_norm=adv_cfg.length_norm,
                    zero_var_filter=adv_cfg.zero_var_filter,
                    eps=adv_cfg.eps,
                    std_tol=adv_cfg.std_tol,
                    task_success_threshold=adv_cfg.task_success_threshold,
                    advantage_clip=adv_cfg.advantage_clip,
                    correctness_aware=True,
                    aux_gate_all_wrong=0.0,
                    aux_gate_partial=0.0,
                    aux_gate_all_correct=0.0,
                    aux_advantage_weight=0.0,
                )
                t_adv_vec = compute_group_advantages(
                    total_rewards,
                    task_only_cfg,
                    task_rewards=task_rewards,
                    aux_rewards=aux_rewards,
                    group_sizes=list(group_sizes),
                ).advantages
                a_adv_vec = adv_out.advantages - t_adv_vec
            else:
                # Standard GRPO linear decomposition using shared total_std denominator
                t_adv_list: list[float] = []
                a_adv_list: list[float] = []
                offset = 0
                for gs in group_sizes:
                    g_tot = torch.tensor(total_rewards[offset : offset + gs], dtype=torch.float32)
                    g_task = torch.tensor(task_rewards[offset : offset + gs], dtype=torch.float32)
                    g_aux = torch.tensor(aux_rewards[offset : offset + gs], dtype=torch.float32)
                    tot_std = float(g_tot.std(unbiased=False).item())
                    if tot_std <= adv_cfg.std_tol:
                        t_adv_list.extend([0.0] * gs)
                        a_adv_list.extend([0.0] * gs)
                    else:
                        denom = (tot_std + adv_cfg.eps) if adv_cfg.std_norm else 1.0
                        t_adv_list.extend(((g_task - g_task.mean()) / denom).tolist())
                        a_adv_list.extend(((g_aux - g_aux.mean()) / denom).tolist())
                    offset += gs
                t_adv_vec = torch.tensor(t_adv_list, dtype=torch.float32)
                a_adv_vec = torch.tensor(a_adv_list, dtype=torch.float32)
            adv_tensor = adv_out.advantages.to(target_device)
            active_idx = [i for i, a in enumerate(adv_out.active_mask.tolist()) if a]
            if active_idx:
                act_t = torch.tensor(active_idx, dtype=torch.long, device=target_device)
                a_ids = input_ids.index_select(0, act_t)
                a_attn = attn_mask.index_select(0, act_t)
                a_cm = comp_mask.index_select(0, act_t)
                a_old = old_logps.index_select(0, act_t)
                a_ref = ref_logps.index_select(0, act_t)
                a_adv = adv_tensor.index_select(0, act_t)
            else:
                a_ids = a_attn = a_cm = a_old = a_ref = a_adv = None

            # Pass 1: Policy gradient ONLY (kl_coef = 0.0)
            params = _restore_init()
            base_model.train()
            if a_ids is not None:
                with autocast_ctx:
                    pi_pol = compute_completion_logprobs(
                        base_model,
                        a_ids,
                        a_attn,
                        a_cm,
                        chunk_size=chunk_size,
                        use_cache=False,
                    )
                    loss_pol = compute_grpo_loss(
                        pi_pol.token_logprobs,
                        a_old,
                        a_adv,
                        pi_pol.completion_mask,
                        ref_logps=a_ref,
                        token_entropy=pi_pol.token_entropy,
                        clip_eps=clip_eps,
                        kl_coef=0.0,
                        kl_estimator=kl_estimator,
                        length_norm=length_norm,
                        max_completion_length=max_completion_length,
                    )
                loss_pol.policy_loss.backward()
                pol_loss_val = float(loss_pol.policy_loss.detach().item())
            else:
                pol_loss_val = 0.0
            g_pol = _flatten_grads(params)
            pol_grad_norm = float(torch.linalg.vector_norm(g_pol).item())

            # Pass 2: KL gradient ONLY
            params = _restore_init()
            base_model.train()
            if a_ids is not None:
                with autocast_ctx:
                    pi_kl = compute_completion_logprobs(
                        base_model,
                        a_ids,
                        a_attn,
                        a_cm,
                        chunk_size=chunk_size,
                        use_cache=False,
                    )
                    loss_kl = compute_grpo_loss(
                        pi_kl.token_logprobs,
                        a_old,
                        torch.zeros_like(a_adv),
                        pi_kl.completion_mask,
                        ref_logps=a_ref,
                        token_entropy=pi_kl.token_entropy,
                        clip_eps=clip_eps,
                        kl_coef=kl_coef,
                        kl_estimator=kl_estimator,
                        length_norm=length_norm,
                        max_completion_length=max_completion_length,
                    )
                weighted_kl = kl_coef * loss_kl.kl_loss
                weighted_kl.backward()
                kl_loss_val = float(weighted_kl.detach().item())
            else:
                kl_loss_val = 0.0
            g_kl = _flatten_grads(params)
            kl_grad_norm = float(torch.linalg.vector_norm(g_kl).item())

            # Pass 3: Combined total loss -> clip -> actual AdamW step
            params = _restore_init()
            w_before = _flatten_params(params)
            opt = torch.optim.AdamW(params, lr=learning_rate, weight_decay=0.0)
            base_model.train()
            if a_ids is not None:
                with autocast_ctx:
                    pi_tot = compute_completion_logprobs(
                        base_model,
                        a_ids,
                        a_attn,
                        a_cm,
                        chunk_size=chunk_size,
                        use_cache=False,
                    )
                    loss_tot = compute_grpo_loss(
                        pi_tot.token_logprobs,
                        a_old,
                        a_adv,
                        pi_tot.completion_mask,
                        ref_logps=a_ref,
                        token_entropy=pi_tot.token_entropy,
                        clip_eps=clip_eps,
                        kl_coef=kl_coef,
                        kl_estimator=kl_estimator,
                        length_norm=length_norm,
                        max_completion_length=max_completion_length,
                    )
                loss_tot.loss.backward()
                tot_loss_val = float(loss_tot.loss.detach().item())
                g_tot_pre = _flatten_grads(params)
                tot_grad_norm_pre = float(torch.linalg.vector_norm(g_tot_pre).item())
                torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
                g_tot_post = _flatten_grads(params)
                tot_grad_norm_post = float(torch.linalg.vector_norm(g_tot_post).item())
                opt.step()
            else:
                tot_loss_val = 0.0
                g_tot_pre = _flatten_grads(params)
                tot_grad_norm_pre = 0.0
                tot_grad_norm_post = 0.0
            w_after = _flatten_params(params)
            delta_w = w_after - w_before
            upd_l2 = float(torch.linalg.vector_norm(delta_w).item())
            upd_linf = float(delta_w.abs().max().item()) if delta_w.numel() > 0 else 0.0

            policy_grad_vecs[arm_name] = g_pol
            total_grad_vecs[arm_name] = g_tot_pre
            update_vecs[arm_name] = delta_w

            arm_results[arm_name] = ArmGradientMeasurement(
                arm=arm_name,
                task_advantages=[round(float(x), 6) for x in t_adv_vec.tolist()],
                aux_advantages=[round(float(x), 6) for x in a_adv_vec.tolist()],
                total_advantages=[round(float(x), 6) for x in adv_out.advantages.tolist()],
                abs_adv_sum=round(float(adv_out.advantages.abs().sum().item()), 6),
                all_wrong_aux_var_groups=int(adv_out.all_wrong_aux_var_groups),
                policy_loss=round(pol_loss_val, 8),
                kl_loss=round(kl_loss_val, 8),
                total_loss=round(tot_loss_val, 8),
                policy_grad_norm=round(pol_grad_norm, 8),
                kl_grad_norm=round(kl_grad_norm, 8),
                total_grad_norm_pre_clip=round(tot_grad_norm_pre, 8),
                total_grad_norm_post_clip=round(tot_grad_norm_post, 8),
                grad_cos_policy_vs_kl=_cosine_sim(g_pol, g_kl),
                param_update_l2=round(upd_l2, 8),
                param_update_linf=round(upd_linf, 8),
            )
    finally:
        _restore_init()
        base_model.train(was_training)

    # Pairwise gradient & parameter-update comparisons across arms
    pairwise: dict[str, Any] = {}
    arm_names = list(configs.keys())
    for i in range(len(arm_names)):
        for j in range(i + 1, len(arm_names)):
            a, b = arm_names[i], arm_names[j]
            pairwise[f"{a}_vs_{b}"] = {
                "policy_grad_cos": _cosine_sim(policy_grad_vecs[a], policy_grad_vecs[b]),
                "policy_grad_l2_diff": round(
                    float(
                        torch.linalg.vector_norm(policy_grad_vecs[a] - policy_grad_vecs[b]).item()
                    ),
                    8,
                ),
                "total_grad_cos": _cosine_sim(total_grad_vecs[a], total_grad_vecs[b]),
                "total_grad_l2_diff": round(
                    float(torch.linalg.vector_norm(total_grad_vecs[a] - total_grad_vecs[b]).item()),
                    8,
                ),
                "param_update_cos": _cosine_sim(update_vecs[a], update_vecs[b]),
                "param_update_l2_diff": round(
                    float(torch.linalg.vector_norm(update_vecs[a] - update_vecs[b]).item()),
                    8,
                ),
            }

    return {
        "kl_coef": kl_coef,
        "kl_estimator": kl_estimator,
        "learning_rate": learning_rate,
        "max_grad_norm": max_grad_norm,
        "num_sequences": n_seqs,
        "group_sizes": list(group_sizes),
        "task_rewards": [float(x) for x in task_rewards],
        "aux_rewards": [float(x) for x in aux_rewards],
        "arms": {k: v.to_dict() for k, v in arm_results.items()},
        "pairwise": pairwise,
    }


def run_toy_gradient_regime_suite(
    *,
    kl_coef_zero: bool = False,
    kl_coef: float = 0.04,
    seed: int = 42,
) -> dict[str, Any]:
    """Run all 8 regimes on a deterministic small Transformer/LM (CPU-fast, exact FP32)."""

    class _SmallAuditLM(nn.Module):
        def __init__(self, vocab: int = 32, dim: int = 24) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, dim)
            self.proj = nn.Linear(dim, dim)
            self.head = nn.Linear(dim, vocab)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            use_cache: bool = False,
        ) -> Any:
            h = torch.tanh(self.proj(self.embed(input_ids)))
            return type("_Out", (), {"logits": self.head(h)})()

    torch.manual_seed(seed)
    model = _SmallAuditLM()
    ref_model = copy.deepcopy(model)
    # Perturb model slightly away from ref_model so KL gradient is realistically non-zero!
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))

    effective_kl = 0.0 if kl_coef_zero else kl_coef
    results: dict[str, Any] = {}
    for spec in default_v2_1_gradient_regimes():
        n = len(spec.task_rewards)
        prompt_ids = [[2, 3, 4, 5] for _ in range(n)]
        # Distinct completion tokens per candidate so gradients do not trivially cancel
        completion_ids = [[6 + ((i * 3 + j) % 20) for j in range(5)] for i in range(n)]
        results[spec.name] = {
            "description": spec.description,
            "aux_weight_scale": spec.aux_weight_scale,
            **measure_single_step_gradients(
                model,
                prompt_ids=prompt_ids,
                completion_ids=completion_ids,
                pad_token_id=0,
                task_rewards=spec.task_rewards,
                aux_rewards=spec.aux_rewards,
                group_sizes=spec.group_sizes,
                ref_model=ref_model,
                kl_coef=effective_kl,
                learning_rate=1e-3,
                max_grad_norm=1.0,
                bf16=False,
            ),
        }

    # Verify exact mathematical invariants
    r3 = results["3_all_wrong_diff_aux"]["arms"]
    r7a = results["7a_aux_weight_0.02"]["arms"]
    r7b = results["7b_aux_weight_0.002"]["arms"]
    invariants = {
        "standard_grpo_scale_invariant_policy_grad": math.isclose(
            r3["D"]["policy_grad_norm"],
            r7a["D"]["policy_grad_norm"],
            rel_tol=1e-4,
            abs_tol=1e-6,
        )
        and math.isclose(
            r3["D"]["policy_grad_norm"],
            r7b["D"]["policy_grad_norm"],
            rel_tol=1e-4,
            abs_tol=1e-6,
        ),
        "decoupled_E_scales_linearly_with_aux_weight": math.isclose(
            r7a["E"]["policy_grad_norm"],
            0.1 * r3["E"]["policy_grad_norm"],
            rel_tol=1e-4,
            abs_tol=1e-6,
        ),
        "gated_F_zeroes_all_wrong_policy_grad": (
            r3["F"]["policy_grad_norm"] == 0.0
            and r7a["F"]["policy_grad_norm"] == 0.0
            and r7b["F"]["policy_grad_norm"] == 0.0
        ),
        "gated_F_still_receives_kl_grad_when_pi_ne_ref": (
            (r3["F"]["kl_grad_norm"] > 0.0)
            if effective_kl > 0.0
            else (r3["F"]["kl_grad_norm"] == 0.0)
        ),
    }

    return {
        "kl_coef": effective_kl,
        "seed": seed,
        "invariants": invariants,
        "regimes": results,
    }
