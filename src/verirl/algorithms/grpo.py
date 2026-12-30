"""Pure-PyTorch white-box GRPO / Dr.GRPO trainer with explicit three-policy separation.

Explicitly separates:
  1. **Reference Policy** (``ref_policy``): frozen post-SFT weights accessed via
     ``MergedSFTReferenceManager``, ``DualAdapterReferenceManager``, or
     ``FrozenModelReferenceManager`` (never misusing ``disable_adapter()`` on an
     unmerged SFT LoRA model).
  2. **Old Policy** (``old_logps``): detached per-token log-probabilities captured
     once right after rollout sampling and held fixed across ``inner_updates``.
  3. **Current Policy** (``policy_model``): updated across ``inner_updates >= 1``
     gradient steps against ``old_logps`` and ``ref_logps``.

Supports independent 2x2 normalization switches (``std_norm`` on/off x
``length_norm`` on/off), fine-grained zero-variance group filtering
(``"none" | "total" | "task"``), ``k1``/``k3`` KL regularization, and automatic
``v0.1`` ``rollouts.jsonl`` export for ``verirl diagnose``.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from verirl.algorithms.advantages import (
    VALID_ZERO_VAR_FILTERS,
    AdvantageConfig,
    compute_group_advantages,
)
from verirl.algorithms.kl import VALID_KL_ESTIMATORS, compute_kl_penalty
from verirl.algorithms.sft import VALID_LR_SCHEDULERS, build_lr_scheduler
from verirl.rollout.determinism import (
    DeterminismConfig,
    StepTrajectoryRecorder,
    apply_determinism_mode,
    capture_rng_state,
    optimizer_state_digest,
    restore_rng_state,
    rng_state_digests,
    seed_all_rngs,
    trainable_grads_digest,
    trainable_params_digest,
)
from verirl.rollout.logprobs import (
    build_prompt_completion_tensors,
    compute_completion_logprobs,
)
from verirl.rollout.sampler import (
    RolloutBatch,
    RolloutSamplerConfig,
    append_rollouts,
    sample_group_rollouts,
)
from verirl.schema import dump_rollouts
from verirl.verifiers.base import HeldoutEvaluator, TaskExample, TrainingVerifier


@dataclass(frozen=True, slots=True)
class GRPOConfig:
    """Configuration for white-box GRPO / Dr.GRPO training."""

    num_steps: int = 10
    prompts_per_step: int = 2
    num_generations: int = 4
    generation_batch_size: int = 8
    train_micro_batch_size: int = 2
    inner_updates: int = 1
    learning_rate: float = 1e-5
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    lr_scheduler: str = "cosine"
    warmup_ratio: float = 0.05
    warmup_steps: int | None = None
    clip_eps: float = 0.2
    clip_eps_high: float | None = None
    kl_coef: float = 0.04
    kl_estimator: str = "k3"
    clamp_log_ratio: float = 20.0
    std_norm: bool = True
    length_norm: bool = True
    zero_var_filter: str = "none"
    advantage_eps: float = 1e-8
    advantage_clip: float | None = None
    task_success_threshold: float = 0.5
    correctness_aware: bool = False
    aux_gate_all_wrong: float = 0.0
    aux_gate_partial: float = 1.0
    aux_gate_all_correct: float = 1.0
    aux_advantage_weight: float = 1.0
    max_new_tokens: int = 128
    max_prompt_tokens: int | None = None
    temperature: float = 0.8
    top_p: float = 0.95
    top_k: int = 0
    repetition_penalty: float = 1.0
    do_sample: bool = True
    chunk_size: int | None = 128
    bf16: bool = False
    seed: int = 42
    schedule_seed: int | None = None
    rollout_seed: int | None = None
    optimizer_seed: int | None = None
    deterministic_mode: bool = False
    deterministic_attention_backend: str = "math"
    deterministic_warn_only: bool = False
    record_trajectory: bool = False
    per_prompt_rollout_rng: bool = False
    aux_loss_mode: str = "none"
    aux_loss_weight: float = 0.0
    action_margin: float = 2.0
    action_margin_length_norm: bool = False
    shuffle: bool = True
    output_dir: str | None = None
    save_checkpoint: bool = True

    def __post_init__(self) -> None:
        if self.num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {self.num_steps}.")
        if self.prompts_per_step < 1:
            raise ValueError(f"prompts_per_step must be >= 1, got {self.prompts_per_step}.")
        if self.num_generations < 2:
            raise ValueError(f"num_generations must be >= 2 for GRPO, got {self.num_generations}.")
        if self.generation_batch_size < 1:
            raise ValueError(
                f"generation_batch_size must be >= 1, got {self.generation_batch_size}."
            )
        if self.train_micro_batch_size < 1:
            raise ValueError(
                f"train_micro_batch_size must be >= 1, got {self.train_micro_batch_size}."
            )
        if self.inner_updates < 1:
            raise ValueError(f"inner_updates must be >= 1, got {self.inner_updates}.")
        if self.learning_rate <= 0.0 or not math.isfinite(self.learning_rate):
            raise ValueError(
                f"learning_rate must be positive and finite, got {self.learning_rate}."
            )
        if self.weight_decay < 0.0 or not math.isfinite(self.weight_decay):
            raise ValueError(f"weight_decay must be >= 0 and finite, got {self.weight_decay}.")
        if self.max_grad_norm <= 0.0 or not math.isfinite(self.max_grad_norm):
            raise ValueError(
                f"max_grad_norm must be positive and finite, got {self.max_grad_norm}."
            )
        if self.lr_scheduler not in VALID_LR_SCHEDULERS:
            raise ValueError(
                f"Unknown lr_scheduler {self.lr_scheduler!r}; "
                f"expected one of {VALID_LR_SCHEDULERS}."
            )
        if not (0.0 <= self.warmup_ratio <= 1.0):
            raise ValueError(f"warmup_ratio must be in [0, 1], got {self.warmup_ratio}.")
        if self.warmup_steps is not None and self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}.")
        if self.clip_eps <= 0.0 or not math.isfinite(self.clip_eps):
            raise ValueError(f"clip_eps must be positive and finite, got {self.clip_eps}.")
        if self.clip_eps_high is not None and (
            self.clip_eps_high <= 0.0 or not math.isfinite(self.clip_eps_high)
        ):
            raise ValueError(
                f"clip_eps_high must be positive and finite when set, got {self.clip_eps_high}."
            )
        if self.kl_coef < 0.0 or not math.isfinite(self.kl_coef):
            raise ValueError(f"kl_coef must be >= 0 and finite, got {self.kl_coef}.")
        if self.kl_estimator not in VALID_KL_ESTIMATORS:
            raise ValueError(
                f"Unknown kl_estimator {self.kl_estimator!r}; "
                f"expected one of {VALID_KL_ESTIMATORS}."
            )
        if self.clamp_log_ratio <= 0.0 or not math.isfinite(self.clamp_log_ratio):
            raise ValueError(
                f"clamp_log_ratio must be positive and finite, got {self.clamp_log_ratio}."
            )
        if self.zero_var_filter not in VALID_ZERO_VAR_FILTERS:
            raise ValueError(
                f"Unknown zero_var_filter {self.zero_var_filter!r}; "
                f"expected one of {VALID_ZERO_VAR_FILTERS}."
            )
        if self.advantage_eps <= 0.0 or not math.isfinite(self.advantage_eps):
            raise ValueError(
                f"advantage_eps must be positive and finite, got {self.advantage_eps}."
            )
        if not isinstance(self.correctness_aware, bool):
            raise TypeError(
                f"correctness_aware must be bool, got {type(self.correctness_aware).__name__}."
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
        if self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {self.max_new_tokens}.")
        if self.temperature < 0.0 or not math.isfinite(self.temperature):
            raise ValueError(f"temperature must be >= 0 and finite, got {self.temperature}.")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}.")
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}.")
        if self.repetition_penalty <= 0.0 or not math.isfinite(self.repetition_penalty):
            raise ValueError(
                f"repetition_penalty must be positive and finite, got {self.repetition_penalty}."
            )
        if self.chunk_size is not None and self.chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1 when set, got {self.chunk_size}.")
        if self.aux_loss_mode not in ("none", "paired_margin", "action_ce"):
            raise ValueError(
                f"Unknown aux_loss_mode {self.aux_loss_mode!r}; "
                "expected 'none', 'paired_margin', or 'action_ce'."
            )
        if self.aux_loss_weight < 0.0 or not math.isfinite(self.aux_loss_weight):
            raise ValueError(
                f"aux_loss_weight must be >= 0 and finite, got {self.aux_loss_weight}."
            )
        if self.action_margin <= 0.0 or not math.isfinite(self.action_margin):
            raise ValueError(
                f"action_margin must be > 0 and finite, got {self.action_margin}."
            )


@dataclass(frozen=True, slots=True)
class GRPOLossOutput:
    """Loss tensor and exact ratio/clip/KL/entropy diagnostics for one GRPO forward."""

    loss: torch.Tensor
    policy_loss: torch.Tensor
    kl_loss: torch.Tensor
    ratio_mean: float
    ratio_min: float
    ratio_max: float
    ratio_std: float
    clip_frac: float
    kl_mean: float
    entropy_mean: float
    active_tokens: int
    active_sequences: int


@dataclass(frozen=True, slots=True)
class GRPOStepMetrics:
    """Per-step GRPO training metrics across rollout sampling and inner updates."""

    step: int
    loss: float
    policy_loss: float
    kl_loss: float
    ratio_mean: float
    ratio_min: float
    ratio_max: float
    ratio_std: float
    clip_frac: float
    entropy_mean: float
    kl_mean: float
    effective_groups: int
    total_groups: int
    total_zero_var_groups: int
    task_zero_var_groups: int
    all_wrong_aux_var_groups: int
    mean_total_reward: float
    mean_task_reward: float
    mean_completion_tokens: float
    grad_norm: float
    lr: float
    inner_updates_run: int
    generation_time_sec: float
    step_time_sec: float
    aux_loss_mean: float = 0.0
    aux_loss_stats: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class GRPOTrainResult:
    """Summary returned by ``train_grpo``."""

    history: list[GRPOStepMetrics] = field(default_factory=list)
    total_steps: int = 0
    total_rollouts: int = 0
    total_generated_tokens: int = 0
    rollouts_path: str | None = None
    final_mean_total_reward: float = 0.0
    final_mean_task_reward: float = 0.0
    final_kl_mean: float = 0.0
    final_clip_frac: float = 0.0
    trajectory_path: str | None = None
    determinism_report: dict[str, Any] | None = None


def compute_grpo_loss(
    policy_logps: torch.Tensor,
    old_logps: torch.Tensor,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    *,
    ref_logps: torch.Tensor | None = None,
    active_mask: torch.Tensor | None = None,
    token_entropy: torch.Tensor | None = None,
    clip_eps: float = 0.2,
    clip_eps_high: float | None = None,
    kl_coef: float = 0.04,
    kl_estimator: str = "k3",
    length_norm: bool = True,
    max_completion_length: int | None = None,
    clamp_log_ratio: float = 20.0,
) -> GRPOLossOutput:
    """Compute clipped GRPO / Dr.GRPO surrogate loss with optional KL regularization.

    Normalization modes (orthogonal to ``std_norm`` in advantage computation):
      - ``length_norm=True`` (standard GRPO): each completion's token losses are
        averaged by its own valid token count ``|o_i|``, then averaged across
        active completions.
      - ``length_norm=False`` (Dr.GRPO): each completion's token losses are summed
        and divided by a fixed constant ``max_completion_length`` (defaulting to
        the tensor's completion width ``T``), removing per-completion length bias.
    """
    if policy_logps.ndim != 2 or old_logps.ndim != 2 or completion_mask.ndim != 2:
        raise ValueError(
            "policy_logps, old_logps, and completion_mask must be 2D (B, T); got "
            f"{tuple(policy_logps.shape)}, {tuple(old_logps.shape)}, "
            f"{tuple(completion_mask.shape)}."
        )
    if policy_logps.shape != old_logps.shape or policy_logps.shape != completion_mask.shape:
        raise ValueError(
            "Shape mismatch among policy_logps, old_logps, and completion_mask: "
            f"{tuple(policy_logps.shape)}, {tuple(old_logps.shape)}, "
            f"{tuple(completion_mask.shape)}."
        )
    batch_size, seq_len = policy_logps.shape
    if advantages.ndim != 1 or advantages.shape[0] != batch_size:
        raise ValueError(
            f"advantages must be 1D of length {batch_size}, got shape {tuple(advantages.shape)}."
        )
    if ref_logps is not None and ref_logps.shape != policy_logps.shape:
        raise ValueError(
            f"ref_logps shape {tuple(ref_logps.shape)} != policy_logps shape "
            f"{tuple(policy_logps.shape)}."
        )
    if active_mask is not None and (active_mask.ndim != 1 or active_mask.shape[0] != batch_size):
        raise ValueError(
            f"active_mask must be 1D of length {batch_size}, got shape {tuple(active_mask.shape)}."
        )
    if token_entropy is not None and token_entropy.shape != policy_logps.shape:
        raise ValueError(
            f"token_entropy shape {tuple(token_entropy.shape)} != policy_logps shape "
            f"{tuple(policy_logps.shape)}."
        )
    if clip_eps <= 0.0 or not math.isfinite(clip_eps):
        raise ValueError(f"clip_eps must be positive and finite, got {clip_eps}.")
    if kl_coef < 0.0 or not math.isfinite(kl_coef):
        raise ValueError(f"kl_coef must be >= 0 and finite, got {kl_coef}.")
    if kl_coef > 0.0 and ref_logps is None:
        raise ValueError("ref_logps must be provided when kl_coef > 0.")
    if max_completion_length is not None and max_completion_length < 1:
        raise ValueError(
            f"max_completion_length must be >= 1 when set, got {max_completion_length}."
        )

    eff_mask_bool = completion_mask.bool()
    if active_mask is not None:
        eff_mask_bool = eff_mask_bool & active_mask.to(device=policy_logps.device).bool().unsqueeze(
            -1
        )

    active_tokens = int(eff_mask_bool.sum().item())
    if active_tokens == 0 or seq_len == 0:
        zero = policy_logps.float().sum() * 0.0
        return GRPOLossOutput(
            loss=zero,
            policy_loss=zero,
            kl_loss=zero,
            ratio_mean=1.0,
            ratio_min=1.0,
            ratio_max=1.0,
            ratio_std=0.0,
            clip_frac=0.0,
            kl_mean=0.0,
            entropy_mean=0.0,
            active_tokens=0,
            active_sequences=0,
        )

    pi_lp = policy_logps.float()
    old_lp = old_logps.detach().float()
    adv = advantages.detach().to(device=pi_lp.device, dtype=torch.float32).unsqueeze(-1)
    mask_f32 = eff_mask_bool.to(dtype=torch.float32)

    log_ratio = (pi_lp - old_lp).clamp(min=-clamp_log_ratio, max=clamp_log_ratio)
    ratio = torch.exp(log_ratio)

    low_bound = 1.0 - clip_eps
    high_bound = 1.0 + (clip_eps if clip_eps_high is None else clip_eps_high)
    clipped_ratio = torch.clamp(ratio, min=low_bound, max=high_bound)

    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    per_token_pol_loss = -torch.minimum(surr1, surr2)

    seq_token_counts = mask_f32.sum(dim=-1)
    seq_active_mask = seq_token_counts > 0
    active_sequences = int(seq_active_mask.sum().item())
    active_seq_f32 = seq_active_mask.to(dtype=torch.float32)
    seq_denom = active_seq_f32.sum().clamp(min=1.0)

    if length_norm:
        per_seq_pol = (per_token_pol_loss * mask_f32).sum(dim=-1) / seq_token_counts.clamp(min=1.0)
        policy_loss = (per_seq_pol * active_seq_f32).sum() / seq_denom
    else:
        fixed_len = float(seq_len if max_completion_length is None else max_completion_length)
        per_seq_pol = (per_token_pol_loss * mask_f32).sum(dim=-1) / fixed_len
        policy_loss = (per_seq_pol * active_seq_f32).sum() / seq_denom

    if ref_logps is not None:
        per_token_kl = compute_kl_penalty(
            pi_lp,
            ref_logps.detach().float(),
            estimator=kl_estimator,
            clamp_log_ratio=clamp_log_ratio,
        )
        if length_norm:
            per_seq_kl = (per_token_kl * mask_f32).sum(dim=-1) / seq_token_counts.clamp(min=1.0)
            kl_loss = (per_seq_kl * active_seq_f32).sum() / seq_denom
        else:
            fixed_len = float(seq_len if max_completion_length is None else max_completion_length)
            per_seq_kl = (per_token_kl * mask_f32).sum(dim=-1) / fixed_len
            kl_loss = (per_seq_kl * active_seq_f32).sum() / seq_denom
        kl_mean = float(((per_token_kl.detach() * mask_f32).sum() / float(active_tokens)).item())
    else:
        kl_loss = pi_lp.sum() * 0.0
        kl_mean = 0.0

    total_loss = policy_loss + kl_coef * kl_loss

    with torch.no_grad():
        valid_ratios = ratio.detach()[eff_mask_bool]
        ratio_mean = float(valid_ratios.mean().item())
        ratio_min = float(valid_ratios.min().item())
        ratio_max = float(valid_ratios.max().item())
        ratio_std = float(valid_ratios.std(unbiased=False).item())

        clipped_bool = ((adv > 0.0) & (ratio.detach() > high_bound)) | (
            (adv < 0.0) & (ratio.detach() < low_bound)
        )
        clip_frac = float((clipped_bool & eff_mask_bool).float().sum().item() / active_tokens)

        if token_entropy is not None:
            entropy_mean = float(
                ((token_entropy.detach().float() * mask_f32).sum() / float(active_tokens)).item()
            )
        else:
            entropy_mean = 0.0

    return GRPOLossOutput(
        loss=total_loss,
        policy_loss=policy_loss,
        kl_loss=kl_loss,
        ratio_mean=ratio_mean,
        ratio_min=ratio_min,
        ratio_max=ratio_max,
        ratio_std=ratio_std,
        clip_frac=clip_frac,
        kl_mean=kl_mean,
        entropy_mean=entropy_mean,
        active_tokens=active_tokens,
        active_sequences=active_sequences,
    )


def _reference_context_for(
    policy_model: nn.Module,
    ref_policy: Any,
) -> AbstractContextManager[nn.Module]:
    """Resolve explicit reference policy while forbidding unmerged-base misuse."""
    if ref_policy is policy_model:
        raise ValueError(
            "ref_policy cannot be the same mutable policy_model object. "
            "Use MergedSFTReferenceManager, DualAdapterReferenceManager, or "
            "FrozenModelReferenceManager so the reference policy equals the post-SFT model."
        )
    if hasattr(ref_policy, "reference_context") and callable(ref_policy.reference_context):
        return ref_policy.reference_context()
    if isinstance(ref_policy, nn.Module):
        class _StaticRefCtx:
            def __enter__(self) -> nn.Module:
                self._was_training = ref_policy.training
                ref_policy.eval()
                self._no_grad = torch.no_grad()
                self._no_grad.__enter__()
                return ref_policy

            def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
                self._no_grad.__exit__(exc_type, exc, tb)
                ref_policy.train(self._was_training)

        return _StaticRefCtx()
    raise TypeError(
        "ref_policy must be a ReferenceManager (MergedSFTReferenceManager / "
        "DualAdapterReferenceManager / FrozenModelReferenceManager) or a separate "
        f"frozen nn.Module; got {type(ref_policy).__name__}."
    )


def _activate_policy_if_managed(ref_policy: Any) -> None:
    if hasattr(ref_policy, "activate_policy") and callable(ref_policy.activate_policy):
        ref_policy.activate_policy()


def _save_model_artifacts(
    model: nn.Module,
    output_dir: Path,
    *,
    tokenizer: Any | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "save_pretrained") and callable(model.save_pretrained):
        model.save_pretrained(str(output_dir))
    else:
        torch.save(model.state_dict(), output_dir / "model.pt")
    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(str(output_dir))


def _score_logprobs_in_microbatches(
    model: nn.Module,
    input_ids_cpu: torch.Tensor,
    attention_mask_cpu: torch.Tensor,
    completion_mask_cpu: torch.Tensor,
    *,
    micro_batch_size: int,
    chunk_size: int | None,
    device: torch.device,
    use_bf16: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run no_grad micro-batched completion logprob scoring and return CPU float32 tensors."""
    n = input_ids_cpu.shape[0]
    lp_chunks: list[torch.Tensor] = []
    ent_chunks: list[torch.Tensor] = []
    mask_chunks: list[torch.Tensor] = []
    mean_lp_chunks: list[torch.Tensor] = []
    mean_ent_chunks: list[torch.Tensor] = []

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, n, micro_batch_size):
                end = min(start + micro_batch_size, n)
                mb_ids = input_ids_cpu[start:end].to(device)
                mb_attn = attention_mask_cpu[start:end].to(device)
                mb_comp = completion_mask_cpu[start:end].to(device)

                autocast_ctx = (
                    torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
                    if use_bf16
                    else nullcontext()
                )
                with autocast_ctx:
                    out = compute_completion_logprobs(
                        model,
                        mb_ids,
                        mb_attn,
                        mb_comp,
                        chunk_size=chunk_size,
                        use_cache=False,
                    )
                lp_chunks.append(out.token_logprobs.detach().cpu())
                ent_chunks.append(out.token_entropy.detach().cpu())
                mask_chunks.append(out.completion_mask.detach().cpu())
                mean_lp_chunks.append(out.mean_logprobs.detach().cpu())
                mean_ent_chunks.append(out.mean_entropy.detach().cpu())
                del mb_ids, mb_attn, mb_comp, out
    finally:
        model.train(was_training)

    return (
        torch.cat(lp_chunks, dim=0),
        torch.cat(ent_chunks, dim=0),
        torch.cat(mask_chunks, dim=0),
        torch.cat(mean_lp_chunks, dim=0),
        torch.cat(mean_ent_chunks, dim=0),
    )


def train_grpo(
    policy_model: nn.Module,
    ref_policy: Any,
    examples: Sequence[TaskExample],
    verifier: TrainingVerifier,
    config: GRPOConfig,
    *,
    tokenizer: Any,
    evaluator: HeldoutEvaluator | None = None,
    prompt_formatter: Callable[[TaskExample], str] | None = None,
    pad_token_id: int | None = None,
    eos_token_id: int | None = None,
    generator: Callable[
        [nn.Module, Sequence[tuple[int, ...]], RolloutSamplerConfig],
        Sequence[tuple[int, ...]],
    ]
    | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    device: torch.device | str | None = None,
    step_callback: Callable[[int, nn.Module, RolloutBatch, Any], None] | None = None,
    trajectory_recorder: StepTrajectoryRecorder | None = None,
    step_plans: Sequence[Any] | None = None,
) -> GRPOTrainResult:
    """Run white-box GRPO / Dr.GRPO with explicit Reference / Old / Current policy separation.

    Per outer step:
      1. **Rollout Sampling** (eval, no_grad, KV cache): sample ``G`` completions per
         prompt, score with ``verifier`` (and optional ``evaluator``), clear GPU cache.
      2. **Old & Reference Policy Freeze** (eval, no_grad): compute detached
         ``old_logps`` (from current ``policy_model`` before inner updates) and
         ``ref_logps`` (from ``ref_policy.reference_context()``). Attach
         ``logprob_mean`` / ``entropy_mean`` / ``kl_mean`` to the ``v0.1``
         ``RolloutRecord``s and append to ``output_dir/rollouts.jsonl``.
      3. **Advantage & Filtering**: compute group advantages with 2x2 normalization
         switches (``std_norm`` / ``length_norm``) and ``zero_var_filter``.
      4. **Inner Updates** (``u = 0 .. inner_updates - 1``): update ``policy_model``
         against fixed ``old_logps`` and ``ref_logps`` using clipped GRPO loss.
    """
    if not examples:
        raise ValueError("examples must be non-empty.")

    det_report: dict[str, Any] | None = None
    if config.deterministic_mode:
        det_cfg = DeterminismConfig(
            enabled=True,
            strict_algorithms=True,
            warn_only=config.deterministic_warn_only,
            attention_backend=config.deterministic_attention_backend,
            precision="bf16" if config.bf16 else "fp32",
            separate_rollout_rng=True,
        )
        det_report = apply_determinism_mode(det_cfg)

    effective_schedule_seed = (
        config.seed if config.schedule_seed is None else config.schedule_seed
    )
    effective_rollout_seed = (
        config.seed if config.rollout_seed is None else config.rollout_seed
    )
    effective_optimizer_seed = (
        config.seed if config.optimizer_seed is None else config.optimizer_seed
    )
    isolate_rngs = bool(
        config.deterministic_mode
        or config.per_prompt_rollout_rng
        or config.rollout_seed is not None
        or config.optimizer_seed is not None
    )

    seed_all_rngs(effective_optimizer_seed)
    rng = random.Random(effective_schedule_seed)

    if device is None:
        first_param = next(policy_model.parameters(), None)
        target_device = first_param.device if first_param is not None else torch.device("cpu")
    else:
        target_device = torch.device(device)
        policy_model.to(target_device)

    rollout_rng_snapshot: dict[str, Any] | None = None
    train_rng_snapshot: dict[str, Any] | None = None
    if isolate_rngs:
        train_rng_snapshot = capture_rng_state(target_device)
        seed_all_rngs(effective_rollout_seed)
        rollout_rng_snapshot = capture_rng_state(target_device)
        restore_rng_state(train_rng_snapshot)

    recorder = trajectory_recorder
    if recorder is None and config.record_trajectory:
        recorder = StepTrajectoryRecorder()
    if recorder is not None:
        recorder.determinism_report = dict(det_report) if det_report is not None else {}
        _activate_policy_if_managed(ref_policy)
        recorder.initial_params_digest = trainable_params_digest(policy_model)

    _activate_policy_if_managed(ref_policy)
    trainable_params = [p for p in policy_model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("policy_model has no trainable parameters (requires_grad=True).")

    opt = optimizer or torch.optim.AdamW(
        trainable_params,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    planned_opt_steps = max(1, config.num_steps * config.inner_updates)
    scheduler = build_lr_scheduler(
        opt,
        config.lr_scheduler,
        planned_opt_steps,
        warmup_ratio=config.warmup_ratio,
        warmup_steps=config.warmup_steps,
    )

    use_bf16 = bool(config.bf16 and target_device.type == "cuda")
    adv_cfg = AdvantageConfig(
        std_norm=config.std_norm,
        length_norm=config.length_norm,
        zero_var_filter=config.zero_var_filter,
        eps=config.advantage_eps,
        task_success_threshold=config.task_success_threshold,
        advantage_clip=config.advantage_clip,
        correctness_aware=config.correctness_aware,
        aux_gate_all_wrong=config.aux_gate_all_wrong,
        aux_gate_partial=config.aux_gate_partial,
        aux_gate_all_correct=config.aux_gate_all_correct,
        aux_advantage_weight=config.aux_advantage_weight,
    )
    sampler_cfg = RolloutSamplerConfig(
        num_generations=config.num_generations,
        generation_batch_size=config.generation_batch_size,
        max_new_tokens=config.max_new_tokens,
        max_prompt_tokens=config.max_prompt_tokens,
        temperature=config.temperature,
        top_p=config.top_p,
        top_k=config.top_k,
        repetition_penalty=config.repetition_penalty,
        do_sample=config.do_sample,
        bf16=use_bf16,
        compute_logprobs=False,
        kl_estimator=config.kl_estimator,
        chunk_size=config.chunk_size,
        empty_cache=True,
        output_path=None,
    )

    out_dir = Path(config.output_dir) if config.output_dir is not None else None
    rollouts_file: Path | None = None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        rollouts_file = out_dir / "rollouts.jsonl"

    example_pool = list(examples)
    pool_order = list(range(len(example_pool)))
    if config.shuffle:
        rng.shuffle(pool_order)
    cursor = 0

    history: list[GRPOStepMetrics] = []
    total_rollouts = 0
    total_generated_tokens = 0
    prompt_occurrences: dict[str, int] = {}

    if step_plans is not None and len(step_plans) < config.num_steps:
        raise ValueError(
            f"step_plans length {len(step_plans)} < config.num_steps {config.num_steps}."
        )

    for step in range(config.num_steps):
        t_step0 = time.perf_counter()

        # Select prompts_per_step examples (from explicit step_plans or pool)
        current_plan = None if step_plans is None else step_plans[step]
        if current_plan is not None:
            step_examples = list(
                current_plan.examples if hasattr(current_plan, "examples") else current_plan
            )
        else:
            step_examples = []
            for _ in range(config.prompts_per_step):
                if cursor >= len(pool_order):
                    pool_order = list(range(len(example_pool)))
                    if config.shuffle:
                        rng.shuffle(pool_order)
                    cursor = 0
                step_examples.append(example_pool[pool_order[cursor]])
                cursor += 1

        # ------------------------------------------------------------------
        # Phase 1: Rollout sampling under active policy (eval, no_grad, KV cache)
        # ------------------------------------------------------------------
        _activate_policy_if_managed(ref_policy)
        if isolate_rngs and rollout_rng_snapshot is not None:
            train_rng_snapshot = capture_rng_state(target_device)
            restore_rng_state(rollout_rng_snapshot)
        rng_before_rollout = (
            rng_state_digests(target_device) if recorder is not None else {}
        )
        if config.per_prompt_rollout_rng:
            from verirl.algorithms.action_margin import derive_prompt_rollout_seed

            step_pids = [ex.prompt_id for ex in step_examples]
            if len(set(step_pids)) != len(step_pids):
                raise ValueError(
                    f"Duplicate prompt_id within a single step {step} with "
                    f"per_prompt_rollout_rng=True: {step_pids}"
                )
            sub_groups = []
            sub_records = []
            gen_sec_acc = 0.0
            gen_tok_acc = 0
            resolved_pad = 0
            for ex in step_examples:
                occ = prompt_occurrences.get(ex.prompt_id, 0)
                prompt_occurrences[ex.prompt_id] = occ + 1
                p_seed = derive_prompt_rollout_seed(effective_rollout_seed, ex.prompt_id, occ)
                seed_all_rngs(p_seed)
                sub_batch = sample_group_rollouts(
                    policy_model,
                    [ex],
                    verifier,
                    sampler_cfg,
                    tokenizer=tokenizer,
                    step=step,
                    evaluator=evaluator,
                    prompt_formatter=prompt_formatter,
                    pad_token_id=pad_token_id,
                    eos_token_id=eos_token_id,
                    generator=generator,
                    device=target_device,
                )
                sub_groups.extend(sub_batch.groups)
                sub_records.extend(sub_batch.records)
                gen_sec_acc += sub_batch.generation_time_sec
                gen_tok_acc += sub_batch.total_generated_tokens
                resolved_pad = sub_batch.pad_token_id
            batch = RolloutBatch(
                step=step,
                groups=tuple(sub_groups),
                records=tuple(sub_records),
                pad_token_id=resolved_pad,
                generation_time_sec=gen_sec_acc,
                total_generated_tokens=gen_tok_acc,
            )
        else:
            batch = sample_group_rollouts(
                policy_model,
                step_examples,
                verifier,
                sampler_cfg,
                tokenizer=tokenizer,
                step=step,
                evaluator=evaluator,
                prompt_formatter=prompt_formatter,
                pad_token_id=pad_token_id,
                eos_token_id=eos_token_id,
                generator=generator,
                device=target_device,
            )
        rng_after_rollout = (
            rng_state_digests(target_device) if recorder is not None else {}
        )
        if isolate_rngs and train_rng_snapshot is not None:
            rollout_rng_snapshot = capture_rng_state(target_device)
            restore_rng_state(train_rng_snapshot)
        total_rollouts += batch.num_completions
        total_generated_tokens += batch.total_generated_tokens

        flat_prompts = batch.flat_prompt_ids()
        flat_completions = batch.flat_completion_ids()
        input_ids_cpu, attn_mask_cpu, comp_mask_cpu = build_prompt_completion_tensors(
            flat_prompts,
            flat_completions,
            batch.pad_token_id,
            left_pad_prompts=True,
            device="cpu",
        )

        # ------------------------------------------------------------------
        # Phase 2: Freeze Old Policy logprobs and Reference Policy logprobs
        # ------------------------------------------------------------------
        _activate_policy_if_managed(ref_policy)
        old_logps_cpu, old_ent_cpu, shift_mask_cpu, old_mean_lp_cpu, old_mean_ent_cpu = (
            _score_logprobs_in_microbatches(
                policy_model,
                input_ids_cpu,
                attn_mask_cpu,
                comp_mask_cpu,
                micro_batch_size=config.train_micro_batch_size,
                chunk_size=config.chunk_size,
                device=target_device,
                use_bf16=use_bf16,
            )
        )

        with _reference_context_for(policy_model, ref_policy) as ref_model:
            ref_logps_cpu, _, _, ref_mean_lp_cpu, _ = _score_logprobs_in_microbatches(
                ref_model,
                input_ids_cpu,
                attn_mask_cpu,
                comp_mask_cpu,
                micro_batch_size=config.train_micro_batch_size,
                chunk_size=config.chunk_size,
                device=target_device,
                use_bf16=use_bf16,
            )

        # Compute pre-update per-completion KL stats for v0.1 RolloutRecord logging
        with torch.no_grad():
            old_kl_tok = compute_kl_penalty(
                old_logps_cpu,
                ref_logps_cpu,
                estimator=config.kl_estimator,
                clamp_log_ratio=config.clamp_log_ratio,
            )
            sm_f32 = shift_mask_cpu.to(dtype=torch.float32)
            seq_kl_means = (
                (old_kl_tok * sm_f32).sum(dim=-1) / sm_f32.sum(dim=-1).clamp(min=1.0)
            ).tolist()

        batch_with_stats = batch.with_updated_stats(
            logprob_means=[float(x) for x in old_mean_lp_cpu.tolist()],
            entropy_means=[float(x) for x in old_mean_ent_cpu.tolist()],
            kl_means=[float(x) for x in seq_kl_means],
        )

        if rollouts_file is not None:
            if step == 0:
                dump_rollouts(batch_with_stats.records, rollouts_file, check_unique=True)
            else:
                append_rollouts(batch_with_stats.records, rollouts_file, check_unique=True)

        # ------------------------------------------------------------------
        # Phase 3: Group advantages and zero-variance filtering
        # ------------------------------------------------------------------
        total_rewards = [r.total_reward for r in batch_with_stats.records]
        task_rewards = [r.task_reward for r in batch_with_stats.records]
        aux_rewards = [r.aux_reward_total for r in batch_with_stats.records]
        comp_tokens_list = [r.completion_tokens for r in batch_with_stats.records]

        adv_out = compute_group_advantages(
            total_rewards,
            adv_cfg,
            task_rewards=task_rewards,
            aux_rewards=aux_rewards,
            group_sizes=batch_with_stats.group_sizes(),
        )
        active_indices = [
            idx for idx, is_act in enumerate(adv_out.active_mask.tolist()) if is_act
        ]

        step_traj_rec: dict[str, Any] | None = None
        if recorder is not None:
            step_traj_rec = recorder.start_step(
                step=step,
                rng_before_rollout=rng_before_rollout,
                prompt_ids=[ex.prompt_id for ex in step_examples],
                input_token_ids=flat_prompts,
                generated_token_ids=flat_completions,
                rng_after_rollout=rng_after_rollout,
                task_rewards=task_rewards,
                aux_rewards=aux_rewards,
                total_rewards=total_rewards,
                applied_advantages=[float(x) for x in adv_out.advantages.tolist()],
                old_logprobs=old_logps_cpu,
                old_logprob_means=[float(x) for x in old_mean_lp_cpu.tolist()],
                ref_logprobs=ref_logps_cpu,
                ref_logprob_means=[float(x) for x in ref_mean_lp_cpu.tolist()],
                all_wrong_aux_var_groups=adv_out.all_wrong_aux_var_groups,
                effective_groups=adv_out.effective_groups,
            )

        # ------------------------------------------------------------------
        # Phase 4: Inner GRPO gradient updates on Current Policy
        # ------------------------------------------------------------------
        _activate_policy_if_managed(ref_policy)
        if hasattr(policy_model, "config") and hasattr(policy_model.config, "use_cache"):
            policy_model.config.use_cache = False
        policy_model.train()

        agg_loss_sum = 0.0
        agg_pol_loss_sum = 0.0
        agg_kl_loss_sum = 0.0
        agg_grad_norm_sum = 0.0
        agg_active_tokens = 0
        agg_ratio_sum = 0.0
        agg_ratio_sq_sum = 0.0
        agg_ratio_min = float("inf")
        agg_ratio_max = float("-inf")
        agg_clipped_tokens = 0.0
        agg_kl_tok_sum = 0.0
        agg_ent_tok_sum = 0.0
        agg_aux_loss_sum = 0.0
        last_aux_stats: dict[str, float] = {}
        inner_updates_run = 0
        last_lr = float(opt.param_groups[0]["lr"])

        use_aux_loss = config.aux_loss_mode != "none" and config.aux_loss_weight > 0.0
        if active_indices or use_aux_loss:
            num_active_seqs = len(active_indices)
            fixed_comp_len = config.max_new_tokens
            formatted_step_prompts = [
                prompt_formatter(ex) if prompt_formatter is not None else ex.prompt
                for ex in step_examples
            ]

            for _inner in range(config.inner_updates):
                opt.zero_grad(set_to_none=True)
                inner_loss_val = 0.0
                inner_pol_val = 0.0
                inner_kl_val = 0.0
                inner_kl_tok_sum = 0.0
                inner_tok_cnt = 0
                inner_curr_lp_means: list[float] = []
                inner_had_tokens = False

                for mb_start in range(0, num_active_seqs, config.train_micro_batch_size):
                    mb_idx = active_indices[mb_start : mb_start + config.train_micro_batch_size]
                    idx_t = torch.tensor(mb_idx, dtype=torch.long)

                    mb_ids = input_ids_cpu.index_select(0, idx_t).to(target_device)
                    mb_attn = attn_mask_cpu.index_select(0, idx_t).to(target_device)
                    mb_comp = comp_mask_cpu.index_select(0, idx_t).to(target_device)
                    mb_old_lp = old_logps_cpu.index_select(0, idx_t).to(target_device)
                    mb_ref_lp = ref_logps_cpu.index_select(0, idx_t).to(target_device)
                    mb_adv = adv_out.advantages.index_select(0, idx_t).to(target_device)

                    autocast_ctx = (
                        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
                        if use_bf16
                        else nullcontext()
                    )
                    with autocast_ctx:
                        pi_out = compute_completion_logprobs(
                            policy_model,
                            mb_ids,
                            mb_attn,
                            mb_comp,
                            chunk_size=config.chunk_size,
                            use_cache=False,
                        )
                        loss_out = compute_grpo_loss(
                            pi_out.token_logprobs,
                            mb_old_lp,
                            mb_adv,
                            pi_out.completion_mask,
                            ref_logps=mb_ref_lp,
                            token_entropy=pi_out.token_entropy,
                            clip_eps=config.clip_eps,
                            clip_eps_high=config.clip_eps_high,
                            kl_coef=config.kl_coef,
                            kl_estimator=config.kl_estimator,
                            length_norm=config.length_norm,
                            max_completion_length=fixed_comp_len,
                            clamp_log_ratio=config.clamp_log_ratio,
                        )

                    if loss_out.active_tokens > 0 and loss_out.active_sequences > 0:
                        weight = float(loss_out.active_sequences) / float(num_active_seqs)
                        (loss_out.loss * weight).backward()
                        inner_had_tokens = True

                        inner_loss_val += float(loss_out.loss.detach().item()) * weight
                        inner_pol_val += float(loss_out.policy_loss.detach().item()) * weight
                        inner_kl_val += float(loss_out.kl_loss.detach().item()) * weight

                        toks = loss_out.active_tokens
                        agg_active_tokens += toks
                        agg_ratio_sum += loss_out.ratio_mean * toks
                        # E[r^2] = Var(r) + E[r]^2
                        agg_ratio_sq_sum += (
                            loss_out.ratio_std ** 2 + loss_out.ratio_mean ** 2
                        ) * toks
                        agg_ratio_min = min(agg_ratio_min, loss_out.ratio_min)
                        agg_ratio_max = max(agg_ratio_max, loss_out.ratio_max)
                        agg_clipped_tokens += loss_out.clip_frac * toks
                        agg_kl_tok_sum += loss_out.kl_mean * toks
                        agg_ent_tok_sum += loss_out.entropy_mean * toks
                        inner_kl_tok_sum += loss_out.kl_mean * toks
                        inner_tok_cnt += toks
                        if step_traj_rec is not None:
                            inner_curr_lp_means.extend(
                                [float(x) for x in pi_out.mean_logprobs.detach().cpu().tolist()]
                            )

                    del mb_ids, mb_attn, mb_comp, mb_old_lp, mb_ref_lp, mb_adv, pi_out, loss_out

                # Optional V3 auxiliary loss (paired_margin or matched-supervision action_ce)
                if use_aux_loss:
                    from verirl.algorithms.action_margin import (
                        compute_action_ce_loss,
                        compute_paired_action_margin_loss,
                    )

                    aux_loss_tensor: torch.Tensor | None = None
                    if config.aux_loss_mode == "paired_margin":
                        if current_plan is not None and hasattr(current_plan, "complete_indices"):
                            c_idxs = list(current_plan.complete_indices)
                            m_idxs = list(current_plan.missing_indices)
                            if len(c_idxs) != len(m_idxs) or not c_idxs:
                                raise ValueError("Invalid complete/missing pair indices in plan.")
                        else:
                            c_idxs = [
                                i
                                for i, ex in enumerate(step_examples)
                                if ex.expected_action == "call"
                            ]
                            m_idxs = [
                                i
                                for i, ex in enumerate(step_examples)
                                if ex.expected_action == "clarify"
                            ]
                            if len(c_idxs) != len(m_idxs):
                                raise ValueError(
                                    f"paired_margin requires balanced (call, clarify) pairs in "
                                    f"step {step}; got {len(c_idxs)} call vs {len(m_idxs)} clarify."
                                )
                        n_pairs = len(c_idxs)
                        if n_pairs > 0:
                            aux_loss_tensor, last_aux_stats = compute_paired_action_margin_loss(
                                policy_model,
                                tokenizer,
                                [formatted_step_prompts[c_idxs[k]] for k in range(n_pairs)],
                                [formatted_step_prompts[m_idxs[k]] for k in range(n_pairs)],
                                margin=config.action_margin,
                                use_length_norm=config.action_margin_length_norm,
                                max_prompt_tokens=config.max_prompt_tokens,
                                bf16=use_bf16,
                            )
                    elif config.aux_loss_mode == "action_ce":
                        aux_loss_tensor, last_aux_stats = compute_action_ce_loss(
                            policy_model,
                            tokenizer,
                            formatted_step_prompts,
                            [ex.expected_action for ex in step_examples],
                            use_length_norm=config.action_margin_length_norm,
                            max_prompt_tokens=config.max_prompt_tokens,
                            bf16=use_bf16,
                        )
                    if aux_loss_tensor is not None:
                        scaled_aux = aux_loss_tensor * float(config.aux_loss_weight)
                        if scaled_aux.requires_grad:
                            scaled_aux.backward()
                            inner_had_tokens = True
                        aux_val = float(aux_loss_tensor.detach().item())
                        agg_aux_loss_sum += aux_val
                        inner_loss_val += aux_val * float(config.aux_loss_weight)

                if inner_had_tokens:
                    grads_pre_digest = (
                        trainable_grads_digest(policy_model)
                        if step_traj_rec is not None
                        else {}
                    )
                    grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(
                            trainable_params, config.max_grad_norm
                        ).item()
                    )
                    grad_norm_post = (
                        float(trainable_grads_digest(policy_model)["l2_norm"])
                        if step_traj_rec is not None
                        else grad_norm
                    )
                    last_lr = float(opt.param_groups[0]["lr"])
                    opt.step()
                    scheduler.step()

                    if step_traj_rec is not None and recorder is not None:
                        recorder.record_inner_update(
                            step_traj_rec,
                            inner_idx=_inner,
                            current_logprob_means=inner_curr_lp_means,
                            kl_mean=(
                                inner_kl_tok_sum / inner_tok_cnt
                                if inner_tok_cnt > 0
                                else 0.0
                            ),
                            loss=inner_loss_val,
                            policy_loss=inner_pol_val,
                            kl_loss=inner_kl_val,
                            grad_norm_pre_clip=grad_norm,
                            grad_norm_post_clip=grad_norm_post,
                            grads_digest_pre_clip=grads_pre_digest,
                            params_after_step_digest=trainable_params_digest(policy_model),
                            optimizer_after_step_digest=optimizer_state_digest(opt),
                        )

                    agg_loss_sum += inner_loss_val
                    agg_pol_loss_sum += inner_pol_val
                    agg_kl_loss_sum += inner_kl_val
                    agg_grad_norm_sum += grad_norm
                    inner_updates_run += 1

        if target_device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

        step_sec = time.perf_counter() - t_step0
        if agg_active_tokens > 0:
            ratio_mean = agg_ratio_sum / agg_active_tokens
            ratio_var = max(0.0, (agg_ratio_sq_sum / agg_active_tokens) - ratio_mean ** 2)
            ratio_std = math.sqrt(ratio_var)
            ratio_min = agg_ratio_min
            ratio_max = agg_ratio_max
            clip_frac = agg_clipped_tokens / agg_active_tokens
            kl_mean = agg_kl_tok_sum / agg_active_tokens
            entropy_mean = agg_ent_tok_sum / agg_active_tokens
        else:
            ratio_mean = 1.0
            ratio_std = 0.0
            ratio_min = 1.0
            ratio_max = 1.0
            clip_frac = 0.0
            kl_mean = float(sum(seq_kl_means) / max(1, len(seq_kl_means)))
            entropy_mean = (
                float(old_mean_ent_cpu.mean().item()) if old_mean_ent_cpu.numel() else 0.0
            )

        denom_updates = max(1, inner_updates_run)
        metrics = GRPOStepMetrics(
            step=step,
            loss=agg_loss_sum / denom_updates if inner_updates_run > 0 else 0.0,
            policy_loss=agg_pol_loss_sum / denom_updates if inner_updates_run > 0 else 0.0,
            kl_loss=agg_kl_loss_sum / denom_updates if inner_updates_run > 0 else 0.0,
            ratio_mean=ratio_mean,
            ratio_min=ratio_min,
            ratio_max=ratio_max,
            ratio_std=ratio_std,
            clip_frac=clip_frac,
            entropy_mean=entropy_mean,
            kl_mean=kl_mean,
            effective_groups=adv_out.effective_groups,
            total_groups=adv_out.total_groups,
            total_zero_var_groups=adv_out.total_zero_var_groups,
            task_zero_var_groups=adv_out.task_zero_var_groups,
            all_wrong_aux_var_groups=adv_out.all_wrong_aux_var_groups,
            mean_total_reward=float(sum(total_rewards) / len(total_rewards)),
            mean_task_reward=float(sum(task_rewards) / len(task_rewards)),
            mean_completion_tokens=float(sum(comp_tokens_list) / len(comp_tokens_list)),
            grad_norm=agg_grad_norm_sum / denom_updates if inner_updates_run > 0 else 0.0,
            lr=last_lr,
            inner_updates_run=inner_updates_run,
            generation_time_sec=batch.generation_time_sec,
            step_time_sec=step_sec,
            aux_loss_mean=agg_aux_loss_sum / denom_updates if inner_updates_run > 0 else 0.0,
            aux_loss_stats=dict(last_aux_stats),
        )
        history.append(metrics)
        if step_callback is not None:
            step_callback(step + 1, policy_model, batch_with_stats, adv_out)

    traj_path: Path | None = None
    if out_dir is not None:
        metrics_path = out_dir / "metrics.jsonl"
        with metrics_path.open("w", encoding="utf-8", newline="\n") as handle:
            for item in history:
                handle.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")
        if recorder is not None:
            traj_path = recorder.save(out_dir / "trajectory_audit.json")
        if config.save_checkpoint:
            _save_model_artifacts(policy_model, out_dir / "checkpoint", tokenizer=tokenizer)

    return GRPOTrainResult(
        history=history,
        total_steps=len(history),
        total_rollouts=total_rollouts,
        total_generated_tokens=total_generated_tokens,
        rollouts_path=str(rollouts_file) if rollouts_file is not None else None,
        final_mean_total_reward=history[-1].mean_total_reward if history else 0.0,
        final_mean_task_reward=history[-1].mean_task_reward if history else 0.0,
        final_kl_mean=history[-1].kl_mean if history else 0.0,
        final_clip_frac=history[-1].clip_frac if history else 0.0,
        trajectory_path=str(traj_path) if traj_path is not None else None,
        determinism_report=det_report,
    )
