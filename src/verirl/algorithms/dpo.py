"""Pure-PyTorch white-box DPO loss, on-policy preference pairing, and Online DPO loop."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from verirl.algorithms.sft import VALID_LR_SCHEDULERS, build_lr_scheduler
from verirl.rollout.logprobs import (
    build_prompt_completion_tensors,
    compute_completion_logprobs,
)
from verirl.verifiers.base import TaskExample, TrainingVerifier, VerifierResult

_MARGIN_EPS = 1e-9


@dataclass(frozen=True, slots=True)
class DPOConfig:
    """Configuration for white-box DPO and Online DPO training."""

    beta: float = 0.1
    length_normalize: bool = False
    min_reward_margin: float = 0.2
    max_pairs_per_prompt: int = 1
    learning_rate: float = 5e-5
    weight_decay: float = 0.0
    num_iterations: int = 1
    num_epochs_per_iter: int = 1
    num_generations: int = 4
    batch_size: int = 2
    grad_accum_steps: int = 1
    max_grad_norm: float = 1.0
    lr_scheduler: str = "cosine"
    warmup_ratio: float = 0.05
    warmup_steps: int | None = None
    max_new_tokens: int = 128
    temperature: float = 0.8
    top_p: float = 0.95
    left_pad_prompts: bool = True
    chunk_size: int | None = None
    bf16: bool = False
    seed: int = 42
    shuffle: bool = True
    output_dir: str | None = None

    def __post_init__(self) -> None:
        if self.beta <= 0.0 or not math.isfinite(self.beta):
            raise ValueError(f"beta must be positive and finite, got {self.beta}.")
        if self.min_reward_margin < 0.0 or not math.isfinite(self.min_reward_margin):
            raise ValueError(
                f"min_reward_margin must be >= 0 and finite, got {self.min_reward_margin}."
            )
        if self.max_pairs_per_prompt < 1:
            raise ValueError(
                f"max_pairs_per_prompt must be >= 1, got {self.max_pairs_per_prompt}."
            )
        if self.learning_rate <= 0.0 or not math.isfinite(self.learning_rate):
            raise ValueError(
                f"learning_rate must be positive and finite, got {self.learning_rate}."
            )
        if self.weight_decay < 0.0 or not math.isfinite(self.weight_decay):
            raise ValueError(f"weight_decay must be >= 0 and finite, got {self.weight_decay}.")
        if self.num_iterations < 1:
            raise ValueError(f"num_iterations must be >= 1, got {self.num_iterations}.")
        if self.num_epochs_per_iter < 1:
            raise ValueError(f"num_epochs_per_iter must be >= 1, got {self.num_epochs_per_iter}.")
        if self.num_generations < 2:
            raise ValueError(
                f"num_generations must be >= 2 for pairing, got {self.num_generations}."
            )
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}.")
        if self.grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}.")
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


@dataclass(frozen=True, slots=True)
class DPOLossOutput:
    """Loss tensor and detached implicit-reward diagnostics from ``compute_dpo_loss``."""

    loss: torch.Tensor
    per_example_loss: torch.Tensor
    chosen_rewards: torch.Tensor
    rejected_rewards: torch.Tensor
    reward_margin: torch.Tensor
    reward_accuracy: float


@dataclass(frozen=True, slots=True)
class PreferencePair:
    """Single text preference pair constructed from on-policy rollouts."""

    prompt_id: str
    prompt: str
    chosen: str
    rejected: str
    chosen_reward: float
    rejected_reward: float
    reward_margin: float
    chosen_action: str = ""
    rejected_action: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TokenizedPreferencePair:
    """Pre-tokenized preference pair for direct DPO optimization."""

    prompt_ids: tuple[int, ...]
    chosen_ids: tuple[int, ...]
    rejected_ids: tuple[int, ...]
    prompt_id: str = ""
    chosen_reward: float = 1.0
    rejected_reward: float = 0.0


@dataclass(frozen=True, slots=True)
class DPOTrainResult:
    """Summary returned by ``train_dpo_on_pairs`` and ``train_online_dpo``."""

    history: list[dict[str, float]] = field(default_factory=list)
    total_steps: int = 0
    total_pairs_used: int = 0
    final_loss: float = 0.0
    final_reward_margin: float = 0.0
    final_reward_accuracy: float = 0.0


def compute_dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    *,
    beta: float = 0.1,
    length_normalize: bool = False,
    chosen_lengths: torch.Tensor | None = None,
    rejected_lengths: torch.Tensor | None = None,
) -> DPOLossOutput:
    """Compute exact Direct Preference Optimization loss and implicit-reward metrics.

    When ``length_normalize=False`` (standard DPO):
        ``r_chosen  = beta * (log pi(y_w|x) - log pi_ref(y_w|x))``
        ``r_rejected = beta * (log pi(y_l|x) - log pi_ref(y_l|x))``
        ``loss = -mean(logsigmoid(r_chosen - r_rejected))``

    When ``length_normalize=True``:
        Both policy and reference sequence logprobs are divided by their
        corresponding valid completion token counts before computing ``beta * delta``.
    """
    if beta <= 0.0 or not math.isfinite(beta):
        raise ValueError(f"beta must be positive and finite, got {beta}.")

    pi_w = policy_chosen_logps.float()
    pi_l = policy_rejected_logps.float()
    ref_w = ref_chosen_logps.float()
    ref_l = ref_rejected_logps.float()

    if not (pi_w.shape == pi_l.shape == ref_w.shape == ref_l.shape):
        raise ValueError(
            "All four logprob tensors must have identical shapes; got "
            f"{tuple(pi_w.shape)}, {tuple(pi_l.shape)}, {tuple(ref_w.shape)}, {tuple(ref_l.shape)}."
        )
    if pi_w.numel() == 0:
        raise ValueError("Cannot compute DPO loss on empty logprob tensors.")

    if length_normalize:
        if chosen_lengths is None or rejected_lengths is None:
            raise ValueError(
                "chosen_lengths and rejected_lengths must be provided when length_normalize=True."
            )
        w_len = chosen_lengths.to(device=pi_w.device, dtype=torch.float32).clamp(min=1.0)
        l_len = rejected_lengths.to(device=pi_l.device, dtype=torch.float32).clamp(min=1.0)
        if w_len.shape != pi_w.shape or l_len.shape != pi_l.shape:
            raise ValueError(
                f"Length tensor shapes {tuple(w_len.shape)}, {tuple(l_len.shape)} "
                f"must match logprob shape {tuple(pi_w.shape)}."
            )
        pi_w = pi_w / w_len
        ref_w = ref_w / w_len
        pi_l = pi_l / l_len
        ref_l = ref_l / l_len

    chosen_rewards = beta * (pi_w - ref_w)
    rejected_rewards = beta * (pi_l - ref_l)
    logits = chosen_rewards - rejected_rewards

    per_example_loss = -F.logsigmoid(logits)
    loss = per_example_loss.mean()

    chosen_det = chosen_rewards.detach()
    rejected_det = rejected_rewards.detach()
    margin_det = (chosen_det - rejected_det).detach()
    accuracy = float((chosen_det > rejected_det).float().mean().item())

    return DPOLossOutput(
        loss=loss,
        per_example_loss=per_example_loss,
        chosen_rewards=chosen_det,
        rejected_rewards=rejected_det,
        reward_margin=margin_det,
        reward_accuracy=accuracy,
    )


def build_preference_pairs_from_rollouts(
    prompts: Sequence[TaskExample | str],
    completions_per_prompt: Sequence[Sequence[str]],
    verifier_results_per_prompt: Sequence[Sequence[VerifierResult | float]],
    *,
    min_reward_margin: float = 0.2,
    max_pairs_per_prompt: int = 1,
) -> list[PreferencePair]:
    """Construct chosen/rejected preference pairs from scored on-policy rollouts.

    For each prompt, pairs distinct completions whose verifier reward difference
    satisfies ``r_chosen - r_rejected >= min_reward_margin``, ordered by largest
    reward margin first (up to ``max_pairs_per_prompt`` pairs per prompt).
    """
    if not (len(prompts) == len(completions_per_prompt) == len(verifier_results_per_prompt)):
        raise ValueError(
            "prompts, completions_per_prompt, and verifier_results_per_prompt "
            "must have the same length."
        )
    if min_reward_margin < 0.0:
        raise ValueError(f"min_reward_margin must be >= 0, got {min_reward_margin}.")
    if max_pairs_per_prompt < 1:
        raise ValueError(f"max_pairs_per_prompt must be >= 1, got {max_pairs_per_prompt}.")

    pairs: list[PreferencePair] = []
    for idx, (prompt_item, completions, results) in enumerate(
        zip(prompts, completions_per_prompt, verifier_results_per_prompt, strict=True)
    ):
        if len(completions) != len(results):
            raise ValueError(
                f"Prompt index {idx}: {len(completions)} completions != {len(results)} results."
            )
        if len(completions) < 2:
            continue

        if isinstance(prompt_item, TaskExample):
            prompt_id = prompt_item.prompt_id
            prompt_text = prompt_item.prompt
        else:
            prompt_id = f"prompt_{idx}"
            prompt_text = str(prompt_item)

        scored: list[tuple[float, int, str, VerifierResult | None]] = []
        for c_idx, (comp, res) in enumerate(zip(completions, results, strict=True)):
            if isinstance(res, VerifierResult):
                reward = float(res.total_reward)
                v_obj: VerifierResult | None = res
            else:
                reward = float(res)
                v_obj = None
            scored.append((reward, c_idx, comp, v_obj))

        # Enumerate candidate (chosen, rejected) pairs with sufficient margin.
        candidates: list[tuple[float, float, int, int, PreferencePair]] = []
        seen_text_pairs: set[tuple[str, str]] = set()
        for r_w, idx_w, comp_w, v_w in scored:
            for r_l, idx_l, comp_l, v_l in scored:
                if idx_w == idx_l or comp_w == comp_l:
                    continue
                margin = r_w - r_l
                if margin + _MARGIN_EPS < min_reward_margin:
                    continue
                text_key = (comp_w, comp_l)
                if text_key in seen_text_pairs:
                    continue
                seen_text_pairs.add(text_key)
                meta: dict[str, Any] = {}
                if v_w is not None and v_l is not None:
                    meta = {
                        "chosen_task_reward": v_w.task_reward,
                        "rejected_task_reward": v_l.task_reward,
                        "chosen_error_tag": v_w.error_tag,
                        "rejected_error_tag": v_l.error_tag,
                    }
                pair = PreferencePair(
                    prompt_id=prompt_id,
                    prompt=prompt_text,
                    chosen=comp_w,
                    rejected=comp_l,
                    chosen_reward=r_w,
                    rejected_reward=r_l,
                    reward_margin=margin,
                    chosen_action="" if v_w is None else v_w.action_type,
                    rejected_action="" if v_l is None else v_l.action_type,
                    metadata=meta,
                )
                candidates.append((margin, r_w, -idx_w, -idx_l, pair))

        candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)
        for item in candidates[:max_pairs_per_prompt]:
            pairs.append(item[4])

    return pairs


def _reference_context_for(ref_policy: Any) -> AbstractContextManager[nn.Module]:
    """Resolve a reference policy provider into a no-grad model context manager."""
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
        "ref_policy must be a ReferenceManager (DualAdapterReferenceManager / "
        "MergedSFTReferenceManager / FrozenModelReferenceManager) or a frozen nn.Module; "
        f"got {type(ref_policy).__name__}."
    )


def _tokenize_preference_pairs(
    pairs: Sequence[PreferencePair | TokenizedPreferencePair | Mapping[str, Any]],
    *,
    tokenizer: Any | None = None,
) -> list[TokenizedPreferencePair]:
    tokenized: list[TokenizedPreferencePair] = []
    for idx, item in enumerate(pairs):
        if isinstance(item, TokenizedPreferencePair):
            tokenized.append(item)
        elif isinstance(item, PreferencePair):
            if tokenizer is None:
                raise ValueError(
                    "tokenizer is required to tokenize PreferencePair text instances."
                )
            p_raw = tokenizer(item.prompt, add_special_tokens=True)["input_ids"]
            w_raw = tokenizer(item.chosen, add_special_tokens=False)["input_ids"]
            l_raw = tokenizer(item.rejected, add_special_tokens=False)["input_ids"]
            p_ids = tuple(int(t) for t in p_raw)
            w_enc = [int(t) for t in w_raw]
            l_enc = [int(t) for t in l_raw]
            eos_id = getattr(tokenizer, "eos_token_id", None)
            if eos_id is not None:
                if not w_enc or w_enc[-1] != eos_id:
                    w_enc.append(int(eos_id))
                if not l_enc or l_enc[-1] != eos_id:
                    l_enc.append(int(eos_id))
            tokenized.append(
                TokenizedPreferencePair(
                    prompt_ids=p_ids,
                    chosen_ids=tuple(w_enc),
                    rejected_ids=tuple(l_enc),
                    prompt_id=item.prompt_id,
                    chosen_reward=item.chosen_reward,
                    rejected_reward=item.rejected_reward,
                )
            )
        elif isinstance(item, Mapping):
            if "prompt_ids" in item and "chosen_ids" in item and "rejected_ids" in item:
                tokenized.append(
                    TokenizedPreferencePair(
                        prompt_ids=tuple(int(t) for t in item["prompt_ids"]),
                        chosen_ids=tuple(int(t) for t in item["chosen_ids"]),
                        rejected_ids=tuple(int(t) for t in item["rejected_ids"]),
                        prompt_id=str(item.get("prompt_id", f"p{idx}")),
                        chosen_reward=float(item.get("chosen_reward", 1.0)),
                        rejected_reward=float(item.get("rejected_reward", 0.0)),
                    )
                )
            else:
                raise ValueError(
                    f"Mapping pair at index {idx} must have prompt_ids, chosen_ids, rejected_ids."
                )
        else:
            raise TypeError(f"Unsupported preference pair at index {idx}: {type(item).__name__}.")
    return tokenized


def _score_pair_batch(
    model: nn.Module,
    batch: Sequence[TokenizedPreferencePair],
    pad_token_id: int,
    *,
    left_pad_prompts: bool,
    chunk_size: int | None,
    device: torch.device,
    use_bf16: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (chosen_sum_logps, rejected_sum_logps, chosen_lens, rejected_lens) in one pass."""
    n = len(batch)
    prompts = [p.prompt_ids for p in batch] + [p.prompt_ids for p in batch]
    completions = [p.chosen_ids for p in batch] + [p.rejected_ids for p in batch]

    input_ids, attention_mask, completion_mask = build_prompt_completion_tensors(
        prompts,
        completions,
        pad_token_id,
        left_pad_prompts=left_pad_prompts,
        device=device,
    )
    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16
        else nullcontext()
    )
    with autocast_ctx:
        out = compute_completion_logprobs(
            model,
            input_ids,
            attention_mask,
            completion_mask,
            chunk_size=chunk_size,
            use_cache=False,
        )
    chosen_logps = out.sum_logprobs[:n]
    rejected_logps = out.sum_logprobs[n:]
    chosen_lens = out.valid_token_counts[:n]
    rejected_lens = out.valid_token_counts[n:]
    return chosen_logps, rejected_logps, chosen_lens, rejected_lens


def train_dpo_on_pairs(
    policy_model: nn.Module,
    ref_policy: Any,
    pairs: Sequence[PreferencePair | TokenizedPreferencePair | Mapping[str, Any]],
    config: DPOConfig,
    *,
    pad_token_id: int | None = None,
    tokenizer: Any | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    num_epochs: int | None = None,
    device: torch.device | str | None = None,
) -> DPOTrainResult:
    """Train ``policy_model`` on preference pairs against an explicit ``ref_policy``."""
    torch.manual_seed(config.seed)
    rng = random.Random(config.seed)

    if pad_token_id is None:
        tok_pad = getattr(tokenizer, "pad_token_id", None) if tokenizer is not None else None
        if tok_pad is None:
            tok_pad = getattr(tokenizer, "eos_token_id", None) if tokenizer is not None else None
        if tok_pad is None:
            raise ValueError("pad_token_id must be provided when tokenizer has no pad/eos ID.")
        pad_id = int(tok_pad)
    else:
        pad_id = int(pad_token_id)

    tok_pairs = _tokenize_preference_pairs(pairs, tokenizer=tokenizer)
    if not tok_pairs:
        return DPOTrainResult()

    if device is None:
        first_param = next(policy_model.parameters(), None)
        target_device = first_param.device if first_param is not None else torch.device("cpu")
    else:
        target_device = torch.device(device)
        policy_model.to(target_device)

    trainable_params = [p for p in policy_model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("policy_model has no trainable parameters (requires_grad=True).")

    opt = optimizer or torch.optim.AdamW(
        trainable_params,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    epochs = config.num_epochs_per_iter if num_epochs is None else int(num_epochs)
    macro_batch_size = config.batch_size * config.grad_accum_steps
    total_steps = max(1, math.ceil(len(tok_pairs) / macro_batch_size)) * epochs
    sched = scheduler or build_lr_scheduler(
        opt,
        config.lr_scheduler,
        total_steps,
        warmup_ratio=config.warmup_ratio,
        warmup_steps=config.warmup_steps,
    )

    use_bf16 = bool(config.bf16 and target_device.type == "cuda")
    policy_model.train()

    history: list[dict[str, float]] = []
    global_step = 0
    total_pairs_used = 0

    for epoch in range(epochs):
        order = list(range(len(tok_pairs)))
        if config.shuffle:
            rng.shuffle(order)

        for macro_start in range(0, len(order), macro_batch_size):
            macro_indices = order[macro_start : macro_start + macro_batch_size]
            macro_n = len(macro_indices)
            opt.zero_grad(set_to_none=True)

            macro_loss_sum = 0.0
            macro_margin_sum = 0.0
            macro_acc_sum = 0.0

            for mb_start in range(0, macro_n, config.batch_size):
                mb_indices = macro_indices[mb_start : mb_start + config.batch_size]
                mb_pairs = [tok_pairs[i] for i in mb_indices]
                mb_n = len(mb_pairs)

                with _reference_context_for(ref_policy) as ref_model:
                    ref_w, ref_l, _, _ = _score_pair_batch(
                        ref_model,
                        mb_pairs,
                        pad_id,
                        left_pad_prompts=config.left_pad_prompts,
                        chunk_size=config.chunk_size,
                        device=target_device,
                        use_bf16=use_bf16,
                    )

                policy_model.train()
                pi_w, pi_l, w_lens, l_lens = _score_pair_batch(
                    policy_model,
                    mb_pairs,
                    pad_id,
                    left_pad_prompts=config.left_pad_prompts,
                    chunk_size=config.chunk_size,
                    device=target_device,
                    use_bf16=use_bf16,
                )

                dpo_out = compute_dpo_loss(
                    pi_w,
                    pi_l,
                    ref_w.detach(),
                    ref_l.detach(),
                    beta=config.beta,
                    length_normalize=config.length_normalize,
                    chosen_lengths=w_lens if config.length_normalize else None,
                    rejected_lengths=l_lens if config.length_normalize else None,
                )
                scaled_loss = dpo_out.per_example_loss.sum() / float(macro_n)
                scaled_loss.backward()

                macro_loss_sum += float(dpo_out.per_example_loss.detach().sum().item())
                macro_margin_sum += float(dpo_out.reward_margin.sum().item())
                macro_acc_sum += dpo_out.reward_accuracy * mb_n

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(trainable_params, config.max_grad_norm).item()
            )
            current_lr = float(opt.param_groups[0]["lr"])
            opt.step()
            sched.step()

            global_step += 1
            total_pairs_used += macro_n
            history.append(
                {
                    "step": float(global_step),
                    "epoch": float(epoch),
                    "loss": macro_loss_sum / macro_n,
                    "reward_margin": macro_margin_sum / macro_n,
                    "reward_accuracy": macro_acc_sum / macro_n,
                    "grad_norm": grad_norm,
                    "lr": current_lr,
                    "num_pairs": float(macro_n),
                }
            )

    if config.output_dir is not None:
        target = Path(config.output_dir)
        target.mkdir(parents=True, exist_ok=True)
        if hasattr(policy_model, "save_pretrained") and callable(policy_model.save_pretrained):
            policy_model.save_pretrained(str(target))
        else:
            torch.save(policy_model.state_dict(), target / "model.pt")
        if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(str(target))

    return DPOTrainResult(
        history=history,
        total_steps=global_step,
        total_pairs_used=total_pairs_used,
        final_loss=history[-1]["loss"] if history else 0.0,
        final_reward_margin=history[-1]["reward_margin"] if history else 0.0,
        final_reward_accuracy=history[-1]["reward_accuracy"] if history else 0.0,
    )


def _default_hf_sample_completions(
    model: nn.Module,
    prompts: Sequence[str],
    tokenizer: Any,
    *,
    num_generations: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    device: torch.device,
) -> list[list[str]]:
    """Sample ``num_generations`` completions per prompt using HF ``model.generate``."""
    if not hasattr(model, "generate") or not callable(model.generate):
        raise TypeError(
            "Default sampler requires a Hugging Face model with .generate(); "
            "pass a custom `sampler` callable for non-HF models."
        )

    was_training = model.training
    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    if getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model.eval()
    completions_per_prompt: list[list[str]] = []
    try:
        with torch.no_grad():
            for prompt_text in prompts:
                enc = tokenizer(
                    [prompt_text] * num_generations,
                    return_tensors="pt",
                    padding=True,
                )
                input_ids = enc["input_ids"].to(device)
                attention_mask = enc["attention_mask"].to(device)
                prompt_len = input_ids.shape[1]

                gen_ids = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=temperature > 0.0,
                    temperature=max(temperature, 1e-5),
                    top_p=top_p,
                    top_k=0,
                    repetition_penalty=1.0,
                    pad_token_id=tokenizer.pad_token_id,
                    use_cache=True,
                )
                new_tokens = gen_ids[:, prompt_len:]
                decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
                completions_per_prompt.append([str(text) for text in decoded])
    finally:
        tokenizer.padding_side = orig_padding_side
        model.train(was_training)
    return completions_per_prompt


def train_online_dpo(
    policy_model: nn.Module,
    ref_policy: Any,
    examples: Sequence[TaskExample],
    verifier: TrainingVerifier,
    config: DPOConfig,
    *,
    tokenizer: Any | None = None,
    pad_token_id: int | None = None,
    prompt_formatter: Callable[[TaskExample], str] | None = None,
    sampler: Callable[[nn.Module, Sequence[str], int], Sequence[Sequence[str]]] | None = None,
    pair_tokenizer: Callable[[Sequence[PreferencePair]], Sequence[TokenizedPreferencePair]]
    | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    device: torch.device | str | None = None,
) -> DPOTrainResult:
    """Run iterative Online DPO: sample -> verify -> filter pairs -> DPO update.

    Each iteration:
      1. Generates ``config.num_generations`` on-policy completions per example.
      2. Scores completions with ``verifier.score(example, completion)``.
      3. Constructs preference pairs with reward difference >= ``config.min_reward_margin``.
      4. Updates ``policy_model`` against the frozen post-SFT ``ref_policy``.
    """
    if not examples:
        raise ValueError("examples must be non-empty.")

    torch.manual_seed(config.seed)

    if device is None:
        first_param = next(policy_model.parameters(), None)
        target_device = first_param.device if first_param is not None else torch.device("cpu")
    else:
        target_device = torch.device(device)
        policy_model.to(target_device)

    trainable_params = [p for p in policy_model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("policy_model has no trainable parameters (requires_grad=True).")

    opt = optimizer or torch.optim.AdamW(
        trainable_params,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    formatted_prompts = [
        prompt_formatter(ex) if prompt_formatter is not None else ex.prompt
        for ex in examples
    ]

    all_history: list[dict[str, float]] = []
    total_steps = 0
    total_pairs_used = 0

    for iteration in range(config.num_iterations):
        if sampler is not None:
            completions_per_prompt = [
                list(comps)
                for comps in sampler(policy_model, formatted_prompts, config.num_generations)
            ]
        else:
            if tokenizer is None:
                raise ValueError("Either `sampler` or `tokenizer` must be provided.")
            completions_per_prompt = _default_hf_sample_completions(
                policy_model,
                formatted_prompts,
                tokenizer,
                num_generations=config.num_generations,
                max_new_tokens=config.max_new_tokens,
                temperature=config.temperature,
                top_p=config.top_p,
                device=target_device,
            )

        verifier_results_per_prompt: list[list[VerifierResult]] = []
        rollout_rewards: list[float] = []
        for ex, completions in zip(examples, completions_per_prompt, strict=True):
            res_list = [verifier.score(ex, comp) for comp in completions]
            verifier_results_per_prompt.append(res_list)
            rollout_rewards.extend(r.total_reward for r in res_list)

        # Build PreferencePairs using formatted prompt text so DPO trains on the exact prompt
        # that generated the completions.
        raw_pairs = build_preference_pairs_from_rollouts(
            examples,
            completions_per_prompt,
            verifier_results_per_prompt,
            min_reward_margin=config.min_reward_margin,
            max_pairs_per_prompt=config.max_pairs_per_prompt,
        )
        prompt_map = {ex.prompt_id: fp for ex, fp in zip(examples, formatted_prompts, strict=True)}
        pairs = [
            PreferencePair(
                prompt_id=p.prompt_id,
                prompt=prompt_map.get(p.prompt_id, p.prompt),
                chosen=p.chosen,
                rejected=p.rejected,
                chosen_reward=p.chosen_reward,
                rejected_reward=p.rejected_reward,
                reward_margin=p.reward_margin,
                chosen_action=p.chosen_action,
                rejected_action=p.rejected_action,
                metadata=dict(p.metadata),
            )
            for p in raw_pairs
        ]

        mean_rollout_reward = (
            float(sum(rollout_rewards) / len(rollout_rewards)) if rollout_rewards else 0.0
        )

        if not pairs:
            all_history.append(
                {
                    "iteration": float(iteration),
                    "step": float(total_steps),
                    "num_pairs": 0.0,
                    "mean_rollout_reward": mean_rollout_reward,
                    "loss": 0.0,
                    "reward_margin": 0.0,
                    "reward_accuracy": 0.0,
                }
            )
            continue

        train_inputs: Sequence[PreferencePair | TokenizedPreferencePair] = (
            pair_tokenizer(pairs) if pair_tokenizer is not None else pairs
        )
        iter_cfg = DPOConfig(
            beta=config.beta,
            length_normalize=config.length_normalize,
            min_reward_margin=config.min_reward_margin,
            max_pairs_per_prompt=config.max_pairs_per_prompt,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            num_iterations=1,
            num_epochs_per_iter=config.num_epochs_per_iter,
            num_generations=config.num_generations,
            batch_size=config.batch_size,
            grad_accum_steps=config.grad_accum_steps,
            max_grad_norm=config.max_grad_norm,
            lr_scheduler=config.lr_scheduler,
            warmup_ratio=config.warmup_ratio,
            warmup_steps=config.warmup_steps,
            left_pad_prompts=config.left_pad_prompts,
            chunk_size=config.chunk_size,
            bf16=config.bf16,
            seed=config.seed + iteration,
            shuffle=config.shuffle,
            output_dir=None,
        )
        iter_res = train_dpo_on_pairs(
            policy_model,
            ref_policy,
            train_inputs,
            iter_cfg,
            pad_token_id=pad_token_id,
            tokenizer=tokenizer,
            optimizer=opt,
            num_epochs=config.num_epochs_per_iter,
            device=target_device,
        )

        total_steps += iter_res.total_steps
        total_pairs_used += iter_res.total_pairs_used
        for row in iter_res.history:
            enriched = dict(row)
            enriched["iteration"] = float(iteration)
            enriched["mean_rollout_reward"] = mean_rollout_reward
            all_history.append(enriched)

    if config.output_dir is not None:
        target = Path(config.output_dir)
        target.mkdir(parents=True, exist_ok=True)
        if hasattr(policy_model, "save_pretrained") and callable(policy_model.save_pretrained):
            policy_model.save_pretrained(str(target))
        else:
            torch.save(policy_model.state_dict(), target / "model.pt")
        if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(str(target))

    return DPOTrainResult(
        history=all_history,
        total_steps=total_steps,
        total_pairs_used=total_pairs_used,
        final_loss=all_history[-1]["loss"] if all_history else 0.0,
        final_reward_margin=all_history[-1]["reward_margin"] if all_history else 0.0,
        final_reward_accuracy=all_history[-1]["reward_accuracy"] if all_history else 0.0,
    )
