"""Pure-PyTorch white-box Assistant-Only Masked SFT trainer."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from verirl.rollout.determinism import (
    DeterminismConfig,
    apply_determinism_mode,
    seed_all_rngs,
)
from verirl.rollout.logprobs import (
    build_prompt_completion_tensors,
    compute_position_ids,
    forward_causal_lm_logits,
)

VALID_LR_SCHEDULERS: tuple[str, ...] = ("cosine", "linear", "constant")


@dataclass(frozen=True, slots=True)
class SFTConfig:
    """Configuration for white-box Assistant-Only Masked SFT."""

    learning_rate: float = 2e-4
    weight_decay: float = 0.0
    num_epochs: int = 1
    max_steps: int | None = None
    batch_size: int = 4
    grad_accum_steps: int = 1
    max_grad_norm: float = 1.0
    lr_scheduler: str = "cosine"
    warmup_ratio: float = 0.05
    warmup_steps: int | None = None
    max_seq_len: int | None = None
    left_pad_prompts: bool = False
    bf16: bool = False
    seed: int = 42
    shuffle_seed: int | None = None
    optimizer_seed: int | None = None
    deterministic_mode: bool = False
    deterministic_attention_backend: str = "math"
    deterministic_warn_only: bool = False
    shuffle: bool = True
    output_dir: str | None = None

    def __post_init__(self) -> None:
        if self.learning_rate <= 0.0 or not math.isfinite(self.learning_rate):
            raise ValueError(
                f"learning_rate must be positive and finite, got {self.learning_rate}."
            )
        if self.weight_decay < 0.0 or not math.isfinite(self.weight_decay):
            raise ValueError(f"weight_decay must be >= 0 and finite, got {self.weight_decay}.")
        if self.num_epochs < 1:
            raise ValueError(f"num_epochs must be >= 1, got {self.num_epochs}.")
        if self.max_steps is not None and self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1 when set, got {self.max_steps}.")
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
        if self.warmup_steps is not None and self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}.")
        if self.max_seq_len is not None and self.max_seq_len < 2:
            raise ValueError(f"max_seq_len must be >= 2 when set, got {self.max_seq_len}.")


@dataclass(frozen=True, slots=True)
class SFTExample:
    """Pre-tokenized prompt/completion pair for Assistant-Only Masked SFT."""

    prompt_ids: tuple[int, ...]
    completion_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class SFTLossOutput:
    """Output of Assistant-Only Masked Cross-Entropy."""

    loss: torch.Tensor
    loss_sum: torch.Tensor
    valid_tokens: torch.Tensor
    token_accuracy: float


@dataclass(frozen=True, slots=True)
class SFTTrainResult:
    """Summary returned by ``train_sft``."""

    history: list[dict[str, float]] = field(default_factory=list)
    total_steps: int = 0
    total_valid_tokens: int = 0
    final_loss: float = 0.0
    final_token_accuracy: float = 0.0


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_type: str,
    total_steps: int,
    *,
    warmup_ratio: float = 0.05,
    warmup_steps: int | None = None,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Build a deterministic warmup + cosine/linear/constant LR scheduler."""
    if scheduler_type not in VALID_LR_SCHEDULERS:
        raise ValueError(
            f"Unknown lr_scheduler {scheduler_type!r}; expected one of {VALID_LR_SCHEDULERS}."
        )
    steps = max(1, int(total_steps))
    warmup = int(steps * warmup_ratio) if warmup_steps is None else int(warmup_steps)
    warmup = max(0, min(warmup, steps))

    def _lr_lambda(current_step: int) -> float:
        if warmup > 0 and current_step < warmup:
            return float(current_step + 1) / float(warmup)
        if scheduler_type == "constant" or steps <= warmup:
            return 1.0
        progress = float(current_step - warmup) / float(max(1, steps - warmup))
        progress = min(max(progress, 0.0), 1.0)
        if scheduler_type == "linear":
            return max(0.0, 1.0 - progress)
        # cosine decay to 0.0
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)


def compute_masked_sft_loss(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    normalizer: float | int | torch.Tensor | None = None,
) -> SFTLossOutput:
    """Compute Assistant-Only Masked Cross-Entropy with exact valid-token normalization.

    Shifts ``logits[:, :-1, :]`` against ``input_ids[:, 1:]`` and ignores all
    prompt and padding tokens. Safely returns a zero loss connected to the
    autograd graph when no valid completion tokens exist.
    """
    if logits.ndim != 3:
        raise ValueError(f"logits must be 3D (B, T, V), got shape {tuple(logits.shape)}.")
    if input_ids.ndim != 2 or completion_mask.ndim != 2:
        raise ValueError("input_ids and completion_mask must be 2D (B, T).")
    if logits.shape[:2] != input_ids.shape or completion_mask.shape != input_ids.shape:
        raise ValueError(
            "Shape mismatch among logits, input_ids, and completion_mask: "
            f"{tuple(logits.shape[:2])}, {tuple(input_ids.shape)}, {tuple(completion_mask.shape)}."
        )
    if attention_mask is not None and attention_mask.shape != input_ids.shape:
        raise ValueError(
            f"attention_mask shape {tuple(attention_mask.shape)} != "
            f"input_ids shape {tuple(input_ids.shape)}."
        )

    seq_len = input_ids.shape[1]
    if seq_len < 2:
        zero = logits.sum() * 0.0
        zero_tokens = torch.zeros((), dtype=torch.long, device=logits.device)
        return SFTLossOutput(loss=zero, loss_sum=zero, valid_tokens=zero_tokens, token_accuracy=0.0)

    shift_logits = logits[:, :-1, :].float()
    shift_targets = input_ids[:, 1:].long()
    shift_mask = completion_mask[:, 1:].bool()
    if attention_mask is not None:
        shift_mask = shift_mask & attention_mask[:, 1:].bool()

    valid_tokens = shift_mask.sum()
    if valid_tokens.item() == 0:
        zero = shift_logits.sum() * 0.0
        return SFTLossOutput(
            loss=zero,
            loss_sum=zero,
            valid_tokens=valid_tokens,
            token_accuracy=0.0,
        )

    vocab_size = shift_logits.shape[-1]
    masked_targets = torch.where(
        shift_mask,
        shift_targets,
        torch.full_like(shift_targets, -100),
    )
    loss_sum = F.cross_entropy(
        shift_logits.reshape(-1, vocab_size),
        masked_targets.reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )

    if normalizer is None:
        denom = valid_tokens.to(dtype=torch.float32)
    else:
        denom = torch.as_tensor(normalizer, dtype=torch.float32, device=logits.device).clamp(
            min=1.0
        )
    loss = loss_sum / denom

    with torch.no_grad():
        preds = shift_logits.argmax(dim=-1)
        correct = ((preds == shift_targets) & shift_mask).sum().item()
        token_accuracy = float(correct / valid_tokens.item())

    return SFTLossOutput(
        loss=loss,
        loss_sum=loss_sum,
        valid_tokens=valid_tokens,
        token_accuracy=token_accuracy,
    )


def _normalize_sft_dataset(
    dataset: Sequence[SFTExample | Mapping[str, Any]],
    *,
    tokenizer: Any | None = None,
    max_seq_len: int | None = None,
) -> list[SFTExample]:
    if len(dataset) == 0:
        raise ValueError("SFT dataset must be non-empty.")

    examples: list[SFTExample] = []
    for idx, item in enumerate(dataset):
        if isinstance(item, SFTExample):
            p_ids = list(item.prompt_ids)
            c_ids = list(item.completion_ids)
        elif isinstance(item, Mapping):
            if "prompt_ids" in item and "completion_ids" in item:
                p_ids = [int(t) for t in item["prompt_ids"]]
                c_ids = [int(t) for t in item["completion_ids"]]
            elif "prompt" in item and "completion" in item:
                if tokenizer is None:
                    raise ValueError(
                        f"Dataset item {idx} has text fields ('prompt', 'completion') "
                        "but no tokenizer was provided."
                    )
                p_enc = tokenizer(str(item["prompt"]), add_special_tokens=True)["input_ids"]
                c_enc = tokenizer(str(item["completion"]), add_special_tokens=False)["input_ids"]
                eos_id = getattr(tokenizer, "eos_token_id", None)
                if eos_id is not None and (not c_enc or c_enc[-1] != eos_id):
                    c_enc = [*c_enc, int(eos_id)]
                p_ids = [int(t) for t in p_enc]
                c_ids = [int(t) for t in c_enc]
            else:
                raise ValueError(
                    f"Dataset item {idx} must provide ('prompt_ids', 'completion_ids') "
                    "or ('prompt', 'completion')."
                )
        else:
            raise TypeError(
                f"Unsupported SFT dataset item at index {idx}: {type(item).__name__}."
            )

        if max_seq_len is not None and (len(p_ids) + len(c_ids) > max_seq_len):
            if len(p_ids) >= max_seq_len:
                p_ids = p_ids[-(max_seq_len - 1) :]
                c_ids = c_ids[:1]
            else:
                c_ids = c_ids[: max_seq_len - len(p_ids)]

        examples.append(SFTExample(prompt_ids=tuple(p_ids), completion_ids=tuple(c_ids)))
    return examples


def _save_model_artifacts(
    model: nn.Module,
    output_dir: str | Path,
    *,
    tokenizer: Any | None = None,
) -> None:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "save_pretrained") and callable(model.save_pretrained):
        model.save_pretrained(str(target))
    else:
        torch.save(model.state_dict(), target / "model.pt")
    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(str(target))


def train_sft(
    model: nn.Module,
    dataset: Sequence[SFTExample | Mapping[str, Any]],
    config: SFTConfig,
    *,
    pad_token_id: int | None = None,
    tokenizer: Any | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    device: torch.device | str | None = None,
) -> SFTTrainResult:
    """Run white-box Assistant-Only Masked SFT with exact token-normalized accumulation.

    Each optimizer step aggregates micro-batches across ``config.grad_accum_steps``
    and divides every micro-batch's summed NLL by the *macro-batch* valid token
    count, guaranteeing exact gradient equivalence with full-batch updates even
    when completions have variable lengths.
    """
    if config.deterministic_mode:
        apply_determinism_mode(
            DeterminismConfig(
                enabled=True,
                strict_algorithms=True,
                warn_only=config.deterministic_warn_only,
                attention_backend=config.deterministic_attention_backend,
                precision="bf16" if config.bf16 else "fp32",
            )
        )
    effective_shuffle_seed = (
        config.seed if config.shuffle_seed is None else config.shuffle_seed
    )
    effective_optimizer_seed = (
        config.seed if config.optimizer_seed is None else config.optimizer_seed
    )
    seed_all_rngs(effective_optimizer_seed)
    rng = random.Random(effective_shuffle_seed)

    if pad_token_id is None:
        tok_pad = getattr(tokenizer, "pad_token_id", None) if tokenizer is not None else None
        if tok_pad is None:
            tok_pad = getattr(tokenizer, "eos_token_id", None) if tokenizer is not None else None
        if tok_pad is None:
            raise ValueError("pad_token_id must be provided when tokenizer has no pad/eos ID.")
        pad_id = int(tok_pad)
    else:
        pad_id = int(pad_token_id)

    examples = _normalize_sft_dataset(
        dataset,
        tokenizer=tokenizer,
        max_seq_len=config.max_seq_len,
    )

    if device is None:
        first_param = next(model.parameters(), None)
        target_device = first_param.device if first_param is not None else torch.device("cpu")
    else:
        target_device = torch.device(device)
        model.to(target_device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("Model has no trainable parameters (requires_grad=True).")

    opt = optimizer or torch.optim.AdamW(
        trainable_params,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    macro_batch_size = config.batch_size * config.grad_accum_steps
    steps_per_epoch = max(1, math.ceil(len(examples) / macro_batch_size))
    planned_steps = steps_per_epoch * config.num_epochs
    if config.max_steps is not None:
        planned_steps = min(planned_steps, config.max_steps)

    scheduler = build_lr_scheduler(
        opt,
        config.lr_scheduler,
        planned_steps,
        warmup_ratio=config.warmup_ratio,
        warmup_steps=config.warmup_steps,
    )

    use_bf16 = bool(config.bf16 and target_device.type == "cuda")
    model.train()

    history: list[dict[str, float]] = []
    global_step = 0
    total_valid_tokens = 0

    for epoch in range(config.num_epochs):
        order = list(range(len(examples)))
        if config.shuffle:
            rng.shuffle(order)

        for macro_start in range(0, len(order), macro_batch_size):
            if config.max_steps is not None and global_step >= config.max_steps:
                break

            macro_indices = order[macro_start : macro_start + macro_batch_size]
            micro_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
            macro_valid_tokens = 0

            for mb_start in range(0, len(macro_indices), config.batch_size):
                mb_indices = macro_indices[mb_start : mb_start + config.batch_size]
                mb_examples = [examples[i] for i in mb_indices]
                input_ids, attention_mask, completion_mask = build_prompt_completion_tensors(
                    [ex.prompt_ids for ex in mb_examples],
                    [ex.completion_ids for ex in mb_examples],
                    pad_id,
                    left_pad_prompts=config.left_pad_prompts,
                    device=target_device,
                )
                if input_ids.shape[1] >= 2:
                    mb_valid = int(
                        (completion_mask[:, 1:].bool() & attention_mask[:, 1:].bool()).sum().item()
                    )
                else:
                    mb_valid = 0
                macro_valid_tokens += mb_valid
                micro_batches.append((input_ids, attention_mask, completion_mask))

            opt.zero_grad(set_to_none=True)

            if macro_valid_tokens == 0:
                continue

            macro_loss_sum = 0.0
            macro_correct = 0.0

            for input_ids, attention_mask, completion_mask in micro_batches:
                pos_ids = compute_position_ids(attention_mask)
                autocast_ctx = (
                    torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
                    if use_bf16
                    else nullcontext()
                )
                with autocast_ctx:
                    logits = forward_causal_lm_logits(
                        model,
                        input_ids,
                        attention_mask=attention_mask,
                        position_ids=pos_ids,
                        use_cache=False,
                    )
                    loss_out = compute_masked_sft_loss(
                        logits,
                        input_ids,
                        completion_mask,
                        attention_mask=attention_mask,
                        normalizer=macro_valid_tokens,
                    )

                loss_out.loss.backward()
                mb_tokens = int(loss_out.valid_tokens.item())
                macro_loss_sum += float(loss_out.loss_sum.detach().item())
                macro_correct += loss_out.token_accuracy * mb_tokens

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(trainable_params, config.max_grad_norm).item()
            )
            current_lr = float(opt.param_groups[0]["lr"])
            opt.step()
            scheduler.step()

            global_step += 1
            total_valid_tokens += macro_valid_tokens
            step_loss = macro_loss_sum / macro_valid_tokens
            step_acc = macro_correct / macro_valid_tokens

            history.append(
                {
                    "step": float(global_step),
                    "epoch": float(epoch),
                    "loss": step_loss,
                    "token_accuracy": step_acc,
                    "grad_norm": grad_norm,
                    "lr": current_lr,
                    "valid_tokens": float(macro_valid_tokens),
                }
            )

        if config.max_steps is not None and global_step >= config.max_steps:
            break

    if config.output_dir is not None:
        _save_model_artifacts(model, config.output_dir, tokenizer=tokenizer)

    final_loss = history[-1]["loss"] if history else 0.0
    final_acc = history[-1]["token_accuracy"] if history else 0.0
    return SFTTrainResult(
        history=history,
        total_steps=global_step,
        total_valid_tokens=total_valid_tokens,
        final_loss=final_loss,
        final_token_accuracy=final_acc,
    )
