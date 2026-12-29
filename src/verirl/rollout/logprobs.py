"""Exact token log-probability, entropy, and prompt/completion alignment helpers.

All computations operate in float32 for numerical stability while keeping
memory usage bounded via optional sequence-chunked log-softmax evaluation.
"""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True, slots=True)
class CompletionLogprobOutput:
    """Structured output of completion-masked autoregressive log-probability scoring."""

    token_logprobs: torch.Tensor
    token_entropy: torch.Tensor
    completion_mask: torch.Tensor
    sum_logprobs: torch.Tensor
    mean_logprobs: torch.Tensor
    valid_token_counts: torch.Tensor
    mean_entropy: torch.Tensor


def compute_position_ids(attention_mask: torch.Tensor) -> torch.Tensor:
    """Compute left-padding-aware 0-indexed position IDs from an attention mask.

    For any valid token (``attention_mask == 1``), its position ID equals the
    number of preceding valid tokens in the sequence, ensuring exact equivalence
    between left-padded batches and unpadded single sequences.
    """
    if attention_mask.ndim != 2:
        raise ValueError(
            f"attention_mask must be 2D (batch, seq_len), got shape {tuple(attention_mask.shape)}."
        )
    position_ids = attention_mask.long().cumsum(dim=-1) - 1
    return position_ids.masked_fill(attention_mask == 0, 0)


def _accepted_forward_kwargs(model: nn.Module) -> tuple[set[str], bool]:
    """Return accepted keyword argument names and whether **kwargs is present."""
    target = model
    if hasattr(model, "get_base_model") and callable(model.get_base_model):
        try:
            target = model.get_base_model()
        except Exception:
            target = model
    sig = inspect.signature(target.forward)
    names = set(sig.parameters.keys())
    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    return names, has_var_kw


def forward_causal_lm_logits(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    use_cache: bool | None = False,
) -> torch.Tensor:
    """Run a CausalLM forward pass and return raw logits of shape ``(B, T, V)``."""
    accepted, has_var_kw = _accepted_forward_kwargs(model)
    kwargs: dict[str, Any] = {}
    if attention_mask is not None and ("attention_mask" in accepted or has_var_kw):
        kwargs["attention_mask"] = attention_mask
    if position_ids is not None and ("position_ids" in accepted or has_var_kw):
        kwargs["position_ids"] = position_ids
    if use_cache is not None and ("use_cache" in accepted or has_var_kw):
        kwargs["use_cache"] = use_cache

    output = model(input_ids=input_ids, **kwargs)
    logits = output.logits if hasattr(output, "logits") else output
    if not isinstance(logits, torch.Tensor):
        raise TypeError(
            f"Expected model forward to return logits Tensor or object with .logits, "
            f"got {type(logits).__name__}."
        )
    return logits


def build_prompt_completion_tensors(
    prompt_id_lists: Sequence[Sequence[int]],
    completion_id_lists: Sequence[Sequence[int]],
    pad_token_id: int,
    *,
    left_pad_prompts: bool = True,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build aligned ``(input_ids, attention_mask, completion_mask)`` tensors.

    When ``left_pad_prompts=True``:
      - Prompts are left-padded to ``max_prompt_len`` so every completion starts
        at the exact same column ``max_prompt_len``.
      - Completions are right-padded to ``max_completion_len``.

    When ``left_pad_prompts=False``:
      - Each sequence is ``prompt + completion`` right-padded to ``max(len(p)+len(c))``.

    In both modes, ``completion_mask[i, j] == 1`` if and only if position ``j``
    belongs to sequence ``i``'s completion tokens (never prompt or padding).
    """
    if len(prompt_id_lists) == 0:
        raise ValueError("prompt_id_lists must be non-empty.")
    if len(prompt_id_lists) != len(completion_id_lists):
        raise ValueError(
            f"Mismatched batch sizes: {len(prompt_id_lists)} prompts vs "
            f"{len(completion_id_lists)} completions."
        )

    prompts = [list(p) for p in prompt_id_lists]
    completions = [list(c) for c in completion_id_lists]
    batch_size = len(prompts)

    if left_pad_prompts:
        max_prompt_len = max(len(p) for p in prompts)
        max_comp_len = max(len(c) for c in completions)
        total_len = max_prompt_len + max_comp_len
    else:
        max_prompt_len = 0
        total_len = max(len(p) + len(c) for p, c in zip(prompts, completions, strict=True))

    input_ids = torch.full((batch_size, total_len), int(pad_token_id), dtype=torch.long)
    attention_mask = torch.zeros((batch_size, total_len), dtype=torch.long)
    completion_mask = torch.zeros((batch_size, total_len), dtype=torch.long)

    for idx, (prompt_ids, comp_ids) in enumerate(zip(prompts, completions, strict=True)):
        lp = len(prompt_ids)
        lc = len(comp_ids)
        if left_pad_prompts:
            p_start = max_prompt_len - lp
            c_start = max_prompt_len
        else:
            p_start = 0
            c_start = lp

        if lp > 0:
            input_ids[idx, p_start : p_start + lp] = torch.tensor(prompt_ids, dtype=torch.long)
            attention_mask[idx, p_start : p_start + lp] = 1
        if lc > 0:
            input_ids[idx, c_start : c_start + lc] = torch.tensor(comp_ids, dtype=torch.long)
            attention_mask[idx, c_start : c_start + lc] = 1
            completion_mask[idx, c_start : c_start + lc] = 1

    if device is not None:
        target_device = torch.device(device)
        input_ids = input_ids.to(target_device)
        attention_mask = attention_mask.to(target_device)
        completion_mask = completion_mask.to(target_device)

    return input_ids, attention_mask, completion_mask


def _gather_logprobs_and_entropy_single(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits_f32 = logits.float()
    log_probs = F.log_softmax(logits_f32, dim=-1)
    token_logprobs = torch.gather(
        log_probs,
        dim=-1,
        index=target_ids.long().unsqueeze(-1),
    ).squeeze(-1)
    probs = log_probs.exp()
    entropy_terms = torch.where(probs > 0, probs * log_probs, torch.zeros_like(probs))
    token_entropy = -entropy_terms.sum(dim=-1)
    return token_logprobs, token_entropy


def gather_logprobs_and_entropy(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    chunk_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather target token log-probabilities and predictive entropies from logits.

    Args:
        logits: Unnormalized logits tensor of shape ``(..., vocab_size)``.
        target_ids: Target token indices of shape ``(...)`` matching ``logits.shape[:-1]``.
        chunk_size: Optional number of flattened token positions to process per chunk
            to cap peak memory on large vocabularies.

    Returns:
        Tuple ``(token_logprobs, token_entropy)``, both float32 tensors with
        shape ``target_ids.shape``.
    """
    if logits.ndim < 2:
        raise ValueError(f"logits must have at least 2 dims, got shape {tuple(logits.shape)}.")
    if logits.shape[:-1] != target_ids.shape:
        raise ValueError(
            f"Shape mismatch: logits leading shape {tuple(logits.shape[:-1])} != "
            f"target_ids shape {tuple(target_ids.shape)}."
        )
    if chunk_size is not None and chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive when provided, got {chunk_size}.")

    if target_ids.numel() == 0:
        empty = logits.new_empty(target_ids.shape, dtype=torch.float32)
        return empty, empty.clone()

    vocab_size = logits.shape[-1]
    flat_n = target_ids.numel()

    if chunk_size is None or flat_n <= chunk_size:
        return _gather_logprobs_and_entropy_single(logits, target_ids)

    flat_logits = logits.reshape(flat_n, vocab_size)
    flat_targets = target_ids.reshape(flat_n)
    lp_chunks: list[torch.Tensor] = []
    ent_chunks: list[torch.Tensor] = []

    for start in range(0, flat_n, chunk_size):
        end = min(start + chunk_size, flat_n)
        lp, ent = _gather_logprobs_and_entropy_single(
            flat_logits[start:end],
            flat_targets[start:end],
        )
        lp_chunks.append(lp)
        ent_chunks.append(ent)

    return (
        torch.cat(lp_chunks, dim=0).reshape(target_ids.shape),
        torch.cat(ent_chunks, dim=0).reshape(target_ids.shape),
    )


def compute_completion_logprobs(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    completion_mask: torch.Tensor,
    *,
    chunk_size: int | None = None,
    position_ids: torch.Tensor | None = None,
    use_cache: bool = False,
) -> CompletionLogprobOutput:
    """Compute exact shifted, completion-only token logprobs and entropies.

    Aligns ``logits[:, :-1, :]`` against ``input_ids[:, 1:]`` and applies the
    shifted mask ``completion_mask[:, 1:] & attention_mask[:, 1:]``.
    """
    if input_ids.ndim != 2:
        raise ValueError(f"input_ids must be 2D (B, T), got shape {tuple(input_ids.shape)}.")
    if attention_mask.shape != input_ids.shape or completion_mask.shape != input_ids.shape:
        raise ValueError(
            "input_ids, attention_mask, and completion_mask must share the same shape; "
            f"got {tuple(input_ids.shape)}, {tuple(attention_mask.shape)}, "
            f"{tuple(completion_mask.shape)}."
        )

    batch_size, seq_len = input_ids.shape
    if seq_len < 2:
        empty_2d = torch.zeros((batch_size, 0), dtype=torch.float32, device=input_ids.device)
        empty_mask = torch.zeros((batch_size, 0), dtype=torch.bool, device=input_ids.device)
        zeros_1d = torch.zeros((batch_size,), dtype=torch.float32, device=input_ids.device)
        zero_counts = torch.zeros((batch_size,), dtype=torch.long, device=input_ids.device)
        return CompletionLogprobOutput(
            token_logprobs=empty_2d,
            token_entropy=empty_2d.clone(),
            completion_mask=empty_mask,
            sum_logprobs=zeros_1d,
            mean_logprobs=zeros_1d.clone(),
            valid_token_counts=zero_counts,
            mean_entropy=zeros_1d.clone(),
        )

    pos_ids = compute_position_ids(attention_mask) if position_ids is None else position_ids
    logits = forward_causal_lm_logits(
        model,
        input_ids,
        attention_mask=attention_mask,
        position_ids=pos_ids,
        use_cache=use_cache,
    )

    shift_logits = logits[:, :-1, :]
    shift_targets = input_ids[:, 1:]
    shift_mask_bool = completion_mask[:, 1:].bool() & attention_mask[:, 1:].bool()
    shift_mask_f32 = shift_mask_bool.to(dtype=torch.float32)

    raw_logprobs, raw_entropy = gather_logprobs_and_entropy(
        shift_logits,
        shift_targets,
        chunk_size=chunk_size,
    )

    token_logprobs = raw_logprobs * shift_mask_f32
    token_entropy = raw_entropy * shift_mask_f32

    valid_token_counts = shift_mask_bool.sum(dim=-1)
    denom = valid_token_counts.to(dtype=torch.float32).clamp(min=1.0)
    sum_logprobs = token_logprobs.sum(dim=-1)
    mean_logprobs = sum_logprobs / denom
    mean_entropy = token_entropy.sum(dim=-1) / denom

    return CompletionLogprobOutput(
        token_logprobs=token_logprobs,
        token_entropy=token_entropy,
        completion_mask=shift_mask_bool,
        sum_logprobs=sum_logprobs,
        mean_logprobs=mean_logprobs,
        valid_token_counts=valid_token_counts,
        mean_entropy=mean_entropy,
    )
