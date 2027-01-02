"""Single-GPU batched left-padded rollout sampler and v0.1 JSONL logger.

Implements explicit memory phase separation between generation (``eval()``,
``torch.no_grad()``, KV cache enabled, gradient checkpointing disabled) and
subsequent policy gradient updates, automatically scoring completions with a
``TrainingVerifier`` (and optional ``HeldoutEvaluator``) and emitting strictly
validated ``v0.1`` ``RolloutRecord`` objects.
"""

from __future__ import annotations

import copy
import json
import math
import time
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from verirl.rollout.logprobs import (
    build_prompt_completion_tensors,
    compute_completion_logprobs,
    compute_position_ids,
    forward_causal_lm_logits,
)
from verirl.schema import RolloutRecord, RolloutValidationError, dump_rollouts, load_rollouts
from verirl.verifiers.base import (
    EvalResult,
    HeldoutEvaluator,
    TaskExample,
    TrainingVerifier,
    VerifierResult,
    to_rollout_record,
)


@dataclass(frozen=True, slots=True)
class RolloutSamplerConfig:
    """Configuration for single-GPU batched group rollout sampling."""

    num_generations: int = 4
    generation_batch_size: int = 8
    max_new_tokens: int = 128
    max_prompt_tokens: int | None = None
    temperature: float = 0.8
    top_p: float = 0.95
    top_k: int = 0
    repetition_penalty: float = 1.0
    do_sample: bool = True
    bf16: bool = False
    compute_logprobs: bool = False
    kl_estimator: str = "k3"
    chunk_size: int | None = None
    empty_cache: bool = True
    output_path: str | None = None
    append_output: bool = True

    def __post_init__(self) -> None:
        if self.num_generations < 1:
            raise ValueError(f"num_generations must be >= 1, got {self.num_generations}.")
        if self.generation_batch_size < 1:
            raise ValueError(
                f"generation_batch_size must be >= 1, got {self.generation_batch_size}."
            )
        if self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {self.max_new_tokens}.")
        if self.max_prompt_tokens is not None and self.max_prompt_tokens < 1:
            raise ValueError(
                f"max_prompt_tokens must be >= 1 when set, got {self.max_prompt_tokens}."
            )
        if self.temperature < 0.0 or not math.isfinite(self.temperature):
            raise ValueError(f"temperature must be >= 0 and finite, got {self.temperature}.")
        if not (0.0 < self.top_p <= 1.0) or not math.isfinite(self.top_p):
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}.")
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}.")
        if self.repetition_penalty <= 0.0 or not math.isfinite(self.repetition_penalty):
            raise ValueError(
                f"repetition_penalty must be positive and finite, got {self.repetition_penalty}."
            )
        if self.kl_estimator not in ("k1", "k3"):
            raise ValueError(
                f"kl_estimator must be 'k1' or 'k3', got {self.kl_estimator!r}."
            )
        if self.chunk_size is not None and self.chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1 when set, got {self.chunk_size}.")


@dataclass(frozen=True, slots=True)
class SampledGroup:
    """All ``G`` rollouts sampled for a single prompt at a single training step."""

    step: int
    prompt_id: str
    group_id: str
    prompt: str
    prompt_ids: tuple[int, ...]
    completion_ids: tuple[tuple[int, ...], ...]
    completions: tuple[str, ...]
    completion_tokens: tuple[int, ...]
    verifier_results: tuple[VerifierResult, ...]
    eval_results: tuple[EvalResult | None, ...]
    records: tuple[RolloutRecord, ...]
    example: TaskExample


@dataclass(frozen=True, slots=True)
class RolloutBatch:
    """Detached batch of sampled rollout groups ready for advantage & loss computation."""

    step: int
    groups: tuple[SampledGroup, ...]
    records: tuple[RolloutRecord, ...]
    pad_token_id: int
    generation_time_sec: float = 0.0
    total_generated_tokens: int = 0

    @property
    def num_groups(self) -> int:
        return len(self.groups)

    @property
    def num_completions(self) -> int:
        return len(self.records)

    def flat_prompt_ids(self) -> list[tuple[int, ...]]:
        """Return one prompt token tuple per flat completion across all groups."""
        out: list[tuple[int, ...]] = []
        for group in self.groups:
            out.extend([group.prompt_ids] * len(group.completion_ids))
        return out

    def flat_completion_ids(self) -> list[tuple[int, ...]]:
        """Return completion token tuples flattened across all groups."""
        out: list[tuple[int, ...]] = []
        for group in self.groups:
            out.extend(group.completion_ids)
        return out

    def group_sizes(self) -> list[int]:
        """Return the number of completions in each group."""
        return [len(group.completion_ids) for group in self.groups]

    def with_updated_stats(
        self,
        *,
        logprob_means: Sequence[float | None] | None = None,
        entropy_means: Sequence[float | None] | None = None,
        kl_means: Sequence[float | None] | None = None,
    ) -> RolloutBatch:
        """Return a new RolloutBatch with updated per-completion scalar logprob/entropy/KL stats."""
        total = self.num_completions
        if logprob_means is not None and len(logprob_means) != total:
            raise ValueError(
                f"logprob_means length {len(logprob_means)} != num_completions {total}."
            )
        if entropy_means is not None and len(entropy_means) != total:
            raise ValueError(
                f"entropy_means length {len(entropy_means)} != num_completions {total}."
            )
        if kl_means is not None and len(kl_means) != total:
            raise ValueError(f"kl_means length {len(kl_means)} != num_completions {total}.")

        new_groups: list[SampledGroup] = []
        new_records: list[RolloutRecord] = []
        offset = 0
        for group in self.groups:
            g_records: list[RolloutRecord] = []
            for rec in group.records:
                lp = rec.logprob_mean if logprob_means is None else logprob_means[offset]
                ent = rec.entropy_mean if entropy_means is None else entropy_means[offset]
                kl = rec.kl_mean if kl_means is None else kl_means[offset]
                updated = RolloutRecord(
                    step=rec.step,
                    prompt_id=rec.prompt_id,
                    group_id=rec.group_id,
                    completion_id=rec.completion_id,
                    prompt=rec.prompt,
                    completion=rec.completion,
                    completion_tokens=rec.completion_tokens,
                    task_reward=rec.task_reward,
                    aux_rewards=dict(rec.aux_rewards),
                    total_reward=rec.total_reward,
                    action_type=rec.action_type,
                    error_tag=rec.error_tag,
                    eval_success=rec.eval_success,
                    logprob_mean=None if lp is None else float(lp),
                    entropy_mean=None if ent is None else float(ent),
                    kl_mean=None if kl is None else float(kl),
                    metadata=copy.deepcopy(rec.metadata),
                )
                g_records.append(updated)
                new_records.append(updated)
                offset += 1
            new_groups.append(replace(group, records=tuple(g_records)))

        return replace(
            self,
            groups=tuple(new_groups),
            records=tuple(new_records),
        )


def append_rollouts(
    records: Sequence[RolloutRecord],
    path: str | Path,
    *,
    check_unique: bool = True,
) -> None:
    """Append strictly validated ``RolloutRecord`` objects to a UTF-8 JSONL file."""
    file_path = Path(path)
    if not file_path.exists():
        dump_rollouts(records, file_path, check_unique=check_unique)
        return

    seen: set[tuple[int, str, str]] = set()
    if check_unique:
        existing = load_rollouts(file_path)
        for rec in existing:
            seen.add(rec.primary_key)
        for idx, rec in enumerate(records, start=1):
            key = rec.primary_key
            if key in seen:
                raise RolloutValidationError(
                    f"Duplicate primary key (step={key[0]}, group_id={key[1]!r}, "
                    f"completion_id={key[2]!r}) while appending.",
                    line_number=idx,
                )
            seen.add(key)

    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("a", encoding="utf-8", newline="\n") as handle:
        for record in records:
            line = json.dumps(record.to_dict(), ensure_ascii=False, allow_nan=False)
            handle.write(f"{line}\n")


def _resolve_pad_and_eos_ids(
    tokenizer: Any | None,
    pad_token_id: int | None,
    eos_token_id: int | None,
) -> tuple[int, int | None]:
    resolved_eos = eos_token_id
    if resolved_eos is None and tokenizer is not None:
        tok_eos = getattr(tokenizer, "eos_token_id", None)
        if tok_eos is not None:
            resolved_eos = int(tok_eos)

    resolved_pad = pad_token_id
    if resolved_pad is None and tokenizer is not None:
        tok_pad = getattr(tokenizer, "pad_token_id", None)
        if tok_pad is not None:
            resolved_pad = int(tok_pad)
    if resolved_pad is None:
        resolved_pad = resolved_eos
    if resolved_pad is None:
        raise ValueError(
            "pad_token_id must be provided when tokenizer has no pad_token_id or eos_token_id."
        )
    return int(resolved_pad), resolved_eos


def _tokenize_prompt(
    prompt_text: str,
    tokenizer: Any,
    *,
    max_prompt_tokens: int | None = None,
) -> tuple[int, ...]:
    if callable(tokenizer):
        enc = tokenizer(prompt_text, add_special_tokens=True)
        raw_ids = enc["input_ids"] if isinstance(enc, dict) or hasattr(enc, "__getitem__") else enc
    elif hasattr(tokenizer, "encode"):
        raw_ids = tokenizer.encode(prompt_text, add_special_tokens=True)
    else:
        raise TypeError(
            f"tokenizer must be callable or expose .encode(), got {type(tokenizer).__name__}."
        )
    ids = [int(t) for t in raw_ids]
    if max_prompt_tokens is not None and len(ids) > max_prompt_tokens:
        ids = ids[-max_prompt_tokens:]
    if not ids:
        raise ValueError("Tokenized prompt is empty.")
    return tuple(ids)


def _decode_completion(token_ids: Sequence[int], tokenizer: Any) -> str:
    if hasattr(tokenizer, "decode") and callable(tokenizer.decode):
        return str(tokenizer.decode(list(token_ids), skip_special_tokens=True))
    if hasattr(tokenizer, "batch_decode") and callable(tokenizer.batch_decode):
        decoded = tokenizer.batch_decode([list(token_ids)], skip_special_tokens=True)
        return str(decoded[0])
    raise TypeError(
        f"tokenizer must expose .decode() or .batch_decode(), got {type(tokenizer).__name__}."
    )


def _trim_generated_tokens(
    raw_tokens: Sequence[int],
    *,
    eos_token_id: int | None,
    pad_token_id: int,
) -> tuple[int, ...]:
    """Trim right-side padding after EOS without cutting mid-sequence non-EOS pad tokens."""
    ints = [int(tok) for tok in raw_tokens]
    if not ints:
        return ()

    if eos_token_id is not None:
        for idx, tok_int in enumerate(ints):
            if tok_int == eos_token_id:
                return tuple(ints[: idx + 1])

    # No EOS encountered: strip only trailing right-side padding tokens (never mid-sequence)
    end = len(ints)
    if pad_token_id != eos_token_id:
        while end > 1 and ints[end - 1] == pad_token_id:
            end -= 1
    return tuple(ints[:end])


def _left_pad_prompt_batch(
    prompt_id_lists: Sequence[Sequence[int]],
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(p) for p in prompt_id_lists)
    batch_size = len(prompt_id_lists)
    input_ids = torch.full((batch_size, max_len), int(pad_token_id), dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    for row, p_ids in enumerate(prompt_id_lists):
        lp = len(p_ids)
        start = max_len - lp
        input_ids[row, start:] = torch.tensor(p_ids, dtype=torch.long)
        attention_mask[row, start:] = 1
    return input_ids.to(device), attention_mask.to(device)


def _process_next_token_logits(
    logits: torch.Tensor,
    *,
    generated_so_far: torch.Tensor | None = None,
    do_sample: bool,
    temperature: float,
    top_p: float,
    top_k: int = 0,
    repetition_penalty: float = 1.0,
) -> torch.Tensor:
    """Apply repetition penalty, temperature, top-k, and top-p warpers to raw next-token logits."""
    scores = logits.float().clone()

    if repetition_penalty != 1.0 and generated_so_far is not None:
        for row_idx in range(scores.shape[0]):
            seen = torch.unique(generated_so_far[row_idx])
            row_scores = scores[row_idx, seen]
            penalized = torch.where(
                row_scores < 0,
                row_scores * repetition_penalty,
                row_scores / repetition_penalty,
            )
            scores[row_idx, seen] = penalized

    if not do_sample or temperature <= 0.0:
        return scores

    if temperature != 1.0:
        scores = scores / max(temperature, 1e-5)

    if top_k > 0 and top_k < scores.shape[-1]:
        kth_vals = torch.topk(scores, top_k, dim=-1).values[:, -1:].contiguous()
        scores = scores.masked_fill(scores < kth_vals, float("-inf"))

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scores, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_mask = (cum_probs - sorted_probs) > top_p
        # Always keep at least the top-1 token
        remove_mask[:, 0] = False
        scatter_mask = torch.zeros_like(remove_mask)
        scatter_mask.scatter_(dim=-1, index=sorted_indices, src=remove_mask)
        scores = scores.masked_fill(scatter_mask, float("-inf"))

    return scores


def _sample_next_token(
    logits: torch.Tensor,
    *,
    generated_so_far: torch.Tensor | None = None,
    do_sample: bool,
    temperature: float,
    top_p: float,
    top_k: int = 0,
    repetition_penalty: float = 1.0,
) -> torch.Tensor:
    processed = _process_next_token_logits(
        logits,
        generated_so_far=generated_so_far,
        do_sample=do_sample,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
    )
    if not do_sample or temperature <= 0.0:
        return processed.argmax(dim=-1)
    probs = torch.softmax(processed, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def _generate_pure_pytorch_batch(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
    top_k: int = 0,
    repetition_penalty: float = 1.0,
    pad_token_id: int,
    eos_token_id: int | None,
    return_scores: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
    """Deterministic batched left-padded autoregressive sampler for non-HF nn.Module models."""
    batch_size = input_ids.shape[0]
    device = input_ids.device
    cur_ids = input_ids
    cur_mask = attention_mask
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
    step_scores: list[torch.Tensor] = []

    for _ in range(max_new_tokens):
        pos_ids = compute_position_ids(cur_mask)
        logits = forward_causal_lm_logits(
            model,
            cur_ids,
            attention_mask=cur_mask,
            position_ids=pos_ids,
            use_cache=False,
        )
        next_logits = logits[:, -1, :]
        processed = _process_next_token_logits(
            next_logits,
            generated_so_far=cur_ids,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
        )
        if return_scores:
            step_scores.append(processed.detach().cpu())
        if not do_sample or temperature <= 0.0:
            next_tokens = processed.argmax(dim=-1)
        else:
            probs = torch.softmax(processed, dim=-1)
            next_tokens = torch.multinomial(probs, num_samples=1).squeeze(-1)
        if eos_token_id is not None:
            fill_id = pad_token_id
            next_tokens = torch.where(finished, torch.full_like(next_tokens, fill_id), next_tokens)
            next_mask = (~finished).long()
            finished = finished | (next_tokens == eos_token_id)
        else:
            next_mask = torch.ones(batch_size, dtype=torch.long, device=device)

        cur_ids = torch.cat([cur_ids, next_tokens.unsqueeze(-1)], dim=-1)
        cur_mask = torch.cat([cur_mask, next_mask.unsqueeze(-1)], dim=-1)
        if eos_token_id is not None and bool(finished.all().item()):
            break

    if return_scores:
        return cur_ids, step_scores
    return cur_ids


def _generate_batched_completions(
    model: nn.Module,
    expanded_prompt_ids: Sequence[tuple[int, ...]],
    config: RolloutSamplerConfig,
    *,
    pad_token_id: int,
    eos_token_id: int | None,
    device: torch.device,
) -> list[tuple[int, ...]]:
    """Generate completion token tuples in left-padded micro-batches with KV cache enabled."""
    use_hf_generate = hasattr(model, "generate") and callable(model.generate)
    was_training = model.training
    was_gc_enabled = bool(getattr(model, "is_gradient_checkpointing", False))
    prev_use_cache = (
        getattr(model.config, "use_cache", None) if hasattr(model, "config") else None
    )

    model.eval()
    if was_gc_enabled and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "config") and prev_use_cache is not None:
        model.config.use_cache = True

    use_bf16 = bool(config.bf16 and device.type == "cuda")
    do_sample = bool(config.do_sample and config.temperature > 0.0)
    results: list[tuple[int, ...]] = []

    try:
        with torch.no_grad():
            for start in range(0, len(expanded_prompt_ids), config.generation_batch_size):
                chunk_prompts = expanded_prompt_ids[start : start + config.generation_batch_size]
                input_ids, attention_mask = _left_pad_prompt_batch(
                    chunk_prompts,
                    pad_token_id,
                    device,
                )
                prompt_width = input_ids.shape[1]

                autocast_ctx = (
                    torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
                    if use_bf16
                    else nullcontext()
                )
                with autocast_ctx:
                    if use_hf_generate:
                        gen_kwargs: dict[str, Any] = {
                            "input_ids": input_ids,
                            "attention_mask": attention_mask,
                            "max_new_tokens": config.max_new_tokens,
                            "do_sample": do_sample,
                            "pad_token_id": pad_token_id,
                            "use_cache": True,
                            "repetition_penalty": config.repetition_penalty,
                        }
                        if eos_token_id is not None:
                            gen_kwargs["eos_token_id"] = eos_token_id
                        if do_sample:
                            gen_kwargs["temperature"] = max(config.temperature, 1e-5)
                            gen_kwargs["top_p"] = config.top_p
                            gen_kwargs["top_k"] = config.top_k
                            gen_kwargs["typical_p"] = 1.0
                            gen_kwargs["min_p"] = None
                        gen_ids = model.generate(**gen_kwargs)
                    else:
                        gen_ids = _generate_pure_pytorch_batch(
                            model,
                            input_ids,
                            attention_mask,
                            max_new_tokens=config.max_new_tokens,
                            do_sample=do_sample,
                            temperature=config.temperature,
                            top_p=config.top_p,
                            top_k=config.top_k,
                            repetition_penalty=config.repetition_penalty,
                            pad_token_id=pad_token_id,
                            eos_token_id=eos_token_id,
                        )

                new_tokens_cpu = gen_ids[:, prompt_width:].detach().cpu().tolist()
                del gen_ids, input_ids, attention_mask

                for raw_seq in new_tokens_cpu:
                    results.append(
                        _trim_generated_tokens(
                            raw_seq,
                            eos_token_id=eos_token_id,
                            pad_token_id=pad_token_id,
                        )
                    )
    finally:
        if hasattr(model, "config") and prev_use_cache is not None:
            model.config.use_cache = prev_use_cache
        if was_gc_enabled and hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                model.gradient_checkpointing_enable()
        model.train(was_training)
        if config.empty_cache and device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results


def _reference_context_for(ref_policy: Any) -> Any:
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
        "ref_policy must expose reference_context() or be an nn.Module; "
        f"got {type(ref_policy).__name__}."
    )


def _compute_optional_stats(
    model: nn.Module,
    prompt_id_lists: Sequence[tuple[int, ...]],
    completion_id_lists: Sequence[tuple[int, ...]],
    *,
    pad_token_id: int,
    config: RolloutSamplerConfig,
    ref_policy: Any | None,
    device: torch.device,
) -> tuple[list[float], list[float], list[float | None]]:
    """Compute per-completion (logprob_mean, entropy_mean, kl_mean) under no_grad."""
    from verirl.algorithms.kl import compute_kl_penalty

    was_training = model.training
    model.eval()
    use_bf16 = bool(config.bf16 and device.type == "cuda")

    lp_means: list[float] = []
    ent_means: list[float] = []
    kl_means: list[float | None] = []

    try:
        with torch.no_grad():
            for start in range(0, len(prompt_id_lists), config.generation_batch_size):
                end = min(start + config.generation_batch_size, len(prompt_id_lists))
                input_ids, attention_mask, completion_mask = build_prompt_completion_tensors(
                    prompt_id_lists[start:end],
                    completion_id_lists[start:end],
                    pad_token_id,
                    left_pad_prompts=True,
                    device=device,
                )
                autocast_ctx = (
                    torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
                    if use_bf16
                    else nullcontext()
                )
                with autocast_ctx:
                    pi_out = compute_completion_logprobs(
                        model,
                        input_ids,
                        attention_mask,
                        completion_mask,
                        chunk_size=config.chunk_size,
                        use_cache=False,
                    )
                lp_means.extend(float(x) for x in pi_out.mean_logprobs.detach().cpu().tolist())
                ent_means.extend(float(x) for x in pi_out.mean_entropy.detach().cpu().tolist())

                if ref_policy is not None:
                    with _reference_context_for(ref_policy) as ref_model:
                        with autocast_ctx:
                            ref_out = compute_completion_logprobs(
                                ref_model,
                                input_ids,
                                attention_mask,
                                completion_mask,
                                chunk_size=config.chunk_size,
                                use_cache=False,
                            )
                    kl_tokens = compute_kl_penalty(
                        pi_out.token_logprobs,
                        ref_out.token_logprobs,
                        estimator=config.kl_estimator,
                    )
                    mask_f32 = pi_out.completion_mask.to(dtype=torch.float32)
                    denom = mask_f32.sum(dim=-1).clamp(min=1.0)
                    kl_seq = (kl_tokens * mask_f32).sum(dim=-1) / denom
                    kl_means.extend(float(x) for x in kl_seq.detach().cpu().tolist())
                    del ref_out, kl_tokens
                else:
                    kl_means.extend([None] * (end - start))

                del input_ids, attention_mask, completion_mask, pi_out
    finally:
        model.train(was_training)
        if config.empty_cache and device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    return lp_means, ent_means, kl_means


def sample_group_rollouts(
    model: nn.Module,
    examples: Sequence[TaskExample],
    verifier: TrainingVerifier,
    config: RolloutSamplerConfig,
    *,
    tokenizer: Any,
    step: int = 0,
    evaluator: HeldoutEvaluator | None = None,
    ref_policy: Any | None = None,
    prompt_formatter: Callable[[TaskExample], str] | None = None,
    pad_token_id: int | None = None,
    eos_token_id: int | None = None,
    generator: Callable[
        [nn.Module, Sequence[tuple[int, ...]], RolloutSamplerConfig],
        Sequence[tuple[int, ...]],
    ]
    | None = None,
    device: torch.device | str | None = None,
) -> RolloutBatch:
    """Sample ``G`` completions per prompt, score them, and build validated v0.1 RolloutRecords.

    Memory phase separation:
      1. Generation runs under ``model.eval()`` and ``torch.no_grad()`` with KV cache
         enabled and gradient checkpointing disabled.
      2. All generated token sequences are detached onto CPU and GPU generation
         buffers are explicitly freed (``torch.cuda.empty_cache()`` on CUDA) before
         returning so downstream training steps start from a clean allocator state.
    """
    if not examples:
        raise ValueError("examples must be non-empty.")
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}.")

    pad_id, eos_id = _resolve_pad_and_eos_ids(tokenizer, pad_token_id, eos_token_id)

    if device is None:
        first_param = next(model.parameters(), None)
        target_device = first_param.device if first_param is not None else torch.device("cpu")
    else:
        target_device = torch.device(device)

    formatted_prompts = [
        prompt_formatter(ex) if prompt_formatter is not None else ex.prompt for ex in examples
    ]
    prompt_id_tuples = [
        _tokenize_prompt(text, tokenizer, max_prompt_tokens=config.max_prompt_tokens)
        for text in formatted_prompts
    ]

    num_gens = config.num_generations
    expanded_prompts: list[tuple[int, ...]] = []
    for p_ids in prompt_id_tuples:
        expanded_prompts.extend([p_ids] * num_gens)

    t0 = time.perf_counter()
    if generator is not None:
        raw_gen = generator(model, expanded_prompts, config)
        flat_completion_ids = [tuple(int(t) for t in seq) for seq in raw_gen]
        if len(flat_completion_ids) != len(expanded_prompts):
            raise ValueError(
                f"Custom generator returned {len(flat_completion_ids)} completions, "
                f"expected {len(expanded_prompts)}."
            )
    else:
        flat_completion_ids = _generate_batched_completions(
            model,
            expanded_prompts,
            config,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            device=target_device,
        )
    gen_sec = time.perf_counter() - t0

    if config.compute_logprobs:
        lp_means, ent_means, kl_means = _compute_optional_stats(
            model,
            expanded_prompts,
            flat_completion_ids,
            pad_token_id=pad_id,
            config=config,
            ref_policy=ref_policy,
            device=target_device,
        )
    else:
        total_n = len(flat_completion_ids)
        lp_means = [None] * total_n  # type: ignore[list-item]
        ent_means = [None] * total_n  # type: ignore[list-item]
        kl_means = [None] * total_n

    # Ensure rollout group_ids are unique per prompt inside a step so distinct prompts
    # from the same tri-state family never merge or collide on primary_key.
    seen_group_ids: dict[str, int] = {}
    groups: list[SampledGroup] = []
    all_records: list[RolloutRecord] = []
    total_generated_tokens = 0

    for p_idx, (example, prompt_text, prompt_ids) in enumerate(
        zip(examples, formatted_prompts, prompt_id_tuples, strict=True)
    ):
        base_gid = example.prompt_id
        count = seen_group_ids.get(base_gid, 0)
        seen_group_ids[base_gid] = count + 1
        rollout_group_id = base_gid if count == 0 else f"{base_gid}__dup{count}"

        start = p_idx * num_gens
        end = start + num_gens
        g_comp_ids = tuple(flat_completion_ids[start:end])
        g_completions = tuple(_decode_completion(c_ids, tokenizer) for c_ids in g_comp_ids)
        g_comp_tokens = tuple(len(c_ids) for c_ids in g_comp_ids)
        total_generated_tokens += sum(g_comp_tokens)

        g_ver_results: list[VerifierResult] = []
        g_eval_results: list[EvalResult | None] = []
        g_records: list[RolloutRecord] = []

        for c_idx, (comp_text, comp_tok_count) in enumerate(
            zip(g_completions, g_comp_tokens, strict=True)
        ):
            flat_idx = start + c_idx
            ver_res = verifier.score(example, comp_text)
            eval_res = evaluator.evaluate(example, comp_text) if evaluator is not None else None
            g_ver_results.append(ver_res)
            g_eval_results.append(eval_res)

            rec = to_rollout_record(
                example,
                comp_text,
                ver_res,
                eval_res,
                step=step,
                completion_id=f"c{c_idx}",
                completion_tokens=comp_tok_count,
                logprob_mean=lp_means[flat_idx],
                entropy_mean=ent_means[flat_idx],
                kl_mean=kl_means[flat_idx],
                metadata={"task_group_id": example.group_id},
            )
            # Override group_id to the per-prompt rollout group ID so GRPO & diagnostics
            # group the exact G completions of this prompt together.
            if rec.group_id != rollout_group_id:
                rec = RolloutRecord(
                    step=rec.step,
                    prompt_id=rec.prompt_id,
                    group_id=rollout_group_id,
                    completion_id=rec.completion_id,
                    prompt=prompt_text,
                    completion=rec.completion,
                    completion_tokens=rec.completion_tokens,
                    task_reward=rec.task_reward,
                    aux_rewards=dict(rec.aux_rewards),
                    total_reward=rec.total_reward,
                    action_type=rec.action_type,
                    error_tag=rec.error_tag,
                    eval_success=rec.eval_success,
                    logprob_mean=rec.logprob_mean,
                    entropy_mean=rec.entropy_mean,
                    kl_mean=rec.kl_mean,
                    metadata=copy.deepcopy(rec.metadata),
                )
            elif rec.prompt != prompt_text:
                rec = RolloutRecord(
                    step=rec.step,
                    prompt_id=rec.prompt_id,
                    group_id=rec.group_id,
                    completion_id=rec.completion_id,
                    prompt=prompt_text,
                    completion=rec.completion,
                    completion_tokens=rec.completion_tokens,
                    task_reward=rec.task_reward,
                    aux_rewards=dict(rec.aux_rewards),
                    total_reward=rec.total_reward,
                    action_type=rec.action_type,
                    error_tag=rec.error_tag,
                    eval_success=rec.eval_success,
                    logprob_mean=rec.logprob_mean,
                    entropy_mean=rec.entropy_mean,
                    kl_mean=rec.kl_mean,
                    metadata=copy.deepcopy(rec.metadata),
                )
            g_records.append(rec)
            all_records.append(rec)

        groups.append(
            SampledGroup(
                step=step,
                prompt_id=example.prompt_id,
                group_id=rollout_group_id,
                prompt=prompt_text,
                prompt_ids=prompt_ids,
                completion_ids=g_comp_ids,
                completions=g_completions,
                completion_tokens=g_comp_tokens,
                verifier_results=tuple(g_ver_results),
                eval_results=tuple(g_eval_results),
                records=tuple(g_records),
                example=example,
            )
        )

    if config.output_path is not None:
        if config.append_output:
            append_rollouts(all_records, config.output_path, check_unique=True)
        else:
            dump_rollouts(all_records, config.output_path, check_unique=True)

    return RolloutBatch(
        step=step,
        groups=tuple(groups),
        records=tuple(all_records),
        pad_token_id=pad_id,
        generation_time_sec=gen_sec,
        total_generated_tokens=total_generated_tokens,
    )
