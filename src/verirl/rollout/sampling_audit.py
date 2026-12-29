"""Sampling-vs-training logprob consistency verification (v1.2).

Compares per-token log-probabilities computed from the actual processed scores
used during autoregressive generation against pre-update ``old_logps`` recomputed
by ``compute_completion_logprobs`` under left-padding, variable lengths, EOS,
truncation, and multiple batch sizes.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from verirl.rollout.logprobs import (
    build_prompt_completion_tensors,
    compute_completion_logprobs,
)
from verirl.rollout.sampler import (
    _generate_pure_pytorch_batch,
    _left_pad_prompt_batch,
    _trim_generated_tokens,
)


@dataclass(frozen=True, slots=True)
class SamplingAlignmentReport:
    """Detailed token-level comparison between generation logprobs and recomputed old_logps."""

    num_sequences: int
    num_tokens: int
    eos_stopped_count: int
    truncated_count: int
    max_abs_err: float
    mean_abs_err: float
    p50_abs_err: float
    p95_abs_err: float
    p99_abs_err: float
    per_sequence_max_err: list[float]
    per_sequence_lengths: list[int]
    per_sequence_stopped_by_eos: list[bool]
    effective_generation_config: dict[str, Any]
    dtype: str
    device: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def inspect_effective_generation_config(
    model: nn.Module,
    *,
    do_sample: bool,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
    max_new_tokens: int,
    pad_token_id: int,
    eos_token_id: int | Sequence[int] | None,
) -> dict[str, Any]:
    """Inspect and return the effective generation parameters and active logits processors."""
    info: dict[str, Any] = {
        "requested": {
            "do_sample": bool(do_sample),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": int(top_k),
            "repetition_penalty": float(repetition_penalty),
            "max_new_tokens": int(max_new_tokens),
            "pad_token_id": int(pad_token_id),
            "eos_token_id": eos_token_id,
        },
        "is_hf_generate": bool(hasattr(model, "generate") and callable(model.generate)),
        "model_default_generation_config": None,
        "effective": {
            "do_sample": bool(do_sample and temperature > 0.0),
            "temperature": float(temperature) if (do_sample and temperature > 0.0) else 1.0,
            "top_p": float(top_p) if (do_sample and temperature > 0.0) else 1.0,
            "top_k": int(top_k) if (do_sample and temperature > 0.0) else 0,
            "repetition_penalty": float(repetition_penalty),
            "max_new_tokens": int(max_new_tokens),
            "pad_token_id": int(pad_token_id),
            "eos_token_id": eos_token_id,
        },
        "active_logits_processors": [],
    }

    base_gen_cfg = getattr(model, "generation_config", None)
    if base_gen_cfg is not None and hasattr(base_gen_cfg, "to_dict"):
        raw_dict = base_gen_cfg.to_dict()
        info["model_default_generation_config"] = {
            k: raw_dict.get(k)
            for k in (
                "do_sample",
                "temperature",
                "top_p",
                "top_k",
                "min_p",
                "typical_p",
                "repetition_penalty",
                "eos_token_id",
                "pad_token_id",
            )
            if k in raw_dict
        }

        if hasattr(model, "_prepare_generation_config") and hasattr(model, "_get_logits_processor"):
            try:
                eff_do_sample = bool(do_sample and temperature > 0.0)
                gen_cfg_copy = copy.deepcopy(base_gen_cfg)
                gen_cfg_copy.do_sample = eff_do_sample
                gen_cfg_copy.max_new_tokens = int(max_new_tokens)
                gen_cfg_copy.pad_token_id = int(pad_token_id)
                gen_cfg_copy.repetition_penalty = float(repetition_penalty)
                if eos_token_id is not None:
                    gen_cfg_copy.eos_token_id = eos_token_id
                if eff_do_sample:
                    gen_cfg_copy.temperature = max(float(temperature), 1e-5)
                    gen_cfg_copy.top_p = float(top_p)
                    gen_cfg_copy.top_k = int(top_k)
                else:
                    gen_cfg_copy.temperature = 1.0
                    gen_cfg_copy.top_p = 1.0
                    gen_cfg_copy.top_k = 0
                if hasattr(gen_cfg_copy, "min_p"):
                    gen_cfg_copy.min_p = None
                if hasattr(gen_cfg_copy, "typical_p"):
                    gen_cfg_copy.typical_p = 1.0

                procs = model._get_logits_processor(
                    generation_config=gen_cfg_copy,
                    input_ids_seq_length=1,
                    encoder_input_ids=None,
                    prefix_allowed_tokens_fn=None,
                    logits_processor=None,
                    device=str(next(model.parameters()).device),
                )
                info["active_logits_processors"] = [type(p).__name__ for p in procs]
                info["effective"]["min_p"] = getattr(gen_cfg_copy, "min_p", None)
                info["effective"]["typical_p"] = getattr(gen_cfg_copy, "typical_p", 1.0)
                info["effective"]["eos_token_id"] = gen_cfg_copy.eos_token_id
            except Exception as exc:  # pragma: no cover - defensive across transformers versions
                info["logits_processor_inspect_error"] = str(exc)

    return info


def verify_generation_logprob_alignment(
    model: nn.Module,
    prompt_id_lists: Sequence[Sequence[int]],
    *,
    max_new_tokens: int = 16,
    do_sample: bool = True,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    repetition_penalty: float = 1.0,
    pad_token_id: int,
    eos_token_id: int | None = None,
    batch_size: int | None = None,
    bf16: bool = False,
    chunk_size: int | None = None,
    seed: int = 42,
    device: torch.device | str | None = None,
) -> SamplingAlignmentReport:
    """Compare step-by-step generation token logprobs against recomputed training old_logps.

    For each generated token ``t`` (up to and including EOS or ``max_new_tokens``):
      1. Extracts the processed generation score vector at step ``s``, computes
         ``log_softmax(scores[s].float(), dim=-1)``, and gathers the logprob of the
         actually sampled token.
      2. Recomputes ``old_logps`` via ``build_prompt_completion_tensors`` and
         ``compute_completion_logprobs`` (exact pre-update GRPO path).
      3. Returns exact token-level absolute error statistics and quantiles.
    """
    if not prompt_id_lists:
        raise ValueError("prompt_id_lists must be non-empty.")

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if device is None:
        first_param = next(model.parameters(), None)
        target_device = first_param.device if first_param is not None else torch.device("cpu")
    else:
        target_device = torch.device(device)

    use_bf16 = bool(bf16 and target_device.type == "cuda")
    use_hf_generate = hasattr(model, "generate") and callable(model.generate)
    eff_do_sample = bool(do_sample and temperature > 0.0)
    eff_batch = len(prompt_id_lists) if batch_size is None else max(1, int(batch_size))

    eff_gen_info = inspect_effective_generation_config(
        model,
        do_sample=do_sample,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        max_new_tokens=max_new_tokens,
        pad_token_id=pad_token_id,
        eos_token_id=eos_token_id,
    )

    was_training = model.training
    was_gc = bool(getattr(model, "is_gradient_checkpointing", False))
    prev_use_cache = (
        getattr(model.config, "use_cache", None) if hasattr(model, "config") else None
    )

    model.eval()
    if was_gc and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "config") and prev_use_cache is not None:
        model.config.use_cache = True

    all_abs_errs: list[float] = []
    per_seq_max_err: list[float] = []
    per_seq_lens: list[int] = []
    per_seq_eos: list[bool] = []
    eos_stopped_count = 0
    truncated_count = 0

    try:
        with torch.no_grad():
            for start in range(0, len(prompt_id_lists), eff_batch):
                chunk_prompts = [
                    tuple(int(t) for t in p) for p in prompt_id_lists[start : start + eff_batch]
                ]
                input_ids, attn_mask = _left_pad_prompt_batch(
                    chunk_prompts, pad_token_id, target_device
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
                            "attention_mask": attn_mask,
                            "max_new_tokens": max_new_tokens,
                            "do_sample": eff_do_sample,
                            "pad_token_id": pad_token_id,
                            "use_cache": True,
                            "repetition_penalty": repetition_penalty,
                            "output_scores": True,
                            "return_dict_in_generate": True,
                        }
                        if eos_token_id is not None:
                            gen_kwargs["eos_token_id"] = eos_token_id
                        if eff_do_sample:
                            gen_kwargs["temperature"] = max(temperature, 1e-5)
                            gen_kwargs["top_p"] = top_p
                            gen_kwargs["top_k"] = top_k
                            gen_kwargs["typical_p"] = 1.0
                            gen_kwargs["min_p"] = None
                        gen_out = model.generate(**gen_kwargs)
                        gen_ids = gen_out.sequences
                        step_scores = [s.detach().cpu() for s in gen_out.scores]
                    else:
                        gen_ids, step_scores = _generate_pure_pytorch_batch(
                            model,
                            input_ids,
                            attn_mask,
                            max_new_tokens=max_new_tokens,
                            do_sample=eff_do_sample,
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            repetition_penalty=repetition_penalty,
                            pad_token_id=pad_token_id,
                            eos_token_id=eos_token_id,
                            return_scores=True,
                        )

                new_tokens_cpu = gen_ids[:, prompt_width:].detach().cpu().tolist()
                del gen_ids, input_ids, attn_mask

                trimmed_completions: list[tuple[int, ...]] = []
                gen_lps_per_seq: list[list[float]] = []

                for row_idx, raw_seq in enumerate(new_tokens_cpu):
                    trimmed = _trim_generated_tokens(
                        raw_seq, eos_token_id=eos_token_id, pad_token_id=pad_token_id
                    )
                    stopped_by_eos = eos_token_id is not None and bool(trimmed) and (
                        trimmed[-1] == eos_token_id
                    )
                    if stopped_by_eos:
                        eos_stopped_count += 1
                    elif len(trimmed) >= max_new_tokens:
                        truncated_count += 1

                    trimmed_completions.append(trimmed)
                    per_seq_lens.append(len(trimmed))
                    per_seq_eos.append(stopped_by_eos)

                    seq_gen_lps: list[float] = []
                    for step_idx, tok_id in enumerate(trimmed):
                        score_vec = step_scores[step_idx][row_idx].float()
                        log_probs = F.log_softmax(score_vec, dim=-1)
                        seq_gen_lps.append(float(log_probs[tok_id].item()))
                    gen_lps_per_seq.append(seq_gen_lps)

                # Recompute old_logps using the exact pre-update GRPO path
                rec_ids, rec_attn, rec_comp = build_prompt_completion_tensors(
                    chunk_prompts,
                    trimmed_completions,
                    pad_token_id,
                    left_pad_prompts=True,
                    device=target_device,
                )
                if hasattr(model, "config") and prev_use_cache is not None:
                    model.config.use_cache = False
                with autocast_ctx:
                    old_out = compute_completion_logprobs(
                        model,
                        rec_ids,
                        rec_attn,
                        rec_comp,
                        chunk_size=chunk_size,
                        use_cache=False,
                    )
                if hasattr(model, "config") and prev_use_cache is not None:
                    model.config.use_cache = True

                for row_idx, gen_lps in enumerate(gen_lps_per_seq):
                    valid_mask = old_out.completion_mask[row_idx].detach().cpu()
                    old_lps = old_out.token_logprobs[row_idx].detach().cpu()[valid_mask].tolist()
                    if len(old_lps) != len(gen_lps):
                        raise AssertionError(
                            f"Token count mismatch on row {row_idx}: "
                            f"gen={len(gen_lps)} vs recomputed={len(old_lps)}."
                        )
                    seq_errs = [abs(g - o) for g, o in zip(gen_lps, old_lps, strict=True)]
                    all_abs_errs.extend(seq_errs)
                    per_seq_max_err.append(max(seq_errs, default=0.0))

                del rec_ids, rec_attn, rec_comp, old_out, step_scores
    finally:
        if hasattr(model, "config") and prev_use_cache is not None:
            model.config.use_cache = prev_use_cache
        if was_gc and hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                model.gradient_checkpointing_enable()
        model.train(was_training)
        if target_device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    err_arr = np.asarray(all_abs_errs, dtype=np.float64) if all_abs_errs else np.zeros(1)
    return SamplingAlignmentReport(
        num_sequences=len(prompt_id_lists),
        num_tokens=len(all_abs_errs),
        eos_stopped_count=eos_stopped_count,
        truncated_count=truncated_count,
        max_abs_err=float(np.max(err_arr)),
        mean_abs_err=float(np.mean(err_arr)),
        p50_abs_err=float(np.percentile(err_arr, 50)),
        p95_abs_err=float(np.percentile(err_arr, 95)),
        p99_abs_err=float(np.percentile(err_arr, 99)),
        per_sequence_max_err=per_seq_max_err,
        per_sequence_lengths=per_seq_lens,
        per_sequence_stopped_by_eos=per_seq_eos,
        effective_generation_config=eff_gen_info,
        dtype="bfloat16" if use_bf16 else "float32",
        device=str(target_device),
    )
