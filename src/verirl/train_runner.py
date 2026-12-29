"""Config-driven training runner powering ``verirl train --config <yaml>``.

Supports white-box ``sft``, ``dpo`` (Online DPO), and ``grpo`` (GRPO / Dr.GRPO)
on both Hugging Face CausalLMs (with PEFT LoRA + SFT->RL reference policy
management) and a lightweight built-in ``tiny`` CausalLM for fast CPU tests.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml

from verirl.data.tool_use_gen import (
    IN_DOMAIN_TOOL_SCHEMAS,
    OOD_TOOL_SCHEMAS,
    format_tool_use_prompt,
    generate_tool_use_dataset,
)
from verirl.verifiers import get_evaluator, get_verifier, load_task_examples
from verirl.verifiers.base import TaskExample

VALID_ALGORITHMS: tuple[str, ...] = ("sft", "dpo", "grpo")
VALID_REFERENCE_MODES: tuple[str, ...] = ("dual_adapter", "merge_and_reinit", "frozen_copy")
DEFAULT_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
MIB = 1024 * 1024


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "`verirl train` requires optional training dependencies (torch). "
            "Install them with `uv sync --extra train` or `pip install verirl[train]`."
        ) from exc
    return torch


def _require_hf_and_peft() -> tuple[Any, Any]:
    try:
        import peft
        import transformers
    except ImportError as exc:
        raise ImportError(
            "Hugging Face model training requires `transformers` and `peft`. "
            "Install them with `uv sync --extra train` or `pip install verirl[train]`."
        ) from exc
    return transformers, peft


class _TinyByteTokenizer:
    """Lossless byte-level tokenizer for CPU-only ``model.name_or_path: tiny`` runs."""

    def __init__(self) -> None:
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.vocab_size = 260
        self.padding_side = "left"

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        raw = [b + 4 for b in text.encode("utf-8")]
        if add_special_tokens:
            return [self.bos_token_id, *raw]
        return raw

    def __call__(self, text: str, *, add_special_tokens: bool = True) -> dict[str, list[int]]:
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        raw_bytes = bytearray()
        for tid in token_ids:
            t = int(tid)
            if skip_special_tokens and t < 4:
                continue
            if 4 <= t < 260:
                raw_bytes.append(t - 4)
        return raw_bytes.decode("utf-8", errors="replace")

    def batch_decode(
        self,
        sequences: Sequence[Sequence[int]],
        *,
        skip_special_tokens: bool = True,
    ) -> list[str]:
        return [self.decode(seq, skip_special_tokens=skip_special_tokens) for seq in sequences]


def _build_tiny_causal_lm(tiny_cfg: Mapping[str, Any]) -> tuple[Any, _TinyByteTokenizer]:
    torch = _require_torch()
    import torch.nn as nn
    import torch.nn.functional as F

    from verirl.rollout.logprobs import compute_position_ids

    tokenizer = _TinyByteTokenizer()
    vocab_size = max(tokenizer.vocab_size, int(tiny_cfg.get("vocab_size", tokenizer.vocab_size)))
    hidden_size = int(tiny_cfg.get("hidden_size", 32))
    num_heads = int(tiny_cfg.get("num_heads", 4))
    num_layers = int(tiny_cfg.get("num_layers", 2))
    max_seq_len = int(tiny_cfg.get("max_seq_len", 1024))

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_size = hidden_size
            self.num_heads = num_heads
            self.head_dim = hidden_size // num_heads
            self.ln1 = nn.LayerNorm(hidden_size)
            self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.ln2 = nn.LayerNorm(hidden_size)
            self.up_proj = nn.Linear(hidden_size, hidden_size * 2)
            self.down_proj = nn.Linear(hidden_size * 2, hidden_size)

        def forward(
            self,
            hidden: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            bsz, slen, _ = hidden.shape
            x = self.ln1(hidden)
            q = self.q_proj(x).view(bsz, slen, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(bsz, slen, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(bsz, slen, self.num_heads, self.head_dim).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            causal = torch.tril(torch.ones((slen, slen), dtype=torch.bool, device=hidden.device))
            if attention_mask is not None:
                key_valid = attention_mask.bool()[:, None, None, :]
                eye = torch.eye(slen, dtype=torch.bool, device=hidden.device)[None, None, :, :]
                allowed = (causal[None, None, :, :] & key_valid) | eye
            else:
                allowed = causal[None, None, :, :]
            scores = scores.masked_fill(~allowed, -1e9)
            attn = torch.matmul(F.softmax(scores, dim=-1), v)
            attn = attn.transpose(1, 2).contiguous().view(bsz, slen, self.hidden_size)
            hidden = hidden + self.o_proj(attn)
            return hidden + self.down_proj(F.gelu(self.up_proj(self.ln2(hidden))))

    class _Cfg(dict[str, Any]):
        def __getattr__(self, key: str) -> Any:
            try:
                return self[key]
            except KeyError as exc:
                raise AttributeError(key) from exc

        def __setattr__(self, key: str, value: Any) -> None:
            self[key] = value

        def to_dict(self) -> dict[str, Any]:
            return dict(self)

    class _RunnerTinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = _Cfg(
                vocab_size=vocab_size,
                hidden_size=hidden_size,
                num_heads=num_heads,
                num_layers=num_layers,
                max_position_embeddings=max_seq_len,
                model_type="tiny_causal_lm",
                tie_word_embeddings=False,
                use_cache=False,
            )
            self.tok_emb = nn.Embedding(vocab_size, hidden_size)
            self.pos_emb = nn.Embedding(max_seq_len, hidden_size)
            self.blocks = nn.ModuleList([_Block() for _ in range(num_layers)])
            self.ln_f = nn.LayerNorm(hidden_size)
            self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            **kwargs: Any,
        ) -> SimpleNamespace:
            del kwargs
            bsz, slen = input_ids.shape
            if position_ids is None:
                if attention_mask is not None:
                    position_ids = compute_position_ids(attention_mask)
                else:
                    position_ids = (
                        torch.arange(slen, device=input_ids.device)
                        .unsqueeze(0)
                        .expand(bsz, slen)
                    )
            pos = position_ids.clamp(min=0, max=max_seq_len - 1)
            hidden = self.tok_emb(input_ids) + self.pos_emb(pos)
            for block in self.blocks:
                hidden = block(hidden, attention_mask=attention_mask)
            return SimpleNamespace(logits=self.lm_head(self.ln_f(hidden)))

    return _RunnerTinyLM(), tokenizer


def _resolve_device(device_spec: str) -> Any:
    torch = _require_torch()
    spec = str(device_spec).strip().lower()
    if spec == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def _resolve_dtype(dtype_spec: str, device: Any) -> Any:
    torch = _require_torch()
    spec = str(dtype_spec).strip().lower()
    if spec in ("bf16", "bfloat16"):
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    if spec in ("fp16", "float16"):
        return torch.float16 if device.type == "cuda" else torch.float32
    if spec in ("fp32", "float32"):
        return torch.float32
    raise ValueError(f"Unsupported model.dtype {dtype_spec!r}; use bfloat16, float16, or float32.")


def _load_examples_and_sft_records(
    data_cfg: Mapping[str, Any],
    *,
    algorithm: str,
    default_seed: int,
) -> tuple[list[TaskExample], list[dict[str, str]]]:
    source = str(data_cfg.get("source", "tool_use_generated")).strip().lower()
    max_examples = data_cfg.get("max_examples")

    if source == "tool_use_generated":
        split = str(data_cfg.get("split", "train"))
        num_groups = int(data_cfg.get("num_groups", 20))
        seed = int(data_cfg.get("seed", default_seed))
        include_cf = bool(data_cfg.get("include_counterfactuals", True))
        schemas = OOD_TOOL_SCHEMAS if split == "ood_test" else IN_DOMAIN_TOOL_SCHEMAS
        examples = generate_tool_use_dataset(
            split=split,
            num_groups=num_groups,
            seed=seed,
            schemas=schemas,
            include_counterfactuals=include_cf,
            verify=True,
        )
        if max_examples is not None:
            examples = examples[: int(max_examples)]
        sft_records = [
            {
                "prompt": format_tool_use_prompt(ex),
                "completion": str(ex.metadata["gold_completion"]),
            }
            for ex in examples
        ]
        return examples, sft_records

    if source == "jsonl":
        raw_path = data_cfg.get("path")
        if not raw_path:
            raise ValueError("data.path is required when data.source == 'jsonl'.")
        file_path = Path(str(raw_path))
        if algorithm == "sft":
            sft_records = []
            with file_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    row = json.loads(stripped)
                    if "prompt" in row and "completion" in row:
                        sft_records.append(
                            {"prompt": str(row["prompt"]), "completion": str(row["completion"])}
                        )
                    elif "expected_action" in row:
                        ex = TaskExample.from_dict(row)
                        sft_records.append(
                            {
                                "prompt": format_tool_use_prompt(ex),
                                "completion": str(ex.metadata["gold_completion"]),
                            }
                        )
                    else:
                        raise ValueError(
                            "SFT JSONL rows must contain ('prompt', 'completion') "
                            "or TaskExample fields."
                        )
            if max_examples is not None:
                sft_records = sft_records[: int(max_examples)]
            return [], sft_records

        examples = load_task_examples(file_path)
        if max_examples is not None:
            examples = examples[: int(max_examples)]
        return examples, []

    raise ValueError(
        f"Unsupported data.source {source!r}; expected 'tool_use_generated' or 'jsonl'."
    )


def _load_model_and_reference(
    model_cfg: Mapping[str, Any],
    *,
    algorithm: str,
    device: Any,
    seed: int,
) -> tuple[Any, Any, Any | None]:
    """Load policy model, tokenizer, and explicit post-SFT reference policy for RL."""
    torch = _require_torch()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    from verirl.algorithms.reference import (
        FrozenModelReferenceManager,
        merge_sft_lora_and_init_rl_lora,
        setup_dual_adapter_policy,
    )

    name_or_path = str(model_cfg.get("name_or_path", "Qwen/Qwen2.5-1.5B-Instruct"))
    sft_adapter_path = model_cfg.get("sft_adapter_path")
    reference_mode = str(model_cfg.get("reference_mode", "dual_adapter")).strip().lower()
    if reference_mode not in VALID_REFERENCE_MODES:
        raise ValueError(
            f"Unknown model.reference_mode {reference_mode!r}; "
            f"expected one of {VALID_REFERENCE_MODES}."
        )

    lora_cfg_dict = dict(model_cfg.get("lora") or {})
    lora_enabled = bool(lora_cfg_dict.get("enabled", name_or_path != "tiny"))

    if name_or_path == "tiny":
        tiny_cfg = dict(model_cfg.get("tiny") or {})
        model, tokenizer = _build_tiny_causal_lm(tiny_cfg)
        if sft_adapter_path:
            ckpt = Path(str(sft_adapter_path))
            weights_file = ckpt / "model.pt" if ckpt.is_dir() else ckpt
            state = torch.load(weights_file, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
        model.to(device)

        if algorithm == "sft":
            return model, tokenizer, None

        ref_policy = FrozenModelReferenceManager.from_sft_model(model)
        return model, tokenizer, ref_policy

    transformers, peft = _require_hf_and_peft()
    dtype = _resolve_dtype(str(model_cfg.get("dtype", "bfloat16")), device)
    use_gc = bool(model_cfg.get("gradient_checkpointing", True))

    tokenizer = transformers.AutoTokenizer.from_pretrained(name_or_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    base_model = transformers.AutoModelForCausalLM.from_pretrained(
        name_or_path,
        torch_dtype=dtype,
    ).to(device)
    base_model.config.use_cache = False
    if use_gc:
        base_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        base_model.enable_input_require_grads()

    def _make_lora_config() -> Any:
        return peft.LoraConfig(
            r=int(lora_cfg_dict.get("r", 16)),
            lora_alpha=int(lora_cfg_dict.get("alpha", 32)),
            lora_dropout=float(lora_cfg_dict.get("dropout", 0.0)),
            target_modules=list(lora_cfg_dict.get("target_modules", DEFAULT_LORA_TARGETS)),
            bias="none",
            task_type="CAUSAL_LM",
        )

    if algorithm == "sft":
        if sft_adapter_path:
            model = peft.PeftModel.from_pretrained(
                base_model, str(sft_adapter_path), is_trainable=True
            )
        elif lora_enabled:
            model = peft.get_peft_model(base_model, _make_lora_config())
        else:
            model = base_model
        return model, tokenizer, None

    # RL algorithms (dpo / grpo): construct explicit post-SFT reference policy
    if sft_adapter_path:
        sft_peft = peft.PeftModel.from_pretrained(
            base_model, str(sft_adapter_path), is_trainable=True
        )
        if reference_mode == "dual_adapter":
            ref_mgr = setup_dual_adapter_policy(
                sft_peft,
                ref_adapter_name="ref",
                policy_adapter_name="policy",
                delete_source_adapter=True,
            )
            return ref_mgr.model, tokenizer, ref_mgr
        if reference_mode == "merge_and_reinit":
            rl_model, ref_mgr = merge_sft_lora_and_init_rl_lora(
                sft_peft,
                _make_lora_config(),
                rl_adapter_name="policy",
                return_manager=True,
            )
            if use_gc and hasattr(rl_model, "enable_input_require_grads"):
                rl_model.enable_input_require_grads()
            return rl_model, tokenizer, ref_mgr
        ref_mgr = FrozenModelReferenceManager.from_sft_model(sft_peft)
        return sft_peft, tokenizer, ref_mgr

    if lora_enabled:
        peft_model = peft.get_peft_model(base_model, _make_lora_config())
        if reference_mode == "dual_adapter":
            ref_mgr = setup_dual_adapter_policy(
                peft_model,
                ref_adapter_name="ref",
                policy_adapter_name="policy",
                delete_source_adapter=True,
            )
            return ref_mgr.model, tokenizer, ref_mgr
        if reference_mode == "merge_and_reinit":
            rl_model, ref_mgr = merge_sft_lora_and_init_rl_lora(
                peft_model,
                _make_lora_config(),
                rl_adapter_name="policy",
                return_manager=True,
            )
            if use_gc and hasattr(rl_model, "enable_input_require_grads"):
                rl_model.enable_input_require_grads()
            return rl_model, tokenizer, ref_mgr
        ref_mgr = FrozenModelReferenceManager.from_sft_model(peft_model)
        return peft_model, tokenizer, ref_mgr

    ref_mgr = FrozenModelReferenceManager.from_sft_model(base_model)
    return base_model, tokenizer, ref_mgr


def load_training_config(config_path: str | Path) -> dict[str, Any]:
    """Load and validate a YAML training configuration file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Training config not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Training config must be a YAML mapping, got {type(raw).__name__}.")
    cfg = dict(raw)
    algorithm = str(cfg.get("algorithm", "")).strip().lower()
    if algorithm not in VALID_ALGORITHMS:
        raise ValueError(
            f"Invalid or missing 'algorithm': {cfg.get('algorithm')!r}; "
            f"expected one of {VALID_ALGORITHMS}."
        )
    cfg["algorithm"] = algorithm
    return cfg


def run_training_from_config(config_path: str | Path) -> dict[str, Any]:
    """Execute an SFT, Online DPO, or GRPO run specified by a YAML config file."""
    cfg = load_training_config(config_path)
    torch = _require_torch()

    from verirl.algorithms.dpo import DPOConfig, train_online_dpo
    from verirl.algorithms.grpo import GRPOConfig, train_grpo
    from verirl.algorithms.sft import SFTConfig, train_sft

    algorithm = cfg["algorithm"]
    seed = int(cfg.get("seed", 42))
    output_dir = str(cfg.get("output_dir", f"runs/{algorithm}_run"))
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    device = _resolve_device(str(cfg.get("device", "auto")))
    model_cfg = dict(cfg.get("model") or {})
    data_cfg = dict(cfg.get("data") or {})
    verifier_cfg = dict(cfg.get("verifier") or {})
    train_cfg = dict(cfg.get("training") or {})

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    examples, sft_records = _load_examples_and_sft_records(
        data_cfg,
        algorithm=algorithm,
        default_seed=seed,
    )
    policy_model, tokenizer, ref_policy = _load_model_and_reference(
        model_cfg,
        algorithm=algorithm,
        device=device,
        seed=seed,
    )

    train_cfg.setdefault("seed", seed)
    train_cfg.setdefault("output_dir", output_dir)
    if device.type != "cuda":
        train_cfg["bf16"] = False

    summary: dict[str, Any] = {
        "algorithm": algorithm,
        "config_path": str(config_path),
        "output_dir": output_dir,
        "device": str(device),
        "model_name_or_path": str(model_cfg.get("name_or_path", "Qwen/Qwen2.5-1.5B-Instruct")),
        "seed": seed,
    }

    if algorithm == "sft":
        sft_config = SFTConfig(**train_cfg)
        result = train_sft(
            policy_model,
            sft_records,
            sft_config,
            tokenizer=tokenizer,
            device=device,
        )
        summary.update(
            {
                "total_steps": result.total_steps,
                "total_valid_tokens": result.total_valid_tokens,
                "final_loss": result.final_loss,
                "final_token_accuracy": result.final_token_accuracy,
                "history": result.history,
            }
        )
    else:
        task_name = str(verifier_cfg.get("task", "tool_use"))
        recipe = str(verifier_cfg.get("recipe", "R2"))
        strict_verifier = bool(verifier_cfg.get("strict_verifier", False))
        attach_eval = bool(verifier_cfg.get("attach_evaluator", True))

        verifier_kwargs: dict[str, Any] = {
            "recipe": recipe,
            "strict_verifier": strict_verifier,
        }
        for opt_key in ("format_weight", "false_call_penalty", "over_clarify_reward"):
            if opt_key in verifier_cfg and verifier_cfg[opt_key] is not None:
                verifier_kwargs[opt_key] = float(verifier_cfg[opt_key])

        verifier = get_verifier(task_name, **verifier_kwargs)
        evaluator = get_evaluator(task_name) if attach_eval else None
        prompt_fmt = format_tool_use_prompt if task_name == "tool_use" else None
        summary["verifier"] = {
            "task": task_name,
            "recipe": getattr(verifier, "recipe", recipe),
            "strict_verifier": getattr(verifier, "strict_verifier", strict_verifier),
            "format_weight": getattr(verifier, "format_weight", None),
            "false_call_penalty": getattr(verifier, "false_call_penalty", None),
            "over_clarify_reward": getattr(verifier, "over_clarify_reward", None),
        }

        if algorithm == "dpo":
            dpo_config = DPOConfig(**train_cfg)
            dpo_sampler = None
            if not (hasattr(policy_model, "generate") and callable(policy_model.generate)):
                from verirl.rollout.sampler import (
                    RolloutSamplerConfig,
                    _decode_completion,
                    _generate_batched_completions,
                    _tokenize_prompt,
                )

                def _tiny_dpo_sampler(
                    mdl: Any,
                    prompts_list: Sequence[str],
                    n_gens: int,
                ) -> list[list[str]]:
                    p_tuples = [_tokenize_prompt(p, tokenizer) for p in prompts_list]
                    expanded: list[tuple[int, ...]] = []
                    for pt in p_tuples:
                        expanded.extend([pt] * n_gens)
                    scfg = RolloutSamplerConfig(
                        num_generations=n_gens,
                        generation_batch_size=max(1, n_gens),
                        max_new_tokens=dpo_config.max_new_tokens,
                        temperature=dpo_config.temperature,
                        top_p=dpo_config.top_p,
                        do_sample=dpo_config.temperature > 0.0,
                        bf16=False,
                        empty_cache=False,
                    )
                    flat_ids = _generate_batched_completions(
                        mdl,
                        expanded,
                        scfg,
                        pad_token_id=int(tokenizer.pad_token_id),
                        eos_token_id=getattr(tokenizer, "eos_token_id", None),
                        device=device,
                    )
                    out_groups: list[list[str]] = []
                    for idx in range(len(prompts_list)):
                        chunk = flat_ids[idx * n_gens : (idx + 1) * n_gens]
                        out_groups.append([_decode_completion(c, tokenizer) for c in chunk])
                    return out_groups

                dpo_sampler = _tiny_dpo_sampler

            result = train_online_dpo(
                policy_model,
                ref_policy,
                examples,
                verifier,
                dpo_config,
                tokenizer=tokenizer,
                prompt_formatter=prompt_fmt,
                sampler=dpo_sampler,
                device=device,
            )
            summary.update(
                {
                    "total_steps": result.total_steps,
                    "total_pairs_used": result.total_pairs_used,
                    "final_loss": result.final_loss,
                    "final_reward_margin": result.final_reward_margin,
                    "final_reward_accuracy": result.final_reward_accuracy,
                    "history": result.history,
                }
            )
        else:
            grpo_config = GRPOConfig(**train_cfg)
            result = train_grpo(
                policy_model,
                ref_policy,
                examples,
                verifier,
                grpo_config,
                tokenizer=tokenizer,
                evaluator=evaluator,
                prompt_formatter=prompt_fmt,
                device=device,
            )
            summary.update(
                {
                    "total_steps": result.total_steps,
                    "total_rollouts": result.total_rollouts,
                    "gen_tokens": result.total_generated_tokens,
                    "rollouts_path": result.rollouts_path,
                    "correctness_aware": grpo_config.correctness_aware,
                    "aux_gate_all_wrong": grpo_config.aux_gate_all_wrong,
                    "aux_gate_partial": grpo_config.aux_gate_partial,
                    "aux_gate_all_correct": grpo_config.aux_gate_all_correct,
                    "aux_advantage_weight": grpo_config.aux_advantage_weight,
                    "std_norm": grpo_config.std_norm,
                    "length_norm": grpo_config.length_norm,
                    "zero_var_filter": grpo_config.zero_var_filter,
                    "do_sample": grpo_config.do_sample,
                    "temperature": grpo_config.temperature,
                    "top_p": grpo_config.top_p,
                    "top_k": grpo_config.top_k,
                    "repetition_penalty": grpo_config.repetition_penalty,
                    "final_mean_total_reward": result.final_mean_total_reward,
                    "final_mean_task_reward": result.final_mean_task_reward,
                    "final_kl_mean": result.final_kl_mean,
                    "final_clip_frac": result.final_clip_frac,
                    "history": [m.to_dict() for m in result.history],
                }
            )

    elapsed = time.perf_counter() - t0
    summary["elapsed_sec"] = round(elapsed, 4)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
        summary["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / MIB, 1)
        summary["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / MIB, 1)

    summary_path = out_path / "train_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    summary["summary_path"] = str(summary_path)
    return summary
