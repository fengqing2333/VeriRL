"""Resumable single-GPU runner for VeriRL v2.1.0 rigor & causal attribution experiments.

Sets ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` BEFORE importing PyTorch so cuBLAS deterministic
workspaces take effect before CUDA context initialization.

Never mutates ``runs/v2/``; reads frozen v2 tasks read-only from ``runs/v2/data_frozen/``
and writes all v2.1 outputs exclusively under ``runs/v2_1/``.

Suites:
  - ``determinism`` (v2.1.1): Default vs Deterministic Research Mode A/A & E/E repeats
    (seeds 17, 29) and E/F gating re-verification (seeds 17, 29, 53) with full step-by-step
    trajectory auditing and first-divergence localization.
  - ``causal`` (v2.1.2): Fully decoupled seeds (data_seed, sft_seed, lora_init_seed,
    sft_shuffle_seed, prompt_set_seed, order_seed, rollout_seed, optimizer_seed,
    bootstrap_seed) across:
      * Exp 1: SFT initialization effect (sft_seed in {17, 29, 53})
      * Exp 2: Rollout stochasticity effect (rollout_seed in {101, 202, 303})
      * Exp 3a: Input order effect (identical 24 prompts, order_seed in {0, 1, 2})
      * Exp 3b: Input prompt-set effect (different 24-prompt draws, prompt_set_seed in {42,100,200})
      * Exp 4: 3 SFT x 3 Rollout x 2 Arms (A, D) = 18-run factorial cross matrix
"""

from __future__ import annotations

import os
import sys

# CRITICAL: Configure CUBLAS_WORKSPACE_CONFIG BEFORE importing torch / CUDA!
# When running ``--mode-filter default``, keep the default CUDA environment unperturbed;
# for deterministic / causal modes, set CUBLAS_WORKSPACE_CONFIG=:4096:8 before torch import.
_IS_DEFAULT_MODE_ONLY = (
    "--mode-filter" in sys.argv
    and (sys.argv.index("--mode-filter") + 1 < len(sys.argv))
    and sys.argv[sys.argv.index("--mode-filter") + 1] == "default"
)
if _IS_DEFAULT_MODE_ONLY:
    os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
else:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import random  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import peft  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from peft import LoraConfig, PeftModel, get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from verirl import __version__  # noqa: E402
from verirl.algorithms.advantages import AdvantageConfig, compute_group_advantages  # noqa: E402
from verirl.algorithms.grpo import GRPOConfig, train_grpo  # noqa: E402
from verirl.algorithms.reference import setup_dual_adapter_policy  # noqa: E402
from verirl.algorithms.sft import SFTConfig, train_sft  # noqa: E402
from verirl.data.tool_use_gen import format_tool_use_prompt  # noqa: E402
from verirl.data.tool_use_v2 import compute_split_digest  # noqa: E402
from verirl.diagnostics import analyze_rollouts, write_report  # noqa: E402
from verirl.rollout.determinism import (  # noqa: E402
    DeterminismConfig,
    StepTrajectoryRecorder,
    apply_determinism_mode,
    compare_trajectories,
    parameter_l2_linf_diff,
    recommended_hf_attn_implementation,
    seed_all_rngs,
)
from verirl.run_fingerprint import (  # noqa: E402
    build_complete_grpo_fingerprint_payload,
    compute_checkpoint_digest,
    compute_full_config_fingerprint,
    verify_completed_run_artifacts,
)
from verirl.schema import dump_rollouts, load_rollouts  # noqa: E402
from verirl.verifiers.base import TaskExample, load_task_examples  # noqa: E402
from verirl.verifiers.evaluation import (  # noqa: E402
    PredictionRecord,
    evaluate_predictions,
    load_predictions,
    write_eval_report,
)
from verirl.verifiers.tool_use import ToolUseHeldoutEvaluator, ToolUseVerifier  # noqa: E402

MIB = 1024 * 1024
ALGO_IMPL_VERSION = "verirl_grpo_v2.1.0"
DEFAULT_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

ARM_SPECS: dict[str, dict[str, Any]] = {
    "A": {
        "label": "Arm A (R2 loose, Std GRPO)",
        "recipe": "R2",
        "strict_verifier": False,
        "format_weight": 0.2,
        "false_call_penalty": -1.0,
        "over_clarify_reward": 0.0,
        "correctness_aware": False,
        "aux_gate_all_wrong": 0.0,
        "aux_gate_partial": 1.0,
        "aux_gate_all_correct": 1.0,
        "aux_advantage_weight": 1.0,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "repetition_penalty": 1.0,
    },
    "D": {
        "label": "Arm D (R1 strict, Std GRPO)",
        "recipe": "R1",
        "strict_verifier": True,
        "format_weight": 0.2,
        "false_call_penalty": -1.0,
        "over_clarify_reward": 0.0,
        "correctness_aware": False,
        "aux_gate_all_wrong": 0.0,
        "aux_gate_partial": 1.0,
        "aux_gate_all_correct": 1.0,
        "aux_advantage_weight": 1.0,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "repetition_penalty": 1.0,
    },
    "E": {
        "label": "Arm E (R1 strict, Decoupled gate=1)",
        "recipe": "R1",
        "strict_verifier": True,
        "format_weight": 0.2,
        "false_call_penalty": -1.0,
        "over_clarify_reward": 0.0,
        "correctness_aware": True,
        "aux_gate_all_wrong": 1.0,
        "aux_gate_partial": 1.0,
        "aux_gate_all_correct": 1.0,
        "aux_advantage_weight": 1.0,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "repetition_penalty": 1.0,
    },
    "F": {
        "label": "Arm F (R1 strict, Decoupled gate=0)",
        "recipe": "R1",
        "strict_verifier": True,
        "format_weight": 0.2,
        "false_call_penalty": -1.0,
        "over_clarify_reward": 0.0,
        "correctness_aware": True,
        "aux_gate_all_wrong": 0.0,
        "aux_gate_partial": 1.0,
        "aux_gate_all_correct": 1.0,
        "aux_advantage_weight": 1.0,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "repetition_penalty": 1.0,
    },
}


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _reset_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _dump_predictions(preds: Sequence[PredictionRecord], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for p in preds:
            row = {
                "prompt_id": p.prompt_id,
                "completion": p.completion,
                "step": p.step,
                "completion_id": p.completion_id,
                "completion_tokens": p.completion_tokens,
                "metadata": p.metadata,
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def _prompt_fingerprint(ex: TaskExample) -> str:
    payload = json.dumps(
        {
            "prompt_id": ex.prompt_id,
            "group_id": ex.group_id,
            "prompt": ex.prompt,
            "expected_action": ex.expected_action,
            "tools": ex.tools,
            "expected_call": ex.expected_call,
            "missing_args": ex.missing_args,
            "distractors": ex.distractors,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _git_metadata() -> dict[str, Any]:
    commit = "unknown"
    dirty = True
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(status)
    except Exception:
        pass
    return {"git_commit": commit, "git_dirty": dirty}


def _hf_model_revision(model_name: str) -> str:
    try:
        from huggingface_hub import try_to_load_from_cache

        cfg_file = try_to_load_from_cache(model_name, "config.json")
        if isinstance(cfg_file, str):
            p = Path(cfg_file)
            if p.parent.parent.name == "snapshots":
                return p.parent.name
    except Exception:
        pass
    return "unknown"


def _env_metadata(model_name: str, device: torch.device) -> dict[str, Any]:
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    vram_mib = (
        round(torch.cuda.get_device_properties(device).total_memory / MIB, 1)
        if device.type == "cuda"
        else 0.0
    )
    return {
        "verirl_version": __version__,
        "algorithm_impl_version": ALGO_IMPL_VERSION,
        "python": platform.python_version(),
        "os": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "gpu_name": gpu_name,
        "gpu_vram_mib": vram_mib,
        "model_name": model_name,
        "model_revision": _hf_model_revision(model_name),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        **_git_metadata(),
    }


def verify_frozen_data_readonly(data_dir: Path) -> dict[str, Any]:
    """Read and verify the frozen v2 dataset strictly read-only (never modifies data_dir)."""
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing frozen dataset manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("audit_passed") is not True or manifest.get("protocol_version") != "v2.0":
        raise RuntimeError(f"Invalid frozen dataset manifest in {data_dir}.")
    split_digests = manifest.get("split_digests", {})
    stress_digests = manifest.get("position_swap_stress_digests", {})
    required_splits = {"train", "dev", "id_test", "ood_test"}
    required_stress = {"dev", "id_test", "ood_test"}
    if not required_splits.issubset(set(split_digests.keys())):
        raise RuntimeError(
            f"Incomplete split_digests in {manifest_path}: {sorted(split_digests.keys())}"
        )
    if not required_stress.issubset(set(stress_digests.keys())):
        raise RuntimeError(
            f"Incomplete position_swap_stress_digests in {manifest_path}: "
            f"{sorted(stress_digests.keys())}"
        )
    for split_name, expected in split_digests.items():
        p = data_dir / f"{split_name}.jsonl"
        if not p.exists() or compute_split_digest(load_task_examples(p)) != expected:
            raise RuntimeError(f"Frozen split digest mismatch for {p}.")
    for split_name, expected in stress_digests.items():
        p = data_dir / f"{split_name}_pos_swap.jsonl"
        if not p.exists() or compute_split_digest(load_task_examples(p)) != expected:
            raise RuntimeError(f"Frozen stress-split digest mismatch for {p}.")
    return manifest


def build_decoupled_prompt_schedule(
    train_examples: Sequence[TaskExample],
    *,
    num_steps: int = 12,
    prompts_per_step: int = 2,
    prompt_set_seed: int = 42,
    order_seed: int = 0,
    legacy_v2_schedule_seed: int | None = None,
) -> tuple[list[TaskExample], dict[str, Any]]:
    """Build a balanced prompt schedule with strictly orthogonal set selection and ordering.

    - When ``legacy_v2_schedule_seed`` is provided, reproduces the exact V2.0
      ``build_v2_prompt_schedule`` selection and order (for v2.1.1 determinism audits).
    - When ``legacy_v2_schedule_seed`` is None:
      1. ``prompt_set_seed`` ONLY selects the 24 stratified prompts (10 call / 9 clarify /
         5 refuse, balanced EN/ZH and target_tool_position 0/1) and sorts each action bucket
         canonically by ``prompt_id`` so ``prompt_set_seed`` NEVER influences slot ordering.
      2. ``order_seed`` ALONE controls the pairing and step-slot permutation of that fixed
         24-prompt set.
    """
    total_needed = num_steps * prompts_per_step
    base_seed = (
        int(legacy_v2_schedule_seed)
        if legacy_v2_schedule_seed is not None
        else int(prompt_set_seed)
    )
    rng = random.Random(base_seed * 997 + 13)

    by_action: dict[str, list[TaskExample]] = {"call": [], "clarify": [], "refuse": []}
    for ex in train_examples:
        if ex.expected_action in by_action:
            by_action[ex.expected_action].append(ex)

    n_call = round(total_needed * 0.4)
    n_refuse = round(total_needed * 0.2)
    n_clarify = total_needed - n_call - n_refuse
    targets = {"call": n_call, "clarify": n_clarify, "refuse": n_refuse}

    selected_by_action: dict[str, list[TaskExample]] = {}
    for action, k in targets.items():
        pool = list(by_action[action])
        buckets: dict[tuple[str, int], list[TaskExample]] = {}
        for ex in pool:
            key = (
                str(ex.metadata.get("language", "en")),
                int(ex.metadata.get("target_tool_position", 0)),
            )
            buckets.setdefault(key, []).append(ex)
        for b_list in buckets.values():
            rng.shuffle(b_list)
        b_keys = sorted(buckets.keys())
        rng.shuffle(b_keys)

        chosen: list[TaskExample] = []
        ptr = 0
        while len(chosen) < k:
            bk = b_keys[ptr % len(b_keys)]
            if buckets[bk]:
                chosen.append(buckets[bk].pop())
            ptr += 1
            if ptr > k * 10 and len(chosen) < k:
                break
        if legacy_v2_schedule_seed is not None:
            rng.shuffle(chosen)
        else:
            chosen.sort(key=lambda e: e.prompt_id)
        selected_by_action[action] = chosen

    if legacy_v2_schedule_seed is not None:
        non_call = selected_by_action["clarify"] + selected_by_action["refuse"]
        rng.shuffle(non_call)
        calls = list(selected_by_action["call"])
        rng.shuffle(calls)

        step_pairs: list[list[TaskExample]] = []
        while calls and non_call:
            pair = [calls.pop(), non_call.pop()]
            rng.shuffle(pair)
            step_pairs.append(pair)
        rem = calls + non_call
        rng.shuffle(rem)
        for idx in range(0, len(rem), prompts_per_step):
            step_pairs.append(rem[idx : idx + prompts_per_step])

        rng.shuffle(step_pairs)
        schedule = [ex for pair in step_pairs for ex in pair][:total_needed]
    else:
        # Strictly orthogonal ordering controlled SOLELY by order_seed!
        ord_rng = random.Random(int(order_seed) * 10007 + 7919)
        calls = sorted(selected_by_action["call"], key=lambda e: e.prompt_id)
        non_call = sorted(
            selected_by_action["clarify"] + selected_by_action["refuse"],
            key=lambda e: e.prompt_id,
        )
        ord_rng.shuffle(calls)
        ord_rng.shuffle(non_call)
        step_pairs = []
        while calls and non_call:
            pair = [calls.pop(), non_call.pop()]
            ord_rng.shuffle(pair)
            step_pairs.append(pair)
        rem = calls + non_call
        ord_rng.shuffle(rem)
        for idx in range(0, len(rem), prompts_per_step):
            step_pairs.append(rem[idx : idx + prompts_per_step])
        ord_rng.shuffle(step_pairs)
        schedule = [ex for pair in step_pairs for ex in pair][:total_needed]

    prompt_set_digest = hashlib.sha256(
        ",".join(sorted(e.prompt_id for e in schedule)).encode("utf-8")
    ).hexdigest()[:16]
    order_digest = hashlib.sha256(
        ",".join(e.prompt_id for e in schedule).encode("utf-8")
    ).hexdigest()[:16]

    meta = {
        "legacy_v2_schedule_seed": legacy_v2_schedule_seed,
        "prompt_set_seed": int(prompt_set_seed),
        "order_seed": int(order_seed),
        "num_steps": num_steps,
        "prompts_per_step": prompts_per_step,
        "total_prompts": len(schedule),
        "prompt_set_digest": prompt_set_digest,
        "order_digest": order_digest,
        "action_counts": dict(sorted(Counter(e.expected_action for e in schedule).items())),
        "language_counts": dict(
            sorted(Counter(str(e.metadata.get("language", "")) for e in schedule).items())
        ),
        "target_position_counts": dict(
            sorted(
                Counter(str(e.metadata.get("target_tool_position", "")) for e in schedule).items()
            )
        ),
        "prompt_ids": [e.prompt_id for e in schedule],
    }
    return schedule, meta


def _make_lora_config(r: int = 16, alpha: int = 32) -> LoraConfig:
    return LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=0.0,
        target_modules=list(DEFAULT_LORA_TARGETS),
        bias="none",
        task_type="CAUSAL_LM",
    )


def _load_base_model(
    model_name: str,
    device: torch.device,
    *,
    det_cfg: DeterminismConfig,
) -> Any:
    dtype = (
        torch.bfloat16
        if (device.type == "cuda" and det_cfg.precision == "bf16")
        else torch.float32
    )
    kwargs: dict[str, Any] = {"dtype": dtype}
    attn_impl = recommended_hf_attn_implementation(det_cfg)
    if attn_impl is not None:
        kwargs["attn_implementation"] = attn_impl
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return model


def _load_dual_adapter_from_sft(
    model_name: str,
    sft_ckpt_dir: Path,
    device: torch.device,
    *,
    det_cfg: DeterminismConfig,
) -> tuple[Any, Any]:
    base = _load_base_model(model_name, device, det_cfg=det_cfg)
    sft_peft = PeftModel.from_pretrained(base, str(sft_ckpt_dir), is_trainable=True)
    dual_mgr = setup_dual_adapter_policy(
        sft_peft,
        ref_adapter_name="ref",
        policy_adapter_name="policy",
        delete_source_adapter=True,
    )
    return dual_mgr.model, dual_mgr


def _greedy_generate_predictions(
    model: Any,
    tokenizer: Any,
    examples: Sequence[TaskExample],
    *,
    split_digest: str,
    batch_size: int = 8,
    max_new_tokens: int = 128,
    max_prompt_tokens: int = 512,
    device: torch.device,
    use_bf16: bool = True,
) -> tuple[list[PredictionRecord], int]:
    was_training = model.training
    was_gc = bool(getattr(model, "is_gradient_checkpointing", False))
    prev_cache = getattr(model.config, "use_cache", None) if hasattr(model, "config") else None
    orig_padding_side = getattr(tokenizer, "padding_side", "left")

    tokenizer.padding_side = "left"
    model.eval()
    if was_gc and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "config") and prev_cache is not None:
        model.config.use_cache = True

    predictions: list[PredictionRecord] = []
    total_gen_tokens = 0
    pad_id = int(tokenizer.pad_token_id)
    eos_id = tokenizer.eos_token_id
    autocast_bf16 = bool(use_bf16 and device.type == "cuda")

    try:
        with torch.no_grad():
            for start in range(0, len(examples), batch_size):
                chunk = examples[start : start + batch_size]
                prompts = [format_tool_use_prompt(ex) for ex in chunk]
                enc = tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_prompt_tokens,
                )
                input_ids = enc["input_ids"].to(device)
                attn_mask = enc["attention_mask"].to(device)
                prompt_width = input_ids.shape[1]

                gen_kwargs: dict[str, Any] = {
                    "input_ids": input_ids,
                    "attention_mask": attn_mask,
                    "max_new_tokens": max_new_tokens,
                    "do_sample": False,
                    "repetition_penalty": 1.0,
                    "pad_token_id": pad_id,
                    "eos_token_id": eos_id,
                    "use_cache": True,
                }
                if autocast_bf16:
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        gen_ids = model.generate(**gen_kwargs)
                else:
                    gen_ids = model.generate(**gen_kwargs)

                new_seqs = gen_ids[:, prompt_width:].detach().cpu().tolist()
                del gen_ids, input_ids, attn_mask

                for ex, raw_seq in zip(chunk, new_seqs, strict=True):
                    trimmed: list[int] = []
                    for tok in raw_seq:
                        t_int = int(tok)
                        if eos_id is not None and t_int == int(eos_id):
                            trimmed.append(t_int)
                            break
                        if pad_id != eos_id and t_int == pad_id:
                            break
                        trimmed.append(t_int)
                    tok_count = len(trimmed)
                    total_gen_tokens += tok_count
                    text = str(tokenizer.decode(trimmed, skip_special_tokens=True))
                    predictions.append(
                        PredictionRecord(
                            prompt_id=ex.prompt_id,
                            completion=text,
                            step=0,
                            completion_tokens=tok_count,
                            metadata={
                                "split_digest": split_digest,
                                "prompt": ex.prompt,
                                "expected_action": ex.expected_action,
                                "prompt_fingerprint": _prompt_fingerprint(ex),
                            },
                        )
                    )
    finally:
        tokenizer.padding_side = orig_padding_side
        if hasattr(model, "config") and prev_cache is not None:
            model.config.use_cache = prev_cache
        if was_gc and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        model.train(was_training)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return predictions, total_gen_tokens


def _evaluate_split(
    model: Any,
    tokenizer: Any,
    examples: Sequence[TaskExample],
    *,
    split_name: str,
    run_dir: Path,
    verifier: ToolUseVerifier,
    evaluator: ToolUseHeldoutEvaluator,
    device: torch.device,
    use_bf16: bool = True,
) -> dict[str, Any]:
    split_digest = compute_split_digest(examples)
    preds, gen_toks = _greedy_generate_predictions(
        model,
        tokenizer,
        examples,
        split_digest=split_digest,
        device=device,
        use_bf16=use_bf16,
    )
    preds_path = _dump_predictions(preds, run_dir / f"predictions_{split_name}.jsonl")
    summary, rollouts = evaluate_predictions(examples, preds, verifier, evaluator)
    write_eval_report(
        summary,
        md_path=run_dir / f"eval_{split_name}.md",
        json_path=run_dir / f"eval_{split_name}.json",
    )
    dump_rollouts(rollouts, run_dir / f"eval_{split_name}_rollouts.jsonl")
    action_counts = dict(sorted(Counter(r.action_type for r in rollouts).items()))
    call_attempts = sum(1 for r in rollouts if r.action_type == "call")
    return {
        "split_name": split_name,
        "split_digest": split_digest,
        "predictions_path": str(preds_path),
        "eval_gen_tokens": gen_toks,
        "summary": summary.to_dict(),
        "predicted_action_counts": action_counts,
        "call_attempt_rate": round(call_attempts / max(1, len(rollouts)), 4),
    }


def _compute_position_swap_consistency(
    orig_examples: Sequence[TaskExample],
    orig_preds: Sequence[PredictionRecord],
    swap_examples: Sequence[TaskExample],
    swap_preds: Sequence[PredictionRecord],
    evaluator: ToolUseHeldoutEvaluator,
) -> dict[str, Any]:
    orig_pred_map = {p.prompt_id: p.completion for p in orig_preds}
    swap_pred_map = {p.prompt_id: p.completion for p in swap_preds}
    orig_ex_map = {ex.prompt_id: ex for ex in orig_examples}

    n_pairs = orig_ok = swap_ok = both_ok = action_flips = outcome_flips = 0
    for sw_ex in swap_examples:
        src_id = str(sw_ex.metadata["position_swap_source_prompt_id"])
        orig_ex = orig_ex_map[src_id]
        ev_o = evaluator.evaluate(orig_ex, orig_pred_map[src_id])
        ev_s = evaluator.evaluate(sw_ex, swap_pred_map[sw_ex.prompt_id])
        n_pairs += 1
        if ev_o.success:
            orig_ok += 1
        if ev_s.success:
            swap_ok += 1
        if ev_o.success and ev_s.success:
            both_ok += 1
        if ev_o.predicted_action != ev_s.predicted_action:
            action_flips += 1
        if ev_o.success != ev_s.success or ev_o.predicted_action != ev_s.predicted_action:
            outcome_flips += 1

    return {
        "num_pairs": n_pairs,
        "orig_success_rate": round(orig_ok / max(1, n_pairs), 4),
        "swap_success_rate": round(swap_ok / max(1, n_pairs), 4),
        "both_success_rate": round(both_ok / max(1, n_pairs), 4),
        "action_flip_rate": round(action_flips / max(1, n_pairs), 4),
        "outcome_or_action_flip_rate": round(outcome_flips / max(1, n_pairs), 4),
    }


def _compute_rollout_telemetry(
    rollouts_path: Path,
    adv_cfg: AdvantageConfig,
) -> dict[str, Any]:
    records = load_rollouts(rollouts_path)
    by_step_group: dict[tuple[int, str], list[Any]] = {}
    for rec in records:
        by_step_group.setdefault((rec.step, rec.group_id), []).append(rec)

    call_groups_total = 0
    call_groups_with_hit = 0
    all_groups_pass_at_g = 0
    effective_contrast_groups = 0
    all_wrong_aux_groups = 0
    total_abs_adv = 0.0
    all_wrong_aux_abs_adv = 0.0
    call_attempts_all = sum(1 for r in records if r.action_type == "call")

    for (_step, _gid), g_recs in sorted(by_step_group.items()):
        totals = [r.total_reward for r in g_recs]
        tasks = [r.task_reward for r in g_recs]
        auxs = [r.aux_reward_total for r in g_recs]
        out = compute_group_advantages(totals, adv_cfg, task_rewards=tasks, aux_rewards=auxs)
        g_abs = float(out.advantages.abs().sum().item())
        total_abs_adv += g_abs
        if out.all_wrong_aux_var_groups > 0:
            all_wrong_aux_groups += 1
            all_wrong_aux_abs_adv += g_abs
        n_succ = sum(1 for t in tasks if t >= adv_cfg.task_success_threshold)
        if 0 < n_succ < len(tasks):
            effective_contrast_groups += 1
        if any(r.eval_success is True for r in g_recs):
            all_groups_pass_at_g += 1
        exp_action = str(g_recs[0].metadata.get("expected_action", ""))
        if exp_action == "call":
            call_groups_total += 1
            if any(r.eval_success is True for r in g_recs):
                call_groups_with_hit += 1

    total_groups = len(by_step_group)
    return {
        "total_groups": total_groups,
        "call_groups_total": call_groups_total,
        "call_groups_with_at_least_one_correct_call": call_groups_with_hit,
        "call_group_hit_rate": round(call_groups_with_hit / max(1, call_groups_total), 4),
        "pass_at_g_rate": round(all_groups_pass_at_g / max(1, total_groups), 4),
        "rollout_call_attempt_rate": round(call_attempts_all / max(1, len(records)), 4),
        "effective_contrast_groups": effective_contrast_groups,
        "all_wrong_aux_var_groups": all_wrong_aux_groups,
        "applied_total_abs_adv": round(total_abs_adv, 4),
        "applied_all_wrong_aux_abs_adv": round(all_wrong_aux_abs_adv, 4),
        "applied_all_wrong_aux_abs_adv_share": round(
            (all_wrong_aux_abs_adv / total_abs_adv) if total_abs_adv > 0 else 0.0, 6
        ),
        "verifier_eval_mismatch_count": sum(
            1
            for r in records
            if (r.task_reward >= adv_cfg.task_success_threshold) and (r.eval_success is False)
        ),
    }


def _load_adapter_state_dict(
    ckpt_dir: Path,
    *,
    adapter_name: str = "policy",
) -> dict[str, torch.Tensor]:
    """Load trainable adapter weights, supporting dual-adapter (``checkpoint/policy/``) layouts."""
    candidates = [
        ckpt_dir / adapter_name / "adapter_model.safetensors",
        ckpt_dir / adapter_name / "adapter_model.bin",
        ckpt_dir / "adapter_model.safetensors",
        ckpt_dir / "adapter_model.bin",
    ]
    for path in candidates:
        if path.exists():
            if path.suffix == ".safetensors":
                from safetensors.torch import load_file

                state = {k: v.cpu() for k, v in load_file(str(path)).items()}
            else:
                raw = torch.load(str(path), map_location="cpu", weights_only=True)
                state = {k: v.cpu() for k, v in raw.items()}
            if not state:
                raise RuntimeError(f"Loaded empty adapter state dict from {path}")
            return state
    raise FileNotFoundError(
        f"No adapter weights found under {ckpt_dir} (checked adapter={adapter_name!r} and root)."
    )


def _prediction_agreement(path_a: Path, path_b: Path) -> dict[str, Any]:
    pa = {p.prompt_id: p.completion for p in load_predictions(path_a)}
    pb = {p.prompt_id: p.completion for p in load_predictions(path_b)}
    keys = sorted(set(pa) & set(pb))
    exact = sum(1 for k in keys if pa[k] == pb[k])
    return {
        "num_prompts": len(keys),
        "exact_match_count": exact,
        "exact_match_rate": round(exact / max(1, len(keys)), 4),
    }


def _run_decoupled_sft(
    *,
    run_id: str,
    run_dir: Path,
    model_name: str,
    tokenizer: Any,
    train_examples: Sequence[TaskExample],
    eval_splits: dict[str, tuple[Sequence[TaskExample], Sequence[TaskExample]]],
    data_digest: str,
    env_info: dict[str, Any],
    device: torch.device,
    data_seed: int,
    sft_seed: int,
    lora_init_seed: int,
    sft_shuffle_seed: int,
    optimizer_seed: int,
    det_cfg: DeterminismConfig,
    sft_max_steps: int = 30,
    force: bool = False,
) -> dict[str, Any]:
    lora_meta = {
        "r": 16,
        "alpha": 32,
        "dropout": 0.0,
        "targets": list(DEFAULT_LORA_TARGETS),
    }
    seeds_meta = {
        "data_seed": data_seed,
        "sft_seed": sft_seed,
        "lora_init_seed": lora_init_seed,
        "sft_shuffle_seed": sft_shuffle_seed,
        "optimizer_seed": optimizer_seed,
    }
    fp_payload = {
        "algorithm": "sft",
        "algorithm_impl_version": ALGO_IMPL_VERSION,
        "model_name": model_name,
        "model_revision": env_info["model_revision"],
        "dataset_digest": data_digest,
        "lora": lora_meta,
        "seeds": seeds_meta,
        "train": {
            "max_steps": sft_max_steps,
            "batch_size": 2,
            "grad_accum_steps": 4,
            "learning_rate": 1.5e-4,
            "weight_decay": 0.0,
            "lr_scheduler": "cosine",
            "warmup_ratio": 0.1,
            "max_grad_norm": 1.0,
            "max_seq_len": 512,
            "bf16": det_cfg.precision == "bf16",
        },
        "determinism": det_cfg.to_dict(),
    }
    cfg_fp = compute_full_config_fingerprint(fp_payload)
    if not force and verify_completed_run_artifacts(
        run_dir,
        expected_dataset_digest=data_digest,
        expected_config_fp=cfg_fp,
        expected_eval_splits=list(eval_splits.keys()),
        require_pos_swap=True,
        require_rollouts=False,
        require_trajectory=False,
        require_checkpoint=True,
    ):
        print(f"[RESUME] Verified SFT {run_id} -> {run_dir}")
        return json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))

    print(f"\n>>> [{run_id}] Starting Decoupled SFT (sft_seed={sft_seed}) -> {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    started_at = _utc_now()
    _reset_cuda()
    det_report = apply_determinism_mode(det_cfg)
    seed_all_rngs(lora_init_seed)

    strict_verifier = ToolUseVerifier(recipe="R1", strict_verifier=True)
    evaluator = ToolUseHeldoutEvaluator()
    use_bf16 = bool(device.type == "cuda" and det_cfg.precision == "bf16")

    try:
        base_model = _load_base_model(model_name, device, det_cfg=det_cfg)
        sft_model = get_peft_model(base_model, _make_lora_config(r=16, alpha=32))
        sft_records = [
            {
                "prompt": format_tool_use_prompt(ex),
                "completion": str(ex.metadata["gold_completion"]),
            }
            for ex in train_examples
        ]
        sft_cfg = SFTConfig(
            learning_rate=1.5e-4,
            weight_decay=0.0,
            batch_size=2,
            grad_accum_steps=4,
            max_steps=sft_max_steps,
            max_seq_len=512,
            lr_scheduler="cosine",
            warmup_ratio=0.1,
            max_grad_norm=1.0,
            bf16=use_bf16,
            seed=sft_seed,
            shuffle_seed=sft_shuffle_seed,
            optimizer_seed=optimizer_seed,
            deterministic_mode=det_cfg.enabled,
            deterministic_attention_backend=det_cfg.attention_backend,
            deterministic_warn_only=det_cfg.warn_only,
            shuffle=True,
            output_dir=str(run_dir / "checkpoint"),
        )
        t0 = time.perf_counter()
        sft_res = train_sft(
            sft_model,
            sft_records,
            sft_cfg,
            tokenizer=tokenizer,
            device=device,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_sec = round(time.perf_counter() - t0, 2)
        peak_vram = (
            round(torch.cuda.max_memory_allocated() / MIB, 1) if device.type == "cuda" else 0.0
        )

        t_eval0 = time.perf_counter()
        evals: dict[str, Any] = {}
        pos_swap_evals: dict[str, Any] = {}
        for split_name, (main_exs, swap_exs) in eval_splits.items():
            evals[split_name] = _evaluate_split(
                sft_model,
                tokenizer,
                main_exs,
                split_name=split_name,
                run_dir=run_dir,
                verifier=strict_verifier,
                evaluator=evaluator,
                device=device,
                use_bf16=use_bf16,
            )
            swap_res = _evaluate_split(
                sft_model,
                tokenizer,
                swap_exs,
                split_name=f"{split_name}_pos_swap",
                run_dir=run_dir,
                verifier=strict_verifier,
                evaluator=evaluator,
                device=device,
                use_bf16=use_bf16,
            )
            orig_preds = load_predictions(evals[split_name]["predictions_path"])
            swap_preds = load_predictions(swap_res["predictions_path"])
            pos_swap_evals[split_name] = {
                **swap_res,
                "consistency": _compute_position_swap_consistency(
                    main_exs, orig_preds, swap_exs, swap_preds, evaluator
                ),
            }
        eval_sec = round(time.perf_counter() - t_eval0, 2)

        manifest = {
            "run_id": run_id,
            "arm": "SFT",
            "status": "completed",
            "started_at": started_at,
            "ended_at": _utc_now(),
            "dataset_digest": data_digest,
            "config_fingerprint": cfg_fp,
            "config_payload": fp_payload,
            "checkpoint_digest": compute_checkpoint_digest(run_dir / "checkpoint"),
            "seeds": seeds_meta,
            "determinism_report": det_report,
            "env": env_info,
            "train_metrics": {
                "total_steps": sft_res.total_steps,
                "total_valid_tokens": sft_res.total_valid_tokens,
                "final_loss": round(sft_res.final_loss, 6),
                "final_token_accuracy": round(sft_res.final_token_accuracy, 6),
            },
            "gpu_train_seconds": train_sec,
            "gpu_eval_seconds": eval_sec,
            "peak_vram_mib": peak_vram,
            "checkpoint_dir": str(run_dir / "checkpoint"),
            "evals": evals,
            "position_swap_evals": pos_swap_evals,
        }
        _write_json(run_dir / "run_manifest.json", manifest)
        del sft_model, base_model
        _reset_cuda()

        ood_s = evals["ood_test"]["summary"]
        print(
            f"    [{run_id}] ood: strict={ood_s['end_to_end_success_rate']:.1%}, "
            f"call={ood_s['correct_call_rate']:.1%}, fc={ood_s['false_call_rate']:.1%}, "
            f"train={train_sec}s, eval={eval_sec}s, vram={peak_vram} MiB"
        )
        return manifest
    except Exception as exc:
        _write_json(
            run_dir / "run_manifest.json",
            {
                "run_id": run_id,
                "arm": "SFT",
                "status": "failed",
                "started_at": started_at,
                "ended_at": _utc_now(),
                "error": repr(exc),
            },
        )
        raise


def _run_grpo_experiment(
    *,
    run_id: str,
    run_dir: Path,
    arm: str,
    model_name: str,
    sft_ckpt_dir: Path,
    tokenizer: Any,
    scheduled_prompts: Sequence[TaskExample],
    schedule_meta: dict[str, Any],
    eval_splits: dict[str, tuple[Sequence[TaskExample], Sequence[TaskExample]]],
    data_digest: str,
    env_info: dict[str, Any],
    device: torch.device,
    seeds: Mapping[str, Any],
    det_cfg: DeterminismConfig,
    record_trajectory: bool = False,
    eval_pos_swap: bool = True,
    repeat_idx: int = 0,
    force: bool = False,
) -> dict[str, Any]:
    spec = ARM_SPECS[arm]
    sft_ckpt_digest = compute_checkpoint_digest(sft_ckpt_dir)
    if not sft_ckpt_digest:
        raise FileNotFoundError(f"Missing SFT checkpoint at {sft_ckpt_dir}")
    use_bf16 = bool(device.type == "cuda" and det_cfg.precision == "bf16")

    lora_meta = {
        "r": 16,
        "alpha": 32,
        "dropout": 0.0,
        "targets": list(DEFAULT_LORA_TARGETS),
    }
    grpo_cfg = GRPOConfig(
        num_steps=12,
        prompts_per_step=2,
        num_generations=4,
        generation_batch_size=8,
        train_micro_batch_size=2,
        inner_updates=2,
        learning_rate=2.0e-5,
        weight_decay=0.0,
        max_grad_norm=1.0,
        lr_scheduler="cosine",
        warmup_ratio=0.05,
        clip_eps=0.2,
        kl_coef=0.04,
        kl_estimator="k3",
        std_norm=True,
        length_norm=True,
        zero_var_filter="none",
        correctness_aware=spec["correctness_aware"],
        aux_gate_all_wrong=spec["aux_gate_all_wrong"],
        aux_gate_partial=spec["aux_gate_partial"],
        aux_gate_all_correct=spec["aux_gate_all_correct"],
        aux_advantage_weight=spec["aux_advantage_weight"],
        max_new_tokens=128,
        max_prompt_tokens=512,
        do_sample=True,
        temperature=spec["temperature"],
        top_p=spec["top_p"],
        top_k=spec["top_k"],
        repetition_penalty=spec["repetition_penalty"],
        chunk_size=128,
        bf16=use_bf16,
        seed=int(seeds["rollout_seed"]),
        schedule_seed=int(seeds["schedule_seed"]) if det_cfg.separate_rollout_rng else None,
        rollout_seed=int(seeds["rollout_seed"]) if det_cfg.separate_rollout_rng else None,
        optimizer_seed=int(seeds["optimizer_seed"]) if det_cfg.separate_rollout_rng else None,
        deterministic_mode=det_cfg.enabled,
        deterministic_attention_backend=det_cfg.attention_backend,
        deterministic_warn_only=det_cfg.warn_only,
        record_trajectory=record_trajectory,
        shuffle=False,
        output_dir=str(run_dir),
        save_checkpoint=True,
    )
    fp_payload = build_complete_grpo_fingerprint_payload(
        arm=arm,
        spec=spec,
        train_params={
            "num_steps": grpo_cfg.num_steps,
            "prompts_per_step": grpo_cfg.prompts_per_step,
            "num_generations": grpo_cfg.num_generations,
            "generation_batch_size": grpo_cfg.generation_batch_size,
            "train_micro_batch_size": grpo_cfg.train_micro_batch_size,
            "inner_updates": grpo_cfg.inner_updates,
            "learning_rate": grpo_cfg.learning_rate,
            "weight_decay": grpo_cfg.weight_decay,
            "max_grad_norm": grpo_cfg.max_grad_norm,
            "lr_scheduler": grpo_cfg.lr_scheduler,
            "warmup_ratio": grpo_cfg.warmup_ratio,
            "warmup_steps": grpo_cfg.warmup_steps,
            "clip_eps": grpo_cfg.clip_eps,
            "clip_eps_high": grpo_cfg.clip_eps_high,
            "kl_coef": grpo_cfg.kl_coef,
            "kl_estimator": grpo_cfg.kl_estimator,
            "clamp_log_ratio": grpo_cfg.clamp_log_ratio,
            "std_norm": grpo_cfg.std_norm,
            "length_norm": grpo_cfg.length_norm,
            "zero_var_filter": grpo_cfg.zero_var_filter,
            "advantage_eps": grpo_cfg.advantage_eps,
            "advantage_clip": grpo_cfg.advantage_clip,
            "task_success_threshold": grpo_cfg.task_success_threshold,
            "correctness_aware": grpo_cfg.correctness_aware,
            "aux_gate_all_wrong": grpo_cfg.aux_gate_all_wrong,
            "aux_gate_partial": grpo_cfg.aux_gate_partial,
            "aux_gate_all_correct": grpo_cfg.aux_gate_all_correct,
            "aux_advantage_weight": grpo_cfg.aux_advantage_weight,
            "max_new_tokens": grpo_cfg.max_new_tokens,
            "max_prompt_tokens": grpo_cfg.max_prompt_tokens,
            "do_sample": grpo_cfg.do_sample,
            "temperature": grpo_cfg.temperature,
            "top_p": grpo_cfg.top_p,
            "top_k": grpo_cfg.top_k,
            "repetition_penalty": grpo_cfg.repetition_penalty,
            "chunk_size": grpo_cfg.chunk_size,
            "bf16": grpo_cfg.bf16,
            "shuffle": grpo_cfg.shuffle,
        },
        model_name=model_name,
        model_revision=env_info["model_revision"],
        tokenizer_revision=env_info["model_revision"],
        dataset_digest=data_digest,
        stress_digests={
            k: compute_split_digest(v[1]) for k, v in eval_splits.items()
        }
        if eval_pos_swap
        else {},
        sft_checkpoint_digest=sft_ckpt_digest,
        lora_config=lora_meta,
        seeds=seeds,
        prompt_ids=schedule_meta["prompt_ids"],
        determinism_config=det_cfg.to_dict(),
        algorithm_impl_version=ALGO_IMPL_VERSION,
        repeat_idx=repeat_idx,
    )
    cfg_fp = compute_full_config_fingerprint(fp_payload)
    expected_counts = {sn: len(exs[0]) for sn, exs in eval_splits.items()}

    if not force and verify_completed_run_artifacts(
        run_dir,
        expected_dataset_digest=data_digest,
        expected_config_fp=cfg_fp,
        expected_eval_splits=list(eval_splits.keys()),
        expected_sft_ckpt_digest=sft_ckpt_digest,
        expected_split_counts=expected_counts,
        expected_rollout_count=grpo_cfg.num_steps
        * grpo_cfg.prompts_per_step
        * grpo_cfg.num_generations,
        expected_step_count=grpo_cfg.num_steps,
        require_pos_swap=eval_pos_swap,
        require_rollouts=True,
        require_trajectory=record_trajectory,
        require_checkpoint=True,
    ):
        print(f"[RESUME] Verified {run_id} -> {run_dir}")
        return json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))

    print(f"\n>>> [{run_id}] Starting {spec['label']} (det={det_cfg.enabled}) -> {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    started_at = _utc_now()
    _reset_cuda()
    det_report = apply_determinism_mode(det_cfg)
    seed_all_rngs(int(seeds["optimizer_seed"]))

    verifier = ToolUseVerifier(
        recipe=spec["recipe"],
        format_weight=spec["format_weight"],
        false_call_penalty=spec["false_call_penalty"],
        over_clarify_reward=spec["over_clarify_reward"],
        strict_verifier=spec["strict_verifier"],
    )
    evaluator = ToolUseHeldoutEvaluator()

    try:
        model, dual_mgr = _load_dual_adapter_from_sft(
            model_name, sft_ckpt_dir, device, det_cfg=det_cfg
        )
        recorder = StepTrajectoryRecorder() if record_trajectory else None

        t0 = time.perf_counter()
        res = train_grpo(
            model,
            dual_mgr,
            scheduled_prompts,
            verifier,
            grpo_cfg,
            tokenizer=tokenizer,
            evaluator=evaluator,
            prompt_formatter=format_tool_use_prompt,
            device=device,
            trajectory_recorder=recorder,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_sec = round(time.perf_counter() - t0, 2)
        peak_vram = (
            round(torch.cuda.max_memory_allocated() / MIB, 1) if device.type == "cuda" else 0.0
        )

        diag_dict: dict[str, Any] = {}
        telemetry: dict[str, Any] = {}
        if res.rollouts_path is not None and Path(res.rollouts_path).exists():
            recs = load_rollouts(res.rollouts_path)
            diag = analyze_rollouts(recs)
            write_report(diag, md_path=run_dir / "diagnose.md", json_path=run_dir / "diagnose.json")
            diag_dict = diag.to_dict()
            adv_cfg = AdvantageConfig(
                std_norm=grpo_cfg.std_norm,
                length_norm=grpo_cfg.length_norm,
                zero_var_filter=grpo_cfg.zero_var_filter,
                correctness_aware=grpo_cfg.correctness_aware,
                aux_gate_all_wrong=grpo_cfg.aux_gate_all_wrong,
                aux_gate_partial=grpo_cfg.aux_gate_partial,
                aux_gate_all_correct=grpo_cfg.aux_gate_all_correct,
                aux_advantage_weight=grpo_cfg.aux_advantage_weight,
            )
            telemetry = _compute_rollout_telemetry(Path(res.rollouts_path), adv_cfg)

        t_eval0 = time.perf_counter()
        dual_mgr.activate_policy()
        evals: dict[str, Any] = {}
        pos_swap_evals: dict[str, Any] = {}
        for split_name, (main_exs, swap_exs) in eval_splits.items():
            evals[split_name] = _evaluate_split(
                model,
                tokenizer,
                main_exs,
                split_name=split_name,
                run_dir=run_dir,
                verifier=verifier,
                evaluator=evaluator,
                device=device,
                use_bf16=use_bf16,
            )
            if eval_pos_swap:
                swap_res = _evaluate_split(
                    model,
                    tokenizer,
                    swap_exs,
                    split_name=f"{split_name}_pos_swap",
                    run_dir=run_dir,
                    verifier=verifier,
                    evaluator=evaluator,
                    device=device,
                    use_bf16=use_bf16,
                )
                orig_preds = load_predictions(evals[split_name]["predictions_path"])
                swap_preds = load_predictions(swap_res["predictions_path"])
                pos_swap_evals[split_name] = {
                    **swap_res,
                    "consistency": _compute_position_swap_consistency(
                        main_exs, orig_preds, swap_exs, swap_preds, evaluator
                    ),
                }
        eval_sec = round(time.perf_counter() - t_eval0, 2)

        opt_steps = sum(m.inner_updates_run for m in res.history)
        manifest: dict[str, Any] = {
            "run_id": run_id,
            "arm": arm,
            "arm_spec": spec,
            "repeat_idx": repeat_idx,
            "status": "completed",
            "started_at": started_at,
            "ended_at": _utc_now(),
            "dataset_digest": data_digest,
            "config_fingerprint": cfg_fp,
            "config_payload": fp_payload,
            "sft_checkpoint_digest": sft_ckpt_digest,
            "checkpoint_digest": compute_checkpoint_digest(run_dir / "checkpoint"),
            "seeds": dict(seeds),
            "determinism_report": det_report,
            "env": env_info,
            "prompt_schedule": schedule_meta,
            "train_metrics": {
                "total_steps": res.total_steps,
                "optimizer_steps": opt_steps,
                "total_rollouts": res.total_rollouts,
                "total_generated_tokens": res.total_generated_tokens,
                "final_mean_total_reward": round(res.final_mean_total_reward, 4),
                "final_mean_task_reward": round(res.final_mean_task_reward, 4),
                "final_kl_mean": round(res.final_kl_mean, 6),
                "final_clip_frac": round(res.final_clip_frac, 6),
                "history": [m.to_dict() for m in res.history],
            },
            "rollout_telemetry": telemetry,
            "diagnostics": diag_dict,
            "trajectory_path": res.trajectory_path,
            "gpu_train_seconds": train_sec,
            "gpu_eval_seconds": eval_sec,
            "peak_vram_mib": peak_vram,
            "checkpoint_dir": str(run_dir / "checkpoint"),
            "evals": evals,
            "position_swap_evals": pos_swap_evals,
        }
        _write_json(run_dir / "run_manifest.json", manifest)

        del model, dual_mgr
        _reset_cuda()

        ood_s = evals["ood_test"]["summary"]
        print(
            f"    [{run_id}] ood: strict={ood_s['end_to_end_success_rate']:.1%}, "
            f"call={ood_s['correct_call_rate']:.1%}, fc={ood_s['false_call_rate']:.1%}, "
            f"train={train_sec}s, eval={eval_sec}s, vram={peak_vram} MiB"
        )
        return manifest
    except Exception as exc:
        _write_json(
            run_dir / "run_manifest.json",
            {
                "run_id": run_id,
                "arm": arm,
                "status": "failed",
                "started_at": started_at,
                "ended_at": _utc_now(),
                "error": repr(exc),
            },
        )
        raise


def _compare_pair_runs(
    label: str,
    run_a_dir: Path,
    run_b_dir: Path,
) -> dict[str, Any]:
    mf_a = json.loads((run_a_dir / "run_manifest.json").read_text(encoding="utf-8"))
    mf_b = json.loads((run_b_dir / "run_manifest.json").read_text(encoding="utf-8"))
    traj_a = json.loads((run_a_dir / "trajectory_audit.json").read_text(encoding="utf-8"))
    traj_b = json.loads((run_b_dir / "trajectory_audit.json").read_text(encoding="utf-8"))

    t_cmp = compare_trajectories(traj_a, traj_b, float_tol=0.0)
    st_a = _load_adapter_state_dict(run_a_dir / "checkpoint")
    st_b = _load_adapter_state_dict(run_b_dir / "checkpoint")
    p_diff = parameter_l2_linf_diff(st_a, st_b)

    ood_pred_cmp = _prediction_agreement(
        run_a_dir / "predictions_ood_test.jsonl",
        run_b_dir / "predictions_ood_test.jsonl",
    )
    id_pred_cmp = _prediction_agreement(
        run_a_dir / "predictions_id_test.jsonl",
        run_b_dir / "predictions_id_test.jsonl",
    )

    def _metric_delta(split: str) -> dict[str, Any]:
        sa = mf_a["evals"][split]["summary"]
        sb = mf_b["evals"][split]["summary"]
        keys = (
            "end_to_end_success_rate",
            "correct_call_rate",
            "false_call_rate",
            "over_clarification_rate",
        )
        return {
            k: {
                "a": round(float(sa[k]), 4),
                "b": round(float(sb[k]), 4),
                "abs_diff": round(abs(float(sa[k]) - float(sb[k])), 4),
            }
            for k in keys
        }

    aw_a = [s["step"] for s in traj_a["steps"] if s["all_wrong_aux_var_groups"] > 0]
    aw_b = [s["step"] for s in traj_b["steps"] if s["all_wrong_aux_var_groups"] > 0]

    return {
        "label": label,
        "run_a": mf_a["run_id"],
        "run_b": mf_b["run_id"],
        "trajectory_comparison": t_cmp,
        "all_wrong_aux_steps_a": aw_a,
        "all_wrong_aux_steps_b": aw_b,
        "param_diff": p_diff,
        "ood_prediction_agreement": ood_pred_cmp,
        "id_prediction_agreement": id_pred_cmp,
        "ood_metric_deltas": _metric_delta("ood_test"),
        "id_metric_deltas": _metric_delta("id_test"),
        "train_seconds_a": mf_a["gpu_train_seconds"],
        "train_seconds_b": mf_b["gpu_train_seconds"],
        "peak_vram_mib_a": mf_a["peak_vram_mib"],
        "peak_vram_mib_b": mf_b["peak_vram_mib"],
    }


def run_determinism_suite(
    *,
    model_name: str,
    data_dir: Path,
    v2_formal_dir: Path,
    out_root: Path,
    mode_filter: str = "all",
    force: bool = False,
) -> dict[str, Any]:
    """Run v2.1.1 A/A, E/E (default vs deterministic) and E/F deterministic re-verification.

    When ``mode_filter == "all"``, spawns two clean sequential child processes so that:
      1. ``default`` runs in a fresh process WITHOUT ``CUBLAS_WORKSPACE_CONFIG`` and with
         native PyTorch CUDA/TF32/SDPA defaults (zero state leakage from deterministic mode).
      2. ``det`` runs in a fresh process WITH ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` set before
         torch/CUDA initialization and strict Deterministic Research Mode enabled.
    Both modes hold RNG isolation policy fixed (``separate_rollout_rng=True``) so the comparison
    cleanly isolates CUDA/PyTorch determinism controls.
    """
    det_root = out_root / "determinism"
    det_root.mkdir(parents=True, exist_ok=True)
    t_all0 = time.perf_counter()

    if mode_filter == "all":
        script_path = Path(__file__).resolve()
        for sub_mode in ("default", "det"):
            sub_env = dict(os.environ)
            if sub_mode == "default":
                sub_env.pop("CUBLAS_WORKSPACE_CONFIG", None)
            else:
                sub_env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            cmd = [
                sys.executable,
                str(script_path),
                "--suite",
                "determinism",
                "--mode-filter",
                sub_mode,
                "--model",
                model_name,
                "--data-dir",
                str(data_dir),
                "--v2-formal-dir",
                str(v2_formal_dir),
                "--out-root",
                str(out_root),
            ]
            if force:
                cmd.append("--force")
            print(f"\n=== Launching process-isolated v2.1.1 determinism sub-mode: {sub_mode} ===")
            subprocess.run(cmd, env=sub_env, check=True)

        # Aggregate all completed runs from both isolated subprocesses
        data_manifest = verify_frozen_data_readonly(data_dir)
        data_digest = str(data_manifest["dataset_digest"])
        env_info = _env_metadata(
            model_name, torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        )
        run_dirs: dict[str, Path] = {}
        manifests: dict[str, dict[str, Any]] = {}
        for seed in (17, 29):
            for arm in ("A", "E"):
                for m_name in ("default", "det"):
                    for rep in (1, 2):
                        key = f"seed{seed}_{arm}_{m_name}_r{rep}"
                        rdir = det_root / key
                        run_dirs[key] = rdir
                        manifests[key] = json.loads(
                            (rdir / "run_manifest.json").read_text(encoding="utf-8")
                        )
        for seed in (17, 29, 53):
            if seed == 53:
                ke = "seed53_E_det_r1"
                run_dirs[ke] = det_root / ke
                manifests[ke] = json.loads(
                    (det_root / ke / "run_manifest.json").read_text(encoding="utf-8")
                )
            kf = f"seed{seed}_F_det_r1"
            run_dirs[kf] = det_root / kf
            manifests[kf] = json.loads(
                (det_root / kf / "run_manifest.json").read_text(encoding="utf-8")
            )

        repeat_comparisons: list[dict[str, Any]] = []
        for seed in (17, 29):
            for arm in ("A", "E"):
                for m_name in ("default", "det"):
                    k1 = f"seed{seed}_{arm}_{m_name}_r1"
                    k2 = f"seed{seed}_{arm}_{m_name}_r2"
                    repeat_comparisons.append(
                        _compare_pair_runs(
                            f"seed{seed} {arm}/{arm} ({m_name})",
                            run_dirs[k1],
                            run_dirs[k2],
                        )
                    )

        ef_comparisons: list[dict[str, Any]] = []
        for seed in (17, 29, 53):
            ke = f"seed{seed}_E_det_r1"
            kf = f"seed{seed}_F_det_r1"
            ef_comparisons.append(
                _compare_pair_runs(
                    f"seed{seed} E vs F (det)",
                    run_dirs[ke],
                    run_dirs[kf],
                )
            )

        summary = {
            "suite": "v2_1_1_determinism",
            "process_isolated_modes": True,
            "dataset_digest": data_digest,
            "env": env_info,
            "total_wall_seconds": round(time.perf_counter() - t_all0, 2),
            "num_runs": len(manifests),
            "repeat_comparisons": repeat_comparisons,
            "ef_deterministic_comparisons": ef_comparisons,
            "runs": {
                k: {
                    "run_id": m["run_id"],
                    "arm": m["arm"],
                    "allow_tf32_cudnn": m.get("determinism_report", {}).get("allow_tf32_cudnn"),
                    "cublas_workspace_config": m.get("determinism_report", {}).get(
                        "cublas_workspace_config"
                    ),
                    "gpu_train_seconds": m["gpu_train_seconds"],
                    "gpu_eval_seconds": m["gpu_eval_seconds"],
                    "peak_vram_mib": m["peak_vram_mib"],
                    "ood_strict": m["evals"]["ood_test"]["summary"]["end_to_end_success_rate"],
                    "ood_call": m["evals"]["ood_test"]["summary"]["correct_call_rate"],
                    "ood_fc": m["evals"]["ood_test"]["summary"]["false_call_rate"],
                    "id_strict": m["evals"]["id_test"]["summary"]["end_to_end_success_rate"],
                }
                for k, m in manifests.items()
            },
        }
        out_json = det_root / "determinism_summary.json"
        _write_json(out_json, summary)
        print(f"\n=== Completed v2.1.1 DETERMINISM suite -> {out_json} ===")
        return summary

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for v2.1.1 determinism suite.")
    device = torch.device("cuda:0")
    data_manifest = verify_frozen_data_readonly(data_dir)
    data_digest = str(data_manifest["dataset_digest"])
    env_info = _env_metadata(model_name, device)

    train_examples = load_task_examples(data_dir / "train.jsonl")
    id_test_examples = load_task_examples(data_dir / "id_test.jsonl")
    ood_test_examples = load_task_examples(data_dir / "ood_test.jsonl")
    id_swap_examples = load_task_examples(data_dir / "id_test_pos_swap.jsonl")
    ood_swap_examples = load_task_examples(data_dir / "ood_test_pos_swap.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    eval_splits = {
        "id_test": (id_test_examples, id_swap_examples),
        "ood_test": (ood_test_examples, ood_swap_examples),
    }

    default_cfg = DeterminismConfig(
        enabled=False,
        precision="bf16",
        separate_rollout_rng=True,
    )
    strict_det_cfg = DeterminismConfig(
        enabled=True,
        strict_algorithms=True,
        warn_only=False,
        attention_backend="math",
        allow_tf32=False,
        cudnn_deterministic=True,
        cudnn_benchmark=False,
        cublas_workspace_config=":4096:8",
        precision="bf16",
        separate_rollout_rng=True,
    )

    manifests_sub: dict[str, dict[str, Any]] = {}
    if mode_filter == "default":
        for seed in (17, 29):
            sft_ckpt = v2_formal_dir / f"seed{seed}" / "SFT" / "checkpoint"
            sched, sched_meta = build_decoupled_prompt_schedule(
                train_examples, num_steps=12, prompts_per_step=2, legacy_v2_schedule_seed=seed
            )
            seeds_dict = {
                "data_seed": 42,
                "sft_seed": seed,
                "schedule_seed": seed,
                "prompt_set_seed": seed,
                "order_seed": 0,
                "rollout_seed": seed,
                "optimizer_seed": seed,
                "bootstrap_seed": 2026,
            }
            for arm in ("A", "E"):
                for rep in (1, 2):
                    key = f"seed{seed}_{arm}_default_r{rep}"
                    manifests_sub[key] = _run_grpo_experiment(
                        run_id=f"v2_1_det_{key}",
                        run_dir=det_root / key,
                        arm=arm,
                        model_name=model_name,
                        sft_ckpt_dir=sft_ckpt,
                        tokenizer=tokenizer,
                        scheduled_prompts=sched,
                        schedule_meta=sched_meta,
                        eval_splits=eval_splits,
                        data_digest=data_digest,
                        env_info=env_info,
                        device=device,
                        seeds=seeds_dict,
                        det_cfg=default_cfg,
                        record_trajectory=True,
                        eval_pos_swap=False,
                        repeat_idx=rep,
                        force=force,
                    )
    elif mode_filter == "det":
        for seed in (17, 29):
            sft_ckpt = v2_formal_dir / f"seed{seed}" / "SFT" / "checkpoint"
            sched, sched_meta = build_decoupled_prompt_schedule(
                train_examples, num_steps=12, prompts_per_step=2, legacy_v2_schedule_seed=seed
            )
            seeds_dict = {
                "data_seed": 42,
                "sft_seed": seed,
                "schedule_seed": seed,
                "prompt_set_seed": seed,
                "order_seed": 0,
                "rollout_seed": seed,
                "optimizer_seed": seed,
                "bootstrap_seed": 2026,
            }
            for arm in ("A", "E"):
                for rep in (1, 2):
                    key = f"seed{seed}_{arm}_det_r{rep}"
                    manifests_sub[key] = _run_grpo_experiment(
                        run_id=f"v2_1_det_{key}",
                        run_dir=det_root / key,
                        arm=arm,
                        model_name=model_name,
                        sft_ckpt_dir=sft_ckpt,
                        tokenizer=tokenizer,
                        scheduled_prompts=sched,
                        schedule_meta=sched_meta,
                        eval_splits=eval_splits,
                        data_digest=data_digest,
                        env_info=env_info,
                        device=device,
                        seeds=seeds_dict,
                        det_cfg=strict_det_cfg,
                        record_trajectory=True,
                        eval_pos_swap=False,
                        repeat_idx=rep,
                        force=force,
                    )
        for seed in (17, 29, 53):
            sft_ckpt = v2_formal_dir / f"seed{seed}" / "SFT" / "checkpoint"
            sched, sched_meta = build_decoupled_prompt_schedule(
                train_examples, num_steps=12, prompts_per_step=2, legacy_v2_schedule_seed=seed
            )
            seeds_dict = {
                "data_seed": 42,
                "sft_seed": seed,
                "schedule_seed": seed,
                "prompt_set_seed": seed,
                "order_seed": 0,
                "rollout_seed": seed,
                "optimizer_seed": seed,
                "bootstrap_seed": 2026,
            }
            if seed == 53:
                ke = "seed53_E_det_r1"
                manifests_sub[ke] = _run_grpo_experiment(
                    run_id=f"v2_1_det_{ke}",
                    run_dir=det_root / ke,
                    arm="E",
                    model_name=model_name,
                    sft_ckpt_dir=sft_ckpt,
                    tokenizer=tokenizer,
                    scheduled_prompts=sched,
                    schedule_meta=sched_meta,
                    eval_splits=eval_splits,
                    data_digest=data_digest,
                    env_info=env_info,
                    device=device,
                    seeds=seeds_dict,
                    det_cfg=strict_det_cfg,
                    record_trajectory=True,
                    eval_pos_swap=False,
                    repeat_idx=1,
                    force=force,
                )
            kf = f"seed{seed}_F_det_r1"
            manifests_sub[kf] = _run_grpo_experiment(
                run_id=f"v2_1_det_{kf}",
                run_dir=det_root / kf,
                arm="F",
                model_name=model_name,
                sft_ckpt_dir=sft_ckpt,
                tokenizer=tokenizer,
                scheduled_prompts=sched,
                schedule_meta=sched_meta,
                eval_splits=eval_splits,
                data_digest=data_digest,
                env_info=env_info,
                device=device,
                seeds=seeds_dict,
                det_cfg=strict_det_cfg,
                record_trajectory=True,
                eval_pos_swap=False,
                repeat_idx=1,
                force=force,
            )
    return {"sub_mode": mode_filter, "num_runs": len(manifests_sub)}


def _extract_run_row(m: Mapping[str, Any]) -> dict[str, Any]:
    ood = m["evals"]["ood_test"]["summary"]
    idt = m["evals"]["id_test"]["summary"]
    ood_swap = m.get("position_swap_evals", {}).get("ood_test", {}).get("consistency", {})
    id_swap = m.get("position_swap_evals", {}).get("id_test", {}).get("consistency", {})
    tel = m.get("rollout_telemetry", {})
    return {
        "run_id": m["run_id"],
        "arm": m["arm"],
        "seeds": m["seeds"],
        "ood_strict_success": round(float(ood["end_to_end_success_rate"]), 4),
        "ood_correct_call": round(float(ood["correct_call_rate"]), 4),
        "ood_false_call": round(float(ood["false_call_rate"]), 4),
        "ood_over_clarify": round(float(ood["over_clarification_rate"]), 4),
        "ood_false_refusal": round(float(ood["false_refusal_rate"]), 4),
        "ood_group_success": round(float(ood["group_success_rate"]), 4),
        "ood_call_attempt_rate": m["evals"]["ood_test"].get("call_attempt_rate"),
        "ood_pos_swap_flip": ood_swap.get("outcome_or_action_flip_rate"),
        "id_strict_success": round(float(idt["end_to_end_success_rate"]), 4),
        "id_correct_call": round(float(idt["correct_call_rate"]), 4),
        "id_false_call": round(float(idt["false_call_rate"]), 4),
        "id_over_clarify": round(float(idt["over_clarification_rate"]), 4),
        "id_group_success": round(float(idt["group_success_rate"]), 4),
        "id_pos_swap_flip": id_swap.get("outcome_or_action_flip_rate"),
        "effective_contrast_groups": tel.get("effective_contrast_groups"),
        "all_wrong_aux_adv_share": tel.get("applied_all_wrong_aux_abs_adv_share"),
        "rollout_call_attempt_rate": tel.get("rollout_call_attempt_rate"),
        "pass_at_g_rate": tel.get("pass_at_g_rate"),
        "call_group_hit_rate": tel.get("call_group_hit_rate"),
        "gpu_train_seconds": m["gpu_train_seconds"],
        "gpu_eval_seconds": m["gpu_eval_seconds"],
        "peak_vram_mib": m["peak_vram_mib"],
    }


def _factor_stats(values: Sequence[float]) -> dict[str, float]:
    n = len(values)
    mean = sum(values) / max(1, n)
    var = sum((x - mean) ** 2 for x in values) / max(1, n - 1) if n > 1 else 0.0
    return {
        "n": n,
        "mean": round(mean, 4),
        "std": round(math.sqrt(var), 4),
        "min": round(min(values), 4) if values else 0.0,
        "max": round(max(values), 4) if values else 0.0,
        "range": round((max(values) - min(values)), 4) if values else 0.0,
    }


def run_causal_suite(
    *,
    model_name: str,
    data_dir: Path,
    out_root: Path,
    force: bool = False,
) -> dict[str, Any]:
    """Run v2.1.2 decoupled-seed causal experiments (Exp 1, 2, 3a, 3b, 4)."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for v2.1.2 causal suite.")
    device = torch.device("cuda:0")
    data_manifest = verify_frozen_data_readonly(data_dir)
    data_digest = str(data_manifest["dataset_digest"])
    env_info = _env_metadata(model_name, device)

    train_examples = load_task_examples(data_dir / "train.jsonl")
    id_test_examples = load_task_examples(data_dir / "id_test.jsonl")
    ood_test_examples = load_task_examples(data_dir / "ood_test.jsonl")
    id_swap_examples = load_task_examples(data_dir / "id_test_pos_swap.jsonl")
    ood_swap_examples = load_task_examples(data_dir / "ood_test_pos_swap.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    eval_splits = {
        "id_test": (id_test_examples, id_swap_examples),
        "ood_test": (ood_test_examples, ood_swap_examples),
    }

    causal_root = out_root / "causal"
    causal_root.mkdir(parents=True, exist_ok=True)
    det_cfg = DeterminismConfig(
        enabled=True,
        strict_algorithms=True,
        warn_only=False,
        attention_backend="math",
        allow_tf32=False,
        cudnn_deterministic=True,
        cudnn_benchmark=False,
        cublas_workspace_config=":4096:8",
        precision="bf16",
        separate_rollout_rng=True,
    )

    t_all0 = time.perf_counter()

    # ------------------------------------------------------------------
    # Step 1: 3 cleanly decoupled deterministic SFT checkpoints
    # ------------------------------------------------------------------
    sft_seeds = (17, 29, 53)
    sft_manifests: dict[int, dict[str, Any]] = {}
    for s_seed in sft_seeds:
        sft_dir = causal_root / "sft" / f"sft_seed{s_seed}"
        sft_manifests[s_seed] = _run_decoupled_sft(
            run_id=f"v2_1_causal_sft_seed{s_seed}",
            run_dir=sft_dir,
            model_name=model_name,
            tokenizer=tokenizer,
            train_examples=train_examples,
            eval_splits=eval_splits,
            data_digest=data_digest,
            env_info=env_info,
            device=device,
            data_seed=42,
            sft_seed=s_seed,
            lora_init_seed=s_seed,
            sft_shuffle_seed=s_seed,
            optimizer_seed=s_seed,
            det_cfg=det_cfg,
            sft_max_steps=30,
            force=force,
        )

    # ------------------------------------------------------------------
    # Step 2: Exp 4 (3 SFT x 3 Rollout x 2 Arms {A, D} = 18 runs)
    # Fixed prompt_set_seed=42, order_seed=0, optimizer_seed=777
    # Reused directly for Exp 1 (SFT effect) and Exp 2 (Rollout effect)
    # ------------------------------------------------------------------
    rollout_seeds = (101, 202, 303)
    cross_arms = ("A", "D")
    base_sched, base_sched_meta = build_decoupled_prompt_schedule(
        train_examples, num_steps=12, prompts_per_step=2, prompt_set_seed=42, order_seed=0
    )
    _write_json(causal_root / "base_schedule_pset42_ord0.json", base_sched_meta)

    cross_manifests: dict[tuple[int, int, str], dict[str, Any]] = {}
    for s_seed in sft_seeds:
        sft_ckpt = Path(sft_manifests[s_seed]["checkpoint_dir"])
        for r_seed in rollout_seeds:
            for arm in cross_arms:
                run_name = f"sft{s_seed}_roll{r_seed}_pset42_ord0_arm_{arm}"
                seeds_dict = {
                    "data_seed": 42,
                    "sft_seed": s_seed,
                    "lora_init_seed": s_seed,
                    "sft_shuffle_seed": s_seed,
                    "schedule_seed": 42,
                    "prompt_set_seed": 42,
                    "order_seed": 0,
                    "rollout_seed": r_seed,
                    "optimizer_seed": 777,
                    "bootstrap_seed": 2026,
                }
                cross_manifests[(s_seed, r_seed, arm)] = _run_grpo_experiment(
                    run_id=f"v2_1_causal_{run_name}",
                    run_dir=causal_root / "cross" / run_name,
                    arm=arm,
                    model_name=model_name,
                    sft_ckpt_dir=sft_ckpt,
                    tokenizer=tokenizer,
                    scheduled_prompts=base_sched,
                    schedule_meta=base_sched_meta,
                    eval_splits=eval_splits,
                    data_digest=data_digest,
                    env_info=env_info,
                    device=device,
                    seeds=seeds_dict,
                    det_cfg=det_cfg,
                    record_trajectory=False,
                    eval_pos_swap=True,
                    force=force,
                )

    # ------------------------------------------------------------------
    # Step 3: Exp 3a (Input Order ONLY) & Exp 3b (Input Prompt Set)
    # Fixed rollout_seed=101, optimizer_seed=777
    # Tested on (sft=17, A), (sft=17, D), (sft=29, D)
    # ------------------------------------------------------------------
    exp3_targets = ((17, "A"), (17, "D"), (29, "D"))
    order_manifests: dict[tuple[int, str, int], dict[str, Any]] = {}
    prompt_set_manifests: dict[tuple[int, str, int], dict[str, Any]] = {}

    for s_seed, arm in exp3_targets:
        sft_ckpt = Path(sft_manifests[s_seed]["checkpoint_dir"])
        # Reuse base (pset=42, ord=0, roll=101) from cross matrix
        order_manifests[(s_seed, arm, 0)] = cross_manifests[(s_seed, 101, arm)]
        prompt_set_manifests[(s_seed, arm, 42)] = cross_manifests[(s_seed, 101, arm)]

        # Exp 3a: Exact same 24 prompts (prompt_set_seed=42), different presentation orders
        for ord_seed in (1, 2):
            sched_o, meta_o = build_decoupled_prompt_schedule(
                train_examples,
                num_steps=12,
                prompts_per_step=2,
                prompt_set_seed=42,
                order_seed=ord_seed,
            )
            assert meta_o["prompt_set_digest"] == base_sched_meta["prompt_set_digest"]
            assert meta_o["order_digest"] != base_sched_meta["order_digest"]
            run_name = f"sft{s_seed}_roll101_pset42_ord{ord_seed}_arm_{arm}"
            seeds_dict = {
                "data_seed": 42,
                "sft_seed": s_seed,
                "lora_init_seed": s_seed,
                "sft_shuffle_seed": s_seed,
                "schedule_seed": 42,
                "prompt_set_seed": 42,
                "order_seed": ord_seed,
                "rollout_seed": 101,
                "optimizer_seed": 777,
                "bootstrap_seed": 2026,
            }
            order_manifests[(s_seed, arm, ord_seed)] = _run_grpo_experiment(
                run_id=f"v2_1_causal_{run_name}",
                run_dir=causal_root / "order" / run_name,
                arm=arm,
                model_name=model_name,
                sft_ckpt_dir=sft_ckpt,
                tokenizer=tokenizer,
                scheduled_prompts=sched_o,
                schedule_meta=meta_o,
                eval_splits=eval_splits,
                data_digest=data_digest,
                env_info=env_info,
                device=device,
                seeds=seeds_dict,
                det_cfg=det_cfg,
                record_trajectory=False,
                eval_pos_swap=True,
                force=force,
            )

        # Exp 3b: Different 24-prompt stratified sets (prompt_set_seed in {100, 200}, order_seed=0)
        for pset_seed in (100, 200):
            sched_p, meta_p = build_decoupled_prompt_schedule(
                train_examples,
                num_steps=12,
                prompts_per_step=2,
                prompt_set_seed=pset_seed,
                order_seed=0,
            )
            assert meta_p["prompt_set_digest"] != base_sched_meta["prompt_set_digest"]
            run_name = f"sft{s_seed}_roll101_pset{pset_seed}_ord0_arm_{arm}"
            seeds_dict = {
                "data_seed": 42,
                "sft_seed": s_seed,
                "lora_init_seed": s_seed,
                "sft_shuffle_seed": s_seed,
                "schedule_seed": pset_seed,
                "prompt_set_seed": pset_seed,
                "order_seed": 0,
                "rollout_seed": 101,
                "optimizer_seed": 777,
                "bootstrap_seed": 2026,
            }
            prompt_set_manifests[(s_seed, arm, pset_seed)] = _run_grpo_experiment(
                run_id=f"v2_1_causal_{run_name}",
                run_dir=causal_root / "prompt_set" / run_name,
                arm=arm,
                model_name=model_name,
                sft_ckpt_dir=sft_ckpt,
                tokenizer=tokenizer,
                scheduled_prompts=sched_p,
                schedule_meta=meta_p,
                eval_splits=eval_splits,
                data_digest=data_digest,
                env_info=env_info,
                device=device,
                seeds=seeds_dict,
                det_cfg=det_cfg,
                record_trajectory=False,
                eval_pos_swap=True,
                force=force,
            )

    # ------------------------------------------------------------------
    # Aggregate factor tables and variance decomposition
    # ------------------------------------------------------------------
    sft_rows = {str(s): _extract_run_row(m) for s, m in sft_manifests.items()}
    cross_rows = [
        _extract_run_row(cross_manifests[(s, r, a)])
        for s in sft_seeds
        for r in rollout_seeds
        for a in cross_arms
    ]

    # Variance decomposition on 3x3x2 cross matrix (for each arm A and D, and pooled)
    variance_decomp: dict[str, Any] = {}
    for arm in cross_arms:
        for metric in ("ood_strict_success", "ood_correct_call", "ood_false_call"):
            mat = {
                s: [
                    _extract_run_row(cross_manifests[(s, r, arm)])[metric]
                    for r in rollout_seeds
                ]
                for s in sft_seeds
            }
            all_vals = [v for vals in mat.values() for v in vals]
            grand_mean = sum(all_vals) / len(all_vals)
            ss_total = sum((v - grand_mean) ** 2 for v in all_vals)

            sft_means = {s: sum(vals) / len(vals) for s, vals in mat.items()}
            ss_sft = sum(len(rollout_seeds) * (sft_means[s] - grand_mean) ** 2 for s in sft_seeds)

            roll_means = {
                r: sum(
                    _extract_run_row(cross_manifests[(s, r, arm)])[metric] for s in sft_seeds
                )
                / len(sft_seeds)
                for r in rollout_seeds
            }
            ss_roll = sum(len(sft_seeds) * (roll_means[r] - grand_mean) ** 2 for r in rollout_seeds)
            ss_inter = max(0.0, ss_total - ss_sft - ss_roll)

            variance_decomp[f"arm_{arm}__{metric}"] = {
                "overall": _factor_stats(all_vals),
                "by_sft_seed": {str(s): _factor_stats(mat[s]) for s in sft_seeds},
                "by_rollout_seed": {
                    str(r): _factor_stats(
                        [
                            _extract_run_row(cross_manifests[(s, r, arm)])[metric]
                            for s in sft_seeds
                        ]
                    )
                    for r in rollout_seeds
                },
                "ss_total": round(ss_total, 6),
                "ss_sft": round(ss_sft, 6),
                "ss_rollout": round(ss_roll, 6),
                "ss_sft_x_rollout": round(ss_inter, 6),
                "share_sft": round(ss_sft / ss_total, 4) if ss_total > 0 else 0.0,
                "share_rollout": round(ss_roll / ss_total, 4) if ss_total > 0 else 0.0,
                "share_sft_x_rollout": round(ss_inter / ss_total, 4) if ss_total > 0 else 0.0,
            }

    # D - A deltas across all 9 (sft_seed, rollout_seed) cells
    da_cells: list[dict[str, Any]] = []
    for s in sft_seeds:
        for r in rollout_seeds:
            ra = _extract_run_row(cross_manifests[(s, r, "A")])
            rd = _extract_run_row(cross_manifests[(s, r, "D")])
            da_cells.append(
                {
                    "sft_seed": s,
                    "rollout_seed": r,
                    "delta_ood_strict": round(
                        rd["ood_strict_success"] - ra["ood_strict_success"], 4
                    ),
                    "delta_ood_call": round(rd["ood_correct_call"] - ra["ood_correct_call"], 4),
                    "delta_ood_fc": round(rd["ood_false_call"] - ra["ood_false_call"], 4),
                    "delta_id_strict": round(rd["id_strict_success"] - ra["id_strict_success"], 4),
                }
            )

    exp1_sft = {
        arm: [_extract_run_row(cross_manifests[(s, 101, arm)]) for s in sft_seeds]
        for arm in cross_arms
    }
    exp2_rollout = {
        f"sft{s}_arm{arm}": [_extract_run_row(cross_manifests[(s, r, arm)]) for r in rollout_seeds]
        for s in sft_seeds
        for arm in cross_arms
    }
    exp3_order = {
        f"sft{s}_arm{arm}": [
            _extract_run_row(order_manifests[(s, arm, o)]) for o in (0, 1, 2)
        ]
        for s, arm in exp3_targets
    }
    exp3_prompt_set = {
        f"sft{s}_arm{arm}": [
            _extract_run_row(prompt_set_manifests[(s, arm, p)]) for p in (42, 100, 200)
        ]
        for s, arm in exp3_targets
    }

    summary = {
        "suite": "v2_1_2_causal_decoupled",
        "dataset_digest": data_digest,
        "env": env_info,
        "total_wall_seconds": round(time.perf_counter() - t_all0, 2),
        "sft_baselines": sft_rows,
        "exp1_sft_init_effect": exp1_sft,
        "exp2_rollout_randomness_effect": exp2_rollout,
        "exp3a_input_order_effect": exp3_order,
        "exp3b_prompt_set_effect": exp3_prompt_set,
        "exp4_cross_3x3x2_rows": cross_rows,
        "exp4_d_minus_a_cells": da_cells,
        "exp4_variance_decomposition": variance_decomp,
    }
    _write_json(causal_root / "causal_summary.json", summary)
    print(f"\n=== Completed v2.1.2 CAUSAL suite -> {causal_root / 'causal_summary.json'} ===")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VeriRL v2.1.0 resumable experiment suite.")
    parser.add_argument(
        "--suite",
        choices=["determinism", "causal", "all"],
        required=True,
    )
    parser.add_argument(
        "--mode-filter",
        choices=["all", "default", "det"],
        default="all",
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--data-dir", default="runs/v2/data_frozen")
    parser.add_argument("--v2-formal-dir", default="runs/v2/formal")
    parser.add_argument("--out-root", default="runs/v2_1")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    v2_formal_dir = Path(args.v2_formal_dir)
    out_root = Path(args.out_root)

    if args.suite in ("determinism", "all"):
        run_determinism_suite(
            model_name=args.model,
            data_dir=data_dir,
            v2_formal_dir=v2_formal_dir,
            out_root=out_root,
            mode_filter=args.mode_filter,
            force=args.force,
        )
    if args.suite in ("causal", "all"):
        run_causal_suite(
            model_name=args.model,
            data_dir=data_dir,
            out_root=out_root,
            force=args.force,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
