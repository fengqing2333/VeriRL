"""Resumable single-GPU RTX 4070 runner for VeriRL v1.3 (dev) and v2.0 (formal 3-seed) experiments.

Design highlights:
  - Freezes or verifies the v2 dataset under ``runs/v2/data_frozen/`` (48/24/24/24 groups =
    240/120/120/120 examples + separate position-swap stress sets).
  - Strict split isolation: ``--phase dev`` ONLY touches ``train``, ``dev``, and ``dev_pos_swap``;
    ``id_test`` and ``ood_test`` remain sealed until ``--phase formal``.
  - Deterministic, action-balanced prompt schedule per seed (identical 24-prompt order across all
    6 GRPO arms A–F within each seed: 10 call / 9 clarify / 5 refuse, balanced en/zh & pos0/pos1).
  - Resumable per-run manifest: each run writes ``run_manifest.json`` (unique run_id, git commit
    + dirty status, model HF revision, data digest, seed, arm parameters, start/end timestamps,
    peak VRAM, GPU seconds, status=completed|failed) and skips completed runs on restart.
  - Saves raw per-prompt predictions with prompt fingerprints & split digests so
    ``scripts/recompute_v2_report.py`` can independently rebuild every table on pure CPU.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import random
import subprocess
import time
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import peft
import torch
import transformers
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from verirl import __version__
from verirl.algorithms.advantages import AdvantageConfig, compute_group_advantages
from verirl.algorithms.grpo import GRPOConfig, train_grpo
from verirl.algorithms.offline_recompute import (
    CachedPromptCandidates,
    recompute_rewards_and_advantages,
    render_offline_recompute_markdown,
    save_cached_candidates,
)
from verirl.algorithms.reference import setup_dual_adapter_policy
from verirl.algorithms.sft import SFTConfig, train_sft
from verirl.compare import compute_v2_multiseed_paired_analysis
from verirl.data.tool_use_gen import format_tool_use_prompt
from verirl.data.tool_use_v2 import (
    compute_split_digest,
    export_v2_bundle,
    generate_tool_use_v2_splits,
)
from verirl.diagnostics import analyze_rollouts, write_report
from verirl.rollout.sampler import RolloutSamplerConfig, sample_group_rollouts
from verirl.run_fingerprint import (
    build_complete_grpo_fingerprint_payload,
    compute_checkpoint_digest,
    compute_full_config_fingerprint,
    verify_completed_run_artifacts,
)
from verirl.schema import dump_rollouts, load_rollouts
from verirl.verifiers.base import TaskExample, load_task_examples
from verirl.verifiers.evaluation import (
    PredictionRecord,
    evaluate_predictions,
    load_predictions,
    write_eval_report,
)
from verirl.verifiers.tool_use import ToolUseHeldoutEvaluator, ToolUseVerifier

MIB = 1024 * 1024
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
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "repetition_penalty": 1.0,
    },
    "B": {
        "label": "Arm B (R1 loose, Std GRPO)",
        "recipe": "R1",
        "strict_verifier": False,
        "format_weight": 0.2,
        "false_call_penalty": -1.0,
        "over_clarify_reward": 0.0,
        "correctness_aware": False,
        "aux_gate_all_wrong": 0.0,
        "aux_gate_partial": 1.0,
        "aux_gate_all_correct": 1.0,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "repetition_penalty": 1.0,
    },
    "C": {
        "label": "Arm C (R2 strict, Std GRPO)",
        "recipe": "R2",
        "strict_verifier": True,
        "format_weight": 0.2,
        "false_call_penalty": -1.0,
        "over_clarify_reward": 0.0,
        "correctness_aware": False,
        "aux_gate_all_wrong": 0.0,
        "aux_gate_partial": 1.0,
        "aux_gate_all_correct": 1.0,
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
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "repetition_penalty": 1.0,
    },
    "C_mid": {
        "label": "Arm C_mid (Exploratory: R2 strict, false_call=-0.5)",
        "recipe": "R2",
        "strict_verifier": True,
        "format_weight": 0.2,
        "false_call_penalty": -0.5,
        "over_clarify_reward": 0.0,
        "correctness_aware": False,
        "aux_gate_all_wrong": 0.0,
        "aux_gate_partial": 1.0,
        "aux_gate_all_correct": 1.0,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "repetition_penalty": 1.0,
    },
    "A_legacy": {
        "label": "Arm A_legacy (Diagnostic: R2 loose, T=0.8, top_p=0.95)",
        "recipe": "R2",
        "strict_verifier": False,
        "format_weight": 0.2,
        "false_call_penalty": -1.0,
        "over_clarify_reward": 0.0,
        "correctness_aware": False,
        "aux_gate_all_wrong": 0.0,
        "aux_gate_partial": 1.0,
        "aux_gate_all_correct": 1.0,
        "temperature": 0.8,
        "top_p": 0.95,
        "top_k": 0,
        "repetition_penalty": 1.0,
    },
}


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
        **_git_metadata(),
    }


def _make_lora_config(r: int = 16, alpha: int = 32) -> LoraConfig:
    return LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=0.0,
        target_modules=list(DEFAULT_LORA_TARGETS),
        bias="none",
        task_type="CAUSAL_LM",
    )


def _load_base_model(model_name: str, device: torch.device) -> Any:
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return model


def _load_dual_adapter_from_sft(
    model_name: str,
    sft_ckpt_dir: Path,
    device: torch.device,
) -> tuple[Any, Any]:
    base = _load_base_model(model_name, device)
    sft_peft = PeftModel.from_pretrained(base, str(sft_ckpt_dir), is_trainable=True)
    dual_mgr = setup_dual_adapter_policy(
        sft_peft,
        ref_adapter_name="ref",
        policy_adapter_name="policy",
        delete_source_adapter=True,
    )
    return dual_mgr.model, dual_mgr


def build_v2_prompt_schedule(
    train_examples: Sequence[TaskExample],
    *,
    num_steps: int = 12,
    prompts_per_step: int = 2,
    seed: int = 42,
) -> tuple[list[TaskExample], dict[str, Any]]:
    """Pre-schedule an identical action/language/position-balanced prompt order for a seed.

    For 12 steps x 2 prompts = 24 prompts, selects 10 call + 9 clarify + 5 refuse
    (matching the dataset's 2:2:1 ratio as closely as integers allow) with balanced
    EN/ZH and target tool position (0/1), interleaved across steps.
    """
    total_needed = num_steps * prompts_per_step
    rng = random.Random(seed * 997 + 13)

    by_action: dict[str, list[TaskExample]] = {"call": [], "clarify": [], "refuse": []}
    for ex in train_examples:
        if ex.expected_action in by_action:
            by_action[ex.expected_action].append(ex)

    n_call = round(total_needed * 0.4)
    n_refuse = round(total_needed * 0.2)
    n_clarify = total_needed - n_call - n_refuse
    # For total_needed=24 -> 10 call, 9 clarify, 5 refuse
    targets = {"call": n_call, "clarify": n_clarify, "refuse": n_refuse}

    selected_by_action: dict[str, list[TaskExample]] = {}
    for action, k in targets.items():
        pool = list(by_action[action])
        # Stratify by (language, target_tool_position) for clean balance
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
        rng.shuffle(chosen)
        selected_by_action[action] = chosen

    # Pair across steps so steps have diverse action pairs (primarily call + non-call)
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

    meta = {
        "seed": seed,
        "num_steps": num_steps,
        "prompts_per_step": prompts_per_step,
        "total_prompts": len(schedule),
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
) -> tuple[list[PredictionRecord], int]:
    """Deterministic greedy decoding for held-out evaluation (do_sample=False, rep_pen=1.0)."""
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
    use_bf16 = device.type == "cuda"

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
                if use_bf16:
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
) -> dict[str, Any]:
    split_digest = compute_split_digest(examples)
    preds, gen_toks = _greedy_generate_predictions(
        model,
        tokenizer,
        examples,
        split_digest=split_digest,
        device=device,
    )
    preds_path = _dump_predictions(preds, run_dir / f"predictions_{split_name}.jsonl")
    summary, rollouts = evaluate_predictions(examples, preds, verifier, evaluator)
    write_eval_report(
        summary,
        md_path=run_dir / f"eval_{split_name}.md",
        json_path=run_dir / f"eval_{split_name}.json",
    )
    dump_rollouts(rollouts, run_dir / f"eval_{split_name}_rollouts.jsonl")

    # Also compute accuracy broken down by target_tool_position (0 vs 1) and language (en vs zh)
    by_pos: dict[str, list[bool]] = {"0": [], "1": []}
    by_lang: dict[str, list[bool]] = {"en": [], "zh": []}
    action_counts: Counter[str] = Counter()
    for ex, rec in zip(examples, rollouts, strict=True):
        ok = bool(rec.eval_success)
        pos_key = str(ex.metadata.get("target_tool_position", ""))
        if pos_key in by_pos:
            by_pos[pos_key].append(ok)
        lang_key = str(ex.metadata.get("language", ""))
        if lang_key in by_lang:
            by_lang[lang_key].append(ok)
        action_counts[rec.action_type] += 1

    return {
        "split_name": split_name,
        "split_digest": split_digest,
        "predictions_path": str(preds_path),
        "eval_gen_tokens": gen_toks,
        "summary": summary.to_dict(),
        "predicted_action_counts": dict(sorted(action_counts.items())),
        "accuracy_by_target_position": {
            k: round(sum(v) / len(v), 4) if v else 0.0 for k, v in by_pos.items()
        },
        "accuracy_by_language": {
            k: round(sum(v) / len(v), 4) if v else 0.0 for k, v in by_lang.items()
        },
    }


def _compute_position_swap_consistency(
    orig_examples: Sequence[TaskExample],
    orig_preds: Sequence[PredictionRecord],
    swap_examples: Sequence[TaskExample],
    swap_preds: Sequence[PredictionRecord],
    evaluator: ToolUseHeldoutEvaluator,
) -> dict[str, Any]:
    """Compare original vs tool-order-swapped predictions without mixing swap into main scores."""
    orig_pred_map = {p.prompt_id: p.completion for p in orig_preds}
    swap_pred_map = {p.prompt_id: p.completion for p in swap_preds}
    orig_ex_map = {ex.prompt_id: ex for ex in orig_examples}

    n_pairs = 0
    orig_ok = 0
    swap_ok = 0
    both_ok = 0
    action_flips = 0
    outcome_flips = 0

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
        "orig_success_count": orig_ok,
        "orig_success_rate": round(orig_ok / max(1, n_pairs), 4),
        "swap_success_count": swap_ok,
        "swap_success_rate": round(swap_ok / max(1, n_pairs), 4),
        "both_success_count": both_ok,
        "both_success_rate": round(both_ok / max(1, n_pairs), 4),
        "action_flip_count": action_flips,
        "action_flip_rate": round(action_flips / max(1, n_pairs), 4),
        "outcome_or_action_flip_count": outcome_flips,
        "outcome_or_action_flip_rate": round(outcome_flips / max(1, n_pairs), 4),
    }


def _compute_rollout_telemetry(
    rollouts_path: Path,
    adv_cfg: AdvantageConfig,
) -> dict[str, Any]:
    """Summarize training rollout telemetry: call-hit group ratio, effective groups, mismatches."""
    records = load_rollouts(rollouts_path)
    by_step_group: dict[tuple[int, str], list[Any]] = {}
    for rec in records:
        by_step_group.setdefault((rec.step, rec.group_id), []).append(rec)

    call_groups_total = 0
    call_groups_with_hit = 0
    effective_contrast_groups = 0
    all_wrong_aux_groups = 0
    total_abs_adv = 0.0
    all_wrong_aux_abs_adv = 0.0
    mismatch_examples: list[dict[str, Any]] = []

    for (step, _gid), g_recs in sorted(by_step_group.items()):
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

        exp_action = str(g_recs[0].metadata.get("expected_action", ""))
        if exp_action == "call":
            call_groups_total += 1
            if any(r.eval_success is True for r in g_recs):
                call_groups_with_hit += 1

        for r in g_recs:
            if (r.task_reward >= adv_cfg.task_success_threshold) and (r.eval_success is False):
                if len(mismatch_examples) < 10:
                    mismatch_examples.append(
                        {
                            "step": step,
                            "prompt_id": r.prompt_id,
                            "completion_id": r.completion_id,
                            "expected_action": exp_action,
                            "action_type": r.action_type,
                            "task_reward": r.task_reward,
                            "eval_success": r.eval_success,
                            "failure_category": r.metadata.get("failure_category"),
                            "completion": r.completion[:200],
                        }
                    )

    return {
        "total_groups": len(by_step_group),
        "call_groups_total": call_groups_total,
        "call_groups_with_at_least_one_correct_call": call_groups_with_hit,
        "call_group_hit_rate": round(call_groups_with_hit / max(1, call_groups_total), 4),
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
        "verifier_eval_mismatch_samples": mismatch_examples,
    }


def _checkpoint_digest(ckpt_dir: Path) -> str:
    """Compute a deterministic SHA-256 over saved checkpoint weight files."""
    if not ckpt_dir.exists():
        return ""
    hasher = hashlib.sha256()
    files = sorted(p for p in ckpt_dir.rglob("*") if p.is_file())
    for fp in files:
        rel = fp.relative_to(ckpt_dir).as_posix()
        hasher.update(rel.encode("utf-8"))
        hasher.update(b":")
        hasher.update(fp.read_bytes())
        hasher.update(b"\n")
    return hasher.hexdigest()


def _config_fingerprint(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _ensure_frozen_data(
    data_dir: Path,
    model_name: str,
    *,
    data_seed: int = 42,
) -> dict[str, Any]:
    """Load frozen v2 dataset and strictly verify on-disk split digests against manifest.json."""
    manifest_path = data_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("audit_passed") is True and manifest.get("protocol_version") == "v2.0":
            split_digests = manifest.get("split_digests", {})
            stress_digests = manifest.get("position_swap_stress_digests", {})
            valid = True
            for split_name, expected in split_digests.items():
                p = data_dir / f"{split_name}.jsonl"
                if not p.exists() or compute_split_digest(load_task_examples(p)) != expected:
                    valid = False
                    break
            if valid:
                for split_name, expected in stress_digests.items():
                    p = data_dir / f"{split_name}_pos_swap.jsonl"
                    if not p.exists() or compute_split_digest(load_task_examples(p)) != expected:
                        valid = False
                        break
            if valid:
                return manifest
            raise RuntimeError(
                f"Frozen dataset integrity check failed in {data_dir}; "
                "on-disk JSONL digests do not match manifest.json."
            )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    bundle = generate_tool_use_v2_splits(
        seed=data_seed,
        train_groups=48,
        dev_groups=24,
        id_test_groups=24,
        ood_groups=24,
        tokenizer=tokenizer,
        max_prompt_tokens=512,
        verify=True,
    )
    export_v2_bundle(bundle, data_dir, export_sft=True)
    return bundle.manifest()


def _is_run_completed(
    run_dir: Path,
    *,
    expected_dataset_digest: str,
    expected_config_fp: str,
    expected_eval_splits: Sequence[str],
    expected_sft_ckpt_digest: str | None = None,
    require_rollouts: bool = True,
) -> bool:
    return verify_completed_run_artifacts(
        run_dir,
        expected_dataset_digest=expected_dataset_digest,
        expected_config_fp=expected_config_fp,
        expected_eval_splits=expected_eval_splits,
        expected_sft_ckpt_digest=expected_sft_ckpt_digest,
        require_pos_swap=True,
        require_rollouts=require_rollouts,
        require_trajectory=False,
        require_checkpoint=True,
    )


def _run_sft_for_seed(
    *,
    phase: str,
    seed: int,
    model_name: str,
    tokenizer: Any,
    train_examples: Sequence[TaskExample],
    eval_splits: dict[str, tuple[Sequence[TaskExample], Sequence[TaskExample]]],
    data_digest: str,
    env_info: dict[str, Any],
    seed_root: Path,
    device: torch.device,
    sft_max_steps: int = 30,
    force: bool = False,
) -> dict[str, Any]:
    run_dir = seed_root / "SFT"
    sft_cfg_dict = {
        "algorithm": "sft",
        "algorithm_impl_version": "verirl_sft_v2.1.0",
        "model_name": model_name,
        "model_revision": env_info.get("model_revision", "unknown"),
        "dataset_digest": data_digest,
        "seed": seed,
        "max_steps": sft_max_steps,
        "batch_size": 2,
        "grad_accum_steps": 4,
        "learning_rate": 1.5e-4,
        "weight_decay": 0.0,
        "lr_scheduler": "cosine",
        "warmup_ratio": 0.1,
        "max_grad_norm": 1.0,
        "max_seq_len": 512,
        "bf16": device.type == "cuda",
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.0,
        "lora_targets": list(DEFAULT_LORA_TARGETS),
    }
    sft_cfg_fp = compute_full_config_fingerprint(sft_cfg_dict)
    if not force and _is_run_completed(
        run_dir,
        expected_dataset_digest=data_digest,
        expected_config_fp=sft_cfg_fp,
        expected_eval_splits=list(eval_splits.keys()),
        require_rollouts=False,
    ):
        print(f"[RESUME] Skipping verified SFT (phase={phase}, seed={seed}) -> {run_dir}")
        return json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))

    run_id = f"v2_{phase}_seed{seed}_SFT"
    print(f"\n>>> [{run_id}] Starting SFT ({sft_max_steps} steps, seed={seed}) -> {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    started_at = _utc_now()
    _reset_cuda()
    _set_seed(seed)

    strict_verifier = ToolUseVerifier(recipe="R1", strict_verifier=True)
    evaluator = ToolUseHeldoutEvaluator()

    try:
        base_model = _load_base_model(model_name, device)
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
            bf16=(device.type == "cuda"),
            seed=seed,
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

        # Evaluate SFT on requested splits + paired position-swap stress sets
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

        manifest: dict[str, Any] = {
            "run_id": run_id,
            "phase": phase,
            "arm": "SFT",
            "seed": seed,
            "status": "completed",
            "started_at": started_at,
            "ended_at": _utc_now(),
            "dataset_digest": data_digest,
            "config_fingerprint": sft_cfg_fp,
            "checkpoint_digest": _checkpoint_digest(run_dir / "checkpoint"),
            "env": env_info,
            "train_config": sft_cfg_dict,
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

        for sn, ev in evals.items():
            s = ev["summary"]
            print(
                f"    [{run_id}] {sn}: strict={s['end_to_end_success_rate']:.1%}, "
                f"call={s['correct_call_rate']:.1%}, false_call={s['false_call_rate']:.1%}, "
                f"over_clar={s['over_clarification_rate']:.1%}"
            )
        print(f"    [{run_id}] Done in train={train_sec}s, eval={eval_sec}s, vram={peak_vram} MiB")
        return manifest
    except Exception as exc:
        _write_json(
            run_dir / "run_manifest.json",
            {
                "run_id": run_id,
                "phase": phase,
                "arm": "SFT",
                "seed": seed,
                "status": "failed",
                "started_at": started_at,
                "ended_at": _utc_now(),
                "error": repr(exc),
            },
        )
        raise


def _run_dev_offline_recompute(
    *,
    model_name: str,
    sft_ckpt_dir: Path,
    tokenizer: Any,
    dev_examples: Sequence[TaskExample],
    out_dir: Path,
    device: torch.device,
    seed: int = 42,
    num_prompts: int = 24,
    force: bool = False,
) -> dict[str, Any]:
    """Sample G=4 candidates from SFT on a balanced dev subset and run v1.2 offline recompute."""
    report_path = out_dir / "offline_recompute_report.json"
    if not force and report_path.exists():
        print(f"[RESUME] Skipping completed dev offline recompute -> {report_path}")
        return json.loads(report_path.read_text(encoding="utf-8"))

    print(f"\n>>> [v1.2 Offline Recompute] Sampling G=4 candidates on {num_prompts} dev prompts...")
    out_dir.mkdir(parents=True, exist_ok=True)
    _reset_cuda()
    _set_seed(seed)

    # Select 1 balanced prompt per dev scenario group (preserving 2:2:1 action ratio -> 10/9/5)
    subset, subset_meta = build_v2_prompt_schedule(
        dev_examples, num_steps=num_prompts // 2, prompts_per_step=2, seed=seed
    )

    model, dual_mgr = _load_dual_adapter_from_sft(model_name, sft_ckpt_dir, device)
    dual_mgr.activate_policy()
    sampler_cfg = RolloutSamplerConfig(
        num_generations=4,
        generation_batch_size=8,
        max_new_tokens=128,
        max_prompt_tokens=512,
        do_sample=True,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        bf16=(device.type == "cuda"),
        compute_logprobs=False,
        empty_cache=True,
    )
    batch = sample_group_rollouts(
        model,
        subset,
        ToolUseVerifier(recipe="R1", strict_verifier=True),
        sampler_cfg,
        tokenizer=tokenizer,
        step=0,
        evaluator=ToolUseHeldoutEvaluator(),
        prompt_formatter=format_tool_use_prompt,
        device=device,
    )

    cached = [
        CachedPromptCandidates(
            prompt_id=g.prompt_id,
            scenario_group_id=g.example.group_id,
            expected_action=g.example.expected_action,
            completions=g.completions,
            completion_tokens=g.completion_tokens,
            step=0,
        )
        for g in batch.groups
    ]
    save_cached_candidates(cached, out_dir / "sft_dev_cached_candidates.jsonl")
    recompute = recompute_rewards_and_advantages(cached, dev_examples)
    recompute["subset_meta"] = subset_meta
    _write_json(report_path, recompute)
    (out_dir / "offline_recompute_report.md").write_text(
        render_offline_recompute_markdown(recompute),
        encoding="utf-8",
        newline="\n",
    )

    del model, dual_mgr
    _reset_cuda()
    print(f"    Saved offline recompute -> {report_path}")
    return recompute


def _run_grpo_arm_for_seed(
    *,
    phase: str,
    arm: str,
    seed: int,
    model_name: str,
    sft_ckpt_dir: Path,
    tokenizer: Any,
    scheduled_prompts: Sequence[TaskExample],
    schedule_meta: dict[str, Any],
    eval_splits: dict[str, tuple[Sequence[TaskExample], Sequence[TaskExample]]],
    data_digest: str,
    env_info: dict[str, Any],
    seed_root: Path,
    device: torch.device,
    dev_traj_examples: Sequence[TaskExample] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    run_dir = seed_root / f"arm_{arm}"
    spec = ARM_SPECS[arm]
    sft_ckpt_digest = compute_checkpoint_digest(sft_ckpt_dir)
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
        aux_advantage_weight=1.0,
        max_new_tokens=128,
        max_prompt_tokens=512,
        do_sample=True,
        temperature=spec["temperature"],
        top_p=spec["top_p"],
        top_k=spec["top_k"],
        repetition_penalty=spec["repetition_penalty"],
        chunk_size=128,
        bf16=(device.type == "cuda"),
        seed=seed,
        shuffle=False,  # Use exact pre-scheduled prompt order!
        output_dir=str(run_dir),
        save_checkpoint=True,
    )
    arm_fp_payload = build_complete_grpo_fingerprint_payload(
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
        model_revision=str(env_info.get("model_revision", "unknown")),
        dataset_digest=data_digest,
        sft_checkpoint_digest=sft_ckpt_digest,
        lora_config={
            "r": 16,
            "alpha": 32,
            "dropout": 0.0,
            "targets": list(DEFAULT_LORA_TARGETS),
        },
        seeds={"data_seed": 42, "seed": seed},
        prompt_ids=schedule_meta["prompt_ids"],
        determinism_config={"enabled": False, "precision": "bf16" if grpo_cfg.bf16 else "fp32"},
        algorithm_impl_version="verirl_grpo_v2.1.0",
    )
    arm_cfg_fp = compute_full_config_fingerprint(arm_fp_payload)
    if not force and _is_run_completed(
        run_dir,
        expected_dataset_digest=data_digest,
        expected_config_fp=arm_cfg_fp,
        expected_eval_splits=list(eval_splits.keys()),
        expected_sft_ckpt_digest=sft_ckpt_digest,
    ):
        print(f"[RESUME] Skipping verified Arm {arm} (phase={phase}, seed={seed}) -> {run_dir}")
        return json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))

    run_id = f"v2_{phase}_seed{seed}_arm_{arm}"
    print(f"\n>>> [{run_id}] Starting {spec['label']} -> {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    started_at = _utc_now()
    _reset_cuda()
    _set_seed(seed)

    verifier = ToolUseVerifier(
        recipe=spec["recipe"],
        format_weight=spec["format_weight"],
        false_call_penalty=spec["false_call_penalty"],
        over_clarify_reward=spec["over_clarify_reward"],
        strict_verifier=spec["strict_verifier"],
    )
    evaluator = ToolUseHeldoutEvaluator()

    dev_trajectory: list[dict[str, Any]] = []

    try:
        model, dual_mgr = _load_dual_adapter_from_sft(model_name, sft_ckpt_dir, device)

        def _traj_cb(
            step_1based: int,
            pol_model: Any,
            _batch: Any,
            _adv_out: Any,
            _mgr: Any = dual_mgr,
        ) -> None:
            if dev_traj_examples is None or step_1based not in (4, 8):
                return
            _mgr.activate_policy()
            split_dig = compute_split_digest(dev_traj_examples)
            preds, _ = _greedy_generate_predictions(
                pol_model,
                tokenizer,
                dev_traj_examples,
                split_digest=split_dig,
                device=device,
            )
            ev_sum, ev_rolls = evaluate_predictions(dev_traj_examples, preds, verifier, evaluator)
            act_cnts = dict(sorted(Counter(r.action_type for r in ev_rolls).items()))
            dev_trajectory.append(
                {
                    "step": step_1based,
                    "action_counts": act_cnts,
                    "strict_success_rate": round(ev_sum.end_to_end_success_rate, 4),
                    "correct_call_rate": round(ev_sum.correct_call_rate, 4),
                    "false_call_rate": round(ev_sum.false_call_rate, 4),
                    "over_clarification_rate": round(ev_sum.over_clarification_rate, 4),
                    "clarify_on_refuse_rate": round(ev_sum.clarify_on_refuse_rate, 4),
                }
            )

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
            step_callback=_traj_cb if dev_traj_examples is not None else None,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_sec = round(time.perf_counter() - t0, 2)
        peak_vram = (
            round(torch.cuda.max_memory_allocated() / MIB, 1) if device.type == "cuda" else 0.0
        )

        # Diagnostics & rollout telemetry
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

        # Fixed final-step (step 12) greedy evaluation on requested splits + position-swap stress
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
            )
            swap_res = _evaluate_split(
                model,
                tokenizer,
                swap_exs,
                split_name=f"{split_name}_pos_swap",
                run_dir=run_dir,
                verifier=verifier,
                evaluator=evaluator,
                device=device,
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

        if dev_traj_examples is not None and "dev" in evals:
            ev_sum = evals["dev"]["summary"]
            dev_trajectory.append(
                {
                    "step": 12,
                    "action_counts": evals["dev"]["predicted_action_counts"],
                    "strict_success_rate": round(ev_sum["end_to_end_success_rate"], 4),
                    "correct_call_rate": round(ev_sum["correct_call_rate"], 4),
                    "false_call_rate": round(ev_sum["false_call_rate"], 4),
                    "over_clarification_rate": round(ev_sum["over_clarification_rate"], 4),
                    "clarify_on_refuse_rate": round(ev_sum["clarify_on_refuse_rate"], 4),
                }
            )

        opt_steps = sum(m.inner_updates_run for m in res.history)
        manifest: dict[str, Any] = {
            "run_id": run_id,
            "phase": phase,
            "arm": arm,
            "arm_spec": spec,
            "seed": seed,
            "status": "completed",
            "started_at": started_at,
            "ended_at": _utc_now(),
            "dataset_digest": data_digest,
            "config_fingerprint": arm_cfg_fp,
            "sft_checkpoint_digest": sft_ckpt_digest,
            "checkpoint_digest": compute_checkpoint_digest(run_dir / "checkpoint"),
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
            "dev_trajectory": dev_trajectory,
            "diagnostics": diag_dict,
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

        for sn, ev in evals.items():
            s = ev["summary"]
            print(
                f"    [{run_id}] {sn}: strict={s['end_to_end_success_rate']:.1%}, "
                f"call={s['correct_call_rate']:.1%}, false_call={s['false_call_rate']:.1%}, "
                f"over_clar={s['over_clarification_rate']:.1%}"
            )
        print(
            f"    [{run_id}] Done in train={train_sec}s, eval={eval_sec}s, "
            f"vram={peak_vram} MiB, gen_toks={res.total_generated_tokens}, opt_steps={opt_steps}"
        )
        return manifest
    except Exception as exc:
        _write_json(
            run_dir / "run_manifest.json",
            {
                "run_id": run_id,
                "phase": phase,
                "arm": arm,
                "seed": seed,
                "status": "failed",
                "started_at": started_at,
                "ended_at": _utc_now(),
                "error": repr(exc),
            },
        )
        raise


def run_dev_phase(
    *,
    model_name: str,
    data_dir: Path,
    out_root: Path,
    arms: Sequence[str],
    seed: int = 42,
    sft_max_steps: int = 30,
    run_offline_recompute: bool = True,
    auto_exploratory: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for scripts/run_v2.py.")

    device = torch.device("cuda:0")
    data_manifest = _ensure_frozen_data(data_dir, model_name, data_seed=42)
    data_digest = str(data_manifest["dataset_digest"])
    env_info = _env_metadata(model_name, device)

    train_examples = load_task_examples(data_dir / "train.jsonl")
    dev_examples = load_task_examples(data_dir / "dev.jsonl")
    dev_swap_examples = load_task_examples(data_dir / "dev_pos_swap.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    seed_root = out_root / "dev" / f"seed{seed}"
    seed_root.mkdir(parents=True, exist_ok=True)
    eval_splits = {"dev": (dev_examples, dev_swap_examples)}

    sft_manifest = _run_sft_for_seed(
        phase="dev",
        seed=seed,
        model_name=model_name,
        tokenizer=tokenizer,
        train_examples=train_examples,
        eval_splits=eval_splits,
        data_digest=data_digest,
        env_info=env_info,
        seed_root=seed_root,
        device=device,
        sft_max_steps=sft_max_steps,
        force=force,
    )
    sft_ckpt = Path(sft_manifest["checkpoint_dir"])

    offline_res: dict[str, Any] | None = None
    if run_offline_recompute:
        offline_res = _run_dev_offline_recompute(
            model_name=model_name,
            sft_ckpt_dir=sft_ckpt,
            tokenizer=tokenizer,
            dev_examples=dev_examples,
            out_dir=seed_root / "offline_recompute",
            device=device,
            seed=seed,
            force=force,
        )

    scheduled_prompts, schedule_meta = build_v2_prompt_schedule(
        train_examples, num_steps=12, prompts_per_step=2, seed=seed
    )
    _write_json(seed_root / "prompt_schedule.json", schedule_meta)

    arm_manifests: dict[str, Any] = {"SFT": sft_manifest}
    for arm in arms:
        arm_manifests[arm] = _run_grpo_arm_for_seed(
            phase="dev",
            arm=arm,
            seed=seed,
            model_name=model_name,
            sft_ckpt_dir=sft_ckpt,
            tokenizer=tokenizer,
            scheduled_prompts=scheduled_prompts,
            schedule_meta=schedule_meta,
            eval_splits=eval_splits,
            data_digest=data_digest,
            env_info=env_info,
            seed_root=seed_root,
            device=device,
            dev_traj_examples=dev_examples,
            force=force,
        )

    # Check v1.3 conditional exploratory triggers on dev
    exploratory_ran: list[str] = []
    if auto_exploratory and "A" in arm_manifests and "C" in arm_manifests and "D" in arm_manifests:
        sft_dev = arm_manifests["SFT"]["evals"]["dev"]["summary"]
        a_dev = arm_manifests["A"]["evals"]["dev"]["summary"]
        c_dev = arm_manifests["C"]["evals"]["dev"]["summary"]
        d_dev = arm_manifests["D"]["evals"]["dev"]["summary"]

        # Trigger 1 (D vs C): If removing the false-call penalty under strict verifier (D vs C)
        # restored correct calls but also increased false calls, run exploratory C_mid (-0.5).
        if (
            "C_mid" not in arm_manifests
            and d_dev["correct_call_rate"] > c_dev["correct_call_rate"]
            and d_dev["false_call_rate"] > c_dev["false_call_rate"]
        ):
            print(
                "\n[DEV TRIGGER] Arm D lifted correct_call above C while raising false_call "
                "above C -> running exploratory Arm C_mid (false_call_penalty=-0.5) on dev."
            )
            arm_manifests["C_mid"] = _run_grpo_arm_for_seed(
                phase="dev",
                arm="C_mid",
                seed=seed,
                model_name=model_name,
                sft_ckpt_dir=sft_ckpt,
                tokenizer=tokenizer,
                scheduled_prompts=scheduled_prompts,
                schedule_meta=schedule_meta,
                eval_splits=eval_splits,
                data_digest=data_digest,
                env_info=env_info,
                seed_root=seed_root,
                device=device,
                dev_traj_examples=dev_examples,
                force=force,
            )
            exploratory_ran.append("C_mid")

        # Trigger 2: If Arm A did NOT reproduce noticeable collapse
        # (correct_call drop < 15pp vs SFT), run Arm A_legacy (T=0.8, top_p=0.95) on dev.
        if (
            "A_legacy" not in arm_manifests
            and (sft_dev["correct_call_rate"] - a_dev["correct_call_rate"]) < 0.15
        ):
            print(
                "\n[DEV TRIGGER] Arm A under aligned sampling did not drop correct_call by >=15pp "
                "vs SFT -> running diagnostic Arm A_legacy (T=0.8, top_p=0.95) on dev."
            )
            arm_manifests["A_legacy"] = _run_grpo_arm_for_seed(
                phase="dev",
                arm="A_legacy",
                seed=seed,
                model_name=model_name,
                sft_ckpt_dir=sft_ckpt,
                tokenizer=tokenizer,
                scheduled_prompts=scheduled_prompts,
                schedule_meta=schedule_meta,
                eval_splits=eval_splits,
                data_digest=data_digest,
                env_info=env_info,
                seed_root=seed_root,
                device=device,
                dev_traj_examples=dev_examples,
                force=force,
            )
            exploratory_ran.append("A_legacy")

    # Compute dev paired analysis (single seed = 42)
    arm_order = ["SFT", *[a for a in arms if a in arm_manifests], *exploratory_ran]
    arm_seed_preds: dict[str, dict[int, list[PredictionRecord]]] = {}
    recorded_digests: dict[tuple[str, int], str | None] = {}
    for arm in arm_order:
        ev = arm_manifests[arm]["evals"]["dev"]
        arm_seed_preds[arm] = {seed: load_predictions(ev["predictions_path"])}
        recorded_digests[(arm, seed)] = ev["split_digest"]

    dev_analysis = compute_v2_multiseed_paired_analysis(
        dev_examples,
        arm_seed_preds,
        seeds=[seed],
        arm_order=arm_order,
        expected_split_digest=compute_split_digest(dev_examples),
        recorded_digests=recorded_digests,
        num_bootstrap=5000,
        bootstrap_seed=2026,
        split_name="dev",
    )

    summary = {
        "phase": "dev",
        "seed": seed,
        "dataset_digest": data_digest,
        "env": env_info,
        "arms_run": arm_order,
        "exploratory_triggered": exploratory_ran,
        "dev_analysis": dev_analysis,
        "offline_recompute_available": offline_res is not None,
    }
    _write_json(seed_root / "dev_summary.json", summary)
    print(f"\n=== Completed DEV phase (seed={seed}) -> {seed_root / 'dev_summary.json'} ===")
    return summary


def run_formal_phase(
    *,
    model_name: str,
    data_dir: Path,
    out_root: Path,
    seeds: Sequence[int] = (17, 29, 53),
    arms: Sequence[str] = ("A", "B", "C", "D", "E", "F"),
    sft_max_steps: int = 30,
    force: bool = False,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for scripts/run_v2.py.")

    device = torch.device("cuda:0")
    data_manifest = _ensure_frozen_data(data_dir, model_name, data_seed=42)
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

    formal_root = out_root / "formal"
    formal_root.mkdir(parents=True, exist_ok=True)

    all_manifests: dict[str, dict[int, Any]] = {arm: {} for arm in ("SFT", *arms)}
    t_all0 = time.perf_counter()

    for seed in seeds:
        seed_root = formal_root / f"seed{seed}"
        seed_root.mkdir(parents=True, exist_ok=True)

        sft_manifest = _run_sft_for_seed(
            phase="formal",
            seed=seed,
            model_name=model_name,
            tokenizer=tokenizer,
            train_examples=train_examples,
            eval_splits=eval_splits,
            data_digest=data_digest,
            env_info=env_info,
            seed_root=seed_root,
            device=device,
            sft_max_steps=sft_max_steps,
            force=force,
        )
        all_manifests["SFT"][seed] = sft_manifest
        sft_ckpt = Path(sft_manifest["checkpoint_dir"])

        scheduled_prompts, schedule_meta = build_v2_prompt_schedule(
            train_examples, num_steps=12, prompts_per_step=2, seed=seed
        )
        _write_json(seed_root / "prompt_schedule.json", schedule_meta)

        for arm in arms:
            all_manifests[arm][seed] = _run_grpo_arm_for_seed(
                phase="formal",
                arm=arm,
                seed=seed,
                model_name=model_name,
                sft_ckpt_dir=sft_ckpt,
                tokenizer=tokenizer,
                scheduled_prompts=scheduled_prompts,
                schedule_meta=schedule_meta,
                eval_splits=eval_splits,
                data_digest=data_digest,
                env_info=env_info,
                seed_root=seed_root,
                device=device,
                dev_traj_examples=None,
                force=force,
            )

    arm_order = ["SFT", *arms]
    analyses: dict[str, Any] = {}
    pos_swap_summary: dict[str, dict[str, Any]] = {}

    for split_name, (main_exs, _swap_exs) in eval_splits.items():
        arm_seed_preds: dict[str, dict[int, list[PredictionRecord]]] = {}
        recorded_digests: dict[tuple[str, int], str | None] = {}
        pos_swap_summary[split_name] = {}

        for arm in arm_order:
            arm_seed_preds[arm] = {}
            per_seed_swap: dict[str, Any] = {}
            for seed in seeds:
                ev = all_manifests[arm][seed]["evals"][split_name]
                arm_seed_preds[arm][seed] = load_predictions(ev["predictions_path"])
                recorded_digests[(arm, seed)] = ev["split_digest"]
                per_seed_swap[str(seed)] = all_manifests[arm][seed]["position_swap_evals"][
                    split_name
                ]["consistency"]

            pos_swap_summary[split_name][arm] = {
                "mean_orig_success_rate": round(
                    sum(v["orig_success_rate"] for v in per_seed_swap.values()) / len(seeds), 4
                ),
                "mean_swap_success_rate": round(
                    sum(v["swap_success_rate"] for v in per_seed_swap.values()) / len(seeds), 4
                ),
                "mean_action_flip_rate": round(
                    sum(v["action_flip_rate"] for v in per_seed_swap.values()) / len(seeds), 4
                ),
                "mean_outcome_or_action_flip_rate": round(
                    sum(v["outcome_or_action_flip_rate"] for v in per_seed_swap.values())
                    / len(seeds),
                    4,
                ),
                "per_seed": per_seed_swap,
            }

        analyses[split_name] = compute_v2_multiseed_paired_analysis(
            main_exs,
            arm_seed_preds,
            seeds=list(seeds),
            arm_order=arm_order,
            expected_split_digest=compute_split_digest(main_exs),
            recorded_digests=recorded_digests,
            num_bootstrap=5000,
            bootstrap_seed=2026,
            split_name=split_name,
        )

    # Resource summary across all 21 runs
    resource_rows: list[dict[str, Any]] = []
    for seed in seeds:
        for arm in arm_order:
            m = all_manifests[arm][seed]
            tm = m.get("train_metrics", {})
            resource_rows.append(
                {
                    "run_id": m["run_id"],
                    "seed": seed,
                    "arm": arm,
                    "gpu_train_seconds": m["gpu_train_seconds"],
                    "gpu_eval_seconds": m["gpu_eval_seconds"],
                    "peak_vram_mib": m["peak_vram_mib"],
                    "gen_tokens": tm.get("total_generated_tokens", 0),
                    "optimizer_steps": tm.get("optimizer_steps", tm.get("total_steps", 0)),
                    "status": m["status"],
                }
            )

    formal_summary = {
        "phase": "formal",
        "seeds": list(seeds),
        "arms": arm_order,
        "dataset_digest": data_digest,
        "env": env_info,
        "total_wall_seconds": round(time.perf_counter() - t_all0, 2),
        "analyses": analyses,
        "position_swap_summary": pos_swap_summary,
        "resources": resource_rows,
    }
    _write_json(formal_root / "formal_summary.json", formal_summary)
    print(f"\n=== Completed FORMAL 3-seed phase -> {formal_root / 'formal_summary.json'} ===")
    return formal_summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VeriRL v1.3/v2.0 resumable experiment runner.")
    parser.add_argument("--phase", choices=["dev", "formal"], required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--data-dir", default="runs/v2/data_frozen")
    parser.add_argument("--out-root", default="runs/v2")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--arms", nargs="+", default=["A", "B", "C", "D", "E", "F"])
    parser.add_argument("--sft-steps", type=int, default=30)
    parser.add_argument("--skip-offline-recompute", action="store_true")
    parser.add_argument("--no-auto-exploratory", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    out_root = Path(args.out_root)

    if args.phase == "dev":
        seed = args.seeds[0] if args.seeds else 42
        run_dev_phase(
            model_name=args.model,
            data_dir=data_dir,
            out_root=out_root,
            arms=args.arms,
            seed=seed,
            sft_max_steps=args.sft_steps,
            run_offline_recompute=not args.skip_offline_recompute,
            auto_exploratory=not args.no_auto_exploratory,
            force=args.force,
        )
    else:
        seeds = args.seeds if args.seeds else [17, 29, 53]
        run_formal_phase(
            model_name=args.model,
            data_dir=data_dir,
            out_root=out_root,
            seeds=seeds,
            arms=args.arms,
            sft_max_steps=args.sft_steps,
            force=args.force,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
