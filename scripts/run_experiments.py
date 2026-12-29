"""Reproducible RTX 4070 (12GB) runner for VeriRL v0.5 three core experiments.

Runs all 3 controlled experiments on ``Qwen/Qwen2.5-1.5B-Instruct`` (BF16 + LoRA
r=16, alpha=32 + Gradient Checkpointing) with deterministic seed and splits:

  - Experiment 1 (Post-Training Algorithm Comparison):
      Base vs SFT vs SFT + Online DPO vs SFT + Standard GRPO
  - Experiment 2 (Scale Invariance & Correctness-Aware Gating Ablation):
      Standard GRPO vs Dr.GRPO vs Correctness-Aware GRPO (under recipe=R2)
  - Experiment 3 (Low-Level Mechanism Micro-Experiments):
      (3a) Discrete toy distribution k1 vs k3 KL value & gradient verification
      (3b) inner_updates=1 vs 2 vs 4 ratio / clip_frac / KL monitoring on 4070
      (3c) Fine-grained zero-variance group filtering (none vs total vs task)

All raw artifacts are saved under ``runs/experiments_v05/`` (gitignored).
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import random
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import peft
import torch
import transformers
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from verirl.algorithms.advantages import AdvantageConfig, compute_group_advantages
from verirl.algorithms.dpo import (
    DPOConfig,
    PreferencePair,
    build_preference_pairs_from_rollouts,
    train_dpo_on_pairs,
)
from verirl.algorithms.grpo import GRPOConfig, train_grpo
from verirl.algorithms.kl import compare_discrete_kl_gradients
from verirl.algorithms.reference import setup_dual_adapter_policy
from verirl.algorithms.sft import SFTConfig, train_sft
from verirl.compare import compare_runs, write_compare_report
from verirl.data.tool_use_gen import (
    dump_task_examples,
    format_tool_use_prompt,
    generate_tool_use_splits,
)
from verirl.diagnostics import analyze_rollouts, write_report
from verirl.rollout.sampler import RolloutSamplerConfig, sample_group_rollouts
from verirl.schema import dump_rollouts, load_rollouts
from verirl.verifiers.base import TaskExample
from verirl.verifiers.evaluation import (
    PredictionRecord,
    evaluate_predictions,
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
    gradient_checkpointing: bool = True,
) -> Any:
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(device)
    model.config.use_cache = False
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.enable_input_require_grads()
    return model


def _load_rl_dual_adapter_from_sft(
    model_name: str,
    sft_ckpt_dir: Path,
    device: torch.device,
) -> tuple[Any, Any]:
    base = _load_base_model(model_name, device, gradient_checkpointing=True)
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
    batch_size: int = 8,
    max_new_tokens: int = 128,
    max_prompt_tokens: int = 384,
    device: torch.device,
) -> tuple[list[PredictionRecord], int]:
    """Deterministically generate greedy completions for held-out evaluation."""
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

                if use_bf16:
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        gen_ids = model.generate(
                            input_ids=input_ids,
                            attention_mask=attn_mask,
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                            repetition_penalty=1.0,
                            pad_token_id=pad_id,
                            eos_token_id=eos_id,
                            use_cache=True,
                        )
                else:
                    gen_ids = model.generate(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        repetition_penalty=1.0,
                        pad_token_id=pad_id,
                        eos_token_id=eos_id,
                        use_cache=True,
                    )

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


def _evaluate_model_on_splits(
    model: Any,
    tokenizer: Any,
    *,
    val_examples: Sequence[TaskExample],
    ood_examples: Sequence[TaskExample],
    run_dir: Path,
    verifier: ToolUseVerifier,
    evaluator: ToolUseHeldoutEvaluator,
    device: torch.device,
    eval_batch_size: int = 8,
    max_new_tokens: int = 128,
) -> dict[str, Any]:
    """Run greedy held-out eval on both in-domain val and OOD unseen-schema splits."""
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    val_preds, val_toks = _greedy_generate_predictions(
        model,
        tokenizer,
        val_examples,
        batch_size=eval_batch_size,
        max_new_tokens=max_new_tokens,
        device=device,
    )
    val_summary, val_rollouts = evaluate_predictions(val_examples, val_preds, verifier, evaluator)
    write_eval_report(
        val_summary,
        md_path=run_dir / "eval_in_domain.md",
        json_path=run_dir / "eval_in_domain.json",
    )
    dump_rollouts(val_rollouts, run_dir / "eval_in_domain_rollouts.jsonl")

    ood_preds, ood_toks = _greedy_generate_predictions(
        model,
        tokenizer,
        ood_examples,
        batch_size=eval_batch_size,
        max_new_tokens=max_new_tokens,
        device=device,
    )
    ood_summary, ood_rollouts = evaluate_predictions(ood_examples, ood_preds, verifier, evaluator)
    write_eval_report(
        ood_summary,
        md_path=run_dir / "eval_ood.md",
        json_path=run_dir / "eval_ood.json",
    )
    dump_rollouts(ood_rollouts, run_dir / "eval_ood_rollouts.jsonl")

    eval_sec = time.perf_counter() - t0
    return {
        "eval_time_sec": round(eval_sec, 2),
        "val_eval_tokens": val_toks,
        "ood_eval_tokens": ood_toks,
        "eval_in_domain": val_summary.to_dict(),
        "eval_ood": ood_summary.to_dict(),
    }


def _compute_applied_aux_adv_ratio(
    rollouts_path: Path,
    adv_cfg: AdvantageConfig,
) -> dict[str, float]:
    """Compute actual applied all-wrong aux |A_i| share under the arm's own advantage formula."""
    records = load_rollouts(rollouts_path)
    by_step_group: dict[tuple[int, str], list[Any]] = {}
    for rec in records:
        by_step_group.setdefault((rec.step, rec.group_id), []).append(rec)

    total_abs_adv = 0.0
    all_wrong_aux_abs_adv = 0.0
    all_wrong_aux_groups = 0
    total_groups = 0

    for (_step, _gid), g_recs in sorted(by_step_group.items()):
        total_groups += 1
        totals = [r.total_reward for r in g_recs]
        tasks = [r.task_reward for r in g_recs]
        auxs = [r.aux_reward_total for r in g_recs]
        out = compute_group_advantages(totals, adv_cfg, task_rewards=tasks, aux_rewards=auxs)
        g_abs = float(out.advantages.abs().sum().item())
        total_abs_adv += g_abs
        if out.all_wrong_aux_var_groups > 0:
            all_wrong_aux_groups += 1
            all_wrong_aux_abs_adv += g_abs

    ratio = (all_wrong_aux_abs_adv / total_abs_adv) if total_abs_adv > 0.0 else 0.0
    return {
        "applied_total_abs_adv": round(total_abs_adv, 4),
        "applied_all_wrong_aux_abs_adv": round(all_wrong_aux_abs_adv, 4),
        "applied_all_wrong_aux_adv_ratio": round(ratio, 6),
        "all_wrong_aux_var_groups": all_wrong_aux_groups,
        "total_groups": total_groups,
    }


def _run_grpo_arm(
    *,
    name: str,
    model_name: str,
    sft_ckpt_dir: Path,
    tokenizer: Any,
    train_examples: Sequence[TaskExample],
    val_examples: Sequence[TaskExample],
    ood_examples: Sequence[TaskExample],
    verifier: ToolUseVerifier,
    evaluator: ToolUseHeldoutEvaluator,
    grpo_cfg: GRPOConfig,
    run_dir: Path,
    device: torch.device,
    run_eval: bool = True,
) -> dict[str, Any]:
    """Run a single GRPO variant arm from the shared SFT checkpoint with full logging."""
    print(f"\n>>> Running GRPO arm: {name} -> {run_dir}")
    _reset_cuda()
    _set_seed(grpo_cfg.seed)

    model, dual_mgr = _load_rl_dual_adapter_from_sft(model_name, sft_ckpt_dir, device)
    t0 = time.perf_counter()
    res = train_grpo(
        model,
        dual_mgr,
        train_examples,
        verifier,
        grpo_cfg,
        tokenizer=tokenizer,
        evaluator=evaluator,
        prompt_formatter=format_tool_use_prompt,
        device=device,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    gpu_sec = time.perf_counter() - t0
    peak_vram = (
        round(torch.cuda.max_memory_allocated() / MIB, 1) if device.type == "cuda" else 0.0
    )

    # Diagnose rollouts
    diag_dict: dict[str, Any] = {}
    applied_adv_stats: dict[str, Any] = {}
    if res.rollouts_path is not None and Path(res.rollouts_path).exists():
        records = load_rollouts(res.rollouts_path)
        diag = analyze_rollouts(records)
        write_report(
            diag,
            md_path=run_dir / "diagnose.md",
            json_path=run_dir / "diagnose.json",
        )
        diag_dict = diag.to_dict()
        adv_cfg = AdvantageConfig(
            std_norm=grpo_cfg.std_norm,
            length_norm=grpo_cfg.length_norm,
            zero_var_filter=grpo_cfg.zero_var_filter,
            eps=grpo_cfg.advantage_eps,
            task_success_threshold=grpo_cfg.task_success_threshold,
            advantage_clip=grpo_cfg.advantage_clip,
            correctness_aware=grpo_cfg.correctness_aware,
            aux_gate_all_wrong=grpo_cfg.aux_gate_all_wrong,
            aux_gate_partial=grpo_cfg.aux_gate_partial,
            aux_gate_all_correct=grpo_cfg.aux_gate_all_correct,
            aux_advantage_weight=grpo_cfg.aux_advantage_weight,
        )
        applied_adv_stats = _compute_applied_aux_adv_ratio(Path(res.rollouts_path), adv_cfg)

    eval_payload: dict[str, Any] = {}
    if run_eval:
        dual_mgr.activate_policy()
        eval_payload = _evaluate_model_on_splits(
            model,
            tokenizer,
            val_examples=val_examples,
            ood_examples=ood_examples,
            run_dir=run_dir,
            verifier=verifier,
            evaluator=evaluator,
            device=device,
        )

    history_dicts = [m.to_dict() for m in res.history]
    ratio_min = min((m.ratio_min for m in res.history), default=1.0)
    ratio_max = max((m.ratio_max for m in res.history), default=1.0)
    ratio_std_mean = (
        sum(m.ratio_std for m in res.history) / len(res.history) if res.history else 0.0
    )
    clip_frac_mean = (
        sum(m.clip_frac for m in res.history) / len(res.history) if res.history else 0.0
    )
    clip_frac_max = max((m.clip_frac for m in res.history), default=0.0)
    kl_mean = sum(m.kl_mean for m in res.history) / len(res.history) if res.history else 0.0
    eff_groups_sum = sum(m.effective_groups for m in res.history)
    tot_groups_sum = sum(m.total_groups for m in res.history)
    tot_zv_sum = sum(m.total_zero_var_groups for m in res.history)
    task_zv_sum = sum(m.task_zero_var_groups for m in res.history)
    aw_aux_sum = sum(m.all_wrong_aux_var_groups for m in res.history)

    summary: dict[str, Any] = {
        "name": name,
        "algorithm": "grpo",
        "seed": grpo_cfg.seed,
        "total_steps": res.total_steps,
        "total_rollouts": res.total_rollouts,
        "gen_tokens": res.total_generated_tokens,
        "gpu_seconds": round(gpu_sec, 2),
        "peak_vram_mib": peak_vram,
        "std_norm": grpo_cfg.std_norm,
        "length_norm": grpo_cfg.length_norm,
        "zero_var_filter": grpo_cfg.zero_var_filter,
        "correctness_aware": grpo_cfg.correctness_aware,
        "aux_gate_all_wrong": grpo_cfg.aux_gate_all_wrong,
        "aux_gate_partial": grpo_cfg.aux_gate_partial,
        "aux_gate_all_correct": grpo_cfg.aux_gate_all_correct,
        "aux_advantage_weight": grpo_cfg.aux_advantage_weight,
        "inner_updates": grpo_cfg.inner_updates,
        "learning_rate": grpo_cfg.learning_rate,
        "clip_eps": grpo_cfg.clip_eps,
        "kl_coef": grpo_cfg.kl_coef,
        "kl_estimator": grpo_cfg.kl_estimator,
        "ratio_min": round(ratio_min, 6),
        "ratio_max": round(ratio_max, 6),
        "ratio_std_mean": round(ratio_std_mean, 6),
        "clip_frac_mean": round(clip_frac_mean, 6),
        "clip_frac_max": round(clip_frac_max, 6),
        "kl_mean": round(kl_mean, 6),
        "active_groups_sum": eff_groups_sum,
        "total_groups_sum": tot_groups_sum,
        "active_groups_pct": round(100.0 * eff_groups_sum / max(1, tot_groups_sum), 2),
        "total_zero_var_groups_sum": tot_zv_sum,
        "task_zero_var_groups_sum": task_zv_sum,
        "all_wrong_aux_var_groups_sum": aw_aux_sum,
        "final_mean_total_reward": round(res.final_mean_total_reward, 4),
        "final_mean_task_reward": round(res.final_mean_task_reward, 4),
        "applied_advantage_stats": applied_adv_stats,
        "diagnostics": diag_dict,
        "history": history_dicts,
        **eval_payload,
    }
    _write_json(run_dir / "summary.json", summary)

    del model, dual_mgr
    _reset_cuda()

    in_sr = eval_payload.get("eval_in_domain", {}).get("end_to_end_success_rate")
    ood_sr = eval_payload.get("eval_ood", {}).get("end_to_end_success_rate")
    eval_suffix = (
        f", val={in_sr:.1%}, ood={ood_sr:.1%}"
        if in_sr is not None and ood_sr is not None
        else ""
    )
    print(
        f"    Done {name}: gpu={gpu_sec:.1f}s, vram={peak_vram:.1f} MiB, "
        f"gen_toks={res.total_generated_tokens}, kl={kl_mean:.4f}, clip={clip_frac_mean:.4f}"
        f"{eval_suffix}"
    )
    return summary


def _run_online_dpo_arm(
    *,
    name: str,
    model_name: str,
    sft_ckpt_dir: Path,
    tokenizer: Any,
    train_examples: Sequence[TaskExample],
    val_examples: Sequence[TaskExample],
    ood_examples: Sequence[TaskExample],
    verifier: ToolUseVerifier,
    evaluator: ToolUseHeldoutEvaluator,
    run_dir: Path,
    device: torch.device,
    seed: int,
    num_iterations: int,
    prompts_per_iter: int,
    num_generations: int,
    max_new_tokens: int,
    learning_rate: float,
    beta: float,
) -> dict[str, Any]:
    """Run Online DPO with matched rollout budget (prompts x generations) from shared SFT."""
    print(f"\n>>> Running Online DPO arm: {name} -> {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    _reset_cuda()
    _set_seed(seed)

    model, dual_mgr = _load_rl_dual_adapter_from_sft(model_name, sft_ckpt_dir, device)
    trainable_params = dual_mgr.trainable_parameters()
    opt = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=0.0)

    rng = random.Random(seed)
    pool = list(train_examples)
    order = list(range(len(pool)))
    rng.shuffle(order)
    cursor = 0

    sampler_cfg = RolloutSamplerConfig(
        num_generations=num_generations,
        generation_batch_size=8,
        max_new_tokens=max_new_tokens,
        max_prompt_tokens=384,
        temperature=0.8,
        top_p=0.95,
        do_sample=True,
        bf16=(device.type == "cuda"),
        compute_logprobs=False,
        chunk_size=128,
        empty_cache=True,
    )

    t0 = time.perf_counter()
    all_rollout_records: list[Any] = []
    iter_history: list[dict[str, Any]] = []
    total_gen_tokens = 0
    total_pairs_used = 0
    total_dpo_steps = 0

    for it in range(num_iterations):
        it_examples: list[TaskExample] = []
        for _ in range(prompts_per_iter):
            if cursor >= len(order):
                order = list(range(len(pool)))
                rng.shuffle(order)
                cursor = 0
            it_examples.append(pool[order[cursor]])
            cursor += 1

        dual_mgr.activate_policy()
        batch = sample_group_rollouts(
            model,
            it_examples,
            verifier,
            sampler_cfg,
            tokenizer=tokenizer,
            step=it,
            evaluator=evaluator,
            prompt_formatter=format_tool_use_prompt,
            device=device,
        )
        total_gen_tokens += batch.total_generated_tokens
        all_rollout_records.extend(batch.records)

        comps_per_prompt = [list(g.completions) for g in batch.groups]
        v_res_per_prompt = [list(g.verifier_results) for g in batch.groups]
        raw_pairs = build_preference_pairs_from_rollouts(
            it_examples,
            comps_per_prompt,
            v_res_per_prompt,
            min_reward_margin=0.2,
            max_pairs_per_prompt=1,
        )
        formatted_map = {ex.prompt_id: format_tool_use_prompt(ex) for ex in it_examples}
        pairs = [
            PreferencePair(
                prompt_id=p.prompt_id,
                prompt=formatted_map[p.prompt_id],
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

        if pairs:
            dpo_cfg = DPOConfig(
                beta=beta,
                length_normalize=False,
                min_reward_margin=0.2,
                max_pairs_per_prompt=1,
                learning_rate=learning_rate,
                num_iterations=1,
                num_epochs_per_iter=1,
                num_generations=num_generations,
                batch_size=2,
                grad_accum_steps=2,
                max_grad_norm=1.0,
                lr_scheduler="constant",
                warmup_ratio=0.0,
                max_new_tokens=max_new_tokens,
                left_pad_prompts=True,
                chunk_size=128,
                bf16=(device.type == "cuda"),
                seed=seed + it,
                shuffle=True,
                output_dir=None,
            )
            dual_mgr.activate_policy()
            dpo_res = train_dpo_on_pairs(
                model,
                dual_mgr,
                pairs,
                dpo_cfg,
                tokenizer=tokenizer,
                optimizer=opt,
                device=device,
            )
            total_pairs_used += dpo_res.total_pairs_used
            total_dpo_steps += dpo_res.total_steps
            iter_history.append(
                {
                    "iteration": it,
                    "num_prompts": len(it_examples),
                    "num_rollouts": batch.num_completions,
                    "generated_tokens": batch.total_generated_tokens,
                    "num_pairs": len(pairs),
                    "dpo_steps": dpo_res.total_steps,
                    "loss": round(dpo_res.final_loss, 4),
                    "reward_margin": round(dpo_res.final_reward_margin, 4),
                    "reward_accuracy": round(dpo_res.final_reward_accuracy, 4),
                }
            )
        else:
            iter_history.append(
                {
                    "iteration": it,
                    "num_prompts": len(it_examples),
                    "num_rollouts": batch.num_completions,
                    "generated_tokens": batch.total_generated_tokens,
                    "num_pairs": 0,
                    "dpo_steps": 0,
                    "loss": 0.0,
                    "reward_margin": 0.0,
                    "reward_accuracy": 0.0,
                }
            )

        if device.type == "cuda":
            torch.cuda.empty_cache()

    if device.type == "cuda":
        torch.cuda.synchronize()
    gpu_sec = time.perf_counter() - t0
    peak_vram = (
        round(torch.cuda.max_memory_allocated() / MIB, 1) if device.type == "cuda" else 0.0
    )

    rollouts_path = run_dir / "rollouts.jsonl"
    dump_rollouts(all_rollout_records, rollouts_path)
    diag = analyze_rollouts(all_rollout_records)
    write_report(diag, md_path=run_dir / "diagnose.md", json_path=run_dir / "diagnose.json")

    dual_mgr.activate_policy()
    eval_payload = _evaluate_model_on_splits(
        model,
        tokenizer,
        val_examples=val_examples,
        ood_examples=ood_examples,
        run_dir=run_dir,
        verifier=verifier,
        evaluator=evaluator,
        device=device,
    )

    summary: dict[str, Any] = {
        "name": name,
        "algorithm": "dpo",
        "seed": seed,
        "num_iterations": num_iterations,
        "prompts_per_iter": prompts_per_iter,
        "num_generations": num_generations,
        "total_rollouts": len(all_rollout_records),
        "total_pairs_used": total_pairs_used,
        "total_dpo_steps": total_dpo_steps,
        "gen_tokens": total_gen_tokens,
        "gpu_seconds": round(gpu_sec, 2),
        "peak_vram_mib": peak_vram,
        "learning_rate": learning_rate,
        "beta": beta,
        "diagnostics": diag.to_dict(),
        "history": iter_history,
        **eval_payload,
    }
    _write_json(run_dir / "summary.json", summary)

    del model, dual_mgr, opt
    _reset_cuda()

    in_sr = eval_payload["eval_in_domain"]["end_to_end_success_rate"]
    ood_sr = eval_payload["eval_ood"]["end_to_end_success_rate"]
    print(
        f"    Done {name}: gpu={gpu_sec:.1f}s, vram={peak_vram:.1f} MiB, "
        f"gen_toks={total_gen_tokens}, pairs={total_pairs_used}, "
        f"val={in_sr:.1%}, ood={ood_sr:.1%}"
    )
    return summary


def run_all_experiments(
    *,
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    out_root: Path = Path("runs/experiments_v05"),
    seed: int = 42,
    train_groups: int = 24,
    val_groups: int = 10,
    ood_groups: int = 10,
    sft_max_steps: int = 12,
    rl_steps: int = 12,
    rl_prompts_per_step: int = 2,
    rl_num_generations: int = 4,
    rl_inner_updates: int = 2,
    rl_lr: float = 2e-5,
    dpo_lr: float = 5e-5,
    micro_steps: int = 4,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for scripts/run_experiments.py.")

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    out_root.mkdir(parents=True, exist_ok=True)
    t_total0 = time.perf_counter()

    print("=== VeriRL v0.5 Controlled Core Experiments (RTX 4070) ===")
    print(f"Model: {model_name} | GPU: {props.name} ({props.total_memory / MIB:.0f} MiB)")
    print(f"Seed: {seed} | Output: {out_root}")

    # ------------------------------------------------------------------
    # 0. Shared deterministic Tool-Use dataset splits
    # ------------------------------------------------------------------
    splits = generate_tool_use_splits(
        seed=seed,
        train_groups=train_groups,
        val_groups=val_groups,
        ood_groups=ood_groups,
        include_counterfactuals=True,
        verify=True,
    )
    train_examples = splits["train"]
    val_examples = splits["val"]
    ood_examples = splits["ood_test"]
    dump_task_examples(train_examples, out_root / "data" / "train.jsonl")
    dump_task_examples(val_examples, out_root / "data" / "val.jsonl")
    dump_task_examples(ood_examples, out_root / "data" / "ood_test.jsonl")
    print(
        f"Dataset splits: train={len(train_examples)} ({train_groups} groups), "
        f"val={len(val_examples)} ({val_groups} groups), "
        f"ood_test={len(ood_examples)} ({ood_groups} groups)"
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    verifier_r2 = ToolUseVerifier(recipe="R2", strict_verifier=False)
    evaluator = ToolUseHeldoutEvaluator()

    # ==================================================================
    # Experiment 1: Post-Training Algorithm Comparison
    # Arms: Base vs SFT vs SFT + Online DPO vs SFT + Standard GRPO
    # ==================================================================
    exp1_dir = out_root / "exp1_post_training"

    # 1.1 Base model (zero-shot)
    print("\n>>> [Exp 1.1] Evaluating Base model (zero-shot)...")
    _reset_cuda()
    _set_seed(seed)
    base_dir = exp1_dir / "base"
    base_model = _load_base_model(model_name, device, gradient_checkpointing=False)
    t_b0 = time.perf_counter()
    base_eval = _evaluate_model_on_splits(
        base_model,
        tokenizer,
        val_examples=val_examples,
        ood_examples=ood_examples,
        run_dir=base_dir,
        verifier=verifier_r2,
        evaluator=evaluator,
        device=device,
    )
    base_sec = time.perf_counter() - t_b0
    base_vram = round(torch.cuda.max_memory_allocated() / MIB, 1)
    base_summary = {
        "name": "Base",
        "algorithm": "base",
        "seed": seed,
        "gen_tokens": 0,
        "gpu_seconds": round(base_sec, 2),
        "peak_vram_mib": base_vram,
        **base_eval,
    }
    _write_json(base_dir / "summary.json", base_summary)
    print(
        f"    Done Base: val={base_eval['eval_in_domain']['end_to_end_success_rate']:.1%}, "
        f"ood={base_eval['eval_ood']['end_to_end_success_rate']:.1%}"
    )
    del base_model
    _reset_cuda()

    # 1.2 Shared SFT checkpoint
    print("\n>>> [Exp 1.2] Training shared SFT LoRA checkpoint...")
    _reset_cuda()
    _set_seed(seed)
    sft_dir = exp1_dir / "sft"
    sft_ckpt_dir = sft_dir / "checkpoint"
    sft_base = _load_base_model(model_name, device, gradient_checkpointing=True)
    sft_model = get_peft_model(sft_base, _make_lora_config(r=16, alpha=32))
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
        num_epochs=2,
        max_steps=sft_max_steps,
        batch_size=2,
        grad_accum_steps=4,
        max_grad_norm=1.0,
        lr_scheduler="cosine",
        warmup_ratio=0.1,
        max_seq_len=512,
        left_pad_prompts=False,
        bf16=True,
        seed=seed,
        shuffle=True,
        output_dir=str(sft_ckpt_dir),
    )
    t_s0 = time.perf_counter()
    sft_res = train_sft(sft_model, sft_records, sft_cfg, tokenizer=tokenizer, device=device)
    torch.cuda.synchronize()
    sft_sec = time.perf_counter() - t_s0
    sft_vram = round(torch.cuda.max_memory_allocated() / MIB, 1)
    sft_eval = _evaluate_model_on_splits(
        sft_model,
        tokenizer,
        val_examples=val_examples,
        ood_examples=ood_examples,
        run_dir=sft_dir,
        verifier=verifier_r2,
        evaluator=evaluator,
        device=device,
    )
    sft_summary = {
        "name": "SFT",
        "algorithm": "sft",
        "seed": seed,
        "total_steps": sft_res.total_steps,
        "total_valid_tokens": sft_res.total_valid_tokens,
        "final_loss": round(sft_res.final_loss, 4),
        "final_token_accuracy": round(sft_res.final_token_accuracy, 4),
        "gen_tokens": 0,
        "gpu_seconds": round(sft_sec, 2),
        "peak_vram_mib": sft_vram,
        "history": sft_res.history,
        **sft_eval,
    }
    _write_json(sft_dir / "summary.json", sft_summary)
    print(
        f"    Done SFT: steps={sft_res.total_steps}, loss={sft_res.final_loss:.4f}, "
        f"gpu={sft_sec:.1f}s, vram={sft_vram:.1f} MiB, "
        f"val={sft_eval['eval_in_domain']['end_to_end_success_rate']:.1%}, "
        f"ood={sft_eval['eval_ood']['end_to_end_success_rate']:.1%}"
    )
    del sft_model, sft_base
    _reset_cuda()

    # 1.3 SFT + Online DPO (matched prompt/generation budget = rl_steps * rl_prompts_per_step * G)
    dpo_iters = 3
    total_rl_prompts = rl_steps * rl_prompts_per_step
    dpo_prompts_per_iter = max(2, total_rl_prompts // dpo_iters)
    dpo_dir = exp1_dir / "online_dpo"
    dpo_summary = _run_online_dpo_arm(
        name="SFT + Online DPO",
        model_name=model_name,
        sft_ckpt_dir=sft_ckpt_dir,
        tokenizer=tokenizer,
        train_examples=train_examples,
        val_examples=val_examples,
        ood_examples=ood_examples,
        verifier=verifier_r2,
        evaluator=evaluator,
        run_dir=dpo_dir,
        device=device,
        seed=seed,
        num_iterations=dpo_iters,
        prompts_per_iter=dpo_prompts_per_iter,
        num_generations=rl_num_generations,
        max_new_tokens=128,
        learning_rate=dpo_lr,
        beta=0.1,
    )

    # 1.4 SFT + Standard GRPO (shared baseline for Exp 1 and Exp 2)
    std_grpo_dir = exp1_dir / "standard_grpo"
    std_grpo_cfg = GRPOConfig(
        num_steps=rl_steps,
        prompts_per_step=rl_prompts_per_step,
        num_generations=rl_num_generations,
        generation_batch_size=8,
        train_micro_batch_size=2,
        inner_updates=rl_inner_updates,
        learning_rate=rl_lr,
        weight_decay=0.0,
        max_grad_norm=1.0,
        lr_scheduler="cosine",
        warmup_ratio=0.1,
        clip_eps=0.2,
        kl_coef=0.04,
        kl_estimator="k3",
        std_norm=True,
        length_norm=True,
        zero_var_filter="none",
        correctness_aware=False,
        max_new_tokens=128,
        max_prompt_tokens=384,
        temperature=0.8,
        top_p=0.95,
        do_sample=True,
        chunk_size=128,
        bf16=True,
        seed=seed,
        shuffle=True,
        output_dir=str(std_grpo_dir),
        save_checkpoint=False,
    )
    std_grpo_summary = _run_grpo_arm(
        name="SFT + Standard GRPO",
        model_name=model_name,
        sft_ckpt_dir=sft_ckpt_dir,
        tokenizer=tokenizer,
        train_examples=train_examples,
        val_examples=val_examples,
        ood_examples=ood_examples,
        verifier=verifier_r2,
        evaluator=evaluator,
        grpo_cfg=std_grpo_cfg,
        run_dir=std_grpo_dir,
        device=device,
        run_eval=True,
    )

    exp1_cmp = compare_runs([base_dir, sft_dir, dpo_dir, std_grpo_dir])
    write_compare_report(
        exp1_cmp,
        md_path=exp1_dir / "exp1_compare.md",
        json_path=exp1_dir / "exp1_compare.json",
    )

    # ==================================================================
    # Experiment 2: Scale Invariance & Correctness-Aware Gating Ablation
    # Arms: Standard GRPO (from Exp 1) vs Dr.GRPO vs Correctness-Aware GRPO
    # ==================================================================
    exp2_dir = out_root / "exp2_advantage_ablation"

    dr_grpo_dir = exp2_dir / "dr_grpo"
    dr_grpo_cfg = GRPOConfig(
        num_steps=rl_steps,
        prompts_per_step=rl_prompts_per_step,
        num_generations=rl_num_generations,
        generation_batch_size=8,
        train_micro_batch_size=2,
        inner_updates=rl_inner_updates,
        learning_rate=rl_lr,
        weight_decay=0.0,
        max_grad_norm=1.0,
        lr_scheduler="cosine",
        warmup_ratio=0.1,
        clip_eps=0.2,
        kl_coef=0.04,
        kl_estimator="k3",
        std_norm=False,
        length_norm=False,
        zero_var_filter="none",
        correctness_aware=False,
        max_new_tokens=128,
        max_prompt_tokens=384,
        temperature=0.8,
        top_p=0.95,
        do_sample=True,
        chunk_size=128,
        bf16=True,
        seed=seed,
        shuffle=True,
        output_dir=str(dr_grpo_dir),
        save_checkpoint=False,
    )
    dr_grpo_summary = _run_grpo_arm(
        name="Dr.GRPO",
        model_name=model_name,
        sft_ckpt_dir=sft_ckpt_dir,
        tokenizer=tokenizer,
        train_examples=train_examples,
        val_examples=val_examples,
        ood_examples=ood_examples,
        verifier=verifier_r2,
        evaluator=evaluator,
        grpo_cfg=dr_grpo_cfg,
        run_dir=dr_grpo_dir,
        device=device,
        run_eval=True,
    )

    ca_grpo_dir = exp2_dir / "ca_grpo"
    ca_grpo_cfg = GRPOConfig(
        num_steps=rl_steps,
        prompts_per_step=rl_prompts_per_step,
        num_generations=rl_num_generations,
        generation_batch_size=8,
        train_micro_batch_size=2,
        inner_updates=rl_inner_updates,
        learning_rate=rl_lr,
        weight_decay=0.0,
        max_grad_norm=1.0,
        lr_scheduler="cosine",
        warmup_ratio=0.1,
        clip_eps=0.2,
        kl_coef=0.04,
        kl_estimator="k3",
        std_norm=True,
        length_norm=True,
        zero_var_filter="none",
        correctness_aware=True,
        aux_gate_all_wrong=0.0,
        aux_gate_partial=1.0,
        aux_gate_all_correct=1.0,
        aux_advantage_weight=1.0,
        max_new_tokens=128,
        max_prompt_tokens=384,
        temperature=0.8,
        top_p=0.95,
        do_sample=True,
        chunk_size=128,
        bf16=True,
        seed=seed,
        shuffle=True,
        output_dir=str(ca_grpo_dir),
        save_checkpoint=False,
    )
    ca_grpo_summary = _run_grpo_arm(
        name="Correctness-Aware GRPO",
        model_name=model_name,
        sft_ckpt_dir=sft_ckpt_dir,
        tokenizer=tokenizer,
        train_examples=train_examples,
        val_examples=val_examples,
        ood_examples=ood_examples,
        verifier=verifier_r2,
        evaluator=evaluator,
        grpo_cfg=ca_grpo_cfg,
        run_dir=ca_grpo_dir,
        device=device,
        run_eval=True,
    )

    exp2_cmp = compare_runs(
        [std_grpo_dir, dr_grpo_dir, ca_grpo_dir],
        names=["Standard GRPO", "Dr.GRPO", "Correctness-Aware GRPO"],
    )
    write_compare_report(
        exp2_cmp,
        md_path=exp2_dir / "exp2_compare.md",
        json_path=exp2_dir / "exp2_compare.json",
    )

    # ==================================================================
    # Experiment 3: Low-Level Mechanism Micro-Experiments
    # ==================================================================
    exp3_dir = out_root / "exp3_mechanisms"
    exp3_dir.mkdir(parents=True, exist_ok=True)

    # 3a: Discrete toy distribution k1 vs k3 KL value & gradient verification
    print("\n>>> [Exp 3a] Running discrete KL value & gradient verification...")
    logits = torch.tensor([1.2, 0.1, -0.8, -1.5], dtype=torch.float64)
    ref_logits = torch.tensor([-0.3, 0.9, 0.4, -0.2], dtype=torch.float64)
    kl_res = compare_discrete_kl_gradients(logits, ref_logits, num_samples=50000, seed=seed)
    exp3a_data = {
        "num_samples": kl_res.num_samples,
        "seed": kl_res.seed,
        "policy_logits": [float(x) for x in logits.tolist()],
        "ref_logits": [float(x) for x in ref_logits.tolist()],
        "exact_forward_kl": round(kl_res.exact_forward_kl, 6),
        "exact_reverse_kl": round(kl_res.exact_reverse_kl, 6),
        "k1_value_mean": round(kl_res.k1_value_mean, 6),
        "k1_value_std": round(kl_res.k1_value_std, 6),
        "k3_value_mean": round(kl_res.k3_value_mean, 6),
        "k3_value_std": round(kl_res.k3_value_std, 6),
        "k1_pathwise_err_vs_forward": round(kl_res.k1_pathwise_err_vs_forward, 6),
        "k1_pathwise_cos_vs_forward": round(kl_res.k1_pathwise_cos_vs_forward, 6),
        "k1_reinforce_err_vs_forward": round(kl_res.k1_reinforce_err_vs_forward, 6),
        "k1_reinforce_cos_vs_forward": round(kl_res.k1_reinforce_cos_vs_forward, 6),
        "k3_pathwise_err_vs_forward": round(kl_res.k3_pathwise_err_vs_forward, 6),
        "k3_pathwise_cos_vs_forward": round(kl_res.k3_pathwise_cos_vs_forward, 6),
        "k3_pathwise_err_vs_reverse": round(kl_res.k3_pathwise_err_vs_reverse, 6),
        "k3_pathwise_cos_vs_reverse": round(kl_res.k3_pathwise_cos_vs_reverse, 6),
        "k3_full_err_vs_forward": round(kl_res.k3_full_err_vs_forward, 6),
        "k3_full_cos_vs_forward": round(kl_res.k3_full_cos_vs_forward, 6),
    }
    _write_json(exp3_dir / "exp3a_kl_gradients.json", exp3a_data)

    # 3b: inner_updates = 1 vs 2 vs 4 on RTX 4070
    print("\n>>> [Exp 3b] Running inner_updates=1 vs 2 vs 4 micro-experiments on 4070...")
    exp3b_results: list[dict[str, Any]] = []
    for u in (1, 2, 4):
        u_dir = exp3_dir / f"inner_updates_{u}"
        u_cfg = GRPOConfig(
            num_steps=micro_steps,
            prompts_per_step=2,
            num_generations=4,
            generation_batch_size=8,
            train_micro_batch_size=2,
            inner_updates=u,
            learning_rate=4e-5,
            weight_decay=0.0,
            max_grad_norm=1.0,
            lr_scheduler="constant",
            warmup_ratio=0.0,
            clip_eps=0.2,
            kl_coef=0.04,
            kl_estimator="k3",
            std_norm=True,
            length_norm=True,
            zero_var_filter="none",
            correctness_aware=False,
            max_new_tokens=128,
            max_prompt_tokens=384,
            temperature=0.8,
            top_p=0.95,
            do_sample=True,
            chunk_size=128,
            bf16=True,
            seed=seed,
            shuffle=True,
            output_dir=str(u_dir),
            save_checkpoint=False,
        )
        u_sum = _run_grpo_arm(
            name=f"inner_updates={u}",
            model_name=model_name,
            sft_ckpt_dir=sft_ckpt_dir,
            tokenizer=tokenizer,
            train_examples=train_examples,
            val_examples=val_examples,
            ood_examples=ood_examples,
            verifier=verifier_r2,
            evaluator=evaluator,
            grpo_cfg=u_cfg,
            run_dir=u_dir,
            device=device,
            run_eval=False,
        )
        exp3b_results.append(
            {
                "inner_updates": u,
                "steps": u_sum["total_steps"],
                "gen_tokens": u_sum["gen_tokens"],
                "gpu_seconds": u_sum["gpu_seconds"],
                "peak_vram_mib": u_sum["peak_vram_mib"],
                "ratio_min": u_sum["ratio_min"],
                "ratio_max": u_sum["ratio_max"],
                "ratio_std_mean": u_sum["ratio_std_mean"],
                "clip_frac_mean": u_sum["clip_frac_mean"],
                "clip_frac_max": u_sum["clip_frac_max"],
                "kl_mean": u_sum["kl_mean"],
            }
        )
    _write_json(exp3_dir / "exp3b_inner_updates.json", exp3b_results)

    # 3c: Fine-grained zero-variance group filtering (none vs total vs task)
    print("\n>>> [Exp 3c] Running zero_var_filter (none vs total vs task) micro-experiments...")
    exp3c_online: list[dict[str, Any]] = []
    for filt in ("none", "total", "task"):
        f_dir = exp3_dir / f"filter_{filt}"
        f_cfg = GRPOConfig(
            num_steps=micro_steps,
            prompts_per_step=2,
            num_generations=4,
            generation_batch_size=8,
            train_micro_batch_size=2,
            inner_updates=2,
            learning_rate=rl_lr,
            weight_decay=0.0,
            max_grad_norm=1.0,
            lr_scheduler="cosine",
            warmup_ratio=0.1,
            clip_eps=0.2,
            kl_coef=0.04,
            kl_estimator="k3",
            std_norm=True,
            length_norm=True,
            zero_var_filter=filt,
            correctness_aware=False,
            max_new_tokens=128,
            max_prompt_tokens=384,
            temperature=0.8,
            top_p=0.95,
            do_sample=True,
            chunk_size=128,
            bf16=True,
            seed=seed,
            shuffle=True,
            output_dir=str(f_dir),
            save_checkpoint=False,
        )
        f_sum = _run_grpo_arm(
            name=f"filter={filt}",
            model_name=model_name,
            sft_ckpt_dir=sft_ckpt_dir,
            tokenizer=tokenizer,
            train_examples=train_examples,
            val_examples=val_examples,
            ood_examples=ood_examples,
            verifier=verifier_r2,
            evaluator=evaluator,
            grpo_cfg=f_cfg,
            run_dir=f_dir,
            device=device,
            run_eval=False,
        )
        eff_per_1k_toks = (
            1000.0 * f_sum["active_groups_sum"] / max(1, f_sum["gen_tokens"])
        )
        exp3c_online.append(
            {
                "zero_var_filter": filt,
                "total_groups": f_sum["total_groups_sum"],
                "active_groups": f_sum["active_groups_sum"],
                "active_groups_pct": f_sum["active_groups_pct"],
                "total_zero_var_groups": f_sum["total_zero_var_groups_sum"],
                "task_zero_var_groups": f_sum["task_zero_var_groups_sum"],
                "all_wrong_aux_var_groups": f_sum["all_wrong_aux_var_groups_sum"],
                "gen_tokens": f_sum["gen_tokens"],
                "active_groups_per_1k_gen_tokens": round(eff_per_1k_toks, 3),
                "gpu_seconds": f_sum["gpu_seconds"],
                "peak_vram_mib": f_sum["peak_vram_mib"],
            }
        )

    # Also compute exact controlled offline comparison on Exp 1/2 Standard GRPO's full rollout pool
    std_rollouts = load_rollouts(std_grpo_dir / "rollouts.jsonl")
    grouped: dict[tuple[int, str], list[Any]] = {}
    for rec in std_rollouts:
        grouped.setdefault((rec.step, rec.group_id), []).append(rec)
    pool_totals: list[float] = []
    pool_tasks: list[float] = []
    pool_auxs: list[float] = []
    pool_sizes: list[int] = []
    pool_tokens: list[int] = []
    for (_st, _gid), g_recs in sorted(grouped.items()):
        pool_sizes.append(len(g_recs))
        for r in g_recs:
            pool_totals.append(r.total_reward)
            pool_tasks.append(r.task_reward)
            pool_auxs.append(r.aux_reward_total)
            pool_tokens.append(r.completion_tokens)

    total_pool_tokens = sum(pool_tokens)
    exp3c_controlled_pool: list[dict[str, Any]] = []
    for filt in ("none", "total", "task"):
        out = compute_group_advantages(
            pool_totals,
            AdvantageConfig(std_norm=True, zero_var_filter=filt),
            task_rewards=pool_tasks,
            aux_rewards=pool_auxs,
            group_sizes=pool_sizes,
        )
        active_toks = sum(
            tok for tok, act in zip(pool_tokens, out.active_mask.tolist(), strict=True) if act
        )
        active_pct = round(100.0 * out.effective_groups / max(1, out.total_groups), 2)
        exp3c_controlled_pool.append(
            {
                "zero_var_filter": filt,
                "total_groups": out.total_groups,
                "active_groups": out.effective_groups,
                "active_groups_pct": active_pct,
                "total_zero_var_groups": out.total_zero_var_groups,
                "task_zero_var_groups": out.task_zero_var_groups,
                "all_wrong_aux_var_groups": out.all_wrong_aux_var_groups,
                "total_gen_tokens": total_pool_tokens,
                "active_train_tokens": active_toks,
                "saved_backward_tokens_pct": round(
                    100.0 * (total_pool_tokens - active_toks) / max(1, total_pool_tokens), 2
                ),
            }
        )

    _write_json(
        exp3_dir / "exp3c_zero_var_filter.json",
        {
            "online_4070_runs": exp3c_online,
            "controlled_rollout_pool": exp3c_controlled_pool,
        },
    )

    total_elapsed = time.perf_counter() - t_total0
    master_report: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "total_wall_seconds": round(total_elapsed, 2),
        "environment": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "gpu_name": props.name,
            "gpu_total_vram_mib": round(props.total_memory / MIB, 1),
        },
        "config": {
            "model_name": model_name,
            "seed": seed,
            "lora_r": 16,
            "lora_alpha": 32,
            "dtype": "bfloat16",
            "gradient_checkpointing": True,
            "recipe": "R2",
            "train_examples": len(train_examples),
            "val_examples": len(val_examples),
            "ood_examples": len(ood_examples),
            "sft_max_steps": sft_max_steps,
            "rl_steps": rl_steps,
            "rl_prompts_per_step": rl_prompts_per_step,
            "rl_num_generations": rl_num_generations,
            "rl_inner_updates": rl_inner_updates,
            "rl_lr": rl_lr,
            "dpo_lr": dpo_lr,
            "micro_steps": micro_steps,
        },
        "exp1_post_training": {
            "base": base_summary,
            "sft": sft_summary,
            "online_dpo": dpo_summary,
            "standard_grpo": std_grpo_summary,
            "compare": exp1_cmp.to_dict(),
        },
        "exp2_advantage_ablation": {
            "standard_grpo": std_grpo_summary,
            "dr_grpo": dr_grpo_summary,
            "ca_grpo": ca_grpo_summary,
            "compare": exp2_cmp.to_dict(),
        },
        "exp3_mechanisms": {
            "exp3a_kl_gradients": exp3a_data,
            "exp3b_inner_updates": exp3b_results,
            "exp3c_zero_var_filter": {
                "online_4070_runs": exp3c_online,
                "controlled_rollout_pool": exp3c_controlled_pool,
            },
        },
    }
    _write_json(out_root / "master_results.json", master_report)
    print(f"\n=== Completed ALL 3 VeriRL v0.5 experiments in {total_elapsed / 60:.2f} min ===")
    print(f"Master report: {out_root / 'master_results.json'}")
    return master_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run VeriRL v0.5 three controlled core experiments on local RTX 4070."
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--out-root", default="runs/experiments_v05")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-groups", type=int, default=24)
    parser.add_argument("--val-groups", type=int, default=10)
    parser.add_argument("--ood-groups", type=int, default=10)
    parser.add_argument("--sft-max-steps", type=int, default=12)
    parser.add_argument("--rl-steps", type=int, default=12)
    parser.add_argument("--rl-prompts-per-step", type=int, default=2)
    parser.add_argument("--rl-num-generations", type=int, default=4)
    parser.add_argument("--rl-inner-updates", type=int, default=2)
    parser.add_argument("--rl-lr", type=float, default=2e-5)
    parser.add_argument("--dpo-lr", type=float, default=5e-5)
    parser.add_argument("--micro-steps", type=int, default=4)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_all_experiments(
        model_name=args.model,
        out_root=Path(args.out_root),
        seed=args.seed,
        train_groups=args.train_groups,
        val_groups=args.val_groups,
        ood_groups=args.ood_groups,
        sft_max_steps=args.sft_max_steps,
        rl_steps=args.rl_steps,
        rl_prompts_per_step=args.rl_prompts_per_step,
        rl_num_generations=args.rl_num_generations,
        rl_inner_updates=args.rl_inner_updates,
        rl_lr=args.rl_lr,
        dpo_lr=args.dpo_lr,
        micro_steps=args.micro_steps,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
