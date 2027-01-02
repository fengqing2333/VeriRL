"""v1.2 RTX 4070 sampling logprob alignment & 2-step GRPO verification script.

Executes:
  1. Single-GPU BF16 logprob alignment check on Qwen2.5-1.5B-Instruct under:
     - v2 aligned protocol (do_sample=True, temp=1.0, top_p=1.0, top_k=0, rep_pen=1.0)
     - legacy v1 protocol counterexample (temp=0.8, top_p=0.95)
     Records exact error quantiles (p50/p95/p99/max) and effective generation_config /
     active logits processors.
  2. 2-step single-GPU GRPO smoke check verifying ratio/clip/KL/VRAM under aligned sampling.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from verirl.algorithms.grpo import GRPOConfig, train_grpo
from verirl.algorithms.reference import setup_dual_adapter_policy
from verirl.data.tool_use_gen import format_tool_use_prompt
from verirl.rollout.sampling_audit import verify_generation_logprob_alignment
from verirl.verifiers.base import load_task_examples
from verirl.verifiers.tool_use import ToolUseHeldoutEvaluator, ToolUseVerifier

MIB = 1024 * 1024


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify v1.2 sampling alignment on GPU.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--dev-jsonl", default="runs/v2/data_frozen/dev.jsonl")
    parser.add_argument("--out-dir", default="runs/v2/v12_sampling_audit")
    parser.add_argument("--num-prompts", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dev_examples = load_task_examples(args.dev_jsonl)[: args.num_prompts]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    prompt_id_lists = [
        tokenizer.encode(format_tool_use_prompt(ex), add_special_tokens=True)
        for ex in dev_examples
    ]

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
    model.config.use_cache = True

    t0 = time.perf_counter()
    aligned_report = verify_generation_logprob_alignment(
        model,
        prompt_id_lists,
        max_new_tokens=args.max_new_tokens,
        do_sample=True,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        pad_token_id=int(tokenizer.pad_token_id),
        eos_token_id=int(tokenizer.eos_token_id),
        batch_size=4,
        bf16=use_bf16,
        chunk_size=128,
        seed=args.seed,
        device=device,
    )

    legacy_report = verify_generation_logprob_alignment(
        model,
        prompt_id_lists,
        max_new_tokens=args.max_new_tokens,
        do_sample=True,
        temperature=0.8,
        top_p=0.95,
        top_k=0,
        repetition_penalty=1.0,
        pad_token_id=int(tokenizer.pad_token_id),
        eos_token_id=int(tokenizer.eos_token_id),
        batch_size=4,
        bf16=use_bf16,
        chunk_size=128,
        seed=args.seed,
        device=device,
    )

    # 2-step GRPO GPU check under aligned sampling
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_cfg)
    dual_mgr = setup_dual_adapter_policy(
        peft_model,
        ref_adapter_name="ref",
        policy_adapter_name="policy",
        delete_source_adapter=True,
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    grpo_cfg = GRPOConfig(
        num_steps=2,
        prompts_per_step=2,
        num_generations=4,
        generation_batch_size=8,
        train_micro_batch_size=2,
        inner_updates=2,
        learning_rate=2e-5,
        kl_coef=0.04,
        max_new_tokens=64,
        max_prompt_tokens=512,
        do_sample=True,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        bf16=use_bf16,
        seed=args.seed,
        shuffle=False,
        output_dir=str(out_dir / "grpo_2step"),
        save_checkpoint=False,
    )
    grpo_res = train_grpo(
        dual_mgr.model,
        dual_mgr,
        dev_examples[:4],
        ToolUseVerifier(recipe="R1", strict_verifier=True),
        grpo_cfg,
        tokenizer=tokenizer,
        evaluator=ToolUseHeldoutEvaluator(),
        prompt_formatter=format_tool_use_prompt,
        device=device,
    )
    peak_vram = (
        round(torch.cuda.max_memory_allocated() / MIB, 1) if device.type == "cuda" else 0.0
    )
    elapsed = round(time.perf_counter() - t0, 2)

    payload: dict[str, Any] = {
        "model": args.model,
        "device": str(device),
        "dtype": aligned_report.dtype,
        "elapsed_sec": elapsed,
        "peak_vram_mib": peak_vram,
        "aligned_v2": aligned_report.to_dict(),
        "legacy_v1_counterexample": legacy_report.to_dict(),
        "grpo_2step": {
            "total_steps": grpo_res.total_steps,
            "total_rollouts": grpo_res.total_rollouts,
            "total_generated_tokens": grpo_res.total_generated_tokens,
            "history": [m.to_dict() for m in grpo_res.history],
        },
    }
    report_path = out_dir / "sampling_alignment_report.json"
    report_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"=== v1.2 Sampling Alignment Audit ({aligned_report.dtype} on {device}) ===")
    print(
        f"Aligned (T=1, top_p=1, top_k=0, rep=1): tokens={aligned_report.num_tokens}, "
        f"p50={aligned_report.p50_abs_err:.6f}, p95={aligned_report.p95_abs_err:.6f}, "
        f"p99={aligned_report.p99_abs_err:.6f}, max={aligned_report.max_abs_err:.6f}, "
        f"procs={aligned_report.effective_generation_config['active_logits_processors']}"
    )
    print(
        f"Legacy  (T=0.8, top_p=0.95)          : tokens={legacy_report.num_tokens}, "
        f"p50={legacy_report.p50_abs_err:.6f}, p95={legacy_report.p95_abs_err:.6f}, "
        f"p99={legacy_report.p99_abs_err:.6f}, max={legacy_report.max_abs_err:.6f}, "
        f"procs={legacy_report.effective_generation_config['active_logits_processors']}"
    )
    print(
        f"2-step GRPO check: steps={grpo_res.total_steps}, rollouts={grpo_res.total_rollouts}, "
        f"gen_tokens={grpo_res.total_generated_tokens}, peak_vram={peak_vram} MiB, "
        f"elapsed={elapsed}s"
    )
    print(f"Saved report -> {report_path}")

    del dual_mgr, peft_model, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
