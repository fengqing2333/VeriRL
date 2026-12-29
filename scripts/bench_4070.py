"""RTX 4070 (12GB) VRAM and wall-clock benchmark for VeriRL v0.3 SFT + Online DPO.

Benchmarks Qwen/Qwen2.5-1.5B-Instruct (BF16 + LoRA r=16 + Gradient Checkpointing)
using VeriRL's white-box SFT and Online DPO kernels and writes a structured JSON
report (default: ``runs/bench_4070.json``).
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from verirl.algorithms.dpo import compute_dpo_loss
from verirl.algorithms.reference import setup_dual_adapter_policy
from verirl.algorithms.sft import compute_masked_sft_loss
from verirl.rollout.logprobs import (
    build_prompt_completion_tensors,
    compute_completion_logprobs,
    compute_position_ids,
)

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


def _parse_sft_configs(spec: str) -> list[tuple[int, int]]:
    configs: list[tuple[int, int]] = []
    for part in spec.split(","):
        cleaned = part.strip().lower()
        if not cleaned:
            continue
        b_str, s_str = cleaned.split("x", maxsplit=1)
        configs.append((int(b_str), int(s_str)))
    if not configs:
        raise ValueError("At least one SFT config (e.g. '1x512,2x512') must be provided.")
    return configs


def _reset_cuda_stats() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()


def _bench_sft_config(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    pad_token_id: int,
    warmup_steps: int,
    timed_steps: int,
    device: torch.device,
) -> dict[str, Any]:
    prompt_len = max(1, seq_len // 2)
    comp_len = max(1, seq_len - prompt_len)

    prompt_ids = torch.randint(10, min(vocab_size, 5000), (batch_size, prompt_len))
    comp_ids = torch.randint(10, min(vocab_size, 5000), (batch_size, comp_len))
    input_ids, attention_mask, completion_mask = build_prompt_completion_tensors(
        prompt_ids.tolist(),
        comp_ids.tolist(),
        pad_token_id,
        left_pad_prompts=False,
        device=device,
    )
    position_ids = compute_position_ids(attention_mask)
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    model.train()
    if hasattr(model, "config"):
        model.config.use_cache = False

    def _run_one_step() -> float:
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
            )
            loss_out = compute_masked_sft_loss(
                out.logits,
                input_ids,
                completion_mask,
                attention_mask=attention_mask,
            )
        loss_out.loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        return float(loss_out.loss.detach().item())

    _reset_cuda_stats()
    try:
        last_loss = 0.0
        for _ in range(warmup_steps):
            last_loss = _run_one_step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        for _ in range(timed_steps):
            last_loss = _run_one_step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        step_sec = elapsed / max(1, timed_steps)
        total_tokens = batch_size * seq_len
        comp_tokens = batch_size * comp_len
        peak_alloc_mib = torch.cuda.max_memory_allocated() / MIB
        peak_res_mib = torch.cuda.max_memory_reserved() / MIB

        return {
            "batch_size": batch_size,
            "seq_len": seq_len,
            "prompt_len": prompt_len,
            "completion_len": comp_len,
            "oom": False,
            "peak_vram_mib": round(peak_alloc_mib, 1),
            "peak_reserved_mib": round(peak_res_mib, 1),
            "step_time_sec": round(step_sec, 4),
            "tokens_per_sec": round(total_tokens / step_sec, 1),
            "completion_tokens_per_sec": round(comp_tokens / step_sec, 1),
            "loss": round(last_loss, 4),
        }
    except torch.cuda.OutOfMemoryError as exc:
        optimizer.zero_grad(set_to_none=True)
        _reset_cuda_stats()
        return {
            "batch_size": batch_size,
            "seq_len": seq_len,
            "prompt_len": prompt_len,
            "completion_len": comp_len,
            "oom": True,
            "error": str(exc).splitlines()[0],
        }


def _bench_online_dpo_step(
    dual_mgr: Any,
    tokenizer: Any,
    optimizer: torch.optim.Optimizer,
    *,
    num_prompts: int,
    num_generations: int,
    prompt_len: int,
    max_new_tokens: int,
    pair_batch_size: int,
    chunk_size: int,
    beta: float,
    timed_steps: int,
    device: torch.device,
) -> dict[str, Any]:
    model = dual_mgr.model
    pad_id = int(tokenizer.pad_token_id)
    vocab_size = int(getattr(model.config, "vocab_size", 32000))
    trainable_params = dual_mgr.trainable_parameters()

    # Deterministic synthetic prompts of exact length `prompt_len`
    base_prompts = torch.randint(
        10,
        min(vocab_size, 5000),
        (num_prompts, prompt_len),
        dtype=torch.long,
    )

    def _run_dpo_step() -> dict[str, float]:
        # Phase 1: On-policy rollout generation (num_prompts * num_generations)
        gen_prompts = base_prompts.repeat_interleave(num_generations, dim=0).to(device)
        gen_attn = torch.ones_like(gen_prompts)

        dual_mgr.activate_policy()
        model.eval()
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        if hasattr(model, "config"):
            model.config.use_cache = True

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t_gen0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            gen_out = model.generate(
                input_ids=gen_prompts,
                attention_mask=gen_attn,
                max_new_tokens=max_new_tokens,
                min_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                pad_token_id=pad_id,
                use_cache=True,
            )
        torch.cuda.synchronize()
        gen_sec = time.perf_counter() - t_gen0
        gen_peak_mib = torch.cuda.max_memory_allocated() / MIB

        completions_cpu = gen_out[:, prompt_len:].detach().cpu().tolist()
        del gen_out, gen_prompts, gen_attn
        torch.cuda.empty_cache()

        # Construct one (chosen, rejected) pair per prompt from generated rollouts
        pair_prompts: list[list[int]] = []
        pair_chosen: list[list[int]] = []
        pair_rejected: list[list[int]] = []
        for p_idx in range(num_prompts):
            group = completions_cpu[p_idx * num_generations : (p_idx + 1) * num_generations]
            pair_prompts.append(base_prompts[p_idx].tolist())
            pair_chosen.append(group[0])
            pair_rejected.append(group[-1])

        # Phase 2: Frozen post-SFT Reference Policy logprobs (no_grad)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t_ref0 = time.perf_counter()

        ref_chosen_list: list[torch.Tensor] = []
        ref_rejected_list: list[torch.Tensor] = []
        with dual_mgr.reference_context() as ref_model:
            if hasattr(ref_model, "config"):
                ref_model.config.use_cache = False
            for start in range(0, num_prompts, pair_batch_size):
                end = min(start + pair_batch_size, num_prompts)
                n_mb = end - start
                p_list = pair_prompts[start:end] + pair_prompts[start:end]
                c_list = pair_chosen[start:end] + pair_rejected[start:end]
                ids, attn, comp_mask = build_prompt_completion_tensors(
                    p_list,
                    c_list,
                    pad_id,
                    left_pad_prompts=True,
                    device=device,
                )
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    ref_out = compute_completion_logprobs(
                        ref_model,
                        ids,
                        attn,
                        comp_mask,
                        chunk_size=chunk_size,
                        use_cache=False,
                    )
                ref_chosen_list.append(ref_out.sum_logprobs[:n_mb].detach())
                ref_rejected_list.append(ref_out.sum_logprobs[n_mb:].detach())
                del ids, attn, comp_mask, ref_out

        torch.cuda.synchronize()
        ref_sec = time.perf_counter() - t_ref0
        ref_peak_mib = torch.cuda.max_memory_allocated() / MIB

        # Phase 3: Policy logprobs + DPO loss + backward + optimizer step
        dual_mgr.activate_policy()
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        if hasattr(model, "config"):
            model.config.use_cache = False
        model.train()

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t_train0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)

        total_loss = 0.0
        for mb_idx, start in enumerate(range(0, num_prompts, pair_batch_size)):
            end = min(start + pair_batch_size, num_prompts)
            n_mb = end - start
            p_list = pair_prompts[start:end] + pair_prompts[start:end]
            c_list = pair_chosen[start:end] + pair_rejected[start:end]
            ids, attn, comp_mask = build_prompt_completion_tensors(
                p_list,
                c_list,
                pad_id,
                left_pad_prompts=True,
                device=device,
            )
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                pi_out = compute_completion_logprobs(
                    model,
                    ids,
                    attn,
                    comp_mask,
                    chunk_size=chunk_size,
                    use_cache=False,
                )
            dpo_out = compute_dpo_loss(
                pi_out.sum_logprobs[:n_mb],
                pi_out.sum_logprobs[n_mb:],
                ref_chosen_list[mb_idx],
                ref_rejected_list[mb_idx],
                beta=beta,
            )
            scaled = dpo_out.per_example_loss.sum() / float(num_prompts)
            scaled.backward()
            total_loss += float(dpo_out.per_example_loss.detach().sum().item())
            del ids, attn, comp_mask, pi_out, dpo_out, scaled

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        torch.cuda.synchronize()
        train_sec = time.perf_counter() - t_train0
        train_peak_mib = torch.cuda.max_memory_allocated() / MIB
        peak_res_mib = torch.cuda.max_memory_reserved() / MIB

        return {
            "gen_time_sec": gen_sec,
            "ref_time_sec": ref_sec,
            "train_time_sec": train_sec,
            "total_step_time_sec": gen_sec + ref_sec + train_sec,
            "gen_peak_vram_mib": gen_peak_mib,
            "ref_peak_vram_mib": ref_peak_mib,
            "train_peak_vram_mib": train_peak_mib,
            "peak_vram_mib": max(gen_peak_mib, ref_peak_mib, train_peak_mib),
            "peak_reserved_mib": peak_res_mib,
            "loss": total_loss / max(1, num_prompts),
        }

    _reset_cuda_stats()
    try:
        # Warmup 1 step
        _run_dpo_step()
        _reset_cuda_stats()

        runs = [_run_dpo_step() for _ in range(timed_steps)]
        avg = {
            key: round(sum(r[key] for r in runs) / len(runs), 4)
            for key in (
                "gen_time_sec",
                "ref_time_sec",
                "train_time_sec",
                "total_step_time_sec",
                "loss",
            )
        }
        peak_metrics = {
            key: round(max(r[key] for r in runs), 1)
            for key in (
                "gen_peak_vram_mib",
                "ref_peak_vram_mib",
                "train_peak_vram_mib",
                "peak_vram_mib",
                "peak_reserved_mib",
            )
        }
        gen_tokens = num_prompts * num_generations * max_new_tokens
        return {
            "num_prompts": num_prompts,
            "num_generations": num_generations,
            "prompt_len": prompt_len,
            "max_new_tokens": max_new_tokens,
            "pair_batch_size": pair_batch_size,
            "chunk_size": chunk_size,
            "oom": False,
            **avg,
            **peak_metrics,
            "gen_tokens_per_sec": round(gen_tokens / max(avg["gen_time_sec"], 1e-6), 1),
        }
    except torch.cuda.OutOfMemoryError as exc:
        optimizer.zero_grad(set_to_none=True)
        _reset_cuda_stats()
        return {
            "num_prompts": num_prompts,
            "num_generations": num_generations,
            "prompt_len": prompt_len,
            "max_new_tokens": max_new_tokens,
            "pair_batch_size": pair_batch_size,
            "chunk_size": chunk_size,
            "oom": True,
            "error": str(exc).splitlines()[0],
        }


def _print_summary_table(report: dict[str, Any]) -> None:
    print("\n=== VeriRL v0.3 RTX 4070 Benchmark Summary ===")
    print(
        f"Model: {report['model_name']} | GPU: {report['gpu']['name']} "
        f"({report['gpu']['total_vram_mib']:.0f} MiB) | BF16 + LoRA r={report['lora']['r']} + GC"
    )
    print("\n[SFT Forward+Backward+Step]")
    header = (
        f"{'Batch x Seq':<14} {'Status':<8} "
        f"{'Peak VRAM (MiB)':>16} {'Step (s)':>10} {'Tok/s':>10}"
    )
    print(header)
    print("-" * 62)
    for row in report["sft_benchmarks"]:
        cfg_label = f"{row['batch_size']}x{row['seq_len']}"
        if row["oom"]:
            print(f"{cfg_label:<14} {'OOM':<8} {'-':>16} {'-':>10} {'-':>10}")
        else:
            print(
                f"{cfg_label:<14} {'OK':<8} {row['peak_vram_mib']:>16.1f} "
                f"{row['step_time_sec']:>10.4f} {row['tokens_per_sec']:>10.1f}"
            )

    dpo = report["online_dpo_benchmark"]
    print("\n[Online DPO Step (Dual-Adapter Ref + Policy)]")
    if dpo["oom"]:
        print(f"OOM: {dpo.get('error', '')}")
    else:
        print(
            f"Config: prompts={dpo['num_prompts']} x gens={dpo['num_generations']} "
            f"(prompt={dpo['prompt_len']}, new={dpo['max_new_tokens']}, "
            f"pair_bs={dpo['pair_batch_size']}, chunk={dpo['chunk_size']})"
        )
        print(
            f"Peak VRAM: {dpo['peak_vram_mib']:.1f} MiB "
            f"(gen={dpo['gen_peak_vram_mib']:.1f}, ref={dpo['ref_peak_vram_mib']:.1f}, "
            f"train={dpo['train_peak_vram_mib']:.1f}, reserved={dpo['peak_reserved_mib']:.1f} MiB)"
        )
        print(
            f"Step Time: {dpo['total_step_time_sec']:.4f} s "
            f"(gen={dpo['gen_time_sec']:.4f}s @ {dpo['gen_tokens_per_sec']:.1f} tok/s, "
            f"ref={dpo['ref_time_sec']:.4f}s, train={dpo['train_time_sec']:.4f}s)"
        )
    print()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark Qwen2.5-1.5B-Instruct (BF16 + LoRA r=16 + GC) SFT and Online DPO."
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="Hugging Face model ID or local path (default: Qwen/Qwen2.5-1.5B-Instruct).",
    )
    parser.add_argument(
        "--out",
        default="runs/bench_4070.json",
        help="Output JSON report path (default: runs/bench_4070.json).",
    )
    parser.add_argument(
        "--sft-configs",
        default="1x512,2x512,4x512,2x1024,4x1024",
        help="Comma-separated batchxseq configs for SFT sweep.",
    )
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank (default: 16).")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha (default: 32).")
    parser.add_argument("--warmup-steps", type=int, default=1, help="Warmup steps (default: 1).")
    parser.add_argument("--timed-steps", type=int, default=3, help="Timed steps (default: 3).")
    parser.add_argument("--dpo-prompts", type=int, default=2, help="Online DPO prompts/step.")
    parser.add_argument(
        "--dpo-generations",
        type=int,
        default=4,
        help="Completions generated per prompt for Online DPO.",
    )
    parser.add_argument("--dpo-prompt-len", type=int, default=256, help="Online DPO prompt tokens.")
    parser.add_argument(
        "--dpo-max-new-tokens",
        type=int,
        default=128,
        help="Online DPO generated tokens per completion.",
    )
    parser.add_argument(
        "--dpo-pair-batch-size",
        type=int,
        default=2,
        help="Preference pairs per micro-batch during Online DPO.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=128,
        help="Token chunk size for log-softmax/entropy evaluation (default: 128).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to run scripts/bench_4070.py.")

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    sft_configs = _parse_sft_configs(args.sft_configs)

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
    ).to(device)
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    base_model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        target_modules=list(DEFAULT_LORA_TARGETS),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    load_sec = time.perf_counter() - t_load0

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=2e-4,
    )

    sft_results: list[dict[str, Any]] = []
    vocab_size = int(getattr(model.config, "vocab_size", 151936))
    for batch_size, seq_len in sft_configs:
        res = _bench_sft_config(
            model,
            optimizer,
            batch_size=batch_size,
            seq_len=seq_len,
            vocab_size=vocab_size,
            pad_token_id=int(tokenizer.pad_token_id),
            warmup_steps=args.warmup_steps,
            timed_steps=args.timed_steps,
            device=device,
        )
        sft_results.append(res)

    del optimizer
    _reset_cuda_stats()

    # Transition to Online DPO via Dual-Adapter post-SFT reference management
    dual_mgr = setup_dual_adapter_policy(
        model,
        ref_adapter_name="ref",
        policy_adapter_name="policy",
        delete_source_adapter=True,
    )
    dpo_optimizer = torch.optim.AdamW(dual_mgr.trainable_parameters(), lr=5e-5)

    dpo_result = _bench_online_dpo_step(
        dual_mgr,
        tokenizer,
        dpo_optimizer,
        num_prompts=args.dpo_prompts,
        num_generations=args.dpo_generations,
        prompt_len=args.dpo_prompt_len,
        max_new_tokens=args.dpo_max_new_tokens,
        pair_batch_size=args.dpo_pair_batch_size,
        chunk_size=args.chunk_size,
        beta=0.1,
        timed_steps=args.timed_steps,
        device=device,
    )

    total_vram_mib = props.total_memory / MIB
    safe_sft = [
        r
        for r in sft_results
        if not r["oom"] and r.get("peak_reserved_mib", 0.0) <= total_vram_mib
    ]
    if not safe_sft:
        safe_sft = [r for r in sft_results if not r["oom"]]
    max_safe_sft = (
        max(safe_sft, key=lambda r: (r["batch_size"] * r["seq_len"], r["batch_size"]))
        if safe_sft
        else None
    )

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "model_name": args.model,
        "model_load_time_sec": round(load_sec, 2),
        "gpu": {
            "name": props.name,
            "total_vram_mib": round(props.total_memory / MIB, 1),
            "cuda_version": torch.version.cuda,
            "torch_version": torch.__version__,
        },
        "lora": {
            "r": args.lora_r,
            "alpha": args.lora_alpha,
            "target_modules": list(DEFAULT_LORA_TARGETS),
            "total_params": total_params,
            "trainable_params": trainable_params_count,
            "trainable_pct": round(100.0 * trainable_params_count / max(1, total_params), 3),
            "dtype": "bfloat16",
            "gradient_checkpointing": True,
        },
        "sft_benchmarks": sft_results,
        "max_safe_sft_config": max_safe_sft,
        "online_dpo_benchmark": dpo_result,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    _print_summary_table(report)
    print(f"Saved JSON report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
