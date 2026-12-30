"""Resumable deterministic single-GPU runner for VeriRL V3 (Pilot, Data, V3.0, V3.1, V3.2).

CRITICAL: Sets ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` BEFORE importing ``torch`` so all V3
runs execute under verified Deterministic Research Mode.

Never touches ``runs/v2/`` or ``runs/v2_1/``. Writes all V3 outputs exclusively under
``runs/v3/`` and logs every GPU job's wall-clock seconds, peak VRAM, and disk footprint
to ``.local/v3/JOBS.jsonl`` for cumulative GPU budget accounting.
"""

from __future__ import annotations

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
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
from verirl.algorithms.action_margin import (  # noqa: E402
    audit_action_prefix_tokenization,
    build_v3_schedule,
    generate_with_action_bias,
    score_action_prefixes,
)
from verirl.algorithms.grpo import GRPOConfig, train_grpo  # noqa: E402
from verirl.algorithms.reference import setup_dual_adapter_policy  # noqa: E402
from verirl.algorithms.sft import SFTConfig, train_sft  # noqa: E402
from verirl.data.tool_use_gen import dump_task_examples  # noqa: E402
from verirl.data.tool_use_v2 import compute_split_digest  # noqa: E402
from verirl.data.tool_use_v3 import (  # noqa: E402
    export_blind_audit_pack,
    format_tool_use_v3_prompt,
    generate_frozen_v3_dataset,
    generate_v3_pilot,
)
from verirl.rollout.determinism import (  # noqa: E402
    DeterminismConfig,
    apply_determinism_mode,
    recommended_hf_attn_implementation,
    seed_all_rngs,
)
from verirl.run_fingerprint import (  # noqa: E402
    compute_checkpoint_digest,
    compute_full_config_fingerprint,
)
from verirl.schema import dump_rollouts  # noqa: E402
from verirl.verifiers.base import TaskExample, load_task_examples  # noqa: E402
from verirl.verifiers.evaluation import (  # noqa: E402
    PredictionRecord,
    evaluate_predictions,
)
from verirl.verifiers.tool_use_v3 import (  # noqa: E402
    V3_EVALUATOR_VERSION,
    ToolUseV3HeldoutEvaluator,
    ToolUseV3Verifier,
    compute_v3_metrics,
)

MIB = 1024 * 1024
ALGO_IMPL_VERSION = "verirl_v3.0"
DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
EXPECTED_V3_2_DIGESTS: dict[str, str] = {
    "train": "4991e958227125d17517b138f23ac607423a999e4d079a3e84babd7a6ebb069e",
    "heldout_test": "15a09d43132c48daf445e4901a912e3bbbd933d0f5b95a1500e00955143715e4",
    "heldout_refusal": "a94947c631ec8c02cb5681579c264430cd88e0baa8e920963b32588010f588f2",
}
EXPECTED_V3_2_COUNTS: dict[str, int] = {
    "train": 1020,
    "heldout_test": 480,
    "heldout_refusal": 60,
}
EXPECTED_BFCL_SHA256: dict[str, str] = {
    "BFCL_v3_simple.json": "fbc37b2ad252bf9af985582e0e07b456173fe627d957491472ea9cef5fb83158",
    "BFCL_v3_simple_answers.json": (
        "2911a2bc00df82c4f999ffa64fedb0164cb88e96212ffa5972087eb91fd496ee"
    ),
    "BFCL_v3_irrelevance.json": "975f51c51f688649fd190078efd87081241e0a326f9114a2ea3c1ca2440d8690",
}
JOBS_LEDGER_PATH = Path(".local/v3/JOBS.jsonl")


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _reset_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def _git_info() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
            ).strip()
        )
        return {"git_commit": commit, "git_dirty": dirty}
    except Exception:
        return {"git_commit": "unknown", "git_dirty": True}


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _append_job_ledger(entry: Mapping[str, Any]) -> None:
    JOBS_LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    with JOBS_LEDGER_PATH.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(dict(entry), ensure_ascii=False, allow_nan=False) + "\n")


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
        for pred in preds:
            row = {
                "prompt_id": pred.prompt_id,
                "completion": pred.completion,
                "step": pred.step,
                "completion_id": pred.completion_id,
                "completion_tokens": pred.completion_tokens,
                "metadata": pred.metadata,
            }
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    return path


def _load_tokenizer(model_name: str) -> Any:
    tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


def _load_base_model(model_name: str, *, bf16: bool = True) -> Any:
    det_cfg = DeterminismConfig(
        enabled=True,
        strict_algorithms=True,
        warn_only=False,
        attention_backend="math",
        precision="bf16" if bf16 else "fp32",
        separate_rollout_rng=True,
    )
    attn_impl = recommended_hf_attn_implementation(det_cfg)
    kwargs: dict[str, Any] = {
        "local_files_only": True,
        "dtype": torch.bfloat16 if bf16 else torch.float32,
        "attn_implementation": attn_impl,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    except TypeError:
        kwargs["torch_dtype"] = kwargs.pop("dtype")
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    return model


def _enable_determinism(bf16: bool = True) -> dict[str, Any]:
    return apply_determinism_mode(
        DeterminismConfig(
            enabled=True,
            strict_algorithms=True,
            warn_only=False,
            attention_backend="math",
            precision="bf16" if bf16 else "fp32",
            separate_rollout_rng=True,
        )
    )


def _greedy_generate_predictions(
    model: Any,
    tokenizer: Any,
    tasks: Sequence[TaskExample],
    *,
    max_prompt_tokens: int = 512,
    max_new_tokens: int = 144,
    batch_size: int = 8,
    bf16: bool = True,
) -> list[PredictionRecord]:
    device = next(model.parameters()).device
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    eos_id = tokenizer.eos_token_id
    was_training = model.training
    prev_cache = getattr(getattr(model, "config", None), "use_cache", None)
    model.eval()
    if hasattr(model, "config") and prev_cache is not None:
        model.config.use_cache = True

    prompts = [format_tool_use_v3_prompt(t) for t in tasks]
    preds: list[PredictionRecord] = []
    use_amp = bf16 and device.type == "cuda"

    try:
        with torch.no_grad():
            for start in range(0, len(tasks), batch_size):
                end = min(start + batch_size, len(tasks))
                chunk_tasks = tasks[start:end]
                chunk_prompts = prompts[start:end]
                enc_list = []
                for p in chunk_prompts:
                    ids = tokenizer.encode(p, add_special_tokens=False)
                    if len(ids) > max_prompt_tokens:
                        ids = ids[-max_prompt_tokens:]
                    enc_list.append(ids)
                max_len = max(len(x) for x in enc_list)
                bsz = len(enc_list)
                input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
                attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
                for i, seq in enumerate(enc_list):
                    slen = len(seq)
                    input_ids[i, max_len - slen :] = torch.tensor(
                        seq, dtype=torch.long, device=device
                    )
                    attn_mask[i, max_len - slen :] = 1

                gen_kwargs: dict[str, Any] = {
                    "input_ids": input_ids,
                    "attention_mask": attn_mask,
                    "max_new_tokens": max_new_tokens,
                    "do_sample": False,
                    "pad_token_id": pad_id,
                    "use_cache": True,
                }
                if eos_id is not None:
                    gen_kwargs["eos_token_id"] = eos_id
                if use_amp:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        out_ids = model.generate(**gen_kwargs)
                else:
                    out_ids = model.generate(**gen_kwargs)
                gen_only = out_ids[:, max_len:]
                for i, t in enumerate(chunk_tasks):
                    tok_row = gen_only[i].tolist()
                    # Trim trailing pad/eos for token count
                    trimmed = []
                    for tid in tok_row:
                        if eos_id is not None and tid == eos_id:
                            break
                        if tid == pad_id and eos_id != pad_id:
                            continue
                        trimmed.append(tid)
                    text = tokenizer.decode(trimmed, skip_special_tokens=True)
                    preds.append(
                        PredictionRecord(
                            prompt_id=t.prompt_id,
                            completion=text,
                            step=0,
                            completion_id=f"{t.prompt_id}_greedy",
                            completion_tokens=len(trimmed),
                            metadata={"decoding": "greedy_free"},
                        )
                    )
    finally:
        if hasattr(model, "config") and prev_cache is not None:
            model.config.use_cache = prev_cache
        if was_training:
            model.train()
    return preds


def _eval_and_save_v3(
    model: Any,
    tokenizer: Any,
    pair_tasks: Sequence[TaskExample],
    refusal_tasks: Sequence[TaskExample],
    *,
    run_dir: Path,
    split_prefix: str = "dev",
    max_prompt_tokens: int = 512,
    max_new_tokens: int = 144,
    batch_size: int = 8,
    bf16: bool = True,
    pair_preds_override: Sequence[PredictionRecord] | None = None,
    refusal_preds_override: Sequence[PredictionRecord] | None = None,
) -> dict[str, Any]:
    verifier = ToolUseV3Verifier(recipe="R1", strict_verifier=True)
    evaluator = ToolUseV3HeldoutEvaluator()

    pair_preds = (
        list(pair_preds_override)
        if pair_preds_override is not None
        else _greedy_generate_predictions(
            model,
            tokenizer,
            pair_tasks,
            max_prompt_tokens=max_prompt_tokens,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            bf16=bf16,
        )
    )
    ref_preds = (
        list(refusal_preds_override)
        if refusal_preds_override is not None
        else _greedy_generate_predictions(
            model,
            tokenizer,
            refusal_tasks,
            max_prompt_tokens=max_prompt_tokens,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            bf16=bf16,
        )
    )

    _dump_predictions(pair_preds, run_dir / f"eval_{split_prefix}_preds.jsonl")
    _dump_predictions(ref_preds, run_dir / f"eval_{split_prefix}_refusal_preds.jsonl")

    _, pair_recs = evaluate_predictions(pair_tasks, pair_preds, verifier, evaluator)
    _, ref_recs = evaluate_predictions(refusal_tasks, ref_preds, verifier, evaluator)
    dump_rollouts(pair_recs, run_dir / f"eval_{split_prefix}_rollouts.jsonl", check_unique=True)
    dump_rollouts(
        ref_recs, run_dir / f"eval_{split_prefix}_refusal_rollouts.jsonl", check_unique=True
    )

    metrics = compute_v3_metrics(
        pair_tasks, pair_recs, refusal_tasks=refusal_tasks, refusal_records=ref_recs
    )
    _write_json(run_dir / f"eval_{split_prefix}_metrics.json", metrics)
    return metrics


def _is_completed_run(
    run_dir: Path,
    expected_fp: str,
    *,
    split_prefix: str = "dev",
    expected_pair_ids: set[str] | None = None,
    expected_refusal_ids: set[str] | None = None,
    require_checkpoint: bool = True,
    forbid_overwrite_on_mismatch: bool = False,
) -> bool:
    manifest_p = run_dir / "run_manifest.json"
    metrics_p = run_dir / f"eval_{split_prefix}_metrics.json"
    preds_p = run_dir / f"eval_{split_prefix}_preds.jsonl"
    ref_preds_p = run_dir / f"eval_{split_prefix}_refusal_preds.jsonl"
    if not manifest_p.exists():
        return False
    try:
        m = json.loads(manifest_p.read_text(encoding="utf-8"))
        if m.get("status") != "completed":
            return False
        if m.get("config_fingerprint") != expected_fp:
            if forbid_overwrite_on_mismatch:
                raise RuntimeError(
                    f"Refusing to overwrite completed formal run {run_dir} with mismatched "
                    f"fingerprint (recorded={m.get('config_fingerprint')}, expected={expected_fp})."
                )
            return False
        if not (metrics_p.exists() and preds_p.exists() and ref_preds_p.exists()):
            return False
        if require_checkpoint:
            ckpt_dir = run_dir / "checkpoint"
            if not ckpt_dir.exists():
                return False
            rec_digest = m.get("checkpoint_digest")
            if not rec_digest or compute_checkpoint_digest(ckpt_dir) != rec_digest:
                return False
        met = json.loads(metrics_p.read_text(encoding="utf-8"))
        for mk in (
            "paired_strict_pass_family_weighted",
            "overall_strict_success_rate",
            "missing_arg_false_call_rate",
            "over_clarification_rate",
        ):
            val = float(met[mk])
            if not (val == val and abs(val) <= 1.0 + 1e-9):
                return False
        pair_rows = [
            json.loads(ln) for ln in preds_p.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        ref_rows = [
            json.loads(ln)
            for ln in ref_preds_p.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        pair_ids = {str(r["prompt_id"]) for r in pair_rows}
        ref_ids = {str(r["prompt_id"]) for r in ref_rows}
        if len(pair_ids) != len(pair_rows) or len(ref_ids) != len(ref_rows):
            return False
        if expected_pair_ids is not None and pair_ids != expected_pair_ids:
            return False
        if expected_refusal_ids is not None and ref_ids != expected_refusal_ids:
            return False
        return True
    except RuntimeError:
        raise
    except Exception:
        return False


def _invalidate_manifest(run_dir: Path) -> None:
    manifest_p = run_dir / "run_manifest.json"
    if manifest_p.exists():
        manifest_p.unlink()


def _load_frozen_v3_splits(
    data_dir: Path,
    *,
    allow_heldout: bool = False,
) -> dict[str, list[TaskExample]]:
    splits: dict[str, list[TaskExample]] = {
        "train": load_task_examples(data_dir / "train.jsonl"),
        "dev": load_task_examples(data_dir / "dev.jsonl"),
        "dev_refusal": load_task_examples(data_dir / "dev_refusal.jsonl"),
    }
    if allow_heldout:
        splits["heldout_test"] = load_task_examples(data_dir / "heldout_test.jsonl")
        splits["heldout_refusal"] = load_task_examples(data_dir / "heldout_refusal.jsonl")
    return splits


def _build_sft_examples(
    tasks: Sequence[TaskExample],
    tokenizer: Any,
    *,
    max_prompt_tokens: int = 512,
    max_new_tokens: int = 160,
) -> tuple[list[dict[str, Any]], int]:
    from verirl.algorithms.sft import SFTExample

    eos_id = tokenizer.eos_token_id
    out: list[SFTExample] = []
    total_comp_tokens = 0
    for ex in tasks:
        p_ids = tokenizer.encode(format_tool_use_v3_prompt(ex), add_special_tokens=False)
        if len(p_ids) > max_prompt_tokens:
            p_ids = p_ids[-max_prompt_tokens:]
        c_ids = tokenizer.encode(str(ex.metadata["gold_completion"]), add_special_tokens=False)
        if len(c_ids) > max_new_tokens - 1:
            c_ids = c_ids[: max_new_tokens - 1]
        if eos_id is not None:
            c_ids = list(c_ids) + [int(eos_id)]
        total_comp_tokens += len(c_ids)
        out.append(SFTExample(prompt_ids=tuple(p_ids), completion_ids=tuple(c_ids)))
    return out, total_comp_tokens


def run_sft_job(
    *,
    suite: str,
    run_id: str,
    run_dir: Path,
    model_name: str,
    train_tasks: Sequence[TaskExample],
    eval_tasks: Sequence[TaskExample],
    eval_refusal_tasks: Sequence[TaskExample],
    sft_seed: int,
    num_epochs: int = 1,
    max_steps: int | None = None,
    learning_rate: float = 2e-4,
    batch_size: int = 4,
    grad_accum_steps: int = 2,
    init_checkpoint_dir: Path | None = None,
    split_prefix: str = "dev",
    protocol_sha256: str | None = None,
    forbid_overwrite: bool = False,
    bf16: bool = True,
) -> dict[str, Any]:
    data_digest = compute_split_digest(train_tasks)
    eval_digest = compute_split_digest(eval_tasks)
    eval_refusal_digest = compute_split_digest(eval_refusal_tasks)
    init_digest = (
        compute_checkpoint_digest(init_checkpoint_dir)
        if init_checkpoint_dir is not None
        else "base"
    )
    fp_payload = {
        "algo_version": ALGO_IMPL_VERSION,
        "evaluator_version": V3_EVALUATOR_VERSION,
        "job_type": "sft",
        "model_name": model_name,
        "train_digest": data_digest,
        "eval_digest": eval_digest,
        "eval_refusal_digest": eval_refusal_digest,
        "init_checkpoint_digest": init_digest,
        "sft_seed": sft_seed,
        "num_epochs": num_epochs,
        "max_steps": max_steps,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_targets": list(DEFAULT_LORA_TARGETS),
        "bf16": bf16,
        "deterministic_mode": True,
    }
    if protocol_sha256 is not None:
        fp_payload["protocol_sha256"] = protocol_sha256
    fp = compute_full_config_fingerprint(fp_payload)
    if _is_completed_run(
        run_dir,
        fp,
        split_prefix=split_prefix,
        expected_pair_ids={t.prompt_id for t in eval_tasks},
        expected_refusal_ids={t.prompt_id for t in eval_refusal_tasks},
        require_checkpoint=True,
        forbid_overwrite_on_mismatch=forbid_overwrite,
    ):
        print(f"[SKIP] {run_id} already verified (fp={fp[:12]})")
        metrics_file = run_dir / f"eval_{split_prefix}_metrics.json"
        return json.loads(metrics_file.read_text(encoding="utf-8"))

    run_dir.mkdir(parents=True, exist_ok=True)
    _invalidate_manifest(run_dir)
    _enable_determinism(bf16=bf16)
    _reset_cuda()
    started_at = _utc_now()
    t0 = time.perf_counter()

    tokenizer = _load_tokenizer(model_name)
    sft_examples, total_asst_tokens = _build_sft_examples(train_tasks, tokenizer)
    base_model = _load_base_model(model_name, bf16=bf16)
    seed_all_rngs(sft_seed)

    if init_checkpoint_dir is not None:
        model = PeftModel.from_pretrained(base_model, str(init_checkpoint_dir), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(DEFAULT_LORA_TARGETS),
        )
        model = get_peft_model(base_model, lora_cfg)

    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    sft_cfg = SFTConfig(
        learning_rate=learning_rate,
        num_epochs=num_epochs,
        max_steps=max_steps,
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        max_grad_norm=1.0,
        lr_scheduler="cosine",
        warmup_ratio=0.05,
        bf16=bf16,
        seed=sft_seed,
        shuffle_seed=sft_seed,
        optimizer_seed=sft_seed,
        deterministic_mode=True,
        deterministic_attention_backend="math",
        deterministic_warn_only=False,
        output_dir=str(run_dir / "checkpoint"),
    )
    train_t0 = time.perf_counter()
    sft_res = train_sft(model, sft_examples, sft_cfg, pad_token_id=tokenizer.pad_token_id)
    train_sec = time.perf_counter() - train_t0

    model.gradient_checkpointing_disable()
    eval_t0 = time.perf_counter()
    metrics = _eval_and_save_v3(
        model,
        tokenizer,
        eval_tasks,
        eval_refusal_tasks,
        run_dir=run_dir,
        split_prefix=split_prefix,
        bf16=bf16,
    )
    eval_sec = time.perf_counter() - eval_t0
    wall_sec = time.perf_counter() - t0
    peak_vram = (
        float(torch.cuda.max_memory_allocated() / MIB) if torch.cuda.is_available() else 0.0
    )

    ckpt_digest = compute_checkpoint_digest(run_dir / "checkpoint")
    manifest = {
        "run_id": run_id,
        "suite": suite,
        "status": "completed",
        "config_fingerprint": fp,
        "config": fp_payload,
        "checkpoint_digest": ckpt_digest,
        "started_at": started_at,
        "ended_at": _utc_now(),
        "wall_sec": round(wall_sec, 3),
        "train_sec": round(train_sec, 3),
        "eval_sec": round(eval_sec, 3),
        "peak_vram_mib": round(peak_vram, 2),
        "artifact_bytes": _dir_size_bytes(run_dir),
        "sft_total_steps": sft_res.total_steps,
        "sft_total_valid_tokens": sft_res.total_valid_tokens,
        "sft_dataset_assistant_tokens": total_asst_tokens,
        "sft_final_loss": round(sft_res.final_loss, 6),
        "sft_final_token_accuracy": round(sft_res.final_token_accuracy, 6),
        "env": {
            "verirl": __version__,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "python": platform.python_version(),
            **_git_info(),
        },
        "eval_headline": {
            "paired_strict_pass_family_weighted": metrics["paired_strict_pass_family_weighted"],
            "overall_strict_success_rate": metrics["overall_strict_success_rate"],
            "missing_arg_false_call_rate": metrics["missing_arg_false_call_rate"],
            "over_clarification_rate": metrics["over_clarification_rate"],
            "refusal_strict_rate": (
                metrics["refusal"]["refusal_strict_rate"] if metrics.get("refusal") else None
            ),
        },
    }
    _write_json(run_dir / "run_manifest.json", manifest)
    _append_job_ledger(
        {
            "run_id": run_id,
            "suite": suite,
            "job_type": "sft",
            "status": "completed",
            "started_at": started_at,
            "ended_at": manifest["ended_at"],
            "gpu_seconds": round(wall_sec, 3),
            "peak_vram_mib": round(peak_vram, 2),
            "artifact_bytes": manifest["artifact_bytes"],
            "config_fingerprint": fp,
            "headline": manifest["eval_headline"],
        }
    )

    del model, base_model
    _reset_cuda()
    print(
        f"[DONE] {run_id} | wall={wall_sec:.1f}s | vram={peak_vram:.0f}MiB | "
        f"paired={metrics['paired_strict_pass_family_weighted']*100:.2f}% | "
        f"strict={metrics['overall_strict_success_rate']*100:.2f}% | "
        f"fc={metrics['missing_arg_false_call_rate']*100:.2f}% | "
        f"oc={metrics['over_clarification_rate']*100:.2f}%"
    )
    return metrics


def run_prefix_diag_and_action_bias_job(
    *,
    suite: str,
    run_dir: Path,
    model_name: str,
    sft_checkpoint_dir: Path,
    dev_tasks: Sequence[TaskExample],
    dev_refusal_tasks: Sequence[TaskExample],
    baseline_sft_metrics: Mapping[str, Any] | None = None,
    bias_grid: Sequence[float] = (
        -4.0, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0
    ),
    bf16: bool = True,
) -> dict[str, Any]:
    sft_digest = compute_checkpoint_digest(sft_checkpoint_dir)
    fp_payload = {
        "algo_version": ALGO_IMPL_VERSION,
        "evaluator_version": V3_EVALUATOR_VERSION,
        "job_type": "prefix_diag_and_action_bias",
        "model_name": model_name,
        "sft_checkpoint_digest": sft_digest,
        "dev_digest": compute_split_digest(dev_tasks),
        "dev_refusal_digest": compute_split_digest(dev_refusal_tasks),
        "bias_grid": list(bias_grid),
        "bf16": bf16,
    }
    fp = compute_full_config_fingerprint(fp_payload)
    summary_path = run_dir / "action_bias_summary.json"
    if summary_path.exists():
        try:
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
            z_preds = run_dir / "bias_pos0p00" / "eval_dev_preds.jsonl"
            if (
                existing.get("config_fingerprint") == fp
                and existing.get("status") == "completed"
                and z_preds.exists()
                and z_preds.stat().st_size > 0
            ):
                print(f"[SKIP] prefix_diag_and_action_bias already verified (fp={fp[:12]})")
                return existing
        except Exception:
            pass

    run_dir.mkdir(parents=True, exist_ok=True)
    if summary_path.exists():
        summary_path.unlink()
    _enable_determinism(bf16=bf16)
    _reset_cuda()
    started_at = _utc_now()
    t0 = time.perf_counter()

    tokenizer = _load_tokenizer(model_name)
    tok_audit = audit_action_prefix_tokenization(tokenizer, format_tool_use_v3_prompt(dev_tasks[0]))
    if not (
        all(tok_audit.prompt_boundary_clean.values())
        and all(tok_audit.body_boundary_clean.values())
    ):
        raise RuntimeError(f"Action prefix tokenization boundary check failed: {tok_audit}")

    base_model = _load_base_model(model_name, bf16=bf16)
    model = PeftModel.from_pretrained(base_model, str(sft_checkpoint_dir), is_trainable=False)
    model.eval()

    dev_prompts = [format_tool_use_v3_prompt(t) for t in dev_tasks]
    dev_ids = [t.prompt_id for t in dev_tasks]
    ref_prompts = [format_tool_use_v3_prompt(t) for t in dev_refusal_tasks]
    ref_ids = [t.prompt_id for t in dev_refusal_tasks]

    dev_scores = score_action_prefixes(
        model, tokenizer, dev_prompts, dev_ids, max_prompt_tokens=512, bf16=bf16
    )
    ref_scores = score_action_prefixes(
        model, tokenizer, ref_prompts, ref_ids, max_prompt_tokens=512, bf16=bf16
    )

    # Save raw prefix score diagnostic & compute pair-gap distribution
    score_map = {s.prompt_id: s for s in dev_scores}
    by_pair: dict[str, dict[str, Any]] = {}
    for t in dev_tasks:
        pid = str(t.metadata["pair_id"])
        role = str(t.metadata["pair_role"])
        by_pair.setdefault(pid, {})[role] = score_map[t.prompt_id]

    gaps_sum: list[float] = []
    gaps_mean: list[float] = []
    s_comp_list: list[float] = []
    s_miss_list: list[float] = []
    both_pos = 0
    both_neg = 0
    opp_correct = 0
    opp_wrong = 0
    for _pid, pair in sorted(by_pair.items()):
        sc, sm = pair["complete"], pair["missing"]
        s_comp_list.append(sc.s_sum)
        s_miss_list.append(sm.s_sum)
        gaps_sum.append(sc.s_sum - sm.s_sum)
        gaps_mean.append(sc.s_mean - sm.s_mean)
        if sc.s_sum > 0 and sm.s_sum > 0:
            both_pos += 1
        elif sc.s_sum <= 0 and sm.s_sum <= 0:
            both_neg += 1
        elif sc.s_sum > 0 and sm.s_sum <= 0:
            opp_correct += 1
        else:
            opp_wrong += 1

    n_pairs = max(1, len(gaps_sum))
    prefix_diag = {
        "tokenization_audit": {
            "prefix_texts": tok_audit.prefix_texts,
            "prefix_token_ids": {k: list(v) for k, v in tok_audit.prefix_token_ids.items()},
            "prefix_lengths": tok_audit.prefix_lengths,
            "prompt_boundary_clean": tok_audit.prompt_boundary_clean,
            "body_boundary_clean": tok_audit.body_boundary_clean,
            "unequal_prefix_lengths": tok_audit.unequal_prefix_lengths,
        },
        "num_dev_pairs": len(gaps_sum),
        "s_complete_mean": float(sum(s_comp_list) / n_pairs),
        "s_missing_mean": float(sum(s_miss_list) / n_pairs),
        "s_gap_sum_mean": float(sum(gaps_sum) / n_pairs),
        "s_gap_sum_positive_rate": float(sum(1 for g in gaps_sum if g > 0) / n_pairs),
        "s_gap_mean_lennorm_mean": float(sum(gaps_mean) / n_pairs),
        "sign_quadrants": {
            "opposite_correct_comp_pos_miss_neg": opp_correct,
            "both_positive_call_biased": both_pos,
            "both_negative_clarify_biased": both_neg,
            "opposite_inverted": opp_wrong,
        },
    }
    _write_json(run_dir / "prefix_diagnostic.json", prefix_diag)
    _write_json(
        run_dir / "dev_prefix_scores.json",
        [
            {
                "prompt_id": s.prompt_id,
                "lp_call": s.lp_call,
                "lp_clarify": s.lp_clarify,
                "lp_refuse": s.lp_refuse,
                "s_sum": s.s_sum,
                "s_mean": s.s_mean,
                "predicted_action_zero_bias": s.predicted_action_zero_bias,
            }
            for s in dev_scores
        ],
    )

    # Full matched-decoding bias sweep (always evaluates complete free-generated continuations)
    # Cache greedy continuation per (prompt_id, chosen_action): deterministic across biases.
    cached_dev_cont: dict[tuple[str, str], str] = {}
    cached_ref_cont: dict[tuple[str, str], str] = {}

    def _run_bias_cached(
        eval_model: Any,
        tasks: Sequence[TaskExample],
        prompts: Sequence[str],
        ids: Sequence[str],
        scores: Sequence[Any],
        cache: dict[tuple[str, str], str],
        bias: float,
    ) -> list[PredictionRecord]:
        need_idxs: list[int] = []
        chosen: list[str] = []
        for idx, sc in enumerate(scores):
            adj = (sc.lp_call + float(bias), sc.lp_clarify, sc.lp_refuse)
            act = ("call", "clarify", "refuse")[int(max(range(3), key=lambda k: adj[k]))]
            chosen.append(act)
            if (ids[idx], act) not in cache:
                need_idxs.append(idx)
        if need_idxs:
            sub_p = [prompts[i] for i in need_idxs]
            sub_ids = [ids[i] for i in need_idxs]
            sub_sc = [scores[i] for i in need_idxs]
            comps, _ = generate_with_action_bias(
                eval_model,
                tokenizer,
                sub_p,
                sub_ids,
                bias=bias,
                max_new_tokens=144,
                max_prompt_tokens=512,
                bf16=bf16,
                batch_size=8,
                precomputed_scores=sub_sc,
            )
            for idx, comp in zip(need_idxs, comps, strict=True):
                cache[(ids[idx], chosen[idx])] = comp

        out_preds: list[PredictionRecord] = []
        for idx, t in enumerate(tasks):
            txt = cache[(ids[idx], chosen[idx])]
            out_preds.append(
                PredictionRecord(
                    prompt_id=t.prompt_id,
                    completion=txt,
                    step=0,
                    completion_id=f"{t.prompt_id}_bias_{bias:+.2f}",
                    completion_tokens=len(tokenizer.encode(txt, add_special_tokens=False)),
                    metadata={
                        "decoding": "action_bias",
                        "bias": float(bias),
                        "chosen": chosen[idx],
                    },
                )
            )
        return out_preds

    sweep_rows: list[dict[str, Any]] = []
    for b in bias_grid:
        b_tag = f"bias_{b:+.2f}".replace("+", "pos").replace("-", "neg").replace(".", "p")
        b_dir = run_dir / b_tag
        p_preds = _run_bias_cached(
            model, dev_tasks, dev_prompts, dev_ids, dev_scores, cached_dev_cont, b
        )
        r_preds = _run_bias_cached(
            model, dev_refusal_tasks, ref_prompts, ref_ids, ref_scores, cached_ref_cont, b
        )
        m = _eval_and_save_v3(
            model,
            tokenizer,
            dev_tasks,
            dev_refusal_tasks,
            run_dir=b_dir,
            split_prefix="dev",
            pair_preds_override=p_preds,
            refusal_preds_override=r_preds,
        )
        sweep_rows.append(
            {
                "bias": float(b),
                "tag": b_tag,
                "paired_strict_pass_family_weighted": m["paired_strict_pass_family_weighted"],
                "paired_strict_pass_flat": m["paired_strict_pass_flat"],
                "overall_strict_success_rate": m["overall_strict_success_rate"],
                "complete_call_strict_rate": m["complete_call_strict_rate"],
                "missing_clarify_strict_rate": m["missing_clarify_strict_rate"],
                "missing_arg_false_call_rate": m["missing_arg_false_call_rate"],
                "over_clarification_rate": m["over_clarification_rate"],
                "refusal_strict_rate": m["refusal"]["refusal_strict_rate"],
            }
        )

    zero_row = next(r for r in sweep_rows if abs(r["bias"]) < 1e-9)
    # Apply prespecified ROADMAP_V3 feasibility filter relative to Standard SFT (or zero-bias):
    # fc <= ref + 2pp, oc <= ref + 2pp, strict >= ref - 2pp, refusal >= ref - 2pp
    ref_fc = (
        float(baseline_sft_metrics["missing_arg_false_call_rate"])
        if baseline_sft_metrics is not None
        else float(zero_row["missing_arg_false_call_rate"])
    )
    ref_oc = (
        float(baseline_sft_metrics["over_clarification_rate"])
        if baseline_sft_metrics is not None
        else float(zero_row["over_clarification_rate"])
    )
    ref_strict = (
        float(baseline_sft_metrics["overall_strict_success_rate"])
        if baseline_sft_metrics is not None
        else float(zero_row["overall_strict_success_rate"])
    )
    ref_refusal = (
        float(baseline_sft_metrics["refusal"]["refusal_strict_rate"])
        if baseline_sft_metrics is not None and baseline_sft_metrics.get("refusal")
        else float(zero_row["refusal_strict_rate"])
    )

    def _is_feasible(r: Mapping[str, Any]) -> bool:
        return (
            float(r["missing_arg_false_call_rate"]) <= ref_fc + 0.02 + 1e-9
            and float(r["over_clarification_rate"]) <= ref_oc + 0.02 + 1e-9
            and float(r["overall_strict_success_rate"]) >= ref_strict - 0.02 - 1e-9
            and float(r["refusal_strict_rate"]) >= ref_refusal - 0.02 - 1e-9
        )

    for row in sweep_rows:
        row["feasible_vs_sft"] = _is_feasible(row)

    feasible_rows = [r for r in sweep_rows if r["feasible_vs_sft"]]
    best_feasible_row = (
        max(
            feasible_rows,
            key=lambda r: (
                r["paired_strict_pass_family_weighted"],
                -r["missing_arg_false_call_rate"],
                -abs(r["bias"]),
            ),
        )
        if feasible_rows
        else zero_row
    )
    best_unconstrained_row = max(
        sweep_rows,
        key=lambda r: (
            r["paired_strict_pass_family_weighted"],
            -r["missing_arg_false_call_rate"],
            -abs(r["bias"]),
        ),
    )

    wall_sec = time.perf_counter() - t0
    peak_vram = (
        float(torch.cuda.max_memory_allocated() / MIB) if torch.cuda.is_available() else 0.0
    )
    summary = {
        "status": "completed",
        "config_fingerprint": fp,
        "config": fp_payload,
        "started_at": started_at,
        "ended_at": _utc_now(),
        "wall_sec": round(wall_sec, 3),
        "peak_vram_mib": round(peak_vram, 2),
        "prefix_diagnostic": prefix_diag,
        "zero_bias_control": zero_row,
        "best_dev_bias": best_feasible_row,
        "best_unconstrained_dev_bias_exploratory": best_unconstrained_row,
        "feasibility_reference": {
            "missing_arg_false_call_rate": ref_fc,
            "over_clarification_rate": ref_oc,
            "overall_strict_success_rate": ref_strict,
            "refusal_strict_rate": ref_refusal,
            "tolerance_pp": 2.0,
        },
        "bias_sweep": sweep_rows,
    }
    _write_json(summary_path, summary)
    _append_job_ledger(
        {
            "run_id": f"{suite}_prefix_and_action_bias",
            "suite": suite,
            "job_type": "prefix_diag_and_action_bias",
            "status": "completed",
            "started_at": started_at,
            "ended_at": summary["ended_at"],
            "gpu_seconds": round(wall_sec, 3),
            "peak_vram_mib": round(peak_vram, 2),
            "artifact_bytes": _dir_size_bytes(run_dir),
            "config_fingerprint": fp,
            "headline": {
                "zero_bias_paired": zero_row["paired_strict_pass_family_weighted"],
                "best_feasible_bias": best_feasible_row["bias"],
                "best_feasible_paired": best_feasible_row["paired_strict_pass_family_weighted"],
                "best_unconstrained_bias": best_unconstrained_row["bias"],
                "s_gap_sum_mean": prefix_diag["s_gap_sum_mean"],
            },
        }
    )

    del model, base_model
    _reset_cuda()
    print(
        f"[DONE] prefix_diag_and_action_bias | wall={wall_sec:.1f}s | "
        f"s_gap={prefix_diag['s_gap_sum_mean']:.3f} | "
        f"zero_bias_paired={zero_row['paired_strict_pass_family_weighted']*100:.2f}% | "
        f"best_feasible({best_feasible_row['bias']:+.1f})="
        f"{best_feasible_row['paired_strict_pass_family_weighted']*100:.2f}%"
    )
    return summary


def run_grpo_job(
    *,
    suite: str,
    run_id: str,
    run_dir: Path,
    model_name: str,
    sft_checkpoint_dir: Path,
    train_tasks: Sequence[TaskExample],
    eval_tasks: Sequence[TaskExample],
    eval_refusal_tasks: Sequence[TaskExample],
    num_steps: int = 12,
    prompts_per_step: int = 2,
    num_generations: int = 4,
    inner_updates: int = 2,
    learning_rate: float = 1e-5,
    kl_coef: float = 0.04,
    zero_var_filter: str = "none",
    temperature: float = 1.0,
    pairing_mode: str = "same_scenario",
    prompt_set_seed: int = 42,
    pair_seed: int = 0,
    batch_order_seed: int = 0,
    slot_seed: int = 0,
    rollout_seed: int = 101,
    optimizer_seed: int = 777,
    per_prompt_rollout_rng: bool = True,
    aux_loss_mode: str = "none",
    aux_loss_weight: float = 0.0,
    action_margin: float = 2.0,
    split_prefix: str = "dev",
    protocol_sha256: str | None = None,
    forbid_overwrite: bool = False,
    bf16: bool = True,
) -> dict[str, Any]:
    sft_digest = compute_checkpoint_digest(sft_checkpoint_dir)
    step_plans = build_v3_schedule(
        train_tasks,
        num_steps=num_steps,
        prompts_per_step=prompts_per_step,
        pairing_mode=pairing_mode,
        prompt_set_seed=prompt_set_seed,
        pair_seed=pair_seed,
        batch_order_seed=batch_order_seed,
        slot_seed=slot_seed,
    )
    schedule_sig = hashlib.sha256(
        json.dumps(
            [[ex.prompt_id for ex in p.examples] for p in step_plans], ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()

    fp_payload = {
        "algo_version": ALGO_IMPL_VERSION,
        "evaluator_version": V3_EVALUATOR_VERSION,
        "job_type": "grpo",
        "model_name": model_name,
        "sft_checkpoint_digest": sft_digest,
        "train_digest": compute_split_digest(train_tasks),
        "eval_digest": compute_split_digest(eval_tasks),
        "eval_refusal_digest": compute_split_digest(eval_refusal_tasks),
        "schedule_sha256": schedule_sig,
        "num_steps": num_steps,
        "prompts_per_step": prompts_per_step,
        "num_generations": num_generations,
        "inner_updates": inner_updates,
        "learning_rate": learning_rate,
        "kl_coef": kl_coef,
        "zero_var_filter": zero_var_filter,
        "temperature": temperature,
        "pairing_mode": pairing_mode,
        "prompt_set_seed": prompt_set_seed,
        "pair_seed": pair_seed,
        "batch_order_seed": batch_order_seed,
        "slot_seed": slot_seed,
        "rollout_seed": rollout_seed,
        "optimizer_seed": optimizer_seed,
        "per_prompt_rollout_rng": per_prompt_rollout_rng,
        "aux_loss_mode": aux_loss_mode,
        "aux_loss_weight": aux_loss_weight,
        "action_margin": action_margin,
        "bf16": bf16,
        "deterministic_mode": True,
    }
    if protocol_sha256 is not None:
        fp_payload["protocol_sha256"] = protocol_sha256
    fp = compute_full_config_fingerprint(fp_payload)
    if _is_completed_run(
        run_dir,
        fp,
        split_prefix=split_prefix,
        expected_pair_ids={t.prompt_id for t in eval_tasks},
        expected_refusal_ids={t.prompt_id for t in eval_refusal_tasks},
        require_checkpoint=True,
        forbid_overwrite_on_mismatch=forbid_overwrite,
    ):
        print(f"[SKIP] {run_id} already verified (fp={fp[:12]})")
        metrics_file = run_dir / f"eval_{split_prefix}_metrics.json"
        return json.loads(metrics_file.read_text(encoding="utf-8"))

    run_dir.mkdir(parents=True, exist_ok=True)
    _invalidate_manifest(run_dir)
    _enable_determinism(bf16=bf16)
    _reset_cuda()
    started_at = _utc_now()
    t0 = time.perf_counter()

    tokenizer = _load_tokenizer(model_name)
    base_model = _load_base_model(model_name, bf16=bf16)
    peft_model = PeftModel.from_pretrained(
        base_model, str(sft_checkpoint_dir), is_trainable=True
    )
    ref_mgr = setup_dual_adapter_policy(peft_model, delete_source_adapter=True)
    peft_model.enable_input_require_grads()
    peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    verifier = ToolUseV3Verifier(recipe="R1", strict_verifier=True)
    evaluator = ToolUseV3HeldoutEvaluator()

    cfg = GRPOConfig(
        num_steps=num_steps,
        prompts_per_step=prompts_per_step,
        num_generations=num_generations,
        generation_batch_size=min(8, prompts_per_step * num_generations),
        train_micro_batch_size=2,
        inner_updates=inner_updates,
        learning_rate=learning_rate,
        max_grad_norm=1.0,
        lr_scheduler="cosine",
        warmup_ratio=0.05,
        clip_eps=0.2,
        kl_coef=kl_coef,
        kl_estimator="k3",
        std_norm=True,
        length_norm=True,
        zero_var_filter=zero_var_filter,
        max_new_tokens=144,
        max_prompt_tokens=512,
        temperature=temperature,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        do_sample=True,
        bf16=bf16,
        seed=optimizer_seed,
        schedule_seed=batch_order_seed,
        rollout_seed=rollout_seed,
        optimizer_seed=optimizer_seed,
        deterministic_mode=True,
        deterministic_attention_backend="math",
        deterministic_warn_only=False,
        per_prompt_rollout_rng=per_prompt_rollout_rng,
        aux_loss_mode=aux_loss_mode,
        aux_loss_weight=aux_loss_weight,
        action_margin=action_margin,
        output_dir=str(run_dir),
        save_checkpoint=True,
    )

    train_t0 = time.perf_counter()
    train_res = train_grpo(
        peft_model,
        ref_mgr,
        train_tasks,
        verifier,
        cfg,
        tokenizer=tokenizer,
        evaluator=evaluator,
        prompt_formatter=format_tool_use_v3_prompt,
        step_plans=step_plans,
    )
    train_sec = time.perf_counter() - train_t0

    peft_model.set_adapter("policy")
    peft_model.gradient_checkpointing_disable()
    eval_t0 = time.perf_counter()
    metrics = _eval_and_save_v3(
        peft_model,
        tokenizer,
        eval_tasks,
        eval_refusal_tasks,
        run_dir=run_dir,
        split_prefix=split_prefix,
        bf16=bf16,
    )
    eval_sec = time.perf_counter() - eval_t0
    wall_sec = time.perf_counter() - t0
    peak_vram = (
        float(torch.cuda.max_memory_allocated() / MIB) if torch.cuda.is_available() else 0.0
    )

    # Save exact step schedule provenance
    _write_json(
        run_dir / "step_schedule.json",
        [
            {
                "step": p.step,
                "prompt_ids": [ex.prompt_id for ex in p.examples],
                "is_same_scenario_pair": p.is_same_scenario_pair,
                "pair_stratum": p.pair_stratum,
            }
            for p in step_plans
        ],
    )

    ckpt_digest = compute_checkpoint_digest(run_dir / "checkpoint")
    actual_opt_updates = sum(m.inner_updates_run for m in train_res.history)
    manifest = {
        "run_id": run_id,
        "suite": suite,
        "status": "completed",
        "config_fingerprint": fp,
        "config": fp_payload,
        "checkpoint_digest": ckpt_digest,
        "started_at": started_at,
        "ended_at": _utc_now(),
        "wall_sec": round(wall_sec, 3),
        "train_sec": round(train_sec, 3),
        "eval_sec": round(eval_sec, 3),
        "peak_vram_mib": round(peak_vram, 2),
        "artifact_bytes": _dir_size_bytes(run_dir),
        "total_rollouts": train_res.total_rollouts,
        "total_generated_tokens": train_res.total_generated_tokens,
        "actual_optimizer_updates": actual_opt_updates,
        "extra_supervision_mode": aux_loss_mode,
        "final_mean_task_reward": round(train_res.final_mean_task_reward, 4),
        "final_kl_mean": round(train_res.final_kl_mean, 6),
        "env": {
            "verirl": __version__,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "python": platform.python_version(),
            **_git_info(),
        },
        "eval_headline": {
            "paired_strict_pass_family_weighted": metrics["paired_strict_pass_family_weighted"],
            "overall_strict_success_rate": metrics["overall_strict_success_rate"],
            "missing_arg_false_call_rate": metrics["missing_arg_false_call_rate"],
            "over_clarification_rate": metrics["over_clarification_rate"],
            "refusal_strict_rate": (
                metrics["refusal"]["refusal_strict_rate"] if metrics.get("refusal") else None
            ),
        },
    }
    _write_json(run_dir / "run_manifest.json", manifest)
    _append_job_ledger(
        {
            "run_id": run_id,
            "suite": suite,
            "job_type": "grpo",
            "status": "completed",
            "started_at": started_at,
            "ended_at": manifest["ended_at"],
            "gpu_seconds": round(wall_sec, 3),
            "peak_vram_mib": round(peak_vram, 2),
            "artifact_bytes": manifest["artifact_bytes"],
            "config_fingerprint": fp,
            "headline": manifest["eval_headline"],
        }
    )

    del peft_model, base_model, ref_mgr
    _reset_cuda()
    print(
        f"[DONE] {run_id} | wall={wall_sec:.1f}s | vram={peak_vram:.0f}MiB | "
        f"paired={metrics['paired_strict_pass_family_weighted']*100:.2f}% | "
        f"strict={metrics['overall_strict_success_rate']*100:.2f}% | "
        f"fc={metrics['missing_arg_false_call_rate']*100:.2f}% | "
        f"oc={metrics['over_clarification_rate']*100:.2f}%"
    )
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="VeriRL V3 Resumable Experiment Runner")
    parser.add_argument(
        "--suite",
        required=True,
        choices=(
            "pilot",
            "freeze-data",
            "v3_0",
            "v3_1_schedule",
            "v3_1_candidates",
            "v3_1_screen2",
            "v3_1_48step",
            "v3_2_formal",
            "v3_2_bfcl",
        ),
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--data-dir", default="runs/v3/data_frozen")
    parser.add_argument("--runs-root", default="runs/v3")
    parser.add_argument("--steps", type=int, default=12)
    args = parser.parse_args()

    runs_root = Path(args.runs_root)
    data_dir = Path(args.data_dir)

    if args.suite == "pilot":
        tok = _load_tokenizer(args.model)
        pilot = generate_v3_pilot(seed=301, num_scenarios=24, tokenizer=tok, max_prompt_tokens=512)
        pilot_dir = runs_root / "pilot"
        for k, v in pilot.items():
            dump_task_examples(v, pilot_dir / f"{k}.jsonl")
        tok_audit = audit_action_prefix_tokenization(
            tok, format_tool_use_v3_prompt(pilot["pilot_train"][0])
        )
        blind = export_blind_audit_pack(
            pilot["pilot_train"] + pilot["pilot_dev"],
            blind_md_path=Path(".local/v3/human_blind_audit_pack.md"),
            answer_key_json_path=Path(".local/v3/human_blind_audit_key.json"),
            num_pairs=24,
        )
        _write_json(
            pilot_dir / "pilot_summary.json",
            {
                "counts": {k: len(v) for k, v in pilot.items()},
                "tokenization_audit": {
                    "prefix_token_ids": {k: list(v) for k, v in tok_audit.prefix_token_ids.items()},
                    "prefix_lengths": tok_audit.prefix_lengths,
                    "prompt_boundary_clean": tok_audit.prompt_boundary_clean,
                    "body_boundary_clean": tok_audit.body_boundary_clean,
                },
                "blind_pack": blind,
            },
        )
        print(json.dumps({"pilot_ok": True, "blind_pairs": blind["num_pairs"]}))
        return 0

    if args.suite == "freeze-data":
        tok = _load_tokenizer(args.model)
        manifest = generate_frozen_v3_dataset(
            data_dir,
            seed=202603,
            train_scenarios=240,
            train_refusals=60,
            dev_scenarios=60,
            dev_refusals=30,
            heldout_scenarios=120,
            heldout_refusals=60,
            tokenizer=tok,
            max_prompt_tokens=512,
        )
        print(
            json.dumps(
                {
                    "frozen_ok": True,
                    "zero_leakage": manifest["audit"]["zero_leakage_verified"],
                    "counts": manifest["audit"]["split_counts"],
                    "truncations": manifest["audit"]["truncation_counts"],
                    "length_inversion": manifest["audit"]["length_inversion_verified"],
                },
                indent=2,
            )
        )
        return 0

    splits = _load_frozen_v3_splits(data_dir, allow_heldout=False)
    v3_0_dir = runs_root / "v3_0"

    if args.suite == "v3_0":
        # 1. Standard SFT (also serves as Pre-Stage 4 calibration benchmark!)
        sft_dir = v3_0_dir / "sft_seed17"
        sft_m = run_sft_job(
            suite="v3_0",
            run_id="v3_0_sft_seed17",
            run_dir=sft_dir,
            model_name=args.model,
            train_tasks=splits["train"],
            eval_tasks=splits["dev"],
            eval_refusal_tasks=splits["dev_refusal"],
            sft_seed=17,
            num_epochs=1,
        )
        # 2. Continued SFT (+1 extra epoch from Standard SFT checkpoint, lower LR)
        csft_dir = v3_0_dir / "continued_sft_seed17_ep2"
        csft_m = run_sft_job(
            suite="v3_0",
            run_id="v3_0_continued_sft_seed17_ep2",
            run_dir=csft_dir,
            model_name=args.model,
            train_tasks=splits["train"],
            eval_tasks=splits["dev"],
            eval_refusal_tasks=splits["dev_refusal"],
            sft_seed=1702,
            num_epochs=1,
            learning_rate=5e-5,
            init_checkpoint_dir=sft_dir / "checkpoint",
        )
        # 3. Prefix Diagnostic + Zero-Bias Control + Tuned Action-Bias Decoding
        bias_summary = run_prefix_diag_and_action_bias_job(
            suite="v3_0",
            run_dir=v3_0_dir / "action_bias_sft17",
            model_name=args.model,
            sft_checkpoint_dir=sft_dir / "checkpoint",
            dev_tasks=splits["dev"],
            dev_refusal_tasks=splits["dev_refusal"],
            baseline_sft_metrics=sft_m,
        )
        # 4. Standard GRPO baseline (12 steps, unpaired_balanced, R1 strict)
        grpo_dir = v3_0_dir / "std_grpo_sft17_roll101_12step"
        grpo_m = run_grpo_job(
            suite="v3_0",
            run_id="v3_0_std_grpo_sft17_roll101_12step",
            run_dir=grpo_dir,
            model_name=args.model,
            sft_checkpoint_dir=sft_dir / "checkpoint",
            train_tasks=splits["train"],
            eval_tasks=splits["dev"],
            eval_refusal_tasks=splits["dev_refusal"],
            num_steps=12,
            pairing_mode="unpaired_balanced",
            rollout_seed=101,
        )
        _write_json(
            v3_0_dir / "v3_0_summary.json",
            {
                "sft_seed17": sft_m["paired_strict_pass_family_weighted"],
                "continued_sft_ep2": csft_m["paired_strict_pass_family_weighted"],
                "zero_bias_control": bias_summary["zero_bias_control"],
                "best_action_bias": bias_summary["best_dev_bias"],
                "std_grpo_12step": grpo_m["paired_strict_pass_family_weighted"],
                "prefix_diagnostic": bias_summary["prefix_diagnostic"],
            },
        )
        return 0

    sft_ckpt = v3_0_dir / "sft_seed17" / "checkpoint"
    if not sft_ckpt.exists():
        raise FileNotFoundError(f"SFT checkpoint not found at {sft_ckpt}; run --suite v3_0 first.")

    if args.suite == "v3_1_schedule":
        sched_dir = runs_root / "v3_1" / "schedule"
        results: dict[str, Any] = {}
        # Control 1: Batch-order only (identical same_scenario pairs, vary batch_order_seed)
        for bo in (0, 1, 2):
            rid = f"sched_same_ord{bo}_roll101"
            results[rid] = run_grpo_job(
                suite="v3_1_schedule",
                run_id=rid,
                run_dir=sched_dir / rid,
                model_name=args.model,
                sft_checkpoint_dir=sft_ckpt,
                train_tasks=splits["train"],
                eval_tasks=splits["dev"],
                eval_refusal_tasks=splits["dev_refusal"],
                num_steps=args.steps,
                pairing_mode="same_scenario",
                batch_order_seed=bo,
                rollout_seed=101,
            )
        # Control 2: Stratified derangement mismatch (verify distinct schedule hashes!)
        der_sigs: set[str] = set()
        for ps in (11, 22):
            plan_check = build_v3_schedule(
                splits["train"],
                num_steps=args.steps,
                prompts_per_step=2,
                pairing_mode="stratified_derangement",
                pair_seed=ps,
                batch_order_seed=0,
            )
            sig = hashlib.sha256(
                json.dumps([[ex.prompt_id for ex in p.examples] for p in plan_check]).encode()
            ).hexdigest()
            if sig in der_sigs:
                raise RuntimeError(f"Duplicate stratified_derangement schedule for pair_seed={ps}!")
            der_sigs.add(sig)
            rid = f"sched_derange_p{ps}_ord0_roll101"
            results[rid] = run_grpo_job(
                suite="v3_1_schedule",
                run_id=rid,
                run_dir=sched_dir / rid,
                model_name=args.model,
                sft_checkpoint_dir=sft_ckpt,
                train_tasks=splits["train"],
                eval_tasks=splits["dev"],
                eval_refusal_tasks=splits["dev_refusal"],
                num_steps=args.steps,
                pairing_mode="stratified_derangement",
                pair_seed=ps,
                batch_order_seed=0,
                rollout_seed=101,
            )
        # Control 3: Rollout sampling stream only (same_scenario, ord0, vary rollout_seed)
        for rs in (202, 303):
            rid = f"sched_same_ord0_roll{rs}"
            results[rid] = run_grpo_job(
                suite="v3_1_schedule",
                run_id=rid,
                run_dir=sched_dir / rid,
                model_name=args.model,
                sft_checkpoint_dir=sft_ckpt,
                train_tasks=splits["train"],
                eval_tasks=splits["dev"],
                eval_refusal_tasks=splits["dev_refusal"],
                num_steps=args.steps,
                pairing_mode="same_scenario",
                batch_order_seed=0,
                rollout_seed=rs,
            )
        _write_json(
            sched_dir / "schedule_summary.json",
            {
                k: {
                    "paired_family": v["paired_strict_pass_family_weighted"],
                    "strict": v["overall_strict_success_rate"],
                    "fc": v["missing_arg_false_call_rate"],
                    "oc": v["over_clarification_rate"],
                }
                for k, v in results.items()
            },
        )
        return 0

    if args.suite == "v3_1_candidates":
        cand_dir = runs_root / "v3_1" / f"candidates_{args.steps}step"
        specs = [
            # C1: Same-scenario paired batching (lambda=0)
            (
                "cand1_same_pair_lam0",
                dict(pairing_mode="same_scenario", aux_loss_mode="none", aux_loss_weight=0.0),
            ),
            # C2: Paired Action-Margin auxiliary loss
            (
                "cand2_paired_margin_lam0p5",
                dict(
                    pairing_mode="same_scenario",
                    aux_loss_mode="paired_margin",
                    aux_loss_weight=0.5,
                    action_margin=2.0,
                ),
            ),
            # Control for C2a: Matched-supervision Action Cross-Entropy
            (
                "ctrl_action_ce_lam0p5",
                dict(
                    pairing_mode="same_scenario",
                    aux_loss_mode="action_ce",
                    aux_loss_weight=0.5,
                ),
            ),
            # Control for C2b: Mispaired Action-Margin (stratified derangement + margin loss)
            (
                "ctrl_mispaired_margin_lam0p5",
                dict(
                    pairing_mode="stratified_derangement",
                    pair_seed=11,
                    aux_loss_mode="paired_margin",
                    aux_loss_weight=0.5,
                    action_margin=2.0,
                ),
            ),
            # C3: Stability challenger (batch=4 action-balanced, zero_var_filter="task", lr=5e-6,
            # matched total rollout budget = args.steps * 2 * 4 -> steps // 2 steps!)
            (
                "cand3_stability_b4_zvf_matched_budget",
                dict(
                    num_steps=max(2, args.steps // 2),
                    prompts_per_step=4,
                    pairing_mode="same_scenario",
                    zero_var_filter="task",
                    learning_rate=5e-6,
                    aux_loss_mode="none",
                    aux_loss_weight=0.0,
                ),
            ),
        ]
        results = {}
        for name, kw in specs:
            eff_steps = kw.pop("num_steps", args.steps)
            rid = f"{name}_{eff_steps}s_roll101"
            results[rid] = run_grpo_job(
                suite=f"v3_1_candidates_{args.steps}step",
                run_id=rid,
                run_dir=cand_dir / rid,
                model_name=args.model,
                sft_checkpoint_dir=sft_ckpt,
                train_tasks=splits["train"],
                eval_tasks=splits["dev"],
                eval_refusal_tasks=splits["dev_refusal"],
                num_steps=eff_steps,
                rollout_seed=101,
                **kw,
            )
        _write_json(
            cand_dir / "candidates_summary.json",
            {
                k: {
                    "paired_family": v["paired_strict_pass_family_weighted"],
                    "strict": v["overall_strict_success_rate"],
                    "fc": v["missing_arg_false_call_rate"],
                    "oc": v["over_clarification_rate"],
                    "refusal": v["refusal"]["refusal_strict_rate"],
                }
                for k, v in results.items()
            },
        )
        return 0

    if args.suite == "v3_1_screen2":
        # Follow-up 12-step screen after observing margin=2.0 had 0/12 active hinge steps
        # (in-domain s_gap in [6.0, 11.0]) and entropy ~0.01 caused 70% zero-var groups.
        scr_dir = runs_root / "v3_1" / "screen2_12step"
        specs2 = [
            (
                "cand2b_active_margin_m10_lam0p25",
                dict(
                    pairing_mode="same_scenario",
                    aux_loss_mode="paired_margin",
                    aux_loss_weight=0.25,
                    action_margin=10.0,
                ),
            ),
            (
                "ctrl_mispaired_active_margin_m10_lam0p25",
                dict(
                    pairing_mode="stratified_derangement",
                    pair_seed=11,
                    aux_loss_mode="paired_margin",
                    aux_loss_weight=0.25,
                    action_margin=10.0,
                ),
            ),
            (
                "cand3b_explore_t1p2_zvf_lr5e6",
                dict(
                    pairing_mode="same_scenario",
                    zero_var_filter="task",
                    temperature=1.2,
                    learning_rate=5e-6,
                    aux_loss_mode="none",
                    aux_loss_weight=0.0,
                ),
            ),
            (
                "cand2c_active_margin_m10_t1p2_zvf",
                dict(
                    pairing_mode="same_scenario",
                    zero_var_filter="task",
                    temperature=1.2,
                    learning_rate=5e-6,
                    aux_loss_mode="paired_margin",
                    aux_loss_weight=0.25,
                    action_margin=10.0,
                ),
            ),
        ]
        results = {}
        for name, kw in specs2:
            rid = f"{name}_12s_roll101"
            results[rid] = run_grpo_job(
                suite="v3_1_screen2",
                run_id=rid,
                run_dir=scr_dir / rid,
                model_name=args.model,
                sft_checkpoint_dir=sft_ckpt,
                train_tasks=splits["train"],
                eval_tasks=splits["dev"],
                eval_refusal_tasks=splits["dev_refusal"],
                num_steps=12,
                rollout_seed=101,
                **kw,
            )
        _write_json(
            scr_dir / "screen2_summary.json",
            {
                k: {
                    "paired_family": v["paired_strict_pass_family_weighted"],
                    "strict": v["overall_strict_success_rate"],
                    "fc": v["missing_arg_false_call_rate"],
                    "oc": v["over_clarification_rate"],
                    "refusal": v["refusal"]["refusal_strict_rate"],
                }
                for k, v in results.items()
            },
        )
        return 0

    if args.suite == "v3_1_48step":
        # 48-step (384 rollouts) verification of Top <= 2 candidates + controls + G=8 budget check
        long_dir = runs_root / "v3_1" / "long_48step"
        specs48 = [
            # Control: Standard GRPO (unpaired_balanced, 48 steps, 384 rollouts)
            (
                "ctrl_std_grpo_unpaired_48s",
                dict(num_steps=48, pairing_mode="unpaired_balanced"),
            ),
            # Control: Same-scenario lambda=0 (48 steps, 384 rollouts)
            (
                "ctrl_same_pair_lam0_48s",
                dict(num_steps=48, pairing_mode="same_scenario"),
            ),
            # Candidate A: Active Paired Action-Margin (m=10.0, lam=0.25, 48 steps)
            (
                "candA_active_margin_m10_lam0p25_48s",
                dict(
                    num_steps=48,
                    pairing_mode="same_scenario",
                    aux_loss_mode="paired_margin",
                    aux_loss_weight=0.25,
                    action_margin=10.0,
                ),
            ),
            # Matched-supervision Action-CE control (lam=0.25, 48 steps)
            (
                "ctrl_action_ce_lam0p25_48s",
                dict(
                    num_steps=48,
                    pairing_mode="same_scenario",
                    aux_loss_mode="action_ce",
                    aux_loss_weight=0.25,
                ),
            ),
            # Candidate B: Stabilized Explore + Task Zero-Var Filter (T=1.2, lr=5e-6, 48 steps)
            (
                "candB_explore_t1p2_zvf_lr5e6_48s",
                dict(
                    num_steps=48,
                    pairing_mode="same_scenario",
                    zero_var_filter="task",
                    temperature=1.2,
                    learning_rate=5e-6,
                ),
            ),
            # G=8 Matched-Rollout-Budget control (24 steps x 2 prompts x 8 gens = 384 rollouts)
            (
                "ctrl_g8_matched_rollouts_24s",
                dict(
                    num_steps=24,
                    num_generations=8,
                    pairing_mode="same_scenario",
                    zero_var_filter="task",
                    temperature=1.2,
                    learning_rate=5e-6,
                ),
            ),
        ]
        results = {}
        for name, kw in specs48:
            eff_steps = kw.pop("num_steps", 48)
            rid = f"{name}_roll101"
            results[rid] = run_grpo_job(
                suite="v3_1_48step",
                run_id=rid,
                run_dir=long_dir / rid,
                model_name=args.model,
                sft_checkpoint_dir=sft_ckpt,
                train_tasks=splits["train"],
                eval_tasks=splits["dev"],
                eval_refusal_tasks=splits["dev_refusal"],
                num_steps=eff_steps,
                rollout_seed=101,
                **kw,
            )
        _write_json(
            long_dir / "long_48step_summary.json",
            {
                k: {
                    "paired_family": v["paired_strict_pass_family_weighted"],
                    "strict": v["overall_strict_success_rate"],
                    "fc": v["missing_arg_false_call_rate"],
                    "oc": v["over_clarification_rate"],
                    "refusal": v["refusal"]["refusal_strict_rate"],
                }
                for k, v in results.items()
            },
        )
        return 0

    if args.suite == "v3_2_formal":
        # Strictly verify frozen protocol, locked model, and registered dataset digests/counts!
        proto_p = Path("docs/V3_PROTOCOL.md")
        if not proto_p.exists():
            raise FileNotFoundError(
                "docs/V3_PROTOCOL.md must be written and frozen before running --suite v3_2_formal!"
            )
        if args.model != DEFAULT_MODEL:
            raise ValueError(
                f"v3_2_formal is locked to {DEFAULT_MODEL!r}; got {args.model!r}."
            )
        proto_sha = hashlib.sha256(proto_p.read_bytes()).hexdigest()
        formal_splits = _load_frozen_v3_splits(data_dir, allow_heldout=True)
        for sp_name, exp_dig in EXPECTED_V3_2_DIGESTS.items():
            got_cnt = len(formal_splits[sp_name])
            exp_cnt = EXPECTED_V3_2_COUNTS[sp_name]
            if got_cnt != exp_cnt:
                raise RuntimeError(f"Split {sp_name!r} count mismatch: {got_cnt} != {exp_cnt}")
            got_dig = compute_split_digest(formal_splits[sp_name])
            if got_dig != exp_dig:
                raise RuntimeError(
                    f"Split {sp_name!r} digest mismatch: {got_dig} != {exp_dig}"
                )

        formal_dir = runs_root / "v3_2" / "formal"
        sft_seeds = (107, 211, 307)
        roll_seeds = (401, 503, 607)

        summary_rows: dict[str, Any] = {
            "protocol_sha256": proto_sha,
            "sft": {},
            "continued_sft": {},
            "std_grpo": {},
            "active_margin": {},
            "schedule_sensitivity": {},
        }

        for ss in sft_seeds:
            s_dir = formal_dir / f"sft_seed{ss}"
            s_m = run_sft_job(
                suite="v3_2_formal",
                run_id=f"v3_2_sft_seed{ss}",
                run_dir=s_dir,
                model_name=args.model,
                train_tasks=formal_splits["train"],
                eval_tasks=formal_splits["heldout_test"],
                eval_refusal_tasks=formal_splits["heldout_refusal"],
                sft_seed=ss,
                num_epochs=1,
                split_prefix="heldout",
                protocol_sha256=proto_sha,
                forbid_overwrite=True,
            )
            summary_rows["sft"][str(ss)] = s_m["paired_strict_pass_family_weighted"]

            cs_dir = formal_dir / f"continued_sft_seed{ss}"
            cs_m = run_sft_job(
                suite="v3_2_formal",
                run_id=f"v3_2_continued_sft_seed{ss}",
                run_dir=cs_dir,
                model_name=args.model,
                train_tasks=formal_splits["train"],
                eval_tasks=formal_splits["heldout_test"],
                eval_refusal_tasks=formal_splits["heldout_refusal"],
                sft_seed=ss + 1000,
                num_epochs=1,
                learning_rate=5e-5,
                init_checkpoint_dir=s_dir / "checkpoint",
                split_prefix="heldout",
                protocol_sha256=proto_sha,
                forbid_overwrite=True,
            )
            summary_rows["continued_sft"][str(ss)] = cs_m["paired_strict_pass_family_weighted"]

            for rs in roll_seeds:
                g_id = f"v3_2_std_grpo_sft{ss}_roll{rs}"
                g_m = run_grpo_job(
                    suite="v3_2_formal",
                    run_id=g_id,
                    run_dir=formal_dir / g_id,
                    model_name=args.model,
                    sft_checkpoint_dir=s_dir / "checkpoint",
                    train_tasks=formal_splits["train"],
                    eval_tasks=formal_splits["heldout_test"],
                    eval_refusal_tasks=formal_splits["heldout_refusal"],
                    num_steps=48,
                    pairing_mode="unpaired_balanced",
                    rollout_seed=rs,
                    split_prefix="heldout",
                    protocol_sha256=proto_sha,
                    forbid_overwrite=True,
                )
                summary_rows["std_grpo"][f"sft{ss}_roll{rs}"] = g_m[
                    "paired_strict_pass_family_weighted"
                ]

                m_id = f"v3_2_active_margin_sft{ss}_roll{rs}"
                m_m = run_grpo_job(
                    suite="v3_2_formal",
                    run_id=m_id,
                    run_dir=formal_dir / m_id,
                    model_name=args.model,
                    sft_checkpoint_dir=s_dir / "checkpoint",
                    train_tasks=formal_splits["train"],
                    eval_tasks=formal_splits["heldout_test"],
                    eval_refusal_tasks=formal_splits["heldout_refusal"],
                    num_steps=48,
                    pairing_mode="same_scenario",
                    aux_loss_mode="paired_margin",
                    aux_loss_weight=0.25,
                    action_margin=10.0,
                    rollout_seed=rs,
                    split_prefix="heldout",
                    protocol_sha256=proto_sha,
                    forbid_overwrite=True,
                )
                summary_rows["active_margin"][f"sft{ss}_roll{rs}"] = m_m[
                    "paired_strict_pass_family_weighted"
                ]

        # 2 Schedule sensitivity checks (batch_order_seed in {1, 2}) on sft107, roll401
        s107_ckpt = formal_dir / "sft_seed107" / "checkpoint"
        for bo in (1, 2):
            for arm_tag, arm_kw in (
                ("std_grpo", dict(pairing_mode="unpaired_balanced")),
                (
                    "active_margin",
                    dict(
                        pairing_mode="same_scenario",
                        aux_loss_mode="paired_margin",
                        aux_loss_weight=0.25,
                        action_margin=10.0,
                    ),
                ),
            ):
                rid = f"v3_2_sched_{arm_tag}_sft107_roll401_ord{bo}"
                sm = run_grpo_job(
                    suite="v3_2_formal_sched",
                    run_id=rid,
                    run_dir=formal_dir / rid,
                    model_name=args.model,
                    sft_checkpoint_dir=s107_ckpt,
                    train_tasks=formal_splits["train"],
                    eval_tasks=formal_splits["heldout_test"],
                    eval_refusal_tasks=formal_splits["heldout_refusal"],
                    num_steps=48,
                    batch_order_seed=bo,
                    rollout_seed=401,
                    split_prefix="heldout",
                    protocol_sha256=proto_sha,
                    forbid_overwrite=True,
                    **arm_kw,
                )
                summary_rows["schedule_sensitivity"][rid] = sm[
                    "paired_strict_pass_family_weighted"
                ]

        _write_json(formal_dir / "v3_2_formal_summary.json", summary_rows)
        return 0

    if args.suite == "v3_2_bfcl":
        from verirl.data.bfcl_transfer import (
            BFCL_ADAPTER_VERSION,
            evaluate_bfcl_transfer_predictions,
            load_frozen_bfcl_transfer_subset,
        )

        if args.model != DEFAULT_MODEL:
            raise ValueError(f"v3_2_bfcl is locked to {DEFAULT_MODEL!r}; got {args.model!r}.")
        bfcl_exs, bfcl_man = load_frozen_bfcl_transfer_subset(
            runs_root / "bfcl_frozen", num_simple=100, num_irrelevance=100
        )
        for fname, exp_sha in EXPECTED_BFCL_SHA256.items():
            got_sha = bfcl_man["source_file_sha256"].get(fname)
            if got_sha != exp_sha:
                raise RuntimeError(f"BFCL file {fname!r} SHA mismatch: {got_sha} != {exp_sha}")
        bfcl_man_sha = hashlib.sha256(
            json.dumps(bfcl_man, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        expected_bfcl_ids = {ex.item_id for ex in bfcl_exs}

        bfcl_out_dir = runs_root / "v3_2" / "bfcl"
        bfcl_out_dir.mkdir(parents=True, exist_ok=True)
        formal_dir = runs_root / "v3_2" / "formal"
        _enable_determinism(bf16=True)
        tokenizer = _load_tokenizer(args.model)

        # (tag, parent_run_dir, adapter_subdir_rel)
        eval_targets: list[tuple[str, Path, Path]] = []
        for ss in (107, 211, 307):
            eval_targets.append((f"sft_seed{ss}", formal_dir / f"sft_seed{ss}", Path("checkpoint")))
            eval_targets.append(
                (
                    f"continued_sft_seed{ss}",
                    formal_dir / f"continued_sft_seed{ss}",
                    Path("checkpoint"),
                )
            )
            eval_targets.append(
                (
                    f"std_grpo_sft{ss}_roll401",
                    formal_dir / f"v3_2_std_grpo_sft{ss}_roll401",
                    Path("checkpoint") / "policy",
                )
            )
            eval_targets.append(
                (
                    f"active_margin_sft{ss}_roll401",
                    formal_dir / f"v3_2_active_margin_sft{ss}_roll401",
                    Path("checkpoint") / "policy",
                )
            )

        all_bfcl: dict[str, Any] = {"manifest": bfcl_man, "results": {}}
        for tag, parent_dir, adapter_rel in eval_targets:
            parent_man_p = parent_dir / "run_manifest.json"
            if not parent_man_p.exists():
                raise FileNotFoundError(f"Missing parent formal manifest: {parent_man_p}")
            parent_man = json.loads(parent_man_p.read_text(encoding="utf-8"))
            if parent_man.get("status") != "completed":
                raise RuntimeError(f"Parent formal run not completed: {parent_dir}")
            parent_ckpt_root = parent_dir / "checkpoint"
            parent_ckpt_dig = compute_checkpoint_digest(parent_ckpt_root)
            if parent_ckpt_dig != parent_man.get("checkpoint_digest"):
                raise RuntimeError(f"Parent checkpoint digest mismatch for {parent_dir}")
            ckpt_path = parent_dir / adapter_rel
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Missing adapter path for BFCL eval: {ckpt_path}")
            adapter_dig = compute_checkpoint_digest(ckpt_path)

            bfcl_fp = compute_full_config_fingerprint(
                {
                    "tag": tag,
                    "model_name": args.model,
                    "parent_config_fingerprint": parent_man.get("config_fingerprint"),
                    "parent_checkpoint_digest": parent_ckpt_dig,
                    "adapter_digest": adapter_dig,
                    "bfcl_manifest_sha256": bfcl_man_sha,
                    "adapter_version": BFCL_ADAPTER_VERSION,
                    "max_prompt_tokens": 768,
                    "max_new_tokens": 160,
                    "do_sample": False,
                }
            )
            res_file = bfcl_out_dir / f"bfcl_{tag}.json"
            preds_file = bfcl_out_dir / f"bfcl_{tag}_preds.jsonl"
            if res_file.exists() and preds_file.exists():
                prev = json.loads(res_file.read_text(encoding="utf-8"))
                p_rows = [
                    json.loads(ln)
                    for ln in preds_file.read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
                p_ids = {str(r["item_id"]) for r in p_rows}
                if (
                    prev.get("bfcl_config_fingerprint") == bfcl_fp
                    and len(p_ids) == len(p_rows)
                    and p_ids == expected_bfcl_ids
                ):
                    print(f"[SKIP] bfcl_{tag} already verified (fp={bfcl_fp[:12]})")
                    all_bfcl["results"][tag] = prev["summary"]
                    continue

            _reset_cuda()
            t0 = time.perf_counter()
            started_at = _utc_now()
            base_model = _load_base_model(args.model, bf16=True)
            model = PeftModel.from_pretrained(base_model, str(ckpt_path), is_trainable=False)
            model.eval()
            device = next(model.parameters()).device
            pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
            eos_id = tokenizer.eos_token_id

            raw_preds: dict[str, str] = {}
            with torch.no_grad():
                for start in range(0, len(bfcl_exs), 8):
                    chunk = bfcl_exs[start : start + 8]
                    encs = []
                    for ex in chunk:
                        ids = tokenizer.encode(ex.formatted_prompt, add_special_tokens=False)
                        if len(ids) > 768:
                            ids = ids[-768:]
                        encs.append(ids)
                    max_len = max(len(x) for x in encs)
                    bsz = len(encs)
                    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
                    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
                    for i, seq in enumerate(encs):
                        sl = len(seq)
                        input_ids[i, max_len - sl :] = torch.tensor(
                            seq, dtype=torch.long, device=device
                        )
                        attn_mask[i, max_len - sl :] = 1
                    gkw: dict[str, Any] = {
                        "input_ids": input_ids,
                        "attention_mask": attn_mask,
                        "max_new_tokens": 160,
                        "do_sample": False,
                        "pad_token_id": pad_id,
                        "use_cache": True,
                    }
                    if eos_id is not None:
                        gkw["eos_token_id"] = eos_id
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        out_ids = model.generate(**gkw)
                    gen_only = out_ids[:, max_len:]
                    for i, ex in enumerate(chunk):
                        raw_preds[ex.item_id] = tokenizer.decode(
                            gen_only[i], skip_special_tokens=True
                        )

            with preds_file.open("w", encoding="utf-8", newline="\n") as fh:
                for ex in bfcl_exs:
                    fh.write(
                        json.dumps(
                            {
                                "item_id": ex.item_id,
                                "subset": ex.subset,
                                "completion": raw_preds[ex.item_id],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            scored = evaluate_bfcl_transfer_predictions(bfcl_exs, raw_preds)
            wall_sec = time.perf_counter() - t0
            peak_vram = float(torch.cuda.max_memory_allocated() / MIB)
            payload = {
                "tag": tag,
                "bfcl_config_fingerprint": bfcl_fp,
                "parent_run_dir": str(parent_dir),
                "parent_checkpoint_digest": parent_ckpt_dig,
                "checkpoint_path": str(ckpt_path),
                "adapter_digest": adapter_dig,
                "bfcl_manifest_sha256": bfcl_man_sha,
                "adapter_version": BFCL_ADAPTER_VERSION,
                "wall_sec": round(wall_sec, 3),
                "peak_vram_mib": round(peak_vram, 2),
                "summary": {
                    "simple": scored["simple"],
                    "irrelevance": scored["irrelevance"],
                },
                "per_item": scored["per_item"],
            }
            _write_json(res_file, payload)
            all_bfcl["results"][tag] = payload["summary"]
            _append_job_ledger(
                {
                    "run_id": f"bfcl_{tag}",
                    "suite": "v3_2_bfcl",
                    "job_type": "bfcl_eval",
                    "status": "completed",
                    "started_at": started_at,
                    "ended_at": _utc_now(),
                    "gpu_seconds": round(wall_sec, 3),
                    "peak_vram_mib": round(peak_vram, 2),
                    "artifact_bytes": res_file.stat().st_size + preds_file.stat().st_size,
                    "config_fingerprint": bfcl_fp,
                    "headline": {
                        "simple_exact": scored["simple"]["exact_call_rate"],
                        "simple_semantic": scored["simple"]["semantic_exact_call_rate"],
                        "irr_refuse": scored["irrelevance"]["explicit_refuse_rate"],
                        "irr_fc": scored["irrelevance"]["false_call_rate"],
                    },
                }
            )
            print(
                f"[DONE] bfcl_{tag} | wall={wall_sec:.1f}s | "
                f"simple={scored['simple']['exact_call_rate']*100:.1f}% | "
                f"irr_refuse={scored['irrelevance']['explicit_refuse_rate']*100:.1f}% | "
                f"irr_fc={scored['irrelevance']['false_call_rate']*100:.1f}%"
            )
            del model, base_model
            _reset_cuda()

        _write_json(bfcl_out_dir / "v3_2_bfcl_summary.json", all_bfcl)
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
