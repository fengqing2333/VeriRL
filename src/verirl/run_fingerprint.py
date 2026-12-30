"""Complete run configuration fingerprinting and artifact-integrity resume verification.

Pure-CPU (zero PyTorch dependency) so both training runners (``scripts/run_v2.py``,
``scripts/run_v2_1.py``) and pure-CPU CI regression tests can share identical
fingerprinting and artifact-completeness logic.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def compute_checkpoint_digest(ckpt_dir: Path) -> str:
    """Compute a deterministic SHA-256 over all saved files in a checkpoint directory."""
    if not ckpt_dir.exists():
        return ""
    hasher = hashlib.sha256()
    files = sorted(p for p in ckpt_dir.rglob("*") if p.is_file())
    if not files:
        return ""
    for fp in files:
        rel = fp.relative_to(ckpt_dir).as_posix()
        hasher.update(rel.encode("utf-8"))
        hasher.update(b":")
        hasher.update(fp.read_bytes())
        hasher.update(b"\n")
    return hasher.hexdigest()


def compute_full_config_fingerprint(payload: Mapping[str, Any]) -> str:
    """Compute a canonical SHA-256 fingerprint over the complete run configuration."""
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def build_complete_grpo_fingerprint_payload(
    *,
    arm: str,
    spec: Mapping[str, Any],
    train_params: Mapping[str, Any],
    model_name: str,
    model_revision: str,
    dataset_digest: str,
    sft_checkpoint_digest: str,
    lora_config: Mapping[str, Any],
    seeds: Mapping[str, Any],
    prompt_ids: Sequence[str],
    determinism_config: Mapping[str, Any],
    stress_digests: Mapping[str, str] | None = None,
    tokenizer_revision: str | None = None,
    algorithm_impl_version: str = "verirl_grpo_v2.1.0",
    repeat_idx: int = 0,
) -> dict[str, Any]:
    """Build an exhaustive fingerprint payload covering every training hyperparameter & knob."""
    return {
        "algorithm": "grpo",
        "algorithm_impl_version": algorithm_impl_version,
        "arm": arm,
        "repeat_idx": int(repeat_idx),
        "model_name": model_name,
        "model_revision": model_revision,
        "tokenizer_revision": tokenizer_revision or model_revision,
        "dataset_digest": dataset_digest,
        "stress_digests": dict(sorted(stress_digests.items())) if stress_digests else {},
        "sft_checkpoint_digest": sft_checkpoint_digest,
        "lora": dict(lora_config),
        "seeds": dict(seeds),
        "prompt_ids": list(prompt_ids),
        "verifier": {
            "recipe": spec["recipe"],
            "strict_verifier": spec["strict_verifier"],
            "format_weight": spec["format_weight"],
            "false_call_penalty": spec["false_call_penalty"],
            "over_clarify_reward": spec["over_clarify_reward"],
        },
        "advantage": {
            "std_norm": train_params["std_norm"],
            "length_norm": train_params["length_norm"],
            "zero_var_filter": train_params["zero_var_filter"],
            "advantage_eps": train_params.get("advantage_eps", 1e-8),
            "advantage_clip": train_params.get("advantage_clip"),
            "task_success_threshold": train_params.get("task_success_threshold", 0.5),
            "correctness_aware": train_params["correctness_aware"],
            "aux_gate_all_wrong": train_params["aux_gate_all_wrong"],
            "aux_gate_partial": train_params["aux_gate_partial"],
            "aux_gate_all_correct": train_params["aux_gate_all_correct"],
            "aux_advantage_weight": train_params.get("aux_advantage_weight", 1.0),
        },
        "train": {
            "num_steps": train_params["num_steps"],
            "prompts_per_step": train_params["prompts_per_step"],
            "num_generations": train_params["num_generations"],
            "generation_batch_size": train_params["generation_batch_size"],
            "train_micro_batch_size": train_params["train_micro_batch_size"],
            "inner_updates": train_params["inner_updates"],
            "learning_rate": train_params["learning_rate"],
            "weight_decay": train_params.get("weight_decay", 0.0),
            "max_grad_norm": train_params.get("max_grad_norm", 1.0),
            "lr_scheduler": train_params["lr_scheduler"],
            "warmup_ratio": train_params.get("warmup_ratio", 0.05),
            "warmup_steps": train_params.get("warmup_steps"),
            "clip_eps": train_params["clip_eps"],
            "clip_eps_high": train_params.get("clip_eps_high"),
            "kl_coef": train_params["kl_coef"],
            "kl_estimator": train_params["kl_estimator"],
            "clamp_log_ratio": train_params.get("clamp_log_ratio", 20.0),
            "chunk_size": train_params.get("chunk_size", 128),
            "bf16": train_params["bf16"],
            "shuffle": train_params.get("shuffle", False),
        },
        "generation": {
            "max_new_tokens": train_params["max_new_tokens"],
            "max_prompt_tokens": train_params.get("max_prompt_tokens", 512),
            "do_sample": train_params.get("do_sample", True),
            "temperature": train_params["temperature"],
            "top_p": train_params["top_p"],
            "top_k": train_params["top_k"],
            "repetition_penalty": train_params["repetition_penalty"],
        },
        "determinism": dict(determinism_config),
    }


def _count_nonempty_jsonl_lines(path: Path) -> int:
    if not path.exists():
        return -1
    try:
        return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    except Exception:
        return -1


def verify_completed_run_artifacts(
    run_dir: Path,
    *,
    expected_dataset_digest: str,
    expected_config_fp: str,
    expected_eval_splits: Sequence[str],
    expected_sft_ckpt_digest: str | None = None,
    expected_split_counts: Mapping[str, int] | None = None,
    expected_rollout_count: int | None = None,
    expected_step_count: int | None = None,
    require_pos_swap: bool = True,
    require_rollouts: bool = True,
    require_trajectory: bool = False,
    require_checkpoint: bool = True,
) -> bool:
    """Strictly verify manifest digests and all required on-disk artifacts before skipping."""
    mf = run_dir / "run_manifest.json"
    if not mf.exists():
        return False
    try:
        data = json.loads(mf.read_text(encoding="utf-8"))
    except Exception:
        return False
    if data.get("status") != "completed":
        return False
    if data.get("dataset_digest") != expected_dataset_digest:
        return False
    if data.get("config_fingerprint") != expected_config_fp:
        return False
    if expected_sft_ckpt_digest is not None:
        if data.get("sft_checkpoint_digest") != expected_sft_ckpt_digest:
            return False
    if require_checkpoint:
        ckpt_dir = run_dir / "checkpoint"
        if not ckpt_dir.exists():
            return False
        actual_ckpt_dig = compute_checkpoint_digest(ckpt_dir)
        recorded_ckpt_dig = data.get("checkpoint_digest")
        if not actual_ckpt_dig or not recorded_ckpt_dig or recorded_ckpt_dig != actual_ckpt_dig:
            return False
    if require_rollouts:
        roll_n = _count_nonempty_jsonl_lines(run_dir / "rollouts.jsonl")
        met_n = _count_nonempty_jsonl_lines(run_dir / "metrics.jsonl")
        if roll_n <= 0 or met_n <= 0:
            return False
        if expected_rollout_count is not None and roll_n != expected_rollout_count:
            return False
        if expected_step_count is not None and met_n != expected_step_count:
            return False
    if require_trajectory:
        traj_p = run_dir / "trajectory_audit.json"
        if not traj_p.exists():
            return False
        try:
            traj = json.loads(traj_p.read_text(encoding="utf-8"))
            n_traj_steps = len(traj.get("steps", []))
            if expected_step_count is not None and n_traj_steps != expected_step_count:
                return False
            if n_traj_steps <= 0:
                return False
        except Exception:
            return False
    for sn in expected_eval_splits:
        pred_n = _count_nonempty_jsonl_lines(run_dir / f"predictions_{sn}.jsonl")
        if pred_n <= 0:
            return False
        if expected_split_counts is not None and sn in expected_split_counts:
            if pred_n != expected_split_counts[sn]:
                return False
        eval_p = run_dir / f"eval_{sn}.json"
        if not eval_p.exists() or eval_p.stat().st_size <= 2:
            return False
        if require_pos_swap:
            swap_n = _count_nonempty_jsonl_lines(run_dir / f"predictions_{sn}_pos_swap.jsonl")
            if swap_n <= 0:
                return False
            if expected_split_counts is not None and sn in expected_split_counts:
                if swap_n != expected_split_counts[sn]:
                    return False
            swap_eval_p = run_dir / f"eval_{sn}_pos_swap.json"
            if not swap_eval_p.exists() or swap_eval_p.stat().st_size <= 2:
                return False
    return True
