"""Pure-CPU regression tests for v2.1.4 complete config fingerprint & resume artifact integrity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from verirl.run_fingerprint import (
    build_complete_grpo_fingerprint_payload,
    compute_checkpoint_digest,
    compute_full_config_fingerprint,
    verify_completed_run_artifacts,
)


def _base_payload(**overrides: Any) -> dict[str, Any]:
    train_params: dict[str, Any] = {
        "num_steps": 12,
        "prompts_per_step": 2,
        "num_generations": 4,
        "generation_batch_size": 8,
        "train_micro_batch_size": 2,
        "inner_updates": 2,
        "learning_rate": 2e-5,
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "lr_scheduler": "cosine",
        "warmup_ratio": 0.05,
        "warmup_steps": None,
        "clip_eps": 0.2,
        "clip_eps_high": None,
        "kl_coef": 0.04,
        "kl_estimator": "k3",
        "clamp_log_ratio": 20.0,
        "std_norm": True,
        "length_norm": True,
        "zero_var_filter": "none",
        "advantage_eps": 1e-8,
        "advantage_clip": None,
        "task_success_threshold": 0.5,
        "correctness_aware": False,
        "aux_gate_all_wrong": 0.0,
        "aux_gate_partial": 1.0,
        "aux_gate_all_correct": 1.0,
        "aux_advantage_weight": 1.0,
        "max_new_tokens": 128,
        "max_prompt_tokens": 512,
        "do_sample": True,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "repetition_penalty": 1.0,
        "chunk_size": 128,
        "bf16": True,
        "shuffle": False,
    }
    train_params.update(overrides.pop("train_overrides", {}))
    spec = {
        "recipe": "R1",
        "strict_verifier": True,
        "format_weight": 0.2,
        "false_call_penalty": -1.0,
        "over_clarify_reward": 0.0,
    }
    spec.update(overrides.pop("spec_overrides", {}))
    lora = {"r": 16, "alpha": 32, "dropout": 0.0, "targets": ["q_proj", "v_proj"]}
    lora.update(overrides.pop("lora_overrides", {}))
    seeds = {
        "data_seed": 42,
        "sft_seed": 17,
        "schedule_seed": 42,
        "rollout_seed": 101,
        "optimizer_seed": 777,
    }
    seeds.update(overrides.pop("seed_overrides", {}))
    det = {
        "enabled": True,
        "strict_algorithms": True,
        "attention_backend": "math",
        "allow_tf32": False,
        "precision": "bf16",
    }
    det.update(overrides.pop("det_overrides", {}))

    return build_complete_grpo_fingerprint_payload(
        arm=overrides.pop("arm", "D"),
        spec=spec,
        train_params=train_params,
        model_name=overrides.pop("model_name", "Qwen/Qwen2.5-1.5B-Instruct"),
        model_revision=overrides.pop("model_revision", "rev_abc"),
        dataset_digest=overrides.pop("dataset_digest", "data_sha_1"),
        sft_checkpoint_digest=overrides.pop("sft_checkpoint_digest", "sft_sha_1"),
        lora_config=lora,
        seeds=seeds,
        prompt_ids=overrides.pop("prompt_ids", ["p0", "p1", "p2"]),
        determinism_config=det,
        algorithm_impl_version=overrides.pop("algorithm_impl_version", "verirl_grpo_v2.1.0"),
        repeat_idx=overrides.pop("repeat_idx", 0),
    )


@pytest.mark.parametrize(
    ("label", "kwargs"),
    [
        ("learning_rate", {"train_overrides": {"learning_rate": 1e-5}}),
        ("kl_coef", {"train_overrides": {"kl_coef": 0.08}}),
        ("clip_eps", {"train_overrides": {"clip_eps": 0.1}}),
        ("lr_scheduler", {"train_overrides": {"lr_scheduler": "linear"}}),
        ("inner_updates", {"train_overrides": {"inner_updates": 1}}),
        ("temperature", {"train_overrides": {"temperature": 0.8}}),
        ("correctness_aware", {"train_overrides": {"correctness_aware": True}}),
        ("aux_gate_all_wrong", {"train_overrides": {"aux_gate_all_wrong": 0.5}}),
        ("strict_verifier", {"spec_overrides": {"strict_verifier": False}}),
        ("false_call_penalty", {"spec_overrides": {"false_call_penalty": -0.5}}),
        ("lora_r", {"lora_overrides": {"r": 8}}),
        ("rollout_seed", {"seed_overrides": {"rollout_seed": 202}}),
        ("schedule_seed", {"seed_overrides": {"schedule_seed": 99}}),
        ("sft_seed", {"seed_overrides": {"sft_seed": 29}}),
        ("prompt_order", {"prompt_ids": ["p1", "p0", "p2"]}),
        ("model_revision", {"model_revision": "rev_xyz"}),
        ("dataset_digest", {"dataset_digest": "data_sha_2"}),
        ("sft_checkpoint_digest", {"sft_checkpoint_digest": "sft_sha_2"}),
        ("deterministic_mode", {"det_overrides": {"enabled": False}}),
        ("attention_backend", {"det_overrides": {"attention_backend": "eager"}}),
        ("precision", {"det_overrides": {"precision": "fp32"}}),
        ("algorithm_impl_version", {"algorithm_impl_version": "verirl_grpo_v2.2.0"}),
    ],
)
def test_any_critical_param_change_invalidates_fingerprint(
    label: str, kwargs: dict[str, Any]
) -> None:
    base_fp = compute_full_config_fingerprint(_base_payload())
    mutated_fp = compute_full_config_fingerprint(_base_payload(**kwargs))
    assert mutated_fp != base_fp, f"Fingerprint failed to change when mutating {label}"


def test_resume_artifact_integrity_rejects_missing_or_tampered_files(tmp_path: Path) -> None:
    run_dir = tmp_path / "arm_D"
    ckpt = run_dir / "checkpoint"
    ckpt.mkdir(parents=True)
    (ckpt / "adapter_model.safetensors").write_bytes(b"fake-weights-v1")
    ckpt_dig = compute_checkpoint_digest(ckpt)

    (run_dir / "rollouts.jsonl").write_text("{}\n", encoding="utf-8")
    (run_dir / "metrics.jsonl").write_text("{}\n", encoding="utf-8")
    (run_dir / "trajectory_audit.json").write_text('{"steps": [{"step": 0}]}\n', encoding="utf-8")
    for sn in ("id_test", "ood_test"):
        (run_dir / f"predictions_{sn}.jsonl").write_text("{}\n", encoding="utf-8")
        (run_dir / f"eval_{sn}.json").write_text('{"ok": true}\n', encoding="utf-8")
        (run_dir / f"predictions_{sn}_pos_swap.jsonl").write_text("{}\n", encoding="utf-8")
        (run_dir / f"eval_{sn}_pos_swap.json").write_text('{"ok": true}\n', encoding="utf-8")

    fp = compute_full_config_fingerprint(_base_payload())
    manifest = {
        "status": "completed",
        "dataset_digest": "data_sha_1",
        "config_fingerprint": fp,
        "sft_checkpoint_digest": "sft_sha_1",
        "checkpoint_digest": ckpt_dig,
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    assert verify_completed_run_artifacts(
        run_dir,
        expected_dataset_digest="data_sha_1",
        expected_config_fp=fp,
        expected_eval_splits=["id_test", "ood_test"],
        expected_sft_ckpt_digest="sft_sha_1",
        expected_split_counts={"id_test": 1, "ood_test": 1},
        expected_rollout_count=1,
        expected_step_count=1,
        require_pos_swap=True,
        require_rollouts=True,
        require_trajectory=True,
        require_checkpoint=True,
    )

    # Wrong expected prediction row count -> MUST NOT reuse!
    assert not verify_completed_run_artifacts(
        run_dir,
        expected_dataset_digest="data_sha_1",
        expected_config_fp=fp,
        expected_eval_splits=["id_test", "ood_test"],
        expected_sft_ckpt_digest="sft_sha_1",
        expected_split_counts={"id_test": 120, "ood_test": 120},
    )

    # Empty rollouts.jsonl -> MUST NOT reuse!
    (run_dir / "rollouts.jsonl").write_text("", encoding="utf-8")
    assert not verify_completed_run_artifacts(
        run_dir,
        expected_dataset_digest="data_sha_1",
        expected_config_fp=fp,
        expected_eval_splits=["id_test", "ood_test"],
        expected_sft_ckpt_digest="sft_sha_1",
    )
    (run_dir / "rollouts.jsonl").write_text("{}\n", encoding="utf-8")

    # Missing checkpoint_digest in manifest -> MUST NOT reuse!
    manifest_no_ckpt = dict(manifest)
    manifest_no_ckpt.pop("checkpoint_digest")
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest_no_ckpt), encoding="utf-8")
    assert not verify_completed_run_artifacts(
        run_dir,
        expected_dataset_digest="data_sha_1",
        expected_config_fp=fp,
        expected_eval_splits=["id_test", "ood_test"],
        expected_sft_ckpt_digest="sft_sha_1",
    )
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Mutated hyperparameter fingerprint -> MUST NOT reuse!
    mut_fp = compute_full_config_fingerprint(_base_payload(train_overrides={"kl_coef": 0.08}))
    assert not verify_completed_run_artifacts(
        run_dir,
        expected_dataset_digest="data_sha_1",
        expected_config_fp=mut_fp,
        expected_eval_splits=["id_test", "ood_test"],
        expected_sft_ckpt_digest="sft_sha_1",
    )

    # Tampered checkpoint bytes -> MUST NOT reuse!
    (ckpt / "adapter_model.safetensors").write_bytes(b"corrupted-weights")
    assert not verify_completed_run_artifacts(
        run_dir,
        expected_dataset_digest="data_sha_1",
        expected_config_fp=fp,
        expected_eval_splits=["id_test", "ood_test"],
        expected_sft_ckpt_digest="sft_sha_1",
    )

    # Missing eval summary JSON -> MUST NOT reuse!
    (ckpt / "adapter_model.safetensors").write_bytes(b"fake-weights-v1")
    (run_dir / "eval_ood_test.json").unlink()
    assert not verify_completed_run_artifacts(
        run_dir,
        expected_dataset_digest="data_sha_1",
        expected_config_fp=fp,
        expected_eval_splits=["id_test", "ood_test"],
        expected_sft_ckpt_digest="sft_sha_1",
    )
