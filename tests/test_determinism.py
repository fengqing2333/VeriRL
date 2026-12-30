"""Unit tests for v2.1.1 determinism controls, RNG isolation, and trajectory divergence locator."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from verirl.algorithms.grpo import GRPOConfig, train_grpo  # noqa: E402
from verirl.algorithms.reference import FrozenModelReferenceManager  # noqa: E402
from verirl.rollout.determinism import (  # noqa: E402
    DeterminismConfig,
    StepTrajectoryRecorder,
    apply_determinism_mode,
    capture_rng_state,
    compare_trajectories,
    isolated_rng_context,
    optimizer_state_digest,
    parameter_l2_linf_diff,
    restore_rng_state,
    rng_state_digests,
    seed_all_rngs,
    trainable_params_digest,
)
from verirl.verifiers.base import TaskExample, TrainingVerifier, VerifierResult  # noqa: E402


class _TinyLM(nn.Module):
    def __init__(self, vocab_size: int = 16, hidden: int = 12) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden)
        self.head = nn.Linear(hidden, vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> Any:
        x = self.embed(input_ids)
        logits = self.head(x)
        return type("_Out", (), {"logits": logits})()


class _TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def __call__(self, text: str, **kwargs: Any) -> dict[str, list[int]]:
        ids = [2 + (ord(c) % 10) for c in text[:8]]
        return {"input_ids": ids}

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(int(x)) for x in ids if (not skip_special_tokens or x not in (0, 1)))


class _ToggleVerifier(TrainingVerifier):
    def __init__(self, *, flip_step_1_aux: bool = False) -> None:
        self.flip_step_1_aux = flip_step_1_aux

    def score(self, example: TaskExample, completion: str) -> VerifierResult:
        toks = completion.split()
        has_even = any(int(t) % 2 == 0 for t in toks if t.isdigit())
        if example.prompt_id == "p_all_wrong":
            aux = 0.2 if (has_even and not self.flip_step_1_aux) else 0.0
            return VerifierResult(
                task_reward=0.0,
                aux_rewards={"format": aux},
                total_reward=aux,
                action_type="clarify",
                error_tag="unfocused_clarification",
            )
        task_r = 1.0 if has_even else 0.0
        return VerifierResult(
            task_reward=task_r,
            aux_rewards={"format": 0.2},
            total_reward=task_r + 0.2,
            action_type="call" if has_even else "clarify",
            error_tag="none" if has_even else "over_clarification",
        )


def _toy_generator(
    model: nn.Module,
    prompt_ids: list[tuple[int, ...]],
    cfg: Any,
) -> list[tuple[int, ...]]:
    out: list[tuple[int, ...]] = []
    for p in prompt_ids:
        inp = torch.tensor([list(p)], dtype=torch.long)
        with torch.no_grad():
            logits = model(inp).logits[0, -1]
            probs = torch.softmax(logits, dim=-1)
            toks = torch.multinomial(probs, num_samples=3, replacement=True).tolist()
        out.append(tuple(int(t) for t in toks))
    return out


def test_rng_isolation_and_digests() -> None:
    seed_all_rngs(123)
    d0 = rng_state_digests()
    snap = capture_rng_state()
    _ = torch.randn(5)
    d1 = rng_state_digests()
    assert d1["torch_cpu_rng"] != d0["torch_cpu_rng"]

    restore_rng_state(snap)
    d2 = rng_state_digests()
    assert d2 == d0

    with isolated_rng_context(999):
        inner = rng_state_digests()
        assert inner["torch_cpu_rng"] != d0["torch_cpu_rng"]
        _ = torch.randn(4)
    assert rng_state_digests() == d0


def test_apply_determinism_mode_reports_state() -> None:
    prev = torch.are_deterministic_algorithms_enabled()
    try:
        rep = apply_determinism_mode(
            DeterminismConfig(enabled=True, strict_algorithms=True, warn_only=True)
        )
        assert rep["torch_deterministic_algorithms_enabled"] is True
        assert rep["torch_deterministic_warn_only"] is True
        rep_off = apply_determinism_mode(DeterminismConfig(enabled=False))
        assert rep_off["torch_deterministic_algorithms_enabled"] is False
    finally:
        torch.use_deterministic_algorithms(prev)


def test_grpo_deterministic_repeat_and_divergence_locator(tmp_path: Path) -> None:
    prev = torch.are_deterministic_algorithms_enabled()
    try:
        seed_all_rngs(7)
        base_model = _TinyLM()
        examples = [
            TaskExample(prompt_id="p_ok", group_id="g0", prompt="hello", expected_action="call"),
            TaskExample(
                prompt_id="p_all_wrong",
                group_id="g1",
                prompt="world",
                expected_action="clarify",
            ),
        ]
        tok = _TinyTokenizer()

        def _run_once(
            subdir: str,
            *,
            rollout_seed: int = 101,
            aux_gate_all_wrong: float = 1.0,
        ) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
            m = copy.deepcopy(base_model)
            ref = FrozenModelReferenceManager.from_sft_model(m)
            rec = StepTrajectoryRecorder()
            cfg = GRPOConfig(
                num_steps=2,
                prompts_per_step=1,
                num_generations=4,
                train_micro_batch_size=4,
                inner_updates=2,
                learning_rate=1e-2,
                kl_coef=0.05,
                correctness_aware=True,
                aux_gate_all_wrong=aux_gate_all_wrong,
                max_new_tokens=4,
                seed=17,
                schedule_seed=42,
                rollout_seed=rollout_seed,
                optimizer_seed=17,
                deterministic_mode=True,
                deterministic_warn_only=True,
                record_trajectory=True,
                shuffle=False,
                output_dir=str(tmp_path / subdir),
                save_checkpoint=False,
            )
            res = train_grpo(
                m,
                ref,
                examples,
                _ToggleVerifier(),
                cfg,
                tokenizer=tok,
                generator=_toy_generator,
                trajectory_recorder=rec,
            )
            assert res.trajectory_path is not None
            assert Path(res.trajectory_path).exists()
            state = {k: v.detach().clone() for k, v in m.named_parameters() if v.requires_grad}
            return rec.to_dict(), state

        # 1. Identical deterministic repeats must match bit-for-bit at every stage
        traj_e1, st_e1 = _run_once("e1", rollout_seed=101, aux_gate_all_wrong=1.0)
        traj_e2, st_e2 = _run_once("e2", rollout_seed=101, aux_gate_all_wrong=1.0)
        cmp_ee = compare_trajectories(traj_e1, traj_e2)
        assert cmp_ee["exact_trajectory_match"] is True, (
            f"Unexpected div: {cmp_ee['first_divergence']}"
        )
        assert cmp_ee["first_divergence"] is None
        assert cmp_ee["token_exact_match_rate"] == 1.0
        assert cmp_ee["final_param_digest_match"] is True
        pdiff = parameter_l2_linf_diff(st_e1, st_e2)
        assert pdiff["l2_diff"] == 0.0
        assert pdiff["linf_diff"] == 0.0

        # 2. E vs F: step 0 has no all-wrong aux group -> identical through step 0!
        # Step 1 hits p_all_wrong -> diverges precisely at step 1 applied_advantages!
        traj_f, st_f = _run_once("f1", rollout_seed=101, aux_gate_all_wrong=0.0)
        cmp_ef = compare_trajectories(traj_e1, traj_f)
        # If step 1 sampled non-zero aux variance, divergence must be at step 1 applied_advantages
        if traj_e1["steps"][1]["all_wrong_aux_var_groups"] > 0:
            assert cmp_ef["first_divergence_step"] == 1
            assert cmp_ef["first_divergence_stage"] == "applied_advantages"
            assert parameter_l2_linf_diff(st_e1, st_f)["l2_diff"] > 0.0

        # 3. Changing rollout_seed while keeping schedule_seed & optimizer_seed fixed
        traj_r2, _ = _run_once("r2", rollout_seed=202, aux_gate_all_wrong=1.0)
        cmp_roll = compare_trajectories(traj_e1, traj_r2)
        assert cmp_roll["first_divergence_step"] == 0
        assert cmp_roll["first_divergence_stage"] == "rng_before_rollout"

        # 4. Digest helpers sanity
        opt = torch.optim.AdamW(base_model.parameters(), lr=1e-3)
        assert trainable_params_digest(base_model)["num_tensors"] > 0
        assert optimizer_state_digest(opt)["num_params_with_state"] == 0
    finally:
        torch.use_deterministic_algorithms(prev)
