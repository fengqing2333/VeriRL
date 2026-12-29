from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from _tiny_lm import TinyCausalLM  # noqa: E402
from verirl.algorithms import (  # noqa: E402
    AdvantageConfig,
    FrozenModelReferenceManager,
    GRPOConfig,
    compute_group_advantages,
    compute_grpo_loss,
    merge_sft_lora_and_init_rl_lora,
    setup_dual_adapter_policy,
    train_grpo,
)
from verirl.diagnostics import analyze_rollouts  # noqa: E402
from verirl.rollout.sampler import RolloutSamplerConfig  # noqa: E402
from verirl.schema import load_rollouts  # noqa: E402
from verirl.verifiers.base import TaskExample, TrainingVerifier, VerifierResult  # noqa: E402


class _SimpleWordTokenizer:
    """Compact deterministic tokenizer for fast TinyCausalLM GRPO tests."""

    def __init__(self, vocab_size: int = 32) -> None:
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.vocab_size = vocab_size
        self.padding_side = "left"

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        ids = [4 + (ord(ch) % (self.vocab_size - 4)) for ch in text[:16]]
        if not ids:
            ids = [4]
        return [self.bos_token_id, *ids] if add_special_tokens else ids

    def __call__(self, text: str, *, add_special_tokens: bool = True) -> dict[str, list[int]]:
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        kept = [int(t) for t in token_ids if not (skip_special_tokens and int(t) < 4)]
        return " ".join(str(t) for t in kept)


class _ParityRewardVerifier(TrainingVerifier):
    """Deterministic verifier rewarding completions based on first token parity."""

    name = "parity_test"

    def __init__(self, *, mode: str = "contrast") -> None:
        self.mode = mode

    def score(self, example: TaskExample, completion: str) -> VerifierResult:
        del example
        parts = completion.strip().split()
        first_tok = int(parts[0]) if parts and parts[0].isdigit() else 0
        is_even = (first_tok % 2) == 0

        if self.mode == "all_wrong_aux":
            aux = 0.2 if is_even else 0.0
            return VerifierResult(
                task_reward=0.0,
                aux_rewards={"format": aux},
                total_reward=aux,
                action_type="clarify" if is_even else "refuse",
                error_tag="wrong_task",
            )

        task = 1.0 if is_even else 0.0
        aux = 0.1 if len(parts) >= 3 else 0.0
        return VerifierResult(
            task_reward=task,
            aux_rewards={"format": aux},
            total_reward=task + aux,
            action_type="call" if is_even else "clarify",
            error_tag="" if is_even else "parity_mismatch",
        )


def _make_toy_examples(n: int = 4) -> list[TaskExample]:
    return [
        TaskExample(
            prompt_id=f"toy_p{i}",
            group_id=f"toy_g{i}",
            prompt=f"prompt_{i}_abc",
            expected_action="call",
        )
        for i in range(n)
    ]


def _alternating_generator(
    model: torch.nn.Module,
    expanded_prompts: Sequence[tuple[int, ...]],
    cfg: RolloutSamplerConfig,
) -> list[tuple[int, ...]]:
    """Deterministic contrasting completions (even vs odd token IDs) for reproducible clip tests."""
    del model
    length = min(cfg.max_new_tokens, 6)
    outputs: list[tuple[int, ...]] = []
    for idx in range(len(expanded_prompts)):
        if idx % 2 == 0:
            seq = tuple([6 + (idx % 3) * 2] * (length - 1) + [2])
        else:
            seq = tuple([7 + (idx % 3) * 2] * (length - 1) + [2])
        outputs.append(seq)
    return outputs


def test_grpo_loss_2x2_normalization_switches() -> None:
    # Two completions of unequal length (2 tokens vs 6 tokens) with opposite rewards
    policy_logps = torch.tensor(
        [
            [-1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
            [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    old_logps = policy_logps.detach().clone()
    ref_logps = old_logps.clone()
    mask = torch.tensor(
        [
            [True, True, False, False, False, False],
            [True, True, True, True, True, True],
        ]
    )

    rewards = torch.tensor([1.0, 0.0])
    adv_std_on = compute_group_advantages(rewards, AdvantageConfig(std_norm=True)).advantages
    adv_std_off = compute_group_advantages(rewards, AdvantageConfig(std_norm=False)).advantages
    # std_norm=True gives [+1, -1]; std_norm=False gives [+0.5, -0.5]
    assert torch.allclose(adv_std_on, torch.tensor([1.0, -1.0]), atol=1e-5)
    assert torch.allclose(adv_std_off, torch.tensor([0.5, -0.5]), atol=1e-5)

    # Check gradients for all 4 combinations of (std_norm x length_norm)
    grads: dict[tuple[bool, bool], torch.Tensor] = {}
    for std_norm, adv in ((True, adv_std_on), (False, adv_std_off)):
        for length_norm in (True, False):
            lp = policy_logps.detach().clone().requires_grad_(True)
            out = compute_grpo_loss(
                lp,
                old_logps,
                adv,
                mask,
                ref_logps=ref_logps,
                kl_coef=0.0,
                length_norm=length_norm,
                max_completion_length=6,
            )
            assert abs(out.ratio_mean - 1.0) < 1e-6
            assert out.clip_frac == 0.0
            out.loss.backward()
            assert lp.grad is not None
            grads[(std_norm, length_norm)] = lp.grad.clone()

    # length_norm=True: short seq (len 2) gets 3x larger per-token grad than long seq (len 6)
    short_tok_grad = float(grads[(True, True)][0, 0].abs().item())
    long_tok_grad = float(grads[(True, True)][1, 0].abs().item())
    assert pytest.approx(short_tok_grad / long_tok_grad, rel=1e-5) == 3.0

    # length_norm=False (Dr.GRPO): short seq and long seq get equal per-token grad magnitude
    short_dr_grad = float(grads[(False, False)][0, 0].abs().item())
    long_dr_grad = float(grads[(False, False)][1, 0].abs().item())
    assert pytest.approx(short_dr_grad, rel=1e-5) == long_dr_grad

    # std_norm=False halves gradient magnitude vs std_norm=True for rewards [1, 0] (std=0.5)
    assert torch.allclose(grads[(False, False)], 0.5 * grads[(True, False)], atol=1e-6)


def test_grpo_inner_updates_1_has_unit_ratio_and_zero_clip(tmp_path: Path) -> None:
    torch.manual_seed(42)
    model = TinyCausalLM(vocab_size=32, hidden_size=32, num_heads=4, num_layers=1, max_seq_len=64)
    ref_mgr = FrozenModelReferenceManager.from_sft_model(model)
    ref_before = {k: v.detach().clone() for k, v in ref_mgr.ref_model.state_dict().items()}

    cfg = GRPOConfig(
        num_steps=2,
        prompts_per_step=2,
        num_generations=4,
        generation_batch_size=8,
        train_micro_batch_size=4,
        inner_updates=1,
        learning_rate=1e-2,
        clip_eps=0.2,
        kl_coef=0.04,
        kl_estimator="k3",
        max_new_tokens=6,
        output_dir=str(tmp_path / "grpo_u1"),
        save_checkpoint=False,
    )
    res = train_grpo(
        model,
        ref_mgr,
        _make_toy_examples(4),
        _ParityRewardVerifier(),
        cfg,
        tokenizer=_SimpleWordTokenizer(32),
        generator=_alternating_generator,
    )

    assert res.total_steps == 2
    assert res.total_rollouts == 16
    assert res.rollouts_path is not None

    for step_m in res.history:
        assert step_m.inner_updates_run == 1
        assert abs(step_m.ratio_mean - 1.0) < 1e-5
        assert abs(step_m.ratio_min - 1.0) < 1e-5
        assert abs(step_m.ratio_max - 1.0) < 1e-5
        assert step_m.ratio_std < 1e-5
        assert step_m.clip_frac == 0.0

    # Reference policy weights must remain strictly untouched
    for k, v in ref_mgr.ref_model.state_dict().items():
        assert torch.equal(v, ref_before[k])

    # Exported rollouts.jsonl must pass strict v0.1 validation and verirl diagnose
    records = load_rollouts(res.rollouts_path)
    assert len(records) == 16
    diag = analyze_rollouts(records)
    assert diag.total_records == 16
    assert diag.num_steps == 2


def test_grpo_inner_updates_gt_1_triggers_real_clipping() -> None:
    torch.manual_seed(7)
    model = TinyCausalLM(vocab_size=32, hidden_size=32, num_heads=4, num_layers=1, max_seq_len=64)
    ref_mgr = FrozenModelReferenceManager.from_sft_model(model)

    cfg = GRPOConfig(
        num_steps=1,
        prompts_per_step=2,
        num_generations=4,
        generation_batch_size=8,
        train_micro_batch_size=4,
        inner_updates=4,
        learning_rate=5e-2,
        lr_scheduler="constant",
        warmup_ratio=0.0,
        clip_eps=0.05,
        kl_coef=0.0,
        max_new_tokens=6,
        save_checkpoint=False,
    )
    res = train_grpo(
        model,
        ref_mgr,
        _make_toy_examples(2),
        _ParityRewardVerifier(),
        cfg,
        tokenizer=_SimpleWordTokenizer(32),
        generator=_alternating_generator,
    )

    m = res.history[0]
    assert m.inner_updates_run == 4
    assert m.clip_frac > 0.0
    assert (m.ratio_max > 1.05) or (m.ratio_min < 0.95)
    assert m.ratio_std > 1e-3


def test_grpo_zero_var_task_filter_skips_all_wrong_aux_groups() -> None:
    torch.manual_seed(11)
    model = TinyCausalLM(vocab_size=32, hidden_size=32, num_heads=4, num_layers=1, max_seq_len=64)
    ref_mgr = FrozenModelReferenceManager.from_sft_model(model)
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}

    cfg = GRPOConfig(
        num_steps=1,
        prompts_per_step=2,
        num_generations=4,
        inner_updates=1,
        learning_rate=1e-2,
        zero_var_filter="task",
        max_new_tokens=6,
        save_checkpoint=False,
    )
    res = train_grpo(
        model,
        ref_mgr,
        _make_toy_examples(2),
        _ParityRewardVerifier(mode="all_wrong_aux"),
        cfg,
        tokenizer=_SimpleWordTokenizer(32),
        generator=_alternating_generator,
    )

    m = res.history[0]
    assert m.total_groups == 2
    assert m.effective_groups == 0
    assert m.task_zero_var_groups == 2
    assert m.all_wrong_aux_var_groups == 2
    assert m.inner_updates_run == 0
    # No parameter update should have occurred
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k])


def test_grpo_reference_policy_managers_and_safety_guard() -> None:
    torch.manual_seed(3)
    base = TinyCausalLM(vocab_size=32, hidden_size=32, num_heads=4, num_layers=1, max_seq_len=64)

    # 1. Passing the mutable policy_model itself as ref_policy must raise ValueError
    cfg = GRPOConfig(
        num_steps=1,
        prompts_per_step=1,
        num_generations=2,
        max_new_tokens=5,
        save_checkpoint=False,
    )
    with pytest.raises(ValueError, match="same mutable policy_model"):
        train_grpo(
            base,
            base,
            _make_toy_examples(1),
            _ParityRewardVerifier(),
            cfg,
            tokenizer=_SimpleWordTokenizer(32),
            generator=_alternating_generator,
        )

    # 2. DualAdapterReferenceManager works seamlessly with train_grpo
    peft = pytest.importorskip("peft")
    lora_cfg = peft.LoraConfig(
        r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], bias="none"
    )
    sft_peft = peft.get_peft_model(base, lora_cfg)
    dual_mgr = setup_dual_adapter_policy(
        sft_peft,
        ref_adapter_name="ref",
        policy_adapter_name="policy",
        delete_source_adapter=True,
    )
    res_dual = train_grpo(
        dual_mgr.model,
        dual_mgr,
        _make_toy_examples(2),
        _ParityRewardVerifier(),
        cfg,
        tokenizer=_SimpleWordTokenizer(32),
        generator=_alternating_generator,
    )
    assert res_dual.total_steps == 1
    assert res_dual.history[0].clip_frac == 0.0

    # 3. MergedSFTReferenceManager works seamlessly with train_grpo
    base2 = TinyCausalLM(vocab_size=32, hidden_size=32, num_heads=4, num_layers=1, max_seq_len=64)
    sft_peft2 = peft.get_peft_model(base2, lora_cfg)
    rl_model, merged_mgr = merge_sft_lora_and_init_rl_lora(
        sft_peft2,
        lora_cfg,
        rl_adapter_name="policy",
        return_manager=True,
    )
    res_merged = train_grpo(
        rl_model,
        merged_mgr,
        _make_toy_examples(2),
        _ParityRewardVerifier(),
        cfg,
        tokenizer=_SimpleWordTokenizer(32),
        generator=_alternating_generator,
    )
    assert res_merged.total_steps == 1
    assert res_merged.history[0].clip_frac == 0.0


def test_grpo_correctness_aware_suppresses_all_wrong_aux_updates() -> None:
    torch.manual_seed(19)
    model_zero = TinyCausalLM(
        vocab_size=32, hidden_size=32, num_heads=4, num_layers=1, max_seq_len=64
    )
    ref_zero = FrozenModelReferenceManager.from_sft_model(model_zero)
    before_zero = {k: v.detach().clone() for k, v in model_zero.state_dict().items()}

    # With kl_coef=0.0 and aux_gate_all_wrong=0.0, all-wrong aux groups yield exact zero grad
    cfg_zero = GRPOConfig(
        num_steps=1,
        prompts_per_step=2,
        num_generations=4,
        inner_updates=1,
        learning_rate=1e-2,
        kl_coef=0.0,
        correctness_aware=True,
        aux_gate_all_wrong=0.0,
        max_new_tokens=6,
        save_checkpoint=False,
    )
    res_zero = train_grpo(
        model_zero,
        ref_zero,
        _make_toy_examples(2),
        _ParityRewardVerifier(mode="all_wrong_aux"),
        cfg_zero,
        tokenizer=_SimpleWordTokenizer(32),
        generator=_alternating_generator,
    )
    assert res_zero.total_generated_tokens > 0
    assert res_zero.history[0].grad_norm == 0.0
    for k, v in model_zero.state_dict().items():
        assert torch.allclose(v, before_zero[k], atol=1e-7)

    # With aux_gate_all_wrong=0.2 (damped cold-start), non-zero update occurs
    torch.manual_seed(19)
    model_damped = TinyCausalLM(
        vocab_size=32, hidden_size=32, num_heads=4, num_layers=1, max_seq_len=64
    )
    ref_damped = FrozenModelReferenceManager.from_sft_model(model_damped)
    cfg_damped = GRPOConfig(
        num_steps=1,
        prompts_per_step=2,
        num_generations=4,
        inner_updates=1,
        learning_rate=1e-2,
        kl_coef=0.0,
        correctness_aware=True,
        aux_gate_all_wrong=0.2,
        max_new_tokens=6,
        save_checkpoint=False,
    )
    res_damped = train_grpo(
        model_damped,
        ref_damped,
        _make_toy_examples(2),
        _ParityRewardVerifier(mode="all_wrong_aux"),
        cfg_damped,
        tokenizer=_SimpleWordTokenizer(32),
        generator=_alternating_generator,
    )
    assert res_damped.history[0].grad_norm > 0.0
