from __future__ import annotations

import copy
import math

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from _tiny_lm import TinyCausalLM  # noqa: E402
from verirl.algorithms import (  # noqa: E402
    DPOConfig,
    FrozenModelReferenceManager,
    SFTConfig,
    SFTExample,
    TokenizedPreferencePair,
    build_preference_pairs_from_rollouts,
    compute_dpo_loss,
    merge_sft_lora_and_init_rl_lora,
    reference_policy_context,
    setup_dual_adapter_policy,
    train_dpo_on_pairs,
    train_online_dpo,
    train_sft,
)
from verirl.verifiers.base import TaskExample  # noqa: E402
from verirl.verifiers.tool_use import ToolUseVerifier  # noqa: E402


def test_compute_dpo_loss_exact_reference_formula() -> None:
    pi_w = torch.tensor([-10.0, -5.5, -8.2], requires_grad=True)
    pi_l = torch.tensor([-12.0, -4.0, -9.0], requires_grad=True)
    ref_w = torch.tensor([-11.0, -6.0, -8.0])
    ref_l = torch.tensor([-11.5, -5.0, -8.5])
    beta = 0.2

    out = compute_dpo_loss(pi_w, pi_l, ref_w, ref_l, beta=beta, length_normalize=False)

    # Exact hand-written formula
    manual_w = beta * (pi_w - ref_w)
    manual_l = beta * (pi_l - ref_l)
    manual_loss = -F.logsigmoid(manual_w - manual_l).mean()

    assert torch.allclose(out.loss, manual_loss, atol=1e-6)
    assert torch.allclose(out.chosen_rewards, manual_w.detach(), atol=1e-6)
    assert torch.allclose(out.rejected_rewards, manual_l.detach(), atol=1e-6)
    assert torch.allclose(out.reward_margin, (manual_w - manual_l).detach(), atol=1e-6)
    expected_acc = ((manual_w > manual_l).float().mean()).item()
    assert math.isclose(out.reward_accuracy, expected_acc, abs_tol=1e-6)

    # Length-normalized mode
    w_lens = torch.tensor([10, 5, 8])
    l_lens = torch.tensor([12, 4, 9])
    out_norm = compute_dpo_loss(
        pi_w,
        pi_l,
        ref_w,
        ref_l,
        beta=beta,
        length_normalize=True,
        chosen_lengths=w_lens,
        rejected_lengths=l_lens,
    )
    norm_w = beta * ((pi_w / w_lens.float()) - (ref_w / w_lens.float()))
    norm_l = beta * ((pi_l / l_lens.float()) - (ref_l / l_lens.float()))
    norm_loss = -F.logsigmoid(norm_w - norm_l).mean()
    assert torch.allclose(out_norm.loss, norm_loss, atol=1e-6)

    with pytest.raises(ValueError, match="chosen_lengths"):
        compute_dpo_loss(pi_w, pi_l, ref_w, ref_l, beta=beta, length_normalize=True)


def test_build_preference_pairs_margin_filtering_and_ordering() -> None:
    prompts = ["p_zero_var", "p_below_margin", "p_exact_boundary", "p_multi"]
    completions = [
        ["a", "b", "c"],
        ["good", "almost"],
        ["win", "lose"],
        ["best", "mid", "worst", "worst"],
    ]
    rewards = [
        [0.5, 0.5, 0.5],  # zero variance -> filtered
        [0.9, 0.75],  # margin 0.15 < 0.2 -> filtered
        [1.0, 0.8],  # exact boundary 1.0 - 0.8 = 0.2 -> kept (handles float eps)
        [1.2, 0.6, -0.8, -0.8],  # best vs worst margin 2.0, deduplicated
    ]

    pairs = build_preference_pairs_from_rollouts(
        prompts,
        completions,
        rewards,
        min_reward_margin=0.2,
        max_pairs_per_prompt=1,
    )
    assert len(pairs) == 2
    assert pairs[0].prompt == "p_exact_boundary"
    assert pairs[0].chosen == "win"
    assert pairs[0].rejected == "lose"
    assert math.isclose(pairs[0].reward_margin, 0.2, abs_tol=1e-9)

    assert pairs[1].prompt == "p_multi"
    assert pairs[1].chosen == "best"
    assert pairs[1].rejected == "worst"
    assert math.isclose(pairs[1].reward_margin, 2.0, abs_tol=1e-9)


def test_dpo_20_sample_toy_overfitting() -> None:
    torch.manual_seed(2026)
    policy = TinyCausalLM(vocab_size=64, hidden_size=48, num_heads=4, num_layers=2)
    ref_mgr = FrozenModelReferenceManager.from_sft_model(policy)

    pairs: list[TokenizedPreferencePair] = []
    for i in range(20):
        prompt = (2 + (i % 10), 12 + (i // 2), 22 + (i % 5))
        chosen = (30 + (i % 8), 38 + (i % 8), 46)
        rejected = (48 + (i % 8), 56 + (i % 7), 62)
        pairs.append(
            TokenizedPreferencePair(
                prompt_ids=prompt,
                chosen_ids=chosen,
                rejected_ids=rejected,
                prompt_id=f"dpo_{i}",
            )
        )

    cfg = DPOConfig(
        beta=0.2,
        learning_rate=6e-3,
        num_epochs_per_iter=25,
        batch_size=10,
        grad_accum_steps=1,
        lr_scheduler="cosine",
        warmup_ratio=0.05,
        seed=42,
    )
    result = train_dpo_on_pairs(policy, ref_mgr, pairs, cfg, pad_token_id=0)

    assert result.total_steps == 50
    initial_loss = result.history[0]["loss"]
    assert math.isclose(initial_loss, math.log(2.0), abs_tol=0.05)
    assert result.final_loss < 0.15
    assert result.final_reward_margin > 1.5
    assert result.final_reward_accuracy >= 0.95


def test_train_online_dpo_end_to_end_with_tool_use_verifier() -> None:
    torch.manual_seed(77)
    policy = TinyCausalLM(vocab_size=64, hidden_size=32, num_heads=4, num_layers=2)
    ref_mgr = FrozenModelReferenceManager.from_sft_model(policy)

    weather_tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "date": {"type": "string"}},
                "required": ["city", "date"],
            },
        },
    }
    examples = [
        TaskExample(
            prompt_id="p1",
            group_id="g1",
            prompt="Check weather in Seattle on 2026-06-01.",
            expected_action="call",
            tools=[weather_tool],
            expected_call={
                "name": "get_weather",
                "arguments": {"city": "Seattle", "date": "2026-06-01"},
            },
        ),
        TaskExample(
            prompt_id="p2",
            group_id="g1",
            prompt="Check weather in Seattle.",
            expected_action="clarify",
            tools=[weather_tool],
            missing_args=["date"],
        ),
    ]

    def toy_sampler(
        model: torch.nn.Module,
        prompts: list[str],
        num_generations: int,
    ) -> list[list[str]]:
        del model, num_generations
        good_call = (
            '<tool_call>{"name": "get_weather", '
            '"arguments": {"city": "Seattle", "date": "2026-06-01"}}</tool_call>'
        )
        bad_call = (
            '<tool_call>{"name": "get_weather", '
            '"arguments": {"city": "Seattle", "date": "2026-01-01"}}</tool_call>'
        )
        return [
            [good_call, "<clarify>What date?</clarify>"],
            ["<clarify>Please provide the date.</clarify>", bad_call],
        ][: len(prompts)]

    def toy_pair_tokenizer(pairs: list[object]) -> list[TokenizedPreferencePair]:
        out: list[TokenizedPreferencePair] = []
        for idx, p in enumerate(pairs):
            prompt_ids = tuple(2 + ((ord(ch) + idx) % 15) for ch in p.prompt[:6])
            chosen_ids = tuple(20 + (ord(ch) % 20) for ch in p.chosen[:6])
            rejected_ids = tuple(40 + (ord(ch) % 20) for ch in p.rejected[:6])
            out.append(
                TokenizedPreferencePair(
                    prompt_ids=prompt_ids,
                    chosen_ids=chosen_ids,
                    rejected_ids=rejected_ids,
                    prompt_id=p.prompt_id,
                    chosen_reward=p.chosen_reward,
                    rejected_reward=p.rejected_reward,
                )
            )
        return out

    before_weights = {k: v.detach().clone() for k, v in policy.state_dict().items()}
    ref_before = {k: v.detach().clone() for k, v in ref_mgr.ref_model.state_dict().items()}

    cfg = DPOConfig(
        beta=0.1,
        min_reward_margin=0.2,
        learning_rate=5e-3,
        num_iterations=3,
        num_epochs_per_iter=4,
        num_generations=2,
        batch_size=2,
        lr_scheduler="constant",
        warmup_ratio=0.0,
        seed=42,
    )
    res = train_online_dpo(
        policy,
        ref_mgr,
        examples,
        ToolUseVerifier(recipe="R2"),
        cfg,
        pad_token_id=0,
        sampler=toy_sampler,
        pair_tokenizer=toy_pair_tokenizer,
    )

    assert res.total_steps == 12
    assert res.total_pairs_used == 24
    assert res.final_reward_margin > 0.0
    # Policy weights updated while reference weights remained strictly frozen
    assert any(
        not torch.equal(before_weights[k], policy.state_dict()[k]) for k in before_weights
    )
    assert all(
        torch.equal(ref_before[k], ref_mgr.ref_model.state_dict()[k]) for k in ref_before
    )


def test_reference_policy_isolation_post_sft_neq_pre_sft_base() -> None:
    peft = pytest.importorskip("peft")
    torch.manual_seed(314)

    raw_base = TinyCausalLM(vocab_size=48, hidden_size=32, num_heads=4, num_layers=2)
    raw_base.eval()
    probe_ids = torch.tensor([[2, 5, 8, 11, 14]], dtype=torch.long)
    probe_mask = torch.ones_like(probe_ids)

    with torch.no_grad():
        raw_base_logits = raw_base(probe_ids, attention_mask=probe_mask).logits.clone()

    # Step 1: Run SFT with LoRA so post-SFT policy diverges meaningfully from raw pre-SFT base
    sft_lora_cfg = peft.LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=["q_proj", "v_proj"],
        bias="none",
    )
    sft_model_a = peft.get_peft_model(copy.deepcopy(raw_base), sft_lora_cfg)
    sft_data = [
        SFTExample(prompt_ids=(2, 5, 8), completion_ids=(11, 14, 17)),
        SFTExample(prompt_ids=(3, 6, 9), completion_ids=(12, 15, 18)),
    ]
    train_sft(
        sft_model_a,
        sft_data,
        SFTConfig(
            learning_rate=2e-2,
            num_epochs=15,
            batch_size=2,
            lr_scheduler="constant",
            warmup_ratio=0.0,
            seed=42,
        ),
        pad_token_id=0,
    )
    sft_model_a.eval()
    with torch.no_grad():
        post_sft_logits = sft_model_a(probe_ids, attention_mask=probe_mask).logits.clone()

    # Sanity check: SFT genuinely changed the policy relative to raw pre-SFT base
    assert (post_sft_logits - raw_base_logits).abs().max().item() > 1e-2

    # Clone post-SFT PEFT model to test BOTH reference management strategies
    sft_model_b = copy.deepcopy(sft_model_a)

    # Strategy A: Merge SFT LoRA into frozen base, then attach fresh RL LoRA
    rl_lora_cfg = peft.LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=["q_proj", "v_proj"],
        bias="none",
    )
    rl_model_merged, merged_ref_mgr = merge_sft_lora_and_init_rl_lora(
        sft_model_a,
        rl_lora_cfg,
        rl_adapter_name="policy",
        return_manager=True,
    )
    with merged_ref_mgr.reference_context() as ref_m:
        merged_ref_logits_before = ref_m(probe_ids, attention_mask=probe_mask).logits.clone()

    assert torch.allclose(merged_ref_logits_before, post_sft_logits, atol=1e-5)
    assert (merged_ref_logits_before - raw_base_logits).abs().max().item() > 1e-2

    # Run DPO updates on merged RL model; policy changes, reference stays locked to post-SFT
    dpo_pairs = [
        TokenizedPreferencePair(prompt_ids=(2, 5, 8), chosen_ids=(11, 14), rejected_ids=(20, 21)),
        TokenizedPreferencePair(prompt_ids=(3, 6, 9), chosen_ids=(12, 15), rejected_ids=(22, 23)),
    ]
    train_dpo_on_pairs(
        rl_model_merged,
        merged_ref_mgr,
        dpo_pairs,
        DPOConfig(
            beta=0.2,
            learning_rate=2e-2,
            num_epochs_per_iter=8,
            batch_size=2,
            lr_scheduler="constant",
            warmup_ratio=0.0,
            seed=42,
        ),
        pad_token_id=0,
    )
    rl_model_merged.eval()
    with torch.no_grad():
        merged_policy_after = rl_model_merged(probe_ids, attention_mask=probe_mask).logits.clone()
    with merged_ref_mgr.reference_context() as ref_m:
        merged_ref_logits_after = ref_m(probe_ids, attention_mask=probe_mask).logits.clone()

    assert (merged_policy_after - post_sft_logits).abs().max().item() > 1e-3
    assert torch.allclose(merged_ref_logits_after, post_sft_logits, atol=1e-5)

    # Strategy B: Dual-Adapter (frozen 'ref' adapter + trainable 'policy' adapter)
    dual_mgr = setup_dual_adapter_policy(
        sft_model_b,
        ref_adapter_name="ref",
        policy_adapter_name="policy",
    )
    dual_mgr.model.eval()
    with torch.no_grad():
        dual_policy_before = dual_mgr.model(probe_ids, attention_mask=probe_mask).logits.clone()
    with reference_policy_context(dual_mgr.model, "ref") as ref_m:
        dual_ref_before = ref_m(probe_ids, attention_mask=probe_mask).logits.clone()

    assert torch.allclose(dual_policy_before, post_sft_logits, atol=1e-5)
    assert torch.allclose(dual_ref_before, post_sft_logits, atol=1e-5)
    assert (dual_ref_before - raw_base_logits).abs().max().item() > 1e-2

    train_dpo_on_pairs(
        dual_mgr.model,
        dual_mgr,
        dpo_pairs,
        DPOConfig(
            beta=0.2,
            learning_rate=2e-2,
            num_epochs_per_iter=8,
            batch_size=2,
            lr_scheduler="constant",
            warmup_ratio=0.0,
            seed=42,
        ),
        pad_token_id=0,
    )
    dual_mgr.model.eval()
    with torch.no_grad():
        dual_policy_after = dual_mgr.model(probe_ids, attention_mask=probe_mask).logits.clone()
    with dual_mgr.reference_context() as ref_m:
        dual_ref_after = ref_m(probe_ids, attention_mask=probe_mask).logits.clone()

    assert (dual_policy_after - post_sft_logits).abs().max().item() > 1e-3
    assert torch.allclose(dual_ref_after, post_sft_logits, atol=1e-5)
    assert (dual_ref_after - raw_base_logits).abs().max().item() > 1e-2
