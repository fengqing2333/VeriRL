from __future__ import annotations

import copy
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from _tiny_lm import TinyCausalLM  # noqa: E402
from verirl.algorithms import SFTConfig, SFTExample, compute_masked_sft_loss, train_sft  # noqa: E402
from verirl.rollout import build_prompt_completion_tensors  # noqa: E402


def _make_toy_sft_dataset(num_samples: int = 20) -> list[SFTExample]:
    """Build 20 deterministic, distinct prompt -> completion toy mappings."""
    dataset: list[SFTExample] = []
    for i in range(num_samples):
        # Distinct 3-token prompt IDs in [2..41], deterministic 3-4 token completion in [42..61]
        p0 = 2 + (i % 10)
        p1 = 12 + (i // 2)
        p2 = 22 + (i % 7)
        c0 = 42 + (i % 10)
        c1 = 52 + (i % 10)
        c2 = 42 + ((i * 3) % 10)
        comp = (c0, c1, c2) if (i % 2 == 0) else (c0, c1, c2, 62)
        dataset.append(SFTExample(prompt_ids=(p0, p1, p2), completion_ids=comp))
    return dataset


def test_compute_masked_sft_loss_ignores_prompt_padding_and_empty_mask() -> None:
    torch.manual_seed(11)
    input_ids, attn_mask, comp_mask = build_prompt_completion_tensors(
        [[1, 2, 3], [4, 5]],
        [[10, 11], [12, 13, 14]],
        pad_token_id=0,
        left_pad_prompts=False,
    )
    vocab_size = 20
    logits = torch.randn(2, 5, vocab_size, requires_grad=True)
    out = compute_masked_sft_loss(logits, input_ids, comp_mask, attention_mask=attn_mask)

    # Manual reference CE on valid completion targets only
    # Row 0: [1, 2, 3, 10, 11] -> logits[0, 2]->10, logits[0, 3]->11
    # Row 1: [4, 5, 12, 13, 14] -> logits[1, 1]->12, logits[1, 2]->13, logits[1, 3]->14
    manual_losses = [
        F.cross_entropy(logits[0, 2], torch.tensor(10)),
        F.cross_entropy(logits[0, 3], torch.tensor(11)),
        F.cross_entropy(logits[1, 1], torch.tensor(12)),
        F.cross_entropy(logits[1, 2], torch.tensor(13)),
        F.cross_entropy(logits[1, 3], torch.tensor(14)),
    ]
    manual_mean = torch.stack(manual_losses).mean()
    assert out.valid_tokens.item() == 5
    assert torch.allclose(out.loss, manual_mean, atol=1e-6)

    out.loss.backward()
    assert logits.grad is not None
    # Prompt-predicting positions and final unused position must have exact 0 gradient
    assert logits.grad[0, 0].abs().sum().item() == 0.0
    assert logits.grad[0, 1].abs().sum().item() == 0.0
    assert logits.grad[0, 4].abs().sum().item() == 0.0
    assert logits.grad[1, 0].abs().sum().item() == 0.0
    assert logits.grad[1, 4].abs().sum().item() == 0.0

    # Empty completion mask must return finite 0.0 and allow backward with zero grads
    logits_empty = torch.randn(2, 5, vocab_size, requires_grad=True)
    empty_mask = torch.zeros_like(comp_mask)
    empty_out = compute_masked_sft_loss(logits_empty, input_ids, empty_mask)
    assert empty_out.valid_tokens.item() == 0
    assert empty_out.loss.item() == 0.0
    assert empty_out.token_accuracy == 0.0
    empty_out.loss.backward()
    assert logits_empty.grad is not None
    assert logits_empty.grad.abs().sum().item() == 0.0


def test_sft_gradient_accumulation_exact_equivalence_variable_lengths() -> None:
    torch.manual_seed(42)
    base_model = TinyCausalLM(vocab_size=64, hidden_size=24, num_heads=4, num_layers=2)
    model_full = copy.deepcopy(base_model)
    model_accum = copy.deepcopy(base_model)

    # Deliberately different completion lengths (1, 5, 2, 4) across micro-batches!
    examples = [
        SFTExample(prompt_ids=(1, 2), completion_ids=(10,)),
        SFTExample(prompt_ids=(3, 4, 5), completion_ids=(11, 12, 13, 14, 15)),
        SFTExample(prompt_ids=(6, 7), completion_ids=(16, 17)),
        SFTExample(prompt_ids=(8, 9, 10, 11), completion_ids=(18, 19, 20, 21)),
    ]

    cfg_full = SFTConfig(
        learning_rate=1e-2,
        num_epochs=1,
        batch_size=4,
        grad_accum_steps=1,
        max_grad_norm=10.0,
        lr_scheduler="constant",
        warmup_ratio=0.0,
        shuffle=False,
        seed=42,
    )
    cfg_accum = SFTConfig(
        learning_rate=1e-2,
        num_epochs=1,
        batch_size=2,
        grad_accum_steps=2,
        max_grad_norm=10.0,
        lr_scheduler="constant",
        warmup_ratio=0.0,
        shuffle=False,
        seed=42,
    )

    opt_full = torch.optim.SGD(model_full.parameters(), lr=cfg_full.learning_rate)
    opt_accum = torch.optim.SGD(model_accum.parameters(), lr=cfg_accum.learning_rate)
    res_full = train_sft(model_full, examples, cfg_full, pad_token_id=0, optimizer=opt_full)
    res_accum = train_sft(model_accum, examples, cfg_accum, pad_token_id=0, optimizer=opt_accum)

    assert res_full.total_steps == 1
    assert res_accum.total_steps == 1
    assert abs(res_full.final_loss - res_accum.final_loss) < 1e-5

    for (name_a, p_a), (name_b, p_b) in zip(
        model_full.named_parameters(),
        model_accum.named_parameters(),
        strict=True,
    ):
        assert name_a == name_b
        assert p_a.grad is not None and p_b.grad is not None
        grad_diff = (p_a.grad - p_b.grad).abs().max().item()
        assert grad_diff < 1e-5, f"Gradient {name_a} diverged by {grad_diff:.3e}"
        max_diff = (p_a.detach() - p_b.detach()).abs().max().item()
        assert max_diff < 1e-5, f"Parameter {name_a} diverged by {max_diff:.3e}"


def test_sft_20_sample_toy_overfitting_and_checkpoint_save(tmp_path: Path) -> None:
    torch.manual_seed(1234)
    model = TinyCausalLM(vocab_size=64, hidden_size=48, num_heads=4, num_layers=2)
    dataset = _make_toy_sft_dataset(20)
    save_dir = tmp_path / "sft_ckpt"

    cfg = SFTConfig(
        learning_rate=8e-3,
        num_epochs=45,
        batch_size=10,
        grad_accum_steps=1,
        max_grad_norm=1.0,
        lr_scheduler="cosine",
        warmup_ratio=0.05,
        seed=42,
        output_dir=str(save_dir),
    )

    result = train_sft(model, dataset, cfg, pad_token_id=0)
    assert result.total_steps == 90
    initial_loss = result.history[0]["loss"]
    assert result.final_loss < 0.1 * initial_loss
    assert result.final_loss < 0.15
    assert result.final_token_accuracy >= 0.95
    assert (save_dir / "model.pt").exists()
