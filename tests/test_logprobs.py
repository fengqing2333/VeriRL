from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from _tiny_lm import TinyCausalLM  # noqa: E402
from verirl.rollout import (  # noqa: E402
    build_prompt_completion_tensors,
    compute_completion_logprobs,
    compute_position_ids,
    gather_logprobs_and_entropy,
)


def test_build_prompt_completion_tensors_left_and_right_padding() -> None:
    prompts = [[1, 2], [3, 4, 5, 6]]
    completions = [[7, 8, 9], [10]]
    pad_id = 0

    input_ids, attn_mask, comp_mask = build_prompt_completion_tensors(
        prompts,
        completions,
        pad_id,
        left_pad_prompts=True,
    )
    assert input_ids.shape == (2, 7)
    assert input_ids[0].tolist() == [0, 0, 1, 2, 7, 8, 9]
    assert attn_mask[0].tolist() == [0, 0, 1, 1, 1, 1, 1]
    assert comp_mask[0].tolist() == [0, 0, 0, 0, 1, 1, 1]

    assert input_ids[1].tolist() == [3, 4, 5, 6, 10, 0, 0]
    assert attn_mask[1].tolist() == [1, 1, 1, 1, 1, 0, 0]
    assert comp_mask[1].tolist() == [0, 0, 0, 0, 1, 0, 0]

    pos_ids = compute_position_ids(attn_mask)
    assert pos_ids[0].tolist() == [0, 0, 0, 1, 2, 3, 4]
    assert pos_ids[1].tolist() == [0, 1, 2, 3, 4, 0, 0]

    # Right-padded SFT layout
    r_ids, r_attn, r_comp = build_prompt_completion_tensors(
        prompts,
        completions,
        pad_id,
        left_pad_prompts=False,
    )
    assert r_ids.shape == (2, 5)
    assert r_ids[0].tolist() == [1, 2, 7, 8, 9]
    assert r_attn[0].tolist() == [1, 1, 1, 1, 1]
    assert r_comp[0].tolist() == [0, 0, 1, 1, 1]
    assert r_ids[1].tolist() == [3, 4, 5, 6, 10]
    assert r_attn[1].tolist() == [1, 1, 1, 1, 1]
    assert r_comp[1].tolist() == [0, 0, 0, 0, 1]


def test_gather_logprobs_and_entropy_exact_and_chunked_equivalence() -> None:
    torch.manual_seed(7)
    logits = torch.randn(3, 11, 29, requires_grad=True)
    targets = torch.randint(0, 29, (3, 11))

    lp_full, ent_full = gather_logprobs_and_entropy(logits, targets, chunk_size=None)
    lp_chunk, ent_chunk = gather_logprobs_and_entropy(logits, targets, chunk_size=7)

    # Exact manual reference
    log_p = F.log_softmax(logits.float(), dim=-1)
    ref_lp = log_p.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    ref_ent = -(log_p.exp() * log_p).sum(dim=-1)

    assert torch.allclose(lp_full, ref_lp, atol=1e-6)
    assert torch.allclose(ent_full, ref_ent, atol=1e-6)
    assert torch.allclose(lp_chunk, lp_full, atol=1e-6)
    assert torch.allclose(ent_chunk, ent_full, atol=1e-6)

    # Verify chunking preserves exact gradients
    grad_full = torch.autograd.grad((lp_full + 0.3 * ent_full).sum(), logits, retain_graph=True)[0]
    grad_chunk = torch.autograd.grad((lp_chunk + 0.3 * ent_chunk).sum(), logits)[0]
    assert torch.allclose(grad_chunk, grad_full, atol=1e-6)


def test_left_padded_batched_logprobs_match_unpadded_single_sequence() -> None:
    torch.manual_seed(123)
    model = TinyCausalLM(vocab_size=50, hidden_size=32, num_heads=4, num_layers=2)
    model.eval()

    prompts = [
        [5, 6],
        [7, 8, 9, 10, 11, 12],
        [13, 14, 15],
    ]
    completions = [
        [20, 21, 22, 23, 24],
        [25, 26],
        [27, 28, 29, 30],
    ]
    pad_id = 0

    batched_ids, batched_attn, batched_comp = build_prompt_completion_tensors(
        prompts,
        completions,
        pad_id,
        left_pad_prompts=True,
    )

    with torch.no_grad():
        batched_out = compute_completion_logprobs(
            model,
            batched_ids,
            batched_attn,
            batched_comp,
            chunk_size=5,
        )

    for idx, (p, c) in enumerate(zip(prompts, completions, strict=True)):
        single_ids, single_attn, single_comp = build_prompt_completion_tensors(
            [p],
            [c],
            pad_id,
            left_pad_prompts=False,
        )
        with torch.no_grad():
            single_out = compute_completion_logprobs(
                model,
                single_ids,
                single_attn,
                single_comp,
            )

        assert batched_out.valid_token_counts[idx].item() == len(c)
        assert single_out.valid_token_counts[0].item() == len(c)

        assert torch.allclose(
            batched_out.sum_logprobs[idx],
            single_out.sum_logprobs[0],
            atol=1e-5,
        )
        assert torch.allclose(
            batched_out.mean_logprobs[idx],
            single_out.mean_logprobs[0],
            atol=1e-5,
        )
        assert torch.allclose(
            batched_out.mean_entropy[idx],
            single_out.mean_entropy[0],
            atol=1e-5,
        )

        # Also compare every individual completion token logprob
        batched_valid_lps = batched_out.token_logprobs[idx][batched_out.completion_mask[idx]]
        single_valid_lps = single_out.token_logprobs[0][single_out.completion_mask[0]]
        assert batched_valid_lps.shape == (len(c),)
        assert torch.allclose(batched_valid_lps, single_valid_lps, atol=1e-5)


def test_completion_mask_zero_gradient_leakage_from_prompt_and_padding() -> None:
    torch.manual_seed(99)
    # Sequence layout: [PAD, PAD, p0, p1, p2, c0, c1, c2, PAD] (T=9)
    # Shift logits indices:
    #   0,1: left-pad -> masked out
    #   2,3: prompt tokens predicting p1, p2 -> MUST have 0 grad!
    #   4: last prompt token p2 predicting c0 -> MUST have non-zero grad!
    #   5,6: c0, c1 predicting c1, c2 -> MUST have non-zero grad!
    #   7: c2 predicting right-pad -> MUST have 0 grad!
    #   8: final position (not in shift_logits) -> MUST have 0 grad!
    input_ids, attn_mask, comp_mask = build_prompt_completion_tensors(
        [[1, 2, 3], [4, 5, 6, 7, 8]],
        [[10, 11, 12], [13, 14, 15, 16]],
        pad_token_id=0,
        left_pad_prompts=True,
    )
    batch_size, seq_len = input_ids.shape
    vocab_size = 24
    raw_logits = torch.randn(batch_size, seq_len, vocab_size, requires_grad=True)

    class _PassthroughLM(torch.nn.Module):
        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
        ) -> torch.Tensor:
            del input_ids, attention_mask, position_ids
            return raw_logits

    out = compute_completion_logprobs(_PassthroughLM(), input_ids, attn_mask, comp_mask)
    out.sum_logprobs.sum().backward()

    assert raw_logits.grad is not None
    grad_norms = raw_logits.grad.abs().sum(dim=-1)

    # Row 0: [PAD, PAD, 1, 2, 3, 10, 11, 12, PAD] -> T=9
    # Active predicting positions are 4, 5, 6 (predicting indices 5, 6, 7 = [10, 11, 12])
    for pos in (0, 1, 2, 3, 7, 8):
        assert grad_norms[0, pos].item() == 0.0, f"Unexpected gradient at row 0 pos {pos}"
    for pos in (4, 5, 6):
        assert grad_norms[0, pos].item() > 0.0, f"Missing gradient at row 0 pos {pos}"

    # Row 1: [4, 5, 6, 7, 8, 13, 14, 15, 16] -> T=9
    # Active predicting positions are 4, 5, 6, 7 (predicting indices 5, 6, 7, 8 = [13, 14, 15, 16])
    for pos in (0, 1, 2, 3, 8):
        assert grad_norms[1, pos].item() == 0.0, f"Unexpected gradient at row 1 pos {pos}"
    for pos in (4, 5, 6, 7):
        assert grad_norms[1, pos].item() > 0.0, f"Missing gradient at row 1 pos {pos}"
