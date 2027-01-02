from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from _tiny_lm import TinyCausalLM  # noqa: E402
from verirl.rollout.sampling_audit import verify_generation_logprob_alignment  # noqa: E402


def _make_eos_biased_tiny_lm(seed: int = 123, eos_token_id: int = 2) -> TinyCausalLM:
    """Create a no-dropout FP32 TinyCausalLM that produces both EOS-stopped and truncated seqs."""
    torch.manual_seed(seed)
    model = TinyCausalLM(vocab_size=32, hidden_size=32, num_heads=4, num_layers=2, max_seq_len=128)
    # Give EOS token a moderate positive logit bias so some completions hit EOS while others
    # reach max_new_tokens, exercising both termination paths in a single batch.
    with torch.no_grad():
        model.lm_head.weight[eos_token_id].add_(0.25)
    model.eval()
    return model


@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_fp32_sampling_alignment_exact_match_across_batch_sizes_and_left_padding(
    batch_size: int,
) -> None:
    model = _make_eos_biased_tiny_lm(seed=42, eos_token_id=2)
    # Deliberately variable prompt lengths to exercise left-padding alignment
    prompts = [
        [1, 5, 6],
        [1, 7, 8, 9, 10, 11, 12],
        [1, 13, 14, 15, 16],
        [1, 17, 18, 19, 20, 21, 22, 23, 24],
    ]
    report = verify_generation_logprob_alignment(
        model,
        prompts,
        max_new_tokens=12,
        do_sample=True,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        pad_token_id=0,
        eos_token_id=2,
        batch_size=batch_size,
        bf16=False,
        seed=7,
    )
    assert report.num_sequences == 4
    assert report.num_tokens > 0
    assert report.max_abs_err <= 1e-5, f"FP32 max_abs_err={report.max_abs_err} exceeded 1e-5"
    assert report.p99_abs_err <= 1e-5
    assert report.effective_generation_config["effective"]["temperature"] == 1.0
    assert report.effective_generation_config["effective"]["top_p"] == 1.0
    assert report.effective_generation_config["effective"]["top_k"] == 0
    assert report.effective_generation_config["effective"]["repetition_penalty"] == 1.0


def test_fp32_sampling_alignment_covers_eos_and_truncation() -> None:
    torch.manual_seed(9)
    model = TinyCausalLM(vocab_size=16, hidden_size=24, num_heads=4, num_layers=1, max_seq_len=64)
    # Strongly boost EOS only when certain tokens appear, or simply sample enough prompts
    # with vocab_size=16 and max_new_tokens=10 so both EOS and truncation occur.
    prompts = [[1, 4 + (i % 10), 5 + (i % 8), 6] for i in range(12)]
    report = verify_generation_logprob_alignment(
        model,
        prompts,
        max_new_tokens=10,
        do_sample=True,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        pad_token_id=0,
        eos_token_id=2,
        batch_size=4,
        bf16=False,
        seed=11,
    )
    assert report.eos_stopped_count > 0
    assert report.truncated_count > 0
    assert report.max_abs_err <= 1e-5


def test_sampling_alignment_counterexamples_temp_top_p_and_rep_penalty_diverge() -> None:
    model = _make_eos_biased_tiny_lm(seed=99, eos_token_id=2)
    prompts = [
        [1, 5, 6, 7, 8],
        [1, 9, 10, 11, 12, 13, 14],
        [1, 15, 16, 17],
        [1, 18, 19, 20, 21, 22],
    ]

    rep_temp = verify_generation_logprob_alignment(
        model,
        prompts,
        max_new_tokens=10,
        do_sample=True,
        temperature=0.8,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        pad_token_id=0,
        eos_token_id=2,
        seed=19,
    )
    assert rep_temp.max_abs_err > 1e-2

    rep_top_p = verify_generation_logprob_alignment(
        model,
        prompts,
        max_new_tokens=10,
        do_sample=True,
        temperature=1.0,
        top_p=0.5,
        top_k=0,
        repetition_penalty=1.0,
        pad_token_id=0,
        eos_token_id=2,
        seed=19,
    )
    assert rep_top_p.max_abs_err > 1e-2

    rep_pen = verify_generation_logprob_alignment(
        model,
        prompts,
        max_new_tokens=10,
        do_sample=True,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.3,
        pad_token_id=0,
        eos_token_id=2,
        seed=19,
    )
    assert rep_pen.max_abs_err > 1e-3
