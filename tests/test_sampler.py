from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from _tiny_lm import TinyCausalLM  # noqa: E402
from verirl.algorithms.reference import FrozenModelReferenceManager  # noqa: E402
from verirl.data.tool_use_gen import format_tool_use_prompt, generate_tool_use_dataset  # noqa: E402
from verirl.diagnostics import analyze_rollouts  # noqa: E402
from verirl.rollout import (  # noqa: E402
    RolloutSamplerConfig,
    append_rollouts,
    sample_group_rollouts,
)
from verirl.schema import RolloutValidationError, load_rollouts  # noqa: E402
from verirl.verifiers.tool_use import ToolUseHeldoutEvaluator, ToolUseVerifier  # noqa: E402


class _TinyByteTok:
    def __init__(self) -> None:
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.padding_side = "left"

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        raw = [min(b + 4, 259) for b in text.encode("utf-8")]
        return [self.bos_token_id, *raw] if add_special_tokens else raw

    def __call__(self, text: str, *, add_special_tokens: bool = True) -> dict[str, list[int]]:
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        buf = bytearray()
        for tid in token_ids:
            t = int(tid)
            if skip_special_tokens and t < 4:
                continue
            if 4 <= t < 260:
                buf.append(t - 4)
        return buf.decode("utf-8", errors="replace")


def test_sample_group_rollouts_writes_valid_v01_jsonl_and_diagnoses(tmp_path: Path) -> None:
    torch.manual_seed(0)
    examples = generate_tool_use_dataset(
        split="train",
        num_groups=2,
        seed=7,
        include_counterfactuals=False,
        verify=True,
    )[:3]  # call, clarify, refuse sharing one group_id -> tests rollout group_id disambiguation!

    tok = _TinyByteTok()
    model = TinyCausalLM(vocab_size=260, hidden_size=32, num_heads=4, num_layers=1, max_seq_len=512)
    model.train()
    ref_mgr = FrozenModelReferenceManager.from_sft_model(model)

    verifier = ToolUseVerifier(recipe="R2")
    evaluator = ToolUseHeldoutEvaluator()
    out_file = tmp_path / "rollouts.jsonl"

    cfg = RolloutSamplerConfig(
        num_generations=3,
        generation_batch_size=4,  # exercises multi-chunk left-padded batching (9 seqs -> 3 chunks)
        max_new_tokens=10,
        max_prompt_tokens=64,
        temperature=1.0,
        top_p=0.95,
        do_sample=True,
        compute_logprobs=True,
        output_path=str(out_file),
        append_output=True,
    )

    batch0 = sample_group_rollouts(
        model,
        examples,
        verifier,
        cfg,
        tokenizer=tok,
        step=0,
        evaluator=evaluator,
        ref_policy=ref_mgr,
        prompt_formatter=format_tool_use_prompt,
    )
    # Training mode restored after generation phase
    assert model.training is True
    assert batch0.num_groups == 3
    assert batch0.num_completions == 9
    assert out_file.exists()

    for rec in batch0.records:
        assert rec.step == 0
        assert rec.completion_tokens > 0
        assert rec.eval_success is not None
        assert rec.logprob_mean is not None
        assert rec.entropy_mean is not None
        assert rec.kl_mean is not None
        # Initial policy == reference -> KL ~ 0
        assert abs(rec.kl_mean) < 1e-5

    # Append step 1 to same JSONL
    batch1 = sample_group_rollouts(
        model,
        examples,
        verifier,
        cfg,
        tokenizer=tok,
        step=1,
        evaluator=evaluator,
        ref_policy=ref_mgr,
        prompt_formatter=format_tool_use_prompt,
    )
    assert batch1.num_completions == 9

    loaded = load_rollouts(out_file)
    assert len(loaded) == 18

    report = analyze_rollouts(loaded)
    assert report.total_records == 18
    assert report.num_steps == 2
    assert report.group_stats.total_groups == 6

    # Duplicate append must be rejected by strict schema check
    with pytest.raises(RolloutValidationError, match="Duplicate primary key"):
        append_rollouts(batch1.records, out_file, check_unique=True)
