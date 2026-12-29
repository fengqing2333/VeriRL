from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from verirl.adapters import (
    VeriRLTRLCallback,
    convert_generic_jsonl,
    convert_generic_records,
    convert_trl_jsonl,
    convert_trl_record,
)
from verirl.schema import load_rollouts


def test_trl_batched_and_flat_conversion_round_trip(tmp_path: Path) -> None:
    batched = {
        "global_step": 3,
        "prompts": ["pA", "pA", "pB", "pB"],
        "completions": ["ok call", "bad call", "clarify plz", "refuse"],
        "completion_token_ids": [[1, 2, 3], [1, 2], [1, 2, 3, 4], [1]],
        "rewards": {
            "task": [1.0, 0.0, 0.0, 0.0],
            "format": [0.1, 0.0, 0.2, 0.0],
        },
        "action_types": ["call", "call", "clarify", "refuse"],
        "error_tags": ["none", "bad_args", "over_clarification", "false_refusal"],
        "eval_success": [True, False, False, False],
    }
    records = convert_trl_record(batched, num_generations=2)
    assert len(records) == 4
    assert records[0].step == 3
    assert records[0].group_id == "g0"
    assert records[2].group_id == "g1"
    assert records[0].completion_tokens == 3
    assert records[2].aux_rewards == {"format": 0.2}
    assert records[2].total_reward == 0.2

    flat = {
        "step": 4,
        "prompt": "do X",
        "completion": "done X now",
        "rewards": {"correctness": 1.0, "style": 0.1},
    }
    flat_records = convert_trl_record(flat)
    assert len(flat_records) == 1
    assert flat_records[0].task_reward == 1.0
    assert flat_records[0].aux_rewards == {"style": 0.1}
    assert flat_records[0].completion_tokens == 3

    in_path = tmp_path / "trl_in.jsonl"
    out_path = tmp_path / "trl_out.jsonl"
    in_path.write_text(f"{json.dumps(batched)}\n{json.dumps(flat)}\n", encoding="utf-8")
    converted = convert_trl_jsonl(in_path, out_path, num_generations=2)
    assert len(converted) == 5
    reloaded = load_rollouts(out_path)
    assert reloaded == converted


def test_trl_callback_on_rollout_batch_and_on_log(tmp_path: Path) -> None:
    out_path = tmp_path / "cb_rollouts.jsonl"
    cb = VeriRLTRLCallback(out_path, num_generations=2)
    n1 = cb.on_rollout_batch(
        {
            "step": 0,
            "prompts": ["q1", "q1"],
            "completions": ["ans1", "ans2"],
            "rewards": {"task": [1.0, 0.0]},
        }
    )
    assert n1 == 2

    state = SimpleNamespace(global_step=1)
    cb.on_log(
        args=None,
        state=state,
        control=None,
        logs={
            "verirl_rollouts": {
                "prompts": ["q2", "q2"],
                "completions": ["ans3", "ans4"],
                "rewards": {"task": [0.0, 0.0], "format": [0.2, 0.0]},
            }
        },
    )
    loaded = load_rollouts(out_path)
    assert len(loaded) == 4
    assert [r.step for r in loaded] == [0, 0, 1, 1]


def test_generic_adapter_with_yaml_mapping(tmp_path: Path) -> None:
    mapping_path = tmp_path / "mapping.yaml"
    mapping_path.write_text(
        "\n".join(
            [
                "field_map:",
                "  step: iter",
                "  prompt_id: meta.qid",
                "  prompt: input.text",
                "  completion: output.text",
                "  completion_tokens: output.tokens",
                "  task_reward: scores.correct",
                "  eval_success: eval.ok",
                "  action_type: meta.action",
                "  error_tag: meta.error",
                "aux_reward_fields:",
                "  format: scores.fmt",
            ]
        ),
        encoding="utf-8",
    )
    raw = {
        "iter": 2,
        "meta": {"qid": "q99", "action": "call", "error": "none"},
        "input": {"text": "Book a room"},
        "output": {"text": "Booked", "tokens": 14},
        "scores": {"correct": 1.0, "fmt": 0.2},
        "eval": {"ok": True},
    }
    in_path = tmp_path / "raw.jsonl"
    out_path = tmp_path / "std.jsonl"
    in_path.write_text(f"{json.dumps(raw)}\n", encoding="utf-8")

    converted = convert_generic_jsonl(in_path, out_path, mapping=mapping_path)
    assert len(converted) == 1
    assert converted[0].step == 2
    assert converted[0].prompt_id == "q99"
    assert converted[0].group_id == "q99"
    assert converted[0].aux_rewards == {"format": 0.2}
    assert converted[0].total_reward == 1.2
    assert load_rollouts(out_path) == converted

    # Direct dict mapping with token estimation
    recs = convert_generic_records(
        [
            {
                "iter": 0,
                "qid": "p1",
                "q": "hello",
                "a": "one two three",
                "r": 1.0,
            }
        ],
        mapping={
            "field_map": {
                "step": "iter",
                "prompt_id": "qid",
                "prompt": "q",
                "completion": "a",
                "task_reward": "r",
            },
            "estimate_tokens": True,
        },
    )
    assert recs[0].completion_tokens == 3


def test_trl_multi_flat_same_step_and_validation_errors() -> None:
    import pytest

    from verirl.adapters import convert_trl_records
    from verirl.schema import RolloutValidationError

    recs = convert_trl_records(
        [
            {"step": 0, "prompt": "p1", "completion": "a1", "reward": 1.0},
            {"step": 0, "prompt": "p2", "completion": "a2", "reward": 0.0},
        ]
    )
    assert len({r.primary_key for r in recs}) == 2

    with pytest.raises(RolloutValidationError, match="prompt_ids"):
        convert_trl_record(
            {
                "step": 0,
                "prompts": ["p1", "p2"],
                "completions": ["a1", "a2"],
                "prompt_ids": ["only_one"],
                "rewards": [1.0, 0.0],
            }
        )

    with pytest.raises(RolloutValidationError, match="step"):
        convert_trl_record({"step": True, "prompt": "p", "completion": "a", "reward": 1.0})

    batch_none = convert_trl_record(
        {
            "step": 0,
            "prompts": ["p1"],
            "completions": ["a1"],
            "rewards": [1.0],
            "action_types": [None],
            "error_tags": [None],
        },
        default_action_type="call",
        default_error_tag="none",
    )
    assert batch_none[0].action_type == "call"
    assert batch_none[0].error_tag == "none"


def test_generic_adapter_handles_null_yaml_sections(tmp_path: Path) -> None:
    mapping_path = tmp_path / "sparse.yaml"
    mapping_path.write_text("field_map:\naux_reward_fields:\ndefaults:\n", encoding="utf-8")
    rec = convert_generic_records(
        [
            {
                "step": 0,
                "prompt_id": "p1",
                "prompt": "hi",
                "completion": "hello",
                "completion_tokens": 1,
                "task_reward": 1.0,
            }
        ],
        mapping=mapping_path,
    )
    assert len(rec) == 1


def test_trl_callback_on_log_sequence_no_duplicate_keys(tmp_path: Path) -> None:
    out_path = tmp_path / "seq_cb.jsonl"
    cb = VeriRLTRLCallback(out_path)
    state = SimpleNamespace(global_step=2)

    cb.on_log(
        args=None,
        state=state,
        control=None,
        logs={
            "rollouts": [
                {"prompt": "p1", "completion": "a1", "reward": 1.0},
                {"prompt": "p2", "completion": "a2", "reward": 0.0},
            ]
        },
    )
    cb.on_log(
        args=None,
        state=state,
        control=None,
        logs={
            "rollouts": [
                {"prompt": "p3", "completion": "a3", "reward": 1.0},
                {"prompt": "p4", "completion": "a4", "reward": 0.0},
            ]
        },
    )
    loaded = load_rollouts(out_path)
    assert len(loaded) == 4
    assert len({r.primary_key for r in loaded}) == 4
    assert all(r.step == 2 for r in loaded)


