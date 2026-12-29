from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from verirl.schema import (
    REQUIRED_FIELDS,
    RolloutRecord,
    RolloutValidationError,
    dump_rollouts,
    group_by_step,
    group_by_step_and_group,
    load_rollouts,
)


def _valid_dict(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "step": 0,
        "prompt_id": "p1",
        "group_id": "g1",
        "completion_id": "c0",
        "prompt": "Check status of order 123.",
        "completion": "<tool_call>{}</tool_call>",
        "completion_tokens": 12,
        "task_reward": 1.0,
        "aux_rewards": {"format": 0.1},
        "total_reward": 1.1,
        "action_type": "call",
        "error_tag": "none",
        "eval_success": True,
        "logprob_mean": -0.35,
        "entropy_mean": 0.42,
        "kl_mean": 0.02,
        "metadata": {"source": "unit_test"},
    }
    data.update(overrides)
    return data


def test_valid_record_round_trip_and_immutability(tmp_path: Path) -> None:
    rec = RolloutRecord.from_dict(_valid_dict())
    assert rec.primary_key == (0, "g1", "c0")
    assert math.isclose(rec.aux_reward_total, 0.1)

    with pytest.raises(AttributeError):
        rec.step = 99  # type: ignore[misc]

    out = tmp_path / "nested" / "rollouts.jsonl"
    dump_rollouts([rec], out)
    loaded = load_rollouts(out)
    assert loaded == [rec]
    assert loaded[0].to_dict() == rec.to_dict()


def test_grouping_helpers() -> None:
    r1 = RolloutRecord.from_dict(_valid_dict(step=2, group_id="g2", completion_id="c0"))
    r2 = RolloutRecord.from_dict(_valid_dict(step=0, group_id="g1", completion_id="c0"))
    r3 = RolloutRecord.from_dict(_valid_dict(step=0, group_id="g1", completion_id="c1"))

    by_step = group_by_step([r1, r2, r3])
    assert list(by_step.keys()) == [0, 2]
    assert len(by_step[0]) == 2
    assert len(by_step[2]) == 1

    by_group = group_by_step_and_group([r1, r2, r3])
    assert list(by_group.keys()) == [(0, "g1"), (2, "g2")]


@pytest.mark.parametrize("missing_field", REQUIRED_FIELDS)
def test_missing_required_field_rejected_with_line_number(missing_field: str) -> None:
    data = _valid_dict()
    del data[missing_field]
    with pytest.raises(RolloutValidationError) as exc_info:
        RolloutRecord.from_dict(data, line_number=7)
    assert exc_info.value.line_number == 7
    assert "Line 7:" in str(exc_info.value)
    assert missing_field in str(exc_info.value)


@pytest.mark.parametrize(
    "overrides",
    [
        {"step": -1},
        {"step": True},
        {"step": "0"},
        {"completion_tokens": -5},
        {"completion_tokens": False},
        {"completion_tokens": 3.5},
        {"prompt_id": "   "},
        {"group_id": ""},
        {"completion_id": 123},
        {"action_type": ""},
        {"error_tag": None},
        {"task_reward": True},
        {"total_reward": False},
        {"eval_success": 1},
        {"logprob_mean": "bad"},
        {"aux_rewards": [0.1]},
        {"aux_rewards": {"": 0.1}},
        {"aux_rewards": {"fmt": True}},
        {"metadata": ["not", "a", "dict"]},
    ],
)
def test_invalid_types_and_bounds_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(RolloutValidationError):
        RolloutRecord.from_dict(_valid_dict(**overrides))


@pytest.mark.parametrize(
    "bad_value",
    [float("nan"), float("inf"), float("-inf")],
)
@pytest.mark.parametrize(
    "field_name",
    ["task_reward", "total_reward", "logprob_mean", "entropy_mean", "kl_mean"],
)
def test_non_finite_values_rejected(field_name: str, bad_value: float) -> None:
    with pytest.raises(RolloutValidationError, match="finite"):
        RolloutRecord.from_dict(_valid_dict(**{field_name: bad_value}))


def test_total_reward_consistency_and_custom_weights() -> None:
    with pytest.raises(RolloutValidationError, match="Inconsistent 'total_reward'"):
        RolloutRecord.from_dict(
            _valid_dict(task_reward=1.0, aux_rewards={"format": 0.2}, total_reward=1.0)
        )

    # Within default tolerance (1e-5)
    rec_tol = RolloutRecord.from_dict(
        _valid_dict(task_reward=1.0, aux_rewards={"format": 0.1}, total_reward=1.1 + 1e-7)
    )
    assert math.isclose(rec_tol.total_reward, 1.1, abs_tol=1e-6)

    # Custom aux weights
    rec_weighted = RolloutRecord.from_dict(
        _valid_dict(task_reward=1.0, aux_rewards={"format": 1.0}, total_reward=1.2),
        aux_weights={"format": 0.2},
    )
    assert math.isclose(rec_weighted.total_reward, 1.2)

    # Explicit opt-out
    rec_relaxed = RolloutRecord.from_dict(
        _valid_dict(task_reward=1.0, aux_rewards={"format": 0.5}, total_reward=9.9),
        strict_total_reward=False,
    )
    assert rec_relaxed.total_reward == 9.9


def test_load_rollouts_rejects_duplicates_malformed_json_and_non_objects(tmp_path: Path) -> None:
    dup_path = tmp_path / "dup.jsonl"
    rec_a = _valid_dict(step=1, group_id="g0", completion_id="c0")
    rec_b = _valid_dict(step=1, group_id="g0", completion_id="c0", prompt="other")
    dup_path.write_text(f"{json.dumps(rec_a)}\n\n{json.dumps(rec_b)}\n", encoding="utf-8")
    with pytest.raises(RolloutValidationError) as exc_dup:
        load_rollouts(dup_path)
    assert exc_dup.value.line_number == 3
    assert "Duplicate primary key" in str(exc_dup.value)

    bad_json_path = tmp_path / "bad.jsonl"
    bad_json_path.write_text("{not valid json}\n", encoding="utf-8")
    with pytest.raises(RolloutValidationError) as exc_json:
        load_rollouts(bad_json_path)
    assert exc_json.value.line_number == 1
    assert "Invalid JSON" in str(exc_json.value)

    list_json_path = tmp_path / "list.jsonl"
    list_json_path.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(RolloutValidationError) as exc_list:
        load_rollouts(list_json_path)
    assert exc_list.value.line_number == 1
    assert "JSON object" in str(exc_list.value)

    dup_rec = RolloutRecord.from_dict(rec_a)
    with pytest.raises(RolloutValidationError, match="Duplicate primary key"):
        dump_rollouts([dup_rec, dup_rec], tmp_path / "dup_out.jsonl", check_unique=True)

