from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from verirl.adapters import (
    convert_generic_records,
    convert_trl_record,
    convert_trl_records,
)
from verirl.diagnostics import analyze_rollouts
from verirl.diagnostics.report import render_markdown_report
from verirl.schema import RolloutRecord, RolloutValidationError, dump_rollouts, load_rollouts


def _raw_flat(index: int = 0, *, style: float = 0.0) -> dict[str, Any]:
    return {
        "step": 1,
        "prompt_id": "q1",
        "group_id": "g1",
        "completion_id": f"c{index}",
        "prompt": "2+3?",
        "completion": "5",
        "completion_tokens": 1,
        "rewards": {"answer_score": 1.0, "style": style},
        "metadata": {"synthetic": True},
    }


def _raw_batch() -> dict[str, Any]:
    return {
        "step": 1,
        "prompt_ids": ["q1", "q1"],
        "group_ids": ["g1", "g1"],
        "completion_ids": ["c0", "c1"],
        "prompts": ["2+3?", "2+3?"],
        "completions": ["5", "5"],
        "completion_tokens": [1, 1],
        "rewards": {"answer_score": [1.0, 1.0], "style": [0.0, 0.2]},
        "metadata": [{"synthetic": True}, {"synthetic": True}],
    }


def _direct(
    *,
    step: int = 0,
    group_id: str = "g0",
    completion_id: str = "c0",
    prompt_id: str = "q0",
    task_reward: float | None = 1.0,
    aux_rewards: dict[str, float] | None = None,
    eval_success: bool | None = True,
    completion_tokens: int = 10,
    **extra: Any,
) -> RolloutRecord:
    aux = {} if aux_rewards is None else aux_rewards
    total = 1.0 if task_reward is None else task_reward + sum(aux.values())
    return RolloutRecord(
        step=step,
        prompt_id=prompt_id,
        group_id=group_id,
        completion_id=completion_id,
        prompt="prompt " + prompt_id,
        completion="answer " + completion_id,
        completion_tokens=completion_tokens,
        task_reward=task_reward,
        aux_rewards=aux,
        total_reward=total,
        action_type="call",
        error_tag="none",
        eval_success=eval_success,
        metadata={"synthetic": True},
        **extra,
    )


def test_trl_unknown_task_key_is_rejected_and_explicit_key_is_honored() -> None:
    with pytest.raises(RolloutValidationError, match="task-reward-key"):
        convert_trl_record(_raw_flat())
    with pytest.raises(RolloutValidationError, match="Available reward keys"):
        convert_trl_record(_raw_flat(), task_reward_key="answer_scor")

    batch = convert_trl_record(_raw_batch(), task_reward_key="answer_score")
    assert [record.task_reward for record in batch] == [1.0, 1.0]
    assert batch[1].aux_rewards == {"style": 0.2}
    # Two correct answers with style 0.0/0.2 must not look like an all-wrong group.
    report = analyze_rollouts(batch)
    assert report.group_stats is not None
    assert report.group_stats.all_wrong_aux_var_groups == 0

    all_wrong = _raw_batch()
    all_wrong["rewards"] = {
        "answer_score": [0.0, 0.0],
        "style": [0.0, 0.2],
    }
    wrong_records = convert_trl_record(
        all_wrong, task_reward_key="answer_score", num_generations=2
    )
    wrong_report = analyze_rollouts(wrong_records)
    assert wrong_report.group_stats is not None
    assert wrong_report.group_stats.task_zero_var_groups == 1
    assert wrong_report.group_stats.all_wrong_aux_var_groups == 1


def test_known_alias_kept_but_scalar_reward_is_explicitly_total_only() -> None:
    legacy = convert_trl_record(
        {
            "step": 0,
            "prompt": "p",
            "completion": "a",
            "rewards": {"correctness": 1.0, "style": 0.2},
        }
    )
    assert legacy[0].task_reward == 1.0

    total_only = convert_trl_record(
        {"step": 0, "prompt": "p", "completion": "a", "reward": 0.7}
    )[0]
    assert total_only.task_reward is None
    assert total_only.aux_rewards == {}
    assert total_only.total_reward == 0.7
    assert total_only.source_fields["total_reward"] == "reward"


def test_detailed_trl_report_tracks_mapping_lines_and_group_size() -> None:
    from verirl.adapters import convert_trl_records_with_report

    result = convert_trl_records_with_report(
        [_raw_batch()], task_reward_key="answer_score", num_generations=2
    )
    assert result.report.task_reward_key == "answer_score"
    assert result.report.task_reward_key_source == "explicit"
    assert result.report.converted_records == 2
    assert result.report.skipped_records == 0
    assert result.records[0].source_line == 1
    assert result.records[0].group_size == 2
    assert result.records[0].source_fields["task_reward"] == "rewards.answer_score[]"


def test_generic_total_only_and_duplicate_rows_are_distinct() -> None:
    mapping = {
        "field_map": {
            "step": "iter",
            "prompt_id": "id",
            "group_id": "group",
            "completion_id": "candidate",
            "prompt": "question",
            "completion": "answer.text",
            "completion_tokens": "answer.tokens",
            "total_reward": "score.total",
        }
    }
    result = convert_generic_records(
        [
            {
                "iter": 3,
                "id": "q",
                "group": "g",
                "candidate": "c0",
                "question": "q?",
                "answer": {"text": "x", "tokens": 2},
                "score": {"total": 0.4},
            }
        ],
        mapping=mapping,
    )
    assert result[0].task_reward is None
    assert result[0].total_reward == 0.4

    bad = {
        "iter": 3,
        "id": "q",
        "group": "g",
        "candidate": "c0",
        "question": "q?",
        "answer": {"text": "x", "tokens": 2},
        "score": {"total": 0.4},
    }
    with pytest.raises(RolloutValidationError, match="Duplicate primary key"):
        convert_generic_records([bad, bad], mapping=mapping)


def test_batch_length_group_conflict_and_declared_size_are_validated() -> None:
    truncated_batch = _raw_batch()
    truncated_batch["completion_ids"].append("c2")
    truncated_batch["prompts"].append("2+3?")
    truncated_batch["completions"].append("5")
    truncated_batch["completion_tokens"].append(1)
    truncated_batch["rewards"] = {
        "answer_score": [1.0, 1.0, 1.0],
        "style": [0.0, 0.2, 0.0],
    }
    truncated_batch["metadata"].append({"synthetic": True})
    with pytest.raises(RolloutValidationError, match="num_generations"):
        convert_trl_record(truncated_batch, task_reward_key="answer_score", num_generations=2)

    conflicting = _raw_batch()
    conflicting["prompt_ids"] = ["q1", "q2"]
    conflicting["prompts"] = ["2+3?", "3+4?"]
    with pytest.raises(RolloutValidationError, match="conflict"):
        convert_trl_record(
            conflicting, task_reward_key="answer_score", num_generations=2
        )


def test_single_and_batch_paths_are_equivalent_with_explicit_group_ids() -> None:
    flat_records = convert_trl_records(
        [_raw_flat(0, style=0.0), _raw_flat(1, style=0.2)],
        task_reward_key="answer_score",
    )
    batch_records = convert_trl_record(
        _raw_batch(), task_reward_key="answer_score", num_generations=2
    )
    for left, right in zip(flat_records, batch_records, strict=True):
        assert left.primary_key == right.primary_key
        assert left.prompt_id == right.prompt_id
        assert left.prompt == right.prompt
        assert left.completion == right.completion
        assert left.completion_tokens == right.completion_tokens
        assert left.task_reward == right.task_reward
        assert left.aux_rewards == right.aux_rewards
        assert left.total_reward == right.total_reward


def test_only_total_reward_never_becomes_an_all_wrong_task_group() -> None:
    batch = _raw_batch()
    batch["rewards"] = [0.2, 0.0]
    records = convert_trl_record(batch, num_generations=2)
    report = analyze_rollouts(records)
    assert report.group_stats is None
    assert report.data_quality.group_metrics_available is False
    assert report.data_quality.task_metrics_available is False
    assert report.aux_advantage_ratio is None
    assert report.all_wrong_aux_abs_advantage is None
    assert report.mean_total_reward == pytest.approx(0.1)
    assert "TASK_REWARD_UNAVAILABLE" in {issue.code for issue in report.data_quality.issues}
    assert "all-wrong aux-var groups" not in render_markdown_report(report).lower()


def test_explicit_mapping_advantage_matches_hand_calculation() -> None:
    batch = _raw_batch()
    batch["rewards"] = {
        "answer_score": [0.0, 0.0],
        "style": [0.0, 0.2],
    }
    records = convert_trl_record(
        batch, task_reward_key="answer_score", num_generations=2
    )
    report = analyze_rollouts(records)
    # Hand calculation: rewards are 0.0 and 0.2; population mean=0.1, ddof=0 std=0.1.
    # (0.0-0.1)/(0.1+1e-8) = -0.9999999; (0.2-0.1)/(0.1+1e-8) = +0.9999999.
    expected_abs_sum = 2.0 * (0.1 / (0.1 + 1e-8))
    assert report.group_stats is not None
    assert report.total_abs_advantage == pytest.approx(expected_abs_sum, rel=1e-12)
    assert report.all_wrong_aux_abs_advantage == pytest.approx(expected_abs_sum, rel=1e-12)
    assert report.aux_advantage_ratio == pytest.approx(1.0, rel=1e-12)
    assert report.scaled_01x_aux_advantage_ratio == pytest.approx(1.0, rel=1e-12)


def test_no_independent_eval_produces_no_hacking_casebook() -> None:
    records = [
        _direct(
            completion_id="c0",
            task_reward=0.0,
            aux_rewards={"fmt": 0.2},
            eval_success=None,
            completion_tokens=10,
        ),
        _direct(
            completion_id="c1",
            task_reward=0.0,
            aux_rewards={"fmt": 0.0},
            eval_success=None,
            completion_tokens=100,
        ),
    ]
    report = analyze_rollouts(records)
    assert report.hacking_casebook == []
    assert report.data_quality.independent_eval_available is False
    assert report.reward_success_gap.has_eval_data is False
    assert "INDEPENDENT_EVAL_UNAVAILABLE" in {issue.code for issue in report.data_quality.issues}
    assert "No hacking claim" in render_markdown_report(report)


def test_missing_inferred_and_conflicting_group_ids_disable_group_metrics() -> None:
    missing = convert_trl_records(
        [
            {
                "step": 0,
                "prompt_id": "q",
                "completion_id": "c0",
                "prompt": "p",
                "completion": "a",
                "completion_tokens": 1,
                "rewards": {"task": 1.0},
            }
        ]
    )
    report = analyze_rollouts(missing)
    assert report.group_stats is None
    assert report.data_quality.group_metrics_available is False
    assert "GROUP_ID_INFERRED" in {issue.code for issue in report.data_quality.issues}

    mixed = [
        _direct(prompt_id="q1", completion_id="c0", eval_success=False),
        _direct(prompt_id="q2", completion_id="c1", eval_success=True),
    ]
    report2 = analyze_rollouts(mixed)
    assert report2.group_stats is None
    assert "MIXED_GROUP_PROMPTS" in {issue.code for issue in report2.data_quality.issues}
    assert "Group metrics are unavailable" in render_markdown_report(report2)


def test_incomplete_declared_group_truncation_and_nonfinite_are_explicit() -> None:
    incomplete = analyze_rollouts(
        [_direct(completion_id="c0", group_size=2, eval_success=True)]
    )
    assert incomplete.group_stats is None
    assert "INCOMPLETE_GROUP" in {issue.code for issue in incomplete.data_quality.issues}

    truncated = analyze_rollouts(
        [
            _direct(completion_id="c0", truncated=True, eval_success=True),
            _direct(completion_id="c1", truncated=False, eval_success=False),
        ]
    )
    assert truncated.group_stats is None
    assert "TRUNCATED_RECORD" in {issue.code for issue in truncated.data_quality.issues}

    with pytest.raises(RolloutValidationError, match="finite"):
        _direct(completion_id="bad", task_reward=float("nan"))


def test_stored_aux_weights_survive_dump_and_load(tmp_path: Path) -> None:
    record = RolloutRecord.from_dict(
        {
            "step": 0,
            "prompt_id": "p",
            "group_id": "g",
            "completion_id": "c",
            "prompt": "p",
            "completion": "a",
            "completion_tokens": 1,
            "task_reward": 1.0,
            "aux_rewards": {"fmt": 0.4},
            "total_reward": 1.2,
            "action_type": "call",
            "error_tag": "none",
        },
        aux_weights={"fmt": 0.5},
    )
    path = tmp_path / "weighted.jsonl"
    dump_rollouts([record], path)
    loaded = load_rollouts(path)
    assert loaded[0].aux_weights == {"fmt": 0.5}
    assert loaded[0].aux_reward_total == pytest.approx(0.2)
    assert loaded[0].to_dict() == record.to_dict()


def test_cli_convert_requires_mapping_and_writes_conversion_report(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from verirl.cli import main

    source = tmp_path / "raw.jsonl"
    source.write_text(
        "\n".join(
            [
                json.dumps(_raw_flat(0)),
                json.dumps(_raw_flat(1, style=0.2)),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "std.jsonl"
    report_path = tmp_path / "conversion.json"
    assert main(["convert", str(source), "--adapter", "trl", "--out", str(output)]) == 1
    error = capsys.readouterr().err
    assert "task-reward-key" in error
    assert "answer_score" in error
    assert main(
        [
            "convert",
            str(source),
            "--adapter",
            "trl",
            "--out",
            str(output),
            "--task-reward-key",
            "answer_score",
            "--conversion-report",
            str(report_path),
        ]
    ) == 0
    captured = capsys.readouterr()
    assert "Converted 2 records from 2 source rows" in captured.out
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["task_reward_key"] == "answer_score"
    assert payload["task_reward_key_source"] == "explicit"
    assert payload["field_paths"]["task_reward"] == "rewards.answer_score"
    assert load_rollouts(output)[0].task_reward == 1.0


def test_skip_invalid_counts_and_warns_without_hiding_skips(tmp_path: Path) -> None:
    from verirl.adapters import convert_generic_jsonl_with_report

    source = tmp_path / "raw.jsonl"
    mapping = {
        "field_map": {
            "step": "i",
            "prompt_id": "q",
            "prompt": "p",
            "completion": "a",
            "completion_tokens": "n",
            "task_reward": "score",
            "group_id": "g",
        }
    }
    valid = {
        "i": 0,
        "q": "q",
        "g": "g",
        "p": "p",
        "a": "a",
        "n": 1,
        "score": 1.0,
    }
    source.write_text(
        "\n".join([json.dumps(valid), "{broken", json.dumps({**valid, "score": "bad"})]) + "\n",
        encoding="utf-8",
    )
    result = convert_generic_jsonl_with_report(
        source, mapping=mapping, skip_invalid=True
    )
    assert len(result.records) == 1
    assert result.report.source_records == 3
    assert result.report.converted_records == 1
    assert result.report.skipped_records == 2
    skipped = [warning for warning in result.report.warnings if warning.code == "SKIPPED_RECORD"]
    assert [warning.line_number for warning in skipped] == [2, 3]
