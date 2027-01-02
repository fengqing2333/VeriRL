from __future__ import annotations

import json
import statistics
from pathlib import Path

import pytest

from verirl.adapters import convert_trl_native_with_report
from verirl.cli import main
from verirl.diagnostics import (
    AdvantageAuditConfig,
    audit_logged_advantages,
    compute_group_advantages,
)
from verirl.schema import RolloutRecord, load_rollouts


def _record(
    completion_id: str,
    total: float,
    logged: float | None,
    *,
    task: float = 0.0,
    style: float = 0.0,
    group_id: str = "g1",
    step: int = 1,
    truncated: bool = False,
    group_size: int = 4,
) -> RolloutRecord:
    return RolloutRecord(
        step=step,
        prompt_id="p1",
        group_id=group_id,
        completion_id=completion_id,
        prompt="synthetic prompt",
        completion="synthetic completion",
        completion_tokens=2,
        task_reward=task,
        aux_rewards={"style": style},
        total_reward=total,
        action_type="answer",
        error_tag="none",
        logged_advantage=logged,
        aux_weights={"style": 0.25},
        group_size=group_size,
        source_line=int(completion_id[-1]) + 1,
        truncated=truncated,
        metadata={"synthetic": True},
    )


def test_sample_standard_deviation_and_weighted_components_match_hand_calculation() -> None:
    tasks = [1.0, 0.0, 0.0, 0.0]
    styles = [0.0, 0.0, 1.0, 2.0]
    totals = [task + 0.25 * style for task, style in zip(tasks, styles, strict=True)]
    mean = sum(totals) / 4
    sample_std = statistics.stdev(totals)
    expected = [(value - mean) / (sample_std + 0.01) for value in totals]
    assert compute_group_advantages(totals, eps=0.01, ddof=1) == pytest.approx(expected)

    records = [
        _record(str(index), total, advantage, task=task, style=style)
        for index, (task, style, total, advantage) in enumerate(
            zip(tasks, styles, totals, expected, strict=True)
        )
    ]
    report = audit_logged_advantages(
        records,
        AdvantageAuditConfig(eps=0.01, std_ddof=1, tolerance=1e-12),
    )
    assert report.available is True
    assert report.passed is True
    assert report.compared_groups == 1
    assert report.max_abs_deviation == pytest.approx(0.0, abs=1e-14)
    group = report.groups[0]
    assert group.reward_std == pytest.approx(sample_std)
    assert [item.total_reward for item in group.items] == totals
    assert [item.task_reward for item in group.items] == tasks
    assert [item.aux_rewards["style"] for item in group.items] == styles
    assert [item.recomputed_advantage for item in group.items] == pytest.approx(expected)


def test_audit_detects_a_wrong_logged_advantage_and_does_not_fill_missing_values() -> None:
    records = [
        _record("c0", 1.0, 1.0, task=1.0),
        _record("c1", 0.0, 0.0),
        _record("c2", 0.0, -0.5),
        _record("c3", 0.0, 0.0),
    ]
    report = audit_logged_advantages(records)
    assert report.passed is False
    assert report.groups_outside_tolerance == 1
    assert report.max_abs_deviation is not None
    assert report.max_abs_deviation > 0.0
    assert report.groups[0].items[1].deviation == pytest.approx(
        report.groups[0].items[1].deviation
    )

    missing = list(records)
    missing[2] = _record("c2", 0.0, None)
    missing_report = audit_logged_advantages(missing)
    assert missing_report.passed is False
    assert missing_report.groups_missing_logged_advantage == 1
    assert missing_report.groups[0].items[2].logged_advantage is None
    assert missing_report.groups[0].items[2].deviation is None


def test_audit_withholds_claims_when_group_integrity_is_unavailable() -> None:
    records = [
        _record("c0", 1.0, 1.0, task=1.0, truncated=True),
        _record("c1", 0.0, 0.0),
        _record("c2", 0.0, 0.0),
        _record("c3", 0.0, 0.0),
    ]
    report = audit_logged_advantages(records)
    assert report.available is False
    assert report.passed is None
    assert report.groups == []
    assert any(issue.code == "TRUNCATED_RECORD" for issue in report.quality.issues)


def _native_rows() -> list[dict[str, object]]:
    advantages = [-1.0, 0.0, 1.0, 0.0]
    rows = []
    for index, advantage in enumerate(advantages):
        rows.append(
            {
                "step": 3,
                "prompt": "synthetic native prompt",
                "completion": str(index),
                "task_score": float(index == 2),
                "style_score": float(index),
                "advantage": advantage,
                "_native_source_file": "completions_00003.parquet",
                "_native_source_row": index,
            }
        )
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def test_native_trl_conversion_preserves_rewards_advantage_and_provenance(
    tmp_path: Path,
) -> None:
    source = tmp_path / "native.jsonl"
    _write_jsonl(source, _native_rows())
    result = convert_trl_native_with_report(
        source,
        tmp_path / "rollouts.jsonl",
        task_reward_key="task_score",
        num_generations=4,
        aux_reward_weights={"style_score": 0.25},
        trainer_version="0.29.1",
    )
    assert result.report.source_records == 4
    assert result.report.converted_records == 4
    assert result.report.task_reward_key_source == "explicit"
    assert {warning.code for warning in result.report.warnings} == {
        "NATIVE_GROUPING_FROM_ORDER",
        "NATIVE_TRUNCATION_NOT_RECORDED",
        "NATIVE_TOKEN_COUNT_ESTIMATED",
    }
    records = result.records
    assert [record.completion_id for record in records] == ["c0", "c1", "c2", "c3"]
    assert len({record.prompt_id for record in records}) == 1
    assert records[0].prompt_id.startswith("native_p_")
    assert records[0].group_id == "s00003_g0000"
    assert records[0].group_size == 4
    assert records[2].task_reward == 1.0
    assert records[2].aux_rewards == {"style_score": 2.0}
    assert records[2].aux_weights == {"style_score": 0.25}
    assert records[2].total_reward == 1.5
    assert records[2].logged_advantage == 1.0
    assert records[2].source_line == 3
    assert records[2].source_fields["task_reward"] == "task_score"
    assert records[2].source_fields["logged_advantage"] == "advantage"
    assert records[2].metadata["native_trainer"]["version"] == "0.29.1"
    assert records[2].metadata["native_source"] == {
        "file": "completions_00003.parquet",
        "row_index": 2,
    }
    assert records[2].metadata["truncation_recorded"] is False
    assert records[2].metadata["completion_tokens_source"] == "whitespace_estimate"
    loaded = load_rollouts(tmp_path / "rollouts.jsonl")
    assert loaded == records


def test_native_trl_conversion_rejects_ambiguous_or_incomplete_groups(
    tmp_path: Path,
) -> None:
    source = tmp_path / "native.jsonl"
    _write_jsonl(source, _native_rows())
    with pytest.raises(ValueError, match="Available reward columns"):
        convert_trl_native_with_report(
            source,
            task_reward_key="typo",
            num_generations=4,
        )
    with pytest.raises(ValueError, match="not divisible"):
        convert_trl_native_with_report(
            source,
            task_reward_key="task_score",
            num_generations=3,
        )
    with pytest.raises(ValueError, match="task weight other than 1.0"):
        convert_trl_native_with_report(
            source,
            task_reward_key="task_score",
            num_generations=4,
            aux_reward_weights={"task_score": 2.0},
        )

    mixed = _native_rows()
    mixed[1]["prompt"] = "different prompt"
    _write_jsonl(source, mixed)
    with pytest.raises(ValueError, match="rows mix multiple prompts"):
        convert_trl_native_with_report(
            source,
            task_reward_key="task_score",
            num_generations=4,
        )

    duplicated = _native_rows() + [
        {**row, "step": 3, "_native_source_row": 4 + index}
        for index, row in enumerate(_native_rows())
    ]
    _write_jsonl(source, duplicated)
    with pytest.raises(ValueError, match="prompt repeats across group chunks"):
        convert_trl_native_with_report(
            source,
            task_reward_key="task_score",
            num_generations=4,
        )

    sharded = _native_rows()
    sharded[0]["_native_source_file"] = "rank0.parquet"
    _write_jsonl(source, sharded)
    with pytest.raises(ValueError, match="spans native files"):
        convert_trl_native_with_report(
            source,
            task_reward_key="task_score",
            num_generations=4,
        )

    repeated_row = _native_rows()
    repeated_row.append(dict(repeated_row[0]))
    _write_jsonl(source, repeated_row)
    with pytest.raises(ValueError, match="duplicate native source row"):
        convert_trl_native_with_report(
            source,
            task_reward_key="task_score",
            num_generations=4,
        )

    out_of_order = _native_rows()
    out_of_order[0]["step"] = 4
    _write_jsonl(source, out_of_order)
    with pytest.raises(ValueError, match="non-decreasing step order"):
        convert_trl_native_with_report(
            source,
            task_reward_key="task_score",
            num_generations=4,
        )


def test_cli_converts_native_jsonl_and_audits_logged_advantages(tmp_path: Path) -> None:
    source = tmp_path / "native.jsonl"
    canonical = tmp_path / "rollouts.jsonl"
    conversion = tmp_path / "conversion.json"
    audit_json = tmp_path / "audit.json"
    audit_md = tmp_path / "audit.md"
    _write_jsonl(source, _native_rows())
    assert (
        main(
            [
                "convert",
                str(source),
                "--adapter",
                "trl-native",
                "--task-reward-key",
                "task_score",
                "--num-generations",
                "4",
                "--aux-reward-weight",
                "style_score=0.25",
                "--trainer-version",
                "0.29.1",
                "--out",
                str(canonical),
                "--conversion-report",
                str(conversion),
            ]
        )
        == 0
    )
    assert json.loads(conversion.read_text(encoding="utf-8"))["adapter"] == "trl-native"
    # The fixture's logged advantages are arbitrary; this checks the audit surface
    # and truthful failure, not agreement.
    assert (
        main(
            [
                "audit-advantages",
                str(canonical),
                "--eps",
                "1e-4",
                "--std-ddof",
                "1",
                "--out",
                str(audit_md),
                "--json",
                str(audit_json),
            ]
        )
        == 1
    )
    report = json.loads(audit_json.read_text(encoding="utf-8"))
    assert report["available"] is True
    assert report["passed"] is False
    assert report["groups"][0]["status"] == "outside_tolerance"
    assert "Recomputed" in audit_md.read_text(encoding="utf-8")


def test_schema_accepts_null_or_finite_logged_advantage_and_rejects_nan() -> None:
    base = _record("c0", 1.0, None, task=1.0).to_dict()
    assert RolloutRecord.from_dict(base).logged_advantage is None
    base["logged_advantage"] = 0.25
    assert RolloutRecord.from_dict(base).logged_advantage == 0.25
    base["logged_advantage"] = float("nan")
    with pytest.raises(Exception, match="finite"):
        RolloutRecord.from_dict(base)
