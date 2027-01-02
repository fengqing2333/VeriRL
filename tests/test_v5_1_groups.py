from __future__ import annotations

import json
import statistics
from pathlib import Path

import pytest

from verirl.adapters import convert_trl_native_with_report
from verirl.diagnostics import (
    AdvantageAuditConfig,
    analyze_rollouts,
    audit_logged_advantages,
)
from verirl.schema import load_rollouts


def _native_rows(
    *,
    steps: tuple[int, ...] = (1,),
    prompts: tuple[str, ...] = ("synthetic task A", "synthetic task B"),
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for step in steps:
        for group_index, prompt in enumerate(prompts):
            rewards = [0.0, 0.0, 0.0, 0.0]
            rewards[(group_index + 2) % 4] = 1.0
            styles = [float(candidate % 2) for candidate in range(4)]
            totals = [reward + 0.25 * style for reward, style in zip(rewards, styles, strict=True)]
            mean = sum(totals) / len(totals)
            std = statistics.stdev(totals)
            advantages = [(total - mean) / (std + 1e-4) for total in totals]
            for candidate in range(4):
                rows.append(
                    {
                        "step": step,
                        "prompt": prompt,
                        "completion": f"{group_index}:{candidate}",
                        "task_score": rewards[candidate],
                        "style_score": styles[candidate],
                        "advantage": advantages[candidate],
                        "_native_source_file": f"step_{step}.jsonl",
                        "_native_source_row": group_index * 4 + candidate,
                    }
                )
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _write_sidecar(path: Path, native_rows: list[dict[str, object]]) -> None:
    rows: list[dict[str, object]] = []
    batch = 0
    previous_step: object = None
    for index, native in enumerate(native_rows):
        if previous_step is not None and native["step"] != previous_step:
            batch += 1
            previous_step = native["step"]
        elif previous_step is None:
            previous_step = native["step"]
        group_index = (index % 8) // 4
        candidate = index % 4
        rows.append(
            {
                "schema_version": 1,
                "generation_batch_index": batch,
                "group_index": group_index,
                "candidate_index": candidate,
                "group_id": f"observed_b{batch:05d}_g{group_index:04d}",
                "prompt_id": f"dataset-row-{batch}-{group_index}",
                "prompt": native["prompt"],
                "completion": native["completion"],
                "rewards": {
                    "task_score": native["task_score"],
                    "style_score": native["style_score"],
                },
                "advantage": native["advantage"],
            }
        )
    _write_jsonl(path, rows)


def _provenance(**overrides: object) -> dict[str, object]:
    configuration: dict[str, object] = {
        "logging_steps": 1,
        "gradient_accumulation_steps": 1,
        "steps_per_generation": 1,
        "num_iterations": 1,
        "num_generations": 4,
    }
    configuration.update(overrides)
    return {
        "trainer": {"name": "trl", "version": "0.29.1"},
        "configuration": configuration,
        "runtime": {"world_size": 1},
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"logging_steps": 2},
        {"gradient_accumulation_steps": 2},
        {"steps_per_generation": 2},
        {"num_iterations": 2},
    ],
)
def test_provenance_rejects_schedules_that_native_logs_cannot_disambiguate(
    tmp_path: Path, overrides: dict[str, object]
) -> None:
    source = tmp_path / "native.jsonl"
    manifest = tmp_path / "provenance.json"
    _write_jsonl(source, _native_rows())
    manifest.write_text(json.dumps(_provenance(**overrides)), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported|generation batch|schedule"):
        convert_trl_native_with_report(
            source,
            task_reward_key="task_score",
            num_generations=4,
            provenance_path=manifest,
        )


def test_provenance_accepts_verified_single_batch_and_detects_version_or_num_generations(
    tmp_path: Path,
) -> None:
    source = tmp_path / "native.jsonl"
    manifest = tmp_path / "provenance.json"
    _write_jsonl(source, _native_rows())
    manifest.write_text(json.dumps(_provenance()), encoding="utf-8")
    result = convert_trl_native_with_report(
        source,
        task_reward_key="task_score",
        num_generations=4,
        provenance_path=manifest,
    )
    assert len(result.records) == 8
    grouping = result.records[0].metadata["native_grouping"]
    assert grouping["schedule_verified"] is True
    assert grouping["content_complete"] is None
    assert grouping["provenance_verified"] is False
    assert any(
        warning.code == "NATIVE_CONTENT_INTEGRITY_UNDECLARED"
        for warning in result.report.warnings
    )

    manifest.write_text(json.dumps(_provenance(num_generations=8)), encoding="utf-8")
    with pytest.raises(ValueError, match="num_generations"):
        convert_trl_native_with_report(
            source,
            task_reward_key="task_score",
            num_generations=4,
            provenance_path=manifest,
        )
    payload = _provenance()
    payload["trainer"] = {"name": "trl", "version": "0.30.0"}
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=r"0\.29\.1"):
        convert_trl_native_with_report(
            source,
            task_reward_key="task_score",
            num_generations=4,
            provenance_path=manifest,
        )


def test_sidecar_supplies_observed_group_ids_and_disambiguates_repeated_prompts(
    tmp_path: Path,
) -> None:
    source = tmp_path / "native.jsonl"
    sidecar = tmp_path / "groups.jsonl"
    rows = _native_rows(prompts=("same rendered prompt", "same rendered prompt"))
    _write_jsonl(source, rows)
    with pytest.raises(ValueError, match="prompt repeats"):
        convert_trl_native_with_report(
            source,
            task_reward_key="task_score",
            num_generations=4,
        )

    _write_sidecar(sidecar, rows)
    manifest = tmp_path / "provenance.json"
    manifest.write_text(json.dumps(_provenance()), encoding="utf-8")
    result = convert_trl_native_with_report(
        source,
        tmp_path / "rollouts.jsonl",
        task_reward_key="task_score",
        num_generations=4,
        aux_reward_weights={"style_score": 0.25},
        sidecar_path=sidecar,
        provenance_path=manifest,
    )
    assert {record.group_id for record in result.records} == {
        "observed_b00000_g0000",
        "observed_b00000_g0001",
    }
    assert {record.prompt_id for record in result.records} == {
        "dataset-row-0-0",
        "dataset-row-0-1",
    }
    assert all(
        record.metadata["native_grouping"]["basis"] == "observed_generation_batch_sidecar"
        for record in result.records
    )
    warnings = {warning.code for warning in result.report.warnings}
    assert "NATIVE_GROUPING_FROM_SIDECAR" in warnings
    assert {warning.code for warning in result.report.warnings} == {
        "NATIVE_CONTENT_INTEGRITY_UNDECLARED",
        "NATIVE_GROUPING_FROM_ORDER",
        "NATIVE_GROUPING_FROM_SIDECAR",
        "NATIVE_TRUNCATION_NOT_RECORDED",
        "NATIVE_TOKEN_COUNT_ESTIMATED",
    }
    records = load_rollouts(tmp_path / "rollouts.jsonl")
    report = audit_logged_advantages(
        records, AdvantageAuditConfig(eps=1e-4, std_ddof=1, tolerance=1e-5)
    )
    assert report.passed is True
    assert report.compared_groups == 2
    diagnostic = analyze_rollouts(records)
    codes = {issue.code for issue in diagnostic.data_quality.issues}
    assert "GROUPING_FROM_OBSERVED_SIDECAR" in codes
    assert "NATIVE_SCHEDULE_UNVERIFIED" not in codes

    unverified = convert_trl_native_with_report(
        source,
        task_reward_key="task_score",
        num_generations=4,
        sidecar_path=sidecar,
    )
    unverified_codes = {
        issue.code
        for issue in analyze_rollouts(unverified.records).data_quality.issues
    }
    assert "NATIVE_SCHEDULE_UNVERIFIED" in unverified_codes


def test_sidecar_rejects_incomplete_ambiguous_or_mismatched_rows(tmp_path: Path) -> None:
    source = tmp_path / "native.jsonl"
    sidecar = tmp_path / "groups.jsonl"
    rows = _native_rows(prompts=("same rendered prompt", "same rendered prompt"))
    _write_jsonl(source, rows)
    _write_sidecar(sidecar, rows)
    sidecar_rows = [
        json.loads(line) for line in sidecar.read_text(encoding="utf-8").splitlines() if line
    ]

    _write_jsonl(sidecar, sidecar_rows[:-1])
    with pytest.raises(ValueError, match="sidecar.*count|count.*sidecar|records"):
        convert_trl_native_with_report(
            source, task_reward_key="task_score", num_generations=4, sidecar_path=sidecar
        )

    duplicate = [dict(row) for row in sidecar_rows]
    duplicate[1]["candidate_index"] = 0
    _write_jsonl(sidecar, duplicate)
    with pytest.raises(ValueError, match="candidate"):
        convert_trl_native_with_report(
            source, task_reward_key="task_score", num_generations=4, sidecar_path=sidecar
        )

    mismatched = [dict(row) for row in sidecar_rows]
    mismatched[0]["completion"] = "different completion"
    _write_jsonl(sidecar, mismatched)
    with pytest.raises(ValueError, match="mismatch"):
        convert_trl_native_with_report(
            source, task_reward_key="task_score", num_generations=4, sidecar_path=sidecar
        )


def test_reordering_shuffling_and_identical_outputs_remain_valid_without_sidecar(
    tmp_path: Path,
) -> None:
    source = tmp_path / "native.jsonl"
    rows = _native_rows()
    reordered = rows[4:] + rows[:4]
    _write_jsonl(source, reordered)
    result = convert_trl_native_with_report(
        source,
        task_reward_key="task_score",
        num_generations=4,
        aux_reward_weights={"style_score": 0.25},
    )
    assert len(result.records) == 8
    report = audit_logged_advantages(
        result.records, AdvantageAuditConfig(eps=1e-4, std_ddof=1, tolerance=1e-5)
    )
    assert report.passed is True

    shuffled = list(rows)
    shuffled[0:4] = [rows[2], rows[0], rows[3], rows[1]]
    _write_jsonl(source, shuffled)
    result = convert_trl_native_with_report(
        source,
        task_reward_key="task_score",
        num_generations=4,
        aux_reward_weights={"style_score": 0.25},
    )
    report = audit_logged_advantages(
        result.records, AdvantageAuditConfig(eps=1e-4, std_ddof=1, tolerance=1e-5)
    )
    assert report.passed is True

    identical = list(rows)
    for row in identical[:4]:
        row["completion"] = "same output"
    _write_jsonl(source, identical)
    result = convert_trl_native_with_report(source, task_reward_key="task_score", num_generations=4)
    assert len({record.completion for record in result.records[:4]}) == 1
    assert len({record.primary_key for record in result.records}) == 8


@pytest.mark.parametrize("kind", ["interleaved", "missing", "cross_step"])
def test_ambiguous_mixed_incomplete_or_cross_step_groups_are_rejected(
    tmp_path: Path, kind: str
) -> None:
    rows = _native_rows()
    if kind == "interleaved":
        rows[1], rows[4] = rows[4], rows[1]
    elif kind == "missing":
        rows.pop()
    else:
        for row in rows[2:]:
            row["step"] = 2
    source = tmp_path / "native.jsonl"
    _write_jsonl(source, rows)
    with pytest.raises(ValueError, match="mix|not divisible|incomplete"):
        convert_trl_native_with_report(source, task_reward_key="task_score", num_generations=4)


def test_repeated_prompt_across_logged_steps_is_allowed_with_distinct_step_keys(
    tmp_path: Path,
) -> None:
    source = tmp_path / "native.jsonl"
    rows = _native_rows(steps=(1, 2), prompts=("repeated task",))
    _write_jsonl(source, rows)
    result = convert_trl_native_with_report(source, task_reward_key="task_score", num_generations=4)
    assert len({record.group_id for record in result.records}) == 2
    assert len({record.prompt_id for record in result.records}) == 1
    assert all(record.group_size == 4 for record in result.records)
