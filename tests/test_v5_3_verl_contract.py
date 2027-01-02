from __future__ import annotations

import json
from pathlib import Path

import pytest

from verirl.adapters.verl_rollout import convert_verl_rollout_jsonl_with_report
from verirl.schema import RolloutValidationError, load_rollouts
from verirl.visualization import WorkbenchExperiment, build_workbench_data


def _dump_row(
    *,
    step: int,
    sample: str,
    rollout: int,
    output_index: int,
    score: float,
    synthetic: bool = True,
) -> dict[str, object]:
    row: dict[str, object] = {
        "input": f"synthetic prompt {sample}",
        "output": f"synthetic output {sample}-{rollout}-{output_index}",
        "gts": [1],
        "score": score,
        "step": step,
        "uid": f"{sample}_{rollout}_{output_index}",
    }
    if synthetic:
        row["synthetic"] = True
    return row


def _dump(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n")
    return path


def test_v53_verl_rollout_contract_never_invents_trainer_advantage(tmp_path: Path) -> None:
    rows = [
        *[
            _dump_row(
                step=3,
                sample="sample1",
                rollout=0,
                output_index=index,
                score=float(index) / 4,
            )
            for index in range(4)
        ],
        *[
            _dump_row(
                step=3,
                sample="sample0",
                rollout=rollout,
                output_index=output_index,
                score=float(output_index) / 4,
            )
            for rollout in range(4)
            for output_index in range(1)
        ],
    ]
    source = _dump(tmp_path / "rollout_dump.jsonl", rows)
    output = tmp_path / "canonical.jsonl"
    result = convert_verl_rollout_jsonl_with_report(
        source,
        output,
        num_generations=4,
        trainer_version="0.10.0",
    )
    report = result.report
    assert report.adapter == "verl-rollout"
    assert report.source_records == report.converted_records == 8
    assert report.provenance["native_advantage_available"] is False
    assert report.provenance["batch_boundaries_verified"] is False
    assert report.provenance["real_framework_trajectory_verified"] is False
    codes = {warning.code for warning in report.warnings}
    assert {
        "VERL_NATIVE_ADVANTAGE_ABSENT",
        "VERL_GROUPING_PARSED_FROM_UID",
        "VERL_NO_INDEPENDENT_EVAL",
    } <= codes
    converted = load_rollouts(output)
    assert len(converted) == 8
    assert all(record.logged_advantage is None for record in converted)
    assert all(record.metadata["native_advantage_available"] is False for record in converted)
    assert converted[0].group_id == "sample0"
    assert converted[0].source_line == 5
    assert converted[0].metadata["synthetic"] is True
    assert converted[-1].group_id == "sample1"
    full = build_workbench_data(
        [WorkbenchExperiment(label="synthetic verl contract", records=converted)]
    )["experiments"][0]
    assert full["audit"]["verdict"] == "insufficient_evidence"
    assert full["audit"]["records_with_logged_advantage"] == 0
    assert full["audit"]["records_missing_logged_advantage"] == 8


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("missing-row", "expected num_generations=4"),
        ("duplicate-uid", "duplicate uid"),
        ("bad-score", "score must be one finite number"),
        ("bad-uid", "numeric suffix"),
    ],
)
def test_v53_verl_contract_rejects_incomplete_or_ambiguous_dumps(
    tmp_path: Path, mutation: str, message: str
) -> None:
    rows = [
        _dump_row(
            step=1,
            sample="sample0",
            rollout=0,
            output_index=index,
            score=0.0,
        )
        for index in range(4)
    ]
    if mutation == "missing-row":
        rows = rows[:3]
    elif mutation == "duplicate-uid":
        rows[1]["uid"] = rows[0]["uid"]
    elif mutation == "bad-score":
        rows[0]["score"] = True
    else:
        rows[0]["uid"] = "not-a-verl-uid"
    source = _dump(tmp_path / f"{mutation}.jsonl", rows)
    with pytest.raises((ValueError, RolloutValidationError), match=message):
        convert_verl_rollout_jsonl_with_report(
            source,
            tmp_path / f"{mutation}-out.jsonl",
            num_generations=4,
        )


def test_v53_verl_adapter_preserves_original_dump_when_output_aliases_input(
    tmp_path: Path,
) -> None:
    source = _dump(
        tmp_path / "dump.jsonl",
        [
            _dump_row(
                step=1,
                sample="sample0",
                rollout=0,
                output_index=index,
                score=0.0,
            )
            for index in range(4)
        ],
    )
    before = source.read_bytes()
    with pytest.raises(ValueError, match="protected input"):
        convert_verl_rollout_jsonl_with_report(
            source,
            source,
            num_generations=4,
        )
    assert source.read_bytes() == before
