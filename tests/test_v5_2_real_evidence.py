from __future__ import annotations

import json
from pathlib import Path

import pytest

from verirl.schema import load_rollouts
from verirl.visualization import WorkbenchExperiment, build_workbench_data

ROOT = Path(__file__).resolve().parents[1]
A_ROLLOUTS = ROOT / "runs" / "v5_1" / "train" / "A_converted" / "rollouts.jsonl"
A_CONVERSION = ROOT / "runs" / "v5_1" / "train" / "A_converted" / "conversion.json"
POLICY = ROOT / "runs" / "v4_5" / "policy" / "bfcl_simple_report.json"


def _load() -> tuple[list, dict, dict]:
    if not A_ROLLOUTS.is_file() or not A_CONVERSION.is_file() or not POLICY.is_file():
        pytest.skip("local real V5.1/V4.5 artifacts are not available")
    return (
        load_rollouts(A_ROLLOUTS),
        json.loads(A_CONVERSION.read_text(encoding="utf-8")),
        json.loads(POLICY.read_text(encoding="utf-8")),
    )


def test_real_a_m094_is_exact_four_wrong_with_two_positive_advantages() -> None:
    records, conversion, policy = _load()
    data = build_workbench_data(
        [
            WorkbenchExperiment(
                label="A · 100 groups",
                records=records,
                normalization="group",
                eps=1e-4,
                std_ddof=1,
                source_name=A_ROLLOUTS.name,
                conversion_provenance=conversion.get("provenance"),
            )
        ],
        include_samples=True,
        case_labels={"M094": "22:gen_b00021_g0001"},
        policy_report=policy,
        policy_source_name=POLICY.name,
    )
    experiment = data["experiments"][0]
    assert experiment["overview"]["total_records"] == 400
    assert experiment["groups_total"] == 100
    assert experiment["groups_displayed"] == 100
    assert experiment["overview"]["all_wrong_aux_var_groups"] == 3
    assert experiment["config"]["normalization"] == "group"
    assert experiment["audit"]["verdict"] == "consistent"
    # The historical V5.1.0 conversion report predates the explicit provenance
    # field. It is not modified; its rollout metadata still verifies schedule
    # but does not invent content completeness.
    assert experiment["integrity"]["provenance"] is None
    assert experiment["integrity"]["metadata_schedule_verified"] is True
    assert experiment["integrity"]["metadata_content_complete"] is None

    group = next(group for group in experiment["groups"] if "M094" in group["case_labels"])
    assert group["step"] == 22
    assert group["group_id"] == "gen_b00021_g0001"
    assert group["case_labels"] == ["M094"]
    assert group["task_success_count"] == 0
    assert group["all_wrong_aux_variance"] is True
    assert group["positive_advantage_without_success"] == 2
    assert group["candidates_total"] == 4
    assert group["candidates_displayed"] == 4
    assert [item["source_line"] for item in group["candidates"]] == [341, 342, 343, 344]
    assert [item["total_reward"] for item in group["candidates"]] == [0.0, 0.25, 0.25, 0.0]
    assert [item["logged_advantage"] > 0 for item in group["candidates"]] == [
        False,
        True,
        True,
        False,
    ]
    assert {item["action_type"] for item in group["candidates"]} == {"unknown"}
    assert {item["error_tag"] for item in group["candidates"]} == {"not_provided"}
    assert all(
        item["prompt"] is not None and item["completion"] is not None
        for item in group["candidates"]
    )

    policy_result = data["policy_comparison"]
    assert policy_result["available"] is True
    assert policy_result["overall"]["pairs"] == 750
    assert policy_result["overall"]["losses"] == 151
    assert policy_result["overall"]["gains"] == 17
    assert sum(sum(row) for row in policy_result["action_transition_matrix"]["matrix"]) == 750
    assert policy_result["action_transition_matrix"]["actions"] == [
        "call",
        "clarify",
        "malformed",
        "refuse",
    ]
    assert policy_result["loss_action_counts"] == {
        "clarify": 132,
        "malformed": 18,
        "refuse": 1,
    }
    assert "not an official BFCL leaderboard" in policy_result["scope_note"]
    assert policy_result["samples_displayed"] == 7
    serialized = json.dumps(data, ensure_ascii=False)
    host_prefix = "D:" + "\\" + "Projects"
    assert host_prefix not in serialized
    assert "source_path" not in serialized


def test_real_a_default_hides_prompt_and_response_text() -> None:
    records, conversion, _ = _load()
    data = build_workbench_data(
        [
            WorkbenchExperiment(
                "A",
                records,
                eps=1e-4,
                std_ddof=1,
                conversion_provenance=conversion.get("provenance"),
            )
        ]
    )
    assert data["privacy"]["include_samples"] is False
    for group in data["experiments"][0]["groups"]:
        assert all(
            row["prompt"] is None and row["completion"] is None for row in group["candidates"]
        )
    serialized = json.dumps(data, ensure_ascii=False)
    host_prefix = "D:" + "\\" + "Projects"
    assert host_prefix not in serialized
    assert records[0].prompt not in serialized
    assert records[0].completion not in serialized
