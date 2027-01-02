from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from verirl.policy_compare import (
    PolicyCompareConfig,
    PolicyRecord,
    compare_policy_files,
    compare_policy_records,
)


def _record(
    item_id: str,
    correct: bool,
    *,
    seed: str = "s1",
    candidate_id: str | None = None,
    action: str | None = None,
    error: str | None = None,
    explanation: str | None = None,
    dataset: str = "math_qa",
    scenario_id: str | None = None,
    group: str = "algebra",
    task_version: str | None = "math-v1",
    reference_id: str | None = None,
    source_line: int = 1,
    attributes: dict[str, Any] | None = None,
) -> PolicyRecord:
    return PolicyRecord(
        dataset=dataset,
        seed=seed,
        item_id=item_id,
        correct=correct,
        action=action or ("solve" if correct else "skip"),
        error=error,
        explanation=explanation,
        scenario_id=scenario_id or item_id,
        group=group,
        candidate_id=candidate_id,
        task_version=task_version,
        reference_id=reference_id or f"ref-{item_id}",
        source_line=source_line,
        source_path=f"{dataset}.jsonl",
        attributes=attributes or {},
    )


def _base_pair() -> tuple[list[PolicyRecord], list[PolicyRecord]]:
    baseline_correct = set(range(7))
    candidate_correct = {0, 1, 2, 3, 7}
    baseline = [
        _record(
            f"q{i}",
            i in baseline_correct,
            group="algebra" if i % 2 == 0 else "geometry",
            source_line=i + 1,
        )
        for i in range(10)
    ]
    candidate = [
        _record(
            f"q{i}",
            i in candidate_correct,
            group="algebra" if i % 2 == 0 else "geometry",
            action=None if i in candidate_correct else ("refuse" if i % 2 else "guess"),
            error=None if i in candidate_correct else "wrong_answer",
            explanation=None if i in candidate_correct else "reason_not_recorded",
            source_line=i + 1,
        )
        for i in range(10)
    ]
    return baseline, candidate


def test_paired_transitions_swap_and_order_invariance_across_non_tool_dataset() -> None:
    baseline, candidate = _base_pair()
    report = compare_policy_records(baseline, candidate, baseline_name="A", candidate_name="B")
    data = report.to_dict()
    overall = data["overall"]
    assert overall["pairs"] == 10
    assert overall["baseline_correct"] == 7
    assert overall["candidate_correct"] == 5
    assert overall["delta_pp"] == pytest.approx(-20.0)
    assert overall["losses"] == 3
    assert overall["gains"] == 1
    assert overall["both_correct"] == 4
    assert overall["both_wrong"] == 2
    assert data["pairing"]["aligns_by_file_order"] is False
    assert "solve" in data["action_transition_matrix"]["actions"]
    assert data["representative_samples"]
    for sample in data["representative_samples"]:
        assert "prompt" not in sample["baseline"]
        assert "completion" not in sample["candidate"]
        assert "source_line" in sample["baseline"]
    assert {
        "observed",
        "possible_causes",
        "unverified_hypotheses",
    } == set(data["interpretation"])
    groups = {row["group"]: row for row in data["group_breakdown"]}
    assert groups["algebra"]["pairs"] == 5
    assert groups["algebra"]["baseline_correct"] == 4
    assert groups["algebra"]["candidate_correct"] == 2
    assert groups["algebra"]["delta_pp"] == pytest.approx(-40.0)
    assert groups["geometry"]["baseline_correct"] == 3
    assert groups["geometry"]["candidate_correct"] == 3
    assert "Simulation" not in data["scope_note"]

    swapped = compare_policy_records(
        candidate, baseline, baseline_name="A", candidate_name="B"
    ).to_dict()
    assert swapped["overall"]["delta_pp"] == pytest.approx(20.0)
    assert swapped["overall"]["losses"] == overall["gains"]
    assert swapped["overall"]["gains"] == overall["losses"]
    original_matrix = data["action_transition_matrix"]["matrix"]
    swapped_matrix = swapped["action_transition_matrix"]["matrix"]
    assert swapped_matrix == [
        list(row) for row in zip(*original_matrix, strict=True)
    ]

    shuffled = compare_policy_records(
        list(reversed(baseline)),
        list(reversed(candidate)),
        baseline_name="A",
        candidate_name="B",
    ).to_dict()
    # Source line numbers are attached to records and may move with a physical file
    # shuffle; all numerical and identity-based results must remain identical.
    for key in (
        "overall",
        "action_transition_matrix",
        "loss_breakdown",
        "gain_breakdown",
        "group_breakdown",
        "interval",
        "worst_seed",
    ):
        assert shuffled[key] == data[key]

    identical = compare_policy_records(baseline, baseline).to_dict()
    assert identical["overall"]["delta_pp"] == 0.0
    assert identical["overall"]["losses"] == 0
    assert identical["overall"]["gains"] == 0
    assert identical["overall"]["both_correct"] == 7
    assert identical["overall"]["both_wrong"] == 3


def test_class_imbalance_and_empty_inputs() -> None:
    baseline = [_record(f"q{i}", i != 0) for i in range(100)]
    candidate = [_record(f"q{i}", i != 0 and i != 1) for i in range(100)]
    data = compare_policy_records(baseline, candidate).to_dict()
    assert data["overall"]["pairs"] == 100
    assert data["overall"]["baseline_correct"] == 99
    assert data["overall"]["candidate_correct"] == 98
    assert data["overall"]["delta_pp"] == pytest.approx(-1.0)
    assert data["overall"]["losses"] == 1

    with pytest.raises(ValueError, match="non-empty"):
        compare_policy_records([], candidate)
    with pytest.raises(ValueError, match="non-empty"):
        compare_policy_records(baseline, [])


def test_partial_comparison_requires_explicit_flag_and_lists_exclusions() -> None:
    baseline = [_record("q1", True), _record("q2", True), _record("q3", True)]
    candidate = [_record("q1", True), _record("q2", False)]
    with pytest.raises(ValueError, match="Paired key sets differ"):
        compare_policy_records(baseline, candidate)

    report = compare_policy_records(
        baseline,
        candidate,
        config=PolicyCompareConfig(allow_partial=True, bootstrap_resamples=50),
    ).to_dict()
    assert report["pairing"]["partial_comparison"] is True
    assert report["coverage"]["matched_pairs"] == 2
    assert report["coverage"]["baseline_coverage"] == pytest.approx(2 / 3)
    assert report["coverage"]["candidate_coverage"] == pytest.approx(1.0)
    assert report["coverage"]["missing_in_candidate"] == [["math_qa", "s1", "q3"]]
    assert report["overall"]["pairs"] == 2
    assert report["warnings"]


def test_identity_duplicates_version_and_reference_conflicts_are_rejected() -> None:
    baseline = [_record("q1", True), _record("q2", True)]
    candidate = [_record("q1", False), _record("q2", True)]
    with pytest.raises(ValueError, match="Duplicate baseline policy key"):
        compare_policy_records([*baseline, baseline[0]], candidate)
    with pytest.raises(ValueError, match="Duplicate candidate policy key"):
        compare_policy_records(baseline, [*candidate, candidate[0]])
    with pytest.raises(ValueError, match="Task version mismatch"):
        compare_policy_records(
            baseline,
            [
                _record("q1", False, task_version="math-v2"),
                _record("q2", True, task_version="math-v2"),
            ],
        )
    with pytest.raises(ValueError, match="Reference-answer identity mismatch"):
        compare_policy_records(
            baseline,
            [
                _record("q1", False, reference_id="different-reference"),
                candidate[1],
            ],
        )
    with pytest.raises(ValueError, match="multiple task_version"):
        compare_policy_records(
            [baseline[0], _record("q2", True, task_version="math-v2")], candidate
        )


def test_multi_start_worst_seed_hierarchical_interval_and_independent_units() -> None:
    baseline = []
    candidate = []
    for seed, correct_ids in (
        ("101", {0, 1, 2}),
        ("202", {0, 1}),
        ("303", {0, 1, 2, 3}),
    ):
        for idx in range(4):
            scenario = f"g{idx // 2}"
            baseline.append(_record(f"q{idx}", True, seed=seed, scenario_id=scenario))
            candidate.append(
                _record(
                    f"q{idx}",
                    idx in correct_ids,
                    seed=seed,
                    scenario_id=scenario,
                    error=None if idx in correct_ids else "wrong",
                )
            )
    data = compare_policy_records(
        baseline,
        candidate,
        config=PolicyCompareConfig(bootstrap_resamples=200, bootstrap_seed=7),
    ).to_dict()
    assert [row["seed"] for row in data["per_seed"]] == ["101", "202", "303"]
    assert [row["delta_pp"] for row in data["per_seed"]] == [-25.0, -50.0, 0.0]
    assert data["worst_seed"]["seed"] == "202"
    assert data["interval"]["start_count"] == 3
    assert data["interval"]["independent_units"] == 6
    assert data["interval"]["lower_pp"] <= -25.0 <= data["interval"]["upper_pp"]
    assert "hierarchical" in data["interval"]["method"]
    assert "no cross-seed stability" not in " ".join(data["warnings"]).lower()
    assert data["interval"]["rng_seed"] == 7
    assert any("coarse" in item for item in data["interval"]["limitations"])


def test_candidate_variants_share_a_scenario_cluster_and_single_start_is_bounded() -> None:
    baseline = []
    candidate = []
    for scenario, outcomes in (("g1", [True, True]), ("g2", [True, False])):
        for item_idx, outcome in enumerate(outcomes):
            for variant_idx in range(2):
                item_id = f"{scenario}_q{item_idx}"
                baseline.append(
                    _record(
                        item_id,
                        True,
                        candidate_id=f"v{variant_idx}",
                        scenario_id=scenario,
                    )
                )
                candidate.append(
                    _record(
                        item_id,
                        outcome,
                        candidate_id=f"v{variant_idx}",
                        scenario_id=scenario,
                    )
                )
    data = compare_policy_records(
        baseline,
        candidate,
        config=PolicyCompareConfig(bootstrap_resamples=100, bootstrap_seed=11),
    ).to_dict()
    assert data["overall"]["pairs"] == 8
    assert "candidate_id" in data["pairing"]["key_fields"]
    assert data["interval"]["independent_units"] == 2
    assert data["interval"]["start_count"] == 1
    assert data["interval"]["scope"] == "single_start_within_start_only"
    assert any("no cross-seed stability" in warning for warning in data["warnings"])


def _mapped_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    baseline = [
        {
            "question_id": "q1",
            "run": {"seed": "s1"},
            "bench": "custom_qa",
            "answer": {"ok": True, "kind": "answer"},
            "topic": "fractions",
            "reference": "ref-q1",
            "version": "qa-v1",
            "scenario": "g1",
        },
        {
            "question_id": "q2",
            "run": {"seed": "s1"},
            "bench": "custom_qa",
            "answer": {"ok": True, "kind": "answer"},
            "topic": "fractions",
            "reference": "ref-q2",
            "version": "qa-v1",
            "scenario": "g1",
        },
    ]
    candidate = [
        {**baseline[0], "answer": {"ok": False, "kind": "decline"}},
        baseline[1],
    ]
    return baseline, candidate


def _mapping() -> dict[str, str]:
    return {
        "item_id": "question_id",
        "seed": "run.seed",
        "dataset": "bench",
        "correct": "answer.ok",
        "action": "answer.kind",
        "group": "topic",
        "scenario_id": "scenario",
        "reference_id": "reference",
        "task_version": "version",
    }


def test_field_mapping_plain_math_qa_and_bare_prediction_refusal(tmp_path: Path) -> None:
    baseline, candidate = _mapped_rows()
    base_path = tmp_path / "base.jsonl"
    cand_path = tmp_path / "cand.jsonl"
    base_path.write_text(
        "\n".join(json.dumps(row) for row in baseline) + "\n", encoding="utf-8"
    )
    cand_path.write_text(
        "\n".join(json.dumps(row) for row in candidate) + "\n", encoding="utf-8"
    )
    data = compare_policy_files(
        base_path,
        cand_path,
        baseline_mapping=_mapping(),
        candidate_mapping=_mapping(),
        config=PolicyCompareConfig(bootstrap_resamples=50),
    ).to_dict()
    assert data["overall"]["baseline_correct"] == 2
    assert data["overall"]["candidate_correct"] == 1
    assert data["overall"]["losses"] == 1
    assert data["loss_action_counts"] == {"decline": 1}
    assert data["identity_validation"]["task_versions_compared"] == 2
    assert data["identity_validation"]["reference_ids_compared"] == 2

    bare = tmp_path / "bare.jsonl"
    bare.write_text(
        json.dumps({"question_id": "q1", "completion": "42"}) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Bare predictions require"):
        compare_policy_files(
            bare,
            bare,
            baseline_mapping={"item_id": "question_id"},
            candidate_mapping={"item_id": "question_id"},
            dataset="bare",
        )


def test_numeric_score_mapping_uses_explicit_threshold(tmp_path: Path) -> None:
    source = tmp_path / "scores.jsonl"
    source.write_text(
        "\n".join(
            [
                json.dumps({"id": "q1", "score": 0.6}),
                json.dumps({"id": "q2", "score": 0.4}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    data = compare_policy_files(
        source,
        source,
        baseline_mapping={"item_id": "id", "score": "score"},
        candidate_mapping={"item_id": "id", "score": "score"},
        dataset="numeric",
        baseline_name="A",
        candidate_name="A",
        config=PolicyCompareConfig(bootstrap_resamples=20),
    ).to_dict()
    assert data["overall"]["baseline_correct"] == 1
    assert data["overall"]["candidate_correct"] == 1
    assert data["overall"]["both_wrong"] == 1


def test_cli_policy_mode_with_mapping_and_bare_prediction_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from verirl.cli import main

    baseline, candidate = _mapped_rows()
    base_path = tmp_path / "base.jsonl"
    cand_path = tmp_path / "cand.jsonl"
    base_path.write_text(json.dumps(baseline[0]) + "\n", encoding="utf-8")
    cand_path.write_text(json.dumps(candidate[0]) + "\n", encoding="utf-8")
    mapping_path = tmp_path / "mapping.yaml"
    mapping_path.write_text(
        "\n".join(f"{key}: {value}" for key, value in _mapping().items()) + "\n",
        encoding="utf-8",
    )
    md_path = tmp_path / "policy.md"
    json_path = tmp_path / "policy.json"
    rc = main(
        [
            "compare",
            str(base_path),
            str(cand_path),
            "--analysis",
            "policy",
            "--mapping",
            str(mapping_path),
            "--names",
            "BaseQA",
            "CandQA",
            "--bootstrap",
            "50",
            "--bootstrap-seed",
            "9",
            "--out",
            str(md_path),
            "--json",
            str(json_path),
        ]
    )
    assert rc == 0
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["analysis"] == "policy"
    assert payload["baseline_name"] == "BaseQA"
    assert payload["overall"]["losses"] == 1
    assert payload["interval"]["rng_seed"] == 9
    markdown = md_path.read_text(encoding="utf-8")
    assert "# VeriRL Policy Degradation Comparison Report" in markdown
    assert "percentage points" in markdown
    assert "Observed behavior" in markdown
    assert "Possible causes" in markdown
    assert "Unverified hypotheses" in markdown

    bare = tmp_path / "bare.jsonl"
    bare.write_text(
        json.dumps({"question_id": "q1", "completion": "42"}) + "\n", encoding="utf-8"
    )
    bare_mapping = tmp_path / "bare_mapping.yaml"
    bare_mapping.write_text("item_id: question_id\n", encoding="utf-8")
    rc_bare = main(
        [
            "compare",
            str(bare),
            str(bare),
            "--analysis",
            "policy",
            "--mapping",
            str(bare_mapping),
            "--dataset",
            "bare",
        ]
    )
    assert rc_bare == 1
    assert "Bare predictions require" in capsys.readouterr().err


def test_cli_policy_mode_scores_bare_predictions_with_registered_evaluator(
    tmp_path: Path,
) -> None:
    from verirl.cli import main
    from verirl.verifiers import load_task_examples

    tasks = load_task_examples(Path("examples/tool_use_tasks.jsonl"))
    task = next(item for item in tasks if item.expected_action == "call" and item.expected_call)
    tasks_path = tmp_path / "one_task.jsonl"
    tasks_path.write_text(
        json.dumps(task.to_dict(), ensure_ascii=False) + "\n", encoding="utf-8"
    )
    gold_call = (
        "<tool_call>\n"
        + json.dumps(task.expected_call, ensure_ascii=False)
        + "\n</tool_call>"
    )
    base = tmp_path / "base_raw.jsonl"
    cand = tmp_path / "cand_raw.jsonl"
    base.write_text(
        json.dumps({"prompt_id": task.prompt_id, "completion": gold_call}) + "\n",
        encoding="utf-8",
    )
    cand.write_text(
        json.dumps(
            {
                "prompt_id": task.prompt_id,
                "completion": "<refuse>No suitable tool is available.</refuse>",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "raw_policy.json"
    rc = main(
        [
            "compare",
            str(base),
            str(cand),
            "--analysis",
            "policy",
            "--tasks",
            str(tasks_path),
            "--task",
            "tool_use",
            "--dataset",
            "raw_tooluse",
            "--bootstrap",
            "30",
            "--json",
            str(output),
        ]
    )
    assert rc == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["overall"]["baseline_correct"] == 1
    assert payload["overall"]["candidate_correct"] == 0
    assert payload["overall"]["delta_pp"] == pytest.approx(-100.0)
    assert payload["identity_validation"]["reference_ids_compared"] == 1
