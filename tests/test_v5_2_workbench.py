from __future__ import annotations

import html
import json
import re
from pathlib import Path

import pytest

from verirl.diagnostics import compute_group_advantages
from verirl.schema import RolloutRecord
from verirl.visualization import (
    WorkbenchExperiment,
    WorkbenchLimits,
    build_workbench_data,
    export_workbench_html,
    render_workbench_html,
    sanitize_text,
)


def _group(
    group_id: str,
    step: int,
    *,
    prompt: str,
    completion: str,
    action: str = "answer",
    error: str = "none",
) -> list[RolloutRecord]:
    tasks = [1.0, 0.0, 1.0, 0.0]
    styles = [0.0, 1.0, 0.0, 1.0]
    totals = [task + 0.25 * style for task, style in zip(tasks, styles, strict=True)]
    advantages = compute_group_advantages(totals, eps=1e-4, ddof=1)
    records = []
    for index in range(4):
        records.append(
            RolloutRecord(
                step=step,
                prompt_id=f"prompt-{group_id}",
                group_id=group_id,
                completion_id=f"c{index}",
                prompt=prompt,
                completion=completion,
                completion_tokens=5,
                task_reward=tasks[index],
                aux_rewards={"style": styles[index]},
                total_reward=totals[index],
                action_type=action,
                error_tag=error,
                logged_advantage=advantages[index],
                aux_weights={"style": 0.25},
                group_size=4,
                source_line=index + 1,
                metadata={"synthetic": True},
            )
        )
    return records


def _experiment(
    *,
    label: str = "Synthetic group",
    malicious: bool = False,
    normalization: str = "group",
) -> WorkbenchExperiment:
    synthetic_token = "sk-" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    prompt = "A synthetic prompt"
    completion = "A synthetic completion"
    action = "answer"
    error = "none"
    group_id = "synthetic_g1"
    if malicious:
        group_id = r"g1_Z:\synthetic-private\Alice\group"
        prompt = (
            r"Z:\synthetic-private\Alice\prompt.txt alice@example.com "
            f"{synthetic_token} https://internal.example/private"
        )
        completion = (
            "</script><script>window.__pwned=1</script>"
            '<img src=x onerror="window.__pwned=2">'
            " secret@example.net " + "Z" * 2000
        )
        action = r"Z:\synthetic-private\Alice\action-call"
        error = "alice@example.com"
    records = _group(
        group_id,
        3,
        prompt=prompt,
        completion=completion,
        action=action,
        error=error,
    )
    return WorkbenchExperiment(
        label=label,
        records=records,
        normalization=normalization,
        eps=1e-4,
        std_ddof=1,
        tolerance=1e-5,
        source_name=r"Z:\synthetic-private\Alice\rollouts.jsonl",
        synthetic=True,
    )


def _policy() -> dict[str, object]:
    return {
        "analysis": "policy",
        "baseline_name": "baseline",
        "candidate_name": "candidate",
        "overall": {
            "pairs": 10,
            "baseline_correct": 7,
            "candidate_correct": 4,
            "baseline_accuracy": 0.7,
            "candidate_accuracy": 0.4,
            "delta_pp": -30.0,
            "gains": 1,
            "losses": 4,
            "both_correct": 3,
            "both_wrong": 2,
        },
        "action_transition_matrix": {
            "actions": ["call", "clarify"],
            "matrix": [[3, 4], [1, 2]],
        },
        "loss_action_counts": {"clarify": 4},
        "loss_breakdown": [
            {"action": "clarify", "error": "non_call", "count": 4, "explanation": None}
        ],
        "gain_breakdown": [{"action": "call", "error": "none", "count": 1, "explanation": None}],
        "scope_note": "Synthetic policy fixture.",
        "warnings": [],
        "representative_samples": [
            {
                "transition": "correct_to_wrong",
                "dataset": "synthetic",
                "seed": "1",
                "item_id": "i1",
                "baseline": {
                    "correct": True,
                    "action": "call",
                    "source_path": r"Z:\synthetic-private\Alice\baseline.jsonl",
                    "source_line": 1,
                },
                "candidate": {
                    "correct": False,
                    "action": "clarify",
                    "source_path": r"Z:\synthetic-private\Alice\candidate.jsonl",
                    "source_line": 1,
                },
            }
        ],
        "interpretation": {},
    }


def test_default_workbench_hides_responses_paths_secrets_and_private_fields() -> None:
    data = build_workbench_data([_experiment(malicious=True)])
    serialized = json.dumps(data, ensure_ascii=False)
    assert data["privacy"]["include_samples"] is False
    assert data["privacy"]["sample_experiments"] == []
    for secret in (
        r"Z:\synthetic-private\Alice",
        "alice@example.com",
        "sk-" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "window.__pwned",
        "</script>",
        "secret@example.net",
    ):
        assert secret not in serialized
    group = data["experiments"][0]["groups"][0]
    assert group["group_id"].startswith("g1_[REDACTED_PATH]")
    assert all(candidate["prompt"] is None for candidate in group["candidates"])
    assert all(candidate["completion"] is None for candidate in group["candidates"])
    assert all(candidate["text_hidden"] is True for candidate in group["candidates"])
    assert group["candidates"][0]["action_type"] == "[REDACTED_PATH]"
    assert group["candidates"][0]["error_tag"] == "[REDACTED_EMAIL]"
    assert data["experiments"][0]["steps"][0]["primary_action"] == "[REDACTED_PATH]"


def test_explicit_samples_are_redacted_bounded_and_json_is_html_safe() -> None:
    data = build_workbench_data(
        [_experiment(malicious=True)],
        include_samples=True,
        policy_report=_policy(),
        policy_source_name=r"Z:\synthetic-private\Alice\policy.json",
    )
    candidate = data["experiments"][0]["groups"][0]["candidates"][0]
    assert candidate["text_hidden"] is False
    assert len(candidate["completion"]) <= 800
    assert candidate["completion"].endswith("...[truncated]")
    assert "<img src=x" in candidate["completion"]
    for marker in (
        "[REDACTED_PATH]",
        "[REDACTED_EMAIL]",
        "[REDACTED_SECRET]",
        "[REDACTED_URL]",
    ):
        assert marker in candidate["prompt"]
    for secret in (
        r"Z:\synthetic-private\Alice",
        "alice@example.com",
        "sk-" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "https://internal.example/private",
    ):
        assert secret not in json.dumps(data, ensure_ascii=False)
    policy = data["policy_comparison"]
    assert policy["available"] is True
    assert policy["samples_displayed"] == 1
    assert "source_path" not in json.dumps(policy, ensure_ascii=False)
    assert r"Z:\synthetic-private" not in json.dumps(policy, ensure_ascii=False)

    document = render_workbench_html(data)
    match = re.search(
        r'<script id="verirl-data" type="application/json">(.*?)</script>',
        document,
        re.DOTALL,
    )
    assert match is not None
    assert json.loads(match.group(1)) == data
    assert "</script><script>window.__pwned=1</script>" not in document
    assert "\\u003c/script\\u003e\\u003cscript\\u003ewindow.__pwned=1" in document
    meta = re.search(
        r'<meta http-equiv="Content-Security-Policy" content="([^"]+)">',
        document,
    )
    assert meta is not None
    csp = html.unescape(meta.group(1))
    assert "default-src 'none'" in csp
    assert "connect-src 'none'" in csp
    assert "script-src 'sha256-" in csp
    assert "style-src 'sha256-" in csp
    assert "'unsafe-inline'" not in csp
    assert "<script src=" not in document
    assert "<link " not in document
    assert "fetch(" not in document
    assert "XMLHttpRequest" not in document


def test_sanitizer_bounds_text_and_redacts_sensitive_patterns() -> None:
    text = sanitize_text(
        "a@example.com https://example.test/x "
        r"D:\private\file.txt /home/alice/file pem " + "x" * 1200
    )
    assert "[REDACTED_EMAIL]" in text
    assert "[REDACTED_URL]" in text
    assert "[REDACTED_PATH]" in text
    assert len(text) <= 800
    assert text.endswith("...[truncated]")


def test_workbench_bounds_are_explicit_and_aggregates_bandwidth_is_not_truncated() -> None:
    records = []
    for index in range(3):
        records.extend(
            _group(
                f"g{index}",
                2,
                prompt="synthetic",
                completion="answer",
            )
        )
    limits = WorkbenchLimits(
        max_detail_groups=2,
        max_candidates_per_group=1,
        max_policy_samples=1,
        histogram_bins=8,
    )
    data = build_workbench_data(
        [WorkbenchExperiment("bounded", records, eps=1e-4, std_ddof=1)],
        limits=limits,
    )
    experiment = data["experiments"][0]
    assert experiment["overview"]["total_records"] == 12
    assert experiment["groups_total"] == 3
    assert experiment["groups_displayed"] == 2
    assert experiment["groups_truncated"] is True
    assert all(group["candidates_displayed"] == 1 for group in experiment["groups"])
    assert all(group["candidates_total"] == 4 for group in experiment["groups"])
    assert all(group["candidates_truncated"] for group in experiment["groups"])
    assert experiment["audit"]["total_records"] == 12
    assert data["limits"]["max_detail_groups"] == 2


def test_comparison_is_backend_computed_with_scope_warning_and_delta() -> None:
    first = _experiment(label="first")
    extra = _group(
        "second_g",
        4,
        prompt="another synthetic prompt",
        completion="another answer",
    )
    second = WorkbenchExperiment(
        label="second",
        records=[*first.records, *extra],
        normalization="none",
        eps=1e-4,
        std_ddof=1,
    )
    data = build_workbench_data([first, second])
    comparison = data["comparison"]
    assert comparison["available"] is True
    assert "different row counts" in comparison["scope_warning"]
    assert "different advantage normalizations" in comparison["scope_warning"]
    rows = {row["id"]: row for row in comparison["metrics"]}
    records = rows["records"]
    assert [cell["value"] for cell in records["values"]] == [4, 8]
    assert records["values"][1]["delta_from_first"] == 4
    assert records["values"][1]["delta_display"] == "+4"
    assert rows["source_content"]["values"][0]["display"] == "N/A"
    assert data["policy_comparison"]["available"] is False
    assert "No V4 policy report" in data["policy_comparison"]["missing_reason"]


def test_missing_case_label_and_unknown_sample_label_fail_closed() -> None:
    experiment = _experiment()
    with pytest.raises(ValueError, match="did not match"):
        build_workbench_data(
            [experiment],
            case_labels={"M094": "22:missing_group"},
        )
    with pytest.raises(ValueError, match="unknown labels"):
        build_workbench_data(
            [experiment],
            sample_experiments=["not-an-experiment"],
        )
    with pytest.raises(ValueError, match="no records"):
        build_workbench_data(
            [WorkbenchExperiment("empty", [])],
        )
    with pytest.raises(ValueError, match="At least one"):
        build_workbench_data([])


def test_cli_visualize_writes_offline_report_and_invalid_input_leaves_no_artifact(
    tmp_path: Path,
) -> None:
    from verirl.cli import main
    from verirl.schema import dump_rollouts

    records = _experiment().records
    source = tmp_path / "synthetic.jsonl"
    dump_rollouts(records, source)
    output = tmp_path / "report.html"
    backend = tmp_path / "report.json"
    exit_code = main(
        [
            "visualize",
            "--experiment",
            f"Synthetic={source}",
            "--eps",
            "0.0001",
            "--std-ddof",
            "1",
            "--out",
            str(output),
            "--json",
            str(backend),
        ]
    )
    assert exit_code == 0
    assert output.is_file() and backend.is_file()
    data = json.loads(backend.read_text(encoding="utf-8"))
    assert data["privacy"]["include_samples"] is False
    assert data["experiments"][0]["synthetic_label"] == "synthetic"
    assert output.read_text(encoding="utf-8").startswith("<!doctype html>")

    bad_output = tmp_path / "bad.html"
    assert main(["visualize", str(source), "--eps", "nan", "--out", str(bad_output)]) == 1
    assert not bad_output.exists()
    missing_case = tmp_path / "missing_case.html"
    assert (
        main(
            [
                "visualize",
                "--experiment",
                f"Synthetic={source}",
                "--eps",
                "0.0001",
                "--std-ddof",
                "1",
                "--case-label",
                "M094=missing_group",
                "--out",
                str(missing_case),
            ]
        )
        == 1
    )
    assert not missing_case.exists()


def test_export_is_atomic_format_and_default_json_matches_html(tmp_path: Path) -> None:
    data = build_workbench_data([_experiment()])
    output = tmp_path / "report.html"
    backend = tmp_path / "report.json"
    target = export_workbench_html(data, output, json_path=backend)
    assert target == output
    payload = json.loads(backend.read_text(encoding="utf-8"))
    assert payload == data
    assert (
        json.loads(
            re.search(
                r'<script id="verirl-data" type="application/json">(.*?)</script>',
                output.read_text(encoding="utf-8"),
                re.DOTALL,
            ).group(1)
        )
        == data
    )
