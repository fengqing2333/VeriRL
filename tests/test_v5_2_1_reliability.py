from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from verirl.numerics import atomic_write_text
from verirl.path_safety import ensure_safe_output_paths
from verirl.schema import dump_rollouts, load_rollouts
from verirl.visualization import (
    WorkbenchExperiment,
    WorkbenchLimits,
    build_workbench_data,
    export_workbench_html,
    render_workbench_html,
)
from verirl.visualization.sanitize import sanitize_label, sanitize_text

ROOT = Path(__file__).resolve().parents[1]


def _run_cli(*args: str, cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    return subprocess.run(
        [sys.executable, "-m", "verirl.cli", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _synth(path: Path, *, private: bool = False) -> Path:
    rows = [
        json.loads(line)
        for line in (ROOT / "examples/v5_1_trl_math_100g_rollouts.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[:8]
    ]
    for index, row in enumerate(rows):
        if private and index < 4:
            row["prompt_id"] = "C:/ExampleDir/PrivateAccount/Record42"
        if private:
            row["completion"] = "SYNTHETIC_V521_EXPLICIT_SAMPLE"
        row["group_id"] = "alpha" if index < 4 else "beta"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n")
    return path


def _visualize(source: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return _run_cli("visualize", str(source), *args)


def test_v521_forward_slash_windows_path_redacted_everywhere_and_public_ids_survive(
    tmp_path: Path,
) -> None:
    source = _synth(tmp_path / "logs.jsonl", private=True)
    original = _sha(source)
    html = tmp_path / "explicit.html"
    backend = tmp_path / "explicit.json"
    explicit = _visualize(source, "--include-samples", "--out", str(html), "--json", str(backend))
    assert explicit.returncode == 0, explicit.stderr
    explicit_text = html.read_text(encoding="utf-8") + backend.read_text(encoding="utf-8")
    assert "PrivateAccount" not in explicit_text
    assert "Record42" not in explicit_text
    assert "SYNTHETIC_V521_EXPLICIT_SAMPLE" in explicit_text
    assert '"alpha"' in explicit_text and '"beta"' in explicit_text

    default = tmp_path / "default.html"
    hidden = _visualize(source, "--out", str(default))
    assert hidden.returncode == 0, hidden.stderr
    text = default.read_text(encoding="utf-8")
    assert "PrivateAccount" not in text
    assert "Record42" not in text
    assert "SYNTHETIC_V521_EXPLICIT_SAMPLE" not in text
    assert '"alpha"' in text and '"beta"' in text
    assert _sha(source) == original


def test_v521_requested_cases_over_capacity_fail_without_artifacts(tmp_path: Path) -> None:
    source = _synth(tmp_path / "logs.jsonl")
    html = tmp_path / "cases.html"
    backend = tmp_path / "cases.json"
    result = _visualize(
        source,
        "--out",
        str(html),
        "--json",
        str(backend),
        "--case-label",
        "First=alpha",
        "--case-label",
        "Second=beta",
        "--max-detail-groups",
        "1",
    )
    assert result.returncode != 0
    assert "--case-label" in result.stderr and "--max-detail-groups" in result.stderr
    assert not html.exists() and not backend.exists()


def test_v521_visualize_output_collisions_preserve_inputs_and_write_nothing(
    tmp_path: Path,
) -> None:
    source = _synth(tmp_path / "logs.jsonl")
    original = _sha(source)
    overwritten = _visualize(source, "--out", str(tmp_path / "sub" / ".." / "logs.jsonl"))
    assert overwritten.returncode != 0
    assert "--out" in overwritten.stderr
    assert _sha(source) == original

    existing_html = tmp_path / "existing.html"
    existing_json = tmp_path / "existing.json"
    existing_html.write_text("preserve html\n", encoding="utf-8")
    existing_json.write_text("preserve json\n", encoding="utf-8")
    before = (_sha(existing_html), _sha(existing_json))
    same = _visualize(source, "--out", str(existing_html), "--json", str(existing_html))
    assert same.returncode != 0
    assert "--out" in same.stderr and "--json" in same.stderr
    assert (_sha(existing_html), _sha(existing_json)) == before


@pytest.mark.parametrize(
    ("command", "args", "target"),
    [
        (
            "diagnose",
            ["{input}", "--out", "{target}"],
            "out",
        ),
        (
            "audit-advantages",
            ["{input}", "--json", "{target}"],
            "json",
        ),
    ],
)
def test_v521_existing_report_commands_also_protect_their_inputs(
    tmp_path: Path, command: str, args: list[str], target: str
) -> None:
    del target
    source = _synth(tmp_path / "logs.jsonl")
    source.write_text(
        (ROOT / "examples/v5_1_trl_math_100g_rollouts.jsonl").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    original = _sha(source)
    rendered = [part.format(input=source, target=source) for part in args]
    result = _run_cli(command, *rendered)
    assert result.returncode != 0
    assert "--out" in result.stderr or "--json" in result.stderr
    assert _sha(source) == original
    assert source.read_text(encoding="utf-8").startswith("{")


def test_v521_convert_and_eval_protect_all_inputs_and_duplicate_outputs(
    tmp_path: Path,
) -> None:
    source = tmp_path / "convert.jsonl"
    source.write_text(
        (ROOT / "examples/v5_trl_math_native.jsonl").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    original = _sha(source)
    converted = _run_cli(
        "convert",
        str(source),
        "--adapter",
        "trl-native",
        "--task-reward-key",
        "task_score",
        "--num-generations",
        "4",
        "--aux-reward-weight",
        "format_score=0.25",
        "--out",
        str(source),
        "--conversion-report",
        str(source),
    )
    assert converted.returncode != 0
    assert "--out" in converted.stderr and "conflicts with protected input" in converted.stderr
    assert _sha(source) == original

    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(
        (ROOT / "examples/tool_use_predictions_demo.jsonl").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(
        (ROOT / "examples/tool_use_tasks.jsonl").read_text(encoding="utf-8"), encoding="utf-8"
    )
    hashes = (_sha(predictions), _sha(tasks))
    same_report = tmp_path / "same-report"
    evaluated = _run_cli(
        "eval",
        str(predictions),
        "--tasks",
        str(tasks),
        "--task",
        "tool_use",
        "--out-report",
        str(same_report),
        "--json",
        str(same_report),
        "--out-rollouts",
        str(predictions),
    )
    assert evaluated.returncode != 0
    assert "--out-rollouts" in evaluated.stderr
    assert not same_report.exists()
    assert (_sha(predictions), _sha(tasks)) == hashes


@pytest.mark.parametrize("source_kind", ["rollout", "conversion", "policy"])
def test_v521_visualize_protects_every_input_kind(tmp_path: Path, source_kind: str) -> None:
    source = _synth(tmp_path / "logs.jsonl")
    conversion = tmp_path / "conversion.json"
    conversion.write_text(json.dumps({"provenance": {"schedule_verified": True}}), encoding="utf-8")
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"pairs": []}), encoding="utf-8")
    args = [str(source)]
    protected = (
        source
        if source_kind == "rollout"
        else conversion
        if source_kind == "conversion"
        else policy
    )
    if source_kind == "conversion":
        args += ["--conversion-report", f"logs={conversion}"]
    if source_kind == "policy":
        args += ["--policy-report", str(policy)]
    before = _sha(protected)
    result = _visualize(*[args[0], *args[1:], "--out", str(protected)])
    assert result.returncode != 0
    assert "--out" in result.stderr
    assert _sha(protected) == before


def test_v521_two_labels_on_one_group_count_one_target(tmp_path: Path) -> None:
    source = _synth(tmp_path / "logs.jsonl")
    html = tmp_path / "same-group.html"
    backend = tmp_path / "same-group.json"
    result = _visualize(
        source,
        "--out",
        str(html),
        "--json",
        str(backend),
        "--case-label",
        "First=alpha",
        "--case-label",
        "AlsoFirst=alpha",
        "--max-detail-groups",
        "1",
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(backend.read_text(encoding="utf-8"))
    selection = data["case_selection"]
    assert selection["requested_labels"] == 2
    assert selection["matched_labels"] == 2
    assert selection["requested_distinct_groups"] == 1
    assert selection["embedded_distinct_groups"] == 1
    assert selection["truncated_distinct_groups"] == 0
    groups = data["experiments"][0]["groups"]
    assert len(groups) == data["experiments"][0]["groups_displayed"] == 1
    assert set(groups[0]["case_labels"]) == {"First", "AlsoFirst"}


def test_v521_case_capacity_success_retains_every_requested_group(tmp_path: Path) -> None:
    source = _synth(tmp_path / "logs.jsonl")
    html = tmp_path / "two-cases.html"
    backend = tmp_path / "two-cases.json"
    result = _visualize(
        source,
        "--out",
        str(html),
        "--json",
        str(backend),
        "--case-label",
        "First=alpha",
        "--case-label",
        "Second=beta",
        "--max-detail-groups",
        "2",
    )
    assert result.returncode == 0, result.stderr
    experiment = json.loads(backend.read_text(encoding="utf-8"))["experiments"][0]
    assert experiment["groups_total"] == experiment["groups_displayed"] == 2
    labeled = [group for group in experiment["groups"] if group["case_labels"]]
    assert len(labeled) == 2
    assert {label for group in labeled for label in group["case_labels"]} == {
        "First",
        "Second",
    }


def test_v521_cross_experiment_same_group_is_ambiguous_until_scoped(tmp_path: Path) -> None:
    source = _synth(tmp_path / "logs.jsonl")
    unscoped = _visualize(
        source,
        "--experiment",
        f"A={source}",
        "--case-label",
        "Shared=alpha",
        "--out",
        str(tmp_path / "ambiguous.html"),
    )
    # A positional rollout plus another --experiment would be two experiments;
    # use only two explicit experiments in a fresh invocation.
    assert unscoped.returncode != 0
    assert not (tmp_path / "ambiguous.html").exists()
    scoped_html = tmp_path / "scoped.html"
    scoped_json = tmp_path / "scoped.json"
    scoped = _run_cli(
        "visualize",
        "--experiment",
        f"A={source}",
        "--experiment",
        f"B={source}",
        "--case-label",
        "Shared=alpha",
        "--case-experiment",
        "Shared=A",
        "--out",
        str(scoped_html),
        "--json",
        str(scoped_json),
    )
    assert scoped.returncode == 0, scoped.stderr
    data = json.loads(scoped_json.read_text(encoding="utf-8"))
    assert data["case_selection"]["requested_distinct_groups"] == 1
    labeled_by_experiment = [
        sum(bool(group["case_labels"]) for group in experiment["groups"])
        for experiment in data["experiments"]
    ]
    assert labeled_by_experiment == [1, 0]

    ambiguous = _run_cli(
        "visualize",
        "--experiment",
        f"A={source}",
        "--experiment",
        f"B={source}",
        "--case-label",
        "Shared=alpha",
        "--out",
        str(tmp_path / "ambiguous-two.html"),
    )
    assert ambiguous.returncode != 0
    assert "--case-experiment" in ambiguous.stderr
    assert "more than one experiment" in ambiguous.stderr
    assert not (tmp_path / "ambiguous-two.html").exists()

    unknown_scope = _run_cli(
        "visualize",
        "--experiment",
        f"A={source}",
        "--case-label",
        "Shared=alpha",
        "--case-experiment",
        "Shared=missing",
        "--out",
        str(tmp_path / "unknown-scope.html"),
    )
    assert unknown_scope.returncode != 0
    assert "unknown experiment" in unknown_scope.stderr


@pytest.mark.parametrize(
    "value",
    [
        "C:/ExampleDir/Private Account/Record 42.txt",
        r"C:\Users\Alice Smith\私有 文件.txt",
        r"\\server\share\目录 名\私有 文件.txt",
        "/home/alice/我的 文件/记录 42.txt",
        "~/我的 文件/记录 42.txt",
        "file:///C:/Private%20Account/Record42.txt",
    ],
)
def test_v521_all_path_forms_are_redacted_as_labels_and_text(value: str) -> None:
    for redacted in (sanitize_label(value), sanitize_text("error at " + value + " then")):
        assert "ExampleDir" not in redacted
        assert "Private Account" not in redacted
        assert "Alice Smith" not in redacted
        assert "私有 文件" not in redacted
        assert "目录 名" not in redacted
        assert "我的 文件" not in redacted
        assert "Record42" not in redacted
        assert "Record 42" not in redacted
        assert "[REDACTED_" in redacted


def _policy_markers() -> dict[str, object]:
    marker = "C:/V521PRIVATE/POLICY/秘密 文件.txt"
    return {
        "baseline_name": marker,
        "candidate_name": marker,
        "overall": {
            "pairs": 4,
            "baseline_correct": 2,
            "candidate_correct": 1,
            "baseline_accuracy": 0.5,
            "candidate_accuracy": 0.25,
            "delta_pp": -25.0,
            "gains": 0,
            "losses": 1,
            "both_correct": 1,
            "both_wrong": 2,
        },
        "action_transition_matrix": {
            "actions": [marker, "clarify"],
            "matrix": [[1, 1], [1, 1]],
        },
        "loss_action_counts": {marker: 1},
        "loss_breakdown": [{"action": marker, "error": marker, "count": 1, "explanation": marker}],
        "gain_breakdown": [{"action": "call", "error": "none", "count": 0, "explanation": marker}],
        "scope_note": "scope " + marker,
        "warnings": ["warning " + marker],
        "interval": {
            "method": "method " + marker,
            "level": 0.95,
            "scope": marker,
        },
        "representative_samples": [
            {
                "transition": marker,
                "dataset": marker,
                "seed": marker,
                "item_id": marker,
                "scenario_id": marker,
                "group": marker,
                "baseline": {
                    "correct": True,
                    "action": marker,
                    "error": marker,
                    "explanation": marker,
                    "source_line": 1,
                },
                "candidate": {
                    "correct": False,
                    "action": marker,
                    "error": marker,
                    "explanation": marker,
                    "source_line": 2,
                },
                "source_path": marker,
            }
        ],
        "interpretation": {
            "observed": [marker],
            "possible_causes": [{"statement": marker, "status": marker}],
            "unverified_hypotheses": [marker],
        },
        "private_metadata": marker,
    }


@pytest.mark.parametrize("include_samples", [False, True])
def test_v521_unique_path_markers_absent_from_entire_backend_and_html(
    include_samples: bool,
) -> None:
    records = load_rollouts(ROOT / "examples/v5_1_trl_math_100g_rollouts.jsonl")[:4]
    marker = "C:/V521PRIVATE/ALL_FIELDS/秘密 文件.txt"
    private_records = []
    for index, record in enumerate(records):
        original_aux_name = next(iter(record.aux_rewards))
        original_aux_weight = record.aux_weights.get(original_aux_name, 1.0)
        private_records.append(
            replace(
                record,
                prompt_id=marker,
                group_id=marker,
                completion_id=f"{marker}#{index}",
                prompt="question " + marker,
                completion="answer " + marker,
                action_type=marker,
                error_tag=marker,
                aux_rewards={marker: record.aux_rewards[original_aux_name]},
                aux_weights={marker: original_aux_weight},
                metadata={**record.metadata, "private_metadata": marker},
            )
        )
    step = private_records[0].step
    experiment = WorkbenchExperiment(
        label=marker,
        records=private_records,
        normalization="group",
        eps=1e-4,
        std_ddof=1,
        tolerance=1e-5,
        source_name=marker,
        conversion_provenance={
            "schedule_verified": True,
            "content_complete": True,
            "provenance_verified": True,
            "integrity_status": marker,
            "content_checks": [{"check": marker, "matched": True}],
        },
        synthetic=True,
    )
    data = build_workbench_data(
        [experiment],
        include_samples=include_samples,
        case_labels={marker: f"{step}:{marker}"},
        policy_report=_policy_markers(),
        policy_source_name=marker,
        limits=WorkbenchLimits(),
    )
    serialized = json.dumps(data, ensure_ascii=False, allow_nan=False)
    document = render_workbench_html(data)
    assert marker not in serialized
    assert marker not in document
    assert "V521PRIVATE" not in serialized
    assert "V521PRIVATE" not in document
    assert "private_metadata" not in serialized
    assert "source_path" not in json.dumps(data["policy_comparison"], ensure_ascii=False)
    candidate = data["experiments"][0]["groups"][0]["candidates"][0]
    assert candidate["text_hidden"] is (not include_samples)
    if include_samples:
        assert "[REDACTED_PATH]" in candidate["prompt"]
        assert "[REDACTED_PATH]" in candidate["completion"]
    else:
        assert candidate["prompt"] is None and candidate["completion"] is None
    policy = data["policy_comparison"]
    assert policy["samples_displayed"] == (1 if include_samples else 0)
    assert data["case_selection"]["truncated_distinct_groups"] == 0


def test_v521_colliding_redacted_group_prompt_and_candidate_ids_stay_distinct() -> None:
    records = load_rollouts(ROOT / "examples/v5_1_trl_math_100g_rollouts.jsonl")[:8]
    first_prefix = "C:/V521_DISPLAY_A/组 一/"
    second_prefix = "D:/V521_DISPLAY_B/组 二/"
    private_records = []
    for index, record in enumerate(records):
        prefix = first_prefix if index < 4 else second_prefix
        private_records.append(
            replace(
                record,
                group_id=prefix + "group",
                prompt_id=prefix + "prompt",
                completion_id=f"{prefix}candidate-{index}",
            )
        )
    data = build_workbench_data(
        [WorkbenchExperiment(label="Synthetic collision", records=private_records)],
        eps=1e-4,
        std_ddof=1,
        limits=WorkbenchLimits(),
        case_labels={
            "C:/V521_DISPLAY_CASE/one": f"{private_records[0].step}:{private_records[0].group_id}",
            "D:/V521_DISPLAY_CASE/two": f"{private_records[4].step}:{private_records[4].group_id}",
        },
    )
    assert "V521_DISPLAY" not in json.dumps(data, ensure_ascii=False)
    groups = data["experiments"][0]["groups"]
    assert len(groups) == 2
    assert len({group["group_id"] for group in groups}) == 2
    assert all("[id " in group["group_id"] for group in groups)
    prompt_ids = {prompt_id for group in groups for prompt_id in group["prompt_ids"]}
    assert len(prompt_ids) == 2 and all("[id " in value for value in prompt_ids)
    candidate_ids = [
        candidate["completion_id"] for group in groups for candidate in group["candidates"]
    ]
    assert len(candidate_ids) == 8 and len(set(candidate_ids)) == 8
    assert all("[id " in value for value in candidate_ids)
    case_labels = [label for group in groups for label in group["case_labels"]]
    assert len(case_labels) == 2 and len(set(case_labels)) == 2
    assert data["case_selection"]["embedded_distinct_groups"] == 2

    two_experiments = build_workbench_data(
        [
            WorkbenchExperiment(
                label="C:/V521_LABEL_ONE/run",
                records=private_records,
                eps=1e-4,
                std_ddof=1,
            ),
            WorkbenchExperiment(
                label="D:/V521_LABEL_TWO/run",
                records=private_records,
                eps=1e-4,
                std_ddof=1,
            ),
        ],
        limits=WorkbenchLimits(),
    )
    labels = [experiment["label"] for experiment in two_experiments["experiments"]]
    assert len(set(labels)) == 2 and all("[id " in label for label in labels)
    assert "V521_LABEL" not in json.dumps(two_experiments, ensure_ascii=False)


def _file_identity(path: Path) -> tuple[int, int]:
    details = path.stat()
    return details.st_dev, details.st_ino


def test_v521_path_identity_handles_links_case_separators_dots_and_new_targets(
    tmp_path: Path,
) -> None:
    source = tmp_path / "input.jsonl"
    source.write_text('{"synthetic": true}\n', encoding="utf-8")
    before = _sha(source)
    hardlink = tmp_path / "hardlink-output.html"
    os.link(source, hardlink)
    if _file_identity(source) == _file_identity(hardlink):
        with pytest.raises(ValueError, match=r"--out.*input.*no files were written"):
            ensure_safe_output_paths([("input", source)], [("--out", hardlink)])
        assert _sha(source) == before and _sha(hardlink) == before
        second_link = tmp_path / "second-hardlink.json"
        os.link(source, second_link)
        with pytest.raises(ValueError, match=r"--out.*--json.*same destination"):
            ensure_safe_output_paths([], [("--out", hardlink), ("--json", second_link)])
        assert _sha(hardlink) == before and _sha(second_link) == before

    aliases = [
        str(source).replace("\\", "/"),
        str(tmp_path / "new-parent" / ".." / "input.jsonl"),
    ]
    if os.name == "nt":
        aliases.append(str(source).upper())
    for alias in aliases:
        with pytest.raises(ValueError, match="conflicts with protected input"):
            ensure_safe_output_paths([("input", source)], [("--out", alias)])
        assert _sha(source) == before

    distinct_existing = tmp_path / "existing-output.html"
    distinct_existing.write_text("replaceable report\n", encoding="utf-8")
    ensure_safe_output_paths(
        [("input", source)],
        [("--out", distinct_existing), ("--json", tmp_path / "new-output.json")],
    )
    atomic_write_text(distinct_existing, "replacement\n")
    assert distinct_existing.read_text(encoding="utf-8") == "replacement\n"

    if os.name == "nt":
        with pytest.raises(ValueError, match="same destination"):
            ensure_safe_output_paths(
                [], [("--out", tmp_path / "New.html"), ("--json", tmp_path / "new.HTML")]
            )
    with pytest.raises(ValueError, match="directory"):
        ensure_safe_output_paths([], [("--out", tmp_path)])


def test_v521_public_exports_reject_collisions_and_allow_normal_outputs(
    tmp_path: Path,
) -> None:
    records = load_rollouts(ROOT / "examples/v5_1_trl_math_100g_rollouts.jsonl")[:4]
    data = build_workbench_data(
        [WorkbenchExperiment(label="Public API synthetic", records=records)],
        eps=1e-4,
        std_ddof=1,
    )
    source = _synth(tmp_path / "input.jsonl")
    original = _sha(source)
    with pytest.raises(ValueError, match="protected input"):
        export_workbench_html(
            data,
            source,
            protected_inputs=[("rollout input", source)],
        )
    assert _sha(source) == original
    collision = tmp_path / "both.html"
    with pytest.raises(ValueError, match="same destination"):
        export_workbench_html(data, collision, json_path=collision)
    assert not collision.exists()

    existing = tmp_path / "replace-me.html"
    existing.write_text("old report\n", encoding="utf-8")
    backend = tmp_path / "report.json"
    written = export_workbench_html(data, existing, json_path=backend)
    assert written == existing
    assert existing.read_text(encoding="utf-8").startswith("<!doctype html>")
    assert json.loads(backend.read_text(encoding="utf-8"))["schema_version"] == (
        "verirl.workbench.v1"
    )

    with pytest.raises(ValueError, match="protected input"):
        dump_rollouts(records, source, protected_inputs=[("rollout input", source)])
    assert _sha(source) == original
