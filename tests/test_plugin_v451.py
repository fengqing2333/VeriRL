from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from verirl.verifiers import (
    build_verifier,
    evaluate_predictions,
    get_evaluator,
    get_plugin_capabilities,
    get_verifier,
    load_predictions,
    load_task_examples,
)

ROOT = Path(__file__).resolve().parents[1]


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    return subprocess.run(
        [sys.executable, "-m", "verirl.cli", *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )


def _write_v4_small(tmp_path: Path) -> tuple[Path, Path]:
    from verirl.data.tool_use_v4 import generate_v4_splits

    splits = generate_v4_splits(
        seed=202604, train_scenarios=6, dev_scenarios=3, test_scenarios=6
    )
    tasks = splits["dev"]
    tasks_path = tmp_path / "v4_tasks.jsonl"
    preds_path = tmp_path / "v4_preds.jsonl"
    tasks_path.write_text(
        "\n".join(json.dumps(task.to_dict(), ensure_ascii=False) for task in tasks) + "\n",
        encoding="utf-8",
    )
    preds_path.write_text(
        "\n".join(
            json.dumps(
                {
                    "prompt_id": task.prompt_id,
                    "completion": task.metadata["gold_completion"],
                },
                ensure_ascii=False,
            )
            for task in tasks
        )
        + "\n",
        encoding="utf-8",
    )
    return tasks_path, preds_path


def _write_v3_small(tmp_path: Path) -> tuple[Path, Path]:
    from verirl.data.tool_use_v3 import generate_v3_pilot

    pilot = generate_v3_pilot(seed=301, num_scenarios=12, tokenizer=None)
    tasks = pilot["pilot_train"]
    tasks_path = tmp_path / "v3_tasks.jsonl"
    preds_path = tmp_path / "v3_preds.jsonl"
    tasks_path.write_text(
        "\n".join(json.dumps(task.to_dict(), ensure_ascii=False) for task in tasks) + "\n",
        encoding="utf-8",
    )
    preds_path.write_text(
        "\n".join(
            json.dumps(
                {
                    "prompt_id": task.prompt_id,
                    "completion": task.metadata["gold_completion"],
                },
                ensure_ascii=False,
            )
            for task in tasks
        )
        + "\n",
        encoding="utf-8",
    )
    return tasks_path, preds_path


def test_plugin_capabilities_and_unsupported_combinations_are_rejected() -> None:
    names = {"tool_use", "tool_use_v3", "tool_use_v4", "text_to_sql"}
    assert names.issubset({cap.name for cap in map(get_plugin_capabilities, names)})

    v4 = get_plugin_capabilities("tool_use_v4")
    assert v4.recipes == ("R0", "R1", "R2")
    assert v4.supports_strict_verifier is False
    assert get_verifier("tool_use_v4").recipe == "R1"
    assert build_verifier("tool_use_v4", recipe="R2").recipe == "R2"

    with pytest.raises(ValueError, match="does not support recipe"):
        get_verifier("tool_use_v4", recipe="R3")
    with pytest.raises(ValueError, match="does not support strict_verifier"):
        get_verifier("tool_use_v4", strict_verifier=True)

    for name in ("tool_use", "tool_use_v3", "text_to_sql"):
        capabilities = get_plugin_capabilities(name)
        assert capabilities.supports_strict_verifier is True
        assert capabilities.recipes == ("R0", "R1", "R2", "R3")
        assert get_verifier(name, recipe="R3", strict_verifier=False).recipe == "R3"


def test_clean_subprocess_registry_and_plugin_help() -> None:
    result = _run_cli("plugins")
    assert result.returncode == 0, result.stderr
    for name in ("tool_use", "tool_use_v3", "tool_use_v4", "text_to_sql"):
        assert f"`{name}`" in result.stdout
    assert "plugin-provided" in result.stdout

    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "from verirl.verifiers import get_verifier; "
            "print(get_verifier('tool_use_v4').recipe)",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr
    assert probe.stdout.strip() == "R1"


def test_cli_rejects_v4_strict_and_r3_without_swallowing_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from verirl.cli import main

    tasks_path, preds_path = _write_v4_small(tmp_path)
    base = [
        "eval",
        str(preds_path),
        "--tasks",
        str(tasks_path),
        "--task",
        "tool_use_v4",
    ]
    assert main([*base, "--recipe", "R3"]) == 1
    error = capsys.readouterr().err
    assert "does not support recipe" in error
    assert "TypeError" not in error

    assert main([*base, "--recipe", "R1", "--strict-verifier"]) == 1
    error = capsys.readouterr().err
    assert "does not support strict_verifier" in error
    assert "TypeError" not in error

    report = tmp_path / "v4_eval.md"
    summary = tmp_path / "v4_eval.json"
    assert (
        main(
            [
                *base,
                "--recipe",
                "R1",
                "--out-report",
                str(report),
                "--json",
                str(summary),
            ]
        )
        == 0
    )
    markdown = report.read_text(encoding="utf-8")
    assert "Plugin Aggregation" in markdown
    assert "Per-item strict correctness" in markdown
    assert "per-item" in markdown and "per-scenario" in markdown


@pytest.mark.parametrize(
    ("task", "tasks", "preds"),
    [
        (
            "tool_use",
            ROOT / "examples" / "tool_use_tasks.jsonl",
            ROOT / "examples" / "tool_use_predictions_demo.jsonl",
        ),
        (
            "text_to_sql",
            ROOT / "examples" / "text_to_sql_tasks.jsonl",
            ROOT / "examples" / "text_to_sql_predictions_demo.jsonl",
        ),
    ],
)
def test_clean_subprocess_existing_plugins(
    tmp_path: Path,
    task: str,
    tasks: Path,
    preds: Path,
) -> None:
    output = tmp_path / f"{task}.json"
    result = _run_cli(
        "eval",
        str(preds),
        "--tasks",
        str(tasks),
        "--task",
        task,
        "--recipe",
        "R2",
        "--json",
        str(output),
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads(output.read_text(encoding="utf-8"))
    assert summary["task_name"] == task
    assert summary["total_predictions"] > 0
    assert summary["task_count"] == len(load_task_examples(tasks))


def test_clean_subprocess_v3_and_small_v4(tmp_path: Path) -> None:
    v3_tasks, v3_preds = _write_v3_small(tmp_path)
    v3_out = tmp_path / "v3.json"
    result = _run_cli(
        "eval",
        str(v3_preds),
        "--tasks",
        str(v3_tasks),
        "--task",
        "tool_use_v3",
        "--recipe",
        "R1",
        "--json",
        str(v3_out),
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(v3_out.read_text(encoding="utf-8"))["task_name"] == "tool_use_v3"

    v4_tasks, v4_preds = _write_v4_small(tmp_path)
    v4_out = tmp_path / "v4.json"
    result = _run_cli(
        "eval",
        str(v4_preds),
        "--tasks",
        str(v4_tasks),
        "--task",
        "tool_use_v4",
        "--recipe",
        "R1",
        "--json",
        str(v4_out),
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads(v4_out.read_text(encoding="utf-8"))
    metrics = summary["plugin_metrics"]
    assert summary["aggregation_name"] == "tool_use_v4"
    assert metrics["num_items"] == summary["total_predictions"]
    assert metrics["overall_strict_success_rate"] == 1.0
    assert metrics["four_cell_all_pass_flat"] == 1.0
    assert metrics["four_cell_scenario_score_sum"] == metrics["num_scenarios"]
    assert summary["uncovered_prompt_ids"] == []


def test_v4_aggregation_rejects_missing_and_duplicate_predictions(tmp_path: Path) -> None:
    tasks_path, preds_path = _write_v4_small(tmp_path)
    tasks = load_task_examples(tasks_path)
    predictions = load_predictions(preds_path)
    verifier = build_verifier("tool_use_v4", recipe="R1")
    evaluator = get_evaluator("tool_use_v4")

    with pytest.raises(ValueError, match="mismatch"):
        evaluate_predictions(tasks, predictions[:-1], verifier, evaluator)
    with pytest.raises(ValueError, match="Duplicate record prompt_id"):
        evaluate_predictions(
            tasks, [*predictions, predictions[-1]], verifier, evaluator
        )


def test_v4_aggregation_rejects_missing_cell_and_missing_difficulty_tier(
    tmp_path: Path,
) -> None:
    tasks_path, preds_path = _write_v4_small(tmp_path)
    tasks = load_task_examples(tasks_path)
    predictions = load_predictions(preds_path)
    verifier = build_verifier("tool_use_v4", recipe="R1")
    evaluator = get_evaluator("tool_use_v4")
    target_group = tasks[0].group_id

    def without(predicate: Callable[[Any], bool]) -> tuple[list[Any], list[Any]]:
        selected_tasks = [task for task in tasks if not predicate(task)]
        ids = {task.prompt_id for task in selected_tasks}
        selected_preds = [pred for pred in predictions if pred.prompt_id in ids]
        return selected_tasks, selected_preds

    missing_cell_tasks, missing_cell_preds = without(
        lambda task: task.group_id == target_group
        and task.metadata.get("cell_type") == "avail_complete"
    )
    with pytest.raises(ValueError, match="incomplete available cells"):
        evaluate_predictions(
            missing_cell_tasks, missing_cell_preds, verifier, evaluator
        )

    missing_tier_tasks, missing_tier_preds = without(
        lambda task: task.group_id == target_group
        and task.metadata.get("negative_tier") == "hard"
    )
    with pytest.raises(ValueError, match="tiers"):
        evaluate_predictions(
            missing_tier_tasks, missing_tier_preds, verifier, evaluator
        )


def test_v4_real_dev_acceptance_matches_frozen_reference(tmp_path: Path) -> None:
    run_dir = ROOT / "runs" / "v4" / "v4_2" / "dev_sft_3ep_clean" / "B2_hard_3ep_s17"
    tasks = ROOT / "runs" / "v4" / "data_frozen" / "dev.jsonl"
    preds = run_dir / "eval_dev_preds.jsonl"
    reference = run_dir / "eval_dev_metrics.json"
    if not preds.exists() or not reference.exists():
        pytest.skip("Local frozen V4 dev artifact is unavailable in this environment.")

    output = tmp_path / "dev_eval.json"
    report = tmp_path / "dev_eval.md"
    result = _run_cli(
        "eval",
        str(preds),
        "--tasks",
        str(tasks),
        "--task",
        "tool_use_v4",
        "--recipe",
        "R1",
        "--json",
        str(output),
        "--out-report",
        str(report),
    )
    assert result.returncode == 0, result.stderr
    expected = json.loads(reference.read_text(encoding="utf-8"))
    actual = json.loads(output.read_text(encoding="utf-8"))
    metrics = actual["plugin_metrics"]
    assert metrics["num_items"] == expected["num_items"]
    assert metrics["num_scenarios"] == expected["num_scenarios"]
    assert metrics["overall_strict_success_rate"] == pytest.approx(
        expected["overall_strict_success_rate"], abs=1e-15
    )
    assert metrics["four_cell_all_pass_family_weighted"] == pytest.approx(
        expected["four_cell_all_pass_family_weighted"], abs=1e-15
    )
    assert metrics["overall_strict_ok"] == round(
        expected["overall_strict_success_rate"] * expected["num_items"]
    )
    markdown = report.read_text(encoding="utf-8")
    assert "Per-item strict correctness" in markdown
    assert "per-scenario" in markdown
    assert "R3" not in markdown
