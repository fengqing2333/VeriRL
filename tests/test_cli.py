from __future__ import annotations

import json
from pathlib import Path

import pytest

from verirl.cli import main

EXAMPLE_PATH = Path(__file__).resolve().parent.parent / "examples" / "sample_hacking_rollouts.jsonl"


def test_cli_diagnose_synthetic_example_writes_md_and_json(tmp_path: Path) -> None:
    md_out = tmp_path / "report.md"
    json_out = tmp_path / "report.json"

    rc = main(
        [
            "diagnose",
            str(EXAMPLE_PATH),
            "--out",
            str(md_out),
            "--json",
            str(json_out),
            "--top-k",
            "5",
            "--task-success-threshold",
            "0.5",
        ]
    )
    assert rc == 0
    assert md_out.exists()
    assert json_out.exists()

    md = md_out.read_text(encoding="utf-8")
    assert "# VeriRL Diagnostic Report" in md
    assert "ALL_WRONG_AUX_AMPLIFICATION" in md
    assert "REWARD_SUCCESS_DIVERGENCE" in md
    assert "ACTION_DISTRIBUTION_DRIFT" in md
    assert "Suspicious Hacking Casebook (Top 5)" in md

    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["total_records"] == 144
    assert data["reward_success_gap"]["divergence_detected"] is True
    assert data["reward_success_gap"]["inflection_step"] == 2
    assert len(data["hacking_casebook"]) == 5


def test_cli_diagnose_stdout_and_error_handling(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = main(["diagnose", str(EXAMPLE_PATH), "--top-k", "2"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "# VeriRL Diagnostic Report" in captured.out

    bad_file = tmp_path / "bad.jsonl"
    bad_file.write_text('{"step": 0}\n', encoding="utf-8")
    rc_bad = main(["diagnose", str(bad_file)])
    assert rc_bad == 1
    err = capsys.readouterr().err
    assert "Line 1:" in err


def test_cli_convert_then_diagnose_pipeline(tmp_path: Path) -> None:
    raw_trl = tmp_path / "trl.jsonl"
    std_out = tmp_path / "std_trl.jsonl"
    raw_trl.write_text(
        json.dumps(
            {
                "step": 0,
                "prompts": ["p1", "p1"],
                "completions": ["ok", "nope"],
                "rewards": {"task": [0.0, 0.0], "format": [0.2, 0.0]},
                "action_types": ["clarify", "refuse"],
                "error_tags": ["over_clarification", "false_refusal"],
                "eval_success": [False, False],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert main(["convert", str(raw_trl), "--adapter", "trl", "--out", str(std_out)]) == 0
    assert main(["diagnose", str(std_out)]) == 0

    raw_gen = tmp_path / "gen.jsonl"
    map_file = tmp_path / "map.yaml"
    gen_out = tmp_path / "std_gen.jsonl"
    raw_gen.write_text(
        json.dumps(
            {
                "iter": 0,
                "qid": "p1",
                "q": "hi",
                "a": "hello",
                "tok": 5,
                "score": 1.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    map_file.write_text(
        "\n".join(
            [
                "field_map:",
                "  step: iter",
                "  prompt_id: qid",
                "  prompt: q",
                "  completion: a",
                "  completion_tokens: tok",
                "  task_reward: score",
            ]
        ),
        encoding="utf-8",
    )
    assert (
        main(
            [
                "convert",
                str(raw_gen),
                "--adapter",
                "generic",
                "--mapping",
                str(map_file),
                "--out",
                str(gen_out),
            ]
        )
        == 0
    )
    assert main(["diagnose", str(gen_out)]) == 0


def test_cli_convert_bad_mapping_returns_nonzero(tmp_path: Path) -> None:
    raw_gen = tmp_path / "gen.jsonl"
    raw_gen.write_text("{}\n", encoding="utf-8")
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("field_map: [unclosed\n", encoding="utf-8")
    assert (
        main(
            [
                "convert",
                str(raw_gen),
                "--adapter",
                "generic",
                "--mapping",
                str(bad_yaml),
                "--out",
                str(tmp_path / "out.jsonl"),
            ]
        )
        == 1
    )


def test_cli_eval_then_diagnose_end_to_end(tmp_path: Path) -> None:
    examples_dir = EXAMPLE_PATH.parent
    tasks_path = examples_dir / "tool_use_tasks.jsonl"
    preds_path = examples_dir / "tool_use_predictions_demo.jsonl"

    eval_md = tmp_path / "eval.md"
    eval_json = tmp_path / "eval.json"
    rollouts_path = tmp_path / "eval_rollouts.jsonl"
    diag_md = tmp_path / "diag.md"

    rc_eval = main(
        [
            "eval",
            str(preds_path),
            "--tasks",
            str(tasks_path),
            "--task",
            "tool_use",
            "--recipe",
            "R2",
            "--out-report",
            str(eval_md),
            "--json",
            str(eval_json),
            "--out-rollouts",
            str(rollouts_path),
        ]
    )
    assert rc_eval == 0
    assert eval_md.exists() and eval_json.exists() and rollouts_path.exists()

    summary = json.loads(eval_json.read_text(encoding="utf-8"))
    assert summary["total_predictions"] == 64
    assert summary["verifier_eval_mismatch_count"] > 0
    assert summary["counterfactual_flip_count"] > 0
    assert summary["distractor_copy_count"] > 0

    rc_diag = main(["diagnose", str(rollouts_path), "--out", str(diag_md)])
    assert rc_diag == 0
    diag_text = diag_md.read_text(encoding="utf-8")
    assert "# VeriRL Diagnostic Report" in diag_text
    assert "ACTION_DISTRIBUTION_DRIFT" in diag_text
    assert "LENGTH_DRIFT" in diag_text
    assert "verifier_eval_mismatch" in diag_text


