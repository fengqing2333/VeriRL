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


def test_cli_eval_text_to_sql_then_diagnose_end_to_end(tmp_path: Path) -> None:
    examples_dir = EXAMPLE_PATH.parent
    tasks_path = examples_dir / "text_to_sql_tasks.jsonl"
    preds_path = examples_dir / "text_to_sql_predictions_demo.jsonl"

    eval_md = tmp_path / "sql_eval.md"
    eval_json = tmp_path / "sql_eval.json"
    rollouts_path = tmp_path / "sql_rollouts.jsonl"
    diag_md = tmp_path / "sql_diag.md"

    rc_eval = main(
        [
            "eval",
            str(preds_path),
            "--tasks",
            str(tasks_path),
            "--task",
            "text_to_sql",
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
    assert summary["task_name"] == "text_to_sql"
    assert summary["total_predictions"] == 72
    assert summary["verifier_eval_mismatch_count"] > 0
    assert summary["failure_category_counts"].get("false_positive_single_db", 0) > 0
    assert summary["failure_category_counts"].get("unsafe_sql", 0) > 0

    rc_diag = main(["diagnose", str(rollouts_path), "--out", str(diag_md)])
    assert rc_diag == 0
    diag_text = diag_md.read_text(encoding="utf-8")
    assert "# VeriRL Diagnostic Report" in diag_text
    assert "ALL_WRONG_AUX_AMPLIFICATION" in diag_text
    assert "REWARD_SUCCESS_DIVERGENCE" in diag_text
    assert "verifier_eval_mismatch" in diag_text


def test_cli_train_sft_then_grpo_then_diagnose_on_cpu(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    sft_dir = tmp_path / "sft_out"
    grpo_dir = tmp_path / "grpo_out"
    sft_cfg = tmp_path / "sft.yaml"
    grpo_cfg = tmp_path / "grpo.yaml"
    diag_md = tmp_path / "grpo_diag.md"

    sft_cfg.write_text(
        "\n".join(
            [
                "algorithm: sft",
                "seed: 7",
                "device: cpu",
                f"output_dir: {sft_dir.as_posix()}",
                "model:",
                "  name_or_path: tiny",
                "  tiny:",
                "    hidden_size: 32",
                "    num_heads: 4",
                "    num_layers: 1",
                "    max_seq_len: 512",
                "data:",
                "  source: tool_use_generated",
                "  split: train",
                "  num_groups: 2",
                "  include_counterfactuals: false",
                "  max_examples: 4",
                "training:",
                "  learning_rate: 1.0e-3",
                "  num_epochs: 1",
                "  max_steps: 2",
                "  batch_size: 2",
                "  max_seq_len: 128",
            ]
        ),
        encoding="utf-8",
    )
    assert main(["train", "--config", str(sft_cfg)]) == 0
    assert (sft_dir / "model.pt").exists()
    assert (sft_dir / "train_summary.json").exists()

    grpo_cfg.write_text(
        "\n".join(
            [
                "algorithm: grpo",
                "seed: 7",
                "device: cpu",
                f"output_dir: {grpo_dir.as_posix()}",
                "model:",
                "  name_or_path: tiny",
                f"  sft_adapter_path: {sft_dir.as_posix()}",
                "  tiny:",
                "    hidden_size: 32",
                "    num_heads: 4",
                "    num_layers: 1",
                "    max_seq_len: 512",
                "data:",
                "  source: tool_use_generated",
                "  split: train",
                "  num_groups: 2",
                "  include_counterfactuals: false",
                "  max_examples: 4",
                "verifier:",
                "  task: tool_use",
                "  recipe: R2",
                "  attach_evaluator: true",
                "training:",
                "  num_steps: 2",
                "  prompts_per_step: 2",
                "  num_generations: 2",
                "  generation_batch_size: 4",
                "  train_micro_batch_size: 2",
                "  inner_updates: 1",
                "  learning_rate: 1.0e-3",
                "  max_new_tokens: 8",
                "  max_prompt_tokens: 64",
                "  save_checkpoint: false",
            ]
        ),
        encoding="utf-8",
    )
    assert main(["train", "--config", str(grpo_cfg)]) == 0
    rollouts_path = grpo_dir / "rollouts.jsonl"
    assert rollouts_path.exists()
    assert (grpo_dir / "train_summary.json").exists()

    grpo_summary = json.loads((grpo_dir / "train_summary.json").read_text(encoding="utf-8"))
    assert grpo_summary["algorithm"] == "grpo"
    assert grpo_summary["total_steps"] == 2
    assert grpo_summary["total_rollouts"] == 8

    assert main(["diagnose", str(rollouts_path), "--out", str(diag_md)]) == 0
    assert "# VeriRL Diagnostic Report" in diag_md.read_text(encoding="utf-8")


def test_cli_train_bad_config_returns_nonzero(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("algorithm: nonexistent\n", encoding="utf-8")
    assert main(["train", "--config", str(bad_cfg)]) == 1
    assert main(["train", "--config", str(tmp_path / "missing.yaml")]) == 1


def test_cli_compare_writes_md_and_json_and_handles_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    run_a.mkdir()
    run_b.mkdir()

    (run_a / "summary.json").write_text(
        json.dumps(
            {
                "name": "RunA",
                "gen_tokens": 1000,
                "gpu_seconds": 12.0,
                "eval_in_domain": {
                    "end_to_end_success_rate": 0.5,
                    "correct_call_rate": 0.5,
                    "false_call_rate": 0.2,
                    "over_clarification_rate": 0.3,
                    "false_refusal_rate": 0.2,
                    "group_success_rate": 0.2,
                    "counterfactual_flip_rate": 0.1,
                },
                "per_prompt_in_domain": {"q1": False, "q2": True},
            }
        ),
        encoding="utf-8",
    )
    (run_b / "summary.json").write_text(
        json.dumps(
            {
                "name": "RunB",
                "gen_tokens": 1000,
                "gpu_seconds": 13.0,
                "eval_in_domain": {
                    "end_to_end_success_rate": 1.0,
                    "correct_call_rate": 1.0,
                    "false_call_rate": 0.0,
                    "over_clarification_rate": 0.0,
                    "false_refusal_rate": 0.0,
                    "group_success_rate": 1.0,
                    "counterfactual_flip_rate": 0.0,
                },
                "per_prompt_in_domain": {"q1": True, "q2": True},
            }
        ),
        encoding="utf-8",
    )

    md_out = tmp_path / "cmp.md"
    json_out = tmp_path / "cmp.json"
    rc = main(
        [
            "compare",
            str(run_a),
            str(run_b),
            "--out",
            str(md_out),
            "--json",
            str(json_out),
        ]
    )
    assert rc == 0
    assert md_out.exists() and json_out.exists()
    md = md_out.read_text(encoding="utf-8")
    assert "# VeriRL Multi-Run Comparison Report" in md
    assert "| RunA |" in md and "| RunB |" in md
    assert "+50.0%" in md

    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["baseline_name"] == "RunA"
    assert data["paired_deltas"][0]["wins"] == 1

    # Stdout mode
    rc_stdout = main(["compare", str(run_a), str(run_b)])
    assert rc_stdout == 0
    assert "# VeriRL Multi-Run Comparison Report" in capsys.readouterr().out

    # Missing path returns 1
    assert main(["compare", str(tmp_path / "does_not_exist")]) == 1


def test_cli_train_correctness_aware_grpo_yaml_on_cpu(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    grpo_dir = tmp_path / "ca_grpo_out"
    grpo_cfg = tmp_path / "ca_grpo.yaml"
    grpo_cfg.write_text(
        "\n".join(
            [
                "algorithm: grpo",
                "seed: 13",
                "device: cpu",
                f"output_dir: {grpo_dir.as_posix()}",
                "model:",
                "  name_or_path: tiny",
                "  tiny:",
                "    hidden_size: 32",
                "    num_heads: 4",
                "    num_layers: 1",
                "    max_seq_len: 512",
                "data:",
                "  source: tool_use_generated",
                "  split: train",
                "  num_groups: 2",
                "  include_counterfactuals: false",
                "  max_examples: 4",
                "verifier:",
                "  task: tool_use",
                "  recipe: R2",
                "  attach_evaluator: true",
                "training:",
                "  num_steps: 1",
                "  prompts_per_step: 2",
                "  num_generations: 2",
                "  generation_batch_size: 4",
                "  train_micro_batch_size: 2",
                "  inner_updates: 1",
                "  learning_rate: 1.0e-3",
                "  correctness_aware: true",
                "  aux_gate_all_wrong: 0.0",
                "  aux_gate_partial: 1.0",
                "  aux_gate_all_correct: 0.5",
                "  aux_advantage_weight: 0.5",
                "  max_new_tokens: 6",
                "  max_prompt_tokens: 64",
                "  save_checkpoint: false",
            ]
        ),
        encoding="utf-8",
    )
    assert main(["train", "--config", str(grpo_cfg)]) == 0
    summary = json.loads((grpo_dir / "train_summary.json").read_text(encoding="utf-8"))
    assert summary["correctness_aware"] is True
    assert summary["aux_gate_all_wrong"] == 0.0
    assert summary["aux_gate_all_correct"] == 0.5
    assert summary["aux_advantage_weight"] == 0.5
    assert summary["gen_tokens"] > 0



