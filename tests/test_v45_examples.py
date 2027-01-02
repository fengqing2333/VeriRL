from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from verirl.cli import main

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def test_synthetic_example_convert_then_diagnose_with_telemetry(tmp_path: Path) -> None:
    standardized = tmp_path / "rollouts.jsonl"
    conversion_report = tmp_path / "conversion.json"
    diagnostic_json = tmp_path / "diagnostic.json"
    diagnostic_md = tmp_path / "diagnostic.md"
    assert (
        main(
            [
                "convert",
                str(EXAMPLES / "v45_trl_batch_synthetic.jsonl"),
                "--adapter",
                "trl",
                "--task-reward-key",
                "answer_score",
                "--num-generations",
                "2",
                "--out",
                str(standardized),
                "--conversion-report",
                str(conversion_report),
            ]
        )
        == 0
    )
    conversion = json.loads(conversion_report.read_text(encoding="utf-8"))
    assert conversion["converted_records"] == 8
    assert conversion["skipped_records"] == 0
    assert conversion["task_reward_key"] == "answer_score"
    assert (
        main(
            [
                "diagnose",
                str(standardized),
                "--out",
                str(diagnostic_md),
                "--json",
                str(diagnostic_json),
            ]
        )
        == 0
    )
    report = json.loads(diagnostic_json.read_text(encoding="utf-8"))
    assert report["total_records"] == 8
    assert report["num_steps"] == 4
    assert report["data_quality"]["group_metrics_available"] is True
    assert report["group_stats"]["all_wrong_aux_var_groups"] == 1
    telemetry = report["training_telemetry"]
    assert len(telemetry["per_step"]) == 4
    assert telemetry["per_step"][3]["entropy_mean"] is None
    assert telemetry["per_step"][3]["entropy_count"] == 0
    assert telemetry["per_step"][0]["kl_mean"] == 0.0
    trends = {row["metric"]: row for row in telemetry["trends"]}
    assert trends["clip_frac"]["observed_points"] == 2
    assert trends["clip_frac"]["available"] is True

    audit_json = tmp_path / "independent_audit.json"
    audit = subprocess.run(
        [
            sys.executable,
            "-B",
            str(ROOT / "scripts" / "audit_v45_independent.py"),
            "--rollouts",
            str(standardized),
            "--diagnostic-report",
            str(diagnostic_json),
            "--out-json",
            str(audit_json),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert audit.returncode == 0, audit.stderr + audit.stdout
    assert json.loads(audit_json.read_text(encoding="utf-8"))["passed"] is True


def test_synthetic_example_eval_then_compare_is_locatable_and_valid(tmp_path: Path) -> None:
    tasks = EXAMPLES / "v45_v4_small_tasks.jsonl"
    baseline = EXAMPLES / "v45_v4_small_baseline_preds.jsonl"
    candidate = EXAMPLES / "v45_v4_small_candidate_preds.jsonl"
    base_eval = tmp_path / "base_eval.json"
    candidate_eval = tmp_path / "candidate_eval.json"
    for preds, output in ((baseline, base_eval), (candidate, candidate_eval)):
        assert (
            main(
                [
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
                ]
            )
            == 0
        )
    baseline_metrics = json.loads(base_eval.read_text(encoding="utf-8"))["plugin_metrics"]
    candidate_metrics = json.loads(candidate_eval.read_text(encoding="utf-8"))[
        "plugin_metrics"
    ]
    assert baseline_metrics["overall_strict_success_rate"] == 1.0
    assert baseline_metrics["four_cell_all_pass_flat"] == 1.0
    assert candidate_metrics["overall_strict_success_rate"] < 1.0
    assert candidate_metrics["four_cell_all_pass_flat"] < 1.0

    report_json = tmp_path / "policy.json"
    report_md = tmp_path / "policy.md"
    assert (
        main(
            [
                "compare",
                str(baseline),
                str(candidate),
                "--analysis",
                "policy",
                "--tasks",
                str(tasks),
                "--task",
                "tool_use_v4",
                "--dataset",
                "v45_v4_small_synthetic",
                "--bootstrap",
                "100",
                "--bootstrap-seed",
                "7",
                "--out",
                str(report_md),
                "--json",
                str(report_json),
            ]
        )
        == 0
    )
    policy = json.loads(report_json.read_text(encoding="utf-8"))
    assert policy["overall"]["pairs"] == 18
    assert policy["overall"]["baseline_correct"] == 18
    assert policy["overall"]["candidate_correct"] == 16
    assert policy["overall"]["losses"] == 2
    assert policy["overall"]["gains"] == 0
    assert policy["identity_validation"]["reference_ids_compared"] == 18
    assert policy["representative_samples"]
    assert all("prompt" not in row["candidate"] for row in policy["representative_samples"])
    assert "Per-item" not in report_md.read_text(encoding="utf-8")
