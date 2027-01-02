from __future__ import annotations

import json
from pathlib import Path

import pytest

from verirl.cli import main
from verirl.diagnostics import (
    AdvantageAuditConfig,
    analyze_rollouts,
    audit_logged_advantages,
)
from verirl.schema import load_rollouts

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def test_real_trl_export_runs_through_installable_workflow(tmp_path: Path) -> None:
    canonical = tmp_path / "rollouts.jsonl"
    conversion = tmp_path / "conversion.json"
    audit_json = tmp_path / "audit.json"
    audit_md = tmp_path / "audit.md"
    diagnostic_json = tmp_path / "diagnostic.json"
    diagnostic_md = tmp_path / "diagnostic.md"
    assert (
        main(
            [
                "convert",
                str(EXAMPLES / "v5_trl_math_native.jsonl"),
                "--adapter",
                "trl-native",
                "--task-reward-key",
                "task_score",
                "--num-generations",
                "4",
                "--aux-reward-weight",
                "format_score=0.25",
                "--trainer-version",
                "0.29.1",
                "--out",
                str(canonical),
                "--conversion-report",
                str(conversion),
            ]
        )
        == 0
    )
    conversion_data = json.loads(conversion.read_text(encoding="utf-8"))
    assert conversion_data["source_records"] == 80
    assert conversion_data["converted_records"] == 80
    assert conversion_data["task_reward_key"] == "task_score"
    assert {warning["code"] for warning in conversion_data["warnings"]} == {
        "NATIVE_GROUPING_FROM_ORDER",
        "NATIVE_TRUNCATION_NOT_RECORDED",
        "NATIVE_TOKEN_COUNT_ESTIMATED",
    }
    records = load_rollouts(canonical)
    assert len(records) == 80
    assert len({(record.step, record.group_id) for record in records}) == 20
    assert all(record.group_size == 4 for record in records)
    assert all(record.logged_advantage is not None for record in records)
    assert all(record.metadata["native_trainer"]["version"] == "0.29.1" for record in records)

    assert (
        main(
            [
                "audit-advantages",
                str(canonical),
                "--eps",
                "0.0001",
                "--std-ddof",
                "1",
                "--tolerance",
                "0.00001",
                "--out",
                str(audit_md),
                "--json",
                str(audit_json),
            ]
        )
        == 0
    )
    audit = audit_logged_advantages(
        records,
        AdvantageAuditConfig(eps=0.0001, std_ddof=1, tolerance=0.00001),
    )
    assert audit.passed is True
    assert audit.compared_groups == 20
    assert audit.max_abs_deviation == json.loads(
        audit_json.read_text(encoding="utf-8")
    )["max_abs_deviation"]
    assert audit.max_abs_deviation is not None
    assert audit.max_abs_deviation < 1e-6
    assert "s00001_g0000" in audit_md.read_text(encoding="utf-8")

    assert (
        main(
            [
                "diagnose",
                str(canonical),
                "--eps",
                "0.0001",
                "--std-ddof",
                "1",
                "--json",
                str(diagnostic_json),
                "--out",
                str(diagnostic_md),
            ]
        )
        == 0
    )
    diagnostic = json.loads(diagnostic_json.read_text(encoding="utf-8"))
    assert diagnostic["group_stats"]["total_groups"] == 20
    assert diagnostic["group_stats"]["all_wrong_aux_var_groups"] == 0
    assert len(diagnostic["group_index"]) == 20
    assert diagnostic["group_index"][0]["source_lines"] == [1, 2, 3, 4]
    assert {issue["code"] for issue in diagnostic["data_quality"]["issues"]} >= {
        "COMPLETION_TOKENS_ESTIMATED",
        "NATIVE_TRUNCATION_NOT_RECORDED",
        "GROUPING_FROM_NATIVE_ROW_ORDER",
        "INDEPENDENT_EVAL_UNAVAILABLE",
    }
    assert "s00001_g0000" in diagnostic_md.read_text(encoding="utf-8")
    assert "N/A (0/0)" in diagnostic_md.read_text(encoding="utf-8")


def test_second_field_named_qa_log_supports_conversion_and_advantage_audit(
    tmp_path: Path,
) -> None:
    canonical = tmp_path / "rollouts.jsonl"
    assert (
        main(
            [
                "convert",
                str(EXAMPLES / "v5_generic_qa_synthetic.jsonl"),
                "--adapter",
                "generic",
                "--mapping",
                str(EXAMPLES / "v5_generic_qa_mapping.yaml"),
                "--out",
                str(canonical),
            ]
        )
        == 0
    )
    records = load_rollouts(canonical)
    assert len(records) == 24
    assert all(record.metadata["synthetic"] is True for record in records)
    assert all(record.aux_weights == {"style": 0.2} for record in records)
    audit = audit_logged_advantages(
        records,
        AdvantageAuditConfig(eps=0.0001, std_ddof=1, tolerance=1e-12),
    )
    assert audit.passed is True
    assert audit.compared_groups == 6
    assert audit.max_abs_deviation == pytest.approx(0.0, abs=1e-15)
    report = analyze_rollouts(records)
    assert report.group_stats is not None
    assert report.group_stats.all_wrong_aux_var_groups >= 1
