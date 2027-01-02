"""CPU-only unit tests for V3 smoke runner, cross-scale checks, and V3.2 export helpers."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import export_v3_results_and_figures as exp_v3  # noqa: E402
import run_v3_cross_scale as cs_v3  # noqa: E402
import smoke_v3_cpu  # noqa: E402


def test_smoke_v3_cpu_exports_sanitized_sample(tmp_path: Path) -> None:
    out_dir = tmp_path / "v3_sample"
    res = smoke_v3_cpu.run_cpu_smoke(export_sample_dir=out_dir)
    assert res["smoke_ok"] is True
    assert res["paired_strict_pass"] == 1.0
    assert res["refusal_strict_rate"] == 1.0
    assert res["independent_audit_diff"] == 0.0
    if importlib.util.find_spec("torch") is not None:
        assert res["two_step_grpo_checked"] is True
    assert (out_dir / "sample_tasks.jsonl").exists()
    assert (out_dir / "sample_refusals.jsonl").exists()
    assert (out_dir / "sample_gold_preds.jsonl").exists()
    assert (out_dir / "sample_refusal_preds.jsonl").exists()
    assert (out_dir / "README.md").exists()
    rows = [
        json.loads(line)
        for line in (out_dir / "sample_tasks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 12
    assert all(r["metadata"]["synthetic"] is True for r in rows)


def test_hierarchical_contrast_sign_and_reproducibility() -> None:
    fams = {f"g{i}": f"fam{i % 2}" for i in range(6)}
    arm_a = [{g: {"paired": 0.50} for g in fams} for _ in range(3)]
    arm_b = [{g: {"paired": 0.75} for g in fams} for _ in range(3)]
    c1 = exp_v3._hierarchical_contrast(arm_a, arm_b, fams, "paired", num_boot=200, seed=42)
    c2 = exp_v3._hierarchical_contrast(arm_a, arm_b, fams, "paired", num_boot=200, seed=42)
    assert c1 == c2
    assert abs(c1["point_diff_b_minus_a"] - 0.25) < 1e-12
    assert c1["hierarchical_95ci"] == [0.25, 0.25]


def test_refusal_template_bootstrap_and_guardrail_verdicts() -> None:
    a_rows = [{f"t{i}": 0.90 for i in range(4)} for _ in range(3)]
    b_rows = [{f"t{i}": 0.95 for i in range(4)} for _ in range(3)]
    rb = exp_v3._refusal_template_bootstrap(a_rows, b_rows, num_boot=200, seed=7)
    assert abs(rb["point_diff_b_minus_a"] - 0.05) < 1e-12
    assert rb["num_template_clusters"] == 4

    assert exp_v3._guardrail_verdict("primary_superiority", [0.01, 0.08]) == "supported"
    assert exp_v3._guardrail_verdict("primary_superiority", [-0.08, -0.01]) == "adverse"
    assert exp_v3._guardrail_verdict("primary_superiority", [-0.02, 0.05]) == "inconclusive"
    assert (
        exp_v3._guardrail_verdict("adverse_error", [-0.05, 0.015], tol=0.02)
        == "non_inferiority_supported"
    )
    assert exp_v3._guardrail_verdict("adverse_error", [0.03, 0.09], tol=0.02) == "violated"
    assert exp_v3._guardrail_verdict("adverse_error", [-0.01, 0.04], tol=0.02) == "inconclusive"
    assert (
        exp_v3._guardrail_verdict("success_guardrail", [-0.015, 0.04], tol=0.02)
        == "non_inferiority_supported"
    )
    assert exp_v3._guardrail_verdict("success_guardrail", [-0.08, -0.03], tol=0.02) == "violated"
    assert exp_v3._guardrail_verdict("success_guardrail", [-0.04, 0.01], tol=0.02) == "inconclusive"


def test_export_rejects_unexpected_bfcl_tag_and_missing_arms() -> None:
    with pytest.raises(ValueError, match="Unexpected BFCL run tag"):
        exp_v3._classify_bfcl_arm_tag("mystery_arm_seed107")
    with pytest.raises(ValueError, match="missing arms"):
        exp_v3._aggregate_bfcl_results({"sft_seed107": {"simple": {}, "irrelevance": {}}})


def test_cross_scale_input_validation_rejects_missing_model_and_manifest(tmp_path: Path) -> None:
    missing_model = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError, match="Local model directory does not exist"):
        cs_v3._resolve_and_validate_inputs(str(missing_model), tmp_path, allow_hf_id=False)

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Frozen data manifest missing"):
        cs_v3._resolve_and_validate_inputs(str(model_dir), tmp_path, allow_hf_id=False)
