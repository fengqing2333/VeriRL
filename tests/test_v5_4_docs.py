"""V5.4 public documentation, case study, static demo and sample consistency."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path

from verirl import __version__

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "examples/v5_4_grpo_case_recomputation.json"
DEMO = ROOT / "examples/v5_4_demo.json"


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_grpo_case_json_is_independently_reproducible_and_matches_citations(
    tmp_path: Path,
) -> None:
    payload = _json(CASE)
    output = tmp_path / "case.json"
    process = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/recompute_v5_4_grpo_case.py"),
            "--rollouts",
            str(ROOT / "examples/v5_1_trl_math_100g_rollouts.jsonl"),
            "--manifest",
            str(ROOT / "examples/v5_1_trl_math_100g_manifest.json"),
            "--out",
            str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert process.returncode == 0, process.stderr
    assert output.read_text(encoding="utf-8") == CASE.read_text(encoding="utf-8")
    summary = payload["summary"]
    assert payload["evidence_class"] == "real_training_log_recomputation"
    assert payload["synthetic"] is False
    assert payload["uses_verirl_aggregation"] is False
    assert payload["source"]["model"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert payload["source"]["trainer"] == "0.29.1"
    assert payload["source"]["independent_eval_success_labels"] == 0
    assert summary["records"] == 400 and summary["groups"] == 100
    assert summary["steps"] == 25
    assert summary["all_wrong_aux_var_groups"] == 3
    assert summary["total_abs_advantage"] == 52.84081359055025
    assert summary["all_wrong_abs_advantage"] == 9.456907113685784
    assert summary["aux_advantage_ratio"] == 0.17896974840253033
    assert summary["scaled_01x_aux_weight"] == 0.1
    assert summary["scaled_total_abs_advantage"] == 52.776554177187066
    assert summary["scaled_all_wrong_abs_advantage"] == 9.392647700322609
    assert summary["scaled_01x_aux_advantage_ratio"] == 0.17797008248754953
    assert summary["recorded_ratio_max_abs_difference"] == 0.0
    assert math.isclose(
        summary["all_wrong_abs_advantage"] / summary["total_abs_advantage"],
        summary["aux_advantage_ratio"],
        rel_tol=0,
        abs_tol=1e-15,
    )
    assert math.isclose(
        summary["scaled_all_wrong_abs_advantage"] / summary["scaled_total_abs_advantage"],
        summary["scaled_01x_aux_advantage_ratio"],
        rel_tol=0,
        abs_tol=1e-15,
    )
    assert summary["logged_advantage_max_abs_deviation"] == 3.373308410381526e-08
    assert len(payload["groups"]) == 100
    assert len(payload["all_wrong_aux_variance_groups"]) == 3
    assert {item["step"] for item in payload["all_wrong_aux_variance_groups"]} == {
        6,
        15,
        22,
    }
    assert math.isclose(
        math.fsum(group["total_abs_advantage"] for group in payload["groups"]),
        summary["total_abs_advantage"],
        rel_tol=0,
        abs_tol=1e-12,
    )
    m094 = payload["m094"]
    assert (m094["step"], m094["group_id"]) == (22, "gen_b00021_g0001")
    assert m094["source_lines"] == [341, 342, 343, 344]
    assert m094["total_rewards"] == [0.0, 0.25, 0.25, 0.0]
    assert m094["mean_total_reward"] == 0.125
    assert m094["sample_std_total_reward"] == 0.14433756729740643
    assert m094["denominator_std_plus_eps"] == 0.14443756729740642
    assert m094["recomputed_advantages"] == [
        -0.865425819188832,
        0.865425819188832,
        0.865425819188832,
        -0.865425819188832,
    ]
    assert m094["logged_advantages"] == [
        -0.8654258251190186,
        0.8654258251190186,
        0.8654258251190186,
        -0.8654258251190186,
    ]
    assert max(m094["abs_deviations"]) == 5.930186564029327e-09
    assert m094["scaled_total_rewards"] == [0.0, 0.025, 0.025, 0.0]
    assert m094["scaled_total_abs_advantage"] == 3.440266747941656
    assert m094["total_abs_advantage"] == 3.461703276755328

    document = (ROOT / "docs/V5_4_GRPO_CASE_ANALYSIS.md").read_text(encoding="utf-8")
    for required in (
        "9.456907113685784",
        "52.84081359055025",
        "0.17896974840253033",
        "17.9%",
        "9.392647700322609",
        "52.776554177187066",
        "0.17797008248754953",
        "17.8%",
        "400 rows / 100 complete groups / 25 steps",
        "3/100",
        "0.14433756729740643",
        "0.14443756729740642",
        "±0.865425819188832",
        "not gradient contributions",
        "No independent held-out",
        "offline hypothetical re-computation",
        "scripts/recompute_v5_4_grpo_case.py",
    ):
        assert required in document, required
    assert "17.9%" in (ROOT / "README.md").read_text(encoding="utf-8")
    assert "17.9%" in (ROOT / "README.zh-CN.md").read_text(encoding="utf-8")


def test_readmes_have_user_first_scope_and_no_broken_local_links() -> None:
    english = (ROOT / "README.md").read_text(encoding="utf-8")
    chinese = (ROOT / "README.zh-CN.md").read_text(encoding="utf-8")
    first_en = "\n".join(english.splitlines()[:80])
    first_zh = "\n".join(chinese.splitlines()[:80])
    for required in (
        "Applicable logs",
        "Questions it answers",
        "Minimum input",
        "Limits",
        "The pipeline",
    ):
        assert required in first_en, required
    for required in ("适用日志", "能回答", "最小输入", "局限", "处理链"):
        assert required in first_zh, required
    assert "v5.4.0" in first_en and "local candidate" in first_en
    assert "not published to PyPI" in first_en
    assert "v5.4.0" in first_zh and "本地候选版" in first_zh
    assert "未发布到 PyPI" in first_zh
    for field in (
        "step",
        "prompt_id",
        "group_id",
        "completion_id",
        "task_reward",
        "aux_rewards",
        "total_reward",
        "logged_advantage",
    ):
        assert f"`{field}`" in first_en
        assert f"`{field}`" in first_zh
    for name, text in (("README.md", english), ("README.zh-CN.md", chinese)):
        for target in re.findall(r"\]\(([^)]+)\)", text):
            if target.startswith("#") or target.startswith("http") or target.startswith("mailto:"):
                continue
            clean = target.split("#", 1)[0]
            assert (ROOT / clean).resolve().exists(), (name, target)


def test_committed_quickstart_examples_are_current_and_private_safe() -> None:
    manifest = _json(ROOT / "examples/v5_4/manifest.json")
    assert manifest["synthetic"] is True
    assert manifest["version"] == __version__
    assert len(manifest["reports"]) == 5
    assert "custom_input.jsonl" in manifest["inputs"]
    expected = {
        "math": ("consistent", "verified", "passed", 0),
        "tool_calls": ("consistent", "verified", "passed", 0),
        "small_clean": ("consistent", "verified", "passed", 0),
        "small_polluted": ("inconsistent", "verified", "failed", 10),
        "small_missing_metadata": ("consistent", "unknown", "failed", 12),
    }
    for report in manifest["reports"]:
        backend = _json(ROOT / "examples/v5_4" / report["json"])
        assert (
            backend["audit"]["verdict"],
            backend["integrity"]["status"],
            backend["gates"]["status"],
            backend["gates"]["exit_code"],
        ) == expected[report["name"]]
        assert backend["synthetic_label"] == "synthetic"
        assert backend["version"] == __version__
        assert backend["integrity"]["status"] == report["integrity_status"]
    for path in (ROOT / "examples/v5_4").iterdir():
        if path.is_file() and path.suffix in {".html", ".json", ".md", ".jsonl", ".yaml"}:
            text = path.read_text(encoding="utf-8")
            for marker in ("C:/Users", "C:\\\\Users", "D:/Projects", "D:\\\\Projects"):
                assert marker not in text, (path.name, marker)
    assert (ROOT / "examples/v5_4/README.md").is_file()


def test_static_demo_is_synthetic_offline_and_contains_no_private_paths() -> None:
    payload = _json(DEMO)
    assert payload["synthetic_label"] == "synthetic"
    assert payload["version"] == __version__
    assert payload["total_records"] == 16 and payload["total_groups"] == 4
    assert payload["audit"]["verdict"] == "consistent"
    assert payload["integrity"]["status"] == "verified"
    assert payload["gates"]["status"] == "passed"
    assert payload["privacy"]["include_samples"] is True
    assert payload["group_stats"]["all_wrong_aux_var_groups"] == 1
    assert payload["group_stats"]["effective_contrast_groups"] == 1
    html = (ROOT / "examples/v5_4_demo.html").read_text(encoding="utf-8")
    assert "VeriRL V5.4 synthetic offline demo" in html
    assert '<script id="verirl-stream-data" type="application/json">' in html
    for marker in ("C:/Users", "C:\\\\Users", "D:/Projects", "D:\\\\Projects"):
        assert marker not in html
    for external in ("<script src=", '<link rel="stylesheet"', '<img src="http'):
        assert external not in html
    source = [
        json.loads(line)
        for line in (ROOT / "examples/v5_4_demo_source_synthetic.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(source) == 16
    assert all(row["metadata"]["synthetic"] is True for row in source)
    assert any("<img src=x onerror=window.__pwned=1>" in row["completion"] for row in source)
    notes = (ROOT / "docs/V5_4_DEMO.md").read_text(encoding="utf-8")
    assert "21/21 checks" in notes
    assert "0 external requests" in notes
    assert "examples/v5_4_demo.html" in notes
