from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "benchmark_v5_2.py"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    return subprocess.run(
        [sys.executable, "-I", str(SCRIPT), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )


def test_v52_benchmark_tool_builds_bounded_synthetic_workbench(tmp_path: Path) -> None:
    source = tmp_path / "synthetic.jsonl"
    generated = _run("generate", "--out", str(source), "--rows", "16", "--label", "unit")
    assert generated.returncode == 0, generated.stderr
    generated_payload = json.loads(generated.stdout)
    assert generated_payload["synthetic"] is True
    assert generated_payload["rows"] == 16

    html = tmp_path / "report.html"
    backend = tmp_path / "report.json"
    measured = _run(
        "run",
        "--input",
        str(source),
        "--html",
        str(html),
        "--json",
        str(backend),
    )
    assert measured.returncode == 0, measured.stderr
    report = json.loads(measured.stdout)
    assert report["synthetic"] is True
    assert report["records"] == 16
    assert report["groups_total"] == 4
    assert report["groups_displayed"] == 4
    assert report["audit_verdict"] == "consistent"
    assert report["privacy_mode"] == "responses_hidden"
    assert report["html_bytes"] > 10000
    assert len(report["html_sha256"]) == 64
    assert report["seconds"]["total"] >= 0.0
    data = json.loads(backend.read_text(encoding="utf-8"))
    assert data["experiments"][0]["synthetic_label"] == "synthetic"
    assert data["privacy"]["include_samples"] is False
    assert "verirl-data" in html.read_text(encoding="utf-8")
