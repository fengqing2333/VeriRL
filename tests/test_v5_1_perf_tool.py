from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "benchmark_v5_1.py"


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


def test_benchmark_tool_generates_explicitly_synthetic_input_and_verifies_integrity(
    tmp_path: Path,
) -> None:
    source = tmp_path / "synthetic.jsonl"
    result_path = tmp_path / "result.json"
    generated = _run("generate", "--out", str(source), "--rows", "16", "--label", "unit")
    assert generated.returncode == 0, generated.stderr
    generated_payload = json.loads(generated.stdout)
    assert generated_payload["synthetic"] is True
    assert generated_payload["rows"] == 16
    first = json.loads(source.read_text(encoding="utf-8").splitlines()[0])
    assert first["metadata"]["synthetic"] is True

    checked = _run("run", "--input", str(source), "--out", str(result_path))
    assert checked.returncode == 0, checked.stderr
    report = json.loads(result_path.read_text(encoding="utf-8"))
    assert report["synthetic"] is True
    assert report["records"] == 16
    assert report["groups"] == 4
    assert report["audit_verdict"] == "consistent"
    assert report["audit_compared_groups"] == 4
    assert report["all_wrong_aux_var_groups"] == 1
    assert len(report["report_digest_sha256"]) == 64
    assert report["seconds"]["total"] >= 0.0


def test_benchmark_generator_rejects_incomplete_groups(tmp_path: Path) -> None:
    result = _run(
        "generate", "--out", str(tmp_path / "bad.jsonl"), "--rows", "6", "--label", "unit"
    )
    assert result.returncode != 0
    assert "multiple of four" in result.stderr
