"""Run the public V5.4 quickstart/gate review entry point from pytest."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from verirl import __version__

ROOT = Path(__file__).resolve().parents[1]


def test_review_v54_installed_style_matrix_from_source(tmp_path: Path) -> None:
    report = tmp_path / "review-v54.json"
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    process = subprocess.run(
        [
            sys.executable,
            "-B",
            str(ROOT / "scripts/review_v5_4.py"),
            "--python",
            sys.executable,
            "--expect-version",
            __version__,
            "--report",
            str(report),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert process.returncode == 0, process.stdout[-4000:] + "\n" + process.stderr[-2000:]
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["passed"] is True
    assert payload["identity"]["version"] == __version__
    assert payload["identity"]["module"]
    assert len(payload["checks"]) == 8
    assert all(item["passed"] for item in payload["checks"])
