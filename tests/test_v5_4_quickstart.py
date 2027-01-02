"""V5.4 installed-style quickstart and documented gate commands."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from verirl import __version__

ROOT = Path(__file__).resolve().parents[1]


def _environment() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    return env


def _run(cwd: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "verirl.cli", *arguments],
        cwd=cwd,
        env=_environment(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def test_quickstart_generates_labelled_samples_and_three_truthful_outcomes(tmp_path: Path) -> None:
    demo = tmp_path / "demo"
    process = _run(tmp_path, "quickstart", "--out-dir", str(demo))
    assert process.returncode == 0, process.stderr
    manifest = json.loads((demo / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["synthetic"] is True
    assert manifest["version"] == __version__
    assert manifest["config"]["eps"] == 1e-4
    assert manifest["config"]["std_ddof"] == 1
    assert set(manifest["inputs"]) == {
        "math.jsonl",
        "tool_calls.jsonl",
        "small_input.clean.jsonl",
        "small_input.polluted.jsonl",
        "small_input.missing_metadata.jsonl",
        "custom_input.jsonl",
    }
    assert manifest["custom_mapping"] == "mapping.yaml"
    reports = {report["name"]: report for report in manifest["reports"]}
    assert set(reports) == {
        "math",
        "tool_calls",
        "small_clean",
        "small_polluted",
        "small_missing_metadata",
    }
    assert reports["math"]["records"] == 8 and reports["math"]["groups"] == 2
    assert reports["tool_calls"]["records"] == 8 and reports["tool_calls"]["groups"] == 2
    for name in ("math", "tool_calls", "small_clean"):
        assert reports[name]["audit_verdict"] == "consistent"
        assert reports[name]["integrity_status"] == "verified"
        assert reports[name]["gate_status"] == "passed"
        assert reports[name]["gate_exit_code"] == 0
    assert reports["small_polluted"]["audit_verdict"] == "inconsistent"
    assert reports["small_polluted"]["integrity_status"] == "verified"
    assert reports["small_polluted"]["gate_status"] == "failed"
    assert reports["small_polluted"]["gate_exit_code"] == 10
    assert reports["small_missing_metadata"]["audit_verdict"] == "consistent"
    assert reports["small_missing_metadata"]["integrity_status"] == "unknown"
    assert reports["small_missing_metadata"]["gate_status"] == "failed"
    assert reports["small_missing_metadata"]["gate_exit_code"] == 12

    for report in reports.values():
        backend = json.loads((demo / report["json"]).read_text(encoding="utf-8"))
        html = (demo / report["html"]).read_text(encoding="utf-8")
        assert backend["synthetic_label"] == "synthetic"
        assert backend["gates"]["status"] == report["gate_status"]
        assert backend["gates"]["exit_code"] == report["gate_exit_code"]
        assert backend["integrity"]["status"] == report["integrity_status"]
        assert '"gates"' in html
        assert str(tmp_path) not in html
        assert "synthetic-run" not in html
        assert "synthetic-quickstart" not in html

    math = json.loads((demo / "math.json").read_text(encoding="utf-8"))
    assert math["group_stats"]["all_wrong_aux_var_groups"] == 1
    assert math["group_stats"]["effective_contrast_groups"] == 1
    tool = json.loads((demo / "tool_calls.json").read_text(encoding="utf-8"))
    assert tool["group_stats"]["all_wrong_aux_var_groups"] == 1
    assert tool["group_stats"]["effective_contrast_groups"] == 1
    tools = [candidate for group in tool["groups"] for candidate in group["candidates"]]
    assert {candidate["action_type"] for candidate in tools} >= {"call", "clarify", "refuse"}

    polluted = json.loads((demo / "small_polluted.json").read_text(encoding="utf-8"))
    candidate = polluted["groups"][0]["candidates"][0]
    assert candidate["logged_advantage"] == 9.0
    assert candidate["confirmed_inconsistent"] is True
    assert candidate["source_file"] == "small_input.polluted.jsonl"
    assert candidate["source_line"] == 1
    assert polluted["gates"]["reasons"] == ["audit_inconsistent"]

    missing = json.loads((demo / "small_missing_metadata.json").read_text(encoding="utf-8"))
    assert missing["gates"]["reasons"] == ["integrity_unknown"]
    assert "group_size_missing" in missing["integrity"]["reasons"]
    assert "run_identity_missing" in missing["integrity"]["reasons"]
    assert missing["groups"][0]["candidates"][0]["source_line"] == 1
    landing = (demo / "index.html").read_text(encoding="utf-8")
    assert "VeriRL V5.4 synthetic quickstart" in landing
    assert "http://" not in landing and "https://" not in landing
    assert (demo / "QUICKSTART.md").is_file()


def test_quickstart_refuses_nonempty_targets_and_preserves_existing_bytes(tmp_path: Path) -> None:
    target = tmp_path / "existing"
    target.mkdir()
    sentinel = target / "notes.txt"
    sentinel.write_text("keep me", encoding="utf-8")
    original = hashlib.sha256(sentinel.read_bytes()).hexdigest()
    process = _run(tmp_path, "quickstart", "--out-dir", str(target))
    assert process.returncode == 2
    assert "never overwrites" in process.stderr
    assert hashlib.sha256(sentinel.read_bytes()).hexdigest() == original
    assert sorted(path.name for path in target.iterdir()) == ["notes.txt"]

    file_target = tmp_path / "not-a-directory"
    file_target.write_text("x", encoding="utf-8")
    process = _run(tmp_path, "quickstart", "--out-dir", str(file_target))
    assert process.returncode == 2
    assert "must name a directory" in process.stderr
    assert file_target.read_text(encoding="utf-8") == "x"


def test_documented_gate_commands_work_without_repository_cwd(tmp_path: Path) -> None:
    demo = tmp_path / "demo"
    generated = _run(tmp_path, "quickstart", "--out-dir", str(demo))
    assert generated.returncode == 0, generated.stderr
    cases = [
        ("small_input.clean.jsonl", ["--fail-on", "inconsistent", "--strict-integrity"], 0),
        ("small_input.polluted.jsonl", ["--fail-on", "inconsistent"], 10),
        ("small_input.missing_metadata.jsonl", ["--strict-integrity"], 12),
    ]
    for input_name, flags, expected in cases:
        stem = input_name.removesuffix(".jsonl")
        html = demo / f"{stem}_recheck.html"
        backend = demo / f"{stem}_recheck.json"
        process = _run(
            tmp_path,
            "stream",
            str(demo / input_name),
            "--out",
            str(html),
            "--json",
            str(backend),
            "--eps",
            "0.0001",
            "--std-ddof",
            "1",
            *flags,
        )
        assert process.returncode == expected, (input_name, process.stdout, process.stderr)
        assert html.is_file() and backend.is_file()
        payload = json.loads(backend.read_text(encoding="utf-8"))
        assert payload["gates"]["exit_code"] == expected
        assert payload["gates"]["status"] == ("passed" if expected == 0 else "failed")
        assert "integrity" in payload


def test_documented_generic_mapping_example_runs_in_clean_directory(tmp_path: Path) -> None:
    demo = tmp_path / "verirl-demo"
    generated = _run(tmp_path, "quickstart", "--out-dir", str(demo))
    assert generated.returncode == 0, generated.stderr
    converted = _run(
        demo,
        "convert",
        "custom_input.jsonl",
        "--adapter",
        "generic",
        "--mapping",
        "mapping.yaml",
        "--out",
        "custom_rollouts.jsonl",
    )
    assert converted.returncode == 0, converted.stderr
    assert (demo / "custom_rollouts.jsonl").is_file()
    stream = _run(
        demo,
        "stream",
        "custom_rollouts.jsonl",
        "--out",
        "custom.html",
        "--json",
        "custom.json",
        "--eps",
        "0.0001",
        "--std-ddof",
        "1",
        "--fail-on",
        "inconsistent",
    )
    assert stream.returncode == 0, (stream.stdout, stream.stderr)
    payload = json.loads((demo / "custom.json").read_text(encoding="utf-8"))
    assert payload["total_records"] == 4 and payload["total_groups"] == 1
    assert payload["audit"]["verdict"] == "consistent"
    assert payload["audit"]["passed"] is False
    assert payload["integrity"]["status"] == "unknown"
    assert "run_identity_missing" in payload["integrity"]["reasons"]
    assert payload["gates"]["status"] == "passed"
    assert payload["gates"]["exit_code"] == 0
