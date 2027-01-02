"""Independent V5.3.1 integrity and CI-gate review against an explicit target.

This script has no VeriRL import.  It writes its own synthetic fixtures in a
system temporary directory, drives either an explicit installed CLI or
``python -m verirl.cli``, and records the actual imported package location.
It never reads ``.local`` or ``runs`` and never uses the network.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, default=None, help="Explicit installed verirl CLI.")
    parser.add_argument(
        "--python",
        type=Path,
        default=Path(sys.executable),
        help="Python used for the import probe and, without --cli, python -m verirl.cli.",
    )
    parser.add_argument("--expect-version", default=None)
    parser.add_argument("--report", type=Path, default=None)
    return parser.parse_args()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _environment() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env.pop("PYTHONPATH", None)
    return env


def _record(
    *,
    step: int,
    group: str,
    candidate: int,
    total: float,
    logged: float | None,
    group_size: int | None = 4,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "step": step,
        "prompt_id": f"prompt-{group}",
        "group_id": group,
        "completion_id": f"candidate-{candidate}",
        "prompt": "synthetic prompt; not private evidence",
        "completion": "synthetic completion; not private evidence",
        "completion_tokens": 3,
        "task_reward": 0.0,
        "aux_rewards": {"style": total},
        "total_reward": total,
        "action_type": "answer",
        "error_tag": "none",
        "eval_success": None,
        "logged_advantage": logged,
        "group_size": group_size,
        "source_line": candidate + 1,
        "source_fields": {},
        "truncated": False,
        "metadata": {"synthetic": True, **(metadata or {})},
    }


def _meta(
    *,
    shard_index: int | None = 0,
    shard_count: int | None = 1,
    run_id: str | None = "run-a",
    fingerprint: str | None = "cfg-a",
) -> dict[str, Any]:
    result: dict[str, Any] = {"synthetic": True}
    if shard_index is not None:
        result["shard_index"] = shard_index
    if shard_count is not None:
        result["shard_count"] = shard_count
    if run_id is not None:
        result["run_id"] = run_id
    if fingerprint is not None:
        result["run_config_fingerprint"] = fingerprint
    return result


def _advantages(values: list[float]) -> list[float]:
    mean = math.fsum(values) / len(values)
    variance = math.fsum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return [(value - mean) / (math.sqrt(variance) + 1e-4) for value in values]


def _group_values(*, step: int = 1, group: str = "group-a") -> list[dict[str, Any]]:
    totals = [0.0, 0.25, 0.0, 0.25]
    logged = _advantages(totals)
    return [
        _record(
            step=step,
            group=group,
            candidate=index,
            total=total,
            logged=logged[index],
            metadata=_meta(),
        )
        for index, total in enumerate(totals)
    ]


def _write(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
        newline="\n",
    )
    return path


def _shards(root: Path, name: str, rows: list[dict[str, Any]], parts: list[int]) -> list[Path]:
    if sum(parts) != len(rows):
        raise ValueError("parts do not cover all rows")
    paths: list[Path] = []
    start = 0
    for index, length in enumerate(parts):
        part = copy.deepcopy(rows[start : start + length])
        for row in part:
            row["metadata"]["shard_index"] = index
            row["metadata"]["shard_count"] = len(parts)
        paths.append(_write(root / f"{name}-shard-{index}.jsonl", part))
        start += length
    return paths


def _embedded_model(document: str) -> dict[str, Any]:
    match = re.search(
        r'<script id="verirl-stream-data" type="application/json">(.*?)</script>',
        document,
        re.DOTALL,
    )
    if match is None:
        raise AssertionError("stream HTML has no embedded model")
    return json.loads(match.group(1))


def main() -> int:
    args = _arguments()
    python = args.python.resolve()
    cli = args.cli.resolve() if args.cli is not None else None
    if not python.is_file():
        print(f"ENVIRONMENT_ERROR: Python does not exist: {python}", file=sys.stderr)
        return 2
    if cli is not None and not cli.is_file():
        print(f"ENVIRONMENT_ERROR: CLI does not exist: {cli}", file=sys.stderr)
        return 2
    probe_code = (
        "import json, sys, verirl; "
        "print(json.dumps({'version': verirl.__version__, "
        "'module': verirl.__file__, 'python': sys.version.split()[0]}))"
    )
    probe = subprocess.run(
        [str(python), "-I", "-c", probe_code],
        cwd=ROOT,
        env=_environment(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if probe.returncode != 0:
        print(f"ENVIRONMENT_ERROR: import probe failed: {probe.stderr.strip()}", file=sys.stderr)
        return 2
    identity = json.loads(probe.stdout)
    base = [str(cli)] if cli is not None else [str(python), "-m", "verirl.cli"]
    version_run = subprocess.run(
        [*base, "--version"],
        cwd=ROOT,
        env=_environment(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: Any) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})
        print(("PASS " if passed else "FAIL ") + name + " :: " + str(detail))

    cli_version = version_run.stdout.strip()
    version_ok = (
        version_run.returncode == 0
        and identity["version"] in cli_version
        and (args.expect_version is None or identity["version"] == args.expect_version)
    )
    check(
        "actual package path and versions are reported and compatible",
        version_ok and bool(identity.get("module")),
        {
            "python": str(python),
            "cli": str(cli) if cli is not None else "<python -m verirl.cli>",
            "imported_module": identity.get("module"),
            "package_version": identity.get("version"),
            "cli_version": cli_version,
            "expected_version": args.expect_version,
            "python_runtime": identity.get("python"),
        },
    )
    if not version_ok:
        if args.report:
            report = {
                "passed": False,
                "checks": checks,
                "cli": str(cli) if cli is not None else None,
                "python": str(python),
                "identity": identity,
            }
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return 2

    with tempfile.TemporaryDirectory(prefix="verirl-v531-review-") as raw:
        work = Path(raw)
        fixtures = work / "fixtures"
        fixtures.mkdir()
        outputs = work / "outputs"
        outputs.mkdir()

        def run_stream(
            name: str,
            inputs: list[Path] | Path,
            *flags: str,
            output_dir: Path = outputs,
        ) -> tuple[subprocess.CompletedProcess[str], Path, Path]:
            paths = [inputs] if isinstance(inputs, Path) else inputs
            html = output_dir / f"{name}.html"
            backend = output_dir / f"{name}.json"
            process = subprocess.run(
                [
                    *base,
                    "stream",
                    *(str(path) for path in paths),
                    "--out",
                    str(html),
                    "--json",
                    str(backend),
                    "--eps",
                    "0.0001",
                    "--std-ddof",
                    "1",
                    *flags,
                ],
                cwd=ROOT,
                env=_environment(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            return process, html, backend

        def load(path: Path) -> dict[str, Any]:
            return json.loads(path.read_text(encoding="utf-8"))

        complete_rows = _group_values()
        complete_source = _write(fixtures / "complete.jsonl", complete_rows)
        original = _sha(complete_source)
        process, html, backend = run_stream("complete-default", complete_source)
        payload = load(backend)
        check(
            "complete metadata: default report is consistent and integrity-verified",
            process.returncode == 0
            and payload["audit"]["verdict"] == "consistent"
            and payload["audit"]["passed"] is True
            and payload["integrity"]["status"] == "verified"
            and payload["integrity"]["declared_group_sizes_verified"] is True
            and payload["gates"]["status"] == "not_requested"
            and html.exists()
            and _sha(complete_source) == original,
            {
                "exit": process.returncode,
                "audit": payload["audit"]["verdict"],
                "integrity": payload["integrity"]["status"],
                "gate": payload["gates"]["status"],
            },
        )

        process, html, backend = run_stream(
            "complete-both",
            complete_source,
            "--fail-on",
            "inconsistent",
            "--strict-integrity",
        )
        payload = load(backend)
        check(
            "complete metadata: both CI gates pass",
            process.returncode == 0
            and payload["gates"]["status"] == "passed"
            and payload["gates"]["exit_code"] == 0
            and _embedded_model(html.read_text(encoding="utf-8"))["gates"] == payload["gates"],
            {"exit": process.returncode, "gates": payload["gates"]},
        )

        damaged_rows = _group_values()
        damaged_rows[0]["logged_advantage"] = 9.0
        damaged = _write(fixtures / "damaged.jsonl", damaged_rows)
        damaged_hash = _sha(damaged)
        process, html, backend = run_stream("damaged-default", damaged)
        payload = load(backend)
        damaged_group = payload["groups"][0]
        bad_candidate = damaged_group["candidates"][0]
        check(
            "single damaged logged_advantage: default exposes inconsistent and evidence",
            process.returncode == 0
            and payload["audit"]["verdict"] == "inconsistent"
            and payload["integrity"]["status"] == "verified"
            and bad_candidate["confirmed_inconsistent"] is True
            and bad_candidate["source_line"] == 1
            and bad_candidate["source_file"] == "damaged.jsonl"
            and "confirmed_audit_mismatch" in damaged_group["anomaly_types"]
            and _sha(damaged) == damaged_hash,
            {
                "exit": process.returncode,
                "verdict": payload["audit"]["verdict"],
                "group": damaged_group["group_id"],
                "candidate": bad_candidate["completion_id"],
                "line": bad_candidate["source_line"],
                "inconsistent_records": damaged_group["audit_inconsistent_records"],
            },
        )

        process, html, backend = run_stream(
            "damaged-gated", damaged, "--fail-on", "inconsistent", "--strict-integrity"
        )
        payload = load(backend)
        embedded = _embedded_model(html.read_text(encoding="utf-8"))
        check(
            "damaged logged_advantage: numeric gate writes report then exits 10",
            process.returncode == 10
            and html.exists()
            and payload["gates"]["status"] == "failed"
            and payload["gates"]["exit_code"] == 10
            and payload["gates"]["reasons"] == ["audit_inconsistent"]
            and embedded["gates"] == payload["gates"]
            and "Report was persisted before the gate exit code was returned." in process.stdout
            and _sha(damaged) == damaged_hash,
            {
                "exit": process.returncode,
                "gates": payload["gates"],
                "report_written": html.exists(),
            },
        )

        missing_rows = _group_values()
        missing_rows[1]["logged_advantage"] = None
        missing = _write(fixtures / "missing-advantage.jsonl", missing_rows)
        process, _, backend = run_stream("missing-default", missing)
        payload = load(backend)
        check(
            "missing logged_advantage: default is insufficient_evidence, not inconsistent",
            process.returncode == 0
            and payload["audit"]["verdict"] == "insufficient_evidence"
            and payload["integrity"]["status"] == "verified"
            and payload["gates"]["exit_code"] == 0,
            {"exit": process.returncode, "audit": payload["audit"]["verdict"]},
        )
        process, _, backend = run_stream("missing-gated", missing, "--fail-on", "inconsistent")
        payload = load(backend)
        check(
            "missing logged_advantage: numeric gate exits 11 with safe message",
            process.returncode == 11
            and payload["gates"]["reasons"] == ["logged_advantage_or_audit_evidence_missing"]
            and payload["gates"]["exit_code"] == 11,
            {"exit": process.returncode, "gates": payload["gates"]},
        )

        removed_rows = []
        for index in range(3):
            removed_rows.append(
                _record(
                    step=1,
                    group="group-a",
                    candidate=index,
                    total=0.0,
                    logged=0.0,
                    group_size=None,
                    metadata={},
                )
            )
        removed = _write(fixtures / "removed-row.jsonl", removed_rows)
        process, html, backend = run_stream("removed-default", removed)
        payload = load(backend)
        check(
            "three remaining equal rows: observed audit consistent, source integrity unknown",
            process.returncode == 0
            and payload["total_records"] == 3
            and payload["total_abs_advantage"] == 0.0
            and payload["audit"]["verdict"] == "consistent"
            and payload["audit"]["passed"] is False
            and payload["integrity"]["status"] == "unknown"
            and payload["integrity"]["declared_group_sizes_verified"] is False
            and payload["integrity"]["shard_membership_verified"] is False
            and _embedded_model(html.read_text(encoding="utf-8"))["integrity"]["status"]
            == "unknown",
            {
                "exit": process.returncode,
                "audit": payload["audit"]["verdict"],
                "integrity": payload["integrity"]["status"],
                "reasons": payload["integrity"]["reasons"],
            },
        )
        process, html, backend = run_stream("removed-strict", removed, "--strict-integrity")
        payload = load(backend)
        check(
            "three remaining equal rows: strict gate exits 12 but retains report",
            process.returncode == 12
            and html.exists()
            and payload["integrity"]["status"] == "unknown"
            and payload["gates"]["status"] == "failed"
            and payload["gates"]["exit_code"] == 12
            and payload["gates"]["reasons"] == ["integrity_unknown"]
            and "Report was persisted" in process.stdout,
            {"exit": process.returncode, "gates": payload["gates"]},
        )

        complete_no_meta = []
        for index in range(4):
            complete_no_meta.append(
                _record(
                    step=1,
                    group="group-a",
                    candidate=index,
                    total=0.0,
                    logged=0.0,
                    group_size=None,
                    metadata={},
                )
            )
        no_metadata = _write(fixtures / "complete-no-metadata.jsonl", complete_no_meta)
        process, _, backend = run_stream("no-metadata", no_metadata)
        payload = load(backend)
        check(
            "single-file legitimate no-metadata control is readable but not verified",
            process.returncode == 0
            and payload["total_groups"] == 1
            and payload["audit"]["verdict"] == "consistent"
            and payload["integrity"]["status"] == "unknown"
            and "group_size_missing" in payload["integrity"]["reasons"]
            and "run_identity_missing" in payload["integrity"]["reasons"],
            {
                "exit": process.returncode,
                "integrity": payload["integrity"]["status"],
                "reasons": payload["integrity"]["reasons"],
            },
        )

        declared_short = [dict(row, group_size=4) for row in removed_rows]
        process, html, backend = run_stream(
            "declared-three-of-four",
            _write(fixtures / "declared-short.jsonl", declared_short),
        )
        check(
            "declared four but only three rows: refused with no report",
            process.returncode == 3
            and not html.exists()
            and not backend.exists()
            and "group_size_mismatch" in process.stderr,
            {"exit": process.returncode, "stderr_tail": process.stderr.strip()[-160:]},
        )

        split = _shards(fixtures, "split", _group_values(), [2, 2])
        process, _, backend = run_stream("cross-shard", split)
        payload = load(backend)
        check(
            "legitimate cross-shard group with complete declarations is verified",
            process.returncode == 0
            and payload["total_groups"] == 1
            and payload["total_records"] == 4
            and payload["integrity"]["status"] == "verified"
            and [row["records"] for row in payload["source"]["shards"]] == [2, 2],
            {
                "exit": process.returncode,
                "integrity": payload["integrity"]["status"],
                "shard_records": [row["records"] for row in payload["source"]["shards"]],
            },
        )

        process, html, backend = run_stream("reversed", [split[1], split[0]])
        check(
            "reversed declared shard_index 1,0 was the old bug and is now refused",
            process.returncode == 3
            and not html.exists()
            and not backend.exists()
            and ("order" in process.stderr or "never reordered" in process.stderr),
            {"exit": process.returncode, "stderr": process.stderr.strip()[-180:]},
        )

        duplicate = _shards(fixtures, "duplicate", _group_values(), [2, 2])
        for path in duplicate:
            text = path.read_text(encoding="utf-8")
            path.write_text(text.replace('"shard_index": 1', '"shard_index": 0'), encoding="utf-8")
        process, html, backend = run_stream("duplicate", duplicate)
        check(
            "duplicate shard_index is refused",
            process.returncode == 3
            and not html.exists()
            and not backend.exists()
            and "index collision" in process.stderr,
            {"exit": process.returncode, "stderr": process.stderr.strip()[-160:]},
        )

        out_of_range = _shards(fixtures, "range", _group_values(), [2, 2])
        text = out_of_range[1].read_text(encoding="utf-8")
        out_of_range[1].write_text(
            text.replace('"shard_index": 1', '"shard_index": 2'), encoding="utf-8"
        )
        process, html, backend = run_stream("out-of-range", out_of_range)
        check(
            "out-of-range shard_index is refused",
            process.returncode == 3
            and not html.exists()
            and not backend.exists()
            and "out-of-range" in process.stderr,
            {"exit": process.returncode, "stderr": process.stderr.strip()[-160:]},
        )

        cross_conflict = _shards(fixtures, "run-conflict-cross", _group_values(), [2, 2])
        cross_second = copy.deepcopy(_group_values()[2:])
        for row in cross_second:
            row["metadata"]["run_id"] = "run-b"
            row["metadata"]["shard_index"] = 1
            row["metadata"]["shard_count"] = 2
        _write(cross_conflict[1], cross_second)
        process, html, backend = run_stream("cross-file-run-conflict", cross_conflict)
        check(
            "same group across files with run_id A/B is refused without leaking values",
            process.returncode == 3
            and not html.exists()
            and not backend.exists()
            and "run_identity_conflict" in process.stderr
            and "run-a" not in process.stderr
            and "run-b" not in process.stderr
            and str(fixtures) not in process.stderr,
            {"exit": process.returncode, "stderr": process.stderr.strip()[-180:]},
        )

        conflict = copy.deepcopy(_group_values()) + _group_values(step=2, group="group-b")
        for row in conflict[4:]:
            row["metadata"]["run_id"] = "run-b"
        midfile_conflict = _write(fixtures / "run-conflict-midfile.jsonl", conflict)
        process, html, backend = run_stream("mid-file-run-conflict", midfile_conflict)
        check(
            "run_id switch inside one file is refused without leaking values",
            process.returncode == 3
            and not html.exists()
            and not backend.exists()
            and "run_identity_conflict" in process.stderr
            and "run-a" not in process.stderr
            and "run-b" not in process.stderr,
            {"exit": process.returncode, "stderr": process.stderr.strip()[-180:]},
        )

        fingerprint_conflict = copy.deepcopy(_group_values())
        for row in fingerprint_conflict[2:]:
            row["metadata"]["run_config_fingerprint"] = "cfg-b"
        process, html, backend = run_stream(
            "fingerprint-conflict",
            _write(fixtures / "fingerprint-conflict.jsonl", fingerprint_conflict),
        )
        check(
            "incompatible declared run configuration fingerprints are refused",
            process.returncode == 3
            and not html.exists()
            and not backend.exists()
            and "run_config_fingerprint_conflict" in process.stderr,
            {"exit": process.returncode, "stderr": process.stderr.strip()[-160:]},
        )

        count_conflict = copy.deepcopy(_group_values())
        count_conflict[0]["metadata"]["shard_count"] = 2
        process, html, backend = run_stream(
            "count-conflict",
            _write(fixtures / "count-conflict.jsonl", count_conflict),
        )
        check(
            "contradictory shard_count inside one file is refused",
            process.returncode == 3
            and not html.exists()
            and not backend.exists()
            and "shard_count_conflict" in process.stderr,
            {"exit": process.returncode, "stderr": process.stderr.strip()[-160:]},
        )

        process, html, backend = run_stream("expected-conflict", split, "--expected-shards", "3")
        check(
            "--expected-shards mismatch is refused",
            process.returncode == 3
            and not html.exists()
            and not backend.exists()
            and "Expected 3 explicit shards" in process.stderr,
            {"exit": process.returncode, "stderr": process.stderr.strip()[-160:]},
        )

        inside = copy.deepcopy(_group_values())
        inside[1]["metadata"]["shard_index"] = 1
        process, html, backend = run_stream(
            "inside-switch", _write(fixtures / "inside-switch.jsonl", inside)
        )
        check(
            "shard_index change inside one physical file is refused",
            process.returncode == 3
            and not html.exists()
            and not backend.exists()
            and "shard_index_conflict" in process.stderr,
            {"exit": process.returncode, "stderr": process.stderr.strip()[-160:]},
        )

        empty = fixtures / "empty-shard.jsonl"
        empty.write_text("", encoding="utf-8")
        process, html, backend = run_stream("empty-shard", [split[0], empty])
        check(
            "empty explicit shard is refused",
            process.returncode == 3
            and not html.exists()
            and not backend.exists()
            and "empty" in process.stderr,
            {"exit": process.returncode, "stderr": process.stderr.strip()[-160:]},
        )

        partial = copy.deepcopy(_group_values())
        for row in partial[1:]:
            row["group_size"] = None
        process, _, backend = run_stream(
            "partial-declaration",
            _write(fixtures / "partial-declaration.jsonl", partial),
        )
        payload = load(backend)
        check(
            "partial group_size declaration is unknown, not verified",
            process.returncode == 0
            and payload["integrity"]["status"] == "unknown"
            and payload["integrity"]["dimensions"]["declared_group_sizes"]["status"] == "unknown"
            and "group_size_partial"
            in payload["integrity"]["dimensions"]["declared_group_sizes"]["reason_codes"],
            {
                "exit": process.returncode,
                "group_size": payload["integrity"]["dimensions"]["declared_group_sizes"],
            },
        )

        contradictory = copy.deepcopy(_group_values())
        contradictory[1]["group_size"] = 5
        process, _, _ = run_stream(
            "contradictory-group-size",
            _write(fixtures / "contradictory-group-size.jsonl", contradictory),
        )
        check(
            "contradictory group_size declarations are refused",
            process.returncode == 3 and "stream_conflicting_group_sizes" in process.stderr,
            {"exit": process.returncode, "stderr": process.stderr.strip()[-160:]},
        )

        last_group = _group_values() + _group_values(step=2, group="group-b")[:3]
        process, html, backend = run_stream(
            "last-group-truncated",
            _write(fixtures / "last-group-truncated.jsonl", last_group),
        )
        check(
            "declared last group truncation is refused",
            process.returncode == 3
            and not html.exists()
            and not backend.exists()
            and "group_size_mismatch" in process.stderr,
            {"exit": process.returncode, "stderr": process.stderr.strip()[-160:]},
        )

        count_only = copy.deepcopy(_group_values())
        for row in count_only:
            row["metadata"].pop("shard_index")
        process, _, backend = run_stream(
            "count-only", _write(fixtures / "count-only.jsonl", count_only)
        )
        payload = load(backend)
        check(
            "count-only evidence does not invent per-file shard identity",
            process.returncode == 0
            and payload["integrity"]["status"] == "unknown"
            and payload["integrity"]["dimensions"]["shard_count"]["status"] == "verified"
            and payload["integrity"]["dimensions"]["shard_membership"]["status"] == "unknown"
            and payload["integrity"]["dimensions"]["shard_order"]["status"] == "unknown",
            {
                "exit": process.returncode,
                "count": payload["integrity"]["dimensions"]["shard_count"]["status"],
                "membership": payload["integrity"]["dimensions"]["shard_membership"]["status"],
            },
        )

        protected = fixtures / "protected.jsonl"
        original_protected = _write(protected, _group_values())
        protected_hash = _sha(original_protected)
        hijack = subprocess.run(
            [
                *base,
                "stream",
                str(original_protected),
                "--out",
                str(original_protected),
            ],
            cwd=ROOT,
            env=_environment(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        check(
            "output/input collision is refused without paths and preserves input bytes",
            hijack.returncode == 3
            and "--out" in hijack.stderr
            and "protected input" in hijack.stderr
            and str(original_protected) not in hijack.stderr
            and _sha(original_protected) == protected_hash,
            {"exit": hijack.returncode, "stderr": hijack.stderr.strip()[-180:]},
        )

        preexisting = work / "preexisting"
        preexisting.mkdir()
        old_html = preexisting / "report.html"
        old_json = preexisting / "report.json"
        old_html.write_text("old-html-sentinel", encoding="utf-8")
        old_json.write_text("old-json-sentinel", encoding="utf-8")
        process, html, backend = run_stream("report", [split[1], split[0]], output_dir=preexisting)
        check(
            "structural failure leaves existing report bytes untouched",
            process.returncode == 3
            and html.read_text(encoding="utf-8") == "old-html-sentinel"
            and backend.read_text(encoding="utf-8") == "old-json-sentinel",
            {"exit": process.returncode, "preserved": True},
        )

        marker = "C:/V531_PRIVATE/私有账户/secret-42.txt"
        private_rows = _group_values()
        for index, row in enumerate(private_rows):
            row["group_id"] = marker
            row["prompt_id"] = marker
            row["completion_id"] = f"{marker}-{index}"
            row["prompt"] = f"private prompt {marker}"
            row["completion"] = f"private completion {marker}"
            row["metadata"]["run_id"] = marker
            row["metadata"]["run_config_fingerprint"] = marker
        private_source = _write(fixtures / "private-values.jsonl", private_rows)
        process, html, backend = run_stream("private-explicit", private_source, "--include-samples")
        combined = html.read_text(encoding="utf-8") + backend.read_text(encoding="utf-8")
        check(
            "private paths in ids/fingerprints/samples are absent from report",
            process.returncode == 0
            and "V531_PRIVATE" not in combined
            and "私有账户" not in combined
            and "secret-42" not in combined
            and "[REDACTED_PATH]" in combined
            and "private-values.jsonl" in combined,
            {
                "exit": process.returncode,
                "redacted_marker_present": "[REDACTED_PATH]" in combined,
            },
        )

        private_conflict = copy.deepcopy(private_rows)
        private_conflict[1]["completion_id"] = private_conflict[0]["completion_id"]
        process, html, backend = run_stream(
            "private-conflict", _write(fixtures / "private-conflict.jsonl", private_conflict)
        )
        check(
            "structural errors do not echo private values or temporary paths",
            process.returncode == 3
            and not html.exists()
            and not backend.exists()
            and "V531_PRIVATE" not in process.stderr
            and "私有账户" not in process.stderr
            and str(fixtures) not in process.stderr
            and "duplicate" in process.stderr.lower(),
            {"exit": process.returncode, "stderr": process.stderr.strip()[-180:]},
        )

    passed_count = sum(item["passed"] for item in checks)
    passed = bool(checks) and passed_count == len(checks)
    print(f"V5.3.1 explicit review: {passed_count}/{len(checks)} checks passed")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(
                {
                    "passed": passed,
                    "checks": checks,
                    "cli": str(cli) if cli is not None else None,
                    "python": str(python),
                    "identity": identity,
                    "expected_version": args.expect_version,
                    "fixtures": "synthetic, newly created in a system temporary directory",
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
