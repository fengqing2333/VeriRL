"""Independent V5.4 installed-wheel quickstart, mapping and gate review.

The script imports only the standard library. It creates every fixture through
the target CLI in a new system temporary directory, including a clean-directory
quickstart and the documented exit-0/10/12 examples. It never reads ``.local``,
``runs``, repository examples or the network.
"""

from __future__ import annotations

import argparse
import json
import os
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


def _environment() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env.pop("PYTHONPATH", None)
    return env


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
    version = subprocess.run(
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

    cli_version = version.stdout.strip()
    versions_ok = (
        version.returncode == 0
        and identity["version"] in cli_version
        and (args.expect_version is None or identity["version"] == args.expect_version)
        and bool(identity.get("module"))
    )
    check(
        "actual package path and versions are reported",
        versions_ok,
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
    if not versions_ok:
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(
                json.dumps(
                    {
                        "passed": False,
                        "checks": checks,
                        "identity": identity,
                        "cli": str(cli) if cli is not None else None,
                        "python": str(python),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        return 2

    with tempfile.TemporaryDirectory(prefix="verirl-v54-review-") as raw:
        work = Path(raw)
        demo = work / "verirl-demo"

        def run(*arguments: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [*base, *arguments],
                cwd=work,
                env=_environment(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )

        quickstart = run("quickstart", "--out-dir", "verirl-demo")
        manifest_path = demo / "manifest.json"
        manifest = (
            json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        )
        expected_reports = {
            "math": ("consistent", "verified", "passed", 0),
            "tool_calls": ("consistent", "verified", "passed", 0),
            "small_clean": ("consistent", "verified", "passed", 0),
            "small_polluted": ("inconsistent", "verified", "failed", 10),
            "small_missing_metadata": ("consistent", "unknown", "failed", 12),
        }
        reports = {report["name"]: report for report in manifest.get("reports", [])}
        report_ok = quickstart.returncode == 0 and set(reports) == set(expected_reports)
        if report_ok:
            for name, expected in expected_reports.items():
                report = reports[name]
                actual = (
                    report["audit_verdict"],
                    report["integrity_status"],
                    report["gate_status"],
                    report["gate_exit_code"],
                )
                report_ok = report_ok and actual == expected
        check(
            "clean-directory quickstart creates five truthful synthetic reports",
            report_ok
            and manifest.get("synthetic") is True
            and manifest.get("version") == identity["version"]
            and (demo / "index.html").is_file()
            and (demo / "QUICKSTART.md").is_file(),
            {
                "exit": quickstart.returncode,
                "reports": {
                    name: {
                        "audit": report["audit_verdict"],
                        "integrity": report["integrity_status"],
                        "gate_exit": report["gate_exit_code"],
                    }
                    for name, report in reports.items()
                },
            },
        )
        privacy_clean = bool(manifest)
        for pattern in ("*.html", "*.json", "*.md", "*.yaml"):
            for path in demo.glob(pattern):
                text = path.read_text(encoding="utf-8")
                if str(work) in text or "C:/Users" in text or "D:/Projects" in text:
                    privacy_clean = False
        check(
            "generated quickstart text embeds no temporary/private absolute path",
            privacy_clean,
            {"files_scanned": len(list(demo.iterdir()))},
        )

        nonempty = run("quickstart", "--out-dir", "verirl-demo")
        check(
            "quickstart refuses a non-empty directory without overwriting",
            nonempty.returncode == 2
            and "never overwrites" in nonempty.stderr
            and (demo / "math.jsonl").is_file(),
            {"exit": nonempty.returncode, "stderr_tail": nonempty.stderr.strip()[-160:]},
        )

        documented = [
            (
                "clean",
                "small_input.clean.jsonl",
                ["--fail-on", "inconsistent", "--strict-integrity"],
                0,
            ),
            (
                "polluted",
                "small_input.polluted.jsonl",
                ["--fail-on", "inconsistent"],
                10,
            ),
            (
                "missing",
                "small_input.missing_metadata.jsonl",
                ["--strict-integrity"],
                12,
            ),
        ]
        for name, input_name, flags, expected in documented:
            html = f"verirl-demo/recheck_{name}.html"
            backend = f"verirl-demo/recheck_{name}.json"
            process = run(
                "stream",
                f"verirl-demo/{input_name}",
                "--out",
                html,
                "--json",
                backend,
                "--eps",
                "0.0001",
                "--std-ddof",
                "1",
                *flags,
            )
            payload = (
                json.loads((work / backend).read_text(encoding="utf-8"))
                if (work / backend).is_file()
                else {}
            )
            check(
                f"documented {name} gate command exits {expected} and persists report",
                process.returncode == expected
                and (work / html).is_file()
                and (work / backend).is_file()
                and payload.get("gates", {}).get("exit_code") == expected
                and payload.get("gates", {}).get("status")
                == ("passed" if expected == 0 else "failed"),
                {
                    "exit": process.returncode,
                    "gates": payload.get("gates"),
                    "report_written": (work / html).is_file(),
                },
            )

        converted = run(
            "convert",
            "verirl-demo/custom_input.jsonl",
            "--adapter",
            "generic",
            "--mapping",
            "verirl-demo/mapping.yaml",
            "--out",
            "verirl-demo/custom_rollouts.jsonl",
        )
        custom = run(
            "stream",
            "verirl-demo/custom_rollouts.jsonl",
            "--out",
            "verirl-demo/custom.html",
            "--json",
            "verirl-demo/custom.json",
            "--eps",
            "0.0001",
            "--std-ddof",
            "1",
            "--fail-on",
            "inconsistent",
        )
        custom_payload = (
            json.loads((demo / "custom.json").read_text(encoding="utf-8"))
            if (demo / "custom.json").is_file()
            else {}
        )
        check(
            "documented generic mapping conversion works with explicit missing evidence",
            converted.returncode == 0
            and custom.returncode == 0
            and custom_payload.get("total_records") == 4
            and custom_payload.get("total_groups") == 1
            and custom_payload.get("audit", {}).get("verdict") == "consistent"
            and custom_payload.get("integrity", {}).get("status") == "unknown"
            and custom_payload.get("gates", {}).get("status") == "passed",
            {
                "convert_exit": converted.returncode,
                "stream_exit": custom.returncode,
                "audit": custom_payload.get("audit", {}).get("verdict"),
                "integrity": custom_payload.get("integrity", {}).get("status"),
            },
        )

    passed_count = sum(item["passed"] for item in checks)
    passed = bool(checks) and passed_count == len(checks)
    print(f"V5.4 explicit review: {passed_count}/{len(checks)} checks passed")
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
                    "fixtures": "generated by the target CLI in a new temporary directory",
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
