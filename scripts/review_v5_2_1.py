"""Independent V5.2.1 regression probes against an explicit installed CLI.

Only newly-created temporary synthetic copies are used.  The original V5.2.0
review probe remains unchanged under the ignored development directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(command: list[str], *, cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    env = {"PYTHONUTF8": "1", "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", "")}
    return subprocess.run(
        command,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cli", required=True)
    parser.add_argument("--python", required=True)
    parser.add_argument("--report")
    args = parser.parse_args()

    python = str(Path(args.python).resolve())
    identity = _run(
        [
            python,
            "-I",
            "-c",
            "import verirl; print(verirl.__version__); print(verirl.__file__)",
        ]
    )
    print("CLI:", Path(args.cli).resolve())
    print("Python identity exit:", identity.returncode)
    print(identity.stdout.strip())
    checks: list[dict[str, Any]] = []

    def check(name: str, condition: bool, detail: Any) -> None:
        checks.append({"check": name, "passed": bool(condition), "detail": detail})
        print(("PASS " if condition else "FAIL ") + name + " :: " + str(detail))

    with tempfile.TemporaryDirectory(prefix="verirl-v521-review-") as raw:
        work = Path(raw)
        rows = [
            json.loads(line)
            for line in (ROOT / "examples/v5_1_trl_math_100g_rollouts.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()[:8]
        ]
        private_path = "C:/ExampleDir/PrivateAccount/Record42"
        completion_marker = "UNSHARED_SAMPLE_V521"
        for index, row in enumerate(rows):
            row["prompt_id"] = private_path if index < 4 else "demo"
            row["completion"] = completion_marker
            row["group_id"] = "alpha" if index < 4 else "beta"
        source = work / "logs.jsonl"
        source.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n"
        )
        original = _sha(source)
        cli = [str(Path(args.cli).resolve()), "visualize"]

        # Explicit samples must redact the full path, while ordinary IDs survive.
        html = work / "explicit.html"
        backend = work / "explicit.json"
        explicit = _run(
            cli
            + [
                str(source),
                "--include-samples",
                "--out",
                str(html),
                "--json",
                str(backend),
            ]
        )
        combined = (html.read_text(encoding="utf-8") if html.exists() else "") + (
            backend.read_text(encoding="utf-8") if backend.exists() else ""
        )
        check("explicit probe exits successfully", explicit.returncode == 0, explicit.returncode)
        check(
            "forward-slash Windows path is absent from explicit HTML and JSON",
            "PrivateAccount" not in combined and "Record42" not in combined,
            {"PrivateAccount": "PrivateAccount" in combined, "Record42": "Record42" in combined},
        )
        check(
            "explicit sample mode actually embeds the non-secret response marker",
            completion_marker in combined,
            {"marker_present": completion_marker in combined},
        )
        check(
            "ordinary public group identifiers remain present",
            '"alpha"' in combined and '"beta"' in combined,
            {"alpha": '"alpha"' in combined, "beta": '"beta"' in combined},
        )

        # Default privacy mode still leaks the old forward-slash prompt ID.
        default_html = work / "default.html"
        default = _run(
            cli + [str(source), "--out", str(default_html), "--json", str(work / "default.json")]
        )
        text = default_html.read_text(encoding="utf-8") if default_html.exists() else ""
        check("default probe exits successfully", default.returncode == 0, default.returncode)
        check(
            "default report does not contain the synthetically injected private path",
            "PrivateAccount" not in text and "Record42" not in text,
            {"PrivateAccount": "PrivateAccount" in text, "Record42": "Record42" in text},
        )
        check(
            "default report keeps both ordinary public groups",
            '"alpha"' in text and '"beta"' in text,
            {"alpha": '"alpha"' in text, "beta": '"beta"' in text},
        )
        check(
            "default report embeds no raw response sample marker",
            completion_marker not in text,
            {"marker_present": completion_marker in text},
        )

        # Two requested targets cannot be silently reduced to one.
        case_html = work / "cases.html"
        case_json = work / "cases.json"
        cases = _run(
            cli
            + [
                str(source),
                "--out",
                str(case_html),
                "--json",
                str(case_json),
                "--case-label",
                "First=alpha",
                "--case-label",
                "Second=beta",
                "--max-detail-groups",
                "1",
            ]
        )
        combined_case = (case_html.read_text(encoding="utf-8") if case_html.exists() else "") + (
            case_json.read_text(encoding="utf-8") if case_json.exists() else ""
        )
        check(
            "insufficient named-case capacity is rejected", cases.returncode != 0, cases.returncode
        )
        check(
            "case-capacity failure names both the label and capacity options",
            "--case-label" in cases.stderr and "--max-detail-groups" in cases.stderr,
            cases.stderr[-500:],
        )
        check(
            "case-capacity failure creates no output",
            not case_html.exists()
            and not case_json.exists()
            and "First" not in combined_case
            and "Second" not in combined_case,
            {"html_exists": case_html.exists(), "json_exists": case_json.exists()},
        )

        # Distinct destinations are required even if both have never existed.
        same = work / "combined.html"
        collision = _run(cli + [str(source), "--out", str(same), "--json", str(same)])
        check(
            "HTML/JSON target collision is rejected",
            collision.returncode != 0,
            collision.returncode,
        )
        check(
            "HTML/JSON collision writes nothing and names both options",
            "--out" in collision.stderr and "--json" in collision.stderr and not same.exists(),
            collision.stderr[-500:],
        )

        # Existing input must remain byte-identical even with alternate spelling.
        alias = work / "sub" / ".." / "logs.jsonl"
        overwrite = _run(cli + [str(source), "--out", str(alias)])
        check("output/input collision is rejected", overwrite.returncode != 0, overwrite.returncode)
        check(
            "input/out collision preserves input bytes",
            _sha(source) == original,
            {"before": original, "after": _sha(source)},
        )
        check(
            "input/out collision identifies the conflicting output option",
            "--out" in overwrite.stderr and "logs.jsonl" in overwrite.stderr,
            overwrite.stderr[-500:],
        )

    passed = all(item["passed"] for item in checks)
    passed_count = sum(item["passed"] for item in checks)
    print(f"V5.2.1 explicit review: {passed_count}/{len(checks)} checks passed")
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(
                {
                    "passed": passed,
                    "checks": checks,
                    "cli": str(Path(args.cli).resolve()),
                    "python_identity": identity.stdout.strip().splitlines(),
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
