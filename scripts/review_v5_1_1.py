"""Independent CLI review for the three V5.1.1 reliability findings.

This is a new, explicit-target regression, not a replacement for the old
V5.1.0 script at ``.local/review_51.py``.  It accepts either an installed
``verirl`` executable or runs the source tree through ``python -m verirl.cli``.

Example:
    uv run --offline --no-sync python -B scripts/review_v5_1_1.py
    python -B scripts/review_v5_1_1.py --cli ...\\verirl.exe --python ...\\python.exe
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "v5_1"
TRAIN = RUNS / "train"
EXPECTED = {
    "A": ("group", 52.84081349),
    "C1": ("none", 3.0),
    "C2": ("batch", 9.13034475),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cli",
        type=Path,
        default=None,
        help="Explicit installed CLI executable. Omit to run python -m verirl.cli.",
    )
    parser.add_argument(
        "--python",
        type=Path,
        default=Path(sys.executable),
        help="Python whose import path/version and source-module CLI are tested.",
    )
    parser.add_argument("--expect-version", default=None)
    parser.add_argument("--report", type=Path, default=None)
    return parser.parse_args()


def _decode(payload: str) -> str:
    return " ".join(payload.split())


def _probe(python: Path) -> dict[str, str]:
    code = (
        "import json, sys, verirl; "
        "print(json.dumps({'version': verirl.__version__, "
        "'module': verirl.__file__, 'python': sys.version}))"
    )
    process = subprocess.run(
        [str(python), "-I", "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_environment(),
        check=False,
    )
    if process.returncode != 0:
        raise RuntimeError(f"Python import probe failed: {_decode(process.stderr)}")
    return json.loads(process.stdout)


def _environment() -> dict[str, str]:
    import os

    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    return env


def main() -> int:
    args = parse_args()
    python = args.python.resolve()
    cli = None if args.cli is None else args.cli.resolve()
    if cli is not None and not cli.is_file():
        raise FileNotFoundError(f"CLI executable does not exist: {cli}")
    try:
        environment = _probe(python)
    except Exception as exc:
        print(f"ENVIRONMENT_ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"Python executable: {python}")
    print(f"Python version: {environment['python'].splitlines()[0]}")
    print(f"Imported verirl path: {environment['module']}")
    print(f"Imported package version: {environment['version']}")
    print(f"CLI executable: {cli if cli is not None else '<source: python -m verirl.cli>'}")

    base_command = (
        [str(cli)] if cli is not None else [str(python), "-m", "verirl.cli"]
    )

    def invoke(*command: str | Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [*base_command, *(str(item) for item in command)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=_environment(),
            check=False,
        )

    proxies = {
        "A": RUNS / "train" / "A_converted" / "rollouts.jsonl",
        "C1": TRAIN / "C1_none_w025_20g_converted" / "rollouts.jsonl",
        "C2": TRAIN / "C2_batch_w025_20g_converted" / "rollouts.jsonl",
    }
    for label, path in proxies.items():
        if not path.is_file():
            print(f"MISSING_REAL_EVIDENCE: {label}: {path}", file=sys.stderr)
            return 2
    native = TRAIN / "A_group_w025_100g" / "native_per_item.jsonl"
    provenance = TRAIN / "A_group_w025_100g" / "provenance.json"
    if not native.is_file() or not provenance.is_file():
        print("MISSING_REAL_EVIDENCE: A native export or provenance", file=sys.stderr)
        return 2

    checks: list[dict[str, Any]] = []

    def record(name: str, action: Any) -> None:
        try:
            detail = action()
            checks.append({"check": name, "passed": True, "detail": detail})
            print(f"PASS {name}: {detail}")
        except Exception as exc:
            checks.append({"check": name, "passed": False, "detail": str(exc)})
            print(f"FAIL {name}: {exc}", file=sys.stderr)

    def require(condition: bool, message: str) -> None:
        if not condition:
            raise AssertionError(message)

    version = invoke("--version")

    def check_environment() -> str:
        require(version.returncode == 0, _decode(version.stderr))
        rendered = _decode(version.stdout)
        require(environment["version"] in rendered, rendered)
        if args.expect_version is not None:
            require(environment["version"] == args.expect_version, rendered)
        return rendered

    record("environment and CLI version", check_environment)

    work_parent = ROOT / ".local" / "v5_1_1_review"
    work_parent.mkdir(parents=True, exist_ok=True)
    conversion_options = (
        "--adapter",
        "trl-native",
        "--task-reward-key",
        "task_score",
        "--num-generations",
        "4",
        "--aux-reward-weight",
        "format_score=0.25",
        "--native-provenance",
    )
    audit_options = (
        "--eps",
        "0.0001",
        "--std-ddof",
        "1",
        "--tolerance",
        "0.00001",
    )
    with tempfile.TemporaryDirectory(dir=work_parent, prefix="review_") as folder:
        temp = Path(folder)

        def check_integrity() -> str:
            full_out = temp / "full.jsonl"
            full_report = temp / "full_conversion.json"
            converted = invoke(
                "convert",
                native,
                *conversion_options,
                provenance,
                "--out",
                full_out,
                "--conversion-report",
                full_report,
            )
            require(converted.returncode == 0, _decode(converted.stderr))
            report = json.loads(full_report.read_text(encoding="utf-8"))
            provenance_data = report["provenance"]
            require(
                provenance_data["schedule_verified"] is True
                and provenance_data["content_complete"] is True
                and provenance_data["integrity_status"] == "matched",
                f"normal conversion provenance: {provenance_data}",
            )
            audit_json = temp / "full_audit.json"
            audited = invoke(
                "audit-advantages",
                full_out,
                *audit_options,
                "--normalization",
                "group",
                "--json",
                audit_json,
            )
            require(audited.returncode == 0, _decode(audited.stderr))
            payload = json.loads(audit_json.read_text(encoding="utf-8"))
            require(
                payload["verdict"] == "consistent" and payload["passed"] is True,
                f"normal A audit: {payload['verdict']}",
            )
            require(
                payload["schedule_verified"] is True
                and payload["content_complete"] is True,
                "normal A audit provenance flags",
            )

            raw_bytes = native.read_bytes()
            short_out = temp / "short.jsonl"
            raw = temp / "short_native.jsonl"
            raw.write_bytes(b"".join(raw_bytes.splitlines(True)[:-16]))
            rejected = invoke(
                "convert",
                raw,
                *conversion_options,
                provenance,
                "--out",
                short_out,
            )
            require(rejected.returncode != 0, "truncated native artifact was accepted")
            require("integrity" in rejected.stderr.lower(), _decode(rejected.stderr))
            require(not short_out.exists(), "rejected conversion left output")

            partial_out = temp / "partial.jsonl"
            partial_report = temp / "partial_conversion.json"
            allowed = invoke(
                "convert",
                raw,
                *conversion_options,
                provenance,
                "--allow-partial-native",
                "--out",
                partial_out,
                "--conversion-report",
                partial_report,
            )
            require(allowed.returncode == 0, _decode(allowed.stderr))
            provenance_partial = json.loads(
                partial_report.read_text(encoding="utf-8")
            )["provenance"]
            require(
                provenance_partial["schedule_verified"] is True
                and provenance_partial["content_complete"] is False
                and provenance_partial["provenance_verified"] is False
                and provenance_partial["observed_records"] == 384
                and provenance_partial["expected_records"] == 400,
                f"partial conversion provenance: {provenance_partial}",
            )
            partial_audit = temp / "partial_audit.json"
            partial_md = temp / "partial_audit.md"
            audited_partial = invoke(
                "audit-advantages",
                partial_out,
                *audit_options,
                "--json",
                partial_audit,
                "--out",
                partial_md,
            )
            require(
                audited_partial.returncode == 1,
                "explicitly partial run unexpectedly passed overall audit",
            )
            partial_payload = json.loads(partial_audit.read_text(encoding="utf-8"))
            require(
                partial_payload["verdict"] == "consistent"
                and partial_payload["passed"] is False,
                "partial numeric verdict/overall pass distinction",
            )
            require(
                "Source content complete**: False"
                in partial_md.read_text(encoding="utf-8"),
                "partial Markdown lacks content status",
            )
            return (
                "default rejected 384/400 with integrity error; explicit partial "
                "shows schedule=true content=false, numeric=consistent overall=fail"
            )

        record("whole-step loss and three integrity states", check_integrity)

        def load_records(path: Path) -> list[dict[str, Any]]:
            return [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

        def independent_sum(
            records: list[dict[str, Any]], normalization: str
        ) -> tuple[float, dict[str, float]]:
            groups: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
            batches: dict[str, list[float]] = defaultdict(list)
            for row in records:
                groups[(row["step"], row["group_id"])].append(row)
                grouping = row["metadata"]["native_grouping"]
                if normalization == "batch":
                    if grouping.get("advantage_batch_id"):
                        batch_id = str(grouping["advantage_batch_id"])
                    elif "generation_batch_index" in grouping:
                        batch_id = f"generation_batch_{grouping['generation_batch_index']}"
                    else:
                        batch_id = f"native_step_{row['step']}"
                    batches[batch_id].append(row["total_reward"])
            batch_std = {
                key: statistics.stdev(values) for key, values in batches.items()
            }
            total = 0.0
            by_group: dict[str, float] = {}
            for (_, group_id), candidates in groups.items():
                values = [row["total_reward"] for row in candidates]
                mean = statistics.fmean(values)
                if normalization == "group":
                    denominator: float | None = statistics.stdev(values)
                elif normalization == "batch":
                    grouping = candidates[0]["metadata"]["native_grouping"]
                    if grouping.get("advantage_batch_id"):
                        batch_id = str(grouping["advantage_batch_id"])
                    elif "generation_batch_index" in grouping:
                        batch_id = f"generation_batch_{grouping['generation_batch_index']}"
                    else:
                        batch_id = f"native_step_{candidates[0]['step']}"
                    denominator = batch_std[batch_id]
                else:
                    denominator = None
                if denominator is None:
                    subtotal = sum(abs(value - mean) for value in values)
                else:
                    subtotal = sum(
                        abs((value - mean) / (denominator + 0.0001))
                        for value in values
                    )
                by_group[group_id] = subtotal
                total += subtotal
            return total, by_group

        # This conversion output is produced and checked in the previous test.
        new_a = temp / "full.jsonl"

        def check_normalization(label_for_run: str) -> None:
            normalization, expected_value = EXPECTED[label_for_run]
            source = new_a if label_for_run == "A" else proxies[label_for_run]
            records = load_records(source)
            independent_total, independent_groups = independent_sum(
                records, normalization
            )
            require(
                abs(independent_total - expected_value) < 1e-6,
                f"independent total {independent_total} != {expected_value}",
            )
            json_out = temp / f"diagnose_{label_for_run}.json"
            md_out = temp / f"diagnose_{label_for_run}.md"
            diagnosed = invoke(
                "diagnose",
                source,
                "--eps",
                "0.0001",
                "--std-ddof",
                "1",
                "--normalization",
                normalization,
                "--json",
                json_out,
                "--out",
                md_out,
            )
            require(diagnosed.returncode == 0, _decode(diagnosed.stderr))
            payload = json.loads(json_out.read_text(encoding="utf-8"))
            require(
                payload["config"]["normalization"] == normalization
                and payload["config"]["config_source"] == "cli:diagnose",
                "diagnostic normalization/config source",
            )
            require(
                approx_equal(payload["total_abs_advantage"], independent_total, 1e-10),
                f"CLI total {payload['total_abs_advantage']} != "
                f"independent {independent_total}",
            )
            for group in payload["group_index"]:
                independent = independent_groups[group["group_id"]]
                require(
                    approx_equal(group["total_abs_advantage"], independent, 1e-10),
                    f"group {group['group_id']} total mismatch",
                )
                require(
                    group["normalization"] == normalization,
                    f"group {group['group_id']} normalization metadata",
                )
            audit_json = temp / f"audit_{label_for_run}.json"
            audited = invoke(
                "audit-advantages",
                source,
                *audit_options,
                "--normalization",
                normalization,
                "--json",
                audit_json,
            )
            require(audited.returncode == 0, _decode(audited.stderr))
            audit_payload = json.loads(audit_json.read_text(encoding="utf-8"))
            require(
                audit_payload["verdict"] == "consistent"
                and audit_payload["config"]["normalization"] == normalization
                and audit_payload["config"]["config_source"]
                == "cli:audit-advantages",
                "audit normalization/config source",
            )
            audit_sum = sum(
                abs(item["recomputed_advantage"])
                for group in audit_payload["groups"]
                for item in group["items"]
            )
            require(
                approx_equal(audit_sum, independent_total, 1e-10),
                f"audit sum {audit_sum} != independent {independent_total}",
            )
            return (
                f"{normalization}: total={independent_total:.10f}, "
                f"{len(independent_groups)} groups independently matched"
            )

        for label in ("A", "C1", "C2"):
            record(f"shared normalization {label}", lambda label=label: check_normalization(label))

        def check_required_batch_boundary() -> str:
            source = proxies["C2"]
            records = load_records(source)
            records[0]["metadata"]["native_grouping"]["batch_boundaries_verified"] = False
            records[0]["metadata"]["native_grouping"]["provenance_verified"] = False
            records[0]["metadata"]["native_grouping"]["schedule_verified"] = False
            tampered = temp / "unverified_batch.json"
            tampered.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
                encoding="utf-8",
            )
            output = temp / "unverified_batch_diagnostic.json"
            diagnosed = invoke(
                "diagnose",
                tampered,
                "--eps",
                "0.0001",
                "--std-ddof",
                "1",
                "--normalization",
                "batch",
                "--json",
                output,
            )
            require(diagnosed.returncode != 0, "unverified batch boundaries were accepted")
            require(not output.exists(), "unverified batch left diagnostic output")
            return "batch mode rejected an artifact without verified boundaries"

        record("batch boundary negative control", check_required_batch_boundary)

        def check_combined_anomaly() -> str:
            records = load_records(new_a)[:4]
            require(
                len({(row["step"], row["group_id"]) for row in records}) == 1,
                "A first four rows are not one group",
            )
            missing = json.loads(json.dumps(records))
            combined = json.loads(json.dumps(records))
            original = records[0]["logged_advantage"]
            combined[0]["logged_advantage"] = original + 9.0
            combined[1]["logged_advantage"] = None
            missing[1]["logged_advantage"] = None

            def write_case(name: str, rows: list[dict[str, Any]]) -> Path:
                path = temp / name
                path.write_text(
                    "".join(
                        json.dumps(row, ensure_ascii=False) + "\n" for row in rows
                    ),
                    encoding="utf-8",
                )
                return path

            combined_source = write_case("combined.jsonl", combined)
            json_out = temp / "combined_audit.json"
            md_out = temp / "combined_audit.md"
            result = invoke(
                "audit-advantages",
                combined_source,
                *audit_options,
                "--json",
                json_out,
                "--out",
                md_out,
            )
            require(result.returncode == 1, "combined anomaly must exit nonzero")
            payload = json.loads(json_out.read_text(encoding="utf-8"))
            require(
                payload["verdict"] == "inconsistent" and payload["passed"] is False,
                f"combined verdict: {payload['verdict']}",
            )
            require(
                payload["groups_outside_tolerance"] == 1
                and payload["groups_missing_logged_advantage"] == 1
                and payload["groups_with_mixed_evidence"] == 1,
                "combined aggregate counters",
            )
            group = payload["groups"][0]
            require(
                group["status"] == "outside_tolerance"
                and group["inconsistent_records"] == 1
                and group["missing_logged_advantage_records"] == 1,
                "combined group status/counters",
            )
            missing_item = next(
                item for item in group["items"] if item["logged_advantage"] is None
            )
            require(
                missing_item["deviation"] is None
                and isinstance(missing_item["recomputed_advantage"], float),
                "missing item must retain recomputation and null deviation",
            )
            markdown = md_out.read_text(encoding="utf-8")
            require(
                "Verdict**: `inconsistent`" in markdown
                and "confirmed" in markdown.lower()
                and "missing" in markdown.lower(),
                "combined Markdown must disclose both evidence parts",
            )

            missing_source = write_case("missing.jsonl", missing)
            missing_json = temp / "missing_audit.json"
            missing_result = invoke(
                "audit-advantages",
                missing_source,
                *audit_options,
                "--json",
                missing_json,
            )
            require(missing_result.returncode == 1, "missing-only must not pass")
            missing_payload = json.loads(missing_json.read_text(encoding="utf-8"))
            require(
                missing_payload["verdict"] == "insufficient_evidence"
                and missing_payload["groups_outside_tolerance"] == 0
                and missing_payload["groups_missing_logged_advantage"] == 1,
                "missing-only verdict/counters",
            )

            uncomputable = json.loads(json.dumps(records))
            for row in uncomputable:
                row["task_reward"] = None
            uncomputable_source = write_case("unavailable.jsonl", uncomputable)
            unavailable_json = temp / "unavailable_audit.json"
            unavailable_result = invoke(
                "audit-advantages",
                uncomputable_source,
                *audit_options,
                "--json",
                unavailable_json,
            )
            require(unavailable_result.returncode == 1, "unavailable audit must not pass")
            unavailable_payload = json.loads(unavailable_json.read_text(encoding="utf-8"))
            require(
                unavailable_payload["verdict"] == "unavailable"
                and unavailable_payload["passed"] is None
                and unavailable_payload["groups_outside_tolerance"] == 0
                and unavailable_payload["groups_missing_logged_advantage"] == 0,
                "unavailable verdict must not invent anomaly counts",
            )
            return (
                "confirmed deviation + missing evidence -> inconsistent/nonzero; "
                "missing-only -> insufficient; uncomputable -> unavailable"
            )

        record("combined anomaly and evidence priority", check_combined_anomaly)

    summary = {
        "environment": {
            "python_executable": str(python),
            "python_version": environment["python"],
            "imported_module": environment["module"],
            "package_version": environment["version"],
            "cli_executable": str(cli) if cli is not None else None,
            "cli_command": base_command,
            "cli_version_output": _decode(version.stdout) if version.returncode == 0 else None,
        },
        "checks": checks,
        "passed": all(check["passed"] for check in checks),
    }
    if args.report is not None:
        target = args.report.resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    print(
        f"V5.1.1 CLI review: {sum(check['passed'] for check in checks)}/"
        f"{len(checks)} checks passed"
    )
    return 0 if summary["passed"] else 1


def approx_equal(actual: object, expected: float, abs_tolerance: float) -> bool:
    """Stdlib finite-number comparison without importing pytest."""
    if not isinstance(actual, (int, float)) or isinstance(actual, bool):
        return False
    return math.isclose(
        float(actual), expected, rel_tol=0.0, abs_tol=abs_tolerance
    )


if __name__ == "__main__":
    raise SystemExit(main())
