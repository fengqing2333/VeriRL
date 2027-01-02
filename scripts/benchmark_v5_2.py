"""Benchmark explicitly synthetic V5.2 workbench report generation on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import tracemalloc
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from benchmark_v5_1 import _peak_working_set_bytes, generate  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(input_path: Path, out_html: Path, out_json: Path) -> dict[str, Any]:
    from verirl.schema import load_rollouts
    from verirl.visualization import (
        WorkbenchExperiment,
        WorkbenchLimits,
        build_workbench_data,
        export_workbench_html,
    )

    tracemalloc.start()
    total_started = time.perf_counter()
    started = time.perf_counter()
    records = load_rollouts(input_path)
    load_seconds = time.perf_counter() - started
    started = time.perf_counter()
    limits = WorkbenchLimits()
    data = build_workbench_data(
        [
            WorkbenchExperiment(
                label="Synthetic benchmark",
                records=records,
                normalization="group",
                eps=1e-4,
                std_ddof=1,
                config_source="benchmark:api",
                source_name=input_path.name,
            )
        ],
        eps=1e-4,
        std_ddof=1,
        tolerance=1e-5,
        title="VeriRL V5.2 synthetic benchmark",
        config_source="benchmark:api",
        limits=limits,
        generated_at="2027-01-02T00:00:00+00:00",
    )
    build_seconds = time.perf_counter() - started
    started = time.perf_counter()
    export_workbench_html(data, out_html, json_path=out_json)
    write_seconds = time.perf_counter() - started
    total_seconds = time.perf_counter() - total_started
    _, tracemalloc_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    process_peak = _peak_working_set_bytes()
    experiment = data["experiments"][0]
    return {
        "input": str(input_path),
        "input_bytes": input_path.stat().st_size,
        "input_sha256": _sha256(input_path),
        "synthetic": True,
        "records": len(records),
        "steps": experiment["overview"]["num_steps"],
        "groups_total": experiment["groups_total"],
        "groups_displayed": experiment["groups_displayed"],
        "candidate_rows_displayed": experiment["candidate_rows_displayed"],
        "audit_verdict": experiment["audit"]["verdict"],
        "privacy_mode": (
            "sanitized_samples" if data["privacy"]["include_samples"] else "responses_hidden"
        ),
        "html": str(out_html),
        "html_bytes": out_html.stat().st_size,
        "html_sha256": _sha256(out_html),
        "backend_json": str(out_json),
        "backend_json_bytes": out_json.stat().st_size,
        "limits": limits.to_dict(),
        "seconds": {
            "load": load_seconds,
            "build": build_seconds,
            "serialize_and_write": write_seconds,
            "total": total_seconds,
        },
        "memory": {
            "tracemalloc_peak_mib": tracemalloc_peak / (1024**2),
            "process_peak_working_set_mib": (
                None if process_peak is None else process_peak / (1024**2)
            ),
        },
        "environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "machine": platform.machine(),
            "logical_cpu_count": os.cpu_count(),
        },
        "note": (
            "Single-process local measurement. Aggregate statistics cover all rows; "
            "group and candidate detail lists are explicitly bounded."
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    generate_parser = subparsers.add_parser("generate")
    generate_parser.add_argument("--out", type=Path, required=True)
    generate_parser.add_argument("--rows", type=int, required=True)
    generate_parser.add_argument("--label", default="synthetic_v52_benchmark")
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--input", type=Path, required=True)
    run_parser.add_argument("--html", type=Path, required=True)
    run_parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "generate":
        started = time.perf_counter()
        generate(args.out, args.rows, label=args.label)
        print(
            json.dumps(
                {
                    "out": str(args.out),
                    "rows": args.rows,
                    "bytes": args.out.stat().st_size,
                    "seconds": time.perf_counter() - started,
                    "synthetic": True,
                },
                indent=2,
            )
        )
        return 0
    args.html.parent.mkdir(parents=True, exist_ok=True)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    report = run(args.input, args.html, args.json)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
