"""Generate explicitly synthetic logs and benchmark the V5.1 CPU pipeline."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
import tracemalloc
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _group_values(group_index: int) -> tuple[list[float], list[float]]:
    mode = group_index % 5
    tasks = [
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0],
    ][mode]
    auxiliaries = [
        [1.0, 0.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0],
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
    ][mode]
    return tasks, auxiliaries


def generate(path: Path, rows: int, *, label: str) -> None:
    if rows < 4 or rows % 4:
        raise ValueError("rows must be a positive multiple of four")
    if not label.strip():
        raise ValueError("label must be non-empty")
    path.parent.mkdir(parents=True, exist_ok=True)
    groups = rows // 4
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for group_index in range(groups):
            tasks, auxiliaries = _group_values(group_index)
            totals = [task + 0.25 * aux for task, aux in zip(tasks, auxiliaries, strict=True)]
            mean = math.fsum(totals) / 4
            std = statistics.stdev(totals)
            advantages = [(total - mean) / (std + 1e-4) for total in totals]
            for candidate in range(4):
                record = {
                    "step": group_index // 4,
                    "prompt_id": f"{label}_p{group_index:08d}",
                    "group_id": f"{label}_g{group_index:08d}",
                    "completion_id": f"c{candidate}",
                    "prompt": f"Synthetic benchmark prompt {group_index}",
                    "completion": f"synthetic-{group_index % 97}-{candidate}",
                    "completion_tokens": 3,
                    "task_reward": tasks[candidate],
                    "aux_rewards": {"style": auxiliaries[candidate]},
                    "total_reward": totals[candidate],
                    "action_type": "answer",
                    "error_tag": "none",
                    "eval_success": None,
                    "logged_advantage": advantages[candidate],
                    "aux_weights": {"style": 0.25},
                    "group_size": 4,
                    "source_line": group_index * 4 + candidate + 1,
                    "source_fields": {
                        "group_id": "@declared:synthetic_benchmark_group",
                        "prompt_id": "@declared:synthetic_benchmark_prompt",
                    },
                    "truncated": False,
                    "metadata": {
                        "synthetic": True,
                        "benchmark_label": label,
                        "completion_tokens_source": "declared_synthetic",
                    },
                }
                handle.write(
                    json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
                )


def _peak_working_set_bytes() -> int | None:
    if os.name != "nt":
        return None

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(ProcessMemoryCounters)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ProcessMemoryCounters),
        ctypes.c_ulong,
    ]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_bool
    process = kernel32.GetCurrentProcess()
    if not psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb):
        return None
    return int(counters.PeakWorkingSetSize)


def run(path: Path, *, eps: float, std_ddof: int, tolerance: float) -> dict[str, Any]:
    from verirl.diagnostics import (
        AdvantageAuditConfig,
        DiagnosticConfig,
        analyze_rollouts,
        audit_logged_advantages,
    )
    from verirl.schema import load_rollouts

    tracemalloc.start()
    total_started = time.perf_counter()
    started = time.perf_counter()
    records = load_rollouts(path)
    load_seconds = time.perf_counter() - started
    started = time.perf_counter()
    diagnostic = analyze_rollouts(
        records,
        DiagnosticConfig(eps=eps, std_ddof=std_ddof),
    )
    diagnose_seconds = time.perf_counter() - started
    started = time.perf_counter()
    audit = audit_logged_advantages(
        records,
        AdvantageAuditConfig(
            eps=eps,
            std_ddof=std_ddof,
            tolerance=tolerance,
            normalization="group",
        ),
    )
    audit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    diagnostic_json = diagnostic.to_json(indent=None)
    audit_json = json.dumps(
        audit.to_dict(), ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    serialize_seconds = time.perf_counter() - started
    total_seconds = time.perf_counter() - total_started
    _, tracemalloc_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_working_set = _peak_working_set_bytes()
    digest = hashlib.sha256()
    digest.update(diagnostic_json.encode("utf-8"))
    digest.update(b"\n")
    digest.update(audit_json.encode("utf-8"))
    stats = diagnostic.group_stats
    return {
        "input": path.name,
        "input_bytes": path.stat().st_size,
        "synthetic": True,
        "records": len(records),
        "groups": None if stats is None else stats.total_groups,
        "audit_verdict": audit.verdict,
        "audit_compared_groups": audit.compared_groups,
        "audit_max_abs_deviation": audit.max_abs_deviation,
        "all_wrong_aux_var_groups": (
            None if stats is None else stats.all_wrong_aux_var_groups
        ),
        "report_json_bytes": len(diagnostic_json.encode("utf-8"))
        + len(audit_json.encode("utf-8")),
        "report_digest_sha256": digest.hexdigest(),
        "seconds": {
            "load": load_seconds,
            "diagnose": diagnose_seconds,
            "audit": audit_seconds,
            "serialize": serialize_seconds,
            "total": total_seconds,
        },
        "memory": {
            "tracemalloc_peak_mib": tracemalloc_peak / (1024**2),
            "process_peak_working_set_mib": (
                None if peak_working_set is None else peak_working_set / (1024**2)
            ),
        },
        "environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "machine": platform.machine(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    generate_parser = subparsers.add_parser("generate")
    generate_parser.add_argument("--out", type=Path, required=True)
    generate_parser.add_argument("--rows", type=int, required=True)
    generate_parser.add_argument("--label", default="synthetic_v51_benchmark")
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--input", type=Path, required=True)
    run_parser.add_argument("--out", type=Path, required=True)
    run_parser.add_argument("--eps", type=float, default=1e-4)
    run_parser.add_argument("--std-ddof", type=int, choices=[0, 1], default=1)
    run_parser.add_argument("--tolerance", type=float, default=1e-5)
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
    report = run(
        args.input,
        eps=args.eps,
        std_ddof=args.std_ddof,
        tolerance=args.tolerance,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
