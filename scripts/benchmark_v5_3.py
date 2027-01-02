"""Generate explicitly synthetic V5.3 logs and measure the bounded stream."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import statistics
import sys
import time
import tracemalloc
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from benchmark_v5_1 import _peak_working_set_bytes  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def generate(
    path: Path,
    rows: int,
    *,
    label: str,
    seed: int,
    groups_per_step: int = 4,
) -> dict[str, Any]:
    """Write fixed group-size-four synthetic rows using one recorded PRNG seed."""
    if rows < 4 or rows % 4:
        raise ValueError("rows must be a positive multiple of four")
    if not label.strip():
        raise ValueError("label must be non-empty")
    if groups_per_step < 1:
        raise ValueError("groups_per_step must be >= 1")
    started = time.perf_counter()
    rng = random.Random(seed)
    modes = [
        ([0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 1.0, 1.0]),
        ([1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]),
        ([1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]),
        ([0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]),
        ([1.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 1.0]),
    ]
    groups = rows // 4
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for group_index in range(groups):
            tasks, auxiliaries = modes[rng.randrange(len(modes))]
            totals = [task + 0.25 * aux for task, aux in zip(tasks, auxiliaries, strict=True)]
            mean = math.fsum(totals) / 4.0
            std = statistics.stdev(totals)
            advantages = [(value - mean) / (std + 1e-4) for value in totals]
            step = group_index // groups_per_step
            group_id = f"{label}_g{group_index:08d}"
            prompt_id = f"{label}_p{group_index:08d}"
            for candidate in range(4):
                record = {
                    "step": step,
                    "prompt_id": prompt_id,
                    "group_id": group_id,
                    "completion_id": f"c{candidate}",
                    "prompt": f"Synthetic V5.3 prompt {group_index}",
                    "completion": f"synthetic-v53-{group_index % 97}-{candidate}",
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
                        "group_id": "@declared:synthetic_v53_group",
                        "prompt_id": "@declared:synthetic_v53_prompt",
                    },
                    "truncated": False,
                    "metadata": {
                        "synthetic": True,
                        "benchmark_label": label,
                        "generator_seed": seed,
                        "completion_tokens_source": "declared_synthetic",
                    },
                }
                handle.write(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                        allow_nan=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
    seconds = time.perf_counter() - started
    return {
        "out": str(path),
        "rows": rows,
        "groups": groups,
        "groups_per_step": groups_per_step,
        "seed": seed,
        "label": label,
        "bytes": path.stat().st_size,
        "average_row_bytes": path.stat().st_size / rows,
        "sha256": sha256(path),
        "seconds": seconds,
        "synthetic": True,
    }


def run(input_path: Path, html_path: Path, json_path: Path) -> dict[str, Any]:
    from verirl.streaming import StreamingConfig, StreamingLimits, stream_rollouts
    from verirl.streaming_html import export_stream_report

    tracemalloc.start()
    total_started = time.perf_counter()
    started = time.perf_counter()
    data = stream_rollouts(
        input_path,
        config=StreamingConfig(
            normalization="group",
            eps=1e-4,
            std_ddof=1,
            tolerance=1e-5,
            config_source="benchmark:v5.3",
        ),
        limits=StreamingLimits(
            max_detail_groups=100,
            max_candidates_per_group=50,
            max_source_lines_per_group=40,
            max_group_records_in_memory=4096,
        ),
        title="VeriRL V5.3 synthetic streaming benchmark",
        generated_at="2027-01-02T00:00:00+00:00",
    )
    stream_seconds = time.perf_counter() - started
    started = time.perf_counter()
    export_stream_report(data, html_path, json_path=json_path)
    serialize_seconds = time.perf_counter() - started
    total_seconds = time.perf_counter() - total_started
    _, traced_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    process_peak = _peak_working_set_bytes()
    return {
        "input": str(input_path),
        "input_bytes": input_path.stat().st_size,
        "input_sha256": sha256(input_path),
        "synthetic": True,
        "records": data["total_records"],
        "steps": data["num_steps"],
        "groups_total": data["total_groups"],
        "groups_displayed": data["groups_displayed"],
        "candidate_rows_displayed": data["candidate_rows_displayed"],
        "audit_verdict": data["audit"]["verdict"],
        "mean_total_reward": data["mean_total_reward"],
        "total_abs_advantage": data["total_abs_advantage"],
        "scaled_total_abs_advantage": data["scaled_total_abs_advantage"],
        "group_stats": data["group_stats"],
        "privacy_mode": (
            "sanitized_samples" if data["privacy"]["include_samples"] else "responses_hidden"
        ),
        "html": str(html_path),
        "html_bytes": html_path.stat().st_size,
        "html_sha256": sha256(html_path),
        "backend_json": str(json_path),
        "backend_json_bytes": json_path.stat().st_size,
        "temporary_disk_peak_bytes": data["resources"]["temporary_disk_peak_bytes"],
        "temporary_files_created": data["resources"]["temporary_files_created"],
        "seconds": {
            "read_and_validate": data["resources"]["parse_seconds"],
            "compute_and_group": data["resources"]["compute_seconds"],
            "stream_total": stream_seconds,
            "serialize_and_write": serialize_seconds,
            "total": total_seconds,
        },
        "throughput_records_per_second": data["total_records"] / total_seconds,
        "memory": {
            "tracemalloc_peak_mib": traced_peak / (1024**2),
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
            "Single-process local measurement of explicitly synthetic rows. "
            "All aggregates cover full input; only named/candidate details are bounded."
        ),
    }


def _compare_tree(
    full: Any,
    stream: Any,
    *,
    path: str,
    abs_tol: float,
    differences: list[str],
) -> None:
    """Compare shared report fields, separating real mismatches from float noise."""
    if type(full) in (int, float) and type(stream) in (int, float):
        if not math.isfinite(float(full)) or not math.isfinite(float(stream)):
            differences.append(f"{path}: non-finite numeric value")
        elif abs(float(full) - float(stream)) > abs_tol:
            differences.append(f"{path}: full={full!r} stream={stream!r}")
        return
    if isinstance(full, dict) and isinstance(stream, dict):
        for key in sorted(set(full) & set(stream)):
            _compare_tree(
                full[key],
                stream[key],
                path=f"{path}.{key}",
                abs_tol=abs_tol,
                differences=differences,
            )
        return
    if isinstance(full, list) and isinstance(stream, list):
        if len(full) != len(stream):
            differences.append(f"{path}: list lengths {len(full)} != {len(stream)}")
            return
        for index, (left, right) in enumerate(zip(full, stream, strict=True)):
            _compare_tree(
                left,
                right,
                path=f"{path}[{index}]",
                abs_tol=abs_tol,
                differences=differences,
            )
        return
    if full != stream:
        differences.append(f"{path}: full={full!r} stream={stream!r}")


def _max_numeric_difference(full: Any, stream: Any) -> float:
    if type(full) in (int, float) and type(stream) in (int, float):
        return abs(float(full) - float(stream))
    if isinstance(full, dict) and isinstance(stream, dict):
        return max(
            (_max_numeric_difference(full[key], stream[key]) for key in set(full) & set(stream)),
            default=0.0,
        )
    if isinstance(full, list) and isinstance(stream, list):
        return max(
            (
                _max_numeric_difference(left, right)
                for left, right in zip(full, stream, strict=False)
            ),
            default=0.0,
        )
    return 0.0


def compare_reports(
    full_path: Path,
    stream_path: Path,
    *,
    abs_tol: float = 1e-8,
) -> dict[str, Any]:
    """Compare global aggregates and every shared displayed group/candidate."""
    full_document = json.loads(full_path.read_text(encoding="utf-8"))
    stream_document = json.loads(stream_path.read_text(encoding="utf-8"))
    full = full_document["experiments"][0]
    stream = stream_document
    full_groups = {(row["step"], row["group_id"]): row for row in full["groups"]}
    stream_groups = {(row["step"], row["group_id"]): row for row in stream["groups"]}
    missing_from_full = sorted(stream_groups.keys() - full_groups.keys())
    if missing_from_full:
        raise ValueError(
            "Stream displayed groups are absent from the full displayed set: "
            f"{missing_from_full[:3]}"
        )
    common_keys = sorted(stream_groups)
    differences: list[str] = []
    for key in common_keys:
        full_group = full_groups[key]
        stream_group = stream_groups[key]
        _compare_tree(
            {name: value for name, value in full_group.items() if name != "candidates"},
            {name: value for name, value in stream_group.items() if name != "candidates"},
            path=f"groups[{key}]",
            abs_tol=abs_tol,
            differences=differences,
        )
        full_candidates = {row["completion_id"]: row for row in full_group["candidates"]}
        stream_candidates = {row["completion_id"]: row for row in stream_group["candidates"]}
        if not set(stream_candidates) <= set(full_candidates):
            differences.append(f"group {key}: stream candidate IDs are absent from full")
            continue
        for candidate_id in sorted(stream_candidates):
            left = full_candidates[candidate_id]
            right = stream_candidates[candidate_id]
            _compare_tree(
                left,
                {name: value for name, value in right.items() if name in left},
                path=f"groups[{key}].candidates[{candidate_id}]",
                abs_tol=abs_tol,
                differences=differences,
            )
    overview_keys = sorted(set(full["overview"]) & set(stream["overview"]))
    _compare_tree(
        {key: full["overview"][key] for key in overview_keys},
        {key: stream["overview"][key] for key in overview_keys},
        path="overview",
        abs_tol=abs_tol,
        differences=differences,
    )
    if full["group_stats"] != stream["group_stats"]:
        differences.append("group_stats differ")
    audit_fields = [
        "available",
        "compared_groups",
        "compared_records",
        "content_complete",
        "groups_insufficient_size",
        "groups_missing_logged_advantage",
        "groups_outside_tolerance",
        "groups_with_mixed_evidence",
        "max_abs_deviation",
        "passed",
        "reason",
        "record_coverage",
        "records_missing_logged_advantage",
        "records_with_logged_advantage",
        "schedule_verified",
        "total_groups",
        "total_records",
        "verdict",
        "within_tolerance_groups",
    ]
    _compare_tree(
        {key: full["audit"][key] for key in audit_fields},
        {key: stream["audit"][key] for key in audit_fields},
        path="audit",
        abs_tol=abs_tol,
        differences=differences,
    )
    anomalies = [
        {
            "step": row["step"],
            "group_id": row["group_id"],
            "anomaly_types": row["anomaly_types"],
            "severity": row["severity"],
            "audit_status": row["audit_status"],
        }
        for row in stream["groups"]
    ]
    anomalies_agree = all(
        {
            key: full_groups[(row["step"], row["group_id"])][key]
            for key in ("anomaly_types", "severity", "audit_status")
        }
        == {
            key: stream_groups[(row["step"], row["group_id"])][key]
            for key in ("anomaly_types", "severity", "audit_status")
        }
        for row in stream["groups"]
    )
    if not anomalies_agree:
        differences.append("shared anomaly identifiers/types/severities differ")
    return {
        "full_report": str(full_path),
        "stream_report": str(stream_path),
        "absolute_tolerance": abs_tol,
        "passed": not differences,
        "differences": differences,
        "shared_groups": len(common_keys),
        "full_displayed_groups": len(full_groups),
        "stream_displayed_groups": len(stream_groups),
        "full_displayed_group_limit": full["groups_displayed"],
        "shared_candidate_rows": sum(len(stream_groups[key]["candidates"]) for key in common_keys),
        "group_numeric_max_difference": max(
            (
                _max_numeric_difference(
                    {k: v for k, v in full_groups[key].items() if k != "candidates"},
                    {k: v for k, v in stream_groups[key].items() if k != "candidates"},
                )
                for key in common_keys
            ),
            default=0.0,
        ),
        "overview_fields": overview_keys,
        "overview_numeric_max_difference": _max_numeric_difference(
            {key: full["overview"][key] for key in overview_keys},
            {key: stream["overview"][key] for key in overview_keys},
        ),
        "counterfactual_fields": [
            key
            for key in overview_keys
            if "scaled" in key or "ratio" in key or "abs_advantage" in key
        ],
        "group_stats_equal": full["group_stats"] == stream["group_stats"],
        "audit_equal_on_shared_fields": not any(item.startswith("audit.") for item in differences),
        "shared_anomaly_groups": anomalies,
        "shared_anomaly_groups_agree": anomalies_agree,
        "note": (
            "Only the bounded displayed groups in both reports are compared. "
            "Global aggregates cover the complete input; anomaly IDs are not "
            "an exhaustive index of every group in the full run."
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--rows", type=int, required=True)
    gen.add_argument("--label", default="synthetic_v53")
    gen.add_argument("--seed", type=int, default=20270303)
    gen.add_argument("--groups-per-step", type=int, default=4)
    measure = sub.add_parser("run")
    measure.add_argument("--input", type=Path, required=True)
    measure.add_argument("--html", type=Path, required=True)
    measure.add_argument("--json", type=Path, required=True)
    compare = sub.add_parser("compare")
    compare.add_argument("--full", type=Path, required=True)
    compare.add_argument("--stream", type=Path, required=True)
    compare.add_argument("--out", type=Path, required=True)
    compare.add_argument("--abs-tol", type=float, default=1e-8)
    args = parser.parse_args(argv)
    if args.command == "generate":
        print(
            json.dumps(
                generate(
                    args.out,
                    args.rows,
                    label=args.label,
                    seed=args.seed,
                    groups_per_step=args.groups_per_step,
                ),
                indent=2,
            )
        )
        return 0
    if args.command == "compare":
        result = compare_reports(args.full, args.stream, abs_tol=args.abs_tol)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(
            json.dumps(
                {key: value for key, value in result.items() if key != "shared_anomaly_groups"},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0 if result["passed"] else 1
    args.html.parent.mkdir(parents=True, exist_ok=True)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps(run(args.input, args.html, args.json), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
