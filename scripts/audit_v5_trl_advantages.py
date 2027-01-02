"""Independent arithmetic audit of native TRL per-completion advantages.

This script does not import VeriRL, torch, or the training package. It reads the
trainer's native per-completion rows and recomputes scalar GRPO advantages with
Python's math module. Optional pyarrow is used only to decode parquet.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import OrderedDict
from pathlib import Path
from typing import Any

RESERVED = {
    "step",
    "prompt",
    "completion",
    "advantage",
    "_native_source_file",
    "_native_source_row",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _read_parquet(path: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Reading native parquet requires optional pyarrow.") from exc
    if path.is_dir():
        search = path / "completions" if (path / "completions").is_dir() else path
        files = sorted(search.glob("*.parquet"))
    else:
        files = [path]
    if not files:
        raise FileNotFoundError(f"No native parquet files found at {path}.")
    rows: list[dict[str, Any]] = []
    hashes: dict[str, str] = {}
    for file_path in files:
        hashes[file_path.name] = _sha256(file_path)
        table = pq.read_table(file_path)
        for row in table.to_pylist():
            rows.append(row)
    return rows, hashes


def _reward_columns(rows: list[dict[str, Any]]) -> list[str]:
    columns = [
        key
        for key in rows[0]
        if key not in RESERVED and not key.startswith("_")
    ]
    if not columns:
        raise ValueError("No reward columns found.")
    for row in rows:
        for key in columns:
            value = row.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Native reward {key!r} is not numeric in every row.")
    return columns


def _load(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if path.is_dir() or path.suffix.lower() == ".parquet":
        rows, hashes = _read_parquet(path)
        return rows, {"kind": "native_parquet", "files_sha256": hashes}
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        return _read_jsonl(path), {
            "kind": "native_jsonl_export",
            "sha256": _sha256(path),
        }
    raise ValueError(f"Unsupported native log path: {path}")


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} is not numeric: {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} is not finite: {value!r}")
    return result


def _weights(items: list[str]) -> dict[str, float]:
    result: dict[str, float] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Weight must be NAME=VALUE, got {item!r}")
        name, raw = item.split("=", 1)
        result[name] = float(raw)
    return result


def _mean(values: list[float]) -> float:
    return math.fsum(values) / len(values)


def _std(values: list[float], mean: float, ddof: int) -> float:
    if len(values) <= ddof:
        raise ValueError(f"ddof={ddof} requires more than {ddof} rewards.")
    squared = math.fsum((value - mean) ** 2 for value in values)
    return math.sqrt(squared / (len(values) - ddof))


def _compare_export(
    rows: list[dict[str, Any]],
    jsonl_path: Path,
    columns: list[str],
) -> dict[str, Any]:
    exported = _read_jsonl(jsonl_path)
    mismatches: list[str] = []
    if len(exported) != len(rows):
        mismatches.append(f"row count {len(exported)} != {len(rows)}")
    fields = ["step", "prompt", "completion", "advantage", *columns]
    for row_index, (native_row, exported_row) in enumerate(
        zip(rows, exported, strict=False)
    ):
        for field in fields:
            native_value = native_row.get(field)
            exported_value = exported_row.get(field)
            if isinstance(native_value, float):
                if not isinstance(exported_value, (int, float)):
                    mismatches.append(f"row {row_index} {field}: type differs")
                    continue
                if abs(float(native_value) - float(exported_value)) > 1e-12:
                    mismatches.append(f"row {row_index} {field}: value differs")
            elif native_value != exported_value:
                mismatches.append(f"row {row_index} {field}: value differs")
    return {
        "jsonl_path": jsonl_path.name,
        "jsonl_sha256": _sha256(jsonl_path),
        "compared_fields": fields,
        "rows": len(rows),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches[:20],
        "passed": not mismatches,
    }


def audit(
    rows: list[dict[str, Any]],
    *,
    task_column: str,
    aux_weights: dict[str, float],
    num_generations: int,
    eps: float,
    ddof: int,
    tolerance: float,
) -> dict[str, Any]:
    if num_generations < 2:
        raise ValueError("num_generations must be >= 2.")
    columns = _reward_columns(rows)
    if task_column not in columns:
        raise ValueError(f"Task column {task_column!r} not in {columns}.")
    if task_column in aux_weights and aux_weights[task_column] != 1.0:
        raise ValueError("Task weight must be 1.0 for this scalar recomputation.")
    unknown = sorted(set(aux_weights) - set(columns))
    if unknown:
        raise ValueError(f"Unknown weighted columns: {unknown}")
    aux_columns = [column for column in columns if column != task_column]

    groups_raw: OrderedDict[int, list[dict[str, Any]]] = OrderedDict()
    for row in rows:
        step = row.get("step")
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError(f"Invalid native step: {step!r}")
        if step not in groups_raw:
            if groups_raw and step < next(reversed(groups_raw)):
                raise ValueError("Native rows are not non-decreasing by step.")
            groups_raw[step] = []
        groups_raw[step].append(row)

    groups: list[dict[str, Any]] = []
    max_deviation = 0.0
    missing = 0
    outside = 0
    for step, step_rows in groups_raw.items():
        if len(step_rows) % num_generations:
            raise ValueError(
                f"Step {step} has {len(step_rows)} rows, not divisible by {num_generations}."
            )
        for group_index in range(len(step_rows) // num_generations):
            chunk = step_rows[
                group_index * num_generations : (group_index + 1) * num_generations
            ]
            prompts = {row["prompt"] for row in chunk}
            if len(prompts) != 1:
                raise ValueError(f"Step {step} group {group_index} mixes prompts.")
            totals: list[float] = []
            for row in chunk:
                reward = _finite_float(row[task_column], task_column)
                for column in aux_columns:
                    reward += aux_weights.get(column, 1.0) * _finite_float(
                        row[column], column
                    )
                totals.append(reward)
            mean = _mean(totals)
            std = _std(totals, mean, ddof)
            recomputed = [(value - mean) / (std + eps) for value in totals]
            items: list[dict[str, Any]] = []
            group_max = 0.0
            group_missing = False
            for candidate_index, (row, total, computed) in enumerate(
                zip(chunk, totals, recomputed, strict=True)
            ):
                native_advantage = row.get("advantage")
                if native_advantage is None:
                    group_missing = True
                    missing += 1
                    deviation = None
                else:
                    native_value = _finite_float(native_advantage, "advantage")
                    deviation = abs(computed - native_value)
                    group_max = max(group_max, deviation)
                    max_deviation = max(max_deviation, deviation)
                items.append(
                    {
                        "completion_id": f"c{candidate_index}",
                        "task_reward": _finite_float(row[task_column], task_column),
                        "aux_rewards": {
                            column: _finite_float(row[column], column)
                            for column in aux_columns
                        },
                        "total_reward": total,
                        "recomputed_advantage": computed,
                        "native_advantage": native_advantage,
                        "abs_deviation": deviation,
                        "native_source_row": row.get("_native_source_row"),
                    }
                )
            if group_missing:
                status = "missing_native_advantage"
            elif group_max <= tolerance:
                status = "within_tolerance"
            else:
                status = "outside_tolerance"
                outside += 1
            groups.append(
                {
                    "step": step,
                    "group_index": group_index,
                    "prompt_sha256": hashlib.sha256(
                        chunk[0]["prompt"].encode("utf-8")
                    ).hexdigest(),
                    "group_size": num_generations,
                    "reward_mean": mean,
                    "reward_std": std,
                    "std_ddof": ddof,
                    "eps": eps,
                    "status": status,
                    "max_abs_deviation": group_max if not group_missing else None,
                    "items": items,
                }
            )
    return {
        "task_column": task_column,
        "aux_reward_weights": {
            column: aux_weights.get(column, 1.0) for column in aux_columns
        },
        "num_generations": num_generations,
        "eps": eps,
        "std_ddof": ddof,
        "tolerance": tolerance,
        "total_records": len(rows),
        "total_groups": len(groups),
        "groups_outside_tolerance": outside,
        "missing_native_advantages": missing,
        "max_abs_deviation": max_deviation,
        "passed": bool(groups) and outside == 0 and missing == 0,
        "groups": groups,
    }


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Independent Native TRL Advantage Audit",
        "",
        "No `verirl`, `torch`, or `trl` import is used for the recomputation. "
        "PyArrow decodes native parquet values; arithmetic uses Python's math module.",
        "",
        f"- Task column: `{report['task_column']}`",
        f"- Auxiliary weights: `{json.dumps(report['aux_reward_weights'])}`",
        f"- Groups: {report['total_groups']} / records: {report['total_records']}",
        f"- Epsilon: {report['eps']:g}; std ddof: {report['std_ddof']}",
        f"- Absolute tolerance: {report['tolerance']:g}",
        f"- Groups outside tolerance: {report['groups_outside_tolerance']}",
        f"- Missing native advantages: {report['missing_native_advantages']}",
        f"- Maximum absolute deviation: {report['max_abs_deviation']:.12g}",
        f"- Passed: {report['passed']}",
        "",
    ]
    if report.get("jsonl_comparison"):
        comparison = report["jsonl_comparison"]
        lines.extend(
            [
                "## Exported JSONL Integrity",
                "",
                f"- File: `{comparison['jsonl_path']}`",
                f"- Rows compared: {comparison['rows']}",
                f"- Mismatches: {comparison['mismatch_count']}",
                f"- Passed: {comparison['passed']}",
                "",
            ]
        )
    for group in report["groups"]:
        lines.extend(
            [
                f"## Step {group['step']}, group {group['group_index']}",
                "",
                f"- Prompt SHA-256: `{group['prompt_sha256']}`",
                f"- Mean reward: {group['reward_mean']:.12g}",
                f"- Standard deviation: {group['reward_std']:.12g} "
                f"(ddof={group['std_ddof']})",
                f"- Status: `{group['status']}`; maximum deviation: "
                f"{group['max_abs_deviation']}",
                "",
                "| Candidate | Task | Aux | Total | Recomputed | Native | Abs deviation |",
                "|---|---:|---|---:|---:|---:|---:|",
            ]
        )
        for item in group["items"]:
            aux = json.dumps(item["aux_rewards"], sort_keys=True)
            lines.append(
                f"| `{item['completion_id']}` | {item['task_reward']:.9g} | `{aux}` | "
                f"{item['total_reward']:.12g} | {item['recomputed_advantage']:.12g} | "
                f"{item['native_advantage']:.12g} | "
                f"{item['abs_deviation']:.3e} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--task-column", required=True)
    parser.add_argument("--aux-weight", action="append", default=[])
    parser.add_argument("--num-generations", type=int, required=True)
    parser.add_argument("--eps", type=float, required=True)
    parser.add_argument("--std-ddof", type=int, choices=[0, 1], required=True)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--min-groups", type=int, default=1)
    parser.add_argument("--compare-jsonl", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args()

    rows, source = _load(args.native)
    report = audit(
        rows,
        task_column=args.task_column,
        aux_weights=_weights(args.aux_weight),
        num_generations=args.num_generations,
        eps=args.eps,
        ddof=args.std_ddof,
        tolerance=args.tolerance,
    )
    report["source"] = source
    if args.compare_jsonl is not None:
        columns = _reward_columns(rows)
        report["jsonl_comparison"] = _compare_export(
            rows,
            args.compare_jsonl,
            columns,
        )
    report["minimum_group_requirement"] = args.min_groups
    report["passed"] = bool(
        report["passed"]
        and report["total_groups"] >= args.min_groups
        and report.get("jsonl_comparison", {}).get("passed", True)
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    args.out_md.write_text(_markdown(report), encoding="utf-8", newline="\n")
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "total_records",
                    "total_groups",
                    "groups_outside_tolerance",
                    "missing_native_advantages",
                    "max_abs_deviation",
                    "passed",
                )
            },
            indent=2,
        )
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
