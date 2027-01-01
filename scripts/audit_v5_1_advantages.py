"""Independent scalar advantage audit for VeriRL V5.1 training evidence.

This program imports no ``verirl``, ``torch``, or ``trl`` code.  PyArrow is
used only to decode TRL's native parquet rows.  The reference arithmetic uses
Python's ``math`` module and the observed generation-batch sidecar.

Supported TRL 0.29.1 ``sum_then_normalize`` modes:

* group: (R_i - group_mean) / (group_std(ddof) + eps)
* batch: (R_i - group_mean) / (generation_batch_std(ddof) + eps)
* none:  R_i - group_mean
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Any

RESERVED = {
    "step",
    "prompt",
    "completion",
    "advantage",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_constant(token: str) -> None:
    raise ValueError(f"Non-standard JSON constant: {token!r}")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, parse_constant=_reject_constant)
            except ValueError as exc:
                raise ValueError(f"{path.name}:{line_number}: invalid JSON ({exc})") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}:{line_number}: expected an object")
            rows.append(row)
    return rows


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _positive(value: Any, name: str) -> float:
    result = _finite(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be > 0, got {result}")
    return result


def _nonnegative(value: Any, name: str) -> float:
    result = _finite(value, name)
    if result < 0.0:
        raise ValueError(f"{name} must be >= 0, got {result}")
    return result


def _read_native(
    path: Path,
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]], dict[str, Any]]:
    import pyarrow.parquet as pq

    if path.is_dir():
        search = path / "completions" if (path / "completions").is_dir() else path
        files = sorted(search.glob("*.parquet"))
    elif path.suffix.lower() == ".parquet":
        files = [path]
    else:
        raise ValueError(f"--native must be a parquet directory or file, got {path}")
    if not files:
        raise FileNotFoundError(f"No native parquet files found at {path}")
    rows: list[dict[str, Any]] = []
    file_hashes: dict[str, str] = {}
    origin: dict[int, dict[str, Any]] = {}
    for file_path in files:
        file_hashes[file_path.name] = _sha256(file_path)
        table = pq.read_table(file_path)
        for row_index, row in enumerate(table.to_pylist()):
            row["_independent_source_file"] = file_path.name
            row["_independent_source_row"] = row_index
            origin[len(rows)] = {
                "file": file_path.name,
                "row": row_index,
                "step": row.get("step"),
            }
            rows.append(row)
    return rows, origin, {"kind": "native_parquet", "files_sha256": file_hashes}


def _reward_columns(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        raise ValueError("Native log has no rows")
    columns = [
        key
        for key in rows[0]
        if key not in RESERVED and not key.startswith("_")
    ]
    if not columns:
        raise ValueError("Native log contains no reward columns")
    for row in rows:
        for column in columns:
            _finite(row.get(column), column)
    return columns


def _weights(items: list[str]) -> dict[str, float]:
    result: dict[str, float] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Weight must be NAME=VALUE, got {item!r}")
        name, raw = item.split("=", 1)
        if not name:
            raise ValueError(f"Empty weight name in {item!r}")
        result[name] = _finite(float(raw), f"weight {name}")
    return result


def _mean(values: list[float], name: str) -> float:
    if not values:
        raise ValueError(f"Cannot compute mean of empty {name}")
    result = math.fsum(value / len(values) for value in values)
    if not math.isfinite(result):
        raise ValueError(f"Overflow computing mean of {name}")
    return result


def _std(values: list[float], mean: float, ddof: int, name: str) -> float:
    if ddof not in (0, 1):
        raise ValueError(f"ddof must be 0 or 1, got {ddof!r}")
    if len(values) <= ddof:
        raise ValueError(f"ddof={ddof} needs more than {ddof} values for {name}")
    centered = [value - mean for value in values]
    if not all(math.isfinite(value) for value in centered):
        raise ValueError(f"Overflow centering {name}")
    scale = max(abs(value) for value in centered)
    if scale == 0.0:
        return 0.0
    variance = math.fsum((value / scale) ** 2 for value in centered) / (
        len(values) - ddof
    )
    if not math.isfinite(variance):
        raise ValueError(f"Overflow computing variance of {name}")
    result = scale * math.sqrt(variance)
    if not math.isfinite(result):
        raise ValueError(f"Overflow computing standard deviation of {name}")
    return result


def _sidecar_groups(
    rows: list[dict[str, Any]],
    path: Path,
    *,
    num_generations: int,
    reward_columns: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sidecar = _read_jsonl(path)
    if len(sidecar) != len(rows):
        raise ValueError(
            f"Sidecar has {len(sidecar)} rows but native parquet has {len(rows)}; "
            "cannot bind groups uniquely"
        )
    groups: OrderedDict[str, dict[str, Any]] = OrderedDict()
    for index, (native, side) in enumerate(zip(rows, sidecar, strict=True)):
        line = index + 1
        if side.get("schema_version") != 1:
            raise ValueError(f"Sidecar row {line}: unsupported schema_version")
        batch = side.get("generation_batch_index")
        group_index = side.get("group_index")
        candidate = side.get("candidate_index")
        for name, value in [
            ("generation_batch_index", batch),
            ("group_index", group_index),
            ("candidate_index", candidate),
        ]:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"Sidecar row {line}: invalid {name}")
        if candidate >= num_generations:
            raise ValueError(f"Sidecar row {line}: candidate out of range")
        group_id = side.get("group_id")
        prompt_id = side.get("prompt_id")
        if not isinstance(group_id, str) or not group_id:
            raise ValueError(f"Sidecar row {line}: invalid group_id")
        if not isinstance(prompt_id, str) or not prompt_id:
            raise ValueError(f"Sidecar row {line}: invalid prompt_id")
        if side.get("prompt") != native.get("prompt") or side.get("completion") != native.get(
            "completion"
        ):
            raise ValueError(f"Sidecar/native mismatch at row {line} in prompt or completion")
        rewards = side.get("rewards")
        if not isinstance(rewards, dict):
            raise ValueError(f"Sidecar row {line}: rewards must be an object")
        for column in reward_columns:
            if column not in rewards:
                raise ValueError(f"Sidecar row {line}: reward {column!r} absent")
            if _finite(rewards[column], column) != _finite(native.get(column), column):
                raise ValueError(f"Sidecar/native mismatch at row {line} in reward {column!r}")
        if _finite(side.get("advantage"), "sidecar.advantage") != _finite(
            native.get("advantage"), "advantage"
        ):
            raise ValueError(f"Sidecar/native mismatch at row {line} in advantage")
        if group_id not in groups:
            groups[group_id] = {
                "group_id": group_id,
                "prompt_id": prompt_id,
                "generation_batch_index": batch,
                "group_index": group_index,
                "prompt": native["prompt"],
                "rows": [],
            }
        group = groups[group_id]
        if (
            group["prompt_id"] != prompt_id
            or group["prompt"] != native["prompt"]
            or group["generation_batch_index"] != batch
            or group["group_index"] != group_index
        ):
            raise ValueError(f"Sidecar row {line}: inconsistent group metadata")
        if candidate != len(group["rows"]):
            raise ValueError(f"Sidecar row {line}: candidates are not in 0..n-1 order")
        group["rows"].append(native)
    group_list = list(groups.values())
    for group in group_list:
        if len(group["rows"]) != num_generations:
            raise ValueError(
                f"Sidecar group {group['group_id']!r} has {len(group['rows'])} rows, "
                f"expected {num_generations}"
            )
    return group_list, {
        "kind": "observed_generation_batch_sidecar",
        "path": path.name,
        "sha256": _sha256(path),
        "rows": len(sidecar),
    }


def _ordered_groups(
    rows: list[dict[str, Any]], num_generations: int
) -> list[dict[str, Any]]:
    by_step: OrderedDict[int, list[dict[str, Any]]] = OrderedDict()
    for row in rows:
        step = row.get("step")
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError(f"Invalid native step {step!r}")
        if step not in by_step and by_step and step < next(reversed(by_step)):
            raise ValueError("Native rows are not in non-decreasing step order")
        by_step.setdefault(step, []).append(row)
    groups: list[dict[str, Any]] = []
    for step, step_rows in by_step.items():
        if len(step_rows) % num_generations:
            raise ValueError(
                f"Step {step} has {len(step_rows)} rows, not divisible by generation size"
            )
        for group_index in range(len(step_rows) // num_generations):
            chunk = step_rows[
                group_index * num_generations : (group_index + 1) * num_generations
            ]
            if len({row.get("prompt") for row in chunk}) != 1:
                raise ValueError(f"Step {step} group {group_index} mixes prompts")
            groups.append(
                {
                    "group_id": f"s{step:05d}_g{group_index:04d}",
                    "prompt_id": "derived_sha256_"
                    + hashlib.sha256(str(chunk[0]["prompt"]).encode("utf-8")).hexdigest()[:16],
                    "generation_batch_index": step,
                    "group_index": group_index,
                    "prompt": chunk[0]["prompt"],
                    "rows": chunk,
                }
            )
    return groups


def _quantile(sorted_values: list[float], fraction: float) -> float | None:
    if not sorted_values:
        return None
    index = math.ceil(fraction * len(sorted_values)) - 1
    return sorted_values[max(0, min(index, len(sorted_values) - 1))]


def audit(
    rows: list[dict[str, Any]],
    *,
    task_column: str,
    aux_weights: dict[str, float],
    num_generations: int,
    eps: float,
    ddof: int,
    tolerance: float,
    normalization: str,
    groups: list[dict[str, Any]],
) -> dict[str, Any]:
    _positive(eps, "eps")
    _nonnegative(tolerance, "tolerance")
    if isinstance(ddof, bool) or ddof not in (0, 1):
        raise ValueError(f"std_ddof must be 0 or 1, got {ddof!r}")
    if normalization not in ("group", "batch", "none"):
        raise ValueError(f"Unsupported normalization {normalization!r}")
    columns = _reward_columns(rows)
    if task_column not in columns:
        raise ValueError(f"Task column {task_column!r} is not in {columns}")
    if task_column in aux_weights and aux_weights[task_column] != 1.0:
        raise ValueError("Task weight must be 1.0")
    unknown = sorted(set(aux_weights) - set(columns))
    if unknown:
        raise ValueError(f"Unknown weighted reward columns: {unknown}")
    aux_columns = [column for column in columns if column != task_column]
    full_weights = {column: aux_weights.get(column, 1.0) for column in aux_columns}

    totals_by_group: dict[str, list[float]] = {}
    task_values: dict[str, list[float]] = {}
    aux_values: dict[str, list[dict[str, float]]] = {}
    for group in groups:
        totals: list[float] = []
        tasks: list[float] = []
        auxiliaries: list[dict[str, float]] = []
        for row in group["rows"]:
            task = _finite(row.get(task_column), task_column)
            aux = {
                column: _finite(row.get(column), column) for column in aux_columns
            }
            total = math.fsum(
                [task, *(full_weights[column] * aux[column] for column in aux_columns)]
            )
            if not math.isfinite(total):
                raise ValueError(f"Overflow computing total reward in group {group['group_id']}")
            tasks.append(task)
            totals.append(total)
            auxiliaries.append(aux)
        totals_by_group[group["group_id"]] = totals
        task_values[group["group_id"]] = tasks
        aux_values[group["group_id"]] = auxiliaries

    batch_totals: dict[int, list[float]] = defaultdict(list)
    for group in groups:
        batch = group["generation_batch_index"]
        batch_totals[batch].extend(totals_by_group[group["group_id"]])
    batch_stds: dict[int, float] = {}
    if normalization == "batch":
        for batch, values in batch_totals.items():
            mean = _mean(values, f"batch {batch}")
            batch_stds[batch] = _std(values, mean, ddof, f"batch {batch}")

    all_deviations: list[float] = []
    failed_items: list[dict[str, Any]] = []
    missing_advantages = 0
    result_groups: list[dict[str, Any]] = []
    groups_outside = 0
    compared_records = 0
    for group in groups:
        totals = totals_by_group[group["group_id"]]
        mean = _mean(totals, f"group {group['group_id']}")
        group_std = _std(totals, mean, ddof, f"group {group['group_id']}")
        if normalization == "group":
            denominator_std: float | None = group_std
        elif normalization == "batch":
            denominator_std = batch_stds[group["generation_batch_index"]]
        else:
            denominator_std = None
        recomputed: list[float] = []
        for total in totals:
            if denominator_std is None:
                value = total - mean
            else:
                value = (total - mean) / (denominator_std + eps)
            if not math.isfinite(value):
                raise ValueError(f"Overflow recomputing advantage in {group['group_id']}")
            recomputed.append(value)
        items: list[dict[str, Any]] = []
        group_missing = False
        group_deviation = 0.0
        for candidate, row in enumerate(group["rows"]):
            native_advantage = row.get("advantage")
            if native_advantage is None:
                group_missing = True
                missing_advantages += 1
                deviation = None
            else:
                native_value = _finite(native_advantage, "advantage")
                deviation = abs(recomputed[candidate] - native_value)
                all_deviations.append(deviation)
                group_deviation = max(group_deviation, deviation)
                if deviation > tolerance:
                    failed_items.append(
                        {
                            "group_id": group["group_id"],
                            "completion_id": f"c{candidate}",
                            "source_file": row.get("_independent_source_file"),
                            "source_row": row.get("_independent_source_row"),
                            "native_advantage": native_value,
                            "recomputed_advantage": recomputed[candidate],
                            "abs_deviation": deviation,
                        }
                    )
            items.append(
                {
                    "completion_id": f"c{candidate}",
                    "source_file": row.get("_independent_source_file"),
                    "source_row": row.get("_independent_source_row"),
                    "task_reward": task_values[group["group_id"]][candidate],
                    "aux_rewards": aux_values[group["group_id"]][candidate],
                    "weighted_aux_reward": math.fsum(
                        full_weights[column]
                        * aux_values[group["group_id"]][candidate][column]
                        for column in aux_columns
                    ),
                    "total_reward": totals[candidate],
                    "recomputed_advantage": recomputed[candidate],
                    "native_advantage": native_advantage,
                    "abs_deviation": deviation,
                }
            )
        if group_missing:
            status = "missing_native_advantage"
            group_max: float | None = None
        elif group_deviation <= tolerance:
            status = "within_tolerance"
            group_max = group_deviation
            compared_records += len(group["rows"])
        else:
            status = "outside_tolerance"
            group_max = group_deviation
            groups_outside += 1
            compared_records += len(group["rows"])
        result_groups.append(
            {
                "step": group["rows"][0].get("step"),
                "group_id": group["group_id"],
                "prompt_id": group["prompt_id"],
                "generation_batch_index": group["generation_batch_index"],
                "group_size": len(group["rows"]),
                "reward_mean": mean,
                "reward_std": group_std,
                "denominator_std": denominator_std,
                "status": status,
                "max_abs_deviation": group_max,
                "items": items,
            }
        )

    sorted_deviations = sorted(all_deviations)
    report = {
        "independent_implementation": "scripts/audit_v5_1_advantages.py",
        "imports_verirl_torch_trl": False,
        "task_column": task_column,
        "aux_reward_weights": full_weights,
        "num_generations": num_generations,
        "normalization": normalization,
        "eps": eps,
        "std_ddof": ddof,
        "tolerance": tolerance,
        "total_records": len(rows),
        "total_groups": len(groups),
        "compared_records": compared_records,
        "missing_native_advantages": missing_advantages,
        "groups_outside_tolerance": groups_outside,
        "failed_items": failed_items,
        "max_abs_deviation": max(all_deviations) if all_deviations else None,
        "mean_abs_deviation": (
            math.fsum(all_deviations) / len(all_deviations) if all_deviations else None
        ),
        "deviation_quantiles": {
            "p50": _quantile(sorted_deviations, 0.50),
            "p90": _quantile(sorted_deviations, 0.90),
            "p95": _quantile(sorted_deviations, 0.95),
            "p99": _quantile(sorted_deviations, 0.99),
            "max": sorted_deviations[-1] if sorted_deviations else None,
        },
        "groups": result_groups,
    }
    return report


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Independent V5.1 TRL Advantage Audit",
        "",
        "No `verirl`, `torch`, or `trl` module is imported by this program. "
        "PyArrow decodes native parquet rows; the arithmetic uses Python `math`.",
        "",
        f"- Source: `{report['source']}`",
        f"- Normalization: `{report['normalization']}`; epsilon: `{report['eps']:g}`; "
        f"ddof: `{report['std_ddof']}`",
        f"- Auxiliary weights: `{json.dumps(report['aux_reward_weights'], sort_keys=True)}`",
        f"- Tolerance: `{report['tolerance']:g}` absolute",
        f"- Groups: {report['total_groups']}; compared records: "
        f"{report['compared_records']}/{report['total_records']}",
        f"- Groups outside tolerance: {report['groups_outside_tolerance']}",
        f"- Missing native advantages: {report['missing_native_advantages']}",
        f"- Maximum absolute deviation: `{report['max_abs_deviation']}`",
        f"- Mean absolute deviation: `{report['mean_abs_deviation']}`",
        f"- Deviation quantiles: `{json.dumps(report['deviation_quantiles'])}`",
        f"- Passed: `{report['passed']}`",
        "",
    ]
    if report["failed_items"]:
        lines.extend(
            [
                "## Failed Items",
                "",
                "| Group | Candidate | Native file | Row | Native | Recomputed | Deviation |",
                "|---|---|---|---:|---:|---:|---:|",
            ]
        )
        for item in report["failed_items"][:100]:
            lines.append(
                f"| `{item['group_id']}` | `{item['completion_id']}` | "
                f"`{item['source_file']}` | {item['source_row']} | "
                f"{item['native_advantage']:.12g} | "
                f"{item['recomputed_advantage']:.12g} | {item['abs_deviation']:.3e} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--task-column", required=True)
    parser.add_argument("--aux-weight", action="append", default=[])
    parser.add_argument("--num-generations", type=int, required=True)
    parser.add_argument("--eps", type=float, required=True)
    parser.add_argument("--std-ddof", type=int, choices=[0, 1], required=True)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--normalization", choices=["group", "batch", "none"], default="group")
    parser.add_argument("--sidecar", type=Path, default=None)
    parser.add_argument("--min-groups", type=int, default=1)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args()
    if args.num_generations < 2:
        raise ValueError("--num-generations must be >= 2")
    rows, _origin, source = _read_native(args.native)
    reward_columns = _reward_columns(rows)
    if args.sidecar is not None:
        groups, grouping_source = _sidecar_groups(
            rows,
            args.sidecar,
            num_generations=args.num_generations,
            reward_columns=reward_columns,
        )
    else:
        groups = _ordered_groups(rows, args.num_generations)
        grouping_source = {"kind": "native_step_and_row_order", "sidecar": None}
    report = audit(
        rows,
        task_column=args.task_column,
        aux_weights=_weights(args.aux_weight),
        num_generations=args.num_generations,
        eps=_positive(args.eps, "eps"),
        ddof=args.std_ddof,
        tolerance=_nonnegative(args.tolerance, "tolerance"),
        normalization=args.normalization,
        groups=groups,
    )
    report["source"] = args.native.name
    report["source_integrity"] = {"native": source, "groups": grouping_source}
    report["minimum_group_requirement"] = args.min_groups
    report["passed"] = bool(
        report["total_groups"] >= args.min_groups
        and report["groups_outside_tolerance"] == 0
        and report["missing_native_advantages"] == 0
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    args.out_md.write_text(_markdown(report), encoding="utf-8", newline="\n")
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "normalization",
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
