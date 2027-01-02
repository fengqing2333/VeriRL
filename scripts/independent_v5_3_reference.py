"""Independent bounded-memory reference for V5.3 canonical group-normalized logs.

Uses only Python's standard library and does not import VeriRL, NumPy, or the
log generator. A complete group is read into a four-element list; no full log
or group list is retained. The final JSON is intentionally small.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def _mean_std(values: list[float], ddof: int) -> tuple[float, float]:
    count = len(values)
    mean = math.fsum(value / count for value in values)
    centered = [value - mean for value in values]
    scale = max(abs(value) for value in centered)
    if scale == 0.0:
        return mean, 0.0
    variance = math.fsum((value / scale) ** 2 for value in centered) / (count - ddof)
    return mean, scale * math.sqrt(variance)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reference(path: Path, *, eps: float, ddof: int, tolerance: float) -> dict[str, Any]:
    count = groups = steps = 0
    total_sum = task_sum = aux_sum = 0.0
    zero_total = zero_task = all_wrong = contrast = 0
    total_abs = scaled_total_abs = wrong_abs = scaled_wrong_abs = 0.0
    compared = within = outside = missing = mixed = 0
    compared_records = 0
    max_deviation: float | None = None
    task_records = 0
    eval_records = 0
    current_key: tuple[int, str] | None = None
    rows: list[dict[str, Any]] = []
    first_step: int | None = None
    last_step: int | None = None

    def flush() -> None:
        nonlocal groups, zero_total, zero_task, all_wrong, contrast
        nonlocal total_abs, scaled_total_abs, wrong_abs, scaled_wrong_abs
        nonlocal compared, within, outside, missing, mixed, compared_records, max_deviation
        if not rows:
            return
        groups += 1
        totals = [float(row["total_reward"]) for row in rows]
        tasks = [float(row["task_reward"]) for row in rows]
        auxes = [
            math.fsum(
                float(value) * float((row.get("aux_weights") or {}).get(name, 1.0))
                for name, value in row["aux_rewards"].items()
            )
            for row in rows
        ]
        total_mean, total_std = _mean_std(totals, ddof if len(rows) > 1 else 0)
        _, task_std = _mean_std(tasks, ddof if len(rows) > 1 else 0)
        _, aux_std = _mean_std(auxes, ddof if len(rows) > 1 else 0)
        success = sum(value >= 0.5 for value in tasks)
        zero_total += int(total_std <= 1e-12)
        zero_task += int(task_std <= 1e-12)
        is_wrong = success == 0 and aux_std > 1e-12
        all_wrong += int(is_wrong)
        contrast += int(0 < success < len(rows))
        denominator = total_std + eps
        recomputed = [(value - total_mean) / denominator for value in totals]
        scaled_rewards = [
            task + 0.1 * (total - task) for total, task in zip(totals, tasks, strict=True)
        ]
        scaled_mean, scaled_std = _mean_std(scaled_rewards, ddof if len(rows) > 1 else 0)
        scaled = [(value - scaled_mean) / (scaled_std + eps) for value in scaled_rewards]
        group_abs = sum(abs(value) for value in recomputed)
        scaled_group_abs = sum(abs(value) for value in scaled)
        total_abs += group_abs
        scaled_total_abs += scaled_group_abs
        if is_wrong:
            wrong_abs += group_abs
            scaled_wrong_abs += scaled_group_abs
        logged = [row.get("logged_advantage") for row in rows]
        missing_count = sum(value is None for value in logged)
        deviations = [
            abs(recomputed[index] - value)
            for index, value in enumerate(logged)
            if value is not None
        ]
        inconsistent = sum(value > tolerance for value in deviations)
        if deviations:
            group_max = max(deviations)
            max_deviation = group_max if max_deviation is None else max(max_deviation, group_max)
        if inconsistent:
            outside += 1
            if missing_count:
                mixed += 1
                missing += 1
            else:
                compared += 1
                compared_records += len(rows)
        elif missing_count:
            missing += 1
        else:
            compared += 1
            within += 1
            compared_records += len(rows)
        rows.clear()

    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            if not raw.strip():
                continue
            row = json.loads(raw)
            key = (int(row["step"]), str(row["group_id"]))
            if current_key is not None and key < current_key:
                raise ValueError("reference input is not sorted")
            if key != current_key:
                flush()
                current_key = key
            rows.append(row)
            if len(rows) > 4:
                raise ValueError("reference expects declared fixed group size four")
            step = int(row["step"])
            if first_step is None:
                first_step = step
            if step != last_step:
                steps += 1
                last_step = step
            count += 1
            if int(row.get("group_size", 4)) != 4:
                raise ValueError("reference requires group_size=4")
            total = float(row["total_reward"])
            task = float(row["task_reward"])
            aux = math.fsum(
                float(value) * float((row.get("aux_weights") or {}).get(name, 1.0))
                for name, value in row["aux_rewards"].items()
            )
            total_sum += total
            task_sum += task
            aux_sum += aux
            task_records += 1
            eval_records += int(row.get("eval_success") is not None)
    flush()
    return {
        "schema_version": "independent.v5_3.reference.v1",
        "imports_verirl": False,
        "input_sha256": _sha(path),
        "synthetic": True,
        "records": count,
        "groups": groups,
        "steps": steps,
        "step_range": [first_step, last_step],
        "mean_total_reward": total_sum / count,
        "mean_task_reward": task_sum / task_records,
        "mean_aux_reward": aux_sum / count,
        "task_pass_rate": None,
        "eval_labeled_records": eval_records,
        "group_stats": {
            "total_zero_var_groups": zero_total,
            "task_zero_var_groups": zero_task,
            "all_wrong_aux_var_groups": all_wrong,
            "effective_contrast_groups": contrast,
        },
        "total_abs_advantage": total_abs,
        "scaled_total_abs_advantage": scaled_total_abs,
        "all_wrong_aux_abs_advantage": wrong_abs,
        "scaled_all_wrong_aux_abs_advantage": scaled_wrong_abs,
        "compared_records": compared_records,
        "records_with_logged_advantage": count,
        "compared_groups": compared,
        "within_tolerance_groups": within,
        "groups_outside_tolerance": outside,
        "groups_missing_logged_advantage": missing,
        "groups_with_mixed_evidence": mixed,
        "max_abs_deviation": max_deviation,
        "verdict": (
            "inconsistent" if outside else "insufficient_evidence" if missing else "consistent"
        ),
        "resource_note": (
            "One complete four-row group retained; no VeriRL code or full-log list used."
        ),
    }


def compare(reference_data: dict[str, Any], stream: dict[str, Any]) -> dict[str, Any]:
    numeric_pairs = {
        "mean_total_reward": (reference_data["mean_total_reward"], stream["mean_total_reward"]),
        "mean_task_reward": (reference_data["mean_task_reward"], stream["mean_task_reward"]),
        "mean_aux_reward": (reference_data["mean_aux_reward"], stream["mean_aux_reward"]),
        "total_abs_advantage": (
            reference_data["total_abs_advantage"],
            stream["total_abs_advantage"],
        ),
        "scaled_total_abs_advantage": (
            reference_data["scaled_total_abs_advantage"],
            stream["scaled_total_abs_advantage"],
        ),
        "all_wrong_aux_abs_advantage": (
            reference_data["all_wrong_aux_abs_advantage"],
            stream["all_wrong_aux_abs_advantage"],
        ),
        "scaled_all_wrong_aux_abs_advantage": (
            reference_data["scaled_all_wrong_aux_abs_advantage"],
            stream["scaled_all_wrong_aux_abs_advantage"],
        ),
        "max_abs_deviation": (
            reference_data["max_abs_deviation"],
            stream["audit"]["max_abs_deviation"],
        ),
    }
    differences = {key: abs(left - right) for key, (left, right) in numeric_pairs.items()}
    exact = {
        "records": (reference_data["records"], stream["total_records"]),
        "groups": (reference_data["groups"], stream["total_groups"]),
        "steps": (reference_data["steps"], stream["num_steps"]),
        "step_range": (reference_data["step_range"], stream["step_range"]),
        "verdict": (reference_data["verdict"], stream["audit"]["verdict"]),
        "group_stats": (
            reference_data["group_stats"],
            {key: stream["group_stats"][key] for key in reference_data["group_stats"]},
        ),
        "records_with_logged_advantage": (
            reference_data["records_with_logged_advantage"],
            stream["audit"]["records_with_logged_advantage"],
        ),
        "compared_groups": (
            reference_data["compared_groups"],
            stream["audit"]["compared_groups"],
        ),
        "within_tolerance_groups": (
            reference_data["within_tolerance_groups"],
            stream["audit"]["within_tolerance_groups"],
        ),
    }
    return {
        "passed": all(value <= 1e-9 for value in differences.values())
        and all(left == right for left, right in exact.values()),
        "max_numeric_absolute_difference": max(differences.values()),
        "numeric_differences": differences,
        "exact_matches": {
            key: {"reference": left, "stream": right, "equal": left == right}
            for key, (left, right) in exact.items()
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stream-json", type=Path)
    parser.add_argument("--eps", type=float, default=1e-4)
    parser.add_argument("--ddof", type=int, default=1)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    args = parser.parse_args()
    result = reference(args.input, eps=args.eps, ddof=args.ddof, tolerance=args.tolerance)
    if args.stream_json:
        stream = json.loads(args.stream_json.read_text(encoding="utf-8"))
        result["comparison"] = compare(result, stream)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("comparison", {"passed": True})["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
