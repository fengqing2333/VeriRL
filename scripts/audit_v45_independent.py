"""Independent, stdlib-only recomputation for V4.5 diagnostic and policy evidence.

No ``verirl`` or ``torch`` imports are used. This is a single-model programmatic
audit, not a second-model review.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _close(actual: float | None, expected: float | None, tol: float) -> bool:
    if actual is None or expected is None:
        return actual is None and expected is None
    return abs(float(actual) - float(expected)) <= tol


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _population_std(values: list[float]) -> float:
    mean = _mean(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def audit_diagnostic(
    rollouts_path: Path,
    report_path: Path,
    tolerance: float,
) -> tuple[list[str], dict[str, Any]]:
    rows = _rows(rollouts_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    cfg = report["config"]
    eps = float(cfg["eps"])
    std_tol = float(cfg["std_tol"])
    threshold = float(cfg["task_success_threshold"])
    errors: list[str] = []

    def check(name: str, actual: Any, expected: Any) -> None:
        if actual != expected:
            errors.append(f"{name}: independent={actual!r}, report={expected!r}")

    def check_close(name: str, actual: float | None, expected: float | None) -> None:
        if not _close(actual, expected, tolerance):
            errors.append(f"{name}: independent={actual!r}, report={expected!r}")

    check("total_records", len(rows), report["total_records"])
    check_close(
        "mean_total_reward",
        _mean([float(row["total_reward"]) for row in rows]),
        report["mean_total_reward"],
    )
    steps = sorted({int(row["step"]) for row in rows})
    check("num_steps", len(steps), report["num_steps"])
    check("step_range", [steps[0], steps[-1]], report["step_range"])

    by_step: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_group: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_step[int(row["step"])].append(row)
        by_group[(int(row["step"]), str(row["group_id"]))].append(row)
    if any(row.get("task_reward") is None for row in rows):
        group_available = False
    else:
        group_available = True
        for group_rows in by_group.values():
            if len({row["prompt_id"] for row in group_rows}) != 1:
                group_available = False
            if len({row["prompt"] for row in group_rows}) != 1:
                group_available = False
            expected_sizes = {
                row.get("group_size") for row in group_rows if row.get("group_size") is not None
            }
            if len(expected_sizes) > 1:
                group_available = False
            elif expected_sizes and len(group_rows) != next(iter(expected_sizes)):
                group_available = False
            if any(bool(row.get("truncated", False)) for row in group_rows):
                group_available = False
        prompt_groups: dict[tuple[int, str], set[str]] = defaultdict(set)
        for row in rows:
            prompt_groups[(int(row["step"]), str(row["prompt_id"]))].add(str(row["group_id"]))
        if any(len(values) > 1 for values in prompt_groups.values()):
            group_available = False
        inferred = [
            row
            for row in rows
            if str(row.get("source_fields", {}).get("group_id", "")).startswith("@inferred")
        ]
        if inferred:
            group_available = False
    check(
        "group_metrics_available",
        group_available,
        report["data_quality"]["group_metrics_available"],
    )

    if group_available:
        total_groups = total_zero = task_zero = all_wrong = effective = 0
        total_abs = all_wrong_abs = scaled_total_abs = scaled_all_wrong_abs = 0.0
        for group_rows in by_group.values():
            total_groups += 1
            tasks = [float(row["task_reward"]) for row in group_rows]
            totals = [float(row["total_reward"]) for row in group_rows]
            weight_map = group_rows[0].get("aux_weights") or {}
            aux = [
                sum(
                    float(value) * float(weight_map.get(name, 1.0))
                    for name, value in row["aux_rewards"].items()
                )
                for row in group_rows
            ]
            total_std = _population_std(totals)
            task_std = _population_std(tasks)
            aux_std = _population_std(aux)
            successes = sum(1 for value in tasks if value >= threshold)
            is_total_zero = total_std <= std_tol
            is_task_zero = task_std <= std_tol
            is_all_wrong_aux = (
                successes == 0
                and is_task_zero
                and aux_std > std_tol
                and total_std > std_tol
            )
            total_zero += int(is_total_zero)
            task_zero += int(is_task_zero)
            all_wrong += int(is_all_wrong_aux)
            effective += int(0 < successes < len(tasks))
            mean_total = _mean(totals)
            advantages = [(value - mean_total) / (total_std + eps) for value in totals]
            scaled = [
                task + 0.1 * (total - task)
                for task, total in zip(tasks, totals, strict=True)
            ]
            scaled_mean = _mean(scaled)
            scaled_std = _population_std(scaled)
            scaled_advantages = [(value - scaled_mean) / (scaled_std + eps) for value in scaled]
            group_abs = sum(abs(value) for value in advantages)
            scaled_abs = sum(abs(value) for value in scaled_advantages)
            total_abs += group_abs
            scaled_total_abs += scaled_abs
            if is_all_wrong_aux:
                all_wrong_abs += group_abs
                scaled_all_wrong_abs += scaled_abs
        group_stats = report["group_stats"]
        check("total_groups", total_groups, group_stats["total_groups"])
        check("total_zero_var_groups", total_zero, group_stats["total_zero_var_groups"])
        check("task_zero_var_groups", task_zero, group_stats["task_zero_var_groups"])
        check("all_wrong_aux_var_groups", all_wrong, group_stats["all_wrong_aux_var_groups"])
        check("effective_contrast_groups", effective, group_stats["effective_contrast_groups"])
        check_close("total_abs_advantage", total_abs, report["total_abs_advantage"])
        check_close(
            "all_wrong_aux_abs_advantage", all_wrong_abs, report["all_wrong_aux_abs_advantage"]
        )
        expected_ratio = all_wrong_abs / total_abs if total_abs > 0 else 0.0
        expected_scaled_ratio = (
            scaled_all_wrong_abs / scaled_total_abs if scaled_total_abs > 0 else 0.0
        )
        check_close("aux_advantage_ratio", expected_ratio, report["aux_advantage_ratio"])
        check_close(
            "scaled_01x_aux_advantage_ratio",
            expected_scaled_ratio,
            report["scaled_01x_aux_advantage_ratio"],
        )
    else:
        check("group_stats", None, report["group_stats"])

    telemetry_rows = {row["step"]: row for row in report["training_telemetry"]["per_step"]}
    observed: dict[str, list[tuple[int, float | None]]] = {
        "kl_mean": [],
        "entropy_mean": [],
        "clip_frac": [],
    }
    for step in steps:
        step_rows = by_step[step]
        for metric in ("kl_mean", "entropy_mean", "clip_frac"):
            values = [
                float(row[metric])
                for row in step_rows
                if row.get(metric) is not None
            ]
            expected_mean = _mean(values) if values else None
            row_report = telemetry_rows[step]
            count_field = {
                "kl_mean": "kl_count",
                "entropy_mean": "entropy_count",
                "clip_frac": "clip_count",
            }[metric]
            check(f"telemetry[{step}].{count_field}", len(values), row_report[count_field])
            check_close(
                f"telemetry[{step}].{metric}", expected_mean, row_report[metric]
            )
            observed[metric].append((step, expected_mean))
    report_trends = {row["metric"]: row for row in report["training_telemetry"]["trends"]}
    for metric, points in observed.items():
        present = [(step, value) for step, value in points if value is not None]
        check(
            f"trend[{metric}].observed_points",
            len(present),
            report_trends[metric]["observed_points"],
        )
        check(f"trend[{metric}].available", len(present) >= 2, report_trends[metric]["available"])
        if len(present) >= 2:
            check_close(
                f"trend[{metric}].delta",
                present[-1][1] - present[0][1],
                report_trends[metric]["delta"],
            )
        else:
            check(f"trend[{metric}].delta", None, report_trends[metric]["delta"])

    return errors, {
        "kind": "diagnostic",
        "records": len(rows),
        "group_metrics_available": group_available,
        "telemetry_trends_checked": len(observed),
        "tolerance": tolerance,
    }


def audit_policy(
    report_path: Path,
    baseline_path: Path,
    candidate_path: Path,
) -> tuple[list[str], dict[str, Any]]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    baseline = _rows(baseline_path)
    candidate = _rows(candidate_path)
    errors: list[str] = []

    def check(name: str, actual: Any, expected: Any) -> None:
        if actual != expected:
            errors.append(f"{name}: independent={actual!r}, report={expected!r}")

    include_candidate = "candidate_id" in report["pairing"]["key_fields"]

    def key(row: dict[str, Any]) -> tuple[str, ...]:
        value = (str(row["dataset"]), str(row["seed"]), str(row["item_id"]))
        if include_candidate:
            value += (str(row.get("candidate_id") or ""),)
        return value

    base_map: dict[tuple[str, ...], dict[str, Any]] = {}
    cand_map: dict[tuple[str, ...], dict[str, Any]] = {}
    for name, rows, target in (
        ("baseline", baseline, base_map),
        ("candidate", candidate, cand_map),
    ):
        for row in rows:
            item_key = key(row)
            if item_key in target:
                errors.append(f"duplicate {name} key {item_key!r}")
            target[item_key] = row
    pairs = [
        (base_map[item_key], cand_map[item_key])
        for item_key in sorted(set(base_map) & set(cand_map))
    ]
    check("matched_pairs", len(pairs), report["overall"]["pairs"])
    check(
        "baseline_correct",
        sum(1 for base, _ in pairs if bool(base["correct"])),
        report["overall"]["baseline_correct"],
    )
    check(
        "candidate_correct",
        sum(1 for _, cand in pairs if bool(cand["correct"])),
        report["overall"]["candidate_correct"],
    )
    losses = [(base, cand) for base, cand in pairs if base["correct"] and not cand["correct"]]
    gains = [(base, cand) for base, cand in pairs if not base["correct"] and cand["correct"]]
    check("losses", len(losses), report["overall"]["losses"])
    check("gains", len(gains), report["overall"]["gains"])
    check(
        "both_correct",
        sum(1 for base, cand in pairs if base["correct"] and cand["correct"]),
        report["overall"]["both_correct"],
    )
    check(
        "both_wrong",
        sum(1 for base, cand in pairs if not base["correct"] and not cand["correct"]),
        report["overall"]["both_wrong"],
    )
    delta_pp = (
        100.0
        * (
            sum(1 for _, cand in pairs if cand["correct"])
            - sum(1 for base, _ in pairs if base["correct"])
        )
        / len(pairs)
    )
    if abs(delta_pp - float(report["overall"]["delta_pp"])) > 1e-10:
        errors.append(f"delta_pp: independent={delta_pp}, report={report['overall']['delta_pp']}")
    check(
        "loss_action_counts",
        dict(Counter(cand["action"] for _, cand in losses)),
        report["loss_action_counts"],
    )
    actions = report["action_transition_matrix"]["actions"]
    matrix = {
        left: Counter()
        for left in actions
    }
    for base, cand in pairs:
        matrix[base["action"]][cand["action"]] += 1
    for left_index, left in enumerate(actions):
        for right_index, right in enumerate(actions):
            check(
                f"action_matrix[{left}][{right}]",
                matrix[left][right],
                report["action_transition_matrix"]["matrix"][left_index][right_index],
            )

    clusters = {
        (str(cand["dataset"]), str(cand["seed"]), str(cand["scenario_id"]))
        for _, cand in pairs
    }
    check("independent_units", len(clusters), report["interval"]["independent_units"])
    check(
        "start_count",
        len({str(cand["seed"]) for _, cand in pairs}),
        report["interval"]["start_count"],
    )
    report_groups = {row["group"]: row for row in report["group_breakdown"]}
    group_counts: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for base, cand in pairs:
        group_counts[str(cand["group"])].append((base, cand))
    for group, group_pairs in group_counts.items():
        expected = report_groups.get(group)
        if expected is None:
            errors.append(f"group {group!r} missing from report")
            continue
        base_ok = sum(1 for base, _ in group_pairs if base["correct"])
        cand_ok = sum(1 for _, cand in group_pairs if cand["correct"])
        check(f"group[{group}].pairs", len(group_pairs), expected["pairs"])
        check(f"group[{group}].baseline_correct", base_ok, expected["baseline_correct"])
        check(f"group[{group}].candidate_correct", cand_ok, expected["candidate_correct"])
    return errors, {
        "kind": "policy",
        "pairs": len(pairs),
        "independent_units": len(clusters),
        "actions": actions,
        "loss_actions": dict(Counter(cand["action"] for _, cand in losses)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path)
    parser.add_argument("--diagnostic-report", type=Path)
    parser.add_argument("--policy-report", type=Path)
    parser.add_argument("--policy-baseline", type=Path)
    parser.add_argument("--policy-candidate", type=Path)
    parser.add_argument("--tolerance", type=float, default=1e-9)
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args()

    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    if args.rollouts and args.diagnostic_report:
        found, summary = audit_diagnostic(
            args.rollouts, args.diagnostic_report, args.tolerance
        )
        errors.extend(found)
        checks.append({**summary, "passed": not found})
    if args.policy_report:
        if not args.policy_baseline or not args.policy_candidate:
            parser.error("--policy-report requires --policy-baseline and --policy-candidate")
        found, summary = audit_policy(
            args.policy_report, args.policy_baseline, args.policy_candidate
        )
        errors.extend(found)
        checks.append({**summary, "passed": not found})
    if not checks:
        parser.error("provide a diagnostic input pair and/or a policy report triple")

    payload = {
        "auditor": "stdlib-only independent recomputation",
        "single_model_audit": True,
        "passed": not errors,
        "checks": checks,
        "errors": errors,
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
