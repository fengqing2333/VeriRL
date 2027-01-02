"""Independently recompute the V5.1 Qwen/M094 GRPO case and V5.4 ratios.

Only the Python standard library is used. The script does not import any
VeriRL aggregation or diagnostic function. It reads the public canonical
JSONL, verifies its published SHA-256, and computes every cited numerator,
denominator, standard deviation, epsilon-normalised advantage and the fixed
0.1x auxiliary-weight counterfactual.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import OrderedDict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROLLOUTS = ROOT / "examples/v5_1_trl_math_100g_rollouts.jsonl"
DEFAULT_MANIFEST = ROOT / "examples/v5_1_trl_math_100g_manifest.json"
EPS = 1e-4
DDOF = 1
SUCCESS_THRESHOLD = 0.5
AUX_WEIGHT = 0.25
SCALED_AUX_WEIGHT = 0.025
M094 = (22, "gen_b00021_g0001")


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, default=DEFAULT_ROLLOUTS)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _mean(values: list[float]) -> float:
    return math.fsum(values) / len(values)


def _sample_std(values: list[float]) -> float:
    mean = _mean(values)
    return math.sqrt(math.fsum((value - mean) ** 2 for value in values) / (len(values) - 1))


def _advantages(values: list[float]) -> tuple[float, float, list[float]]:
    mean = _mean(values)
    std = _sample_std(values)
    return mean, std, [(value - mean) / (std + EPS) for value in values]


def main() -> int:
    args = _args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rollout_digest = _sha(args.rollouts)
    expected_digest = manifest["public_files"]["rollouts"]["sha256"]
    if rollout_digest != expected_digest:
        raise SystemExit("Rollout SHA-256 does not match the public manifest.")
    rows = [
        json.loads(line)
        for line in args.rollouts.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != manifest["public_files"]["rollouts"]["records"]:
        raise SystemExit("Row count differs from the public manifest.")

    grouped: OrderedDict[tuple[int, str], list[dict[str, Any]]] = OrderedDict()
    previous: tuple[int, str] | None = None
    seen_groups: set[tuple[int, str]] = set()
    for row in rows:
        key = (int(row["step"]), str(row["group_id"]))
        if previous is not None and key < previous:
            raise SystemExit("Input is not sorted by (step, group_id).")
        if key != previous:
            if key in seen_groups:
                raise SystemExit("A group key reappears after it closed.")
            seen_groups.add(key)
            grouped[key] = []
        grouped[key].append(row)
        previous = key
    if len(grouped) != manifest["public_files"]["rollouts"]["groups"]:
        raise SystemExit("Group count differs from the public manifest.")
    if any(len(items) != 4 for items in grouped.values()):
        raise SystemExit("Every group must contain four candidates.")
    if any(row.get("eval_success") is not None for row in rows):
        raise SystemExit("This case must not invent independent eval_success labels.")

    group_summaries: list[dict[str, Any]] = []
    total_abs = 0.0
    all_wrong_abs = 0.0
    scaled_total_abs = 0.0
    scaled_all_wrong_abs = 0.0
    all_wrong_ids: list[dict[str, Any]] = []
    logged_deviation = 0.0
    m094: dict[str, Any] | None = None
    for key, items in grouped.items():
        step, group_id = key
        tasks: list[float] = []
        auxiliaries: list[float] = []
        totals: list[float] = []
        logged: list[float] = []
        for item in items:
            task = float(item["task_reward"])
            format_score = float(item["aux_rewards"]["format_score"])
            if item.get("aux_weights") != {"format_score": AUX_WEIGHT}:
                raise SystemExit(f"Unexpected auxiliary weights in {key!r}.")
            weighted_aux = AUX_WEIGHT * format_score
            total = task + weighted_aux
            if abs(total - float(item["total_reward"])) > 1e-12:
                raise SystemExit(f"total_reward does not match task + 0.25*format in {key!r}.")
            tasks.append(task)
            auxiliaries.append(weighted_aux)
            totals.append(total)
            logged.append(float(item["logged_advantage"]))
        mean, std, advantages = _advantages(totals)
        successes = sum(task >= SUCCESS_THRESHOLD for task in tasks)
        aux_std = _sample_std(auxiliaries)
        all_wrong_aux = successes == 0 and aux_std > 1e-12
        abs_sum = math.fsum(abs(value) for value in advantages)
        deviations = [abs(left - right) for left, right in zip(advantages, logged, strict=True)]
        logged_deviation = max(logged_deviation, max(deviations))
        scaled_totals = [
            task + SCALED_AUX_WEIGHT * float(item["aux_rewards"]["format_score"])
            for task, item in zip(tasks, items, strict=True)
        ]
        scaled_mean, scaled_std, scaled_advantages = _advantages(scaled_totals)
        scaled_abs_sum = math.fsum(abs(value) for value in scaled_advantages)
        total_abs += abs_sum
        scaled_total_abs += scaled_abs_sum
        if all_wrong_aux:
            all_wrong_abs += abs_sum
            scaled_all_wrong_abs += scaled_abs_sum
            all_wrong_ids.append(
                {
                    "step": step,
                    "group_id": group_id,
                    "task_success_count": successes,
                    "auxiliary_std": aux_std,
                    "mean_total_reward": mean,
                    "total_reward_std": std,
                    "total_abs_advantage": abs_sum,
                    "scaled_total_abs_advantage": scaled_abs_sum,
                }
            )
        group_summary = {
            "step": step,
            "group_id": group_id,
            "source_lines": [int(item["source_line"]) for item in items],
            "task_success_count": successes,
            "all_wrong_aux_variance": all_wrong_aux,
            "task_reward_std": _sample_std(tasks),
            "mean_total_reward": mean,
            "total_reward_std": std,
            "denominator_std_plus_eps": std + EPS,
            "total_abs_advantage": abs_sum,
            "scaled_mean_total_reward": scaled_mean,
            "scaled_total_reward_std": scaled_std,
            "scaled_total_abs_advantage": scaled_abs_sum,
            "max_abs_logged_advantage_deviation": max(deviations),
        }
        group_summaries.append(group_summary)
        if key == M094:
            source_lines = [int(item["source_line"]) for item in items]
            m094 = {
                "step": step,
                "group_id": group_id,
                "completion_ids": [str(item["completion_id"]) for item in items],
                "source_lines": source_lines,
                "task_rewards": tasks,
                "format_scores": [float(item["aux_rewards"]["format_score"]) for item in items],
                "auxiliary_weighted_rewards": auxiliaries,
                "total_rewards": totals,
                "mean_total_reward": mean,
                "sample_std_total_reward": std,
                "epsilon": EPS,
                "denominator_std_plus_eps": std + EPS,
                "recomputed_advantages": advantages,
                "logged_advantages": logged,
                "abs_deviations": deviations,
                "total_abs_advantage": abs_sum,
                "scaled_aux_weight": 0.1,
                "scaled_total_rewards": scaled_totals,
                "scaled_recomputed_advantages": scaled_advantages,
                "scaled_total_abs_advantage": scaled_abs_sum,
            }
    if m094 is None:
        raise SystemExit("The named M094 group was not found.")
    ratio = all_wrong_abs / total_abs
    scaled_ratio = scaled_all_wrong_abs / scaled_total_abs
    expected_ratios = {
        "total_abs_advantage": 52.84081359055025,
        "all_wrong_abs_advantage": 9.456907113685784,
        "aux_advantage_ratio": 0.17896974840253033,
        "scaled_total_abs_advantage": 52.776554177187066,
        "scaled_all_wrong_abs_advantage": 9.392647700322609,
        "scaled_01x_aux_advantage_ratio": 0.17797008248754953,
    }
    checks = {
        "total_abs_advantage": total_abs,
        "all_wrong_abs_advantage": all_wrong_abs,
        "aux_advantage_ratio": ratio,
        "scaled_total_abs_advantage": scaled_total_abs,
        "scaled_all_wrong_abs_advantage": scaled_all_wrong_abs,
        "scaled_01x_aux_advantage_ratio": scaled_ratio,
    }
    differences = {key: abs(checks[key] - expected) for key, expected in expected_ratios.items()}
    if max(differences.values()) > 1e-12:
        raise SystemExit(
            f"Independent totals disagree with the recorded ratio evidence: {differences}"
        )
    config = manifest["configuration"]
    payload = {
        "schema_version": "verirl.grpo_case.v1",
        "evidence_class": "real_training_log_recomputation",
        "synthetic": False,
        "uses_verirl_aggregation": False,
        "source": {
            "rollouts_file": args.rollouts.name,
            "rollouts_sha256": rollout_digest,
            "manifest_sha256": _sha(args.manifest),
            "model": manifest["model"]["id"],
            "trainer": manifest["trainer"]["version"],
            "configuration": {
                "max_steps": config["max_steps"],
                "num_generations": config["num_generations"],
                "scale_rewards": config["scale_rewards"],
                "multi_objective_aggregation": config["multi_objective_aggregation"],
                "reward_weights": config["reward_weights"],
                "seed": config["seed"],
                "logging_steps": config["logging_steps"],
                "completions_per_group": 4,
            },
            "independent_eval_success_labels": 0,
            "scope": manifest["scope_limit"],
        },
        "definition": {
            "group_key": ["step", "group_id"],
            "normalization": "group",
            "reward_formula": "task_reward + 0.25 * format_score",
            "std_ddof": DDOF,
            "epsilon": EPS,
            "task_success_threshold": SUCCESS_THRESHOLD,
            "all_wrong_aux_variance": (
                "zero task successes in a complete group and strict auxiliary-reward "
                "standard deviation greater than 1e-12"
            ),
            "ratio_numerator": "sum of |scalar advantage| over the flagged all-wrong groups",
            "ratio_denominator": "sum of |scalar advantage| over all 100 groups / 400 rows",
            "counterfactual": (
                "offline fixed-text recomputation with only the auxiliary contribution scaled "
                "to 0.1x (0.025); task reward, std_ddof, epsilon and groups unchanged"
            ),
        },
        "summary": {
            "records": len(rows),
            "groups": len(grouped),
            "steps": len({step for step, _ in grouped}),
            "total_zero_var_groups": sum(
                group["total_reward_std"] <= 1e-12 for group in group_summaries
            ),
            "task_zero_var_groups": sum(
                group["task_reward_std"] <= 1e-12 for group in group_summaries
            ),
            "all_wrong_aux_var_groups": len(all_wrong_ids),
            "effective_contrast_groups": sum(
                0 < group["task_success_count"] < 4 for group in group_summaries
            ),
            "logged_advantage_max_abs_deviation": logged_deviation,
            "total_abs_advantage": total_abs,
            "all_wrong_abs_advantage": all_wrong_abs,
            "aux_advantage_ratio": ratio,
            "scaled_01x_aux_weight": 0.1,
            "scaled_total_abs_advantage": scaled_total_abs,
            "scaled_all_wrong_abs_advantage": scaled_all_wrong_abs,
            "scaled_01x_aux_advantage_ratio": scaled_ratio,
            "recorded_ratio_max_abs_difference": max(differences.values()),
        },
        "all_wrong_aux_variance_groups": all_wrong_ids,
        "m094": m094,
        "groups": group_summaries,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        f"records={len(rows)} groups={len(grouped)} all_wrong_aux_var={len(all_wrong_ids)} "
        f"ratio={ratio:.15f} scaled_ratio={scaled_ratio:.15f} "
        f"logged_max_abs_deviation={logged_deviation!r}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
