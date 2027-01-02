"""Independent read-only recomputation of the five SmolLM2 TRL parquet files.

This is intentionally not built on VeriRL's production aggregation, diagnostics
or audit modules.  It uses Python's standard library plus PyArrow only to decode
the native parquet rows, recomputes weighted rewards/advantages by hand, and
joins to the collector sidecar and trainer log only for independent checks.
Prompt/completion text is never written to the output summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    import pyarrow
    import pyarrow.parquet as pq
except ImportError as exc:  # pragma: no cover - optional local evidence tool
    raise SystemExit(
        "PyArrow is required to decode the native parquet fixtures. "
        "Run with an offline cached PyArrow, for example: uv run --with pyarrow==26.0.1 python "
        "scripts/audit_v5_3_external.py --input-dir <run-dir> --out <summary.json>"
    ) from exc

EXPECTED_EPS = 1e-4
ALTERNATIVE_EPS = 0.2  # GRPOConfig.epsilon is a PPO clip parameter, not this denominator.
TRAINER_TOL = 1e-5


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trainer-tolerance", type=float, default=TRAINER_TOL)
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
    if len(values) < 2:
        raise ValueError("sample standard deviation requires at least two values")
    mean = _mean(values)
    return math.sqrt(math.fsum((value - mean) ** 2 for value in values) / (len(values) - 1))


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} is not numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} is not finite")
    return result


def _differences(
    observed: list[float], expected: list[float], errors: list[str], label: str
) -> float:
    if len(observed) != len(expected):
        errors.append(f"{label}: length mismatch")
        return math.inf
    worst = 0.0
    for left, right in zip(observed, expected, strict=True):
        if not math.isfinite(left) or not math.isfinite(right):
            errors.append(f"{label}: non-finite comparison")
            return math.inf
        worst = max(worst, abs(left - right))
    return worst


def main() -> int:
    args = _args()
    root = args.input_dir.resolve()
    errors: list[str] = []
    completions = root / "completions"
    provenance_path = root / "provenance.json"
    sidecar_path = root / "verirl_groups.jsonl"
    trainer_path = root / "trainer_state.json"
    for required in (completions, provenance_path, sidecar_path, trainer_path):
        if not required.exists():
            raise FileNotFoundError(f"Missing required input: {required}")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    configuration = provenance["configuration"]
    expected_config = {
        "num_generations": 4,
        "scale_rewards": "group",
        "multi_objective_aggregation": "sum_then_normalize",
        "reward_weights": [1.0, 0.25],
    }
    for key, expected in expected_config.items():
        if configuration.get(key) != expected:
            errors.append(f"configuration.{key}: {configuration.get(key)!r} != {expected!r}")
    if provenance.get("trainer", {}).get("version") != "0.29.1":
        errors.append("trainer.version is not the inspected TRL 0.29.1")

    declared_native = provenance.get("export", {}).get("native_files", {})
    actual_files = sorted(completions.glob("*.parquet"))
    if sorted(path.name for path in actual_files) != sorted(declared_native):
        errors.append("native parquet file set differs from the provenance manifest")
    file_hashes: dict[str, str] = {}
    for path in actual_files:
        digest = _sha(path)
        file_hashes[path.name] = digest
        if declared_native.get(path.name) != digest:
            errors.append(f"native sha256 mismatch: {path.name}")
    sidecar_digest = _sha(sidecar_path)
    if provenance.get("grouping", {}).get("sidecar_sha256") != sidecar_digest:
        errors.append("sidecar sha256 mismatch")

    raw_rows: list[dict[str, Any]] = []
    for path in actual_files:
        table = pq.read_table(path)
        required_columns = {
            "step",
            "prompt",
            "completion",
            "task_score",
            "format_score",
            "advantage",
        }
        if not required_columns.issubset(table.column_names):
            errors.append(f"{path.name}: missing required raw columns")
            continue
        for row_number, raw in enumerate(table.to_pylist(), start=1):
            raw_rows.append(
                {
                    "step": int(raw["step"]),
                    "prompt": raw["prompt"],
                    "completion": raw["completion"],
                    "task_score": _finite(raw["task_score"], f"{path.name}:{row_number}.task"),
                    "format_score": _finite(
                        raw["format_score"], f"{path.name}:{row_number}.format"
                    ),
                    "advantage": _finite(raw["advantage"], f"{path.name}:{row_number}.advantage"),
                    "source_file": path.name,
                    "source_row": row_number,
                }
            )
    sidecar = [
        json.loads(line)
        for line in sidecar_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(sidecar) != len(raw_rows):
        errors.append(f"sidecar row count {len(sidecar)} != raw record count {len(raw_rows)}")

    groups: list[dict[str, Any]] = []
    groups_by_step: dict[int, list[dict[str, Any]]] = defaultdict(list)
    step_cursor: dict[int, int] = defaultdict(int)
    for start in range(0, len(raw_rows), 4):
        block = raw_rows[start : start + 4]
        if len(block) != 4 or len({row["step"] for row in block}) != 1:
            errors.append(f"raw contiguous group at row {start + 1} is not four rows of one step")
            break
        step = block[0]["step"]
        ordinal_in_step = step_cursor[step]
        step_cursor[step] += 1
        sidecar_block = sidecar[start : start + 4]
        if len(sidecar_block) == 4:
            for candidate, (raw, side) in enumerate(zip(block, sidecar_block, strict=True)):
                expected_group_id = f"gen_b{step - 1:05d}_g{ordinal_in_step:04d}"
                expected_rewards = {
                    "task_score": raw["task_score"],
                    "format_score": raw["format_score"],
                }
                if side.get("group_id") != expected_group_id:
                    errors.append(f"sidecar group_id mismatch at raw row {start + candidate + 1}")
                if (
                    side.get("generation_batch_index") != step - 1
                    or side.get("group_index") != ordinal_in_step
                    or side.get("candidate_index") != candidate
                ):
                    errors.append(
                        f"sidecar grouping indexes mismatch at raw row {start + candidate + 1}"
                    )
                if (
                    side.get("prompt") != raw["prompt"]
                    or side.get("completion") != raw["completion"]
                ):
                    errors.append(
                        f"sidecar text differs from raw parquet at row {start + candidate + 1}"
                    )
                if side.get("rewards") != expected_rewards:
                    errors.append(f"sidecar rewards differ at raw row {start + candidate + 1}")
                if side.get("advantage") != raw["advantage"]:
                    errors.append(f"sidecar advantage differs at raw row {start + candidate + 1}")
        task = [row["task_score"] for row in block]
        format_values = [row["format_score"] for row in block]
        weighted = [row["task_score"] + 0.25 * row["format_score"] for row in block]
        logged = [row["advantage"] for row in block]
        mean = _mean(weighted)
        std = _sample_std(weighted)
        recomputed = [(value - mean) / (std + EXPECTED_EPS) for value in weighted]
        alternative = [(value - mean) / (std + ALTERNATIVE_EPS) for value in weighted]
        deviations = [abs(left - right) for left, right in zip(recomputed, logged, strict=True)]
        task_success_count = sum(value >= 0.5 for value in task)
        aux_std = _sample_std(format_values)
        group = {
            "step": step,
            "group_id": sidecar[start].get("group_id") if len(sidecar_block) == 4 else None,
            "task_score": task,
            "format_score": format_values,
            "weighted_total": weighted,
            "logged_advantage": logged,
            "recomputed_advantage": recomputed,
            "mean_weighted_reward": mean,
            "sample_std_weighted_reward": std,
            "max_abs_advantage_deviation": max(deviations),
            "alternative_epsilon_0_2_max_abs_deviation": max(
                abs(left - right) for left, right in zip(alternative, logged, strict=True)
            ),
            "task_success_count": task_success_count,
            "effective_contrast": 0 < task_success_count < len(block),
            "all_wrong_aux_variance": task_success_count == 0 and aux_std > 1e-12,
        }
        groups.append(group)
        groups_by_step[step].append(group)
        if group["group_id"] != f"gen_b{step - 1:05d}_g{ordinal_in_step:04d}":
            errors.append(f"independent group id mismatch at raw group {start // 4}")

    by_step_summary: list[dict[str, Any]] = []
    for step in sorted({row["step"] for row in raw_rows}):
        step_rows = [row for row in raw_rows if row["step"] == step]
        task = [row["task_score"] for row in step_rows]
        format_values = [row["format_score"] for row in step_rows]
        weighted = [row["task_score"] + 0.25 * row["format_score"] for row in step_rows]
        unweighted_sum = [row["task_score"] + row["format_score"] for row in step_rows]
        by_step_summary.append(
            {
                "step": step,
                "records": len(step_rows),
                "task_success_records": sum(value >= 0.5 for value in task),
                "task_mean": _mean(task),
                "task_sample_std": _sample_std(task),
                "format_mean": _mean(format_values),
                "format_sample_std": _sample_std(format_values),
                "weighted_reward_mean": _mean(weighted),
                "weighted_reward_sample_std": _sample_std(weighted),
                "trainer_unweighted_reward_mean": _mean(unweighted_sum),
                "trainer_unweighted_reward_sample_std": _sample_std(unweighted_sum),
            }
        )

    trainer = json.loads(trainer_path.read_text(encoding="utf-8"))
    trainer_steps = {
        int(entry["step"]): entry
        for entry in trainer.get("log_history", [])
        if "step" in entry and "reward" in entry
    }
    trainer_differences: list[dict[str, Any]] = []
    trainer_worst = 0.0
    for item in by_step_summary:
        step = item["step"]
        entry = trainer_steps.get(step)
        if entry is None:
            errors.append(f"trainer state has no reward history for step {step}")
            continue
        pairs = {
            "reward": [item["trainer_unweighted_reward_mean"], float(entry["reward"])],
            "reward_std": [
                item["trainer_unweighted_reward_sample_std"],
                float(entry["reward_std"]),
            ],
            "task_mean": [
                item["task_mean"],
                float(entry["rewards/task_score/mean"]),
            ],
            "task_std": [
                item["task_sample_std"],
                float(entry["rewards/task_score/std"]),
            ],
            "format_mean": [
                item["format_mean"],
                float(entry["rewards/format_score/mean"]),
            ],
            "format_std": [
                item["format_sample_std"],
                float(entry["rewards/format_score/std"]),
            ],
        }
        row: dict[str, Any] = {"step": step}
        for name, (observed, expected) in pairs.items():
            difference = abs(observed - expected)
            row[name] = difference
            trainer_worst = max(trainer_worst, difference)
            if difference > args.trainer_tolerance:
                errors.append(
                    f"trainer state mismatch at step {step} {name}: {difference} > "
                    f"{args.trainer_tolerance}"
                )
        trainer_differences.append(row)
    if len(trainer_steps) != len(by_step_summary):
        errors.append("trainer reward history step count differs from raw data step count")

    task_success = sum(group["task_success_count"] for group in groups)
    summary = {
        "schema_version": "verirl.external_recompute.v1",
        "evidence_class": "real_framework_recomputation",
        "synthetic": False,
        "scope": (
            "Read-only independent recomputation of the five raw SmolLM2-360M TRL 0.29.1 "
            "completion parquet files. No production VeriRL aggregation is imported or called."
        ),
        "source": {
            "model": provenance.get("model", {}).get("id"),
            "trainer": "TRL 0.29.1",
            "native_parquet_count": len(actual_files),
            "native_file_sha256": file_hashes,
            "native_hashes_match_provenance": not any("native sha256" in error for error in errors),
            "sidecar_sha256": sidecar_digest,
            "sidecar_hash_matches_provenance": not any(
                "sidecar sha256" in error for error in errors
            ),
            "raw_text_published": False,
            "raw_parquet_preserved_read_only": True,
        },
        "recomputation": {
            "library_for_parquet_decode": f"pyarrow {pyarrow.__version__}",
            "uses_verirl": False,
            "uses_production_aggregation": False,
            "group_key": "step plus contiguous four-candidate generation group in raw order",
            "num_generations": 4,
            "reward_formula": "task_score + 0.25 * format_score",
            "reward_weights": [1.0, 0.25],
            "std_ddof": 1,
            "advantage_epsilon": EXPECTED_EPS,
            "epsilon_evidence": (
                "Inspected TRL 0.29.1 GRPO Trainer sum_then_normalize source: rewards use "
                "reward_weights then group mean; torch std uses its default sample correction "
                "and advantages divide by (std_rewards + 1e-4). GRPOConfig.epsilon=0.2 is a "
                "PPO clipping parameter, not the advantage denominator constant."
            ),
            "grouping_cross_check": (
                "All raw rows were joined to the collector sidecar for prompt/completion, "
                "rewards, candidate/group/batch indexes, group id and logged advantage."
            ),
            "trainer_log_reward_note": (
                "TRL trainer_state reward/reward_std are for the unweighted sum of raw "
                "reward-function outputs, not the weighted scalar used for advantage."
            ),
        },
        "summary": {
            "records": len(raw_rows),
            "groups": len(groups),
            "steps": len(by_step_summary),
            "task_success_records": task_success,
            "task_mean": _mean([row["task_score"] for row in raw_rows]),
            "task_success_by_step": {
                str(item["step"]): item["task_success_records"] for item in by_step_summary
            },
            "format_mean_by_step": {
                str(item["step"]): item["format_mean"] for item in by_step_summary
            },
            "task_mean_by_step": {str(item["step"]): item["task_mean"] for item in by_step_summary},
            "max_abs_advantage_deviation": max(
                group["max_abs_advantage_deviation"] for group in groups
            ),
            "nonzero_logged_advantages": sum(
                abs(value) > 0 for group in groups for value in group["logged_advantage"]
            ),
            "all_wrong_aux_variance_groups": sum(
                group["all_wrong_aux_variance"] for group in groups
            ),
            "task_zero_std_groups": sum(
                _sample_std(group["task_score"]) <= 1e-12 for group in groups
            ),
            "total_zero_std_groups": sum(
                _sample_std(group["weighted_total"]) <= 1e-12 for group in groups
            ),
            "effective_contrast_groups": sum(group["effective_contrast"] for group in groups),
            "alternative_epsilon_0_2_max_abs_advantage_deviation": max(
                group["alternative_epsilon_0_2_max_abs_deviation"] for group in groups
            ),
        },
        "trainer_state_checks": {
            "checked": not any("trainer" in error for error in errors),
            "sample_std_ddof": 1,
            "tolerance": args.trainer_tolerance,
            "max_abs_difference": trainer_worst,
            "by_step": trainer_differences,
        },
        "by_step": by_step_summary,
        "groups": groups,
        "errors": errors,
        "passed": not errors,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"records={summary['summary']['records']} groups={summary['summary']['groups']} "
        f"task_success={task_success} task_mean={summary['summary']['task_mean']:.6g} "
        f"all_wrong_aux_var={summary['summary']['all_wrong_aux_variance_groups']} "
        f"max_advantage_difference={summary['summary']['max_abs_advantage_deviation']!r} "
        f"passed={summary['passed']}"
    )
    for error in errors:
        print(f"ERROR: {error}", file=sys.stderr)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
