from __future__ import annotations

import math
import statistics
from pathlib import Path

import pytest

from verirl.diagnostics import (
    AdvantageAuditConfig,
    DiagnosticConfig,
    analyze_rollouts,
    audit_logged_advantages,
)
from verirl.schema import RolloutRecord, load_rollouts

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "v5_1" / "train"
CASES = [
    ("A_", "group", 52.84081349, 1e-4),
    ("C1", "none", 3.0, 1e-4),
    ("C2", "batch", 9.13034475, 1e-4),
]


def _source(prefix: str) -> Path:
    matches = sorted(RUNS.glob(prefix + "*converted/rollouts.jsonl"))
    if not matches:
        pytest.skip(f"local real V5.1 artifact for {prefix} is not available")
    return matches[0]


def _batch_key(record: RolloutRecord) -> str:
    grouping = record.metadata["native_grouping"]
    if grouping.get("advantage_batch_id"):
        return str(grouping["advantage_batch_id"])
    return f"legacy_generation_batch_{grouping['generation_batch_index']}"


def _manual_abs_sum(records: list[RolloutRecord], normalization: str, eps: float) -> float:
    groups: dict[tuple[int, str], list[RolloutRecord]] = {}
    batches: dict[str, list[float]] = {}
    for record in records:
        groups.setdefault((record.step, record.group_id), []).append(record)
        if normalization == "batch":
            batches.setdefault(_batch_key(record), []).append(record.total_reward)
    batch_std = {
        key: statistics.stdev(values) if len(values) > 1 else 0.0
        for key, values in batches.items()
    }
    total = 0.0
    for group_records in groups.values():
        values = [record.total_reward for record in group_records]
        mean = sum(values) / len(values)
        if normalization == "group":
            denominator = statistics.stdev(values) if len(values) > 1 else 0.0
        elif normalization == "batch":
            denominator = batch_std[_batch_key(group_records[0])]
        else:
            denominator = None
        if denominator is None:
            advantages = [value - mean for value in values]
        else:
            advantages = [
                (value - mean) / (denominator + eps) for value in values
            ]
        total += math.fsum(abs(value) for value in advantages)
    return total


@pytest.mark.parametrize(("prefix", "normalization", "expected", "eps"), CASES)
def test_real_v51_normalization_absolute_advantage_sums(
    prefix: str, normalization: str, expected: float, eps: float
) -> None:
    records = load_rollouts(_source(prefix))
    report = analyze_rollouts(
        records,
        DiagnosticConfig(
            eps=eps,
            std_ddof=1,
            normalization=normalization,
        ),
    )
    manual = _manual_abs_sum(records, normalization, eps)
    assert report.total_abs_advantage == pytest.approx(manual, abs=1e-10)
    assert report.total_abs_advantage == pytest.approx(expected, abs=1e-6)
    assert report.total_abs_advantage == pytest.approx(
        sum(abs(record.logged_advantage or 0.0) for record in records), abs=1e-6
    )
    audit = audit_logged_advantages(
        records,
        AdvantageAuditConfig(
            eps=eps,
            std_ddof=1,
            tolerance=1e-5,
            normalization=normalization,
        ),
    )
    assert audit.verdict == "consistent"
    assert audit.passed is True
    assert sum(
        abs(item.recomputed_advantage)
        for group in audit.groups
        for item in group.items
    ) == pytest.approx(report.total_abs_advantage, abs=1e-10)
