"""Shared scalar advantage normalization for audits and diagnostics.

Only reward arithmetic belongs here.  The supported TRL 0.29.1
``sum_then_normalize`` modes subtract the within-group mean and optionally
divide by a group or generation-batch standard deviation.  These values are
scalar advantages; they are not gradients, losses, or clipping statistics.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from verirl.numerics import (
    require_ddof,
    require_positive_finite,
    require_real,
    stable_mean_std,
)
from verirl.schema import RolloutRecord

NORMALIZATION_MODES = ("group", "batch", "none")


def validate_normalization(value: str) -> str:
    """Validate the scalar GRPO normalization name."""
    if value not in NORMALIZATION_MODES:
        raise ValueError(
            "normalization must be one of 'group', 'batch', or 'none', "
            f"got {value!r}."
        )
    return value


@dataclass(frozen=True, slots=True)
class NormalizedGroupResult:
    """Mean, descriptive std, applied denominator std, and candidate advantages."""

    mean: float
    std: float
    denominator_std: float | None
    advantages: tuple[float, ...]


def _verified_batch_id(record: RolloutRecord) -> str:
    grouping = record.metadata.get("native_grouping")
    if not isinstance(grouping, Mapping):
        raise ValueError(
            "Batch normalization requires verified generation-batch boundaries; "
            "record metadata has no native_grouping evidence."
        )
    explicit_id = grouping.get("advantage_batch_id")
    explicitly_verified = grouping.get("batch_boundaries_verified") is True
    legacy_verified = grouping.get("provenance_verified") is True
    if isinstance(explicit_id, str) and explicit_id:
        if explicitly_verified or legacy_verified:
            return explicit_id
    generation_index = grouping.get("generation_batch_index")
    if (
        isinstance(generation_index, int)
        and not isinstance(generation_index, bool)
        and generation_index >= 0
        and (explicitly_verified or legacy_verified)
    ):
        # V5.1.0 sidecar records did not carry advantage_batch_id, but did carry
        # the observed generation_batch_index and provenance_verified flag.
        return f"generation_batch_{generation_index}"
    if explicitly_verified or (
        legacy_verified
        and grouping.get("basis") in {"contiguous_equal_prompt_rows_within_step"}
    ):
        # One generation batch per logged step puts all rows of that step in
        # one verified batch.
        return f"native_step_{record.step}"
    raise ValueError(
        "Batch normalization requires verified generation-batch boundaries; "
        "the batch identity or its verification evidence is missing."
    )


def verified_batch_ids(
    records: Sequence[RolloutRecord],
) -> dict[tuple[int, str], str]:
    """Return one verified batch ID per sampling group or fail closed."""
    result: dict[tuple[int, str], str] = {}
    for record in records:
        group_key = (record.step, record.group_id)
        batch_id = _verified_batch_id(record)
        previous = result.get(group_key)
        if previous is not None and previous != batch_id:
            raise ValueError(
                f"Group {record.group_id!r} at step {record.step} spans multiple "
                "claimed generation batches; batch normalization is unavailable."
            )
        result[group_key] = batch_id
    return result


def _finite_advantages(
    values: Sequence[float],
    *,
    mean: float,
    denominator_std: float | None,
    eps: float,
    name: str,
) -> tuple[float, ...]:
    result: list[float] = []
    denominator = None if denominator_std is None else denominator_std + eps
    if denominator is not None and not math.isfinite(denominator):
        raise ValueError(f"Numeric overflow while forming the {name} denominator.")
    for value in values:
        centered = value - mean
        if not math.isfinite(centered):
            raise ValueError(f"Numeric overflow while centering {name}.")
        advantage = centered if denominator is None else centered / denominator
        if not math.isfinite(advantage):
            raise ValueError(f"Numeric overflow while computing {name} advantages.")
        result.append(float(advantage))
    return tuple(result)


def compute_normalized_advantages(
    groups: Mapping[tuple[int, str], Sequence[float]],
    *,
    normalization: str = "group",
    eps: float = 1e-8,
    std_ddof: int = 0,
    batch_ids: Mapping[tuple[int, str], str] | None = None,
    effective_group_ddofs: Mapping[tuple[int, str], int] | None = None,
    name: str = "total rewards",
) -> dict[tuple[int, str], NormalizedGroupResult]:
    """Compute group/batch/none scalar advantages with one shared implementation."""
    mode = validate_normalization(normalization)
    epsilon = require_positive_finite(eps, "eps")
    correction = require_ddof(std_ddof, "std_ddof")
    if not groups:
        return {}

    numeric_groups: dict[tuple[int, str], list[float]] = {}
    group_stats: dict[tuple[int, str], tuple[float, float]] = {}
    for key, values in groups.items():
        group_values = [require_real(value, name) for value in values]
        if not group_values:
            raise ValueError(f"Group {key!r} has no rewards for {name}.")
        group_ddof = (
            correction
            if effective_group_ddofs is None
            else require_ddof(effective_group_ddofs.get(key, correction), "group_ddof")
        )
        mean, std = stable_mean_std(group_values, ddof=group_ddof, name=name)
        numeric_groups[key] = group_values
        group_stats[key] = (mean, std)

    batch_stds: dict[str, float] = {}
    group_batches: dict[tuple[int, str], str] = {}
    if mode == "batch":
        if batch_ids is None:
            raise ValueError(
                "Batch normalization requires verified generation-batch boundaries; "
                "no verified batch map was supplied."
            )
        if set(batch_ids) != set(numeric_groups):
            raise ValueError(
                "Batch normalization requires exactly one verified batch ID per group."
            )
        rewards_by_batch: dict[str, list[float]] = defaultdict(list)
        for key, values in numeric_groups.items():
            batch_id = batch_ids[key]
            if not isinstance(batch_id, str) or not batch_id:
                raise ValueError(f"Group {key!r} has an invalid verified batch ID.")
            group_batches[key] = batch_id
            rewards_by_batch[batch_id].extend(values)
        for batch_id, values in rewards_by_batch.items():
            _, batch_stds[batch_id] = stable_mean_std(
                values,
                ddof=correction,
                name=f"batch {batch_id!r} rewards",
            )

    results: dict[tuple[int, str], NormalizedGroupResult] = {}
    for key, values in numeric_groups.items():
        mean, std = group_stats[key]
        if mode == "group":
            denominator_std: float | None = std
        elif mode == "batch":
            denominator_std = batch_stds[group_batches[key]]
        else:
            denominator_std = None
        results[key] = NormalizedGroupResult(
            mean=mean,
            std=std,
            denominator_std=denominator_std,
            advantages=_finite_advantages(
                values,
                mean=mean,
                denominator_std=denominator_std,
                eps=epsilon,
                name=f"{key!r} {name}",
            ),
        )
    return results
