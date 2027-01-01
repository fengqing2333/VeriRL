"""Paired, item-aligned policy-degradation analysis for two scored prediction sets.

This module is CPU-only. It never aligns by file position: identity is the configured
dataset/seed/item key (plus candidate_id for repeated variants), and every reported
transition or interval is computed from those explicit pairs.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from verirl.verifiers.base import HeldoutEvaluator, TaskExample

_MISSING = object()
_ATTRIBUTE_KEYS = (
    "subset",
    "tool_family",
    "cell_type",
    "difficulty",
    "expected_action",
    "expected_tool",
    "called_tools",
    "timing_correct",
    "function_name_correct",
)


@dataclass(frozen=True, slots=True)
class PolicyRecord:
    """One independently scored observation normalized for paired policy comparison."""

    dataset: str
    seed: str
    item_id: str
    correct: bool
    action: str
    error: str | None
    explanation: str | None
    scenario_id: str
    group: str
    candidate_id: str | None = None
    task_version: str | None = None
    reference_id: str | None = None
    source_line: int | None = None
    source_path: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PolicyCompareConfig:
    """Configuration for identity, partial matching, evidence, and resampling."""

    allow_partial: bool = False
    pair_by_candidate_id: bool | None = None
    bootstrap_resamples: int = 2000
    bootstrap_seed: int = 202604
    confidence_level: float = 0.95
    max_samples_per_bucket: int = 2
    scope_note: str = ""

    def __post_init__(self) -> None:
        if self.bootstrap_resamples < 1:
            raise ValueError("bootstrap_resamples must be >= 1.")
        if not 0.0 < self.confidence_level < 1.0:
            raise ValueError("confidence_level must be strictly between 0 and 1.")
        if self.max_samples_per_bucket < 0:
            raise ValueError("max_samples_per_bucket must be >= 0.")


@dataclass(slots=True)
class PolicyComparison:
    """Structured policy comparison payload with JSON/Markdown helpers."""

    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return self.payload

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.payload, ensure_ascii=False, indent=indent)


def load_policy_mapping(
    mapping: str | Path | Mapping[str, Any] | None,
) -> dict[str, str]:
    """Load a canonical-field -> dotted-path mapping from YAML/JSON or a dict."""
    if mapping is None:
        return {}
    if isinstance(mapping, Mapping):
        raw: Any = dict(mapping)
    elif isinstance(mapping, (str, Path)):
        raw = yaml.safe_load(Path(mapping).read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError("Policy field mapping must be a YAML/JSON object.")
    else:
        raise TypeError(
            "mapping must be a path, mapping, or None; " f"got {type(mapping).__name__}."
        )
    raw = dict(raw)
    if "field_map" in raw:
        nested = raw["field_map"]
        if not isinstance(nested, Mapping):
            raise ValueError("field_map must be an object of canonical names to field paths.")
        raw = dict(nested)
    result: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, str) or not value.strip():
            raise ValueError("Policy mapping keys and paths must be non-empty strings.")
        result[key] = value
    return result


def _lookup(raw: Mapping[str, Any], path: str) -> Any:
    current: Any = raw
    for part in path.split("."):
        if isinstance(current, Mapping) and part in current:
            current = current[part]
        else:
            return _MISSING
    return current


def _get_field(
    raw: Mapping[str, Any],
    mapping: Mapping[str, str],
    canonical: str,
    *,
    fallbacks: Sequence[str] = (),
    source_label: str,
) -> tuple[Any, str | None]:
    if canonical in mapping:
        path = mapping[canonical]
        found = _lookup(raw, path)
        if found is _MISSING:
            raise ValueError(
                f"{source_label}: mapping for '{canonical}' points to missing path '{path}'."
            )
        return found, path
    if canonical in raw:
        return raw[canonical], canonical
    for fallback in fallbacks:
        if fallback in raw:
            return raw[fallback], fallback
    return _MISSING, None


def _text_or_none(value: Any, name: str, *, source_label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{source_label}: '{name}' must be a string or null.")
    return value


def _reference_digest(task: TaskExample) -> str:
    payload = {
        "prompt_id": task.prompt_id,
        "group_id": task.group_id,
        "prompt": task.prompt,
        "expected_action": task.expected_action,
        "expected_call": task.expected_call,
        "missing_args": task.missing_args,
        "tools": task.tools,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _read_raw_records(path: str | Path) -> list[tuple[int | None, Any]]:
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".jsonl":
        rows: list[tuple[int | None, Any]] = []
        with source.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    rows.append((line_number, json.loads(stripped)))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{source}:{line_number}: invalid JSON ({exc.msg})."
                    ) from exc
        return rows
    if suffix == ".json":
        try:
            data = json.loads(source.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{source}: invalid JSON ({exc.msg}).") from exc
        if isinstance(data, Mapping) and isinstance(data.get("records"), list):
            data = data["records"]
        elif isinstance(data, Mapping):
            data = [data]
        if not isinstance(data, list):
            raise ValueError(f"{source}: expected a JSON record array or a 'records' array.")
        return [(idx, row) for idx, row in enumerate(data, start=1)]
    raise ValueError(f"Policy comparison input must be .jsonl or .json, got {source.suffix!r}.")


def load_policy_records(
    path: str | Path,
    *,
    mapping: str | Path | Mapping[str, Any] | None = None,
    dataset: str | None = None,
    default_seed: str | None = None,
    tasks: Sequence[TaskExample] | None = None,
    evaluator: HeldoutEvaluator | None = None,
    score_threshold: float = 0.5,
) -> list[PolicyRecord]:
    """Load pre-scored records, or independently score bare predictions with tasks."""
    mapping_dict = load_policy_mapping(mapping)
    task_map = {task.prompt_id: task for task in tasks} if tasks is not None else {}
    if len(task_map) != len(tasks or ()):
        raise ValueError("Task examples contain duplicate prompt_id values.")
    if tasks is not None and evaluator is None:
        # Only required when an input actually lacks an explicit outcome field.
        pass
    records: list[PolicyRecord] = []
    source = Path(path)
    for line_number, raw in _read_raw_records(source):
        source_label = f"{source}:{line_number}"
        if not isinstance(raw, Mapping):
            raise ValueError(f"{source_label}: expected a JSON object.")
        item_value, _ = _get_field(
            raw,
            mapping_dict,
            "item_id",
            fallbacks=("item_id", "prompt_id", "id"),
            source_label=source_label,
        )
        if item_value is _MISSING or not isinstance(item_value, (str, int)):
            raise ValueError(f"{source_label}: a non-empty item_id/prompt_id is required.")
        item_id = str(item_value)
        if not item_id.strip():
            raise ValueError(f"{source_label}: item_id must be non-empty.")

        dataset_value, _ = _get_field(
            raw, mapping_dict, "dataset", source_label=source_label
        )
        dataset_text = (
            str(dataset_value)
            if dataset_value is not _MISSING and dataset_value is not None
            else dataset
        )
        if dataset_text is None or not str(dataset_text).strip():
            raise ValueError(
                f"{source_label}: dataset is missing; map a dataset field or pass --dataset."
            )
        dataset_text = str(dataset_text)

        seed_value, _ = _get_field(
            raw,
            mapping_dict,
            "seed",
            fallbacks=("seed", "start_id"),
            source_label=source_label,
        )
        if seed_value is _MISSING or seed_value is None:
            seed_text = default_seed or "unspecified"
        else:
            seed_text = str(seed_value)

        correct_value: Any = _MISSING
        if "correct" in mapping_dict:
            correct_value, _ = _get_field(
                raw, mapping_dict, "correct", source_label=source_label
            )
        else:
            for field_name in ("correct", "eval_success", "is_correct", "success"):
                if field_name in raw:
                    correct_value = raw[field_name]
                    break
        correct: bool | None
        if correct_value is not _MISSING:
            if not isinstance(correct_value, bool):
                raise ValueError(
                    f"{source_label}: outcome field must be a bool; use a mapped score field "
                    "with score_threshold for numeric scores."
                )
            correct = correct_value
        elif "score" in mapping_dict:
            score_value, _ = _get_field(
                raw, mapping_dict, "score", source_label=source_label
            )
            if isinstance(score_value, bool) or not isinstance(score_value, (int, float)):
                raise ValueError(f"{source_label}: mapped score must be a finite number.")
            score = float(score_value)
            if not math.isfinite(score):
                raise ValueError(f"{source_label}: mapped score must be finite.")
            correct = score >= score_threshold
        else:
            correct = None

        task: TaskExample | None = None
        if correct is None:
            if not task_map or evaluator is None:
                raise ValueError(
                    f"{source_label}: no explicit outcome field was found. Bare predictions "
                    "require task examples plus a registered evaluator (--tasks/--task), or an "
                    "explicit mapping of 'correct' (boolean) or 'score' (numeric)."
                )
            if item_id not in task_map:
                raise ValueError(
                    f"{source_label}: item_id {item_id!r} is absent from the supplied tasks."
                )
            task = task_map[item_id]
            completion_value, _ = _get_field(
                raw,
                mapping_dict,
                "completion",
                fallbacks=("completion",),
                source_label=source_label,
            )
            if completion_value is _MISSING or not isinstance(completion_value, str):
                raise ValueError(f"{source_label}: completion must be a string for scoring.")
            eval_result = evaluator.evaluate(task, completion_value)
            correct = eval_result.success
            eval_action = eval_result.predicted_action
            eval_error = eval_result.failure_category
        else:
            eval_action = None
            eval_error = None

        action_value, _ = _get_field(
            raw,
            mapping_dict,
            "action",
            fallbacks=("action", "action_type", "predicted_action", "parsed_action"),
            source_label=source_label,
        )
        action = (
            str(action_value)
            if action_value is not _MISSING and action_value is not None
            else (eval_action or "unknown")
        )
        error_value, _ = _get_field(
            raw,
            mapping_dict,
            "error",
            fallbacks=("error", "error_tag", "failure_category", "reason"),
            source_label=source_label,
        )
        error = (
            _text_or_none(error_value, "error", source_label=source_label)
            if error_value is not _MISSING
            else eval_error
        )
        explanation_value, _ = _get_field(
            raw,
            mapping_dict,
            "explanation",
            fallbacks=("explanation", "new_explanation"),
            source_label=source_label,
        )
        explanation = (
            _text_or_none(explanation_value, "explanation", source_label=source_label)
            if explanation_value is not _MISSING
            else None
        )
        scenario_value, _ = _get_field(
            raw,
            mapping_dict,
            "scenario_id",
            fallbacks=("scenario_id", "group_id"),
            source_label=source_label,
        )
        scenario_id = (
            str(scenario_value)
            if scenario_value is not _MISSING and scenario_value is not None
            else item_id
        )
        group_value, _ = _get_field(
            raw,
            mapping_dict,
            "group",
            fallbacks=("group", "tool_family", "subset", "category"),
            source_label=source_label,
        )
        group = (
            str(group_value)
            if group_value is not _MISSING and group_value is not None
            else "all"
        )
        candidate_value, _ = _get_field(
            raw, mapping_dict, "candidate_id", source_label=source_label
        )
        candidate_id = (
            str(candidate_value)
            if candidate_value is not _MISSING and candidate_value is not None
            else None
        )
        version_value, _ = _get_field(
            raw,
            mapping_dict,
            "task_version",
            fallbacks=("task_version", "protocol_version"),
            source_label=source_label,
        )
        task_version = (
            str(version_value)
            if version_value is not _MISSING and version_value is not None
            else None
        )
        if task_version is None and task is not None:
            protocol = task.metadata.get("protocol_version")
            task_version = str(protocol) if protocol is not None else None
        reference_value, _ = _get_field(
            raw,
            mapping_dict,
            "reference_id",
            fallbacks=("reference_id", "reference_digest"),
            source_label=source_label,
        )
        reference_id = (
            str(reference_value)
            if reference_value is not _MISSING and reference_value is not None
            else None
        )
        if reference_id is None and task is not None:
            reference_id = _reference_digest(task)

        attributes: dict[str, Any] = {}
        for key in _ATTRIBUTE_KEYS:
            if key in mapping_dict:
                attr_value, _ = _get_field(
                    raw, mapping_dict, key, source_label=source_label
                )
            elif key in raw:
                attr_value = raw[key]
            else:
                continue
            if attr_value is not _MISSING:
                attributes[key] = attr_value

        records.append(
            PolicyRecord(
                dataset=dataset_text,
                seed=seed_text,
                item_id=item_id,
                correct=correct,
                action=action,
                error=error,
                explanation=explanation,
                scenario_id=scenario_id,
                group=group,
                candidate_id=candidate_id,
                task_version=task_version,
                reference_id=reference_id,
                source_line=line_number,
                source_path=str(source),
                attributes=attributes,
            )
        )
    return records


def _pair_key(record: PolicyRecord, include_candidate: bool) -> tuple[str, ...]:
    key = (record.dataset, record.seed, record.item_id)
    if include_candidate:
        key += (record.candidate_id or "",)
    return key


def _index_records(
    records: Sequence[PolicyRecord],
    *,
    side: str,
    include_candidate: bool,
) -> dict[tuple[str, ...], PolicyRecord]:
    indexed: dict[tuple[str, ...], PolicyRecord] = {}
    for record in records:
        key = _pair_key(record, include_candidate)
        if key in indexed:
            first = indexed[key]
            raise ValueError(
                f"Duplicate {side} policy key {key!r} at {record.source_path}:"
                f"{record.source_line}; first seen at {first.source_path}:{first.source_line}."
            )
        indexed[key] = record
    return indexed


def _record_public(record: PolicyRecord) -> dict[str, Any]:
    return {
        "correct": record.correct,
        "action": record.action,
        "error": record.error,
        "explanation": record.explanation,
        "source_path": record.source_path,
        "source_line": record.source_line,
        "attributes": dict(record.attributes),
    }


def _sample_public(
    transition: str,
    baseline: PolicyRecord,
    candidate: PolicyRecord,
    *,
    include_candidate: bool,
) -> dict[str, Any]:
    return {
        "transition": transition,
        "dataset": candidate.dataset,
        "seed": candidate.seed,
        "item_id": candidate.item_id,
        "candidate_id": candidate.candidate_id if include_candidate else None,
        "scenario_id": candidate.scenario_id,
        "group": candidate.group,
        "baseline": _record_public(baseline),
        "candidate": _record_public(candidate),
    }


def _breakdown(
    pairs: Sequence[tuple[PolicyRecord, PolicyRecord]],
) -> list[dict[str, Any]]:
    counts: Counter[tuple[str, str | None, str | None]] = Counter(
        (candidate.action, candidate.error, candidate.explanation)
        for _, candidate in pairs
    )
    rows = [
        {"action": action, "error": error, "explanation": explanation, "count": count}
        for (action, error, explanation), count in counts.items()
    ]
    rows.sort(
        key=lambda row: (
            -int(row["count"]),
            str(row["action"]),
            str(row["error"] or ""),
            str(row["explanation"] or ""),
        )
    )
    return rows


def _attribute_summary(
    pairs: Sequence[tuple[PolicyRecord, PolicyRecord]],
) -> dict[str, dict[str, int]]:
    summaries: dict[str, dict[str, int]] = {}
    for key in _ATTRIBUTE_KEYS:
        values = [
            candidate.attributes[key]
            for _, candidate in pairs
            if key in candidate.attributes and candidate.attributes[key] is not None
        ]
        if not values:
            continue
        if all(isinstance(value, (str, int, float, bool)) for value in values):
            counter = Counter(str(value) for value in values)
            summaries[key] = dict(sorted(counter.items()))
    return summaries


def _seed_stats(pairs: Sequence[tuple[PolicyRecord, PolicyRecord]]) -> dict[str, Any]:
    both_correct = sum(1 for base, cand in pairs if base.correct and cand.correct)
    both_wrong = sum(1 for base, cand in pairs if not base.correct and not cand.correct)
    losses = sum(1 for base, cand in pairs if base.correct and not cand.correct)
    gains = sum(1 for base, cand in pairs if not base.correct and cand.correct)
    baseline_correct = both_correct + losses
    candidate_correct = both_correct + gains
    n = len(pairs)
    return {
        "pairs": n,
        "baseline_correct": baseline_correct,
        "candidate_correct": candidate_correct,
        "baseline_accuracy": baseline_correct / n if n else None,
        "candidate_accuracy": candidate_correct / n if n else None,
        "delta_pp": 100.0 * (candidate_correct - baseline_correct) / n if n else None,
        "gains": gains,
        "losses": losses,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
    }


def _bootstrap_intervals(
    pairs: Sequence[tuple[PolicyRecord, PolicyRecord]],
    config: PolicyCompareConfig,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    starts = sorted({candidate.seed for _, candidate in pairs})
    by_start: dict[str, dict[tuple[str, str], list[float]]] = defaultdict(
        lambda: defaultdict(lambda: [0.0, 0.0])
    )
    for baseline, candidate in pairs:
        cluster = (candidate.dataset, candidate.scenario_id)
        bucket = by_start[candidate.seed][cluster]
        bucket[0] += float(int(candidate.correct) - int(baseline.correct))
        bucket[1] += 1.0
    rng = np.random.default_rng(config.bootstrap_seed)
    alpha = (1.0 - config.confidence_level) / 2.0
    per_seed_ci: dict[str, Any] = {}
    start_arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for seed in starts:
        deltas = np.asarray([v[0] for v in by_start[seed].values()], dtype=np.float64)
        sizes = np.asarray([v[1] for v in by_start[seed].values()], dtype=np.float64)
        start_arrays[seed] = (deltas, sizes)
        draws = np.empty(config.bootstrap_resamples, dtype=np.float64)
        m = len(deltas)
        for idx in range(config.bootstrap_resamples):
            chosen = rng.integers(0, m, m)
            draws[idx] = 100.0 * float(deltas[chosen].sum() / sizes[chosen].sum())
        per_seed_ci[seed] = {
            "level": config.confidence_level,
            "lower_pp": float(np.quantile(draws, alpha)),
            "upper_pp": float(np.quantile(draws, 1.0 - alpha)),
            "bootstrap_resamples": config.bootstrap_resamples,
            "independent_units": m,
        }

    global_draws = np.empty(config.bootstrap_resamples, dtype=np.float64)
    for idx in range(config.bootstrap_resamples):
        selected = rng.integers(0, len(starts), len(starts))
        total_delta = 0.0
        total_size = 0.0
        for selected_idx in selected:
            deltas, sizes = start_arrays[starts[int(selected_idx)]]
            m = len(deltas)
            chosen = rng.integers(0, m, m)
            total_delta += float(deltas[chosen].sum())
            total_size += float(sizes[chosen].sum())
        global_draws[idx] = 100.0 * total_delta / total_size
    interval = {
        "method": (
            "hierarchical paired cluster bootstrap: resample starts with replacement, then "
            "scenario clusters within each selected start"
            if len(starts) > 1
            else "scenario-cluster paired bootstrap within a single start"
        ),
        "level": config.confidence_level,
        "bootstrap_resamples": config.bootstrap_resamples,
        "rng_seed": config.bootstrap_seed,
        "lower_pp": float(np.quantile(global_draws, alpha)),
        "upper_pp": float(np.quantile(global_draws, 1.0 - alpha)),
        "independent_units": sum(len(by_start[seed]) for seed in starts),
        "start_count": len(starts),
        "unit_definition": "(dataset, seed, scenario_id) cluster; variants share a cluster",
        "scope": (
            "multi_start_descriptive"
            if len(starts) > 1
            else "single_start_within_start_only"
        ),
        "limitations": [
            "Intervals are approximate and conditional on the observed datasets and starts.",
            "Scenario clusters are treated as exchangeable within a start; item variants do "
            "not increase the number of independent clusters.",
            "With few starts the seed-resampling distribution is coarse; this is not a "
            "cross-population guarantee.",
        ],
    }
    warnings: list[str] = []
    if len(starts) == 1:
        warnings.append(
            "Only one start/seed is present: no cross-seed stability claim is made; the "
            "interval reflects scenario resampling within that single start only."
        )
    else:
        warnings.append(
            f"{len(starts)} starts are present; the hierarchical interval is a descriptive "
            "small-K approximation, not proof of general cross-seed stability."
        )
    return interval, per_seed_ci, warnings


def compare_policy_records(
    baseline_records: Sequence[PolicyRecord],
    candidate_records: Sequence[PolicyRecord],
    *,
    baseline_name: str = "baseline",
    candidate_name: str = "candidate",
    config: PolicyCompareConfig | None = None,
) -> PolicyComparison:
    """Align by explicit keys and compute transitions, grouped degradation, and intervals."""
    if not baseline_records or not candidate_records:
        raise ValueError("Policy comparison requires non-empty baseline and candidate records.")
    cfg = PolicyCompareConfig() if config is None else config
    include_candidate = (
        cfg.pair_by_candidate_id
        if cfg.pair_by_candidate_id is not None
        else any(record.candidate_id is not None for record in baseline_records)
        or any(record.candidate_id is not None for record in candidate_records)
    )
    base_index = _index_records(
        baseline_records, side="baseline", include_candidate=include_candidate
    )
    cand_index = _index_records(
        candidate_records, side="candidate", include_candidate=include_candidate
    )
    base_keys = set(base_index)
    cand_keys = set(cand_index)
    missing_in_candidate = sorted(base_keys - cand_keys)
    missing_in_baseline = sorted(cand_keys - base_keys)
    if (missing_in_candidate or missing_in_baseline) and not cfg.allow_partial:
        raise ValueError(
            "Paired key sets differ; refusing silent intersection. "
            f"baseline-only={len(missing_in_candidate)}, candidate-only={len(missing_in_baseline)} "
            f"(examples: {missing_in_candidate[:3] + missing_in_baseline[:3]}). "
            "Use allow_partial=True / --allow-partial for an explicit partial comparison."
        )
    matched_keys = sorted(base_keys & cand_keys)
    if not matched_keys:
        raise ValueError("No matched policy keys between baseline and candidate.")
    pairs = [(base_index[key], cand_index[key]) for key in matched_keys]

    warnings: list[str] = []
    datasets_base = sorted({record.dataset for record in baseline_records})
    datasets_cand = sorted({record.dataset for record in candidate_records})
    if datasets_base != datasets_cand:
        warnings.append(
            "Dataset labels differ between inputs; unmatched records are reported as exclusions."
        )

    versions: dict[str, dict[str, set[str]]] = {"baseline": {}, "candidate": {}}
    for side, side_records in (
        ("baseline", baseline_records),
        ("candidate", candidate_records),
    ):
        for record in side_records:
            if record.task_version is not None:
                versions[side].setdefault(record.dataset, set()).add(record.task_version)
    for side, by_dataset in versions.items():
        for dataset_text, values in by_dataset.items():
            if len(values) > 1:
                raise ValueError(
                    f"{side} input has multiple task_version values for dataset {dataset_text!r}: "
                    f"{sorted(values)}."
                )
    for dataset_text in sorted(set(versions["baseline"]) | set(versions["candidate"])):
        b_versions = versions["baseline"].get(dataset_text)
        c_versions = versions["candidate"].get(dataset_text)
        if b_versions and c_versions and b_versions != c_versions:
            raise ValueError(
                f"Task version mismatch for dataset {dataset_text!r}: "
                f"baseline={sorted(b_versions)}, candidate={sorted(c_versions)}."
            )

    version_checked = 0
    version_partial = 0
    reference_checked = 0
    reference_partial = 0
    for baseline, candidate in pairs:
        if baseline.task_version is not None and candidate.task_version is not None:
            if baseline.task_version != candidate.task_version:
                raise ValueError(
                    "Task version mismatch for key "
                    f"{(candidate.dataset, candidate.seed, candidate.item_id)!r}."
                )
            version_checked += 1
        else:
            version_partial += 1
        if baseline.reference_id is not None and candidate.reference_id is not None:
            if baseline.reference_id != candidate.reference_id:
                raise ValueError(
                    "Reference-answer identity mismatch for key "
                    f"{(candidate.dataset, candidate.seed, candidate.item_id)!r}: "
                    "baseline and candidate are not paired against the same reference."
                )
            reference_checked += 1
        else:
            reference_partial += 1
    if version_partial:
        warnings.append(
            f"Task version was unavailable on at least one side for {version_partial} pairs."
        )
    if reference_partial:
        warnings.append(
            "Reference identity was unavailable on at least one side for "
            f"{reference_partial} pairs; those pairs were not reference-validated."
        )

    overall = _seed_stats(pairs)
    gains = [(base, cand) for base, cand in pairs if not base.correct and cand.correct]
    losses = [(base, cand) for base, cand in pairs if base.correct and not cand.correct]
    both_correct = [(base, cand) for base, cand in pairs if base.correct and cand.correct]
    both_wrong = [(base, cand) for base, cand in pairs if not base.correct and not cand.correct]

    actions = sorted(
        {base.action for base, _ in pairs} | {candidate.action for _, candidate in pairs}
    )
    matrix_counts = {action: Counter() for action in actions}
    for base, cand in pairs:
        matrix_counts[base.action][cand.action] += 1
    action_matrix = {
        "actions": actions,
        "matrix": [[matrix_counts[b][c] for c in actions] for b in actions],
        "counts": {
            b: {c: matrix_counts[b][c] for c in actions if matrix_counts[b][c]}
            for b in actions
            if matrix_counts[b]
        },
    }

    per_seed_rows: list[dict[str, Any]] = []
    seeds = sorted({candidate.seed for _, candidate in pairs})
    for seed in seeds:
        seed_pairs = [
            (base, cand) for base, cand in pairs if cand.seed == seed
        ]
        row = {"seed": seed, **_seed_stats(seed_pairs)}
        per_seed_rows.append(row)
    worst_seed = min(per_seed_rows, key=lambda row: (row["delta_pp"], row["seed"]))
    if len(seeds) == 1:
        warnings.append(
            "No cross-seed stability inference: all matched pairs share one seed/start."
        )

    group_counts: dict[str, Counter[tuple[bool, bool]]] = defaultdict(Counter)
    for base, cand in pairs:
        group_counts[cand.group][(base.correct, cand.correct)] += 1
    group_rows: list[dict[str, Any]] = []
    for group, counts in group_counts.items():
        n = sum(counts.values())
        base_ok = counts[(True, True)] + counts[(True, False)]
        cand_ok = counts[(True, True)] + counts[(False, True)]
        group_rows.append(
            {
                "group": group,
                "pairs": n,
                "baseline_correct": base_ok,
                "candidate_correct": cand_ok,
                "delta_pp": 100.0 * (cand_ok - base_ok) / n,
                "gains": counts[(False, True)],
                "losses": counts[(True, False)],
            }
        )
    group_rows.sort(key=lambda row: (row["delta_pp"], row["group"]))

    worst_group = min(group_rows, key=lambda row: (row["delta_pp"], row["group"]))

    interval, per_seed_ci, bootstrap_warnings = _bootstrap_intervals(pairs, cfg)
    warnings.extend(bootstrap_warnings)
    if not include_candidate:
        warnings.append(
            "candidate_id was not used for pairing; repeated candidates for one item would be "
            "rejected as duplicate keys."
        )

    max_samples = cfg.max_samples_per_bucket
    representative: list[dict[str, Any]] = []
    if max_samples > 0:
        for transition, selected in (
            ("correct_to_wrong", losses),
            ("wrong_to_correct", gains),
        ):
            buckets: dict[tuple[str, str | None, str | None], list[PolicyRecord]] = defaultdict(
                list
            )
            for _, candidate in selected:
                buckets[
                    (candidate.action, candidate.error, candidate.explanation)
                ].append(candidate)
            for bucket_key in sorted(buckets, key=lambda k: tuple(str(x or "") for x in k)):
                items = sorted(
                    buckets[bucket_key],
                    key=lambda rec: (
                        rec.dataset,
                        rec.seed,
                        rec.item_id,
                        rec.candidate_id or "",
                    ),
                )
                for candidate in items[:max_samples]:
                    base = base_index[_pair_key(candidate, include_candidate)]
                    representative.append(
                        _sample_public(
                            transition,
                            base,
                            candidate,
                            include_candidate=include_candidate,
                        )
                    )

    loss_breakdown = _breakdown(losses)
    gain_breakdown = _breakdown(gains)
    observed = [
        f"On {overall['pairs']} matched pairs, baseline correctness was "
        f"{overall['baseline_correct']}/{overall['pairs']} and candidate correctness was "
        f"{overall['candidate_correct']}/{overall['pairs']}: "
        f"{overall['delta_pp']:+.2f} percentage points (pp).",
        f"Transitions: correct→wrong={len(losses)}, wrong→correct={len(gains)}, "
        f"both correct={len(both_correct)}, both wrong={len(both_wrong)}.",
    ]
    loss_action_counts = Counter(candidate.action for _, candidate in losses)
    if loss_action_counts:
        observed.append(
            "Correct→wrong candidate actions: "
            + ", ".join(f"{action}={count}" for action, count in loss_action_counts.most_common())
            + "."
        )
    possible_causes: list[dict[str, str]] = []
    if loss_action_counts.get("clarify"):
        possible_causes.append(
            {
                "statement": (
                    "A decision-boundary shift toward clarification could contribute to the "
                    "losses ending in 'clarify'; this is a hypothesis, not a causal estimate."
                ),
                "status": "hypothesis_not_verified",
            }
        )
    if loss_action_counts.get("malformed"):
        possible_causes.append(
            {
                "statement": (
                    "Malformed-output losses may reflect decoding or output-format/parser "
                    "compatibility differences; the comparison alone does not identify which."
                ),
                "status": "hypothesis_not_verified",
            }
        )
    if loss_action_counts.get("refuse"):
        possible_causes.append(
            {
                "statement": (
                    "Losses ending in refusal are a distinct failure mode and should not be "
                    "collapsed into the same 'more conservative' explanation as other losses."
                ),
                "status": "hypothesis_not_verified",
            }
        )
    if loss_action_counts.get("call") or any(
        candidate.explanation and "premature" in candidate.explanation
        for _, candidate in losses
    ):
        possible_causes.append(
            {
                "statement": (
                    "Call-ending losses may reflect earlier call timing or function-identity "
                    "errors; check the recorded explanation/call attributes separately."
                ),
                "status": "hypothesis_not_verified",
            }
        )
    if not possible_causes:
        possible_causes.append(
            {
                "statement": (
                    "No task-specific causal mechanism is identified by this paired comparison."
                ),
                "status": "not_identified",
            }
        )
    possible_causes.append(
        {
            "statement": (
                "Training reward composition, data mix, decoding settings, or parser version "
                "could affect the observed transitions, but none is manipulated here."
            ),
            "status": "hypothesis_not_verified",
        }
    )

    payload: dict[str, Any] = {
        "analysis": "policy",
        "baseline_name": baseline_name,
        "candidate_name": candidate_name,
        "baseline": {
            "records": len(baseline_records),
            "matched_records": len(pairs),
            "datasets": datasets_base,
            "seeds": sorted({record.seed for record in baseline_records}),
        },
        "candidate": {
            "records": len(candidate_records),
            "matched_records": len(pairs),
            "datasets": datasets_cand,
            "seeds": sorted({record.seed for record in candidate_records}),
        },
        "pairing": {
            "key_fields": [
                "dataset",
                "seed",
                "item_id",
                *(["candidate_id"] if include_candidate else []),
            ],
            "aligns_by_file_order": False,
            "partial_comparison": bool(missing_in_candidate or missing_in_baseline),
        },
        "coverage": {
            "baseline_records": len(baseline_records),
            "candidate_records": len(candidate_records),
            "matched_pairs": len(pairs),
            "baseline_coverage": len(pairs) / len(baseline_records),
            "candidate_coverage": len(pairs) / len(candidate_records),
            "missing_in_candidate": [list(key) for key in missing_in_candidate],
            "missing_in_baseline": [list(key) for key in missing_in_baseline],
        },
        "identity_validation": {
            "task_versions_compared": version_checked,
            "task_version_missing_for_pairs": version_partial,
            "reference_ids_compared": reference_checked,
            "reference_missing_for_pairs": reference_partial,
        },
        "overall": overall,
        "action_transition_matrix": action_matrix,
        "loss_breakdown": loss_breakdown,
        "gain_breakdown": gain_breakdown,
        "loss_action_counts": dict(loss_action_counts),
        "loss_attribute_summary": _attribute_summary(losses),
        "group_breakdown": group_rows,
        "worst_group": worst_group,
        "per_seed": per_seed_rows,
        "worst_seed": worst_seed,
        "per_seed_intervals": per_seed_ci,
        "interval": interval,
        "representative_samples": representative,
        "interpretation": {
            "observed": observed,
            "possible_causes": possible_causes,
            "unverified_hypotheses": [
                "No intervention on training data, reward weights, decoding, or parser version "
                "is performed in this comparison.",
                "A paired outcome comparison does not measure gradient contribution or prove "
                "internal model intent.",
            ],
        },
        "scope_note": cfg.scope_note,
        "warnings": warnings,
    }
    return PolicyComparison(payload=payload)


def compare_policy_files(
    baseline_path: str | Path,
    candidate_path: str | Path,
    *,
    baseline_mapping: str | Path | Mapping[str, Any] | None = None,
    candidate_mapping: str | Path | Mapping[str, Any] | None = None,
    baseline_name: str | None = None,
    candidate_name: str | None = None,
    dataset: str | None = None,
    tasks: Sequence[TaskExample] | None = None,
    evaluator: HeldoutEvaluator | None = None,
    score_threshold: float = 0.5,
    config: PolicyCompareConfig | None = None,
) -> PolicyComparison:
    """End-to-end file API shared by the CLI and Python callers."""
    base_path = Path(baseline_path)
    cand_path = Path(candidate_path)
    baseline_records = load_policy_records(
        base_path,
        mapping=baseline_mapping,
        dataset=dataset,
        tasks=tasks,
        evaluator=evaluator,
        score_threshold=score_threshold,
    )
    candidate_records = load_policy_records(
        cand_path,
        mapping=candidate_mapping,
        dataset=dataset,
        tasks=tasks,
        evaluator=evaluator,
        score_threshold=score_threshold,
    )
    return compare_policy_records(
        baseline_records,
        candidate_records,
        baseline_name=baseline_name or base_path.stem,
        candidate_name=candidate_name or cand_path.stem,
        config=config,
    )


def _pp(value: float | None) -> str:
    return "N/A" if value is None else f"{value:+.2f} pp"


def _pct(value: float | None) -> str:
    return "N/A" if value is None else f"{100.0 * value:.2f}%"


def render_policy_markdown(comparison: PolicyComparison) -> str:
    """Render a task-agnostic paired policy-degradation report."""
    data = comparison.to_dict()
    overall = data["overall"]
    interval = data["interval"]
    lines: list[str] = [
        "# VeriRL Policy Degradation Comparison Report",
        "",
        f"- **Baseline**: `{data['baseline_name']}` | **Candidate**: `{data['candidate_name']}`",
        f"- **Matched pairs**: {overall['pairs']} | **Pairing key**: "
        f"`{', '.join(data['pairing']['key_fields'])}` | **File-order alignment**: disabled",
        f"- **Coverage**: baseline {data['coverage']['matched_pairs']}/"
        f"{data['coverage']['baseline_records']}, candidate "
        f"{data['coverage']['matched_pairs']}/{data['coverage']['candidate_records']}",
        f"- **Task versions compared**: {data['identity_validation']['task_versions_compared']} | "
        f"**Reference IDs compared**: {data['identity_validation']['reference_ids_compared']}",
    ]
    if data.get("scope_note"):
        lines.append(f"- **Scope**: {data['scope_note']}")

    lines.extend(
        [
            "",
            "## Paired Accuracy Change (percentage points)",
            "",
            "| Baseline correct | Candidate correct | Baseline accuracy | Candidate accuracy | "
            "Delta | Both correct | Both wrong | Correct→wrong | Wrong→correct |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| {overall['baseline_correct']}/{overall['pairs']} | "
            f"{overall['candidate_correct']}/{overall['pairs']} | "
            f"{_pct(overall['baseline_accuracy'])} | {_pct(overall['candidate_accuracy'])} | "
            f"{_pp(overall['delta_pp'])} | {overall['both_correct']} | {overall['both_wrong']} | "
            f"{overall['losses']} | {overall['gains']} |",
            "",
            "Accuracy changes are reported in **percentage points (pp)**, not relative percent.",
        ]
    )

    matrix = data["action_transition_matrix"]
    lines.extend(
        [
            "",
            "## Action Transition Matrix",
            "",
            "Rows are baseline actions; columns are candidate actions.",
            "",
            "| Baseline \\ Candidate | " + " | ".join(f"`{a}`" for a in matrix["actions"]) + " |",
            "|---|" + "---:|" * len(matrix["actions"]),
        ]
    )
    for row_action, row in zip(matrix["actions"], matrix["matrix"], strict=True):
        lines.append(
            f"| `{row_action}` | " + " | ".join(str(count) for count in row) + " |"
        )

    lines.extend(
        [
            "",
            "## Degradation Breakdown (correct→wrong)",
            "",
            "Old error labels and new explanation fields are retained; counts are candidate-side.",
            "",
            "| Candidate action | Old/recorded error | Explanation | Count |",
            "|---|---|---|---:|",
        ]
    )
    if data["loss_breakdown"]:
        for row in data["loss_breakdown"]:
            lines.append(
                f"| `{row['action']}` | `{row['error'] or '—'}` | "
                f"`{row['explanation'] or '—'}` | {row['count']} |"
            )
    else:
        lines.append("| — | — | No correct→wrong transitions | 0 |")
    if data["loss_attribute_summary"]:
        lines.extend(["", "Loss attribute summary:"])
        for name, counts in data["loss_attribute_summary"].items():
            rendered = ", ".join(f"{key}={value}" for key, value in counts.items())
            lines.append(f"- `{name}`: {rendered}.")

    lines.extend(
        [
            "",
            "## Worst Group and Seed",
            "",
            "| Unit | Pairs | Baseline correct | Candidate correct | Delta |",
            "|---|---:|---:|---:|---:|",
            f"| worst group `{data['worst_group']['group']}` | {data['worst_group']['pairs']} | "
            f"{data['worst_group']['baseline_correct']} | "
            f"{data['worst_group']['candidate_correct']} | "
            f"{_pp(data['worst_group']['delta_pp'])} |",
            f"| worst seed `{data['worst_seed']['seed']}` | {data['worst_seed']['pairs']} | "
            f"{data['worst_seed']['baseline_correct']} | "
            f"{data['worst_seed']['candidate_correct']} | "
            f"{_pp(data['worst_seed']['delta_pp'])} |",
            "",
            "### Per-Start Results",
            "",
            "| Seed/start | Pairs | Baseline | Candidate | Delta | Gain | Loss |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in data["per_seed"]:
        lines.append(
            f"| `{row['seed']}` | {row['pairs']} | {row['baseline_correct']} | "
            f"{row['candidate_correct']} | {_pp(row['delta_pp'])} | {row['gains']} | "
            f"{row['losses']} |"
        )

    lines.extend(
        [
            "",
            "### Grouped Degradation",
            "",
            "| Group | Pairs | Baseline | Candidate | Delta | Gain | Loss |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in data["group_breakdown"]:
        lines.append(
            f"| `{row['group']}` | {row['pairs']} | {row['baseline_correct']} | "
            f"{row['candidate_correct']} | {_pp(row['delta_pp'])} | {row['gains']} | "
            f"{row['losses']} |"
        )

    lines.extend(
        [
            "",
            "## Paired Interval",
            "",
            f"- **Method**: {interval['method']}.",
            f"- **{100 * interval['level']:.0f}% interval for delta**: "
            f"[{interval['lower_pp']:+.2f}, {interval['upper_pp']:+.2f}] pp.",
            f"- **Resamples / RNG seed**: {interval['bootstrap_resamples']} / "
            f"`{interval['rng_seed']}`.",
            f"- **Independent units**: {interval['independent_units']} "
            f"({interval['unit_definition']}); starts={interval['start_count']}.",
            f"- **Scope**: `{interval['scope']}`.",
        ]
    )
    for limitation in interval["limitations"]:
        lines.append(f"- **Limitation**: {limitation}")
    for warning in data["warnings"]:
        lines.append(f"- **Warning**: {warning}")

    lines.extend(
        [
            "",
            "## Representative Samples (IDs and necessary fields only)",
            "",
            "No prompt or completion text is included by default. Source locations identify the "
            "original row.",
            "",
            "| Transition | Dataset / seed / item / candidate | Baseline action/error | "
            "Candidate action/error/explanation | Source lines (base/cand) |",
            "|---|---|---|---|---|",
        ]
    )
    if data["representative_samples"]:
        for sample in data["representative_samples"]:
            key_text = (
                f"{sample['dataset']} / {sample['seed']} / {sample['item_id']} / "
                f"{sample['candidate_id'] or '—'}"
            )
            base, cand = sample["baseline"], sample["candidate"]
            lines.append(
                f"| `{sample['transition']}` | `{key_text}` | "
                f"`{base['action']}` / `{base['error'] or '—'}` | "
                f"`{cand['action']}` / `{cand['error'] or '—'}` / "
                f"`{cand['explanation'] or '—'}` | "
                f"{base['source_path']}:{base['source_line']} / "
                f"{cand['source_path']}:{cand['source_line']} |"
            )
    else:
        lines.append("| — | No selected transitions | — | — | — |")

    lines.extend(
        [
            "",
            "## Interpretation: Observed, Possible Causes, and Unverified Hypotheses",
            "",
            "### Observed behavior",
            "",
        ]
    )
    for item in data["interpretation"]["observed"]:
        lines.append(f"- {item}")
    lines.extend(["", "### Possible causes (not verified by this comparison)", ""])
    for item in data["interpretation"]["possible_causes"]:
        lines.append(f"- {item['statement']} (`{item['status']}`)")
    lines.extend(["", "### Unverified hypotheses", ""])
    for item in data["interpretation"]["unverified_hypotheses"]:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def write_policy_comparison(
    comparison: PolicyComparison,
    *,
    md_path: str | Path | None = None,
    json_path: str | Path | None = None,
) -> str:
    """Write paired policy report to Markdown and/or structured JSON."""
    markdown = render_policy_markdown(comparison)
    if md_path is not None:
        target = Path(md_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(markdown, encoding="utf-8", newline="\n")
    if json_path is not None:
        target = Path(json_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(comparison.to_json(indent=2) + "\n", encoding="utf-8", newline="\n")
    return markdown
