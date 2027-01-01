"""Generic field-mapping adapter to convert arbitrary JSONL logs into VeriRL RolloutRecords."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from verirl.adapters.report import ConversionReport, ConversionResult
from verirl.schema import DEFAULT_REWARD_TOL, RolloutRecord, RolloutValidationError, dump_rollouts

_MISSING = object()
_CONFIG_KEYS = (
    "field_map",
    "aux_reward_fields",
    "aux_reward_weights",
    "defaults",
    "estimate_tokens",
    "reward_mode",
)


@dataclass(frozen=True, slots=True)
class GenericAdapterConfig:
    """Field-mapping configuration for converting custom rollout records."""

    field_map: dict[str, str] = field(default_factory=dict)
    aux_reward_fields: dict[str, str] = field(default_factory=dict)
    aux_reward_weights: dict[str, float] = field(default_factory=dict)
    defaults: dict[str, Any] = field(default_factory=dict)
    estimate_tokens: bool = False
    reward_mode: str = "auto"


def _lookup_path(data: Mapping[str, Any], path: str) -> Any:
    current: Any = data
    for part in path.split("."):
        if isinstance(current, Mapping) and part in current:
            current = current[part]
        else:
            return _MISSING
    return current


def load_mapping(
    mapping: str | Path | Mapping[str, Any] | GenericAdapterConfig | None,
) -> GenericAdapterConfig:
    """Load a GenericAdapterConfig from a config object, mapping, or YAML/JSON file."""
    if mapping is None:
        return GenericAdapterConfig()
    if isinstance(mapping, GenericAdapterConfig):
        return mapping
    if isinstance(mapping, (str, Path)):
        path = Path(mapping)
        text = path.read_text(encoding="utf-8")
        raw = yaml.safe_load(text)
        if not isinstance(raw, Mapping):
            raise ValueError(f"Mapping file '{path}' must define a YAML/JSON object.")
    elif isinstance(mapping, Mapping):
        raw = mapping
    else:
        raise TypeError(
            "mapping must be a path, mapping, GenericAdapterConfig, or None; "
            f"got {type(mapping).__name__}."
        )

    if any(key in raw for key in _CONFIG_KEYS):
        field_map = dict(raw.get("field_map") or {})
        aux_reward_fields = dict(raw.get("aux_reward_fields") or {})
        aux_reward_weights = dict(raw.get("aux_reward_weights") or {})
        defaults = dict(raw.get("defaults") or {})
        estimate_tokens = bool(raw.get("estimate_tokens", False))
        reward_mode = str(raw.get("reward_mode", "auto"))
        if reward_mode not in {"auto", "task", "total_only"}:
            raise ValueError(
                "reward_mode must be 'auto', 'task', or 'total_only'; "
                f"got {reward_mode!r}."
            )
        return GenericAdapterConfig(
            field_map=field_map,
            aux_reward_fields=aux_reward_fields,
            aux_reward_weights=aux_reward_weights,
            defaults=defaults,
            estimate_tokens=estimate_tokens,
            reward_mode=reward_mode,
        )

    return GenericAdapterConfig(field_map={str(k): str(v) for k, v in raw.items()})


def _resolve_field(
    raw: Mapping[str, Any],
    canonical: str,
    cfg: GenericAdapterConfig,
    fallback: Any = _MISSING,
) -> Any:
    if canonical in cfg.field_map:
        found = _lookup_path(raw, cfg.field_map[canonical])
        if found is not _MISSING:
            return found
    if canonical in raw:
        return raw[canonical]
    if canonical in cfg.defaults:
        return cfg.defaults[canonical]
    return fallback


def _resolve_required(
    raw: Mapping[str, Any],
    canonical: str,
    cfg: GenericAdapterConfig,
    *,
    line_number: int,
) -> tuple[Any, str]:
    if canonical in cfg.field_map:
        path = cfg.field_map[canonical]
        found = _lookup_path(raw, path)
        if found is _MISSING:
            raise RolloutValidationError(
                f"Explicit mapping for '{canonical}' points to missing field path '{path}'. "
                "Fix field_map or the source record; no fallback to a same-named raw key was used.",
                line_number=line_number,
            )
        return found, path
    if canonical in raw:
        return raw[canonical], canonical
    if canonical in cfg.defaults:
        return cfg.defaults[canonical], f"defaults.{canonical}"
    raise RolloutValidationError(
        f"Missing required canonical field '{canonical}'. Map it in field_map"
        + (f" (available paths include {cfg.field_map})" if cfg.field_map else "")
        + ".",
        line_number=line_number,
    )


def _resolve_optional(
    raw: Mapping[str, Any],
    canonical: str,
    cfg: GenericAdapterConfig,
    *,
    line_number: int,
    default: Any = _MISSING,
) -> tuple[Any, str | None]:
    if canonical in cfg.field_map:
        path = cfg.field_map[canonical]
        found = _lookup_path(raw, path)
        if found is _MISSING:
            raise RolloutValidationError(
                f"Explicit mapping for '{canonical}' points to missing field path '{path}'.",
                line_number=line_number,
            )
        return found, path
    if canonical in raw:
        return raw[canonical], canonical
    if canonical in cfg.defaults:
        return cfg.defaults[canonical], f"defaults.{canonical}"
    return default, None


def _finite_number(value: Any, name: str, *, line_number: int) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RolloutValidationError(
            f"Field '{name}' must be a finite number, got {type(value).__name__}.",
            line_number=line_number,
        )
    number = float(value)
    if not math.isfinite(number):
        raise RolloutValidationError(
            f"Field '{name}' must be finite (not NaN/Inf), got {value!r}.",
            line_number=line_number,
        )
    return number


def _convert_one(
    raw: Mapping[str, Any],
    cfg: GenericAdapterConfig,
    *,
    line_number: int,
    report: ConversionReport,
    reward_tol: float,
    strict_total_reward: bool,
    auto_counters: dict[tuple[int, str], int],
) -> RolloutRecord:
    if not isinstance(raw, Mapping):
        raise RolloutValidationError(
            f"Expected a JSON object record, got {type(raw).__name__}.",
            line_number=line_number,
        )
    source_fields: dict[str, str] = {}
    step, path = _resolve_required(raw, "step", cfg, line_number=line_number)
    source_fields["step"] = path
    prompt_id, path = _resolve_required(raw, "prompt_id", cfg, line_number=line_number)
    source_fields["prompt_id"] = path
    prompt, path = _resolve_required(raw, "prompt", cfg, line_number=line_number)
    source_fields["prompt"] = path
    completion, path = _resolve_required(raw, "completion", cfg, line_number=line_number)
    source_fields["completion"] = path

    group_value, group_path = _resolve_optional(
        raw, "group_id", cfg, line_number=line_number, default=_MISSING
    )
    if group_value is _MISSING:
        group_value = prompt_id
        source_fields["group_id"] = "@inferred:prompt_id"
        report.warn(
            "GROUP_ID_INFERRED",
            "group_id is absent; a per-prompt group was inferred, so GRPO group metrics are "
            "not reliable. Map an explicit group_id.",
            line_number=line_number,
            field_path="group_id",
        )
    else:
        assert group_path is not None
        source_fields["group_id"] = group_path

    completion_id, completion_path = _resolve_optional(
        raw, "completion_id", cfg, line_number=line_number, default=_MISSING
    )
    if completion_id is _MISSING:
        if isinstance(step, int) and not isinstance(step, bool) and isinstance(group_value, str):
            key = (step, group_value)
            seq = auto_counters.get(key, 0)
            auto_counters[key] = seq + 1
            completion_id = f"{group_value}_c{seq}"
            source_fields["completion_id"] = "@derived:group_candidate_counter"
        else:
            completion_id = _MISSING
    else:
        assert completion_path is not None
        source_fields["completion_id"] = completion_path

    completion_tokens, tokens_path = _resolve_optional(
        raw, "completion_tokens", cfg, line_number=line_number, default=_MISSING
    )
    if completion_tokens is _MISSING and cfg.estimate_tokens and isinstance(completion, str):
        completion_tokens = len(completion.split())
        source_fields["completion_tokens"] = "@estimated:whitespace"
    elif tokens_path is not None:
        source_fields["completion_tokens"] = tokens_path

    task_value, task_path = _resolve_optional(
        raw, "task_reward", cfg, line_number=line_number, default=_MISSING
    )
    total_value, total_path = _resolve_optional(
        raw, "total_reward", cfg, line_number=line_number, default=_MISSING
    )
    aux_raw, aux_path = _resolve_optional(
        raw, "aux_rewards", cfg, line_number=line_number, default=_MISSING
    )
    aux_rewards: dict[str, float] = {}
    if aux_raw is not _MISSING and aux_raw is not None:
        if not isinstance(aux_raw, Mapping):
            raise RolloutValidationError(
                f"Field '{aux_path}' must be a mapping, got {type(aux_raw).__name__}.",
                line_number=line_number,
            )
        for name, value in aux_raw.items():
            aux_rewards[str(name)] = _finite_number(
                value, f"{aux_path}.{name}", line_number=line_number
            )
        if aux_path is not None:
            source_fields["aux_rewards"] = aux_path
    for aux_name, path in cfg.aux_reward_fields.items():
        found = _lookup_path(raw, path)
        if found is _MISSING:
            raise RolloutValidationError(
                f"Explicit mapping for auxiliary reward '{aux_name}' points to missing field "
                f"path '{path}'.",
                line_number=line_number,
            )
        aux_rewards[str(aux_name)] = _finite_number(
            found, f"aux_reward_fields.{aux_name}={path}", line_number=line_number
        )
        source_fields[f"aux_rewards.{aux_name}"] = path

    task_reward: float | None
    task_key_source: str
    if cfg.reward_mode == "total_only":
        if aux_rewards:
            raise RolloutValidationError(
                "reward_mode='total_only' forbids auxiliary component decompositions.",
                line_number=line_number,
            )
        task_reward = None
        task_key_source = "total_only"
        if total_value is _MISSING or total_value is None:
            raise RolloutValidationError(
                "reward_mode='total_only' requires total_reward.",
                line_number=line_number,
            )
    elif task_value is not _MISSING and task_value is not None:
        task_reward = _finite_number(task_value, str(task_path), line_number=line_number)
        task_key_source = "explicit"
        assert task_path is not None
        source_fields["task_reward"] = task_path
    elif cfg.reward_mode == "task":
        raise RolloutValidationError(
            f"reward_mode='task' requires task_reward; got null/missing at line {line_number}.",
            line_number=line_number,
        )
    elif total_value is not _MISSING and total_value is not None and not aux_rewards:
        task_reward = None
        task_key_source = "total_only"
        report.warn(
            "TOTAL_ONLY_REWARD",
            "No task_reward was mapped; the total reward is retained as total-only evidence "
            "and is never interpreted as correctness.",
            line_number=line_number,
            field_path=str(total_path),
        )
    else:
        raise RolloutValidationError(
            "No task_reward was mapped and total-only evidence is not available. Map the "
            "primary reward with field_map.task_reward, or map total_reward (and set "
            "reward_mode: total_only) if only a combined score exists.",
            line_number=line_number,
        )

    if cfg.aux_reward_weights:
        unknown_weights = sorted(set(cfg.aux_reward_weights) - set(aux_rewards))
        if unknown_weights:
            raise RolloutValidationError(
                "aux_reward_weights references missing component(s): "
                + ", ".join(unknown_weights),
                line_number=line_number,
            )
    weights = (
        {
            str(name): _finite_number(value, f"aux_reward_weights.{name}", line_number=line_number)
            for name, value in cfg.aux_reward_weights.items()
        }
        if cfg.aux_reward_weights
        else None
    )
    if total_value is _MISSING or total_value is None:
        if task_reward is None:
            raise RolloutValidationError(
                "total_reward is required when task_reward is unavailable.",
                line_number=line_number,
            )
        weighted_aux = sum(
            value * (weights or {}).get(name, 1.0) for name, value in aux_rewards.items()
        )
        total_reward = task_reward + weighted_aux
        total_path = "@derived:task+weighted_aux"
    else:
        total_reward = _finite_number(total_value, str(total_path), line_number=line_number)
    source_fields["total_reward"] = str(total_path)
    source_fields["aux_rewards"] = str(aux_path or "@derived:aux_reward_fields")

    action_type, action_path = _resolve_optional(
        raw, "action_type", cfg, line_number=line_number, default="unknown"
    )
    error_tag, error_path = _resolve_optional(
        raw, "error_tag", cfg, line_number=line_number, default="none"
    )
    if action_path is not None:
        source_fields["action_type"] = action_path
    if error_path is not None:
        source_fields["error_tag"] = error_path
    eval_success, eval_path = _resolve_optional(
        raw, "eval_success", cfg, line_number=line_number, default=None
    )
    if eval_path is not None and eval_success is not None:
        source_fields["eval_success"] = eval_path
    logprob_mean, path = _resolve_optional(
        raw, "logprob_mean", cfg, line_number=line_number, default=None
    )
    if path is not None and logprob_mean is not None:
        source_fields["logprob_mean"] = path
    entropy_mean, path = _resolve_optional(
        raw, "entropy_mean", cfg, line_number=line_number, default=None
    )
    if path is not None and entropy_mean is not None:
        source_fields["entropy_mean"] = path
    kl_mean, path = _resolve_optional(
        raw, "kl_mean", cfg, line_number=line_number, default=None
    )
    if path is not None and kl_mean is not None:
        source_fields["kl_mean"] = path
    clip_frac, path = _resolve_optional(
        raw, "clip_frac", cfg, line_number=line_number, default=None
    )
    if path is not None and clip_frac is not None:
        source_fields["clip_frac"] = path
    logged_advantage, path = _resolve_optional(
        raw, "logged_advantage", cfg, line_number=line_number, default=None
    )
    if path is not None and logged_advantage is not None:
        source_fields["logged_advantage"] = path
    metadata, metadata_path = _resolve_optional(
        raw, "metadata", cfg, line_number=line_number, default={}
    )
    if metadata_path is not None:
        source_fields["metadata"] = metadata_path

    group_size_value, size_path = _resolve_optional(
        raw, "group_size", cfg, line_number=line_number, default=None
    )
    if size_path is not None and group_size_value is not None:
        source_fields["group_size"] = size_path
    truncated, trunc_path = _resolve_optional(
        raw, "truncated", cfg, line_number=line_number, default=False
    )
    if trunc_path is not None:
        source_fields["truncated"] = trunc_path
    if not isinstance(truncated, bool):
        raise RolloutValidationError(
            f"Field '{trunc_path}' must be a bool, got {type(truncated).__name__}.",
            line_number=line_number,
        )
    if truncated:
        report.warn(
            "TRUNCATED_RECORD",
            "The source marks this completion as truncated. Group diagnostics will be "
            "reported as unavailable.",
            line_number=line_number,
            field_path=trunc_path,
        )

    payload: dict[str, Any] = {}
    candidates = {
        "step": step,
        "prompt_id": prompt_id,
        "group_id": group_value,
        "completion_id": completion_id,
        "prompt": prompt,
        "completion": completion,
        "completion_tokens": completion_tokens,
        "task_reward": task_reward,
        "aux_rewards": aux_rewards,
        "total_reward": total_reward,
        "action_type": action_type,
        "error_tag": error_tag,
        "eval_success": eval_success,
        "logprob_mean": logprob_mean,
        "entropy_mean": entropy_mean,
        "kl_mean": kl_mean,
        "clip_frac": clip_frac,
        "logged_advantage": logged_advantage,
        "aux_weights": weights,
        "group_size": group_size_value,
        "source_line": line_number,
        "source_fields": source_fields,
        "truncated": truncated,
        "metadata": {} if metadata is None else metadata,
    }
    for key, value in candidates.items():
        if value is not _MISSING:
            payload[key] = value
    if "metadata" in payload and isinstance(payload["metadata"], Mapping):
        merged = dict(payload["metadata"])
        merged.setdefault("adapter", "generic")
        payload["metadata"] = merged

    report.task_reward_key = str(task_path) if task_reward is not None else None
    report.task_reward_key_source = task_key_source
    return RolloutRecord.from_dict(
        payload,
        line_number=line_number,
        reward_tol=reward_tol,
        strict_total_reward=strict_total_reward,
    )


def convert_generic_records_with_report(
    raw_records: Iterable[Mapping[str, Any]],
    mapping: str | Path | Mapping[str, Any] | GenericAdapterConfig | None = None,
    *,
    reward_tol: float = DEFAULT_REWARD_TOL,
    strict_total_reward: bool = True,
    skip_invalid: bool = False,
) -> ConversionResult:
    """Convert arbitrary records and return mapping/quality diagnostics."""
    cfg = load_mapping(mapping)
    report = ConversionReport(adapter="generic")
    records: list[RolloutRecord] = []
    seen: dict[tuple[int, str, str], int] = {}
    auto_counters: dict[tuple[int, str], int] = {}
    for line_number, raw in enumerate(raw_records, start=1):
        report.source_records += 1
        try:
            record = _convert_one(
                raw,
                cfg,
                line_number=line_number,
                report=report,
                reward_tol=reward_tol,
                strict_total_reward=strict_total_reward,
                auto_counters=auto_counters,
            )
            key = record.primary_key
            if key in seen:
                raise RolloutValidationError(
                    f"Duplicate primary key (step={key[0]}, group_id={key[1]!r}, "
                    f"completion_id={key[2]!r}); first seen on line {seen[key]}.",
                    line_number=line_number,
                )
        except RolloutValidationError as exc:
            if not skip_invalid:
                if exc.line_number is not None:
                    raise
                raise RolloutValidationError(exc.raw_message, line_number=line_number) from exc
            report.skipped_records += 1
            report.warn(
                "SKIPPED_RECORD",
                f"Skipped invalid source record: {exc.raw_message}",
                line_number=line_number,
            )
            continue
        seen[key] = line_number
        records.append(record)
        report.converted_records += 1
        for canonical, path in record.source_fields.items():
            report.field_paths.setdefault(canonical, path)
    return ConversionResult(records=records, report=report)


def convert_generic_records(
    raw_records: Iterable[Mapping[str, Any]],
    mapping: str | Path | Mapping[str, Any] | GenericAdapterConfig | None = None,
    *,
    reward_tol: float = DEFAULT_REWARD_TOL,
    strict_total_reward: bool = True,
) -> list[RolloutRecord]:
    """Convert arbitrary rollout dicts into validated RolloutRecords."""
    return convert_generic_records_with_report(
        raw_records,
        mapping=mapping,
        reward_tol=reward_tol,
        strict_total_reward=strict_total_reward,
    ).records


def convert_generic_jsonl_with_report(
    input_path: str | Path,
    output_path: str | Path | None = None,
    mapping: str | Path | Mapping[str, Any] | GenericAdapterConfig | None = None,
    *,
    reward_tol: float = DEFAULT_REWARD_TOL,
    strict_total_reward: bool = True,
    skip_invalid: bool = False,
) -> ConversionResult:
    """Read arbitrary mapped JSONL, validate, optionally write canonical records, and report."""
    source = Path(input_path)
    cfg = load_mapping(mapping)
    report = ConversionReport(adapter="generic")
    records: list[RolloutRecord] = []
    seen: dict[tuple[int, str, str], int] = {}
    auto_counters: dict[tuple[int, str], int] = {}
    with source.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            report.source_records += 1
            try:
                obj = json.loads(stripped)
                if not isinstance(obj, Mapping):
                    raise RolloutValidationError(
                        f"Expected a JSON object per line, got {type(obj).__name__}."
                    )
                record = _convert_one(
                    obj,
                    cfg,
                    line_number=line_number,
                    report=report,
                    reward_tol=reward_tol,
                    strict_total_reward=strict_total_reward,
                    auto_counters=auto_counters,
                )
                key = record.primary_key
                if key in seen:
                    raise RolloutValidationError(
                        f"Duplicate primary key (step={key[0]}, group_id={key[1]!r}, "
                        f"completion_id={key[2]!r}); first seen on line {seen[key]}."
                    )
            except json.JSONDecodeError as exc:
                if not skip_invalid:
                    raise RolloutValidationError(
                        f"Invalid JSON ({exc.msg}).", line_number=line_number
                    ) from exc
                report.skipped_records += 1
                report.warn(
                    "SKIPPED_RECORD",
                    f"Skipped invalid JSON: {exc.msg}",
                    line_number=line_number,
                )
                continue
            except RolloutValidationError as exc:
                if not skip_invalid:
                    if exc.line_number is not None:
                        raise
                    raise RolloutValidationError(exc.raw_message, line_number=line_number) from exc
                report.skipped_records += 1
                report.warn(
                    "SKIPPED_RECORD",
                    f"Skipped invalid source record: {exc.raw_message}",
                    line_number=line_number,
                )
                continue
            seen[key] = line_number
            records.append(record)
            report.converted_records += 1
            for canonical, path in record.source_fields.items():
                report.field_paths.setdefault(canonical, path)
    if output_path is not None:
        dump_rollouts(records, output_path)
    return ConversionResult(records=records, report=report)


def convert_generic_jsonl(
    input_path: str | Path,
    output_path: str | Path,
    mapping: str | Path | Mapping[str, Any] | GenericAdapterConfig | None = None,
    *,
    reward_tol: float = DEFAULT_REWARD_TOL,
    strict_total_reward: bool = True,
    skip_invalid: bool = False,
) -> list[RolloutRecord]:
    """Read an arbitrary JSONL log, map fields, validate, and write standardized rollouts.jsonl."""
    return convert_generic_jsonl_with_report(
        input_path,
        output_path,
        mapping=mapping,
        reward_tol=reward_tol,
        strict_total_reward=strict_total_reward,
        skip_invalid=skip_invalid,
    ).records
