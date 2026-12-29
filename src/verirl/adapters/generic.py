"""Generic field-mapping adapter to convert arbitrary JSONL logs into VeriRL RolloutRecords."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from verirl.schema import DEFAULT_REWARD_TOL, RolloutRecord, RolloutValidationError, dump_rollouts

_MISSING = object()


@dataclass(frozen=True, slots=True)
class GenericAdapterConfig:
    """Field-mapping configuration for converting custom rollout records."""

    field_map: dict[str, str] = field(default_factory=dict)
    aux_reward_fields: dict[str, str] = field(default_factory=dict)
    defaults: dict[str, Any] = field(default_factory=dict)
    estimate_tokens: bool = False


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

    if any(k in raw for k in ("field_map", "aux_reward_fields", "defaults", "estimate_tokens")):
        field_map = dict(raw.get("field_map") or {})
        aux_reward_fields = dict(raw.get("aux_reward_fields") or {})
        defaults = dict(raw.get("defaults") or {})
        estimate_tokens = bool(raw.get("estimate_tokens", False))
        return GenericAdapterConfig(
            field_map=field_map,
            aux_reward_fields=aux_reward_fields,
            defaults=defaults,
            estimate_tokens=estimate_tokens,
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


def convert_generic_records(
    raw_records: Iterable[Mapping[str, Any]],
    mapping: str | Path | Mapping[str, Any] | GenericAdapterConfig | None = None,
    *,
    reward_tol: float = DEFAULT_REWARD_TOL,
    strict_total_reward: bool = True,
) -> list[RolloutRecord]:
    """Convert an iterable of arbitrary rollout dicts into validated RolloutRecords."""
    cfg = load_mapping(mapping)
    records: list[RolloutRecord] = []
    auto_counters: dict[tuple[int, str], int] = {}

    for line_number, raw in enumerate(raw_records, start=1):
        if not isinstance(raw, Mapping):
            raise RolloutValidationError(
                f"Expected a JSON object record, got {type(raw).__name__}.",
                line_number=line_number,
            )

        step = _resolve_field(raw, "step", cfg)
        prompt_id = _resolve_field(raw, "prompt_id", cfg)
        group_id = _resolve_field(raw, "group_id", cfg, fallback=prompt_id)
        completion_id = _resolve_field(raw, "completion_id", cfg)
        prompt = _resolve_field(raw, "prompt", cfg)
        completion = _resolve_field(raw, "completion", cfg)
        completion_tokens = _resolve_field(raw, "completion_tokens", cfg)
        task_reward = _resolve_field(raw, "task_reward", cfg)
        aux_rewards_raw = _resolve_field(raw, "aux_rewards", cfg, fallback={})
        total_reward = _resolve_field(raw, "total_reward", cfg)
        action_type = _resolve_field(raw, "action_type", cfg, fallback="unknown")
        error_tag = _resolve_field(raw, "error_tag", cfg, fallback="none")
        eval_success = _resolve_field(raw, "eval_success", cfg, fallback=None)
        logprob_mean = _resolve_field(raw, "logprob_mean", cfg, fallback=None)
        entropy_mean = _resolve_field(raw, "entropy_mean", cfg, fallback=None)
        kl_mean = _resolve_field(raw, "kl_mean", cfg, fallback=None)
        metadata = _resolve_field(raw, "metadata", cfg, fallback={})

        if completion_id is _MISSING and isinstance(step, int) and isinstance(group_id, str):
            key = (step, group_id)
            idx = auto_counters.get(key, 0)
            auto_counters[key] = idx + 1
            completion_id = f"{group_id}_c{idx}"

        if completion_tokens is _MISSING and cfg.estimate_tokens and isinstance(completion, str):
            completion_tokens = len(completion.split())

        if aux_rewards_raw is _MISSING:
            aux_rewards: Any = {}
        elif isinstance(aux_rewards_raw, Mapping):
            aux_rewards = dict(aux_rewards_raw)
        else:
            aux_rewards = aux_rewards_raw

        if isinstance(aux_rewards, dict) and cfg.aux_reward_fields:
            for aux_name, path in cfg.aux_reward_fields.items():
                val = _lookup_path(raw, path)
                if val is not _MISSING:
                    aux_rewards[aux_name] = val

        if (
            total_reward is _MISSING
            and not isinstance(task_reward, bool)
            and isinstance(task_reward, (int, float))
            and isinstance(aux_rewards, dict)
            and all(
                not isinstance(v, bool) and isinstance(v, (int, float))
                for v in aux_rewards.values()
            )
        ):
            total_reward = float(task_reward) + float(sum(aux_rewards.values()))

        payload: dict[str, Any] = {}
        candidates = {
            "step": step,
            "prompt_id": prompt_id,
            "group_id": group_id,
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
            "metadata": {} if metadata is None else metadata,
        }
        for k, v in candidates.items():
            if v is not _MISSING:
                payload[k] = v

        records.append(
            RolloutRecord.from_dict(
                payload,
                line_number=line_number,
                reward_tol=reward_tol,
                strict_total_reward=strict_total_reward,
            )
        )

    return records


def convert_generic_jsonl(
    input_path: str | Path,
    output_path: str | Path,
    mapping: str | Path | Mapping[str, Any] | GenericAdapterConfig | None = None,
    *,
    reward_tol: float = DEFAULT_REWARD_TOL,
    strict_total_reward: bool = True,
) -> list[RolloutRecord]:
    """Read an arbitrary JSONL log, map fields, validate, and write standardized rollouts.jsonl."""
    source = Path(input_path)
    raw_records: list[Mapping[str, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise RolloutValidationError(
                    f"Invalid JSON ({exc.msg}).",
                    line_number=line_number,
                ) from exc
            if not isinstance(obj, Mapping):
                raise RolloutValidationError(
                    f"Expected a JSON object per line, got {type(obj).__name__}.",
                    line_number=line_number,
                )
            raw_records.append(obj)

    records = convert_generic_records(
        raw_records,
        mapping=mapping,
        reward_tol=reward_tol,
        strict_total_reward=strict_total_reward,
    )
    dump_rollouts(records, output_path)
    return records
