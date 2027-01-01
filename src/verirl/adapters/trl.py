"""Lightweight TRL GRPOTrainer rollout adapter (no hard dependency on trl)."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from verirl.adapters.report import ConversionReport, ConversionResult
from verirl.numerics import strict_json_loads
from verirl.schema import RolloutRecord, RolloutValidationError, dump_rollouts, load_rollouts

# Names that are unambiguous enough for backward-compatible automatic detection.
# A new project-specific component such as ``answer_score`` must be mapped explicitly.
_AUTO_TASK_KEYS: tuple[str, ...] = ("task", "task_reward", "correctness", "accuracy")
_TRUNCATION_REASONS = frozenset({"length", "max_tokens", "max_length"})


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RolloutValidationError(f"Field '{name}' must be an int, got {type(value).__name__}.")
    return value


def _as_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RolloutValidationError(
            f"Field '{name}' must be a finite number, got {type(value).__name__}."
        )
    result = float(value)
    if not math.isfinite(result):
        raise RolloutValidationError(f"Field '{name}' must be finite (not NaN/Inf), got {value!r}.")
    return result


def _as_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise RolloutValidationError(
            f"Field '{name}' must be a bool, got {type(value).__name__}."
        )
    return value


def _is_non_str_seq(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _normalize_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if _is_non_str_seq(value) and all(isinstance(item, Mapping) for item in value):
        return json.dumps(list(value), ensure_ascii=False, sort_keys=True)
    return str(value)


def _extract_step(raw: Mapping[str, Any]) -> tuple[int, str]:
    for key in ("step", "global_step"):
        if key in raw and raw[key] is not None:
            return _as_int(raw[key], key), key
    return 0, "step(missing->0)"


def _resolve_task_key(
    reward_keys: Sequence[str],
    requested: str | None,
    *,
    adapter: str = "trl",
) -> tuple[str, str]:
    """Return (key, origin), rejecting explicit misses and unmapped component sets."""
    if requested is not None:
        if requested not in reward_keys:
            available = ", ".join(repr(key) for key in reward_keys) or "(none)"
            example_key = reward_keys[0] if reward_keys else "YOUR_REWARD_KEY"
            raise RolloutValidationError(
                f"Explicit task reward key {requested!r} was not found in rewards. "
                f"Available reward keys: {available}. "
                f"Choose one with --task-reward-key {example_key} (or task_reward_key=...)."
            )
        return requested, "explicit"
    for candidate in _AUTO_TASK_KEYS:
        if candidate in reward_keys:
            return candidate, "auto"
    available = ", ".join(repr(key) for key in reward_keys) or "(none)"
    raise RolloutValidationError(
        f"No unambiguous task reward key was found for adapter '{adapter}'. "
        f"Available reward keys: {available}. "
        "Pass an explicit mapping, e.g. --task-reward-key YOUR_REWARD_KEY, or mark the "
        "input as total-only if no component decomposition is available."
    )


def _pick_list_item(
    raw: Mapping[str, Any],
    key: str,
    idx: int,
    default: Any = None,
    *,
    allow_scalar: bool = True,
) -> Any:
    val = raw.get(key)
    if val is None:
        return default
    if _is_non_str_seq(val):
        return val[idx] if idx < len(val) else default
    if allow_scalar:
        return val
    return default


def _estimate_completion_tokens(
    raw: Mapping[str, Any],
    idx: int | None,
    completion: str,
) -> tuple[int, str]:
    if idx is None:
        if raw.get("completion_tokens") is not None:
            return _as_int(raw["completion_tokens"], "completion_tokens"), "completion_tokens"
        token_ids = raw.get("completion_token_ids")
        if _is_non_str_seq(token_ids):
            return len(token_ids), "completion_token_ids"
        return len(completion.split()), "@estimated:whitespace"

    tokens_list = raw.get("completion_tokens")
    if _is_non_str_seq(tokens_list):
        if idx < len(tokens_list) and tokens_list[idx] is not None:
            return (
                _as_int(tokens_list[idx], f"completion_tokens[{idx}]"),
                "completion_tokens[]",
            )
    elif tokens_list is not None:
        return _as_int(tokens_list, "completion_tokens"), "completion_tokens"

    token_ids_list = raw.get("completion_token_ids")
    if _is_non_str_seq(token_ids_list) and idx < len(token_ids_list):
        ids = token_ids_list[idx]
        if _is_non_str_seq(ids):
            return len(ids), "completion_token_ids[]"
    return len(completion.split()), "@estimated:whitespace"


def _optional_group_size(
    raw: Mapping[str, Any],
    idx: int | None,
    *,
    line_number: int | None,
) -> tuple[int | None, str | None]:
    for key in ("group_size", "expected_group_size"):
        if raw.get(key) is None:
            continue
        value = _pick_list_item(raw, key, idx if idx is not None else 0)
        if value is None:
            continue
        size = _as_int(value, key if idx is None else f"{key}[{idx}]")
        if size <= 0:
            raise RolloutValidationError(
                f"Field '{key}' must be a positive int, got {size}.",
                line_number=line_number,
            )
        path = key if idx is None or not _is_non_str_seq(raw.get(key)) else f"{key}[]"
        return size, path
    return None, None


def _detect_truncated(
    raw: Mapping[str, Any],
    idx: int | None,
    *,
    line_number: int | None,
) -> tuple[bool, str | None]:
    for key in ("truncated", "is_truncated", "completion_truncated"):
        if raw.get(key) is None:
            continue
        value = _pick_list_item(raw, key, idx if idx is not None else 0)
        if value is not None:
            if _as_bool(value, key if idx is None else f"{key}[{idx}]"):
                return True, key
    for key in ("finish_reason", "finish_reasons", "stop_reason", "stop_reasons"):
        if raw.get(key) is None:
            continue
        value = _pick_list_item(raw, key, idx if idx is not None else 0)
        if value is not None and str(value).strip().lower() in _TRUNCATION_REASONS:
            return True, key
    return False, None


def _reward_weights(
    raw: Mapping[str, Any],
    reward_keys: Sequence[str],
    task_key: str | None,
    *,
    line_number: int | None,
) -> tuple[dict[str, float] | None, str | None]:
    source_key: str | None = None
    for candidate in ("aux_weights", "reward_weights"):
        if raw.get(candidate) is not None:
            source_key = candidate
            break
    if source_key is None:
        return None, None
    raw_weights = raw[source_key]
    if not isinstance(raw_weights, Mapping):
        raise RolloutValidationError(
            f"Field '{source_key}' must be a mapping, got {type(raw_weights).__name__}.",
            line_number=line_number,
        )
    allowed = set(reward_keys)
    unknown = sorted(str(key) for key in raw_weights if str(key) not in allowed)
    if unknown:
        raise RolloutValidationError(
            f"Field '{source_key}' references unknown reward component(s): {', '.join(unknown)}. "
            f"Available reward keys: {', '.join(reward_keys) or '(none)'}.",
            line_number=line_number,
        )
    weights: dict[str, float] = {}
    for key, value in raw_weights.items():
        weight = _as_float(value, f"{source_key}.{key}")
        if task_key is not None and str(key) == task_key:
            if not math.isclose(weight, 1.0, rel_tol=0.0, abs_tol=1e-12):
                raise RolloutValidationError(
                    f"Primary reward '{task_key}' has weight {weight}; training task thresholds "
                    "would change semantics. Pre-scale the primary reward or map a separate "
                    "unweighted correctness field.",
                    line_number=line_number,
                )
            continue
        weights[str(key)] = weight
    return (weights or None), source_key


def _split_single_rewards(
    raw: Mapping[str, Any],
    task_reward_key: str | None,
    *,
    line_number: int | None,
    report: ConversionReport | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "task_reward": None,
        "aux_rewards": {},
        "aux_weights": None,
        "total_reward": None,
        "task_key": None,
        "task_key_source": "none",
        "fields": {},
    }
    if "task_reward" in raw:
        aux_raw = raw.get("aux_rewards")
        if aux_raw is None:
            aux_rewards: dict[str, float] = {}
        elif isinstance(aux_raw, Mapping):
            aux_rewards = {
                str(k): _as_float(v, f"aux_rewards.{k}") for k, v in aux_raw.items()
            }
        else:
            raise RolloutValidationError(
                f"Field 'aux_rewards' must be a mapping, got {type(aux_raw).__name__}.",
                line_number=line_number,
            )
        task_value = raw["task_reward"]
        if task_value is None:
            if aux_rewards:
                raise RolloutValidationError(
                    "task_reward is null but aux_rewards is non-empty; the primary component "
                    "cannot be identified.",
                    line_number=line_number,
                )
        else:
            result["task_reward"] = _as_float(task_value, "task_reward")
        allowed = sorted(aux_rewards) + ([] if result["task_reward"] is None else ["task_reward"])
        weights, weight_source = _reward_weights(
            raw,
            allowed,
            "task_reward" if result["task_reward"] is not None else None,
            line_number=line_number,
        )
        result["aux_rewards"] = aux_rewards
        result["aux_weights"] = weights
        result["task_key"] = None if result["task_reward"] is None else "task_reward"
        result["task_key_source"] = (
            "direct" if result["task_reward"] is not None else "total_only"
        )
        result["total_reward"] = (
            _as_float(raw["total_reward"], "total_reward")
            if raw.get("total_reward") is not None
            else None
        )
        result["fields"]["task_reward"] = "task_reward"
        result["fields"]["aux_rewards"] = "aux_rewards"
        if weight_source is not None:
            result["fields"]["aux_weights"] = weight_source
        if raw.get("total_reward") is not None:
            result["fields"]["total_reward"] = "total_reward"
        elif result["task_reward"] is not None:
            result["fields"]["total_reward"] = "@derived:task+weighted_aux"
        if result["task_reward"] is None and raw.get("total_reward") is not None:
            result["total_reward"] = _as_float(raw["total_reward"], "total_reward")
            result["fields"]["total_reward"] = "total_reward"
        return result

    rewards_obj = raw.get("rewards")
    if isinstance(rewards_obj, Mapping):
        keys = [str(key) for key in rewards_obj.keys()]
        task_key, origin = _resolve_task_key(keys, task_reward_key)
        if origin == "auto" and report is not None:
            report.warn(
                "TASK_REWARD_KEY_AUTO_DETECTED",
                f"Automatically selected reward component '{task_key}'. "
                f"Pass --task-reward-key {task_key} to make this mapping explicit.",
                line_number=line_number,
                field_path=f"rewards.{task_key}",
            )
        task_reward = _as_float(rewards_obj[task_key], f"rewards.{task_key}")
        aux_rewards = {
            str(k): _as_float(v, f"rewards.{k}")
            for k, v in rewards_obj.items()
            if str(k) != task_key
        }
        weights, weight_source = _reward_weights(
            raw, keys, task_key, line_number=line_number
        )
        result.update(
            task_reward=task_reward,
            aux_rewards=aux_rewards,
            aux_weights=weights,
            task_key=task_key,
            task_key_source=origin,
            fields={
                "task_reward": f"rewards.{task_key}",
                "aux_rewards": "@derived:remaining_rewards",
                **({"aux_weights": weight_source} if weight_source is not None else {}),
            },
        )
        for key in aux_rewards:
            result["fields"][f"aux_rewards.{key}"] = f"rewards.{key}"
        if raw.get("total_reward") is not None:
            result["total_reward"] = _as_float(raw["total_reward"], "total_reward")
            result["fields"]["total_reward"] = "total_reward"
        else:
            result["fields"]["total_reward"] = "@derived:task+weighted_aux"
        return result

    if "rewards" in raw and raw["rewards"] is not None:
        raise RolloutValidationError(
            "Flat TRL record field 'rewards' must be a mapping of reward components. "
            "Use scalar 'reward' or 'total_reward' for total-only evidence.",
            line_number=line_number,
        )

    if raw.get("reward") is not None:
        result["total_reward"] = _as_float(raw["reward"], "reward")
        result["task_key_source"] = "total_only"
        result["fields"]["total_reward"] = "reward"
        return result
    if raw.get("total_reward") is not None:
        if raw.get("aux_rewards"):
            raise RolloutValidationError(
                "total_reward is present without task_reward but aux_rewards is non-empty; "
                "the primary component cannot be identified.",
                line_number=line_number,
            )
        result["total_reward"] = _as_float(raw["total_reward"], "total_reward")
        result["task_key_source"] = "total_only"
        result["fields"]["total_reward"] = "total_reward"
        return result
    raise RolloutValidationError(
        "TRL record must contain a task reward (task_reward or a rewards mapping with a "
        "mappable key), or explicit total-only evidence (reward / total_reward).",
        line_number=line_number,
    )


def _append_source_fields(
    metadata: Mapping[str, Any] | None,
    source_fields: dict[str, str],
    adapter: str,
) -> dict[str, Any]:
    result = dict(metadata) if isinstance(metadata, Mapping) else {}
    result.setdefault("adapter", adapter)
    return result


def _warn_total_only(
    report: ConversionReport,
    result: Mapping[str, Any],
    line_number: int | None,
) -> None:
    if result["task_key_source"] == "total_only":
        report.warn(
            "TOTAL_ONLY_REWARD",
            "Only a total reward was observed. Task correctness, all-wrong groups, and "
            "auxiliary-advantage contributions are unavailable; do not interpret the total "
            "as correctness.",
            line_number=line_number,
            field_path=result["fields"].get("total_reward"),
        )


def _convert_flat(
    raw: Mapping[str, Any],
    *,
    task_reward_key: str | None,
    report: ConversionReport,
    line_number: int | None,
    default_action_type: str,
    default_error_tag: str,
    prompt_counter: dict[int, int] | None,
    group_counter: dict[tuple[int, str], int] | None,
) -> list[RolloutRecord]:
    if "prompt" not in raw or "completion" not in raw:
        raise RolloutValidationError(
            "TRL record must contain either ('prompts', 'completions') or ('prompt', 'completion')."
        )
    step, step_path = _extract_step(raw)
    source_fields: dict[str, str] = {"step": step_path}
    prompt_text = _normalize_text(raw["prompt"])
    completion_text = _normalize_text(raw["completion"])
    source_fields.update(prompt="prompt", completion="completion")

    if raw.get("prompt_id") is not None:
        prompt_id = str(raw["prompt_id"])
        source_fields["prompt_id"] = "prompt_id"
    else:
        p_idx = prompt_counter.get(step, 0) if prompt_counter is not None else 0
        if prompt_counter is not None:
            prompt_counter[step] = p_idx + 1
        prompt_id = f"p_{step}_{p_idx}"
        source_fields["prompt_id"] = "@derived:step_prompt_counter"

    if raw.get("group_id") is not None:
        group_id = str(raw["group_id"])
        source_fields["group_id"] = "group_id"
    else:
        group_id = prompt_id
        source_fields["group_id"] = "@inferred:prompt_id"
        report.warn(
            "GROUP_ID_INFERRED",
            "group_id is absent; a per-prompt group was inferred, so GRPO group metrics are "
            "not reliable. Add an explicit group_id to each candidate.",
            line_number=line_number,
            field_path="group_id",
        )

    if raw.get("completion_id") is not None:
        completion_id = str(raw["completion_id"])
        source_fields["completion_id"] = "completion_id"
    else:
        g_key = (step, group_id)
        seq = group_counter.get(g_key, 0) if group_counter is not None else 0
        if group_counter is not None:
            group_counter[g_key] = seq + 1
        completion_id = f"{group_id}_c{seq}"
        source_fields["completion_id"] = "@derived:group_candidate_counter"

    reward_info = _split_single_rewards(
        raw, task_reward_key, line_number=line_number, report=report
    )
    report.task_reward_key = reward_info["task_key"]
    report.task_reward_key_source = reward_info["task_key_source"]
    source_fields.update(reward_info["fields"])
    _warn_total_only(report, reward_info, line_number)

    tokens, tokens_path = _estimate_completion_tokens(raw, None, completion_text)
    source_fields["completion_tokens"] = tokens_path
    group_size, size_path = _optional_group_size(raw, None, line_number=line_number)
    if size_path is not None:
        source_fields["group_size"] = size_path
    truncated, truncation_path = _detect_truncated(raw, None, line_number=line_number)
    if truncation_path is not None:
        source_fields["truncated"] = truncation_path
        if truncated:
            report.warn(
                "TRUNCATED_RECORD",
                "The source marks this completion as truncated. Group diagnostics will be "
                "reported as unavailable.",
                line_number=line_number,
                field_path=truncation_path,
            )

    task_reward = reward_info["task_reward"]
    aux_rewards = reward_info["aux_rewards"]
    total_reward = reward_info["total_reward"]
    if total_reward is None:
        weighted_aux = sum(
            value * (reward_info["aux_weights"] or {}).get(name, 1.0)
            for name, value in aux_rewards.items()
        )
        total_reward = (0.0 if task_reward is None else task_reward) + weighted_aux

    raw_action = raw.get("action_type")
    raw_error = raw.get("error_tag")
    action_type = default_action_type if raw_action is None else str(raw_action)
    error_tag = default_error_tag if raw_error is None else str(raw_error)
    if raw_action is not None:
        source_fields["action_type"] = "action_type"
    if raw_error is not None:
        source_fields["error_tag"] = "error_tag"
    if raw.get("eval_success") is not None:
        source_fields["eval_success"] = "eval_success"
    if raw.get("metadata") is not None:
        source_fields["metadata"] = "metadata"

    return [
        RolloutRecord(
            step=step,
            prompt_id=prompt_id,
            group_id=group_id,
            completion_id=completion_id,
            prompt=prompt_text,
            completion=completion_text,
            completion_tokens=tokens,
            task_reward=task_reward,
            aux_rewards=aux_rewards,
            total_reward=total_reward,
            action_type=action_type,
            error_tag=error_tag,
            eval_success=raw.get("eval_success"),
            logprob_mean=raw.get("logprob_mean"),
            entropy_mean=raw.get("entropy_mean"),
            kl_mean=raw.get("kl_mean"),
            clip_frac=raw.get("clip_frac"),
            aux_weights=reward_info["aux_weights"],
            group_size=group_size,
            source_line=line_number,
            source_fields=source_fields,
            truncated=truncated,
            metadata=_append_source_fields(raw.get("metadata"), source_fields, "trl"),
        )
    ]


def _convert_batched(
    raw: Mapping[str, Any],
    *,
    task_reward_key: str | None,
    num_generations: int | None,
    report: ConversionReport,
    line_number: int | None,
    default_action_type: str,
    default_error_tag: str,
    prompt_counter: dict[int, int] | None,
    group_counter: dict[tuple[int, str], int] | None,
) -> list[RolloutRecord]:
    step, step_path = _extract_step(raw)
    prompts_raw = raw["prompts"]
    completions_raw = raw["completions"]
    if not _is_non_str_seq(prompts_raw) or not _is_non_str_seq(completions_raw):
        raise RolloutValidationError(
            "Batched TRL fields 'prompts' and 'completions' must be non-string sequences."
        )
    prompts = list(prompts_raw)
    completions = list(completions_raw)
    if len(prompts) != len(completions):
        raise RolloutValidationError(
            f"Batched TRL record has mismatched prompts ({len(prompts)}) "
            f"and completions ({len(completions)})."
        )
    count = len(completions)
    if count == 0:
        return []
    if num_generations is not None:
        if isinstance(num_generations, bool) or not isinstance(num_generations, int):
            raise RolloutValidationError("Parameter 'num_generations' must be a positive int.")
        if num_generations <= 0:
            raise RolloutValidationError(
                f"Parameter 'num_generations' must be > 0, got {num_generations}."
            )
        if count % num_generations != 0:
            raise RolloutValidationError(
                f"Batched TRL record has {count} completions, which is not divisible by "
                f"num_generations={num_generations}; the final sampling group is incomplete. "
                "Recover the missing candidates or omit the declaration and mark groups "
                "unverified instead."
            )

    for opt_name in (
        "prompt_ids",
        "group_ids",
        "completion_ids",
        "action_types",
        "error_tags",
        "metadata",
        "eval_success",
        "logprob_means",
        "entropy_means",
        "kl_means",
        "clip_fracs",
    ):
        opt_val = raw.get(opt_name)
        if opt_val is None:
            continue
        if not _is_non_str_seq(opt_val):
            raise RolloutValidationError(
                f"Field '{opt_name}' must be a sequence, got {type(opt_val).__name__}."
            )
        if opt_name not in {"prompt_ids", "group_ids", "completion_ids"}:
            if len(opt_val) != count:
                raise RolloutValidationError(
                    f"Field '{opt_name}' length ({len(opt_val)}) does not match "
                    f"completions length ({count})."
                )
    for opt_name in ("prompt_ids", "group_ids", "completion_ids"):
        opt_val = raw.get(opt_name)
        if opt_val is not None and len(opt_val) != count:
            raise RolloutValidationError(
                f"Field '{opt_name}' length ({len(opt_val)}) does not match "
                f"completions length ({count})."
            )
    token_ids_batch = raw.get("completion_token_ids")
    if token_ids_batch is not None:
        if not _is_non_str_seq(token_ids_batch):
            raise RolloutValidationError(
                "Field 'completion_token_ids' must be a sequence of per-candidate token-id "
                "sequences."
            )
        if len(token_ids_batch) != count:
            raise RolloutValidationError(
                f"Field 'completion_token_ids' length ({len(token_ids_batch)}) does not match "
                f"completions length ({count})."
            )
    for opt_name in (
        "group_size",
        "expected_group_size",
        "truncated",
        "is_truncated",
        "completion_truncated",
        "finish_reason",
        "finish_reasons",
        "stop_reason",
        "stop_reasons",
    ):
        opt_val = raw.get(opt_name)
        if _is_non_str_seq(opt_val) and len(opt_val) != count:
            raise RolloutValidationError(
                f"Field '{opt_name}' length ({len(opt_val)}) does not match "
                f"completions length ({count})."
            )

    rewards_field = raw.get("rewards")
    reward_dict: dict[str, list[float]] = {}
    task_key: str | None = None
    task_key_source = "total_only"
    if isinstance(rewards_field, Mapping):
        for key, values in rewards_field.items():
            if not _is_non_str_seq(values):
                raise RolloutValidationError(
                    f"Reward entry '{key}' must be a sequence, got {type(values).__name__}."
                )
            reward_dict[str(key)] = [
                _as_float(item, f"rewards.{key}[{idx}]") for idx, item in enumerate(values)
            ]
        keys = list(reward_dict)
        task_key, task_key_source = _resolve_task_key(keys, task_reward_key)
        if task_key_source == "auto":
            report.warn(
                "TASK_REWARD_KEY_AUTO_DETECTED",
                f"Automatically selected reward component '{task_key}'. "
                f"Pass --task-reward-key {task_key} to make this mapping explicit.",
                line_number=line_number,
                field_path=f"rewards.{task_key}",
            )
        weights, _ = _reward_weights(raw, keys, task_key, line_number=line_number)
    elif _is_non_str_seq(rewards_field):
        reward_dict = {
            "__total__": [
                _as_float(item, f"rewards[{idx}]") for idx, item in enumerate(rewards_field)
            ]
        }
        weights = None
    else:
        raise RolloutValidationError(
            "Batched TRL record must provide 'rewards' as a dict of lists or a list of floats."
        )

    for reward_name, reward_values in reward_dict.items():
        if len(reward_values) != count:
            raise RolloutValidationError(
                f"Reward list '{reward_name}' length ({len(reward_values)}) does not match "
                f"completions length ({count})."
            )
    if weights is not None:
        for key, _weight in weights.items():
            if key not in reward_dict:
                raise RolloutValidationError(
                    f"Reward weight references missing component '{key}'."
                )

    total_raw = raw.get("total_reward")
    totals: list[float] | None = None
    if total_raw is not None:
        if _is_non_str_seq(total_raw):
            if len(total_raw) != count:
                raise RolloutValidationError(
                    f"Field 'total_reward' length ({len(total_raw)}) does not match "
                    f"completions length ({count})."
                )
            totals = [_as_float(item, f"total_reward[{idx}]") for idx, item in enumerate(total_raw)]
        else:
            value = _as_float(total_raw, "total_reward")
            totals = [value] * count

    prompt_ids_field = raw.get("prompt_ids")
    group_ids_field = raw.get("group_ids")
    completion_ids_field = raw.get("completion_ids")
    prompt_to_id: dict[str, str] = {}
    prompt_ids: list[str] = []
    prompt_texts: list[str] = []
    completion_texts: list[str] = []
    for idx in range(count):
        prompt_text = _normalize_text(prompts[idx])
        completion_text = _normalize_text(completions[idx])
        prompt_texts.append(prompt_text)
        completion_texts.append(completion_text)
        if prompt_ids_field is not None:
            prompt_ids.append(str(prompt_ids_field[idx]))
        else:
            if prompt_text not in prompt_to_id:
                next_pid = (
                    prompt_counter.get(step, 0) + len(prompt_to_id)
                    if prompt_counter is not None
                    else len(prompt_to_id)
                )
                prompt_to_id[prompt_text] = f"p{next_pid}"
            prompt_ids.append(prompt_to_id[prompt_text])

    step_prompt_start = prompt_counter.get(step, 0) if prompt_counter is not None else 0
    if group_ids_field is not None:
        group_ids = [str(group_id) for group_id in group_ids_field]
        group_id_path = "group_ids[]"
    elif num_generations is not None and num_generations > 0:
        base = step_prompt_start
        group_ids = [f"g{base + idx // num_generations}" for idx in range(count)]
        group_id_path = "@derived:batch_num_generations"
    else:
        group_ids = list(prompt_ids)
        group_id_path = "@inferred:prompt_ids"
        report.warn(
            "GROUP_ID_INFERRED",
            "group_ids and num_generations were not provided; groups were inferred from prompt "
            "IDs, so GRPO group metrics are not reliable.",
            line_number=line_number,
            field_path="group_ids",
        )

    by_group: dict[str, list[int]] = {}
    for idx, group_id in enumerate(group_ids):
        by_group.setdefault(group_id, []).append(idx)
    for group_id, positions in by_group.items():
        distinct_prompt_ids = {prompt_ids[idx] for idx in positions}
        distinct_prompts = {prompt_texts[idx] for idx in positions}
        if len(distinct_prompt_ids) != 1 or len(distinct_prompts) != 1:
            raise RolloutValidationError(
                f"Group '{group_id}' conflict: candidates reference multiple prompts or prompt "
                f"IDs ({sorted(distinct_prompt_ids)}). Assign a distinct group_id per prompt.",
                line_number=line_number,
            )
        if num_generations is not None and len(positions) != num_generations:
            raise RolloutValidationError(
                f"Group '{group_id}' has {len(positions)} candidates but "
                f"num_generations={num_generations}; incomplete or mixed sampling group.",
                line_number=line_number,
            )

    out: list[RolloutRecord] = []
    candidate_counter: dict[tuple[int, str], int] = (
        group_counter if group_counter is not None else {}
    )
    for idx in range(count):
        group_id = group_ids[idx]
        prompt_id = prompt_ids[idx]
        if completion_ids_field is not None:
            completion_id = str(completion_ids_field[idx])
            completion_id_path = "completion_ids[]"
        else:
            g_key = (step, group_id)
            seq = candidate_counter.get(g_key, 0)
            candidate_counter[g_key] = seq + 1
            completion_id = f"{group_id}_c{seq}"
            completion_id_path = "@derived:group_candidate_counter"

        raw_action = _pick_list_item(raw, "action_types", idx, default=default_action_type)
        raw_error = _pick_list_item(raw, "error_tags", idx, default=default_error_tag)
        action_type = default_action_type if raw_action is None else str(raw_action)
        error_tag = default_error_tag if raw_error is None else str(raw_error)

        meta_item = _pick_list_item(raw, "metadata", idx, default={})
        metadata = dict(meta_item) if isinstance(meta_item, Mapping) else {}

        if task_key is not None:
            task_reward: float | None = reward_dict[task_key][idx]
            aux_rewards = {
                key: values[idx] for key, values in reward_dict.items() if key != task_key
            }
            weighted_aux = sum(
                value * (weights or {}).get(name, 1.0)
                for name, value in aux_rewards.items()
            )
            computed_total = task_reward + weighted_aux
            task_fields = {
                "task_reward": f"rewards.{task_key}[]",
                "aux_rewards": "@derived:remaining_rewards[]",
            }
            for key in aux_rewards:
                task_fields[f"aux_rewards.{key}"] = f"rewards.{key}[]"
        else:
            task_reward = None
            aux_rewards = {}
            computed_total = reward_dict["__total__"][idx]
            task_fields = {"total_reward": "rewards[]"}
        total_reward = computed_total if totals is None else totals[idx]

        source_fields = {
            "step": step_path,
            "prompt_id": "prompt_ids[]" if prompt_ids_field is not None else "prompts[]",
            "group_id": group_id_path,
            "completion_id": completion_id_path,
            "prompt": "prompts[]",
            "completion": "completions[]",
            **task_fields,
        }
        if totals is not None:
            source_fields["total_reward"] = "total_reward[]"
        tokens, tokens_path = _estimate_completion_tokens(raw, idx, completion_texts[idx])
        source_fields["completion_tokens"] = tokens_path
        group_size, size_path = _optional_group_size(raw, idx, line_number=line_number)
        if group_size is None and num_generations is not None:
            group_size = num_generations
            size_path = "@derived:num_generations"
        if size_path is not None:
            source_fields["group_size"] = size_path
        if group_size is not None and len(by_group[group_id]) != group_size:
            raise RolloutValidationError(
                f"Group '{group_id}' has {len(by_group[group_id])} candidates but declared "
                f"group_size={group_size}.",
                line_number=line_number,
            )
        truncated, truncation_path = _detect_truncated(raw, idx, line_number=line_number)
        if truncation_path is not None:
            source_fields["truncated"] = truncation_path
            if truncated:
                report.warn(
                    "TRUNCATED_RECORD",
                    f"Candidate {completion_id} is marked truncated. Group diagnostics will be "
                    "reported as unavailable.",
                    line_number=line_number,
                    field_path=truncation_path,
                )
        if raw.get("eval_success") is not None:
            source_fields["eval_success"] = "eval_success[]"
        if raw.get("action_types") is not None:
            source_fields["action_type"] = "action_types[]"
        if raw.get("error_tags") is not None:
            source_fields["error_tag"] = "error_tags[]"
        if raw.get("metadata") is not None:
            source_fields["metadata"] = "metadata[]"

        out.append(
            RolloutRecord(
                step=step,
                prompt_id=prompt_id,
                group_id=group_id,
                completion_id=completion_id,
                prompt=prompt_texts[idx],
                completion=completion_texts[idx],
                completion_tokens=tokens,
                task_reward=task_reward,
                aux_rewards=aux_rewards,
                total_reward=total_reward,
                action_type=action_type,
                error_tag=error_tag,
                eval_success=_pick_list_item(raw, "eval_success", idx, default=None),
                logprob_mean=_pick_list_item(raw, "logprob_means", idx, default=None),
                entropy_mean=_pick_list_item(raw, "entropy_means", idx, default=None),
                kl_mean=_pick_list_item(raw, "kl_means", idx, default=None),
                clip_frac=_pick_list_item(raw, "clip_fracs", idx, default=None),
                aux_weights=weights,
                group_size=group_size,
                source_line=line_number,
                source_fields=source_fields,
                truncated=truncated,
                metadata=_append_source_fields(metadata, source_fields, "trl"),
            )
        )

    if task_key is None:
        report.warn(
            "TOTAL_ONLY_REWARD",
            "Only per-candidate total rewards were observed. Task correctness, all-wrong "
            "groups, and auxiliary-advantage contributions are unavailable.",
            line_number=line_number,
            field_path="rewards[]",
        )
    report.task_reward_key = task_key
    report.task_reward_key_source = task_key_source
    if prompt_counter is not None and prompt_to_id:
        prompt_counter[step] = step_prompt_start + len(prompt_to_id)
    elif prompt_counter is not None and num_generations is not None and num_generations > 0:
        prompt_counter[step] = step_prompt_start + (
            (count + num_generations - 1) // num_generations
        )
    return out


def _convert_trl_record_core(
    raw: Any,
    *,
    task_reward_key: str | None,
    num_generations: int | None,
    report: ConversionReport,
    line_number: int | None,
    default_action_type: str,
    default_error_tag: str,
    prompt_counter: dict[int, int] | None,
    group_counter: dict[tuple[int, str], int] | None,
) -> list[RolloutRecord]:
    if not isinstance(raw, Mapping):
        raise RolloutValidationError(
            f"Expected mapping record, got {type(raw).__name__}.",
            line_number=line_number,
        )
    if "prompts" in raw and "completions" in raw:
        return _convert_batched(
            raw,
            task_reward_key=task_reward_key,
            num_generations=num_generations,
            report=report,
            line_number=line_number,
            default_action_type=default_action_type,
            default_error_tag=default_error_tag,
            prompt_counter=prompt_counter,
            group_counter=group_counter,
        )
    return _convert_flat(
        raw,
        task_reward_key=task_reward_key,
        report=report,
        line_number=line_number,
        default_action_type=default_action_type,
        default_error_tag=default_error_tag,
        prompt_counter=prompt_counter,
        group_counter=group_counter,
    )


def _validate_unique(records: Sequence[RolloutRecord]) -> None:
    seen: dict[tuple[int, str, str], int | None] = {}
    for record in records:
        key = record.primary_key
        if key in seen:
            first = seen[key]
            first_label = f"source line {first}" if first is not None else "an earlier record"
            raise RolloutValidationError(
                f"Duplicate primary key (step={key[0]}, group_id={key[1]!r}, "
                f"completion_id={key[2]!r}); first seen on {first_label}."
            )
        seen[key] = record.source_line


def _record_report_paths(records: Sequence[RolloutRecord], report: ConversionReport) -> None:
    for record in records:
        for canonical, path in record.source_fields.items():
            report.field_paths.setdefault(canonical, path)


def _convert_trl_items(
    items: Iterable[tuple[int | None, Any]],
    *,
    task_reward_key: str | None,
    num_generations: int | None,
    default_action_type: str,
    default_error_tag: str,
    report: ConversionReport,
    skip_invalid: bool,
    prompt_counter: dict[int, int] | None,
    group_counter: dict[tuple[int, str], int] | None,
    seen: dict[tuple[int, str, str], int | None] | None = None,
) -> list[RolloutRecord]:
    records: list[RolloutRecord] = []
    seen_keys = {} if seen is None else seen
    for line_number, raw in items:
        report.source_records += 1
        new_records: list[RolloutRecord] = []
        try:
            new_records = _convert_trl_record_core(
                raw,
                task_reward_key=task_reward_key,
                num_generations=num_generations,
                report=report,
                line_number=line_number,
                default_action_type=default_action_type,
                default_error_tag=default_error_tag,
                prompt_counter=prompt_counter,
                group_counter=group_counter,
            )
            for record in new_records:
                key = record.primary_key
                if key in seen_keys:
                    first = seen_keys[key]
                    first_label = (
                        f"source line {first}" if first is not None else "an earlier record"
                    )
                    raise RolloutValidationError(
                        f"Duplicate primary key (step={key[0]}, group_id={key[1]!r}, "
                        f"completion_id={key[2]!r}); first seen on {first_label}."
                    )
            for record in new_records:
                seen_keys[record.primary_key] = record.source_line
        except RolloutValidationError as exc:
            if not skip_invalid:
                raise RolloutValidationError(
                    exc.raw_message,
                    line_number=line_number if line_number is not None else exc.line_number,
                ) from exc
            report.skipped_records += 1
            report.warn(
                "SKIPPED_RECORD",
                f"Skipped invalid source record: {exc.raw_message}",
                line_number=line_number,
            )
            continue
        records.extend(new_records)
        report.converted_records += len(new_records)
        _record_report_paths(new_records, report)
    return records


def convert_trl_record(
    raw: Mapping[str, Any],
    *,
    task_reward_key: str | None = None,
    num_generations: int | None = None,
    default_action_type: str = "unknown",
    default_error_tag: str = "none",
    _prompt_counter: dict[int, int] | None = None,
    _group_counter: dict[tuple[int, str], int] | None = None,
) -> list[RolloutRecord]:
    """Convert a single TRL flat or batched dict into strictly validated records."""
    report = ConversionReport(adapter="trl")
    records = _convert_trl_record_core(
        raw,
        task_reward_key=task_reward_key,
        num_generations=num_generations,
        report=report,
        line_number=None,
        default_action_type=default_action_type,
        default_error_tag=default_error_tag,
        prompt_counter=_prompt_counter,
        group_counter=_group_counter,
    )
    _validate_unique(records)
    return records


def convert_trl_records_with_report(
    raw_records: Iterable[Mapping[str, Any]],
    *,
    task_reward_key: str | None = None,
    num_generations: int | None = None,
    default_action_type: str = "unknown",
    default_error_tag: str = "none",
    skip_invalid: bool = False,
    _prompt_counter: dict[int, int] | None = None,
    _group_counter: dict[tuple[int, str], int] | None = None,
    _source_lines: Sequence[int] | None = None,
) -> ConversionResult:
    """Convert records and return source-addressable mapping/conversion diagnostics."""
    report = ConversionReport(adapter="trl")
    prompt_counter = {} if _prompt_counter is None else _prompt_counter
    group_counter = {} if _group_counter is None else _group_counter
    raw_list = list(raw_records)
    lines = (
        list(_source_lines)
        if _source_lines is not None
        else list(range(1, len(raw_list) + 1))
    )
    if len(lines) != len(raw_list):
        raise ValueError(
            f"source line count ({len(lines)}) does not match raw record count ({len(raw_list)})."
        )
    records = _convert_trl_items(
        zip(lines, raw_list, strict=True),
        task_reward_key=task_reward_key,
        num_generations=num_generations,
        default_action_type=default_action_type,
        default_error_tag=default_error_tag,
        report=report,
        skip_invalid=skip_invalid,
        prompt_counter=prompt_counter,
        group_counter=group_counter,
    )
    return ConversionResult(records=records, report=report)


def convert_trl_records(
    raw_records: Iterable[Mapping[str, Any]],
    *,
    task_reward_key: str | None = None,
    num_generations: int | None = None,
    default_action_type: str = "unknown",
    default_error_tag: str = "none",
    _prompt_counter: dict[int, int] | None = None,
    _group_counter: dict[tuple[int, str], int] | None = None,
) -> list[RolloutRecord]:
    """Convert an iterable of TRL rollout dicts into validated RolloutRecords."""
    return convert_trl_records_with_report(
        raw_records,
        task_reward_key=task_reward_key,
        num_generations=num_generations,
        default_action_type=default_action_type,
        default_error_tag=default_error_tag,
        _prompt_counter=_prompt_counter,
        _group_counter=_group_counter,
    ).records


def convert_trl_jsonl_with_report(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    task_reward_key: str | None = None,
    num_generations: int | None = None,
    default_action_type: str = "unknown",
    default_error_tag: str = "none",
    skip_invalid: bool = False,
) -> ConversionResult:
    """Read TRL JSONL with true source line numbers and optionally write canonical records."""
    source = Path(input_path)
    report = ConversionReport(adapter="trl")
    items: list[tuple[int, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = strict_json_loads(stripped)
            except ValueError as exc:
                if not skip_invalid:
                    raise RolloutValidationError(
                        f"Invalid JSON ({exc}).", line_number=line_number
                    ) from exc
                report.source_records += 1
                report.skipped_records += 1
                report.warn(
                    "SKIPPED_RECORD",
                    f"Skipped invalid JSON: {exc}",
                    line_number=line_number,
                )
                continue
            if not isinstance(obj, Mapping):
                if not skip_invalid:
                    raise RolloutValidationError(
                        f"Expected a JSON object per line, got {type(obj).__name__}.",
                        line_number=line_number,
                    )
                report.source_records += 1
                report.skipped_records += 1
                report.warn(
                    "SKIPPED_RECORD",
                    f"Skipped non-object JSON value of type {type(obj).__name__}.",
                    line_number=line_number,
                )
                continue
            items.append((line_number, obj))

    prompt_counter: dict[int, int] = {}
    group_counter: dict[tuple[int, str], int] = {}
    records = _convert_trl_items(
        items,
        task_reward_key=task_reward_key,
        num_generations=num_generations,
        default_action_type=default_action_type,
        default_error_tag=default_error_tag,
        report=report,
        skip_invalid=skip_invalid,
        prompt_counter=prompt_counter,
        group_counter=group_counter,
    )
    if output_path is not None:
        dump_rollouts(records, output_path)
    return ConversionResult(records=records, report=report)


def convert_trl_jsonl(
    input_path: str | Path,
    output_path: str | Path,
    *,
    task_reward_key: str | None = None,
    num_generations: int | None = None,
    default_action_type: str = "unknown",
    default_error_tag: str = "none",
    skip_invalid: bool = False,
) -> list[RolloutRecord]:
    """Read TRL rollout JSONL, convert to standard RolloutRecords, and write rollouts.jsonl."""
    return convert_trl_jsonl_with_report(
        input_path,
        output_path,
        task_reward_key=task_reward_key,
        num_generations=num_generations,
        default_action_type=default_action_type,
        default_error_tag=default_error_tag,
        skip_invalid=skip_invalid,
    ).records


class VeriRLTRLCallback:
    """Duck-typed callback wrapper compatible with TRL GRPOTrainer without importing trl."""

    def __init__(
        self,
        output_path: str | Path,
        *,
        task_reward_key: str | None = None,
        num_generations: int | None = None,
        default_action_type: str = "unknown",
        default_error_tag: str = "none",
        skip_invalid: bool = False,
    ) -> None:
        self.output_path = Path(output_path)
        self.task_reward_key = task_reward_key
        self.num_generations = num_generations
        self.default_action_type = default_action_type
        self.default_error_tag = default_error_tag
        self.skip_invalid = skip_invalid
        self._prompt_counter: dict[int, int] = {}
        self._group_counter: dict[tuple[int, str], int] = {}
        self.report = ConversionReport(adapter="trl-callback")
        self._seen: dict[tuple[int, str, str], int | None] = {}
        if self.output_path.exists() and self.output_path.stat().st_size > 0:
            existing = load_rollouts(self.output_path)
            self._seen = {record.primary_key: record.source_line for record in existing}
        self._next_line = len(self._seen) + 1
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def warnings(self) -> list[Any]:
        return list(self.report.warnings)

    @property
    def skipped_records(self) -> int:
        return self.report.skipped_records

    def _append(self, records: Sequence[RolloutRecord]) -> int:
        if not records:
            return 0
        with self.output_path.open("a", encoding="utf-8", newline="\n") as handle:
            for record in records:
                line = json.dumps(record.to_dict(), ensure_ascii=False, allow_nan=False)
                handle.write(f"{line}\n")
        return len(records)

    def _ingest(self, raw: Any) -> list[RolloutRecord]:
        line_number = self._next_line
        records = _convert_trl_items(
            [(line_number, raw)],
            task_reward_key=self.task_reward_key,
            num_generations=self.num_generations,
            default_action_type=self.default_action_type,
            default_error_tag=self.default_error_tag,
            report=self.report,
            skip_invalid=self.skip_invalid,
            prompt_counter=self._prompt_counter,
            group_counter=self._group_counter,
            seen=self._seen,
        )
        self._next_line += 1
        return records

    def on_rollout_batch(self, batch: Mapping[str, Any]) -> int:
        """Convert and append a single rollout batch dict to output_path."""
        records = self._ingest(batch)
        return self._append(records)

    def on_log(
        self,
        args: Any,
        state: Any,
        control: Any,
        logs: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Optional Hugging Face Trainer callback hook capturing logged rollout payloads."""
        del args, control, kwargs
        if not logs:
            return
        payload = logs.get("verirl_rollouts") or logs.get("rollouts")
        if payload is None:
            return
        default_step = int(getattr(state, "global_step", 0))
        if isinstance(payload, Mapping):
            enriched = dict(payload)
            if "step" not in enriched and "global_step" not in enriched:
                enriched["step"] = default_step
            self._append(self._ingest(enriched))
        elif _is_non_str_seq(payload):
            records: list[RolloutRecord] = []
            for item in payload:
                if not isinstance(item, Mapping):
                    continue
                entry = dict(item)
                if "step" not in entry and "global_step" not in entry:
                    entry["step"] = default_step
                records.extend(self._ingest(entry))
            self._append(records)
