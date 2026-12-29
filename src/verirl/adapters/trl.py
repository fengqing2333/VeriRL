"""Lightweight TRL GRPOTrainer rollout adapter (no hard dependency on trl)."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from verirl.schema import RolloutRecord, RolloutValidationError, dump_rollouts

_TASK_KEY_FALLBACKS: tuple[str, ...] = ("task_reward", "correctness", "accuracy")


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


def _is_non_str_seq(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _extract_step(raw: Mapping[str, Any]) -> int:
    for key in ("step", "global_step"):
        if key in raw and raw[key] is not None:
            return _as_int(raw[key], key)
    return 0


def _resolve_task_key(reward_keys: Sequence[str], preferred: str) -> str | None:
    if preferred in reward_keys:
        return preferred
    for fallback in _TASK_KEY_FALLBACKS:
        if fallback in reward_keys:
            return fallback
    return None


def _pick_list_item(raw: Mapping[str, Any], key: str, idx: int, default: Any = None) -> Any:
    val = raw.get(key)
    if val is None:
        return default
    if _is_non_str_seq(val):
        return val[idx] if idx < len(val) else default
    return val


def _estimate_completion_tokens(
    raw: Mapping[str, Any],
    idx: int | None,
    completion: str,
) -> int:
    if idx is None:
        if "completion_tokens" in raw and raw["completion_tokens"] is not None:
            return _as_int(raw["completion_tokens"], "completion_tokens")
        token_ids = raw.get("completion_token_ids") or raw.get("completion_ids_tokens")
        if _is_non_str_seq(token_ids):
            return len(token_ids)
        return len(completion.split())

    tokens_list = raw.get("completion_tokens")
    if _is_non_str_seq(tokens_list):
        if idx < len(tokens_list) and tokens_list[idx] is not None:
            return _as_int(tokens_list[idx], f"completion_tokens[{idx}]")
    elif tokens_list is not None:
        return _as_int(tokens_list, "completion_tokens")

    token_ids_list = raw.get("completion_token_ids")
    if _is_non_str_seq(token_ids_list) and idx < len(token_ids_list):
        ids = token_ids_list[idx]
        if _is_non_str_seq(ids):
            return len(ids)

    return len(completion.split())


def _split_single_rewards(
    raw: Mapping[str, Any],
    task_reward_key: str,
) -> tuple[float, dict[str, float], float]:
    if "task_reward" in raw:
        task_reward = _as_float(raw["task_reward"], "task_reward")
        aux_raw = raw.get("aux_rewards")
        if aux_raw is None:
            aux_rewards: dict[str, float] = {}
        elif isinstance(aux_raw, Mapping):
            aux_rewards = {
                str(k): _as_float(v, f"aux_rewards.{k}") for k, v in aux_raw.items()
            }
        else:
            raise RolloutValidationError(
                f"Field 'aux_rewards' must be a mapping, got {type(aux_raw).__name__}."
            )
        total_reward = (
            _as_float(raw["total_reward"], "total_reward")
            if "total_reward" in raw and raw["total_reward"] is not None
            else task_reward + sum(aux_rewards.values())
        )
        return task_reward, aux_rewards, total_reward

    rewards_obj = raw.get("rewards")
    if isinstance(rewards_obj, Mapping):
        keys = [str(k) for k in rewards_obj.keys()]
        task_key = _resolve_task_key(keys, task_reward_key)
        if task_key is not None:
            task_reward = _as_float(rewards_obj[task_key], f"rewards.{task_key}")
            aux_rewards = {
                str(k): _as_float(v, f"rewards.{k}")
                for k, v in rewards_obj.items()
                if str(k) != task_key
            }
        else:
            task_reward = 0.0
            aux_rewards = {
                str(k): _as_float(v, f"rewards.{k}") for k, v in rewards_obj.items()
            }
        total_reward = (
            _as_float(raw["total_reward"], "total_reward")
            if "total_reward" in raw and raw["total_reward"] is not None
            else task_reward + sum(aux_rewards.values())
        )
        return task_reward, aux_rewards, total_reward

    if "reward" in raw and raw["reward"] is not None:
        task_reward = _as_float(raw["reward"], "reward")
        return task_reward, {}, task_reward

    raise RolloutValidationError(
        "TRL record must contain 'task_reward', a 'rewards' mapping, or scalar 'reward'."
    )


def convert_trl_record(
    raw: Mapping[str, Any],
    *,
    task_reward_key: str = "task",
    num_generations: int | None = None,
    default_action_type: str = "unknown",
    default_error_tag: str = "none",
    _prompt_counter: dict[int, int] | None = None,
    _group_counter: dict[tuple[int, str], int] | None = None,
) -> list[RolloutRecord]:
    """Convert a single TRL flat dict or batched GRPOTrainer rollout dict to RolloutRecords."""
    if not isinstance(raw, Mapping):
        raise RolloutValidationError(f"Expected mapping record, got {type(raw).__name__}.")

    step = _extract_step(raw)

    # Batched TRL GRPOTrainer format: {"prompts": [...], "completions": [...], ...}
    if "prompts" in raw and "completions" in raw:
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

        rewards_field = raw.get("rewards")
        reward_dict: dict[str, list[float]] = {}
        task_key: str | None = None
        if isinstance(rewards_field, Mapping):
            for k, v in rewards_field.items():
                if not _is_non_str_seq(v):
                    raise RolloutValidationError(
                        f"Reward entry '{k}' must be a sequence, got {type(v).__name__}."
                    )
                reward_dict[str(k)] = [
                    _as_float(item, f"rewards.{k}[{i}]") for i, item in enumerate(v)
                ]
            task_key = _resolve_task_key(list(reward_dict.keys()), task_reward_key)
        elif _is_non_str_seq(rewards_field):
            reward_dict = {
                task_reward_key: [
                    _as_float(item, f"rewards[{i}]") for i, item in enumerate(rewards_field)
                ]
            }
            task_key = task_reward_key
        else:
            raise RolloutValidationError(
                "Batched TRL record must provide 'rewards' as a dict of lists or a list of floats."
            )

        for rname, rvals in reward_dict.items():
            if len(rvals) != count:
                raise RolloutValidationError(
                    f"Reward list '{rname}' length ({len(rvals)}) does not match "
                    f"completions length ({count})."
                )

        prompt_ids_field = raw.get("prompt_ids")
        group_ids_field = raw.get("group_ids")
        completion_ids_field = raw.get("completion_ids")
        for opt_name, opt_val in (
            ("prompt_ids", prompt_ids_field),
            ("group_ids", group_ids_field),
            ("completion_ids", completion_ids_field),
        ):
            if opt_val is not None:
                if not _is_non_str_seq(opt_val):
                    raise RolloutValidationError(
                        f"Field '{opt_name}' must be a sequence, got {type(opt_val).__name__}."
                    )
                if len(opt_val) != count:
                    raise RolloutValidationError(
                        f"Field '{opt_name}' length ({len(opt_val)}) does not match "
                        f"completions length ({count})."
                    )

        prompt_to_id: dict[str, str] = {}
        out: list[RolloutRecord] = []
        per_group_counter: dict[tuple[int, str], int] = (
            _group_counter if _group_counter is not None else {}
        )
        step_prompt_start = _prompt_counter.get(step, 0) if _prompt_counter is not None else 0

        for idx in range(count):
            prompt_text = str(prompts[idx])
            completion_text = str(completions[idx])

            if prompt_ids_field is not None:
                prompt_id = str(prompt_ids_field[idx])
            else:
                if prompt_text not in prompt_to_id:
                    next_pid = step_prompt_start + len(prompt_to_id)
                    prompt_to_id[prompt_text] = f"p{next_pid}"
                prompt_id = prompt_to_id[prompt_text]

            if group_ids_field is not None:
                group_id = str(group_ids_field[idx])
            elif num_generations is not None and num_generations > 0:
                group_id = f"g{step_prompt_start + (idx // num_generations)}"
            else:
                group_id = prompt_id

            if completion_ids_field is not None:
                completion_id = str(completion_ids_field[idx])
            else:
                g_key = (step, group_id)
                seq = per_group_counter.get(g_key, 0)
                per_group_counter[g_key] = seq + 1
                completion_id = f"{group_id}_c{seq}"

            if task_key is not None:
                task_reward = reward_dict[task_key][idx]
                aux_rewards = {
                    k: vals[idx] for k, vals in reward_dict.items() if k != task_key
                }
            else:
                task_reward = 0.0
                aux_rewards = {k: vals[idx] for k, vals in reward_dict.items()}
            total_reward = task_reward + float(sum(aux_rewards.values()))

            raw_action = _pick_list_item(raw, "action_types", idx, default=default_action_type)
            raw_error = _pick_list_item(raw, "error_tags", idx, default=default_error_tag)
            action_type = default_action_type if raw_action is None else str(raw_action)
            error_tag = default_error_tag if raw_error is None else str(raw_error)

            meta_item = _pick_list_item(raw, "metadata", idx, default={})
            metadata = dict(meta_item) if isinstance(meta_item, Mapping) else {}
            metadata.setdefault("adapter", "trl")

            out.append(
                RolloutRecord(
                    step=step,
                    prompt_id=prompt_id,
                    group_id=group_id,
                    completion_id=completion_id,
                    prompt=prompt_text,
                    completion=completion_text,
                    completion_tokens=_estimate_completion_tokens(raw, idx, completion_text),
                    task_reward=task_reward,
                    aux_rewards=aux_rewards,
                    total_reward=total_reward,
                    action_type=action_type,
                    error_tag=error_tag,
                    eval_success=_pick_list_item(raw, "eval_success", idx, default=None),
                    logprob_mean=_pick_list_item(raw, "logprob_means", idx, default=None),
                    entropy_mean=_pick_list_item(raw, "entropy_means", idx, default=None),
                    kl_mean=_pick_list_item(raw, "kl_means", idx, default=None),
                    metadata=metadata,
                )
            )

        if _prompt_counter is not None and prompt_to_id:
            _prompt_counter[step] = step_prompt_start + len(prompt_to_id)
        elif _prompt_counter is not None and num_generations is not None and num_generations > 0:
            _prompt_counter[step] = step_prompt_start + (
                (count + num_generations - 1) // num_generations
            )
        return out

    # Flat single-completion TRL record format
    if "prompt" not in raw or "completion" not in raw:
        raise RolloutValidationError(
            "TRL record must contain either ('prompts', 'completions') or ('prompt', 'completion')."
        )

    prompt_text = str(raw["prompt"])
    completion_text = str(raw["completion"])
    if raw.get("prompt_id") is not None:
        prompt_id = str(raw["prompt_id"])
    else:
        p_idx = _prompt_counter.get(step, 0) if _prompt_counter is not None else 0
        if _prompt_counter is not None:
            _prompt_counter[step] = p_idx + 1
        prompt_id = f"p_{step}_{p_idx}"

    group_id = str(raw["group_id"]) if raw.get("group_id") is not None else prompt_id
    if raw.get("completion_id") is not None:
        completion_id = str(raw["completion_id"])
    else:
        g_key = (step, group_id)
        seq = _group_counter.get(g_key, 0) if _group_counter is not None else 0
        if _group_counter is not None:
            _group_counter[g_key] = seq + 1
        completion_id = f"{group_id}_c{seq}"

    task_reward, aux_rewards, total_reward = _split_single_rewards(raw, task_reward_key)

    raw_action = raw.get("action_type")
    raw_error = raw.get("error_tag")
    action_type = default_action_type if raw_action is None else str(raw_action)
    error_tag = default_error_tag if raw_error is None else str(raw_error)

    raw_meta = raw.get("metadata")
    metadata = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
    metadata.setdefault("adapter", "trl")

    return [
        RolloutRecord(
            step=step,
            prompt_id=prompt_id,
            group_id=group_id,
            completion_id=completion_id,
            prompt=prompt_text,
            completion=completion_text,
            completion_tokens=_estimate_completion_tokens(raw, None, completion_text),
            task_reward=task_reward,
            aux_rewards=aux_rewards,
            total_reward=total_reward,
            action_type=action_type,
            error_tag=error_tag,
            eval_success=raw.get("eval_success"),
            logprob_mean=raw.get("logprob_mean"),
            entropy_mean=raw.get("entropy_mean"),
            kl_mean=raw.get("kl_mean"),
            metadata=metadata,
        )
    ]


def convert_trl_records(
    raw_records: Iterable[Mapping[str, Any]],
    *,
    task_reward_key: str = "task",
    num_generations: int | None = None,
    default_action_type: str = "unknown",
    default_error_tag: str = "none",
    _prompt_counter: dict[int, int] | None = None,
    _group_counter: dict[tuple[int, str], int] | None = None,
) -> list[RolloutRecord]:
    """Convert an iterable of TRL rollout dicts into validated RolloutRecords."""
    results: list[RolloutRecord] = []
    prompt_counter: dict[int, int] = {} if _prompt_counter is None else _prompt_counter
    group_counter: dict[tuple[int, str], int] = {} if _group_counter is None else _group_counter
    for line_number, raw in enumerate(raw_records, start=1):
        try:
            results.extend(
                convert_trl_record(
                    raw,
                    task_reward_key=task_reward_key,
                    num_generations=num_generations,
                    default_action_type=default_action_type,
                    default_error_tag=default_error_tag,
                    _prompt_counter=prompt_counter,
                    _group_counter=group_counter,
                )
            )
        except RolloutValidationError as exc:
            raise RolloutValidationError(exc.raw_message, line_number=line_number) from exc
    return results


def convert_trl_jsonl(
    input_path: str | Path,
    output_path: str | Path,
    *,
    task_reward_key: str = "task",
    num_generations: int | None = None,
    default_action_type: str = "unknown",
    default_error_tag: str = "none",
) -> list[RolloutRecord]:
    """Read TRL rollout JSONL, convert to standard RolloutRecords, and write rollouts.jsonl."""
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

    records = convert_trl_records(
        raw_records,
        task_reward_key=task_reward_key,
        num_generations=num_generations,
        default_action_type=default_action_type,
        default_error_tag=default_error_tag,
    )
    dump_rollouts(records, output_path)
    return records


class VeriRLTRLCallback:
    """Duck-typed callback wrapper compatible with TRL GRPOTrainer without importing trl."""

    def __init__(
        self,
        output_path: str | Path,
        *,
        task_reward_key: str = "task",
        num_generations: int | None = None,
        default_action_type: str = "unknown",
        default_error_tag: str = "none",
    ) -> None:
        self.output_path = Path(output_path)
        self.task_reward_key = task_reward_key
        self.num_generations = num_generations
        self.default_action_type = default_action_type
        self.default_error_tag = default_error_tag
        self._prompt_counter: dict[int, int] = {}
        self._group_counter: dict[tuple[int, str], int] = {}
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

    def _append(self, records: Sequence[RolloutRecord]) -> int:
        if not records:
            return 0
        with self.output_path.open("a", encoding="utf-8", newline="\n") as handle:
            for record in records:
                line = json.dumps(record.to_dict(), ensure_ascii=False, allow_nan=False)
                handle.write(f"{line}\n")
        return len(records)

    def on_rollout_batch(self, batch: Mapping[str, Any]) -> int:
        """Convert and append a single rollout batch dict to output_path."""
        records = convert_trl_record(
            batch,
            task_reward_key=self.task_reward_key,
            num_generations=self.num_generations,
            default_action_type=self.default_action_type,
            default_error_tag=self.default_error_tag,
            _prompt_counter=self._prompt_counter,
            _group_counter=self._group_counter,
        )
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
        if isinstance(payload, Mapping):
            enriched = dict(payload)
            if "step" not in enriched and "global_step" not in enriched:
                enriched["step"] = int(getattr(state, "global_step", 0))
            self.on_rollout_batch(enriched)
        elif _is_non_str_seq(payload):
            enriched_list = []
            default_step = int(getattr(state, "global_step", 0))
            for item in payload:
                if isinstance(item, Mapping):
                    entry = dict(item)
                    if "step" not in entry and "global_step" not in entry:
                        entry["step"] = default_step
                    enriched_list.append(entry)
            records = convert_trl_records(
                enriched_list,
                task_reward_key=self.task_reward_key,
                num_generations=self.num_generations,
                default_action_type=self.default_action_type,
                default_error_tag=self.default_error_tag,
                _prompt_counter=self._prompt_counter,
                _group_counter=self._group_counter,
            )
            self._append(records)
