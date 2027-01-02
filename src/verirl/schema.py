"""Standardized rollout log schema and strict JSONL validation for VeriRL."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from typing import Any

from verirl.numerics import (
    atomic_write_text,
    finite_fsum,
    require_real,
    strict_json_dumps,
    strict_json_loads,
)
from verirl.path_safety import PathEntries, ensure_safe_output_paths

REQUIRED_FIELDS: tuple[str, ...] = (
    "step",
    "prompt_id",
    "group_id",
    "completion_id",
    "prompt",
    "completion",
    "completion_tokens",
    "task_reward",
    "aux_rewards",
    "total_reward",
    "action_type",
    "error_tag",
)

OPTIONAL_FIELDS: tuple[str, ...] = (
    "eval_success",
    "logprob_mean",
    "entropy_mean",
    "kl_mean",
    "metadata",
)

DEFAULT_REWARD_TOL = 1e-5


class RolloutValidationError(ValueError):
    """Raised when a rollout record or JSONL file violates the VeriRL schema."""

    def __init__(self, message: str, *, line_number: int | None = None) -> None:
        self.line_number = line_number
        self.raw_message = message
        formatted = f"Line {line_number}: {message}" if line_number is not None else message
        super().__init__(formatted)


def _require_int(value: Any, name: str, *, min_value: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RolloutValidationError(f"Field '{name}' must be an int, got {type(value).__name__}.")
    if value < min_value:
        raise RolloutValidationError(f"Field '{name}' must be >= {min_value}, got {value}.")
    return value


def _require_str(value: Any, name: str, *, non_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise RolloutValidationError(f"Field '{name}' must be a str, got {type(value).__name__}.")
    if non_empty and not value.strip():
        raise RolloutValidationError(f"Field '{name}' must be a non-empty string.")
    return value


def _require_finite_float(value: Any, name: str) -> float:
    try:
        return require_real(value, name)
    except ValueError as exc:
        raise RolloutValidationError(
            f"Field '{name}' must be finite (not NaN/Inf), got {value!r}."
        ) from exc


def _require_optional_finite_float(value: Any, name: str) -> float | None:
    if value is None:
        return None
    return _require_finite_float(value, name)


def _require_optional_fraction(value: Any, name: str) -> float | None:
    result = _require_optional_finite_float(value, name)
    if result is not None and not 0.0 <= result <= 1.0:
        raise RolloutValidationError(f"Field '{name}' must be in [0, 1], got {result}.")
    return result


def _require_optional_bool(value: Any, name: str) -> bool | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise RolloutValidationError(
            f"Field '{name}' must be a bool or null, got {type(value).__name__}."
        )
    return value


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise RolloutValidationError(f"Field '{name}' must be a bool, got {type(value).__name__}.")
    return value


def _require_optional_positive_int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    result = _require_int(value, name, min_value=1)
    return result


def _validate_aux_rewards(value: Any) -> dict[str, float]:
    if not isinstance(value, Mapping):
        raise RolloutValidationError(
            f"Field 'aux_rewards' must be a mapping, got {type(value).__name__}."
        )
    cleaned: dict[str, float] = {}
    for k, v in value.items():
        if not isinstance(k, str) or not k.strip():
            raise RolloutValidationError(
                f"Field 'aux_rewards' keys must be non-empty strings, got {k!r}."
            )
        cleaned[k] = _require_finite_float(v, f"aux_rewards.{k}")
    return cleaned


def _validate_aux_weights(aux_weights: Mapping[str, float] | None) -> dict[str, float] | None:
    if aux_weights is None:
        return None
    if not isinstance(aux_weights, Mapping):
        raise RolloutValidationError(
            f"Parameter 'aux_weights' must be a mapping, got {type(aux_weights).__name__}."
        )
    cleaned: dict[str, float] = {}
    for k, v in aux_weights.items():
        if not isinstance(k, str) or not k.strip():
            raise RolloutValidationError(
                f"Parameter 'aux_weights' keys must be non-empty strings, got {k!r}."
            )
        cleaned[k] = _require_finite_float(v, f"aux_weights.{k}")
    return cleaned


def _validate_metadata(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise RolloutValidationError(
            f"Field 'metadata' must be a mapping, got {type(value).__name__}."
        )
    cleaned: dict[str, Any] = {}
    for k, v in value.items():
        if not isinstance(k, str):
            raise RolloutValidationError(
                f"Field 'metadata' keys must be strings, got {type(k).__name__}."
            )
        cleaned[k] = v
    return cleaned


def _validate_source_fields(value: Any) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise RolloutValidationError(
            f"Field 'source_fields' must be a mapping, got {type(value).__name__}."
        )
    cleaned: dict[str, str] = {}
    for k, v in value.items():
        if not isinstance(k, str) or not k.strip():
            raise RolloutValidationError(
                f"Field 'source_fields' keys must be non-empty strings, got {k!r}."
            )
        if not isinstance(v, str):
            raise RolloutValidationError(
                f"Field 'source_fields.{k}' must be a str, got {type(v).__name__}."
            )
        cleaned[k] = v
    return cleaned


@dataclass(frozen=True, slots=True)
class RolloutRecord:
    """Immutable, strictly validated rollout record shared across diagnostics and training."""

    step: int
    prompt_id: str
    group_id: str
    completion_id: str
    prompt: str
    completion: str
    completion_tokens: int
    task_reward: float | None
    aux_rewards: dict[str, float]
    total_reward: float
    action_type: str
    error_tag: str
    eval_success: bool | None = None
    logprob_mean: float | None = None
    entropy_mean: float | None = None
    kl_mean: float | None = None
    clip_frac: float | None = None
    logged_advantage: float | None = None
    aux_weights: dict[str, float] | None = None
    group_size: int | None = None
    source_line: int | None = None
    source_fields: dict[str, str] = field(default_factory=dict)
    truncated: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    reward_tol: InitVar[float] = DEFAULT_REWARD_TOL
    strict_total_reward: InitVar[bool] = True

    def __post_init__(
        self,
        reward_tol: float,
        strict_total_reward: bool,
    ) -> None:
        step = _require_int(self.step, "step", min_value=0)
        prompt_id = _require_str(self.prompt_id, "prompt_id", non_empty=True)
        group_id = _require_str(self.group_id, "group_id", non_empty=True)
        completion_id = _require_str(self.completion_id, "completion_id", non_empty=True)
        prompt = _require_str(self.prompt, "prompt", non_empty=False)
        completion = _require_str(self.completion, "completion", non_empty=False)
        completion_tokens = _require_int(self.completion_tokens, "completion_tokens", min_value=0)
        task_reward = _require_optional_finite_float(self.task_reward, "task_reward")
        aux_rewards = _validate_aux_rewards(self.aux_rewards)
        total_reward = _require_finite_float(self.total_reward, "total_reward")
        action_type = _require_str(self.action_type, "action_type", non_empty=True)
        error_tag = _require_str(self.error_tag, "error_tag", non_empty=False)
        eval_success = _require_optional_bool(self.eval_success, "eval_success")
        logprob_mean = _require_optional_finite_float(self.logprob_mean, "logprob_mean")
        entropy_mean = _require_optional_finite_float(self.entropy_mean, "entropy_mean")
        kl_mean = _require_optional_finite_float(self.kl_mean, "kl_mean")
        clip_frac = _require_optional_fraction(self.clip_frac, "clip_frac")
        logged_advantage = _require_optional_finite_float(self.logged_advantage, "logged_advantage")
        weights = _validate_aux_weights(self.aux_weights)
        group_size = _require_optional_positive_int(self.group_size, "group_size")
        source_line = _require_optional_positive_int(self.source_line, "source_line")
        source_fields = _validate_source_fields(self.source_fields)
        truncated = _require_bool(self.truncated, "truncated")
        metadata = _validate_metadata(self.metadata)

        tol = _require_finite_float(reward_tol, "reward_tol")
        if tol < 0.0:
            raise RolloutValidationError(f"Parameter 'reward_tol' must be >= 0, got {tol}.")
        if not isinstance(strict_total_reward, bool):
            raise RolloutValidationError(
                "Parameter 'strict_total_reward' must be a bool, "
                f"got {type(strict_total_reward).__name__}."
            )
        if strict_total_reward and not (task_reward is None and not aux_rewards):
            if weights is not None:
                contributions = [v * weights.get(k, 1.0) for k, v in aux_rewards.items()]
            else:
                contributions = list(aux_rewards.values())
            try:
                weighted_aux = finite_fsum(contributions, "the weighted auxiliary reward")
                expected = finite_fsum(
                    [0.0 if task_reward is None else task_reward, weighted_aux],
                    "total_reward",
                )
            except ValueError as exc:
                raise RolloutValidationError(str(exc)) from exc
            if abs(total_reward - expected) > tol:
                raise RolloutValidationError(
                    f"Inconsistent 'total_reward': got {total_reward}, "
                    f"expected {expected} (diff={abs(total_reward - expected):.3e}, tol={tol:.3e})."
                )

        object.__setattr__(self, "step", step)
        object.__setattr__(self, "prompt_id", prompt_id)
        object.__setattr__(self, "group_id", group_id)
        object.__setattr__(self, "completion_id", completion_id)
        object.__setattr__(self, "prompt", prompt)
        object.__setattr__(self, "completion", completion)
        object.__setattr__(self, "completion_tokens", completion_tokens)
        object.__setattr__(self, "task_reward", task_reward)
        object.__setattr__(self, "aux_rewards", aux_rewards)
        object.__setattr__(self, "total_reward", total_reward)
        object.__setattr__(self, "action_type", action_type)
        object.__setattr__(self, "error_tag", error_tag)
        object.__setattr__(self, "eval_success", eval_success)
        object.__setattr__(self, "logprob_mean", logprob_mean)
        object.__setattr__(self, "entropy_mean", entropy_mean)
        object.__setattr__(self, "kl_mean", kl_mean)
        object.__setattr__(self, "clip_frac", clip_frac)
        object.__setattr__(self, "logged_advantage", logged_advantage)
        object.__setattr__(self, "aux_weights", weights)
        object.__setattr__(self, "group_size", group_size)
        object.__setattr__(self, "source_line", source_line)
        object.__setattr__(self, "source_fields", source_fields)
        object.__setattr__(self, "truncated", truncated)
        object.__setattr__(self, "metadata", metadata)

    @property
    def primary_key(self) -> tuple[int, str, str]:
        """Unique key identifying a rollout record: (step, group_id, completion_id)."""
        return (self.step, self.group_id, self.completion_id)

    @property
    def aux_reward_total(self) -> float:
        """Sum of auxiliary reward contributions, including declared component weights."""
        if self.aux_weights is None:
            contributions = list(self.aux_rewards.values())
        else:
            contributions = [
                value * self.aux_weights.get(name, 1.0) for name, value in self.aux_rewards.items()
            ]
        return float(finite_fsum(contributions, "the weighted auxiliary reward"))

    def to_dict(self) -> dict[str, Any]:
        """Serialize record into a JSON-compatible dictionary."""
        return {
            "step": self.step,
            "prompt_id": self.prompt_id,
            "group_id": self.group_id,
            "completion_id": self.completion_id,
            "prompt": self.prompt,
            "completion": self.completion,
            "completion_tokens": self.completion_tokens,
            "task_reward": self.task_reward,
            "aux_rewards": dict(self.aux_rewards),
            "total_reward": self.total_reward,
            "action_type": self.action_type,
            "error_tag": self.error_tag,
            "eval_success": self.eval_success,
            "logprob_mean": self.logprob_mean,
            "entropy_mean": self.entropy_mean,
            "kl_mean": self.kl_mean,
            "clip_frac": self.clip_frac,
            "logged_advantage": self.logged_advantage,
            "aux_weights": None if self.aux_weights is None else dict(self.aux_weights),
            "group_size": self.group_size,
            "source_line": self.source_line,
            "source_fields": dict(self.source_fields),
            "truncated": self.truncated,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        line_number: int | None = None,
        reward_tol: float = DEFAULT_REWARD_TOL,
        aux_weights: Mapping[str, float] | None = None,
        strict_total_reward: bool = True,
    ) -> RolloutRecord:
        """Validate and construct a RolloutRecord from a mapping."""
        if not isinstance(data, Mapping):
            raise RolloutValidationError(
                f"Record must be a JSON object, got {type(data).__name__}.",
                line_number=line_number,
            )

        missing = [field_name for field_name in REQUIRED_FIELDS if field_name not in data]
        if missing:
            raise RolloutValidationError(
                f"Missing required field(s): {', '.join(missing)}.",
                line_number=line_number,
            )

        try:
            return cls(
                step=data["step"],
                prompt_id=data["prompt_id"],
                group_id=data["group_id"],
                completion_id=data["completion_id"],
                prompt=data["prompt"],
                completion=data["completion"],
                completion_tokens=data["completion_tokens"],
                task_reward=data["task_reward"],
                aux_rewards=data["aux_rewards"],
                total_reward=data["total_reward"],
                action_type=data["action_type"],
                error_tag=data["error_tag"],
                eval_success=data.get("eval_success"),
                logprob_mean=data.get("logprob_mean"),
                entropy_mean=data.get("entropy_mean"),
                kl_mean=data.get("kl_mean"),
                clip_frac=data.get("clip_frac"),
                logged_advantage=data.get("logged_advantage"),
                aux_weights=(aux_weights if aux_weights is not None else data.get("aux_weights")),
                group_size=data.get("group_size"),
                source_line=data.get("source_line"),
                source_fields={} if data.get("source_fields") is None else data["source_fields"],
                truncated=False if data.get("truncated") is None else data["truncated"],
                metadata={} if data.get("metadata") is None else data["metadata"],
                reward_tol=reward_tol,
                strict_total_reward=strict_total_reward,
            )
        except RolloutValidationError as exc:
            raise RolloutValidationError(exc.raw_message, line_number=line_number) from exc


def load_rollouts_with_locations(
    path: str | Path,
    *,
    reward_tol: float = DEFAULT_REWARD_TOL,
    aux_weights: Mapping[str, float] | None = None,
    strict_total_reward: bool = True,
) -> tuple[list[RolloutRecord], list[int]]:
    """Load records and return the physical, one-based line for each non-empty row."""
    file_path = Path(path)
    records: list[RolloutRecord] = []
    input_lines: list[int] = []
    seen_keys: dict[tuple[int, str, str], int] = {}

    with file_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                payload = strict_json_loads(stripped)
            except ValueError as exc:
                raise RolloutValidationError(
                    f"Invalid JSON ({exc}).",
                    line_number=line_number,
                ) from exc

            if not isinstance(payload, dict):
                raise RolloutValidationError(
                    f"Expected a JSON object per line, got {type(payload).__name__}.",
                    line_number=line_number,
                )

            record = RolloutRecord.from_dict(
                payload,
                line_number=line_number,
                reward_tol=reward_tol,
                aux_weights=aux_weights,
                strict_total_reward=strict_total_reward,
            )

            key = record.primary_key
            if key in seen_keys:
                first_line = seen_keys[key]
                raise RolloutValidationError(
                    f"Duplicate primary key (step={key[0]}, group_id={key[1]!r}, "
                    f"completion_id={key[2]!r}); first seen on line {first_line}.",
                    line_number=line_number,
                )
            seen_keys[key] = line_number
            records.append(record)
            input_lines.append(line_number)

    return records, input_lines


def load_rollouts(
    path: str | Path,
    *,
    reward_tol: float = DEFAULT_REWARD_TOL,
    aux_weights: Mapping[str, float] | None = None,
    strict_total_reward: bool = True,
) -> list[RolloutRecord]:
    """Load and strictly validate rollout records from a UTF-8 JSONL file."""
    records, _ = load_rollouts_with_locations(
        path,
        reward_tol=reward_tol,
        aux_weights=aux_weights,
        strict_total_reward=strict_total_reward,
    )
    return records


def dump_rollouts(
    records: Sequence[RolloutRecord],
    path: str | Path,
    *,
    check_unique: bool = True,
    protected_inputs: PathEntries | None = None,
) -> None:
    """Write validated RolloutRecord objects to a UTF-8 JSONL file."""
    ensure_safe_output_paths(protected_inputs, {"--out-rollouts": path})
    if check_unique:
        seen: set[tuple[int, str, str]] = set()
        for idx, record in enumerate(records, start=1):
            key = record.primary_key
            if key in seen:
                raise RolloutValidationError(
                    f"Duplicate primary key (step={key[0]}, group_id={key[1]!r}, "
                    f"completion_id={key[2]!r}) while writing.",
                    line_number=idx,
                )
            seen.add(key)

    file_path = Path(path)
    lines: list[str] = []
    for record in records:
        try:
            line = strict_json_dumps(record.to_dict(), context="rollout record", indent=None)
        except ValueError as exc:
            raise RolloutValidationError(str(exc)) from exc
        lines.append(f"{line}\n")
    atomic_write_text(file_path, "".join(lines))


def group_by_step(records: Sequence[RolloutRecord]) -> dict[int, list[RolloutRecord]]:
    """Group rollout records by training step in ascending step order."""
    grouped: dict[int, list[RolloutRecord]] = {}
    for record in records:
        grouped.setdefault(record.step, []).append(record)
    return {step: grouped[step] for step in sorted(grouped)}


def group_by_step_and_group(
    records: Sequence[RolloutRecord],
) -> dict[tuple[int, str], list[RolloutRecord]]:
    """Group rollout records by (step, group_id) in deterministic sorted order."""
    grouped: dict[tuple[int, str], list[RolloutRecord]] = {}
    for record in records:
        grouped.setdefault((record.step, record.group_id), []).append(record)
    return {key: grouped[key] for key in sorted(grouped)}
