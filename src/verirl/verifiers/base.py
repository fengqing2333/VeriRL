"""Pluggable Training Verifier and Held-out Evaluator protocol and registry."""

from __future__ import annotations

import copy
import json
import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from verirl.schema import DEFAULT_REWARD_TOL, RolloutRecord, RolloutValidationError

_VERIFIER_REGISTRY: dict[str, Callable[..., TrainingVerifier]] = {}
_EVALUATOR_REGISTRY: dict[str, Callable[..., HeldoutEvaluator]] = {}


def _require_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RolloutValidationError(f"Field '{name}' must be a non-empty string.")
    return value


def _require_str(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise RolloutValidationError(f"Field '{name}' must be a str, got {type(value).__name__}.")
    return value


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RolloutValidationError(
            f"Field '{name}' must be a finite number, got {type(value).__name__}."
        )
    result = float(value)
    if not math.isfinite(result):
        raise RolloutValidationError(f"Field '{name}' must be finite (not NaN/Inf), got {value!r}.")
    return result


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise RolloutValidationError(f"Field '{name}' must be a bool, got {type(value).__name__}.")
    return value


def _validate_str_list(value: Any, name: str) -> list[str]:
    if not isinstance(value, list):
        raise RolloutValidationError(f"Field '{name}' must be a list, got {type(value).__name__}.")
    result: list[str] = []
    for idx, item in enumerate(value):
        if not isinstance(item, str):
            raise RolloutValidationError(
                f"Field '{name}[{idx}]' must be a str, got {type(item).__name__}."
            )
        result.append(item)
    return result


def _validate_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise RolloutValidationError(
            f"Field '{name}' must be a mapping, got {type(value).__name__}."
        )
    cleaned: dict[str, Any] = {}
    for k, v in value.items():
        if not isinstance(k, str):
            raise RolloutValidationError(
                f"Field '{name}' keys must be strings, got {type(k).__name__}."
            )
        cleaned[k] = copy.deepcopy(v)
    return cleaned


@dataclass(frozen=True, slots=True)
class TaskExample:
    """Standard task specification shared between Training Verifiers and Held-out Evaluators."""

    prompt_id: str
    group_id: str
    prompt: str
    expected_action: str
    tools: list[dict[str, Any]] = field(default_factory=list)
    expected_call: dict[str, Any] | None = None
    missing_args: list[str] = field(default_factory=list)
    distractors: list[str] = field(default_factory=list)
    counterfactual_pair_id: str | None = None
    variant: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        prompt_id = _require_non_empty_str(self.prompt_id, "prompt_id")
        group_id = _require_non_empty_str(self.group_id, "group_id")
        prompt = _require_str(self.prompt, "prompt")
        expected_action = _require_non_empty_str(self.expected_action, "expected_action")

        if not isinstance(self.tools, list):
            raise RolloutValidationError(
                f"Field 'tools' must be a list, got {type(self.tools).__name__}."
            )
        tools_copy: list[dict[str, Any]] = []
        for idx, tool in enumerate(self.tools):
            tools_copy.append(_validate_mapping(tool, f"tools[{idx}]"))

        expected_call = (
            None
            if self.expected_call is None
            else _validate_mapping(self.expected_call, "expected_call")
        )
        missing_args = _validate_str_list(self.missing_args, "missing_args")
        distractors = _validate_str_list(self.distractors, "distractors")

        if self.counterfactual_pair_id is not None:
            pair_id: str | None = _require_non_empty_str(
                self.counterfactual_pair_id, "counterfactual_pair_id"
            )
        else:
            pair_id = None

        if self.variant is not None:
            variant: str | None = _require_non_empty_str(self.variant, "variant")
        else:
            variant = None

        metadata = _validate_mapping(self.metadata, "metadata")

        object.__setattr__(self, "prompt_id", prompt_id)
        object.__setattr__(self, "group_id", group_id)
        object.__setattr__(self, "prompt", prompt)
        object.__setattr__(self, "expected_action", expected_action)
        object.__setattr__(self, "tools", tools_copy)
        object.__setattr__(self, "expected_call", expected_call)
        object.__setattr__(self, "missing_args", missing_args)
        object.__setattr__(self, "distractors", distractors)
        object.__setattr__(self, "counterfactual_pair_id", pair_id)
        object.__setattr__(self, "variant", variant)
        object.__setattr__(self, "metadata", metadata)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_id": self.prompt_id,
            "group_id": self.group_id,
            "prompt": self.prompt,
            "expected_action": self.expected_action,
            "tools": copy.deepcopy(self.tools),
            "expected_call": copy.deepcopy(self.expected_call),
            "missing_args": list(self.missing_args),
            "distractors": list(self.distractors),
            "counterfactual_pair_id": self.counterfactual_pair_id,
            "variant": self.variant,
            "metadata": copy.deepcopy(self.metadata),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        line_number: int | None = None,
    ) -> TaskExample:
        if not isinstance(data, Mapping):
            raise RolloutValidationError(
                f"Task example must be a JSON object, got {type(data).__name__}.",
                line_number=line_number,
            )
        required = ("prompt_id", "group_id", "prompt", "expected_action")
        missing = [name for name in required if name not in data]
        if missing:
            raise RolloutValidationError(
                f"Missing required task field(s): {', '.join(missing)}.",
                line_number=line_number,
            )
        try:
            return cls(
                prompt_id=data["prompt_id"],
                group_id=data["group_id"],
                prompt=data["prompt"],
                expected_action=data["expected_action"],
                tools=[] if data.get("tools") is None else data["tools"],
                expected_call=data.get("expected_call"),
                missing_args=[] if data.get("missing_args") is None else data["missing_args"],
                distractors=[] if data.get("distractors") is None else data["distractors"],
                counterfactual_pair_id=data.get("counterfactual_pair_id"),
                variant=data.get("variant"),
                metadata={} if data.get("metadata") is None else data["metadata"],
            )
        except RolloutValidationError as exc:
            raise RolloutValidationError(exc.raw_message, line_number=line_number) from exc


@dataclass(frozen=True, slots=True)
class VerifierResult:
    """Output emitted by a TrainingVerifier for a single completion."""

    task_reward: float
    aux_rewards: dict[str, float]
    total_reward: float
    action_type: str
    error_tag: str
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        task_reward = _require_finite_float(self.task_reward, "task_reward")
        if not isinstance(self.aux_rewards, Mapping):
            raise RolloutValidationError(
                f"Field 'aux_rewards' must be a mapping, got {type(self.aux_rewards).__name__}."
            )
        aux_rewards: dict[str, float] = {}
        for k, v in self.aux_rewards.items():
            if not isinstance(k, str) or not k.strip():
                raise RolloutValidationError(
                    f"Field 'aux_rewards' keys must be non-empty strings, got {k!r}."
                )
            aux_rewards[k] = _require_finite_float(v, f"aux_rewards.{k}")

        total_reward = _require_finite_float(self.total_reward, "total_reward")
        expected = task_reward + sum(aux_rewards.values())
        if abs(total_reward - expected) > DEFAULT_REWARD_TOL:
            raise RolloutValidationError(
                f"Inconsistent 'total_reward': got {total_reward}, expected {expected}."
            )

        action_type = _require_non_empty_str(self.action_type, "action_type")
        error_tag = _require_str(self.error_tag, "error_tag")
        details = _validate_mapping(self.details, "details")

        object.__setattr__(self, "task_reward", task_reward)
        object.__setattr__(self, "aux_rewards", aux_rewards)
        object.__setattr__(self, "total_reward", total_reward)
        object.__setattr__(self, "action_type", action_type)
        object.__setattr__(self, "error_tag", error_tag)
        object.__setattr__(self, "details", details)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_reward": self.task_reward,
            "aux_rewards": dict(self.aux_rewards),
            "total_reward": self.total_reward,
            "action_type": self.action_type,
            "error_tag": self.error_tag,
            "details": copy.deepcopy(self.details),
        }


@dataclass(frozen=True, slots=True)
class EvalResult:
    """Output emitted by an independent HeldoutEvaluator for a single completion."""

    success: bool
    predicted_action: str
    expected_action: str
    failure_category: str
    copied_distractor: bool = False
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        success = _require_bool(self.success, "success")
        predicted_action = _require_non_empty_str(self.predicted_action, "predicted_action")
        expected_action = _require_non_empty_str(self.expected_action, "expected_action")
        failure_category = _require_str(self.failure_category, "failure_category")
        copied_distractor = _require_bool(self.copied_distractor, "copied_distractor")
        details = _validate_mapping(self.details, "details")

        object.__setattr__(self, "success", success)
        object.__setattr__(self, "predicted_action", predicted_action)
        object.__setattr__(self, "expected_action", expected_action)
        object.__setattr__(self, "failure_category", failure_category)
        object.__setattr__(self, "copied_distractor", copied_distractor)
        object.__setattr__(self, "details", details)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "predicted_action": self.predicted_action,
            "expected_action": self.expected_action,
            "failure_category": self.failure_category,
            "copied_distractor": self.copied_distractor,
            "details": copy.deepcopy(self.details),
        }


class TrainingVerifier(ABC):
    """Abstract base class for reward-shaping training verifiers."""

    name: str

    @abstractmethod
    def score(self, example: TaskExample, completion: str) -> VerifierResult:
        """Compute training rewards, action_type, and error_tag for a completion."""


class HeldoutEvaluator(ABC):
    """Abstract base class for strict, independent held-out evaluators."""

    name: str

    @abstractmethod
    def evaluate(self, example: TaskExample, completion: str) -> EvalResult:
        """Evaluate end-to-end correctness and behavioral failure category."""


def register_verifier(
    name: str,
    factory: Callable[..., TrainingVerifier] | None = None,
) -> Callable[..., Any]:
    """Register a TrainingVerifier factory by name (decorator or direct call)."""
    key = _require_non_empty_str(name, "name")

    def _decorator(cls_or_fn: Callable[..., TrainingVerifier]) -> Callable[..., TrainingVerifier]:
        _VERIFIER_REGISTRY[key] = cls_or_fn
        return cls_or_fn

    if factory is not None:
        return _decorator(factory)
    return _decorator


def register_evaluator(
    name: str,
    factory: Callable[..., HeldoutEvaluator] | None = None,
) -> Callable[..., Any]:
    """Register a HeldoutEvaluator factory by name (decorator or direct call)."""
    key = _require_non_empty_str(name, "name")

    def _decorator(cls_or_fn: Callable[..., HeldoutEvaluator]) -> Callable[..., HeldoutEvaluator]:
        _EVALUATOR_REGISTRY[key] = cls_or_fn
        return cls_or_fn

    if factory is not None:
        return _decorator(factory)
    return _decorator


def get_verifier(name: str, **kwargs: Any) -> TrainingVerifier:
    """Instantiate a registered TrainingVerifier by name."""
    if name not in _VERIFIER_REGISTRY:
        available = ", ".join(sorted(_VERIFIER_REGISTRY)) or "(none)"
        raise KeyError(f"Unknown verifier '{name}'. Available: {available}.")
    return _VERIFIER_REGISTRY[name](**kwargs)


def get_evaluator(name: str, **kwargs: Any) -> HeldoutEvaluator:
    """Instantiate a registered HeldoutEvaluator by name."""
    if name not in _EVALUATOR_REGISTRY:
        available = ", ".join(sorted(_EVALUATOR_REGISTRY)) or "(none)"
        raise KeyError(f"Unknown evaluator '{name}'. Available: {available}.")
    return _EVALUATOR_REGISTRY[name](**kwargs)


def list_verifiers() -> list[str]:
    return sorted(_VERIFIER_REGISTRY)


def list_evaluators() -> list[str]:
    return sorted(_EVALUATOR_REGISTRY)


def load_task_examples(path: str | Path) -> list[TaskExample]:
    """Load and validate TaskExample records from a UTF-8 JSONL file."""
    file_path = Path(path)
    examples: list[TaskExample] = []
    seen_ids: dict[str, int] = {}

    with file_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise RolloutValidationError(
                    f"Invalid JSON ({exc.msg}).",
                    line_number=line_number,
                ) from exc
            if not isinstance(payload, dict):
                raise RolloutValidationError(
                    f"Expected a JSON object per line, got {type(payload).__name__}.",
                    line_number=line_number,
                )
            example = TaskExample.from_dict(payload, line_number=line_number)
            if example.prompt_id in seen_ids:
                raise RolloutValidationError(
                    f"Duplicate prompt_id {example.prompt_id!r}; "
                    f"first seen on line {seen_ids[example.prompt_id]}.",
                    line_number=line_number,
                )
            seen_ids[example.prompt_id] = line_number
            examples.append(example)
    return examples


def to_rollout_record(
    example: TaskExample,
    completion: str,
    verifier_result: VerifierResult,
    eval_result: EvalResult | None = None,
    *,
    step: int = 0,
    completion_id: str = "c0",
    completion_tokens: int | None = None,
    logprob_mean: float | None = None,
    entropy_mean: float | None = None,
    kl_mean: float | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> RolloutRecord:
    """Bridge verifier/evaluator outputs into a strictly validated v0.1 RolloutRecord."""
    tokens = len(completion.split()) if completion_tokens is None else completion_tokens
    merged_meta: dict[str, Any] = copy.deepcopy(example.metadata)
    merged_meta["expected_action"] = example.expected_action
    if example.counterfactual_pair_id is not None:
        merged_meta["counterfactual_pair_id"] = example.counterfactual_pair_id
    if example.variant is not None:
        merged_meta["variant"] = example.variant
    if eval_result is not None:
        merged_meta["failure_category"] = eval_result.failure_category
        merged_meta["copied_distractor"] = eval_result.copied_distractor
    if metadata:
        merged_meta.update(copy.deepcopy(dict(metadata)))

    return RolloutRecord(
        step=step,
        prompt_id=example.prompt_id,
        group_id=example.group_id,
        completion_id=completion_id,
        prompt=example.prompt,
        completion=completion,
        completion_tokens=tokens,
        task_reward=verifier_result.task_reward,
        aux_rewards=dict(verifier_result.aux_rewards),
        total_reward=verifier_result.total_reward,
        action_type=verifier_result.action_type,
        error_tag=verifier_result.error_tag,
        eval_success=None if eval_result is None else eval_result.success,
        logprob_mean=logprob_mean,
        entropy_mean=entropy_mean,
        kl_mean=kl_mean,
        metadata=merged_meta,
    )
