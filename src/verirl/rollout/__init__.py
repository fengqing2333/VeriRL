"""Single-GPU rollout sampling, token logprob alignment, and standardized logging.

Torch-dependent symbols are loaded lazily so CPU-only CLI workflows
(``verirl diagnose``, ``verirl eval``) never fail when PyTorch is not installed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

_LOGPROB_EXPORTS = frozenset(
    {
        "CompletionLogprobOutput",
        "build_prompt_completion_tensors",
        "compute_completion_logprobs",
        "compute_position_ids",
        "forward_causal_lm_logits",
        "gather_logprobs_and_entropy",
    }
)

__all__ = [
    "CompletionLogprobOutput",
    "build_prompt_completion_tensors",
    "compute_completion_logprobs",
    "compute_position_ids",
    "forward_causal_lm_logits",
    "gather_logprobs_and_entropy",
]

if TYPE_CHECKING:
    from verirl.rollout.logprobs import (
        CompletionLogprobOutput,
        build_prompt_completion_tensors,
        compute_completion_logprobs,
        compute_position_ids,
        forward_causal_lm_logits,
        gather_logprobs_and_entropy,
    )


def __getattr__(name: str) -> Any:
    if name in _LOGPROB_EXPORTS:
        try:
            from verirl.rollout import logprobs
        except ImportError as exc:
            raise ImportError(
                f"verirl.rollout.{name} requires optional training dependencies (torch). "
                "Install them with `uv sync --extra train` or `pip install verirl[train]`."
            ) from exc
        return getattr(logprobs, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
