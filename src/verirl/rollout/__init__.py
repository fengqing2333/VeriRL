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

_SAMPLER_EXPORTS = frozenset(
    {
        "RolloutBatch",
        "RolloutSamplerConfig",
        "SampledGroup",
        "append_rollouts",
        "sample_group_rollouts",
    }
)

_SAMPLING_AUDIT_EXPORTS = frozenset(
    {
        "SamplingAlignmentReport",
        "inspect_effective_generation_config",
        "verify_generation_logprob_alignment",
    }
)

_DETERMINISM_EXPORTS = frozenset(
    {
        "DeterminismConfig",
        "StepTrajectoryRecorder",
        "VALID_ATTENTION_BACKENDS",
        "VALID_PRECISIONS",
        "apply_determinism_mode",
        "capture_rng_state",
        "compare_trajectories",
        "isolated_rng_context",
        "named_tensors_digest",
        "optimizer_state_digest",
        "parameter_l2_linf_diff",
        "recommended_hf_attn_implementation",
        "restore_rng_state",
        "rng_state_digests",
        "seed_all_rngs",
        "tensor_digest",
        "trainable_grads_digest",
        "trainable_params_digest",
    }
)

__all__ = [
    "CompletionLogprobOutput",
    "DeterminismConfig",
    "RolloutBatch",
    "RolloutSamplerConfig",
    "SampledGroup",
    "SamplingAlignmentReport",
    "StepTrajectoryRecorder",
    "VALID_ATTENTION_BACKENDS",
    "VALID_PRECISIONS",
    "append_rollouts",
    "apply_determinism_mode",
    "build_prompt_completion_tensors",
    "capture_rng_state",
    "compare_trajectories",
    "compute_completion_logprobs",
    "compute_position_ids",
    "forward_causal_lm_logits",
    "gather_logprobs_and_entropy",
    "inspect_effective_generation_config",
    "isolated_rng_context",
    "named_tensors_digest",
    "optimizer_state_digest",
    "parameter_l2_linf_diff",
    "recommended_hf_attn_implementation",
    "restore_rng_state",
    "rng_state_digests",
    "sample_group_rollouts",
    "seed_all_rngs",
    "tensor_digest",
    "trainable_grads_digest",
    "trainable_params_digest",
    "verify_generation_logprob_alignment",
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
    from verirl.rollout.sampler import (
        RolloutBatch,
        RolloutSamplerConfig,
        SampledGroup,
        append_rollouts,
        sample_group_rollouts,
    )
    from verirl.rollout.sampling_audit import (
        SamplingAlignmentReport,
        inspect_effective_generation_config,
        verify_generation_logprob_alignment,
    )


def __getattr__(name: str) -> Any:
    if name in _LOGPROB_EXPORTS:
        module_name = "verirl.rollout.logprobs"
    elif name in _SAMPLER_EXPORTS:
        module_name = "verirl.rollout.sampler"
    elif name in _SAMPLING_AUDIT_EXPORTS:
        module_name = "verirl.rollout.sampling_audit"
    elif name in _DETERMINISM_EXPORTS:
        module_name = "verirl.rollout.determinism"
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    try:
        mod = __import__(module_name, fromlist=[name])
    except ImportError as exc:
        raise ImportError(
            f"verirl.rollout.{name} requires optional training dependencies (torch). "
            "Install them with `uv sync --extra train` or `pip install verirl[train]`."
        ) from exc
    return getattr(mod, name)
