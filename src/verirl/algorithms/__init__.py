"""Core white-box post-training algorithms (SFT, DPO, GRPO, KL, Reference Policy).

Torch-dependent modules are imported lazily so CPU-only CLI commands never fail
when optional ``train`` dependencies are absent.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

_REFERENCE_EXPORTS = frozenset(
    {
        "DualAdapterReferenceManager",
        "FrozenModelReferenceManager",
        "MergedSFTReferenceManager",
        "merge_sft_lora_and_init_rl_lora",
        "reference_policy_context",
        "setup_dual_adapter_policy",
    }
)

_SFT_EXPORTS = frozenset(
    {
        "SFTConfig",
        "SFTExample",
        "SFTLossOutput",
        "SFTTrainResult",
        "VALID_LR_SCHEDULERS",
        "build_lr_scheduler",
        "compute_masked_sft_loss",
        "train_sft",
    }
)

_DPO_EXPORTS = frozenset(
    {
        "DPOConfig",
        "DPOLossOutput",
        "DPOTrainResult",
        "PreferencePair",
        "TokenizedPreferencePair",
        "build_preference_pairs_from_rollouts",
        "compute_dpo_loss",
        "train_dpo_on_pairs",
        "train_online_dpo",
    }
)

_ADVANTAGE_EXPORTS = frozenset(
    {
        "AdvantageConfig",
        "GroupAdvantageOutput",
        "VALID_ZERO_VAR_FILTERS",
        "compute_group_advantages",
    }
)

_KL_EXPORTS = frozenset(
    {
        "DiscreteKLGradientComparison",
        "VALID_KL_ESTIMATORS",
        "compare_discrete_kl_gradients",
        "compute_kl_penalty",
    }
)

_GRPO_EXPORTS = frozenset(
    {
        "GRPOConfig",
        "GRPOLossOutput",
        "GRPOStepMetrics",
        "GRPOTrainResult",
        "compute_grpo_loss",
        "train_grpo",
    }
)

_OFFLINE_RECOMPUTE_EXPORTS = frozenset(
    {
        "CachedPromptCandidates",
        "RecomputeConfigSpec",
        "default_v2_recompute_specs",
        "load_cached_candidates",
        "recompute_rewards_and_advantages",
        "render_offline_recompute_markdown",
        "save_cached_candidates",
    }
)

_GRADIENT_AUDIT_EXPORTS = frozenset(
    {
        "ArmGradientMeasurement",
        "RegimeSpec",
        "default_def_advantage_configs",
        "default_v2_1_gradient_regimes",
        "measure_single_step_gradients",
        "run_toy_gradient_regime_suite",
    }
)

__all__ = [
    "AdvantageConfig",
    "CachedPromptCandidates",
    "DPOConfig",
    "DPOLossOutput",
    "DPOTrainResult",
    "DiscreteKLGradientComparison",
    "DualAdapterReferenceManager",
    "FrozenModelReferenceManager",
    "GRPOConfig",
    "GRPOLossOutput",
    "GRPOStepMetrics",
    "GRPOTrainResult",
    "GroupAdvantageOutput",
    "MergedSFTReferenceManager",
    "PreferencePair",
    "RecomputeConfigSpec",
    "SFTConfig",
    "SFTExample",
    "SFTLossOutput",
    "SFTTrainResult",
    "TokenizedPreferencePair",
    "VALID_KL_ESTIMATORS",
    "VALID_LR_SCHEDULERS",
    "VALID_ZERO_VAR_FILTERS",
    "build_lr_scheduler",
    "build_preference_pairs_from_rollouts",
    "compare_discrete_kl_gradients",
    "compute_dpo_loss",
    "compute_group_advantages",
    "compute_grpo_loss",
    "compute_kl_penalty",
    "compute_masked_sft_loss",
    "default_v2_recompute_specs",
    "load_cached_candidates",
    "merge_sft_lora_and_init_rl_lora",
    "recompute_rewards_and_advantages",
    "reference_policy_context",
    "render_offline_recompute_markdown",
    "save_cached_candidates",
    "setup_dual_adapter_policy",
    "train_dpo_on_pairs",
    "train_grpo",
    "train_online_dpo",
    "train_sft",
]

if TYPE_CHECKING:
    from verirl.algorithms.advantages import (
        VALID_ZERO_VAR_FILTERS,
        AdvantageConfig,
        GroupAdvantageOutput,
        compute_group_advantages,
    )
    from verirl.algorithms.dpo import (
        DPOConfig,
        DPOLossOutput,
        DPOTrainResult,
        PreferencePair,
        TokenizedPreferencePair,
        build_preference_pairs_from_rollouts,
        compute_dpo_loss,
        train_dpo_on_pairs,
        train_online_dpo,
    )
    from verirl.algorithms.grpo import (
        GRPOConfig,
        GRPOLossOutput,
        GRPOStepMetrics,
        GRPOTrainResult,
        compute_grpo_loss,
        train_grpo,
    )
    from verirl.algorithms.kl import (
        VALID_KL_ESTIMATORS,
        DiscreteKLGradientComparison,
        compare_discrete_kl_gradients,
        compute_kl_penalty,
    )
    from verirl.algorithms.offline_recompute import (
        CachedPromptCandidates,
        RecomputeConfigSpec,
        default_v2_recompute_specs,
        load_cached_candidates,
        recompute_rewards_and_advantages,
        render_offline_recompute_markdown,
        save_cached_candidates,
    )
    from verirl.algorithms.reference import (
        DualAdapterReferenceManager,
        FrozenModelReferenceManager,
        MergedSFTReferenceManager,
        merge_sft_lora_and_init_rl_lora,
        reference_policy_context,
        setup_dual_adapter_policy,
    )
    from verirl.algorithms.sft import (
        VALID_LR_SCHEDULERS,
        SFTConfig,
        SFTExample,
        SFTLossOutput,
        SFTTrainResult,
        build_lr_scheduler,
        compute_masked_sft_loss,
        train_sft,
    )


def __getattr__(name: str) -> Any:
    if name in _REFERENCE_EXPORTS:
        module_name = "verirl.algorithms.reference"
    elif name in _SFT_EXPORTS:
        module_name = "verirl.algorithms.sft"
    elif name in _DPO_EXPORTS:
        module_name = "verirl.algorithms.dpo"
    elif name in _ADVANTAGE_EXPORTS:
        module_name = "verirl.algorithms.advantages"
    elif name in _KL_EXPORTS:
        module_name = "verirl.algorithms.kl"
    elif name in _GRPO_EXPORTS:
        module_name = "verirl.algorithms.grpo"
    elif name in _OFFLINE_RECOMPUTE_EXPORTS:
        module_name = "verirl.algorithms.offline_recompute"
    elif name in _GRADIENT_AUDIT_EXPORTS:
        module_name = "verirl.algorithms.gradient_audit"
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    try:
        mod = __import__(module_name, fromlist=[name])
    except ImportError as exc:
        raise ImportError(
            f"verirl.algorithms.{name} requires optional training dependencies (torch/peft). "
            "Install them with `uv sync --extra train` or `pip install verirl[train]`."
        ) from exc
    return getattr(mod, name)
