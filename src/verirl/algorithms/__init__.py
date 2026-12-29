"""Core white-box post-training algorithms (SFT, DPO, Reference Policy management).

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

__all__ = [
    "DPOConfig",
    "DPOLossOutput",
    "DPOTrainResult",
    "DualAdapterReferenceManager",
    "FrozenModelReferenceManager",
    "MergedSFTReferenceManager",
    "PreferencePair",
    "SFTConfig",
    "SFTExample",
    "SFTLossOutput",
    "SFTTrainResult",
    "TokenizedPreferencePair",
    "VALID_LR_SCHEDULERS",
    "build_lr_scheduler",
    "build_preference_pairs_from_rollouts",
    "compute_dpo_loss",
    "compute_masked_sft_loss",
    "merge_sft_lora_and_init_rl_lora",
    "reference_policy_context",
    "setup_dual_adapter_policy",
    "train_dpo_on_pairs",
    "train_online_dpo",
    "train_sft",
]

if TYPE_CHECKING:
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
