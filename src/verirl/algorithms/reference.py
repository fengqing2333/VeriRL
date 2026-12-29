"""Explicit Reference Policy management for the SFT -> RL post-training transition.

A subtle and common bug in LoRA-based RLHF/DPO/GRPO is calling ``disable_adapter()``
on an unmerged SFT LoRA model to obtain reference log-probabilities: doing so
reverts to the *raw pre-SFT base model* rather than the *post-SFT policy*.

This module enforces two safe, auditable reference-policy patterns:

1. **Merge-and-Reinit** (``merge_sft_lora_and_init_rl_lora``):
   Folds the trained SFT LoRA weights permanently into the frozen base weights
   via ``merge_and_unload()``, freezes the merged post-SFT base model, and
   attaches a fresh trainable RL LoRA adapter on top.
2. **Dual-Adapter** (``setup_dual_adapter_policy`` / ``DualAdapterReferenceManager``):
   Maintains a frozen ``ref`` adapter cloned from the trained SFT adapter
   alongside a separate trainable ``policy`` adapter on the same base weights,
   switching cleanly via ``reference_policy_context(...)``.
"""

from __future__ import annotations

import copy
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn


def _require_peft() -> Any:
    try:
        import peft
    except ImportError as exc:
        raise ImportError(
            "PEFT is required for LoRA reference policy management. "
            "Install training extras with `uv sync --extra train`."
        ) from exc
    return peft


def _get_active_adapter_name(model: nn.Module) -> str:
    active = getattr(model, "active_adapter", None)
    if isinstance(active, str) and active:
        return active
    if isinstance(active, (list, tuple)) and active:
        return str(active[0])
    active_list = getattr(model, "active_adapters", None)
    if isinstance(active_list, (list, tuple)) and active_list:
        return str(active_list[0])
    peft_cfg = getattr(model, "peft_config", None)
    if isinstance(peft_cfg, dict) and peft_cfg:
        return str(next(iter(peft_cfg.keys())))
    raise ValueError("Could not determine active PEFT adapter name on model.")


def _copy_adapter_weights(
    model: nn.Module,
    source_adapter: str,
    target_adapter: str,
) -> int:
    """Copy all LoRA/adapter tensors from ``source_adapter`` to ``target_adapter``."""
    copied_tensors = 0
    for module in model.modules():
        for container_name in (
            "lora_A",
            "lora_B",
            "lora_embedding_A",
            "lora_embedding_B",
            "lora_magnitude_vector",
        ):
            container = getattr(module, container_name, None)
            if container is None:
                continue
            if source_adapter not in container or target_adapter not in container:
                continue
            src_obj = container[source_adapter]
            dst_obj = container[target_adapter]
            if isinstance(src_obj, nn.Module) and isinstance(dst_obj, nn.Module):
                dst_obj.load_state_dict(copy.deepcopy(src_obj.state_dict()))
                copied_tensors += sum(1 for _ in dst_obj.parameters())
            elif isinstance(src_obj, nn.Parameter) and isinstance(dst_obj, nn.Parameter):
                with torch.no_grad():
                    dst_obj.copy_(src_obj.detach())
                copied_tensors += 1
    if copied_tensors == 0:
        raise RuntimeError(
            f"No adapter parameters were copied from {source_adapter!r} to {target_adapter!r}. "
            "Verify that the model is a PEFT LoRA model with initialized adapters."
        )
    return copied_tensors


def _set_adapter_grad_flags(
    model: nn.Module,
    *,
    trainable_adapter: str,
    frozen_adapters: tuple[str, ...] = (),
) -> None:
    """Freeze all base weights and non-policy adapters; unfreeze only ``trainable_adapter``."""
    for param in model.parameters():
        param.requires_grad_(False)

    for module in model.modules():
        for container_name in (
            "lora_A",
            "lora_B",
            "lora_embedding_A",
            "lora_embedding_B",
            "lora_magnitude_vector",
        ):
            container = getattr(module, container_name, None)
            if container is None:
                continue
            if trainable_adapter in container:
                obj = container[trainable_adapter]
                if isinstance(obj, nn.Module):
                    for p in obj.parameters():
                        p.requires_grad_(True)
                elif isinstance(obj, nn.Parameter):
                    obj.requires_grad_(True)
            for frozen in frozen_adapters:
                if frozen in container:
                    obj = container[frozen]
                    if isinstance(obj, nn.Module):
                        for p in obj.parameters():
                            p.requires_grad_(False)
                    elif isinstance(obj, nn.Parameter):
                        obj.requires_grad_(False)


class MergedSFTReferenceManager:
    """Reference policy manager for a model created by ``merge_sft_lora_and_init_rl_lora``.

    Because the SFT LoRA delta has been explicitly folded into the frozen base
    weights via ``merge_and_unload()``, temporarily disabling the *RL* adapter
    evaluates the exact post-SFT reference policy (never the raw pre-SFT base).
    """

    def __init__(
        self,
        rl_model: nn.Module,
        *,
        policy_adapter_name: str = "policy",
        _verified_sft_merged: bool = False,
    ) -> None:
        if not _verified_sft_merged:
            raise ValueError(
                "MergedSFTReferenceManager must be constructed via "
                "merge_sft_lora_and_init_rl_lora() so that the frozen base weights "
                "are guaranteed to equal the post-SFT policy."
            )
        self.model = rl_model
        self.policy_adapter_name = policy_adapter_name

    @contextmanager
    def reference_context(self) -> Iterator[nn.Module]:
        """Temporarily evaluate the frozen post-SFT merged base weights under no_grad."""
        if not hasattr(self.model, "disable_adapter"):
            raise TypeError("Wrapped RL model must expose disable_adapter().")
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad(), self.model.disable_adapter():
                yield self.model
        finally:
            self.model.train(was_training)


def merge_sft_lora_and_init_rl_lora(
    sft_peft_model: nn.Module,
    rl_lora_config: Any,
    *,
    rl_adapter_name: str = "policy",
    return_manager: bool = False,
) -> Any:
    """Merge trained SFT LoRA into base weights and attach a fresh RL LoRA adapter.

    Args:
        sft_peft_model: A PEFT model trained during SFT exposing ``merge_and_unload()``.
        rl_lora_config: A ``peft.LoraConfig`` for the new RL policy adapter.
        rl_adapter_name: Name for the newly attached RL adapter (default ``"policy"``).
        return_manager: If ``True``, returns ``(rl_model, MergedSFTReferenceManager)``.
            Otherwise returns ``rl_model`` directly.

    Returns:
        The new PEFT model whose frozen base weights equal the exact post-SFT policy
        (or ``(rl_model, manager)`` when ``return_manager=True``).
    """
    if not hasattr(sft_peft_model, "merge_and_unload") or not callable(
        sft_peft_model.merge_and_unload
    ):
        raise TypeError(
            "sft_peft_model must be a PEFT model supporting merge_and_unload(); "
            f"got {type(sft_peft_model).__name__}."
        )

    peft = _require_peft()
    was_training = sft_peft_model.training
    sft_peft_model.eval()

    merged_base = sft_peft_model.merge_and_unload()
    for param in merged_base.parameters():
        param.requires_grad_(False)

    rl_model = peft.get_peft_model(
        merged_base,
        copy.deepcopy(rl_lora_config),
        adapter_name=rl_adapter_name,
    )
    rl_model.set_adapter(rl_adapter_name)
    _set_adapter_grad_flags(rl_model, trainable_adapter=rl_adapter_name)
    rl_model.train(was_training)

    # Mark explicitly that the base weights reflect the merged post-SFT policy.
    rl_model._verirl_sft_merged = True

    if return_manager:
        manager = MergedSFTReferenceManager(
            rl_model,
            policy_adapter_name=rl_adapter_name,
            _verified_sft_merged=True,
        )
        return rl_model, manager
    return rl_model


@contextmanager
def reference_policy_context(
    model: nn.Module,
    ref_adapter_name: str,
    *,
    policy_adapter_name: str | None = None,
) -> Iterator[nn.Module]:
    """Switch a dual-adapter PEFT model to its frozen ``ref_adapter_name`` safely.

    Never calls ``disable_adapter()``; always evaluates the explicit frozen SFT
    reference adapter and restores the policy adapter and gradient flags on exit.
    """
    peft_cfg = getattr(model, "peft_config", None)
    if not isinstance(peft_cfg, dict) or ref_adapter_name not in peft_cfg:
        available = sorted(peft_cfg.keys()) if isinstance(peft_cfg, dict) else []
        raise ValueError(
            f"Reference adapter {ref_adapter_name!r} not found on model. "
            f"Available adapters: {available}."
        )

    prev_adapter = policy_adapter_name or _get_active_adapter_name(model)
    was_training = model.training
    grad_snapshot = {
        name: param.requires_grad for name, param in model.named_parameters()
    }

    model.set_adapter(ref_adapter_name)
    model.eval()
    try:
        with torch.no_grad():
            yield model
    finally:
        model.set_adapter(prev_adapter)
        for name, param in model.named_parameters():
            if name in grad_snapshot:
                param.requires_grad_(grad_snapshot[name])
        model.train(was_training)


class DualAdapterReferenceManager:
    """Manages a frozen post-SFT reference adapter and a trainable RL policy adapter."""

    def __init__(
        self,
        model: nn.Module,
        *,
        ref_adapter_name: str = "ref",
        policy_adapter_name: str = "policy",
    ) -> None:
        peft_cfg = getattr(model, "peft_config", None)
        if not isinstance(peft_cfg, dict):
            raise TypeError(
                f"DualAdapterReferenceManager requires a PEFT model with peft_config; "
                f"got {type(model).__name__}."
            )
        if ref_adapter_name not in peft_cfg:
            raise ValueError(f"Missing reference adapter {ref_adapter_name!r} in model.")
        if policy_adapter_name not in peft_cfg:
            raise ValueError(f"Missing policy adapter {policy_adapter_name!r} in model.")
        if ref_adapter_name == policy_adapter_name:
            raise ValueError("ref_adapter_name and policy_adapter_name must be distinct.")

        self.model = model
        self.ref_adapter_name = ref_adapter_name
        self.policy_adapter_name = policy_adapter_name
        self.activate_policy()

    def activate_policy(self) -> None:
        """Activate the trainable policy adapter and keep the reference adapter frozen."""
        self.model.set_adapter(self.policy_adapter_name)
        _set_adapter_grad_flags(
            self.model,
            trainable_adapter=self.policy_adapter_name,
            frozen_adapters=(self.ref_adapter_name,),
        )

    @contextmanager
    def reference_context(self) -> Iterator[nn.Module]:
        """Temporarily switch to the frozen post-SFT reference adapter under no_grad."""
        with reference_policy_context(
            self.model,
            self.ref_adapter_name,
            policy_adapter_name=self.policy_adapter_name,
        ) as ref_model:
            yield ref_model

    def trainable_parameters(self) -> list[nn.Parameter]:
        """Return trainable parameters belonging exclusively to the policy adapter."""
        return [p for p in self.model.parameters() if p.requires_grad]


def setup_dual_adapter_policy(
    sft_peft_model: nn.Module,
    *,
    sft_adapter_name: str | None = None,
    ref_adapter_name: str = "ref",
    policy_adapter_name: str = "policy",
    delete_source_adapter: bool = False,
) -> DualAdapterReferenceManager:
    """Clone a trained SFT adapter into frozen ``ref`` and trainable ``policy`` adapters.

    At initialization, both ``ref`` and ``policy`` carry identical post-SFT weights
    so the initial KL divergence between policy and reference is exactly zero.
    Updating ``policy`` during RL never mutates ``ref``.
    """
    peft_cfg = getattr(sft_peft_model, "peft_config", None)
    if not isinstance(peft_cfg, dict) or not peft_cfg:
        raise TypeError(
            "sft_peft_model must be a PEFT model with an initialized SFT adapter."
        )
    if ref_adapter_name == policy_adapter_name:
        raise ValueError("ref_adapter_name and policy_adapter_name must be distinct.")

    src_name = sft_adapter_name or _get_active_adapter_name(sft_peft_model)
    if src_name not in peft_cfg:
        raise ValueError(
            f"Source SFT adapter {src_name!r} not found; available: {sorted(peft_cfg.keys())}."
        )
    src_config = copy.deepcopy(peft_cfg[src_name])

    if ref_adapter_name != src_name:
        if ref_adapter_name not in peft_cfg:
            sft_peft_model.add_adapter(ref_adapter_name, copy.deepcopy(src_config))
        _copy_adapter_weights(sft_peft_model, src_name, ref_adapter_name)

    if policy_adapter_name != src_name:
        if policy_adapter_name not in peft_cfg:
            sft_peft_model.add_adapter(policy_adapter_name, copy.deepcopy(src_config))
        _copy_adapter_weights(sft_peft_model, src_name, policy_adapter_name)

    sft_peft_model.set_adapter(policy_adapter_name)

    if (
        delete_source_adapter
        and src_name not in (ref_adapter_name, policy_adapter_name)
        and hasattr(sft_peft_model, "delete_adapter")
    ):
        sft_peft_model.delete_adapter(src_name)

    return DualAdapterReferenceManager(
        sft_peft_model,
        ref_adapter_name=ref_adapter_name,
        policy_adapter_name=policy_adapter_name,
    )


class FrozenModelReferenceManager:
    """Reference policy manager backed by a separate frozen copy of the post-SFT model."""

    def __init__(self, ref_model: nn.Module) -> None:
        self.ref_model = ref_model
        for param in self.ref_model.parameters():
            param.requires_grad_(False)
        self.ref_model.eval()

    @classmethod
    def from_sft_model(cls, sft_model: nn.Module) -> FrozenModelReferenceManager:
        """Create an isolated deep-copied frozen reference model from ``sft_model``."""
        cloned = copy.deepcopy(sft_model)
        return cls(cloned)

    @contextmanager
    def reference_context(self) -> Iterator[nn.Module]:
        """Yield the frozen reference model under ``eval()`` and ``torch.no_grad()``."""
        self.ref_model.eval()
        with torch.no_grad():
            yield self.ref_model
