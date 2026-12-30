"""Training determinism management, step-by-step trajectory auditing, and divergence localization.

Provides:
  1. ``DeterminismConfig`` & ``apply_determinism_mode()``: Optional Deterministic Research Mode
     managing Python/NumPy/PyTorch/CUDA seeds, ``CUBLAS_WORKSPACE_CONFIG``,
     ``torch.use_deterministic_algorithms``, TF32, cuDNN, and SDPA attention backends, while
     explicitly reporting initialization order and any unsupported operations.
  2. Independent RNG stream snapshots (``capture_rng_state``, ``restore_rng_state``,
     ``rng_state_digests``) so rollout sampling, prompt scheduling, and optimizer/training steps
     cannot silently cross-contaminate RNG state.
  3. ``StepTrajectoryRecorder`` & ``compare_trajectories()``: Records full per-step and
     per-inner-update training telemetry (RNG digests, prompt/input/generated token IDs,
     rewards, applied advantages, old/ref/current logprobs, KL, loss, pre/post-clip gradient
     norms, gradient digests, parameter digests, optimizer state digests) and pinpoints the
     exact first step and stage where two runs diverge.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

VALID_ATTENTION_BACKENDS: tuple[str, ...] = ("default", "math", "eager", "flash", "mem_efficient")
VALID_PRECISIONS: tuple[str, ...] = ("bf16", "fp32")


@dataclass(frozen=True, slots=True)
class DeterminismConfig:
    """Configuration for optional Deterministic Research Mode."""

    enabled: bool = False
    strict_algorithms: bool = True
    warn_only: bool = False
    attention_backend: str = "math"
    allow_tf32: bool = False
    cudnn_deterministic: bool = True
    cudnn_benchmark: bool = False
    cublas_workspace_config: str = ":4096:8"
    precision: str = "bf16"
    separate_rollout_rng: bool = True

    def __post_init__(self) -> None:
        if self.attention_backend not in VALID_ATTENTION_BACKENDS:
            raise ValueError(
                f"Unknown attention_backend {self.attention_backend!r}; "
                f"expected one of {VALID_ATTENTION_BACKENDS}."
            )
        if self.precision not in VALID_PRECISIONS:
            raise ValueError(
                f"Unknown precision {self.precision!r}; expected one of {VALID_PRECISIONS}."
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def recommended_hf_attn_implementation(cfg: DeterminismConfig) -> str | None:
    """Return the HuggingFace ``attn_implementation`` kwarg matching ``cfg``."""
    if not cfg.enabled or cfg.attention_backend == "default":
        return None
    if cfg.attention_backend == "eager":
        return "eager"
    return "sdpa"


def apply_determinism_mode(cfg: DeterminismConfig) -> dict[str, Any]:
    """Apply (or inspect) deterministic execution controls and return an audit report.

    Important: ``CUBLAS_WORKSPACE_CONFIG`` only affects cuBLAS when set *before*
    CUDA/cuBLAS handle initialization. This function explicitly records whether
    the environment variable was already present before CUDA initialization and
    emits a clear warning if CUDA was already initialized.
    """
    cuda_available = bool(torch.cuda.is_available())
    cuda_was_initialized = bool(cuda_available and torch.cuda.is_initialized())
    existing_cublas = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    warnings_list: list[str] = []

    if cfg.enabled:
        if cfg.cublas_workspace_config:
            if existing_cublas != cfg.cublas_workspace_config:
                os.environ["CUBLAS_WORKSPACE_CONFIG"] = cfg.cublas_workspace_config
                if cuda_was_initialized:
                    warnings_list.append(
                        "CUBLAS_WORKSPACE_CONFIG was set after torch.cuda was already "
                        "initialized; launch the process with "
                        f"CUBLAS_WORKSPACE_CONFIG={cfg.cublas_workspace_config} in the "
                        "environment for guaranteed cuBLAS determinism."
                    )
        cublas_set_before_cuda = (
            (existing_cublas == cfg.cublas_workspace_config) or (not cuda_was_initialized)
        )

        if cuda_available:
            torch.backends.cuda.matmul.allow_tf32 = bool(cfg.allow_tf32)
            torch.backends.cudnn.allow_tf32 = bool(cfg.allow_tf32)
            torch.backends.cudnn.deterministic = bool(cfg.cudnn_deterministic)
            torch.backends.cudnn.benchmark = bool(cfg.cudnn_benchmark)

            if cfg.attention_backend in ("math", "eager"):
                torch.backends.cuda.enable_flash_sdp(False)
                torch.backends.cuda.enable_mem_efficient_sdp(False)
                torch.backends.cuda.enable_math_sdp(True)
            elif cfg.attention_backend == "flash":
                torch.backends.cuda.enable_flash_sdp(True)
                torch.backends.cuda.enable_mem_efficient_sdp(False)
                torch.backends.cuda.enable_math_sdp(False)
            elif cfg.attention_backend == "mem_efficient":
                torch.backends.cuda.enable_flash_sdp(False)
                torch.backends.cuda.enable_mem_efficient_sdp(True)
                torch.backends.cuda.enable_math_sdp(False)

        if cfg.strict_algorithms:
            torch.use_deterministic_algorithms(True, warn_only=bool(cfg.warn_only))
        else:
            torch.use_deterministic_algorithms(False)
    else:
        cublas_set_before_cuda = existing_cublas is not None
        if existing_cublas:
            warnings_list.append(
                f"CUBLAS_WORKSPACE_CONFIG={existing_cublas!r} is set in the environment while "
                "Deterministic Research Mode is disabled; run default mode in a fresh process "
                "without CUBLAS_WORKSPACE_CONFIG for an unperturbed default baseline."
            )
        torch.use_deterministic_algorithms(False)
        if cuda_available:
            # Restore PyTorch CUDA defaults cleanly (prevent leakage from earlier det runs)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            torch.backends.cuda.enable_math_sdp(True)
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = False

    report: dict[str, Any] = {
        "config": cfg.to_dict(),
        "cuda_available": cuda_available,
        "cuda_was_initialized_before_apply": cuda_was_initialized,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cublas_env_set_before_cuda_init": cublas_set_before_cuda,
        "torch_deterministic_algorithms_enabled": bool(
            torch.are_deterministic_algorithms_enabled()
        ),
        "torch_deterministic_warn_only": bool(
            torch.is_deterministic_algorithms_warn_only_enabled()
        ),
        "hf_attn_implementation": recommended_hf_attn_implementation(cfg),
        "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32)
        if cuda_available
        else None,
        "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32) if cuda_available else None,
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic)
        if cuda_available
        else None,
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark) if cuda_available else None,
        "flash_sdp_enabled": bool(torch.backends.cuda.flash_sdp_enabled())
        if cuda_available
        else None,
        "mem_efficient_sdp_enabled": bool(torch.backends.cuda.mem_efficient_sdp_enabled())
        if cuda_available
        else None,
        "math_sdp_enabled": bool(torch.backends.cuda.math_sdp_enabled())
        if cuda_available
        else None,
        "warnings": warnings_list,
    }
    return report


def seed_all_rngs(seed: int) -> None:
    """Deterministically seed Python ``random``, NumPy, PyTorch CPU, and CUDA RNGs."""
    s = int(seed)
    random.seed(s)
    np.random.seed(s % (2**32))
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def capture_rng_state(device: torch.device | str | None = None) -> dict[str, Any]:
    """Capture full Python, NumPy, PyTorch CPU, and CUDA RNG states for restore."""
    snap: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": None,
        "cuda_device_index": None,
    }
    use_cuda_rng = bool(
        torch.cuda.is_available()
        and (
            (device is not None and torch.device(device).type == "cuda")
            or (device is None and torch.cuda.is_initialized())
        )
    )
    if use_cuda_rng:
        dev_idx = (
            torch.device(device).index
            if device is not None and torch.device(device).type == "cuda"
            else torch.cuda.current_device()
        )
        if dev_idx is None:
            dev_idx = torch.cuda.current_device()
        snap["cuda_device_index"] = int(dev_idx)
        snap["torch_cuda"] = torch.cuda.get_rng_state(dev_idx).clone()
    return snap


def restore_rng_state(snapshot: Mapping[str, Any]) -> None:
    """Restore Python, NumPy, PyTorch CPU, and CUDA RNG states from ``capture_rng_state``."""
    random.setstate(snapshot["python"])
    np.random.set_state(snapshot["numpy"])
    torch.set_rng_state(snapshot["torch_cpu"].clone())
    if snapshot.get("torch_cuda") is not None and torch.cuda.is_available():
        dev_idx = snapshot.get("cuda_device_index")
        if dev_idx is None:
            dev_idx = torch.cuda.current_device()
        torch.cuda.set_rng_state(snapshot["torch_cuda"].clone(), int(dev_idx))


@contextmanager
def isolated_rng_context(
    seed: int,
    *,
    device: torch.device | str | None = None,
) -> Iterator[None]:
    """Run a block under a deterministic seed and restore the outer RNG state on exit."""
    outer = capture_rng_state(device)
    seed_all_rngs(seed)
    try:
        yield
    finally:
        restore_rng_state(outer)


def rng_state_digests(device: torch.device | str | None = None) -> dict[str, str | None]:
    """Compute SHA-256 digests of Python, NumPy, PyTorch CPU, and CUDA RNG states."""
    py_bytes = repr(random.getstate()).encode("utf-8")
    np_state = np.random.get_state()
    np_hasher = hashlib.sha256()
    np_hasher.update(str(np_state[0]).encode("utf-8"))
    np_hasher.update(np_state[1].tobytes())
    np_hasher.update(f":{np_state[2]}:{np_state[3]}:{np_state[4]}".encode())

    cpu_bytes = torch.get_rng_state().detach().cpu().numpy().tobytes()
    cuda_hex: str | None = None
    use_cuda_rng = bool(
        torch.cuda.is_available()
        and (
            (device is not None and torch.device(device).type == "cuda")
            or (device is None and torch.cuda.is_initialized())
        )
    )
    if use_cuda_rng:
        dev_idx = (
            torch.device(device).index
            if device is not None and torch.device(device).type == "cuda"
            else torch.cuda.current_device()
        )
        if dev_idx is None:
            dev_idx = torch.cuda.current_device()
        cuda_bytes = torch.cuda.get_rng_state(int(dev_idx)).detach().cpu().numpy().tobytes()
        cuda_hex = hashlib.sha256(cuda_bytes).hexdigest()[:16]

    return {
        "python_rng": hashlib.sha256(py_bytes).hexdigest()[:16],
        "numpy_rng": np_hasher.hexdigest()[:16],
        "torch_cpu_rng": hashlib.sha256(cpu_bytes).hexdigest()[:16],
        "torch_cuda_rng": cuda_hex,
    }


def tensor_digest(tensor: torch.Tensor) -> dict[str, Any]:
    """Compute an exact raw-byte SHA-256 digest and scalar norms for a tensor."""
    t_cpu = tensor.detach().cpu().contiguous()
    raw = t_cpu.reshape(-1).view(torch.uint8).numpy().tobytes() if t_cpu.numel() > 0 else b""
    h = hashlib.sha256()
    h.update(f"{tuple(t_cpu.shape)}:{t_cpu.dtype}:".encode())
    h.update(raw)
    t_f32 = t_cpu.float()
    l2 = float(torch.linalg.vector_norm(t_f32).item()) if t_f32.numel() > 0 else 0.0
    max_abs = float(t_f32.abs().max().item()) if t_f32.numel() > 0 else 0.0
    return {
        "sha256": h.hexdigest()[:20],
        "shape": list(t_cpu.shape),
        "dtype": str(t_cpu.dtype),
        "l2_norm": l2,
        "max_abs": max_abs,
    }


def named_tensors_digest(
    named_tensors: Iterable[tuple[str, torch.Tensor | None]],
) -> dict[str, Any]:
    """Compute an exact SHA-256 digest and global L2/max_abs across named tensors."""
    h = hashlib.sha256()
    sq_sum = 0.0
    max_abs = 0.0
    num_tensors = 0
    num_elements = 0

    for name, tensor in sorted(named_tensors, key=lambda kv: kv[0]):
        if tensor is None:
            h.update(f"{name}:NONE\n".encode())
            continue
        t_cpu = tensor.detach().cpu().contiguous()
        raw = t_cpu.reshape(-1).view(torch.uint8).numpy().tobytes() if t_cpu.numel() > 0 else b""
        h.update(f"{name}:{tuple(t_cpu.shape)}:{t_cpu.dtype}:".encode())
        h.update(raw)
        h.update(b"\n")
        if t_cpu.numel() > 0:
            t_f32 = t_cpu.float()
            sq_sum += float((t_f32 * t_f32).sum().item())
            m = float(t_f32.abs().max().item())
            if m > max_abs:
                max_abs = m
        num_tensors += 1
        num_elements += int(t_cpu.numel())

    return {
        "sha256": h.hexdigest()[:20],
        "num_tensors": num_tensors,
        "num_elements": num_elements,
        "l2_norm": math.sqrt(sq_sum),
        "max_abs": max_abs,
    }


def trainable_params_digest(model: nn.Module) -> dict[str, Any]:
    """Digest all trainable (``requires_grad=True``) parameters of ``model``."""
    return named_tensors_digest(
        (name, param) for name, param in model.named_parameters() if param.requires_grad
    )


def trainable_grads_digest(model: nn.Module) -> dict[str, Any]:
    """Digest all gradients on trainable parameters of ``model``."""
    return named_tensors_digest(
        (name, param.grad) for name, param in model.named_parameters() if param.requires_grad
    )


def optimizer_state_digest(optimizer: torch.optim.Optimizer) -> dict[str, Any]:
    """Compute a deterministic SHA-256 digest over all optimizer state tensors/scalars."""
    h = hashlib.sha256()
    num_params_with_state = 0
    num_tensors = 0
    sq_sum = 0.0

    for g_idx, group in enumerate(optimizer.param_groups):
        for p_idx, param in enumerate(group["params"]):
            st = optimizer.state.get(param)
            if not st:
                continue
            num_params_with_state += 1
            for key in sorted(st.keys()):
                val = st[key]
                prefix = f"g{g_idx}.p{p_idx}.{key}:"
                h.update(prefix.encode("utf-8"))
                if isinstance(val, torch.Tensor):
                    t_cpu = val.detach().cpu().contiguous()
                    raw = (
                        t_cpu.reshape(-1).view(torch.uint8).numpy().tobytes()
                        if t_cpu.numel() > 0
                        else b""
                    )
                    h.update(f"{tuple(t_cpu.shape)}:{t_cpu.dtype}:".encode())
                    h.update(raw)
                    if t_cpu.numel() > 0 and t_cpu.is_floating_point():
                        t_f32 = t_cpu.float()
                        sq_sum += float((t_f32 * t_f32).sum().item())
                    num_tensors += 1
                else:
                    h.update(repr(val).encode("utf-8"))
                h.update(b"\n")

    return {
        "sha256": h.hexdigest()[:20],
        "num_params_with_state": num_params_with_state,
        "num_tensors": num_tensors,
        "state_l2_norm": math.sqrt(sq_sum),
    }


def _token_sequences_digest(seqs: Sequence[Sequence[int]]) -> str:
    h = hashlib.sha256()
    for seq in seqs:
        h.update(",".join(str(int(t)) for t in seq).encode("utf-8"))
        h.update(b";")
    return h.hexdigest()[:20]


def parameter_l2_linf_diff(
    state_a: Mapping[str, torch.Tensor],
    state_b: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    """Compute exact L2 and Linf parameter difference between two trainable state dicts."""
    keys_a = set(state_a.keys())
    keys_b = set(state_b.keys())
    if keys_a != keys_b:
        raise ValueError(
            f"Parameter key mismatch: only_a={sorted(keys_a - keys_b)[:5]}, "
            f"only_b={sorted(keys_b - keys_a)[:5]}."
        )
    sq_sum = 0.0
    max_abs = 0.0
    max_key = ""
    exact_match_tensors = 0
    for key in sorted(keys_a):
        ta = state_a[key].detach().cpu().float()
        tb = state_b[key].detach().cpu().float()
        diff = (ta - tb).abs()
        m = float(diff.max().item()) if diff.numel() > 0 else 0.0
        if m == 0.0:
            exact_match_tensors += 1
        if m > max_abs:
            max_abs = m
            max_key = key
        sq_sum += float((diff * diff).sum().item())
    return {
        "num_tensors": len(keys_a),
        "exact_match_tensors": exact_match_tensors,
        "l2_diff": math.sqrt(sq_sum),
        "linf_diff": max_abs,
        "max_diff_param": max_key,
    }


@dataclass
class StepTrajectoryRecorder:
    """In-memory and JSONL-serializable per-step training trajectory auditor."""

    records: list[dict[str, Any]] = field(default_factory=list)
    determinism_report: dict[str, Any] = field(default_factory=dict)
    initial_params_digest: dict[str, Any] = field(default_factory=dict)

    def start_step(
        self,
        *,
        step: int,
        rng_before_rollout: dict[str, str | None],
        prompt_ids: Sequence[str],
        input_token_ids: Sequence[Sequence[int]],
        generated_token_ids: Sequence[Sequence[int]],
        rng_after_rollout: dict[str, str | None],
        task_rewards: Sequence[float],
        aux_rewards: Sequence[float],
        total_rewards: Sequence[float],
        applied_advantages: Sequence[float],
        old_logprobs: torch.Tensor,
        old_logprob_means: Sequence[float],
        ref_logprobs: torch.Tensor,
        ref_logprob_means: Sequence[float],
        all_wrong_aux_var_groups: int,
        effective_groups: int,
    ) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "step": int(step),
            "rng_before_rollout": dict(rng_before_rollout),
            "prompt_ids": list(prompt_ids),
            "input_token_ids_digest": _token_sequences_digest(input_token_ids),
            "input_token_ids": [[int(t) for t in s] for s in input_token_ids],
            "generated_token_ids_digest": _token_sequences_digest(generated_token_ids),
            "generated_token_ids": [[int(t) for t in s] for s in generated_token_ids],
            "rng_after_rollout": dict(rng_after_rollout),
            "task_rewards": [float(x) for x in task_rewards],
            "aux_rewards": [float(x) for x in aux_rewards],
            "total_rewards": [float(x) for x in total_rewards],
            "applied_advantages": [float(x) for x in applied_advantages],
            "old_logprobs_digest": tensor_digest(old_logprobs),
            "old_logprob_means": [float(x) for x in old_logprob_means],
            "ref_logprobs_digest": tensor_digest(ref_logprobs),
            "ref_logprob_means": [float(x) for x in ref_logprob_means],
            "all_wrong_aux_var_groups": int(all_wrong_aux_var_groups),
            "effective_groups": int(effective_groups),
            "inner_updates": [],
        }
        self.records.append(rec)
        return rec

    def record_inner_update(
        self,
        step_rec: dict[str, Any],
        *,
        inner_idx: int,
        current_logprob_means: Sequence[float],
        kl_mean: float,
        loss: float,
        policy_loss: float,
        kl_loss: float,
        grad_norm_pre_clip: float,
        grad_norm_post_clip: float,
        grads_digest_pre_clip: dict[str, Any],
        params_after_step_digest: dict[str, Any],
        optimizer_after_step_digest: dict[str, Any],
    ) -> None:
        step_rec["inner_updates"].append(
            {
                "inner_idx": int(inner_idx),
                "current_logprob_means": [float(x) for x in current_logprob_means],
                "kl_mean": float(kl_mean),
                "loss": float(loss),
                "policy_loss": float(policy_loss),
                "kl_loss": float(kl_loss),
                "grad_norm_pre_clip": float(grad_norm_pre_clip),
                "grad_norm_post_clip": float(grad_norm_post_clip),
                "grads_digest_pre_clip": dict(grads_digest_pre_clip),
                "params_after_step_digest": dict(params_after_step_digest),
                "optimizer_after_step_digest": dict(optimizer_after_step_digest),
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "determinism_report": self.determinism_report,
            "initial_params_digest": self.initial_params_digest,
            "num_steps": len(self.records),
            "steps": self.records,
        }

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        return p


def _float_list_close(a: Sequence[float], b: Sequence[float], tol: float) -> tuple[bool, float]:
    if len(a) != len(b):
        return False, float("inf")
    max_diff = 0.0
    for xa, xb in zip(a, b, strict=True):
        fa, fb = float(xa), float(xb)
        if not (math.isfinite(fa) and math.isfinite(fb)):
            return False, float("inf")
        d = abs(fa - fb)
        if d > max_diff:
            max_diff = d
    return (max_diff <= tol), max_diff


def compare_trajectories(
    traj_a: Mapping[str, Any],
    traj_b: Mapping[str, Any],
    *,
    float_tol: float = 0.0,
) -> dict[str, Any]:
    """Compare two serialized trajectory dicts and locate the exact first divergence stage.

    Walks causally through:
      initial_params -> step[k]: rng_before_rollout -> prompt_ids -> input_token_ids ->
      generated_token_ids -> rng_after_rollout -> task_rewards -> aux_rewards ->
      total_rewards -> applied_advantages -> old_logprobs -> ref_logprobs ->
      inner_update[u]: current_logprob_means -> kl/loss -> grads_digest ->
      params_after_step -> optimizer_state.
    """
    first_div: dict[str, Any] | None = None

    def _mark(step: int | None, stage: str, detail: dict[str, Any]) -> None:
        nonlocal first_div
        if first_div is None:
            first_div = {"step": step, "stage": stage, "detail": detail}

    init_a = traj_a.get("initial_params_digest", {})
    init_b = traj_b.get("initial_params_digest", {})
    if init_a.get("sha256") != init_b.get("sha256"):
        _mark(
            None,
            "initial_params",
            {"sha256_a": init_a.get("sha256"), "sha256_b": init_b.get("sha256")},
        )

    steps_a = traj_a.get("steps", [])
    steps_b = traj_b.get("steps", [])
    n_steps = min(len(steps_a), len(steps_b))

    total_seqs = 0
    exact_seq_matches = 0
    total_toks = 0
    exact_tok_matches = 0
    total_rewards_cnt = 0
    exact_rewards_cnt = 0
    total_adv_cnt = 0
    exact_adv_cnt = 0

    first_gen_diff_step: int | None = None
    first_reward_diff_step: int | None = None
    first_adv_diff_step: int | None = None
    first_grad_diff_step: int | None = None
    first_param_diff_step: int | None = None

    for idx in range(n_steps):
        sa = steps_a[idx]
        sb = steps_b[idx]
        step = int(sa["step"])

        if sa.get("rng_before_rollout") != sb.get("rng_before_rollout"):
            _mark(
                step,
                "rng_before_rollout",
                {"a": sa.get("rng_before_rollout"), "b": sb.get("rng_before_rollout")},
            )
        if sa.get("prompt_ids") != sb.get("prompt_ids"):
            _mark(
                step,
                "prompt_ids",
                {"a": sa.get("prompt_ids"), "b": sb.get("prompt_ids")},
            )
        if sa.get("input_token_ids_digest") != sb.get("input_token_ids_digest"):
            _mark(
                step,
                "input_token_ids",
                {
                    "digest_a": sa.get("input_token_ids_digest"),
                    "digest_b": sb.get("input_token_ids_digest"),
                },
            )

        gen_a = sa.get("generated_token_ids", [])
        gen_b = sb.get("generated_token_ids", [])
        for seq_a, seq_b in zip(gen_a, gen_b, strict=False):
            total_seqs += 1
            if seq_a == seq_b:
                exact_seq_matches += 1
            max_len = max(len(seq_a), len(seq_b))
            total_toks += max_len
            for j in range(min(len(seq_a), len(seq_b))):
                if seq_a[j] == seq_b[j]:
                    exact_tok_matches += 1

        if sa.get("generated_token_ids_digest") != sb.get("generated_token_ids_digest"):
            if first_gen_diff_step is None:
                first_gen_diff_step = step
            _mark(
                step,
                "generated_token_ids",
                {
                    "digest_a": sa.get("generated_token_ids_digest"),
                    "digest_b": sb.get("generated_token_ids_digest"),
                },
            )

        if sa.get("rng_after_rollout") != sb.get("rng_after_rollout"):
            _mark(
                step,
                "rng_after_rollout",
                {"a": sa.get("rng_after_rollout"), "b": sb.get("rng_after_rollout")},
            )

        for r_key in ("task_rewards", "aux_rewards", "total_rewards"):
            ok, md = _float_list_close(sa.get(r_key, []), sb.get(r_key, []), float_tol)
            if r_key == "total_rewards":
                for xa, xb in zip(sa.get(r_key, []), sb.get(r_key, []), strict=False):
                    total_rewards_cnt += 1
                    if abs(float(xa) - float(xb)) <= float_tol:
                        exact_rewards_cnt += 1
            if not ok:
                if first_reward_diff_step is None:
                    first_reward_diff_step = step
                _mark(step, r_key, {"max_abs_diff": md})

        ok_adv, md_adv = _float_list_close(
            sa.get("applied_advantages", []), sb.get("applied_advantages", []), float_tol
        )
        for xa, xb in zip(
            sa.get("applied_advantages", []), sb.get("applied_advantages", []), strict=False
        ):
            total_adv_cnt += 1
            if abs(float(xa) - float(xb)) <= float_tol:
                exact_adv_cnt += 1
        if not ok_adv:
            if first_adv_diff_step is None:
                first_adv_diff_step = step
            _mark(step, "applied_advantages", {"max_abs_diff": md_adv})

        for lp_key in ("old_logprobs_digest", "ref_logprobs_digest"):
            da = sa.get(lp_key, {})
            db = sb.get(lp_key, {})
            if da.get("sha256") != db.get("sha256"):
                means_key = lp_key.replace("logprobs_digest", "logprob_means")
                _, md_lp = _float_list_close(
                    sa.get(means_key, []), sb.get(means_key, []), float_tol
                )
                if float_tol == 0.0 or md_lp > float_tol:
                    _mark(
                        step,
                        lp_key,
                        {
                            "sha256_a": da.get("sha256"),
                            "sha256_b": db.get("sha256"),
                            "max_mean_diff": md_lp,
                        },
                    )

        inners_a = sa.get("inner_updates", [])
        inners_b = sb.get("inner_updates", [])
        if len(inners_a) != len(inners_b):
            _mark(step, "inner_updates_count", {"a": len(inners_a), "b": len(inners_b)})
        for u_idx in range(min(len(inners_a), len(inners_b))):
            ua = inners_a[u_idx]
            ub = inners_b[u_idx]
            ok_cl, md_cl = _float_list_close(
                ua.get("current_logprob_means", []),
                ub.get("current_logprob_means", []),
                float_tol,
            )
            if not ok_cl:
                _mark(
                    step,
                    f"inner_{u_idx}.current_logprob_means",
                    {"max_abs_diff": md_cl},
                )
            for sc_key in ("loss", "policy_loss", "kl_loss", "kl_mean"):
                d = abs(float(ua.get(sc_key, 0.0)) - float(ub.get(sc_key, 0.0)))
                if d > float_tol:
                    _mark(
                        step,
                        f"inner_{u_idx}.{sc_key}",
                        {"a": ua.get(sc_key), "b": ub.get(sc_key), "abs_diff": d},
                    )
            gd_a = ua.get("grads_digest_pre_clip", {})
            gd_b = ub.get("grads_digest_pre_clip", {})
            gn_diff = abs(
                float(ua.get("grad_norm_pre_clip", 0.0)) - float(ub.get("grad_norm_pre_clip", 0.0))
            )
            if gd_a.get("sha256") != gd_b.get("sha256") and (
                float_tol == 0.0 or gn_diff > float_tol
            ):
                if first_grad_diff_step is None:
                    first_grad_diff_step = step
                _mark(
                    step,
                    f"inner_{u_idx}.grads_pre_clip",
                    {
                        "sha256_a": gd_a.get("sha256"),
                        "sha256_b": gd_b.get("sha256"),
                        "grad_norm_a": ua.get("grad_norm_pre_clip"),
                        "grad_norm_b": ub.get("grad_norm_pre_clip"),
                        "grad_norm_abs_diff": gn_diff,
                    },
                )
            pd_a = ua.get("params_after_step_digest", {})
            pd_b = ub.get("params_after_step_digest", {})
            if pd_a.get("sha256") != pd_b.get("sha256"):
                if first_param_diff_step is None:
                    first_param_diff_step = step
                _mark(
                    step,
                    f"inner_{u_idx}.params_after_step",
                    {
                        "sha256_a": pd_a.get("sha256"),
                        "sha256_b": pd_b.get("sha256"),
                        "l2_a": pd_a.get("l2_norm"),
                        "l2_b": pd_b.get("l2_norm"),
                    },
                )
            od_a = ua.get("optimizer_after_step_digest", {})
            od_b = ub.get("optimizer_after_step_digest", {})
            if od_a.get("sha256") != od_b.get("sha256"):
                _mark(
                    step,
                    f"inner_{u_idx}.optimizer_state",
                    {"sha256_a": od_a.get("sha256"), "sha256_b": od_b.get("sha256")},
                )

    final_param_match = False
    if n_steps > 0:
        # Walk backwards to find the last step that actually executed an inner update
        last_hash_a: str | None = init_a.get("sha256")
        last_hash_b: str | None = init_b.get("sha256")
        for idx in range(n_steps - 1, -1, -1):
            iu = steps_a[idx].get("inner_updates", [])
            if iu:
                last_hash_a = iu[-1].get("params_after_step_digest", {}).get("sha256")
                break
        for idx in range(n_steps - 1, -1, -1):
            iu = steps_b[idx].get("inner_updates", [])
            if iu:
                last_hash_b = iu[-1].get("params_after_step_digest", {}).get("sha256")
                break
        final_param_match = (last_hash_a is not None) and (last_hash_a == last_hash_b)

    return {
        "exact_trajectory_match": first_div is None and len(steps_a) == len(steps_b),
        "first_divergence": first_div,
        "first_divergence_step": None if first_div is None else first_div["step"],
        "first_divergence_stage": None if first_div is None else first_div["stage"],
        "first_generated_token_diff_step": first_gen_diff_step,
        "first_reward_diff_step": first_reward_diff_step,
        "first_advantage_diff_step": first_adv_diff_step,
        "first_grad_diff_step": first_grad_diff_step,
        "first_param_diff_step": first_param_diff_step,
        "sequence_exact_match_rate": exact_seq_matches / max(1, total_seqs),
        "token_exact_match_rate": exact_tok_matches / max(1, total_toks),
        "reward_exact_match_rate": exact_rewards_cnt / max(1, total_rewards_cnt),
        "advantage_exact_match_rate": exact_adv_cnt / max(1, total_adv_cnt),
        "final_param_digest_match": final_param_match,
        "steps_compared": n_steps,
    }
