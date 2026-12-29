"""Pure-PyTorch KL divergence estimators (k1 / k3) and discrete gradient verification.

Explicitly contrasts **value unbiasedness** against **backpropagation gradient
behavior** for Monte Carlo KL estimators when samples ``a ~ pi_theta`` depend on
policy parameters ``theta``:

- ``k1(a) = log pi_theta(a) - log pi_ref(a)``:
  - Value: unbiased for ``KL(pi || pi_ref)``, high variance, can be negative.
  - Pathwise autograd ``E[grad_theta k1(a)] = 0`` (misses the true gradient!).
  - Score-function (REINFORCE) ``E[sg(k1(a)) * grad_theta log pi_theta(a)]``:
    unbiased for ``grad_theta KL(pi || pi_ref)``.

- ``k3(a) = exp(log pi_ref(a) - log pi_theta(a)) - 1 - (log pi_ref(a) - log pi_theta(a))``:
  - Value: unbiased for ``KL(pi || pi_ref)``, guaranteed non-negative, lower variance.
  - Pathwise autograd ``E[grad_theta k3(a)] = grad_theta KL(pi_ref || pi)`` (the
    *reverse* KL gradient, NOT the forward KL gradient!).
  - Full gradient ``E[grad_theta k3(a) + sg(k3(a)) * grad_theta log pi_theta(a)]``:
    unbiased for the exact forward KL gradient ``grad_theta KL(pi || pi_ref)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

VALID_KL_ESTIMATORS: tuple[str, ...] = ("k1", "k3")


def compute_kl_penalty(
    logp_policy: torch.Tensor,
    logp_ref: torch.Tensor,
    *,
    estimator: str = "k3",
    clamp_log_ratio: float | None = 20.0,
) -> torch.Tensor:
    """Compute per-token KL divergence penalty estimate in float32.

    Args:
        logp_policy: Policy token log-probabilities ``log pi(a|s)``.
        logp_ref: Reference policy token log-probabilities ``log pi_ref(a|s)``.
        estimator: ``"k1"`` (``logp_policy - logp_ref``) or ``"k3"``
            (``exp(logp_ref - logp_policy) - 1 - (logp_ref - logp_policy)``).
        clamp_log_ratio: Symmetric clamp bound applied to ``logp_ref - logp_policy``
            in ``"k3"`` to prevent float32 overflow in ``exp(...)``. Pass ``None``
            to disable clamping.

    Returns:
        Float32 tensor with the same shape as ``logp_policy``.
    """
    if estimator not in VALID_KL_ESTIMATORS:
        raise ValueError(
            f"Unknown KL estimator {estimator!r}; expected one of {VALID_KL_ESTIMATORS}."
        )
    if logp_policy.shape != logp_ref.shape:
        raise ValueError(
            f"Shape mismatch: logp_policy {tuple(logp_policy.shape)} != "
            f"logp_ref {tuple(logp_ref.shape)}."
        )
    if clamp_log_ratio is not None and (
        clamp_log_ratio <= 0.0 or not math.isfinite(clamp_log_ratio)
    ):
        raise ValueError(
            f"clamp_log_ratio must be positive and finite when set, got {clamp_log_ratio}."
        )

    lp_pi = logp_policy.float()
    lp_ref = logp_ref.float()

    if estimator == "k1":
        return lp_pi - lp_ref

    log_ratio = lp_ref - lp_pi
    if clamp_log_ratio is not None:
        log_ratio = log_ratio.clamp(min=-clamp_log_ratio, max=clamp_log_ratio)
    # expm1(x) - x == exp(x) - 1 - x, with superior numerical precision near x = 0.
    return torch.expm1(log_ratio) - log_ratio


@dataclass(frozen=True, slots=True)
class DiscreteKLGradientComparison:
    """Exact vs Monte Carlo comparison of KL value and gradient estimators."""

    num_samples: int
    seed: int
    exact_forward_kl: float
    exact_reverse_kl: float
    k1_value_mean: float
    k1_value_std: float
    k3_value_mean: float
    k3_value_std: float
    exact_forward_grad: torch.Tensor
    exact_reverse_grad: torch.Tensor
    k1_pathwise_grad: torch.Tensor
    k1_reinforce_grad: torch.Tensor
    k3_pathwise_grad: torch.Tensor
    k3_full_grad: torch.Tensor
    k1_pathwise_err_vs_forward: float
    k1_reinforce_err_vs_forward: float
    k3_pathwise_err_vs_forward: float
    k3_pathwise_err_vs_reverse: float
    k3_full_err_vs_forward: float
    k1_pathwise_cos_vs_forward: float
    k1_reinforce_cos_vs_forward: float
    k3_pathwise_cos_vs_forward: float
    k3_pathwise_cos_vs_reverse: float
    k3_full_cos_vs_forward: float


def _l2_error(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(a - b).item())


def _cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    na = float(torch.linalg.vector_norm(a).item())
    nb = float(torch.linalg.vector_norm(b).item())
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(torch.dot(a.reshape(-1), b.reshape(-1)).item() / (na * nb))


def compare_discrete_kl_gradients(
    logits: torch.Tensor,
    ref_logits: torch.Tensor,
    *,
    num_samples: int = 20000,
    seed: int = 0,
) -> DiscreteKLGradientComparison:
    """Compare exact analytical KL gradients against Monte Carlo k1 and k3 gradients.

    Samples ``num_samples`` discrete actions from ``pi = softmax(logits)`` and
    evaluates four Monte Carlo gradient estimators w.r.t. ``logits``:
      1. ``k1_pathwise``: direct autograd on ``mean(log pi(a) - log pi_ref(a))`` (~ 0)
      2. ``k1_reinforce``: score-function ``mean(sg(k1(a)) * log pi(a))`` (~ grad forward KL)
      3. ``k3_pathwise``: direct autograd on ``mean(k3(a))`` (~ grad reverse KL)
      4. ``k3_full``: ``mean(k3(a) + sg(k3(a)) * log pi(a))`` (~ grad forward KL)
    """
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}.")
    if logits.ndim != 1 or ref_logits.ndim != 1:
        raise ValueError(
            "logits and ref_logits must be 1D vectors of discrete category logits; "
            f"got shapes {tuple(logits.shape)} and {tuple(ref_logits.shape)}."
        )
    if logits.shape != ref_logits.shape:
        raise ValueError(
            f"Shape mismatch: logits {tuple(logits.shape)} != ref_logits {tuple(ref_logits.shape)}."
        )
    if logits.numel() < 2:
        raise ValueError("Discrete distribution must have at least 2 categories.")

    base_logits = logits.detach().to(dtype=torch.float64)
    base_ref_logits = ref_logits.detach().to(dtype=torch.float64, device=base_logits.device)
    ref_log_probs = F.log_softmax(base_ref_logits, dim=-1)
    ref_probs = ref_log_probs.exp()

    # 1. Exact analytical forward KL(pi || pi_ref) and its gradient w.r.t. logits
    z_fwd = base_logits.clone().requires_grad_(True)
    log_p_fwd = F.log_softmax(z_fwd, dim=-1)
    p_fwd = log_p_fwd.exp()
    exact_fwd_kl_t = (p_fwd * (log_p_fwd - ref_log_probs)).sum()
    exact_fwd_grad = torch.autograd.grad(exact_fwd_kl_t, z_fwd)[0].detach()

    # 2. Exact analytical reverse KL(pi_ref || pi) and its gradient w.r.t. logits
    z_rev = base_logits.clone().requires_grad_(True)
    log_p_rev = F.log_softmax(z_rev, dim=-1)
    exact_rev_kl_t = (ref_probs * (ref_log_probs - log_p_rev)).sum()
    exact_rev_grad = torch.autograd.grad(exact_rev_kl_t, z_rev)[0].detach()

    # Sample discrete actions a ~ pi_theta deterministically
    gen = torch.Generator(device=base_logits.device)
    gen.manual_seed(int(seed))
    probs_detached = F.softmax(base_logits, dim=-1)
    samples = torch.multinomial(
        probs_detached,
        num_samples=num_samples,
        replacement=True,
        generator=gen,
    )
    sampled_ref_lp = ref_log_probs.index_select(0, samples)

    # 3. Monte Carlo k1 pathwise: grad_z mean(log pi(a) - log pi_ref(a))
    z_k1_pw = base_logits.clone().requires_grad_(True)
    lp_k1_pw = F.log_softmax(z_k1_pw, dim=-1).index_select(0, samples)
    k1_vals = lp_k1_pw - sampled_ref_lp
    k1_pathwise_grad = torch.autograd.grad(k1_vals.mean(), z_k1_pw)[0].detach()

    # 4. Monte Carlo k1 score-function / REINFORCE: grad_z mean(sg(k1(a)) * log pi(a))
    z_k1_rf = base_logits.clone().requires_grad_(True)
    lp_k1_rf = F.log_softmax(z_k1_rf, dim=-1).index_select(0, samples)
    k1_detached = (lp_k1_rf - sampled_ref_lp).detach()
    # Subtracting constant baseline k1_detached.mean() keeps gradient unbiased with lower variance.
    k1_rf_surrogate = ((k1_detached - k1_detached.mean()) * lp_k1_rf).mean()
    k1_reinforce_grad = torch.autograd.grad(k1_rf_surrogate, z_k1_rf)[0].detach()

    # 5. Monte Carlo k3 pathwise: grad_z mean(k3(a))
    z_k3_pw = base_logits.clone().requires_grad_(True)
    lp_k3_pw = F.log_softmax(z_k3_pw, dim=-1).index_select(0, samples)
    log_ratio_pw = (sampled_ref_lp - lp_k3_pw).clamp(min=-20.0, max=20.0)
    k3_vals = torch.expm1(log_ratio_pw) - log_ratio_pw
    k3_pathwise_grad = torch.autograd.grad(k3_vals.mean(), z_k3_pw)[0].detach()

    # 6. Monte Carlo k3 full gradient: grad_z mean(k3(a) + sg(k3(a)) * log pi(a))
    z_k3_full = base_logits.clone().requires_grad_(True)
    lp_k3_full = F.log_softmax(z_k3_full, dim=-1).index_select(0, samples)
    log_ratio_full = (sampled_ref_lp - lp_k3_full).clamp(min=-20.0, max=20.0)
    k3_full_vals = torch.expm1(log_ratio_full) - log_ratio_full
    k3_full_surrogate = (k3_full_vals + k3_full_vals.detach() * lp_k3_full).mean()
    k3_full_grad = torch.autograd.grad(k3_full_surrogate, z_k3_full)[0].detach()

    k1_vals_det = k1_vals.detach()
    k3_vals_det = k3_vals.detach()

    exact_fwd_f32 = exact_fwd_grad.float()
    exact_rev_f32 = exact_rev_grad.float()
    k1_pw_f32 = k1_pathwise_grad.float()
    k1_rf_f32 = k1_reinforce_grad.float()
    k3_pw_f32 = k3_pathwise_grad.float()
    k3_full_f32 = k3_full_grad.float()

    return DiscreteKLGradientComparison(
        num_samples=num_samples,
        seed=seed,
        exact_forward_kl=float(exact_fwd_kl_t.item()),
        exact_reverse_kl=float(exact_rev_kl_t.item()),
        k1_value_mean=float(k1_vals_det.mean().item()),
        k1_value_std=float(k1_vals_det.std(unbiased=False).item()),
        k3_value_mean=float(k3_vals_det.mean().item()),
        k3_value_std=float(k3_vals_det.std(unbiased=False).item()),
        exact_forward_grad=exact_fwd_f32,
        exact_reverse_grad=exact_rev_f32,
        k1_pathwise_grad=k1_pw_f32,
        k1_reinforce_grad=k1_rf_f32,
        k3_pathwise_grad=k3_pw_f32,
        k3_full_grad=k3_full_f32,
        k1_pathwise_err_vs_forward=_l2_error(k1_pw_f32, exact_fwd_f32),
        k1_reinforce_err_vs_forward=_l2_error(k1_rf_f32, exact_fwd_f32),
        k3_pathwise_err_vs_forward=_l2_error(k3_pw_f32, exact_fwd_f32),
        k3_pathwise_err_vs_reverse=_l2_error(k3_pw_f32, exact_rev_f32),
        k3_full_err_vs_forward=_l2_error(k3_full_f32, exact_fwd_f32),
        k1_pathwise_cos_vs_forward=_cosine_similarity(k1_pw_f32, exact_fwd_f32),
        k1_reinforce_cos_vs_forward=_cosine_similarity(k1_rf_f32, exact_fwd_f32),
        k3_pathwise_cos_vs_forward=_cosine_similarity(k3_pw_f32, exact_fwd_f32),
        k3_pathwise_cos_vs_reverse=_cosine_similarity(k3_pw_f32, exact_rev_f32),
        k3_full_cos_vs_forward=_cosine_similarity(k3_full_f32, exact_fwd_f32),
    )
