"""Verify discrete KL estimator value unbiasedness vs backpropagation gradient behavior.

Compares exact analytical KL(pi || pi_ref) and KL(pi_ref || pi) gradients against
Monte Carlo k1 (pathwise vs REINFORCE) and k3 (pathwise vs full gradient) on a
toy discrete categorical distribution.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import torch

from verirl.algorithms.kl import compare_discrete_kl_gradients


def _parse_float_vector(raw: str) -> torch.Tensor:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) < 2:
        raise ValueError("Provide at least two comma-separated floats for logits.")
    return torch.tensor([float(p) for p in parts], dtype=torch.float64)


def _fmt_vec(tensor: torch.Tensor) -> str:
    return "[" + ", ".join(f"{v:+.4f}" for v in tensor.tolist()) + "]"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare exact analytical discrete KL gradients against Monte Carlo "
            "k1 (pathwise vs REINFORCE) and k3 (pathwise vs full gradient)."
        )
    )
    parser.add_argument(
        "--logits",
        default="1.2,0.1,-0.8,-1.5",
        help="Comma-separated policy logits (default: '1.2,0.1,-0.8,-1.5').",
    )
    parser.add_argument(
        "--ref-logits",
        default="-0.3,0.9,0.4,-0.2",
        help="Comma-separated reference logits (default: '-0.3,0.9,0.4,-0.2').",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=50000,
        help="Number of Monte Carlo samples drawn from pi (default: 50000).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logits = _parse_float_vector(args.logits)
    ref_logits = _parse_float_vector(args.ref_logits)

    res = compare_discrete_kl_gradients(
        logits,
        ref_logits,
        num_samples=args.num_samples,
        seed=args.seed,
    )

    print("=== VeriRL Discrete KL Value & Gradient Verification ===")
    print(f"Samples: {res.num_samples} | Seed: {res.seed}")
    print(f"Policy logits: {_fmt_vec(logits.float())}")
    print(f"Ref logits:    {_fmt_vec(ref_logits.float())}")
    print()

    print("[1] KL Value Estimation (Target: Exact Forward KL(pi || pi_ref))")
    print(f"{'Estimator':<26} {'Value':>12} {'Sample Std':>12} {'Abs Err':>12}")
    print("-" * 66)
    print(f"{'Exact KL(pi || pi_ref)':<26} {res.exact_forward_kl:>12.6f} {'-':>12} {0.0:>12.6f}")
    print(f"{'Exact KL(pi_ref || pi)':<26} {res.exact_reverse_kl:>12.6f} {'-':>12} {'-':>12}")
    print(
        f"{'MC k1 (log pi - log ref)':<26} {res.k1_value_mean:>12.6f} "
        f"{res.k1_value_std:>12.6f} {abs(res.k1_value_mean - res.exact_forward_kl):>12.6f}"
    )
    print(
        f"{'MC k3 (exp(d) - 1 - d)':<26} {res.k3_value_mean:>12.6f} "
        f"{res.k3_value_std:>12.6f} {abs(res.k3_value_mean - res.exact_forward_kl):>12.6f}"
    )
    print()

    print("[2] Backprop Gradient w.r.t. Policy Logits")
    print(
        f"{'Estimator':<26} {'L2 vs Fwd':>10} {'Cos vs Fwd':>11} "
        f"{'L2 vs Rev':>10} {'Cos vs Rev':>11}"
    )
    print("-" * 72)

    def _l2(a: torch.Tensor, b: torch.Tensor) -> float:
        return float(torch.linalg.vector_norm(a - b).item())

    def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
        na = float(torch.linalg.vector_norm(a).item())
        nb = float(torch.linalg.vector_norm(b).item())
        if na <= 1e-12 or nb <= 1e-12:
            return 0.0
        return float(torch.dot(a, b).item() / (na * nb))

    rows = [
        ("Exact grad KL(pi||ref)", res.exact_forward_grad),
        ("Exact grad KL(ref||pi)", res.exact_reverse_grad),
        ("k1 pathwise (autograd)", res.k1_pathwise_grad),
        ("k1 REINFORCE (score-fn)", res.k1_reinforce_grad),
        ("k3 pathwise (GRPO loss)", res.k3_pathwise_grad),
        ("k3 full (pw + score-fn)", res.k3_full_grad),
    ]
    for label, grad in rows:
        l2_f = _l2(grad, res.exact_forward_grad)
        cos_f = _cos(grad, res.exact_forward_grad)
        l2_r = _l2(grad, res.exact_reverse_grad)
        cos_r = _cos(grad, res.exact_reverse_grad)
        print(f"{label:<26} {l2_f:>10.5f} {cos_f:>11.5f} {l2_r:>10.5f} {cos_r:>11.5f}")

    print()
    print("[3] Gradient Vectors")
    for label, grad in rows:
        print(f"  {label:<26} {_fmt_vec(grad)}")
    print()
    print("Key takeaways:")
    print("  * Both k1 and k3 are UNBIASED value estimators of forward KL(pi || pi_ref),")
    print("    with k3 non-negative and lower variance.")
    print("  * Naive pathwise autograd on k1 has ZERO expected gradient.")
    print("  * Pathwise autograd on k3 (standard GRPO KL penalty) gives the REVERSE KL")
    print("    gradient grad KL(pi_ref || pi), NOT grad KL(pi || pi_ref).")
    print("  * Adding the score-function term recovers unbiased grad KL(pi || pi_ref).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
