from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from verirl.algorithms import compare_discrete_kl_gradients, compute_kl_penalty  # noqa: E402


def test_k1_and_k3_exact_formulas_and_non_negativity() -> None:
    logp_pi = torch.tensor([-0.5, -1.2, -2.0, -0.1, -3.5], dtype=torch.float32)
    logp_ref = torch.tensor([-0.8, -1.2, -1.0, -2.5, -0.2], dtype=torch.float32)

    k1 = compute_kl_penalty(logp_pi, logp_ref, estimator="k1")
    expected_k1 = logp_pi - logp_ref
    assert torch.allclose(k1, expected_k1, atol=1e-6)

    k3 = compute_kl_penalty(logp_pi, logp_ref, estimator="k3", clamp_log_ratio=20.0)
    delta = logp_ref - logp_pi
    expected_k3 = torch.exp(delta) - 1.0 - delta
    assert torch.allclose(k3, expected_k3, atol=1e-6)
    assert bool((k3 >= -1e-7).all().item())
    # Equal logprobs yield exact zero KL
    assert abs(float(k3[1].item())) < 1e-7
    # Clamping prevents overflow on extreme ratios
    extreme_k3 = compute_kl_penalty(
        torch.tensor([-100.0]),
        torch.tensor([0.0]),
        estimator="k3",
        clamp_log_ratio=10.0,
    )
    assert torch.isfinite(extreme_k3).all().item() is True


def test_discrete_kl_value_unbiasedness_vs_gradient_behavior() -> None:
    # Asymmetric policy vs reference so forward KL != reverse KL and their grads differ clearly
    logits = torch.tensor([1.2, 0.1, -0.8, -1.5], dtype=torch.float32)
    ref_logits = torch.tensor([-0.3, 0.9, 0.4, -0.2], dtype=torch.float32)

    res = compare_discrete_kl_gradients(logits, ref_logits, num_samples=40000, seed=0)

    # 1. Both k1 and k3 are unbiased for the VALUE of forward KL(pi || pi_ref)
    assert abs(res.k1_value_mean - res.exact_forward_kl) < 0.03
    assert abs(res.k3_value_mean - res.exact_forward_kl) < 0.03
    # k3 has strictly lower sample variance than k1
    assert res.k3_value_std < res.k1_value_std

    # 2. Naive pathwise autograd on k1 has ~0 expected gradient (misses forward KL gradient)
    assert float(torch.linalg.vector_norm(res.k1_pathwise_grad).item()) < 0.03
    assert res.k1_pathwise_err_vs_forward > 0.3

    # 3. Score-function (REINFORCE) k1 recovers exact forward KL gradient
    assert res.k1_reinforce_err_vs_forward < 0.05
    assert res.k1_reinforce_cos_vs_forward > 0.99

    # 4. Pathwise autograd on k3 matches REVERSE KL gradient, NOT forward KL gradient
    assert res.k3_pathwise_err_vs_reverse < 0.02
    assert res.k3_pathwise_cos_vs_reverse > 0.999
    assert res.k3_pathwise_err_vs_forward > 0.08
    assert res.k3_pathwise_err_vs_forward > 10.0 * res.k3_pathwise_err_vs_reverse

    # 5. Full k3 gradient (pathwise + score-function) recovers exact forward KL gradient
    assert res.k3_full_err_vs_forward < 0.02
    assert res.k3_full_cos_vs_forward > 0.999
    assert res.k3_pathwise_err_vs_forward > 10.0 * res.k3_full_err_vs_forward


def test_kl_validation_errors() -> None:
    a = torch.tensor([0.0, -1.0])
    b = torch.tensor([0.0])
    with pytest.raises(ValueError, match="Unknown KL estimator"):
        compute_kl_penalty(a, a, estimator="k2")
    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_kl_penalty(a, b)


def test_verify_kl_gradients_script_runs(capsys: pytest.CaptureFixture[str]) -> None:
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "verify_kl_gradients.py"
    spec = importlib.util.spec_from_file_location("verify_kl_gradients", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    rc = module.main(["--num-samples", "5000", "--seed", "0"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "VeriRL Discrete KL Value & Gradient Verification" in out
    assert "k3 pathwise (GRPO loss)" in out
    assert "k3 full (pw + score-fn)" in out
