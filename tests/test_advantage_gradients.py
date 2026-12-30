"""Unit tests for v2.1.3 fixed-rollout advantage & real parameter-gradient audit."""

from __future__ import annotations

import math

import pytest

pytest.importorskip("torch")

from verirl.algorithms.gradient_audit import (  # noqa: E402
    default_v2_1_gradient_regimes,
    run_toy_gradient_regime_suite,
)


def test_all_eight_regimes_covered() -> None:
    regimes = default_v2_1_gradient_regimes()
    names = [r.name for r in regimes]
    assert len(names) >= 8
    for prefix in ("1_", "2_", "3_", "4_", "5_", "6_", "7a_", "7b_", "8a_", "8b_"):
        assert any(n.startswith(prefix) for n in names), f"Missing regime prefix {prefix}"


def test_toy_gradient_invariants_zero_kl_and_nonzero_kl() -> None:
    res_zero = run_toy_gradient_regime_suite(kl_coef_zero=True, seed=42)
    assert all(res_zero["invariants"].values()), res_zero["invariants"]

    # With kl_coef = 0, F (gate=0) must produce EXACTLY zero total gradient and zero AdamW update
    r3_zero = res_zero["regimes"]["3_all_wrong_diff_aux"]["arms"]
    assert r3_zero["F"]["policy_grad_norm"] == 0.0
    assert r3_zero["F"]["total_grad_norm_pre_clip"] == 0.0
    assert r3_zero["F"]["param_update_l2"] == 0.0
    # Standard GRPO D is scale-invariant: 0.1x and 0.01x aux weights give identical policy grad!
    r7a_zero = res_zero["regimes"]["7a_aux_weight_0.02"]["arms"]
    assert math.isclose(
        r3_zero["D"]["policy_grad_norm"],
        r7a_zero["D"]["policy_grad_norm"],
        rel_tol=1e-4,
    )
    # Decoupled E scales linearly with aux weight (0.1x)
    assert math.isclose(
        r7a_zero["E"]["policy_grad_norm"],
        0.1 * r3_zero["E"]["policy_grad_norm"],
        rel_tol=1e-4,
    )

    # With kl_coef = 0.04 and pi != ref, F still zeroes policy_grad,
    # BUT KL regularization gradient & AdamW update remain non-zero!
    res_kl = run_toy_gradient_regime_suite(kl_coef_zero=False, kl_coef=0.04, seed=42)
    assert all(res_kl["invariants"].values()), res_kl["invariants"]
    r3_kl = res_kl["regimes"]["3_all_wrong_diff_aux"]["arms"]
    assert r3_kl["F"]["policy_grad_norm"] == 0.0
    assert r3_kl["F"]["kl_grad_norm"] > 0.0
    assert r3_kl["F"]["total_grad_norm_pre_clip"] > 0.0
    assert r3_kl["F"]["param_update_l2"] > 0.0

    # All-wrong with differing task rewards (R2: -1 vs 0):
    # F suppresses aux term ONLY; task gradient from (-1 vs 0) remains non-zero!
    r5_kl = res_kl["regimes"]["5_all_wrong_diff_task"]["arms"]
    assert r5_kl["F"]["policy_grad_norm"] > 0.0
    assert r5_kl["D"]["policy_grad_norm"] > 0.0
