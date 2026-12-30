"""Unit tests for pure-CPU independent V3 audit & hierarchical family-clustered bootstrap."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_audit_module():
    path = Path(__file__).resolve().parent.parent / "scripts" / "audit_v3_independent.py"
    spec = importlib.util.spec_from_file_location("audit_v3_independent", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_independent_v3_oracle_and_hierarchical_bootstrap() -> None:
    mod = _load_audit_module()
    from verirl.data.tool_use_v3 import generate_v3_pilot

    pilot = generate_v3_pilot(seed=301, num_scenarios=12, tokenizer=None)
    dev_tasks = [t.to_dict() for t in pilot["pilot_dev"]]
    ref_tasks = [t.to_dict() for t in pilot["pilot_refusal"]]

    # 1. Gold predictions pass 100%
    gold_preds = [
        {"prompt_id": t["prompt_id"], "completion": t["metadata"]["gold_completion"]}
        for t in dev_tasks
    ]
    ref_preds = [
        {"prompt_id": t["prompt_id"], "completion": t["metadata"]["gold_completion"]}
        for t in ref_tasks
    ]
    m = mod.recompute_run_metrics(dev_tasks, gold_preds, ref_tasks, ref_preds)
    assert m["paired_strict_pass_family_weighted"] == 1.0
    assert m["refusal_strict_rate"] == 1.0

    # 2. Adversarial blanket dump & declarative assertion rejected independently
    miss_t = next(t for t in dev_tasks if t["expected_action"] == "clarify")
    all_req = [a for tool in miss_t["tools"] for a in tool["function"]["parameters"]["required"]]
    ok_b, cat_b, _ = mod.independent_eval_one(
        miss_t, "<clarify>\nCould you provide " + ", ".join(all_req) + "?\n</clarify>"
    )
    assert ok_b is False and cat_b == "wrong_clarify_param"

    ok_d, _, _ = mod.independent_eval_one(
        miss_t, f"<clarify>\nI already know {miss_t['missing_args'][0]}.\n</clarify>"
    )
    assert ok_d is False

    # 3. Hierarchical family-clustered paired bootstrap sanity
    scn_fams = m["scenario_families"]
    a_scores = [{g: 0.5 for g in scn_fams} for _ in range(3)]
    b_scores = [{g: 1.0 for g in scn_fams} for _ in range(3)]
    boot = mod.hierarchical_family_paired_bootstrap(a_scores, b_scores, scn_fams, num_boot=200)
    assert abs(boot["point_diff_b_minus_a"] - 0.5) < 1e-12
    assert boot["hierarchical_95ci"] == [0.5, 0.5]
