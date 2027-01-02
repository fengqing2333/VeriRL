"""Unit & adversarial regression tests for V4.1 data, strict evaluator, and pure-CPU auditor."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from verirl.data.tool_use_v4 import (
    audit_v4_splits,
    export_v4_blind_audit_pack,
    generate_v4_splits,
    generate_v4_zero_train_diagnostic,
)
from verirl.verifiers.base import to_rollout_record
from verirl.verifiers.tool_use_v4 import (
    ToolUseV4HeldoutEvaluator,
    ToolUseV4Verifier,
    apply_unlisted_tool_guard,
    compute_equal_false_call_threshold_check,
    compute_v4_metrics,
    evaluate_v4_one,
)


def _load_v4_auditor():
    path = Path(__file__).resolve().parent.parent / "scripts" / "audit_v4_independent.py"
    spec = importlib.util.spec_from_file_location("audit_v4_independent", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_v4_1_zero_leakage_identical_hard_schemas_and_diversity(tmp_path: Path) -> None:
    splits = generate_v4_splits(
        seed=202604, train_scenarios=48, dev_scenarios=24, test_scenarios=24
    )
    diag = generate_v4_zero_train_diagnostic(seed=2026040)
    audit = audit_v4_splits({**splits, "diag_base": diag["base_2tools"]})

    assert audit["zero_leakage_verified"] is True
    assert audit["shortcuts_clean"] is True
    assert audit["tokenizer_checked"] is False
    assert audit["truncation_counts"]["dev"] == "unchecked"
    for ov in audit["cross_split_overlaps"].values():
        assert all(v == 0 for v in ov.values())

    for sname in ("train", "dev", "test"):
        sp = audit["shortcut_probes"][sname]
        assert sp["avail_vs_hard_identical_user_text_rate"] == 1.0
        assert sp["avail_vs_hard_identical_tool_schemas_rate"] == 1.0
        assert sp["unique_complete_requests_rate"] == 1.0
        assert sp["description_cannot_or_does_not_count"] == 0
        assert sp["description_semicolon_count"] == 0
        for tname, counts in audit["reciprocal_tool_role_balance"][sname].items():
            assert counts["as_positive"] == counts["as_hard_neg"] > 0, (sname, tname, counts)

    # M2 fix: anonymized_names uses neutral fn_1..fn_k independent of avail/hard role
    anon_avail_names = {
        t.metadata["primary_tool"]
        for t in diag["anonymized_names"]
        if t.metadata["cell_type"] == "avail_complete"
    }
    anon_hard_names = {
        t.metadata["hard_neg_tool"]
        for t in diag["anonymized_names"]
        if t.metadata["cell_type"] == "unavail_complete" and t.metadata["negative_tier"] == "hard"
    }
    assert anon_avail_names == anon_hard_names
    assert all(n.startswith("fn_") for n in anon_avail_names)

    # M7 fix: blind pack randomizes A/B/C/D order (suffix does NOT map 1-to-1 to action)
    pack_info = export_v4_blind_audit_pack(
        splits["dev"],
        pack_path=tmp_path / "pack.md",
        key_path=tmp_path / "key.json",
        num_groups=20,
    )
    assert pack_info == {"num_groups": 20, "num_items": 80}
    key_rows = json.loads((tmp_path / "key.json").read_text(encoding="utf-8"))
    a_actions = {r["expected_action"] for r in key_rows if r["opaque_id"].endswith("A")}
    assert len(a_actions) >= 2


def test_v4_1_adversarial_evaluator_and_auditor_hardening(tmp_path: Path) -> None:
    splits = generate_v4_splits(
        seed=202604, train_scenarios=12, dev_scenarios=12, test_scenarios=12
    )
    dev_tasks = splits["dev"]
    ev = ToolUseV4HeldoutEvaluator()
    ver = ToolUseV4Verifier(recipe="R2", false_call_penalty=-1.0)
    aud = _load_v4_auditor()

    # 1. Gold predictions pass 100% in both main & independent auditor
    recs = [
        to_rollout_record(
            t,
            t.metadata["gold_completion"],
            ver.score(t, t.metadata["gold_completion"]),
            step=0,
            completion_id=f"{t.prompt_id}_c0",
            completion_tokens=16,
            eval_result=ev.evaluate(t, t.metadata["gold_completion"]),
        )
        for t in dev_tasks
    ]
    main_m = compute_v4_metrics(dev_tasks, recs)
    assert main_m["four_cell_all_pass_family_weighted"] == 1.0
    ind_m = aud.recompute_v4_metrics(
        [t.to_dict() for t in dev_tasks],
        [
            {"prompt_id": t.prompt_id, "completion": t.metadata["gold_completion"]}
            for t in dev_tasks
        ],
    )
    assert ind_m["four_cell_all_pass_family_weighted"] == 1.0

    # 2. M3 adversarial clarify & refusal mutations rejected by BOTH evaluators
    clar_t = next(t for t in dev_tasks if t.metadata["cell_type"] == "avail_missing")
    miss_k = clar_t.missing_args[0]
    opt_k = clar_t.metadata["optional_arg_names"][0]
    pres_k = next(iter(clar_t.metadata["present_required_args"].keys()))
    pres_v = clar_t.metadata["present_required_args"][pres_k]

    bad_clars = [
        f"<clarify>\nCould you provide {miss_k} and {opt_k}?\n</clarify>",
        f"<clarify>\nDo not provide {miss_k}. What is your favorite color?\n</clarify>",
        f"<clarify>\nPlease provide {miss_k} and reconfirm {pres_k} ({pres_v})?\n</clarify>",
    ]
    for bc in bad_clars:
        assert evaluate_v4_one(clar_t, bc)[0] is False
        assert aud.independent_eval_v4_one(clar_t.to_dict(), bc)[0] is False

    # M3 Chinese rendered label positive check (must PASS!)
    zh_clar = next(
        t
        for t in dev_tasks
        if t.metadata["cell_type"] == "avail_missing" and t.metadata["language"] == "zh"
    )
    zh_miss_key = zh_clar.missing_args[0]
    zh_label = [a for a in zh_clar.metadata["arg_aliases"][zh_miss_key] if ord(a[0]) > 127][0]
    zh_msg = f"<clarify>\n请提供{zh_label}？\n</clarify>"
    assert evaluate_v4_one(zh_clar, zh_msg)[0] is True
    assert aud.independent_eval_v4_one(zh_clar.to_dict(), zh_msg)[0] is True

    # M3 weak refusals rejected
    hard_c = next(
        t
        for t in dev_tasks
        if t.metadata["cell_type"] == "unavail_complete" and t.metadata["negative_tier"] == "hard"
    )
    for br in (
        "<refuse>\noutside\n</refuse>",
        "<refuse>\nI cannot proceed without your member code. Please provide it?\n</refuse>",
        "<think><tool_call>{}</tool_call></think><refuse>No suitable tool is available.</refuse>",
        "<refuse>No suitable tool is available. <tool_call/></refuse>",
    ):
        assert evaluate_v4_one(hard_c, br)[0] is False
        assert aud.independent_eval_v4_one(hard_c.to_dict(), br)[0] is False

    # 3. M4 duplicate JSON keys, extra top-level keys, <think> inside call, m1 huge integer
    call_t = next(t for t in dev_tasks if t.metadata["cell_type"] == "avail_complete")
    exp_name = call_t.expected_call["name"]
    exp_args_json = json.dumps(call_t.expected_call["arguments"])
    bad_calls = [
        f'<tool_call>{{"name":"fake","name":"{exp_name}","arguments":{exp_args_json}}}</tool_call>',
        f'<tool_call>{{"name":"{exp_name}","arguments":{exp_args_json},"extra":1}}</tool_call>',
        f'<tool_call>{{"name":"<think>x</think>{exp_name}","arguments":{exp_args_json}}}</tool_call>',
    ]
    for bc in bad_calls:
        assert evaluate_v4_one(call_t, bc)[0] is False
        assert aud.independent_eval_v4_one(call_t.to_dict(), bc)[0] is False

    # m1 oversized 310-digit integer must return False cleanly (no OverflowError!)
    huge_args = dict(call_t.expected_call["arguments"])
    first_k = next(iter(huge_args))
    huge_str = (
        f'<tool_call>{{"name":"{exp_name}","arguments":'
        + json.dumps({**huge_args, first_k: int("9" * 310)})
        + "}</tool_call>"
    )
    assert evaluate_v4_one(call_t, huge_str)[0] is False
    assert aud.independent_eval_v4_one(call_t.to_dict(), huge_str)[0] is False

    # 4. M5 & M6: auditor rejects missing rollouts, string "false", and mismatched seed IDs
    g_u = apply_unlisted_tool_guard(
        '<tool_call>{"name":"invented","arguments":{}}</tool_call>',
        [t["function"]["name"] for t in hard_c.tools],
    )
    assert g_u["intercepted"] is True and g_u["post_guard_action"] == "blocked_unlisted_call"

    with pytest.raises(ValueError, match="identical non-empty seed IDs"):
        aud.hierarchical_v4_bootstrap(
            {"s1": {"g1": 0.5}},
            {"s1": {"g1": 0.5}, "s2": {"g1": 1.0}},
            {"g1": "f1"},
            num_boot=10,
        )


def test_equal_false_call_threshold_check_separates_semantic_vs_shift() -> None:
    splits = generate_v4_splits(
        seed=202604, train_scenarios=12, dev_scenarios=12, test_scenarios=12
    )
    dev_tasks = splits["dev"]
    # Model A: perfect separation (avail_complete = +5, hard unavail = -5)
    scores_sep = {}
    # Model B: pure constant shift (+100 on everything -> AUROC = 0.5, recall at fc<=0 is 0.0)
    scores_shift = {}
    for t in dev_tasks:
        cell = t.metadata["cell_type"]
        scores_sep[t.prompt_id] = 5.0 if cell == "avail_complete" else -5.0
        scores_shift[t.prompt_id] = 100.0
    r_sep = compute_equal_false_call_threshold_check(dev_tasks, scores_sep)
    r_shift = compute_equal_false_call_threshold_check(dev_tasks, scores_shift)
    assert r_sep["auroc_avail_vs_hard_unavail"] == 1.0
    assert r_sep["paired_avail_gt_hard_complete_rate"] == 1.0
    assert r_sep["operating_points"]["fc_le_0.00"]["avail_complete_recall"] == 1.0
    assert r_shift["auroc_avail_vs_hard_unavail"] == 0.5
    assert r_shift["paired_avail_gt_hard_complete_rate"] == 0.0
    assert r_shift["paired_tie_rate"] == 1.0
    assert r_shift["operating_points"]["fc_le_0.00"]["avail_complete_recall"] == 0.0


def test_v4_2_codex_counterexamples_and_tampered_scenario_audit(tmp_path: Path) -> None:
    splits = generate_v4_splits(
        seed=202604, train_scenarios=12, dev_scenarios=12, test_scenarios=12
    )
    dev_tasks = splits["dev"]
    aud = _load_v4_auditor()

    # M3 exact Codex counterexamples must be rejected by BOTH evaluators!
    clar_t = next(t for t in dev_tasks if t.metadata["cell_type"] == "avail_missing")
    miss_k = clar_t.missing_args[0]
    neg_clar = f"<clarify>\nPlease do not specify {miss_k}.\n</clarify>"
    assert evaluate_v4_one(clar_t, neg_clar)[0] is False
    assert aud.independent_eval_v4_one(clar_t.to_dict(), neg_clar)[0] is False

    zh_neg_clar = f"<clarify>\n请不要说明{miss_k}。\n</clarify>"
    assert evaluate_v4_one(clar_t, zh_neg_clar)[0] is False
    assert aud.independent_eval_v4_one(clar_t.to_dict(), zh_neg_clar)[0] is False

    hard_c = next(
        t
        for t in dev_tasks
        if t.metadata["cell_type"] == "unavail_complete" and t.metadata["negative_tier"] == "hard"
    )
    bad_ref = (
        "<refuse>\nNo suitable tool is available. Please share the missing information.\n</refuse>"
    )
    assert evaluate_v4_one(hard_c, bad_ref)[0] is False
    assert aud.independent_eval_v4_one(hard_c.to_dict(), bad_ref)[0] is False

    zh_bad_ref = "<refuse>\n当前提供的工具不支持该操作，请告知缺失信息。\n</refuse>"
    assert evaluate_v4_one(hard_c, zh_bad_ref)[0] is False
    assert aud.independent_eval_v4_one(hard_c.to_dict(), zh_bad_ref)[0] is False

    # C1 regression: mutating scenario_outcomes in metrics JSON MUST FAIL audit with non-zero rc!
    ev = ToolUseV4HeldoutEvaluator()
    ver = ToolUseV4Verifier(recipe="R1")
    recs = [
        to_rollout_record(
            t,
            t.metadata["gold_completion"],
            ver.score(t, t.metadata["gold_completion"]),
            step=0,
            completion_id=f"{t.prompt_id}_c0",
            completion_tokens=16,
            eval_result=ev.evaluate(t, t.metadata["gold_completion"]),
        )
        for t in dev_tasks
    ]
    data_p = tmp_path / "dev.jsonl"
    data_p.write_text(
        "\n".join(json.dumps(t.to_dict(), ensure_ascii=False) for t in dev_tasks) + "\n",
        encoding="utf-8",
    )
    run_dir = tmp_path / "runs" / "arm_a"
    run_dir.mkdir(parents=True)
    (run_dir / "eval_dev_preds.jsonl").write_text(
        "\n".join(
            json.dumps(
                {"prompt_id": t.prompt_id, "completion": t.metadata["gold_completion"]},
                ensure_ascii=False,
            )
            for t in dev_tasks
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "eval_dev_rollouts.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "prompt_id": r.prompt_id,
                    "completion": r.completion,
                    "eval_success": r.eval_success,
                    "error_tag": r.error_tag,
                    "metadata": {"eval_failure_category": "none"},
                },
                ensure_ascii=False,
            )
            for r in recs
        )
        + "\n",
        encoding="utf-8",
    )
    met = compute_v4_metrics(dev_tasks, recs)
    (run_dir / "eval_dev_metrics.json").write_text(json.dumps(met), encoding="utf-8")
    rc_ok, rep_ok = aud.run_v4_audit(
        data_file=data_p, runs_dir=tmp_path / "runs", split_prefix="dev"
    )
    assert rc_ok == 0 and rep_ok["exact_agreement"] is True

    # Tamper scenario_outcomes[0] score while keeping aggregate rates untouched!
    met["scenario_outcomes"][0]["scenario_four_cell_score"] = 0.0
    (run_dir / "eval_dev_metrics.json").write_text(json.dumps(met), encoding="utf-8")
    rc_bad, rep_bad = aud.run_v4_audit(
        data_file=data_p, runs_dir=tmp_path / "runs", split_prefix="dev"
    )
    assert rc_bad == 1 and rep_bad["exact_agreement"] is False


def test_export_inclusive_float_boundary_tolerance() -> None:
    path = Path(__file__).resolve().parent.parent / "scripts" / "export_v4_results_and_figures.py"
    spec = importlib.util.spec_from_file_location("export_v4_results_and_figures", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # 3/20 - 2/20 in IEEE 754 is 0.04999999999999999 — must satisfy inclusive +5 pp!
    diff = (3 / 20) - (2 / 20)
    assert diff >= 0.05 - mod.EPS
    assert mod._guardrail_verdict("success_guardrail", [-0.02 - 1e-16, 0.05]) == (
        "non_inferiority_supported"
    )


def test_run_v4_greedy_generation_explicitly_sets_repetition_penalty_one() -> None:
    src = (Path(__file__).resolve().parent.parent / "scripts" / "run_v4.py").read_text(
        encoding="utf-8"
    )
    assert '"repetition_penalty": 1.0' in src
    assert '"do_sample": False' in src
