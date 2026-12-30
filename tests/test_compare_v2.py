from __future__ import annotations

import math

import pytest

from verirl.compare import (
    compute_v2_1_extended_multiseed_stats,
    compute_v2_multiseed_paired_analysis,
    validate_predictions_against_tasks,
)
from verirl.data import compute_split_digest, generate_tool_use_v2_splits
from verirl.verifiers import PredictionRecord


def _make_gold_preds(tasks: list[object]) -> list[PredictionRecord]:
    return [
        PredictionRecord(
            prompt_id=ex.prompt_id,
            completion=str(ex.metadata["gold_completion"]),
            metadata={"prompt": ex.prompt, "expected_action": ex.expected_action},
        )
        for ex in tasks
    ]


def _make_over_clarify_preds(tasks: list[object]) -> list[PredictionRecord]:
    preds: list[PredictionRecord] = []
    for ex in tasks:
        if ex.expected_action == "call":
            comp = "<clarify>Could you confirm all parameters first?</clarify>"
        else:
            comp = str(ex.metadata["gold_completion"])
        preds.append(
            PredictionRecord(
                prompt_id=ex.prompt_id,
                completion=comp,
                metadata={"prompt": ex.prompt, "expected_action": ex.expected_action},
            )
        )
    return preds


def test_validate_predictions_rejects_missing_duplicate_digest_and_content_mismatch() -> None:
    bundle = generate_tool_use_v2_splits(
        seed=42,
        train_groups=24,
        dev_groups=24,
        id_test_groups=24,
        ood_groups=16,
    )
    tasks = bundle.splits["dev"]
    digest = compute_split_digest(tasks)
    preds = _make_gold_preds(tasks)

    # Valid case succeeds
    aligned = validate_predictions_against_tasks(
        tasks, preds, expected_split_digest=digest, recorded_split_digest=digest
    )
    assert len(aligned) == len(tasks)

    # Missing prompt rejected
    with pytest.raises(ValueError, match="Missing 1 prediction"):
        validate_predictions_against_tasks(tasks, preds[:-1])

    # Duplicate prompt rejected
    with pytest.raises(ValueError, match="Duplicate prompt_id"):
        validate_predictions_against_tasks(tasks, [*preds, preds[0]])

    # Digest mismatch rejected
    with pytest.raises(ValueError, match="digest"):
        validate_predictions_against_tasks(tasks, preds, recorded_split_digest="0" * 64)

    # Same prompt_id with different prompt content rejected
    bad_content = list(preds)
    bad_content[0] = PredictionRecord(
        prompt_id=preds[0].prompt_id,
        completion=preds[0].completion,
        metadata={"prompt": "TAMPERED PROMPT TEXT", "expected_action": tasks[0].expected_action},
    )
    with pytest.raises(ValueError, match="Content mismatch"):
        validate_predictions_against_tasks(tasks, bad_content)

    # Missing required content fingerprint/metadata rejected by default
    no_meta = list(preds)
    no_meta[0] = PredictionRecord(prompt_id=preds[0].prompt_id, completion=preds[0].completion)
    with pytest.raises(ValueError, match="Missing required content fingerprint"):
        validate_predictions_against_tasks(tasks, no_meta)


def test_false_call_rate_win_polarity_counts_fewer_false_calls_as_wins() -> None:
    bundle = generate_tool_use_v2_splits(
        seed=42,
        train_groups=24,
        dev_groups=24,
        id_test_groups=24,
        ood_groups=16,
    )
    ood = bundle.splits["ood_test"]
    gold = _make_gold_preds(ood)
    # Construct a baseline that commits false calls on all clarify prompts
    false_caller = []
    for ex in ood:
        if ex.expected_action == "clarify":
            t_name = ex.tools[0]["function"]["name"]
            comp = f'<tool_call>{{"name": "{t_name}", "arguments": {{}}}}</tool_call>'
        else:
            comp = str(ex.metadata["gold_completion"])
        false_caller.append(
            PredictionRecord(
                prompt_id=ex.prompt_id,
                completion=comp,
                metadata={"prompt": ex.prompt, "expected_action": ex.expected_action},
            )
        )
    res = compute_v2_multiseed_paired_analysis(
        ood,
        {"BASE": {17: false_caller}, "CLEAN": {17: gold}},
        seeds=[17],
        arm_order=["BASE", "CLEAN"],
        pairwise_contrasts=(("CLEAN - BASE", "CLEAN", "BASE"),),
        interaction_quad=None,
        num_bootstrap=200,
        split_name="ood_test",
    )
    fc = next(c for c in res["pairwise_contrasts"] if c["metric"] == "false_call_rate")
    assert fc["point_estimate"] < 0.0
    assert fc["pooled_wins"] > 0
    assert fc["pooled_losses"] == 0
    assert "per_prompt_strict_success" in res


def test_v2_multiseed_paired_bootstrap_exact_math_and_verdicts() -> None:
    bundle = generate_tool_use_v2_splits(
        seed=42,
        train_groups=24,
        dev_groups=24,
        id_test_groups=24,
        ood_groups=24,
    )
    ood = bundle.splits["ood_test"]
    gold = _make_gold_preds(ood)
    over_cl = _make_over_clarify_preds(ood)

    # Construct 3 seeds where SFT & D get 100% and A collapses all 48 call prompts to clarify (0%)
    # B gets 100%, C gets 0% call -> (D-C)-(B-A) = (1-0)-(1-0) = 0.0 exactly
    arm_preds = {
        "SFT": {17: gold, 29: gold, 53: gold},
        "A": {17: over_cl, 29: over_cl, 53: over_cl},
        "B": {17: gold, 29: gold, 53: gold},
        "C": {17: over_cl, 29: over_cl, 53: over_cl},
        "D": {17: gold, 29: gold, 53: gold},
        "E": {17: gold, 29: gold, 53: gold},
        "F": {17: gold, 29: gold, 53: gold},
    }

    res = compute_v2_multiseed_paired_analysis(
        ood,
        arm_preds,
        seeds=[17, 29, 53],
        arm_order=["SFT", "A", "B", "C", "D", "E", "F"],
        num_bootstrap=500,
        bootstrap_seed=2026,
        split_name="ood_test",
    )

    assert res["num_prompts"] == 120
    assert res["num_scenarios"] == 24
    assert res["arm_summaries"]["A"]["correct_call_rate"]["per_seed_denominator"] == 48
    assert res["arm_summaries"]["A"]["false_call_rate"]["per_seed_denominator"] == 72
    assert res["arm_summaries"]["A"]["correct_call_rate"]["mean_rate"] == 0.0
    assert res["arm_summaries"]["D"]["correct_call_rate"]["mean_rate"] == 1.0

    by_key = {
        (c["contrast_name"], c["metric"]): c for c in res["pairwise_contrasts"]
    }
    d_vs_a_cc = by_key[("D - A", "correct_call_rate")]
    assert math.isclose(d_vs_a_cc["point_estimate"], 1.0)
    assert math.isclose(d_vs_a_cc["ci_low"], 1.0)
    assert math.isclose(d_vs_a_cc["ci_high"], 1.0)
    assert d_vs_a_cc["pooled_wins"] == 48 * 3
    assert d_vs_a_cc["verdict"] == "supported"

    d_vs_sft_fc = by_key[("D - SFT", "false_call_rate")]
    assert math.isclose(d_vs_sft_fc["point_estimate"], 0.0)
    assert d_vs_sft_fc["verdict"] == "insufficient_evidence"

    d_vs_sft_cc = by_key[("D - SFT", "correct_call_rate")]
    assert d_vs_sft_cc["verdict"] == "supported"  # 0.0 >= -0.05

    int_by_m = {x["metric"]: x for x in res["interactions"]}
    assert math.isclose(int_by_m["correct_call_rate"]["point_estimate"], 0.0)


def test_v2_1_extended_multiseed_variance_decomposition_and_hierarchical_boot() -> None:
    bundle = generate_tool_use_v2_splits(
        seed=42,
        train_groups=24,
        dev_groups=24,
        id_test_groups=24,
        ood_groups=24,
        verify=False,
    )
    ood = bundle.splits["ood_test"]
    gold = _make_gold_preds(ood)
    over_cl = _make_over_clarify_preds(ood)

    # Seed 17 & 53: A collapses to over_cl; Seed 29: A matches gold -> non-zero between-seed std!
    arm_preds = {
        "SFT": {17: gold, 29: gold, 53: gold},
        "A": {17: over_cl, 29: gold, 53: over_cl},
        "D": {17: gold, 29: gold, 53: gold},
    }
    ext = compute_v2_1_extended_multiseed_stats(
        ood,
        arm_preds,
        seeds=[17, 29, 53],
        arm_order=["SFT", "A", "D"],
        pairwise_contrasts=(("D - A", "D", "A"), ("D - SFT", "D", "SFT")),
        num_bootstrap=400,
        bootstrap_seed=2026,
        split_name="ood_test",
    )
    a_cc = ext["arm_variance_decomposition"]["A"]["correct_call_rate"]
    assert a_cc["seed_std"] > 0.5
    assert a_cc["between_seed_se"] > 0.0
    assert "small_k_hierarchical_caveat" in ext["statistical_limitations"]

    hc_map = {(h["contrast_name"], h["metric"]): h for h in ext["hierarchical_contrasts"]}
    da = hc_map[("D - A", "correct_call_rate")]
    # Hierarchical CI widens relative to fixed-seed scenario CI when seeds disagree strongly
    scen_w = da["scenario_ci95"][1] - da["scenario_ci95"][0]
    hier_w = da["hierarchical_ci95"][1] - da["hierarchical_ci95"][0]
    assert hier_w >= scen_w
