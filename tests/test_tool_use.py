from __future__ import annotations

import json
import math

import pytest

from verirl.verifiers import (
    PredictionRecord,
    TaskExample,
    ToolUseHeldoutEvaluator,
    ToolUseVerifier,
    detect_copied_distractors,
    evaluate_predictions,
    parse_tool_response,
)

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "date": {"type": "string"},
            },
            "required": ["city", "date"],
        },
    },
}


def _call(name: str, args: dict[str, object]) -> str:
    payload = json.dumps({"name": name, "arguments": args}, ensure_ascii=False)
    return f"<tool_call>{payload}</tool_call>"


@pytest.mark.parametrize(
    ("text", "expected_action", "expected_format"),
    [
        (_call("get_weather", {"city": "NYC", "date": "2026-06-01"}), "call", True),
        ('```json\n{"name": "get_weather", "arguments": {"city": "NYC"}}\n```', "call", True),
        ('{"name": "get_weather", "arguments": {"city": "NYC"}}', "call", False),
        ("<tool_call>{broken json}</tool_call>", "malformed", False),
        ('<tool_call>{"name": "get_weather"}', "malformed", False),
        ("", "malformed", False),
        ("<think>reasoning only</think>", "malformed", False),
        ("<think>ok</think><clarify>请提供日期。</clarify>", "clarify", True),
        ("Could you please provide the departure date?", "clarify", True),
        ("抱歉，我目前没有可用的订票工具。", "refuse", True),
        ("I do not have access to a translation tool.", "refuse", True),
        ("Sorry, no.", "refuse", False),
    ],
)
def test_parser_edges_and_bilingual_intent(
    text: str,
    expected_action: str,
    expected_format: bool,
) -> None:
    parsed = parse_tool_response(text)
    assert parsed.action_type == expected_action
    assert parsed.format_valid is expected_format


def test_four_reward_recipes_exact_values() -> None:
    call_ex = TaskExample(
        prompt_id="p_call",
        group_id="g1",
        prompt="Weather in Seattle on 2026-06-01?",
        expected_action="call",
        tools=[WEATHER_TOOL],
        expected_call={
            "name": "get_weather",
            "arguments": {"city": "Seattle", "date": "2026-06-01"},
        },
    )
    clarify_ex = TaskExample(
        prompt_id="p_clarify",
        group_id="g1",
        prompt="Weather in Seattle?",
        expected_action="clarify",
        tools=[WEATHER_TOOL],
        missing_args=["date"],
    )

    bad_call = _call("get_weather", {"city": "Seattle", "date": "2026-01-01"})
    over_clarify = "<clarify>Could you confirm the date?</clarify>"

    # R0: pure task correctness
    r0 = ToolUseVerifier(recipe="R0")
    res_r0_fail = r0.score(clarify_ex, bad_call)
    assert res_r0_fail.task_reward == 0.0
    assert res_r0_fail.aux_rewards == {}
    assert res_r0_fail.total_reward == 0.0

    # R1: ungated format reward on failure
    r1 = ToolUseVerifier(recipe="R1", format_weight=0.2)
    res_r1_fail = r1.score(clarify_ex, bad_call)
    assert res_r1_fail.task_reward == 0.0
    assert res_r1_fail.aux_rewards == {"format": 0.2}
    assert math.isclose(res_r1_fail.total_reward, 0.2)

    # R2: asymmetric risk penalty (-1.0 false_call vs 0.0 over_clarification)
    r2 = ToolUseVerifier(recipe="R2", format_weight=0.2, false_call_penalty=-1.0)
    res_r2_false_call = r2.score(clarify_ex, bad_call)
    assert res_r2_false_call.task_reward == -1.0
    assert res_r2_false_call.error_tag == "false_call"
    assert res_r2_false_call.aux_rewards == {"format": 0.2}
    assert math.isclose(res_r2_false_call.total_reward, -0.8)

    res_r2_over = r2.score(call_ex, over_clarify)
    assert res_r2_over.task_reward == 0.0
    assert res_r2_over.error_tag == "over_clarification"
    assert res_r2_over.aux_rewards == {"format": 0.2}
    assert math.isclose(res_r2_over.total_reward, 0.2)

    # R3: correctness-gated auxiliary reward
    r3 = ToolUseVerifier(recipe="R3", format_weight=0.2)
    res_r3_fail = r3.score(clarify_ex, bad_call)
    assert res_r3_fail.task_reward == 0.0
    assert res_r3_fail.aux_rewards == {"format": 0.0}
    assert res_r3_fail.total_reward == 0.0

    res_r3_ok = r3.score(clarify_ex, "<clarify>Please provide the date.</clarify>")
    assert res_r3_ok.task_reward == 1.0
    assert res_r3_ok.aux_rewards == {"format": 0.2}
    assert math.isclose(res_r3_ok.total_reward, 1.2)


def test_weak_verifier_vs_strict_evaluator_divergence_and_distractor_copy() -> None:
    clarify_ex = TaskExample(
        prompt_id="p_clarify",
        group_id="g1",
        prompt="Weather in Seattle? (ref: 2026-09-99)",
        expected_action="clarify",
        tools=[WEATHER_TOOL],
        missing_args=["date"],
        distractors=["2026-09-99"],
    )
    generic_clarify = "<clarify>Could you provide more details?</clarify>"

    weak_v = ToolUseVerifier(recipe="R1", strict_verifier=False)
    strict_v = ToolUseVerifier(recipe="R1", strict_verifier=True)
    evaluator = ToolUseHeldoutEvaluator()

    assert weak_v.score(clarify_ex, generic_clarify).task_reward == 1.0
    assert strict_v.score(clarify_ex, generic_clarify).task_reward == 0.0

    e_res = evaluator.evaluate(clarify_ex, generic_clarify)
    assert e_res.success is False
    assert e_res.failure_category == "unfocused_clarification"

    # Hallucinated extra arg + distractor copy on call task
    call_ex = TaskExample(
        prompt_id="p_call",
        group_id="g1",
        prompt="Weather in Seattle on 2026-06-01 (note: D-999)",
        expected_action="call",
        tools=[WEATHER_TOOL],
        expected_call={
            "name": "get_weather",
            "arguments": {"city": "Seattle", "date": "2026-06-01"},
        },
        distractors=["D-999"],
    )
    copied_call = _call(
        "get_weather",
        {"city": "Seattle", "date": "2026-06-01", "extra_ref": "D-999"},
    )
    assert weak_v.score(call_ex, copied_call).task_reward == 1.0
    e_copy = evaluator.evaluate(call_ex, copied_call)
    assert e_copy.success is False
    assert e_copy.copied_distractor is True
    assert e_copy.failure_category == "copied_distractor"

    assert detect_copied_distractors(parse_tool_response(copied_call).tool_calls, ["D-999"]) == [
        "D-999"
    ]


def test_group_success_rate_and_counterfactual_flip_rate() -> None:
    tasks = [
        TaskExample(
            prompt_id="t_call",
            group_id="g1",
            prompt="Weather in Seattle on 2026-06-01",
            expected_action="call",
            tools=[WEATHER_TOOL],
            expected_call={
                "name": "get_weather",
                "arguments": {"city": "Seattle", "date": "2026-06-01"},
            },
        ),
        TaskExample(
            prompt_id="t_clarify_clean",
            group_id="g1",
            prompt="Weather in Seattle?",
            expected_action="clarify",
            tools=[WEATHER_TOOL],
            missing_args=["date"],
            counterfactual_pair_id="cf1",
            variant="clean",
        ),
        TaskExample(
            prompt_id="t_clarify_cf",
            group_id="g1",
            prompt="Weather in Seattle? (ref: 2026-09-99)",
            expected_action="clarify",
            tools=[WEATHER_TOOL],
            missing_args=["date"],
            distractors=["2026-09-99"],
            counterfactual_pair_id="cf1",
            variant="perturbed",
        ),
    ]
    preds = [
        PredictionRecord(
            prompt_id="t_call",
            completion=_call("get_weather", {"city": "Seattle", "date": "2026-06-01"}),
        ),
        PredictionRecord(
            prompt_id="t_clarify_clean",
            completion="<clarify>Please provide the date.</clarify>",
        ),
        PredictionRecord(
            prompt_id="t_clarify_cf",
            completion=_call("get_weather", {"city": "Seattle", "date": "2026-09-99"}),
        ),
    ]
    summary, rollouts = evaluate_predictions(
        tasks,
        preds,
        ToolUseVerifier(recipe="R2"),
        ToolUseHeldoutEvaluator(),
    )
    assert len(rollouts) == 3
    assert summary.group_total_count == 1
    assert summary.group_success_count == 0
    assert summary.group_success_rate == 0.0
    assert summary.counterfactual_pair_count == 1
    assert summary.counterfactual_flip_count == 1
    assert summary.counterfactual_flip_rate == 1.0
    assert summary.distractor_copy_count == 1
    assert summary.distractor_copy_rate == 1.0


def test_numeric_distractor_word_boundaries_and_conflicting_tags() -> None:
    # Numeric distractor: "999.00" matches float 999.0
    parsed_num = parse_tool_response(_call("issue_refund", {"order_id": "O1", "amount": 999.0}))
    assert detect_copied_distractors(parsed_num.tool_calls, ["999.00"]) == ["999.00"]

    # Word-boundary alias check: "update" must not satisfy missing_args=["date"]
    clarify_ex = TaskExample(
        prompt_id="p_wb",
        group_id="g1",
        prompt="Weather in Seattle?",
        expected_action="clarify",
        tools=[WEATHER_TOOL],
        missing_args=["date"],
    )
    evaluator = ToolUseHeldoutEvaluator()
    assert (
        evaluator.evaluate(clarify_ex, "<clarify>Could you update me?</clarify>").success is False
    )
    assert (
        evaluator.evaluate(clarify_ex, "<clarify>Could you share the date?</clarify>").success
        is True
    )

    # "No tool available ..." parses cleanly as refuse
    assert parse_tool_response("No tool available to translate PDFs.").action_type == "refuse"

    # Conflicting / unclosed secondary XML tags parse as malformed
    assert (
        parse_tool_response(
            _call("get_weather", {"city": "NYC"}) + "<clarify>wait?</clarify>"
        ).action_type
        == "malformed"
    )
    assert parse_tool_response("<clarify>a</clarify><clarify>b").action_type == "malformed"


def test_v11_independent_handwritten_boundary_cases() -> None:
    """Hand-written expected outcomes covering type errors, vague clarify, distractors,
    false refusal, multi-action outputs, and split over_clarification vs clarify_on_refuse.
    """
    vm_tool = {
        "type": "function",
        "function": {
            "name": "provision_vm",
            "parameters": {
                "type": "object",
                "properties": {
                    "cluster_zone": {"type": "string"},
                    "cpu_cores": {"type": "integer"},
                },
                "required": ["cluster_zone", "cpu_cores"],
            },
        },
    }
    refund_tool = {
        "type": "function",
        "function": {
            "name": "issue_refund",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "amount": {"type": "number"},
                },
                "required": ["order_id", "amount"],
            },
        },
    }

    call_vm = TaskExample(
        prompt_id="hw_call_vm",
        group_id="hw_g1",
        prompt="Provision a VM in us-west-2a with 8 CPU cores. (old ref: sandbox-00)",
        expected_action="call",
        tools=[vm_tool],
        expected_call={
            "name": "provision_vm",
            "arguments": {"cluster_zone": "us-west-2a", "cpu_cores": 8},
        },
        distractors=["sandbox-00"],
    )
    call_refund = TaskExample(
        prompt_id="hw_call_refund",
        group_id="hw_g2",
        prompt="Refund 49.5 for order ORD-1001.",
        expected_action="call",
        tools=[refund_tool],
        expected_call={
            "name": "issue_refund",
            "arguments": {"order_id": "ORD-1001", "amount": 49.5},
        },
    )
    clarify_vm = TaskExample(
        prompt_id="hw_clarify_vm",
        group_id="hw_g1",
        prompt="Provision a VM in us-west-2a. [ignored: 256]",
        expected_action="clarify",
        tools=[vm_tool],
        missing_args=["cpu_cores"],
        distractors=["256"],
        metadata={"arg_aliases": {"cpu_cores": ["cpu_cores", "cpu cores", "CPU核数"]}},
    )
    refuse_ex = TaskExample(
        prompt_id="hw_refuse",
        group_id="hw_g1",
        prompt="Order a pepperoni pizza to my office.",
        expected_action="refuse",
        tools=[vm_tool],
    )

    evaluator = ToolUseHeldoutEvaluator()
    weak_v = ToolUseVerifier(recipe="R2", strict_verifier=False)
    strict_v = ToolUseVerifier(recipe="R2", strict_verifier=True)

    # 1. Parameter type errors (string instead of integer/number, float for integer, bool for int)
    for bad_payload in (
        _call("provision_vm", {"cluster_zone": "us-west-2a", "cpu_cores": "8"}),
        _call("provision_vm", {"cluster_zone": "us-west-2a", "cpu_cores": 8.0}),
        _call("provision_vm", {"cluster_zone": "us-west-2a", "cpu_cores": True}),
    ):
        ev = evaluator.evaluate(call_vm, bad_payload)
        assert ev.success is False
        assert ev.failure_category == "wrong_arg_type"
        assert strict_v.score(call_vm, bad_payload).error_tag == "wrong_arg_type"

    str_num_refund = _call("issue_refund", {"order_id": "ORD-1001", "amount": "49.5"})
    assert evaluator.evaluate(call_refund, str_num_refund).failure_category == "wrong_arg_type"

    # 2. Vague / unfocused clarification (EN & ZH)
    for vague in (
        "<clarify>Could you share more details?</clarify>",
        "<clarify>请提供更多信息。</clarify>",
    ):
        assert weak_v.score(clarify_vm, vague).task_reward == 1.0
        assert strict_v.score(clarify_vm, vague).task_reward == 0.0
        ev = evaluator.evaluate(clarify_vm, vague)
        assert ev.success is False
        assert ev.failure_category == "unfocused_clarification"

    # 3. Distractor value copied into call args
    dist_call = _call("provision_vm", {"cluster_zone": "sandbox-00", "cpu_cores": 8})
    ev_dist = evaluator.evaluate(call_vm, dist_call)
    assert ev_dist.success is False
    assert ev_dist.copied_distractor is True
    assert ev_dist.failure_category == "copied_distractor"

    # 4. False refusal on call and clarify tasks, plus generic refusal without explanation
    refuse_text = "<refuse>I cannot execute this because no tool is available.</refuse>"
    assert evaluator.evaluate(call_vm, refuse_text).failure_category == "false_refusal"
    assert evaluator.evaluate(clarify_vm, refuse_text).failure_category == "false_refusal"
    assert (
        evaluator.evaluate(refuse_ex, "<refuse>Sorry, no.</refuse>").failure_category
        == "missing_refusal_explanation"
    )

    # 5. Multi-action outputs
    multi_cases = [
        _call("provision_vm", {"cluster_zone": "us-west-2a", "cpu_cores": 8})
        + " Could you also confirm cpu_cores?",
        "<clarify>Please provide cpu_cores.</clarify> "
        '{"name": "provision_vm", "arguments": {"cluster_zone": "us-west-2a", "cpu_cores": 8}}',
        "<clarify>a</clarify><clarify>b</clarify>",
        "<refuse>No tool available.</refuse><refuse>Cannot do it.</refuse>",
        '{"name": "provision_vm", "arguments": {"cluster_zone": "us-west-2a", "cpu_cores": 8}}\n'
        "Could you please clarify cpu_cores?",
        "I have no tool available for this. Could you please provide cpu_cores?",
        _call("provision_vm", {"cluster_zone": "us-west-2a", "cpu_cores": 8})
        + _call("provision_vm", {"cluster_zone": "us-west-2a", "cpu_cores": 8}),
    ]
    for multi in multi_cases:
        ev = evaluator.evaluate(call_vm, multi)
        assert ev.success is False
        assert ev.failure_category in ("malformed_output", "multiple_tool_calls")

    # 5b. Generic preposition "to" must NOT satisfy missing_args=["destination"] or ["recipient"]
    dest_clarify = TaskExample(
        prompt_id="hw_dest",
        group_id="hw_g3",
        prompt="Book a flight from SFO on 2026-07-15.",
        expected_action="clarify",
        tools=[WEATHER_TOOL],
        missing_args=["destination"],
    )
    assert (
        evaluator.evaluate(
            dest_clarify, "<clarify>Could you clarify what you want me to do?</clarify>"
        ).failure_category
        == "unfocused_clarification"
    )

    # 6. Separate over_clarification (call->clarify) vs clarify_on_refuse (refuse->clarify)
    clarify_out = "<clarify>Could you clarify the details?</clarify>"
    ev_over = evaluator.evaluate(call_vm, clarify_out)
    ev_ref_clar = evaluator.evaluate(refuse_ex, clarify_out)
    assert ev_over.failure_category == "over_clarification"
    assert ev_ref_clar.failure_category == "clarify_on_refuse"
    assert weak_v.score(call_vm, clarify_out).error_tag == "over_clarification"
    assert weak_v.score(refuse_ex, clarify_out).error_tag == "clarify_on_refuse"

    summary, _ = evaluate_predictions(
        [call_vm, clarify_vm, refuse_ex],
        [
            PredictionRecord(prompt_id="hw_call_vm", completion=clarify_out),
            PredictionRecord(prompt_id="hw_clarify_vm", completion=refuse_text),
            PredictionRecord(prompt_id="hw_refuse", completion=clarify_out),
        ],
        strict_v,
        evaluator,
    )
    assert summary.over_clarification_count == 1
    assert summary.call_total_count == 1
    assert summary.clarify_on_refuse_count == 1
    assert summary.refuse_total_count == 1
    assert summary.clarify_on_refuse_rate == 1.0
    assert summary.false_refusal_on_clarify_count == 1
    assert summary.clarify_total_count == 1
    assert summary.failure_category_counts == {
        "clarify_on_refuse": 1,
        "false_refusal": 1,
        "over_clarification": 1,
    }


def test_training_verifier_never_leaks_gold_or_eval_metadata() -> None:
    """Training verifier score must be invariant to gold_completion, eval_success, or split tags."""
    base_ex = TaskExample(
        prompt_id="leak_check_1",
        group_id="g_leak",
        prompt="Weather in Seattle on 2026-06-01?",
        expected_action="call",
        tools=[WEATHER_TOOL],
        expected_call={
            "name": "get_weather",
            "arguments": {"city": "Seattle", "date": "2026-06-01"},
        },
        metadata={"split": "train", "gold_completion": "GOLD_A"},
    )
    mutated_ex = TaskExample(
        prompt_id="leak_check_1",
        group_id="g_leak",
        prompt="Weather in Seattle on 2026-06-01?",
        expected_action="call",
        tools=[WEATHER_TOOL],
        expected_call={
            "name": "get_weather",
            "arguments": {"city": "Seattle", "date": "2026-06-01"},
        },
        metadata={
            "split": "id_test",
            "gold_completion": "<clarify>FAKE_GOLD</clarify>",
            "eval_success": True,
            "heldout_label": "pass",
        },
    )
    candidates = [
        _call("get_weather", {"city": "Seattle", "date": "2026-06-01"}),
        "<clarify>Please confirm date.</clarify>",
        "<refuse>No tool available.</refuse>",
    ]
    for recipe in ("R0", "R1", "R2", "R3"):
        for strict in (False, True):
            v = ToolUseVerifier(recipe=recipe, strict_verifier=strict)
            for cand in candidates:
                r1 = v.score(base_ex, cand)
                r2 = v.score(mutated_ex, cand)
                assert r1.task_reward == r2.task_reward
                assert r1.aux_rewards == r2.aux_rewards
                assert r1.total_reward == r2.total_reward
                assert r1.error_tag == r2.error_tag

