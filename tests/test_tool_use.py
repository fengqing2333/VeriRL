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

