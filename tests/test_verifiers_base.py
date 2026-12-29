from __future__ import annotations

import json
from pathlib import Path

import pytest

from verirl.schema import RolloutValidationError
from verirl.verifiers import (
    EvalResult,
    HeldoutEvaluator,
    TaskExample,
    TrainingVerifier,
    VerifierResult,
    get_evaluator,
    get_verifier,
    list_evaluators,
    list_verifiers,
    load_task_examples,
    register_evaluator,
    register_verifier,
    to_rollout_record,
)


def test_task_example_validation_and_loader(tmp_path: Path) -> None:
    ex = TaskExample(
        prompt_id="p1",
        group_id="g1",
        prompt="Check weather",
        expected_action="call",
        tools=[{"type": "function", "function": {"name": "get_weather"}}],
        expected_call={"name": "get_weather", "arguments": {"city": "NYC"}},
        distractors=["fake_id"],
        counterfactual_pair_id="cf1",
        variant="clean",
        metadata={"synthetic": True},
    )
    rebuilt = TaskExample.from_dict(ex.to_dict())
    assert rebuilt == ex

    with pytest.raises(AttributeError):
        ex.prompt_id = "other"  # type: ignore[misc]

    tasks_file = tmp_path / "tasks.jsonl"
    tasks_file.write_text(f"{json.dumps(ex.to_dict())}\n", encoding="utf-8")
    assert load_task_examples(tasks_file) == [ex]

    dup_file = tmp_path / "dup_tasks.jsonl"
    dup_file.write_text(
        f"{json.dumps(ex.to_dict())}\n{json.dumps(ex.to_dict())}\n",
        encoding="utf-8",
    )
    with pytest.raises(RolloutValidationError, match="Duplicate prompt_id"):
        load_task_examples(dup_file)

    bad_file = tmp_path / "bad_tasks.jsonl"
    bad_file.write_text('{"prompt_id": "p1"}\n', encoding="utf-8")
    with pytest.raises(RolloutValidationError, match="Line 1:"):
        load_task_examples(bad_file)


def test_verifier_and_eval_result_validation_and_bridge() -> None:
    with pytest.raises(RolloutValidationError, match="Inconsistent 'total_reward'"):
        VerifierResult(
            task_reward=1.0,
            aux_rewards={"format": 0.2},
            total_reward=1.0,
            action_type="call",
            error_tag="none",
        )

    with pytest.raises(RolloutValidationError, match="bool"):
        EvalResult(
            success=1,  # type: ignore[arg-type]
            predicted_action="call",
            expected_action="call",
            failure_category="none",
        )

    ex = TaskExample(
        prompt_id="p1",
        group_id="g1",
        prompt="hi",
        expected_action="call",
        counterfactual_pair_id="cf1",
        variant="clean",
    )
    vr = VerifierResult(
        task_reward=1.0,
        aux_rewards={"format": 0.2},
        total_reward=1.2,
        action_type="call",
        error_tag="none",
    )
    er = EvalResult(
        success=False,
        predicted_action="call",
        expected_action="call",
        failure_category="copied_distractor",
        copied_distractor=True,
    )
    rollout = to_rollout_record(
        ex,
        "<tool_call>{}</tool_call>",
        vr,
        er,
        step=2,
        completion_id="c1",
        completion_tokens=10,
    )
    assert rollout.step == 2
    assert rollout.eval_success is False
    assert rollout.total_reward == 1.2
    assert rollout.metadata["failure_category"] == "copied_distractor"
    assert rollout.metadata["copied_distractor"] is True


def test_registry_register_and_lookup() -> None:
    assert "tool_use" in list_verifiers()
    assert "tool_use" in list_evaluators()

    class DummyVerifier(TrainingVerifier):
        name = "dummy_v02_test"

        def score(self, example: TaskExample, completion: str) -> VerifierResult:
            del example, completion
            return VerifierResult(1.0, {}, 1.0, "call", "none")

    class DummyEvaluator(HeldoutEvaluator):
        name = "dummy_v02_test"

        def evaluate(self, example: TaskExample, completion: str) -> EvalResult:
            del example, completion
            return EvalResult(True, "call", "call", "none")

    register_verifier("dummy_v02_test", DummyVerifier)
    register_evaluator("dummy_v02_test", DummyEvaluator)
    assert isinstance(get_verifier("dummy_v02_test"), DummyVerifier)
    assert isinstance(get_evaluator("dummy_v02_test"), DummyEvaluator)

    with pytest.raises(KeyError, match="Unknown verifier"):
        get_verifier("nonexistent_verifier_xyz")
    with pytest.raises(KeyError, match="Unknown evaluator"):
        get_evaluator("nonexistent_evaluator_xyz")
