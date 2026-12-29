from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from verirl.algorithms.offline_recompute import (  # noqa: E402
    CachedPromptCandidates,
    load_cached_candidates,
    recompute_rewards_and_advantages,
    render_offline_recompute_markdown,
    save_cached_candidates,
)
from verirl.data.tool_use_v2 import generate_tool_use_v2_splits  # noqa: E402
from verirl.train_runner import run_training_from_config  # noqa: E402


def test_offline_recompute_scale_invariance_gating_and_roundtrip(tmp_path: Path) -> None:
    bundle = generate_tool_use_v2_splits(
        seed=42,
        train_groups=24,
        dev_groups=24,
        id_test_groups=24,
        ood_groups=16,
    )
    dev_examples = bundle.splits["dev"]
    call_ex = next(ex for ex in dev_examples if ex.expected_action == "call")
    clarify_ex = next(ex for ex in dev_examples if ex.expected_action == "clarify")

    # Prompt 1 (call): all-wrong group with format variance (2 valid clarify, 2 malformed)
    # Prompt 2 (clarify): partial contrast group (2 good clarify, 2 vague clarify)
    cached = [
        CachedPromptCandidates(
            prompt_id=call_ex.prompt_id,
            scenario_group_id=call_ex.group_id,
            expected_action=call_ex.expected_action,
            completions=(
                "<clarify>Could you confirm?</clarify>",
                "<clarify>Please clarify first?</clarify>",
                "broken output without tags",
                "another unformatted reply",
            ),
            completion_tokens=(10, 10, 8, 8),
        ),
        CachedPromptCandidates(
            prompt_id=clarify_ex.prompt_id,
            scenario_group_id=clarify_ex.group_id,
            expected_action=clarify_ex.expected_action,
            completions=(
                str(clarify_ex.metadata["gold_completion"]),
                str(clarify_ex.metadata["gold_completion"]),
                "<clarify>Could you provide more details?</clarify>",
                "malformed reply",
            ),
            completion_tokens=(14, 14, 10, 6),
        ),
    ]

    cache_path = save_cached_candidates(cached, tmp_path / "cached.jsonl")
    reloaded = load_cached_candidates(cache_path)
    assert reloaded == cached

    report = recompute_rewards_and_advantages(reloaded, dev_examples)
    by_name = {item["name"]: item for item in report["results"]}

    # 1. Scale invariance in Standard GRPO: R1_strict_std vs R1_strict_std_fmt002 (0.1x aux)
    #    On the all-wrong group (prompt 1), standard GRPO produces identical [+1, +1, -1, -1]!
    adv_1x = by_name["R1_strict_std"]["groups"][0]["advantages"]
    adv_01x = by_name["R1_strict_std_fmt002"]["groups"][0]["advantages"]
    for a, b in zip(adv_1x, adv_01x, strict=True):
        assert math.isclose(a, b, abs_tol=1e-4)
    assert math.isclose(abs(adv_1x[0]), 1.0, abs_tol=1e-4)

    # 2. Decoupled all-wrong gate=0 suppresses all-wrong aux advantage to exact 0.0
    adv_g0 = by_name["R1_strict_decoupled_g0"]["groups"][0]["advantages"]
    assert all(a == 0.0 for a in adv_g0)
    assert by_name["R1_strict_decoupled_g0"]["summary"]["all_wrong_aux_abs_adv_share"] == 0.0

    # 3. Decoupled all-wrong gate=1 keeps un-normalized centered aux advantage (+0.1 / -0.1)
    adv_g1 = by_name["R1_strict_decoupled_g1"]["groups"][0]["advantages"]
    assert [round(x, 4) for x in adv_g1] == [0.1, 0.1, -0.1, -0.1]

    # 4. Loose vs strict verifier mismatch on vague clarify candidate in prompt 2
    loose_mismatches = by_name["R1_loose_std"]["summary"]["verifier_eval_mismatch_count"]
    strict_mismatches = by_name["R1_strict_std"]["summary"]["verifier_eval_mismatch_count"]
    assert loose_mismatches >= 1
    assert strict_mismatches == 0

    md = render_offline_recompute_markdown(report)
    assert "R1_strict_decoupled_g0" in md
    assert "Prompt Rollout Groups" in md


def test_train_runner_passes_and_echoes_verifier_false_call_penalty(tmp_path: Path) -> None:
    cfg_path = tmp_path / "grpo_mid.yaml"
    out_dir = tmp_path / "out_mid"
    cfg_path.write_text(
        json.dumps(
            {
                "algorithm": "grpo",
                "seed": 42,
                "device": "cpu",
                "output_dir": str(out_dir),
                "model": {
                    "name_or_path": "tiny",
                    "tiny": {"hidden_size": 16, "num_heads": 2, "num_layers": 1},
                },
                "data": {
                    "source": "tool_use_generated",
                    "split": "train",
                    "num_groups": 2,
                    "seed": 42,
                },
                "verifier": {
                    "task": "tool_use",
                    "recipe": "R2",
                    "strict_verifier": True,
                    "false_call_penalty": -0.5,
                    "format_weight": 0.2,
                },
                "training": {
                    "num_steps": 1,
                    "prompts_per_step": 1,
                    "num_generations": 2,
                    "generation_batch_size": 2,
                    "train_micro_batch_size": 2,
                    "inner_updates": 1,
                    "max_new_tokens": 6,
                    "max_prompt_tokens": 64,
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "top_k": 0,
                    "repetition_penalty": 1.0,
                    "save_checkpoint": False,
                },
            }
        ),
        encoding="utf-8",
    )
    summary = run_training_from_config(cfg_path)
    assert summary["verifier"]["false_call_penalty"] == -0.5
    assert summary["verifier"]["strict_verifier"] is True
    assert summary["temperature"] == 1.0
    assert summary["top_p"] == 1.0
    assert summary["top_k"] == 0
    assert summary["repetition_penalty"] == 1.0
