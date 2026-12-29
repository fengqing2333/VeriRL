from __future__ import annotations

import json
from pathlib import Path

import pytest

from verirl.compare import compare_runs, render_compare_markdown, write_compare_report
from verirl.schema import RolloutRecord, dump_rollouts


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _make_sample_rollouts() -> list[RolloutRecord]:
    # 2 groups: g0 is effective contrast, g1 is all-wrong with aux variance
    return [
        RolloutRecord(
            step=0,
            prompt_id="p0",
            group_id="g0",
            completion_id="c0",
            prompt="u0",
            completion="ok",
            completion_tokens=20,
            task_reward=1.0,
            aux_rewards={"format": 0.2},
            total_reward=1.2,
            action_type="call",
            error_tag="none",
            eval_success=True,
            kl_mean=0.05,
        ),
        RolloutRecord(
            step=0,
            prompt_id="p0",
            group_id="g0",
            completion_id="c1",
            prompt="u0",
            completion="bad",
            completion_tokens=20,
            task_reward=0.0,
            aux_rewards={"format": 0.0},
            total_reward=0.0,
            action_type="clarify",
            error_tag="over_clarification",
            eval_success=False,
            kl_mean=0.07,
        ),
        RolloutRecord(
            step=0,
            prompt_id="p1",
            group_id="g1",
            completion_id="c0",
            prompt="u1",
            completion="fmt_only",
            completion_tokens=30,
            task_reward=0.0,
            aux_rewards={"format": 0.2},
            total_reward=0.2,
            action_type="clarify",
            error_tag="over_clarification",
            eval_success=False,
            kl_mean=0.04,
        ),
        RolloutRecord(
            step=0,
            prompt_id="p1",
            group_id="g1",
            completion_id="c1",
            prompt="u1",
            completion="raw_bad",
            completion_tokens=30,
            task_reward=0.0,
            aux_rewards={"format": 0.0},
            total_reward=0.0,
            action_type="malformed",
            error_tag="malformed_output",
            eval_success=False,
            kl_mean=0.08,
        ),
    ]


def test_compare_run_directories_with_paired_deltas_and_diagnostics(tmp_path: Path) -> None:
    run_a = tmp_path / "std_grpo"
    run_b = tmp_path / "ca_grpo"

    _write_json(
        run_a / "summary.json",
        {
            "name": "Standard GRPO",
            "algorithm": "grpo",
            "gen_tokens": 12000,
            "gpu_seconds": 85.4,
            "clip_frac_mean": 0.032,
        },
    )
    _write_json(
        run_a / "eval_in_domain.json",
        {
            "end_to_end_success_rate": 0.50,
            "correct_call_rate": 0.50,
            "false_call_rate": 0.25,
            "over_clarification_rate": 0.40,
            "false_refusal_rate": 0.10,
            "group_success_rate": 0.25,
            "counterfactual_flip_rate": 0.15,
        },
    )
    _write_json(
        run_a / "eval_ood.json",
        {
            "end_to_end_success_rate": 0.40,
            "correct_call_rate": 0.35,
            "false_call_rate": 0.30,
            "over_clarification_rate": 0.45,
            "false_refusal_rate": 0.20,
            "group_success_rate": 0.10,
            "counterfactual_flip_rate": 0.20,
        },
    )
    dump_rollouts(_make_sample_rollouts(), run_a / "rollouts.jsonl")
    _write_jsonl(
        run_a / "eval_in_domain_rollouts.jsonl",
        [
            {"prompt_id": "v1", "eval_success": True},
            {"prompt_id": "v2", "eval_success": False},
            {"prompt_id": "v3", "eval_success": True},
            {"prompt_id": "v4", "eval_success": False},
        ],
    )
    _write_jsonl(
        run_a / "eval_ood_rollouts.jsonl",
        [
            {"prompt_id": "o1", "eval_success": False},
            {"prompt_id": "o2", "eval_success": False},
        ],
    )

    _write_json(
        run_b / "summary.json",
        {
            "name": "CA-GRPO",
            "algorithm": "grpo",
            "gen_tokens": 11800,
            "gpu_seconds": 86.2,
            "kl_mean": 0.025,
            "clip_frac_mean": 0.015,
            "aux_advantage_ratio": 0.0,
            "all_wrong_aux_var_groups_pct": 10.0,
            "effective_groups_pct": 60.0,
        },
    )
    _write_json(
        run_b / "eval_in_domain.json",
        {
            "end_to_end_success_rate": 0.75,
            "correct_call_rate": 0.80,
            "false_call_rate": 0.10,
            "over_clarification_rate": 0.15,
            "false_refusal_rate": 0.05,
            "group_success_rate": 0.50,
            "counterfactual_flip_rate": 0.05,
        },
    )
    _write_json(
        run_b / "eval_ood.json",
        {
            "end_to_end_success_rate": 0.65,
            "correct_call_rate": 0.60,
            "false_call_rate": 0.15,
            "over_clarification_rate": 0.25,
            "false_refusal_rate": 0.15,
            "group_success_rate": 0.35,
            "counterfactual_flip_rate": 0.10,
        },
    )
    _write_jsonl(
        run_b / "eval_in_domain_rollouts.jsonl",
        [
            {"prompt_id": "v1", "eval_success": True},   # tie (both pass)
            {"prompt_id": "v2", "eval_success": True},   # win
            {"prompt_id": "v3", "eval_success": False},  # loss
            {"prompt_id": "v4", "eval_success": True},   # win
        ],
    )
    _write_jsonl(
        run_b / "eval_ood_rollouts.jsonl",
        [
            {"prompt_id": "o1", "eval_success": True},   # win
            {"prompt_id": "o2", "eval_success": False},  # tie (both fail)
        ],
    )

    report = compare_runs([run_a, run_b])
    assert report.baseline_name == "Standard GRPO"
    assert len(report.runs) == 2

    a_entry, b_entry = report.runs
    assert a_entry.gen_tokens == 12000
    assert a_entry.gpu_seconds == pytest.approx(85.4)
    assert a_entry.in_domain_success_rate == pytest.approx(0.50)
    assert a_entry.ood_success_rate == pytest.approx(0.40)
    assert a_entry.aux_advantage_ratio == pytest.approx(0.50)
    assert a_entry.all_wrong_aux_var_groups_pct == pytest.approx(50.0)
    assert a_entry.effective_groups_pct == pytest.approx(50.0)
    assert a_entry.kl_mean == pytest.approx(0.06)
    assert a_entry.clip_frac_mean == pytest.approx(0.032)

    assert b_entry.name == "CA-GRPO"
    assert b_entry.aux_advantage_ratio == pytest.approx(0.0)
    assert b_entry.ood_correct_call_rate == pytest.approx(0.60)

    # Check paired win/tie/loss deltas
    assert len(report.paired_deltas) == 2
    d_in = next(d for d in report.paired_deltas if d.split == "in_domain")
    assert d_in.shared_prompts == 4
    assert d_in.wins == 2
    assert d_in.losses == 1
    assert d_in.ties == 1
    assert d_in.both_pass == 1
    assert d_in.both_fail == 0
    assert d_in.net_gain == 1
    assert d_in.delta_success_rate == pytest.approx(0.25)

    d_ood = next(d for d in report.paired_deltas if d.split == "ood")
    assert d_ood.shared_prompts == 2
    assert d_ood.wins == 1
    assert d_ood.losses == 0
    assert d_ood.both_fail == 1
    assert d_ood.delta_success_rate == pytest.approx(0.50)

    md_path = tmp_path / "compare.md"
    json_path = tmp_path / "compare.json"
    md = write_compare_report(report, md_path=md_path, json_path=json_path)
    assert "# VeriRL Multi-Run Comparison Report" in md
    assert "Paired Win / Tie / Loss vs Baseline" in md
    assert "RL Diagnostics & Optimization Health" in md
    assert md_path.exists() and json_path.exists()

    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(parsed["runs"]) == 2
    assert len(parsed["paired_deltas"]) == 2


def test_compare_direct_json_and_jsonl_files(tmp_path: Path) -> None:
    json_a = tmp_path / "base.json"
    json_b = tmp_path / "sft.json"
    _write_json(
        json_a,
        {
            "gen_tokens": 0,
            "gpu_seconds": 5.0,
            "eval_in_domain": {
                "end_to_end_success_rate": 0.25,
                "correct_call_rate": 0.2,
                "false_call_rate": 0.3,
                "over_clarification_rate": 0.4,
                "false_refusal_rate": 0.4,
                "group_success_rate": 0.0,
                "counterfactual_flip_rate": 0.5,
            },
            "per_prompt_in_domain": {"p1": False, "p2": True},
        },
    )
    _write_json(
        json_b,
        {
            "gen_tokens": 0,
            "gpu_seconds": 25.0,
            "eval_in_domain": {
                "end_to_end_success_rate": 0.75,
                "correct_call_rate": 0.8,
                "false_call_rate": 0.1,
                "over_clarification_rate": 0.1,
                "false_refusal_rate": 0.1,
                "group_success_rate": 0.5,
                "counterfactual_flip_rate": 0.1,
            },
            "per_prompt_in_domain": {"p1": True, "p2": True},
        },
    )

    report = compare_runs([json_a, json_b], names=["Base", "SFT"])
    assert [r.name for r in report.runs] == ["Base", "SFT"]
    assert report.paired_deltas[0].wins == 1
    assert report.paired_deltas[0].losses == 0
    md = render_compare_markdown(report)
    assert "| Base |" in md and "| SFT |" in md

    # Direct rollouts JSONL comparison
    rollout_file = tmp_path / "direct.jsonl"
    dump_rollouts(_make_sample_rollouts(), rollout_file)
    roll_report = compare_runs([rollout_file])
    assert roll_report.runs[0].gen_tokens == 100
    assert roll_report.runs[0].aux_advantage_ratio == pytest.approx(0.5)


def test_compare_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="At least one run"):
        compare_runs([])
    with pytest.raises(FileNotFoundError):
        compare_runs([tmp_path / "missing_run"])
    existing = tmp_path / "r.json"
    _write_json(existing, {"end_to_end_success_rate": 0.5})
    with pytest.raises(ValueError, match="Length of names"):
        compare_runs([existing], names=["a", "b"])
