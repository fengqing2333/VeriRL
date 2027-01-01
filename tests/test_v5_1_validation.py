from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from verirl.diagnostics import (
    AdvantageAuditConfig,
    audit_logged_advantages,
    compute_group_advantages,
    write_advantage_audit,
)
from verirl.schema import RolloutRecord, dump_rollouts, load_rollouts


def _record(completion_id: str, total: float, logged: float | None) -> RolloutRecord:
    return RolloutRecord(
        step=1,
        prompt_id="p1",
        group_id="g1",
        completion_id=completion_id,
        prompt="synthetic prompt",
        completion="synthetic completion",
        completion_tokens=2,
        task_reward=total,
        aux_rewards={},
        total_reward=total,
        action_type="answer",
        error_tag="none",
        logged_advantage=logged,
        group_size=4,
        source_line=int(completion_id[-1]) + 1,
        metadata={"synthetic": True},
    )


def _group(logged: list[float | None] | None = None) -> list[RolloutRecord]:
    totals = [1.0, 0.0, 0.0, 0.0]
    if logged is None:
        logged = compute_group_advantages(totals, eps=0.01, ddof=0)
    return [
        _record(f"c{index}", total, advantage)
        for index, (total, advantage) in enumerate(zip(totals, logged, strict=True))
    ]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"eps": float("nan")}, "eps"),
        ({"eps": float("inf")}, "eps"),
        ({"eps": float("-inf")}, "eps"),
        ({"eps": 0.0}, "eps"),
        ({"eps": -0.1}, "eps"),
        ({"eps": True}, "eps"),
        ({"eps": "0.01"}, "eps"),
        ({"tolerance": float("nan")}, "tolerance"),
        ({"tolerance": float("inf")}, "tolerance"),
        ({"tolerance": -1.0}, "tolerance"),
        ({"tolerance": False}, "tolerance"),
        ({"tolerance": "0.01"}, "tolerance"),
        ({"std_ddof": True}, "std_ddof"),
        ({"std_ddof": 1.0}, "std_ddof"),
        ({"std_ddof": 2}, "std_ddof"),
    ],
)
def test_audit_config_rejects_nonfinite_and_invalid_parameters(
    kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        AdvantageAuditConfig(**kwargs)


def test_audit_config_accepts_exact_zero_tolerance_and_positive_finite_eps() -> None:
    config = AdvantageAuditConfig(eps=0.01, std_ddof=0, tolerance=0.0)
    report = audit_logged_advantages(_group(), config=config)
    assert report.passed is True
    assert report.within_tolerance_groups == 1
    assert report.groups_outside_tolerance == 0


@pytest.mark.parametrize("rewards", [
    [1.0, float("nan")],
    [1.0, float("inf")],
    [1.0, True],
    [1.0, "0.5"],
])
def test_group_advantage_calculation_rejects_invalid_rewards(rewards: list[object]) -> None:
    with pytest.raises(ValueError, match="reward"):
        compute_group_advantages(rewards, eps=0.01)  # type: ignore[arg-type]


@pytest.mark.parametrize("eps", [float("nan"), float("inf"), 0.0, -1.0, True, "0.1"])
def test_group_advantage_calculation_rejects_invalid_eps(eps: object) -> None:
    with pytest.raises(ValueError, match="eps"):
        compute_group_advantages([1.0, 0.0], eps=eps)  # type: ignore[arg-type]


def test_group_advantage_calculation_rejects_unsupported_ddof_and_overflow() -> None:
    with pytest.raises(ValueError, match="ddof"):
        compute_group_advantages([1.0, 0.0], ddof=2)
    with pytest.raises(ValueError, match="ddof"):
        compute_group_advantages([1.0, 0.0], ddof=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="overflow"):
        compute_group_advantages([1.7e308, -1.7e308], eps=0.01, ddof=1)


def test_schema_rejects_nonfinite_and_overflowing_weighted_totals() -> None:
    base = _record("c0", 1.0, 0.0).to_dict()
    for field, value in [
        ("logged_advantage", float("nan")),
        ("total_reward", float("inf")),
        ("task_reward", float("nan")),
        ("completion_tokens", -1),
    ]:
        payload = dict(base)
        payload[field] = value
        with pytest.raises(ValueError):
            RolloutRecord.from_dict(payload)

    payload = dict(base)
    payload.update(
        {
            "task_reward": 1.0e308,
            "aux_rewards": {"style": 1.0e308},
            "aux_weights": {"style": 2.0},
            "total_reward": 1.0e308,
        }
    )
    with pytest.raises(ValueError, match="overflow|finite"):
        RolloutRecord.from_dict(payload)


def test_jsonl_rejects_nonstandard_input_constant_and_dump_rejects_nan(tmp_path: Path) -> None:
    bad_input = tmp_path / "bad.jsonl"
    bad_input.write_text('{"logged_advantage": NaN}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="finite|NaN|Invalid JSON"):
        load_rollouts(bad_input)

    payload = _record("c0", 1.0, 0.0).to_dict()
    payload["metadata"] = {"bad": float("nan")}
    with pytest.raises(ValueError, match="JSON|finite|NaN"):
        dump_rollouts([RolloutRecord.from_dict(payload)], tmp_path / "out.jsonl")


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    return subprocess.run(
        [sys.executable, "-m", "verirl.cli", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )


def test_cli_malformed_numeric_parameters_fail_without_artifacts(tmp_path: Path) -> None:
    source = tmp_path / "rollouts.jsonl"
    dump_rollouts(_group(), source)
    for name, extra in [
        ("tolerance_inf", ["--tolerance", "inf"]),
        ("tolerance_nan", ["--tolerance", "nan"]),
        ("eps_nan", ["--eps", "nan"]),
        ("eps_inf", ["--eps", "inf"]),
        ("eps_zero", ["--eps", "0"]),
        ("eps_negative", ["--eps", "-0.01"]),
        ("tolerance_negative", ["--tolerance", "-0.01"]),
    ]:
        md_out = tmp_path / f"{name}.md"
        json_out = tmp_path / f"{name}.json"
        result = _run_cli(
            "audit-advantages",
            str(source),
            "--eps",
            "0.01",
            "--std-ddof",
            "0",
            "--out",
            str(md_out),
            "--json",
            str(json_out),
            *extra,
        )
        assert result.returncode != 0, (name, result.stdout, result.stderr)
        assert "error:" in result.stderr, (name, result.stdout, result.stderr)
        assert not md_out.exists(), name
        assert not json_out.exists(), name


def test_cli_detects_tampering_and_accepts_zero_tolerance_exact_values(tmp_path: Path) -> None:
    source = tmp_path / "rollouts.jsonl"
    dump_rollouts(_group(), source)
    exact = _run_cli(
        "audit-advantages",
        str(source),
        "--eps",
        "0.01",
        "--std-ddof",
        "0",
        "--tolerance",
        "0",
        "--out",
        str(tmp_path / "exact.md"),
        "--json",
        str(tmp_path / "exact.json"),
    )
    assert exact.returncode == 0, exact.stderr
    assert json.loads((tmp_path / "exact.json").read_text(encoding="utf-8"))["passed"] is True

    tampered = tmp_path / "tampered.jsonl"
    records = _group()
    records[0] = replace(records[0], logged_advantage=records[0].logged_advantage + 9.0)
    dump_rollouts(records, tampered)
    result = _run_cli(
        "audit-advantages",
        str(tampered),
        "--eps",
        "0.01",
        "--std-ddof",
        "0",
        "--tolerance",
        "1e-5",
        "--out",
        str(tmp_path / "tampered.md"),
        "--json",
        str(tmp_path / "tampered.json"),
    )
    assert result.returncode == 1
    payload = json.loads((tmp_path / "tampered.json").read_text(encoding="utf-8"))
    assert payload["passed"] is False
    assert payload["groups_outside_tolerance"] == 1
    assert payload["verdict"] == "inconsistent"
    assert payload["compared_records"] == 4


def test_audit_distinguishes_missing_evidence_and_serializes_only_finite_json(
    tmp_path: Path,
) -> None:
    records = _group()
    missing = [records[0], records[1], records[2], _record("c3", 0.0, None)]
    report = audit_logged_advantages(missing, AdvantageAuditConfig(eps=0.01))
    assert report.passed is False
    assert report.verdict == "insufficient_evidence"
    assert report.groups_missing_logged_advantage == 1
    assert report.compared_records == 0

    # The report's own serializer must never emit NaN/Infinity tokens.
    payload = replace(
        report,
        max_abs_deviation=float("nan"),
    )
    with pytest.raises((ValueError, TypeError), match="JSON|finite|NaN"):
        write_advantage_audit(payload, md_path=tmp_path / "bad.md", json_path=tmp_path / "bad.json")
    assert not (tmp_path / "bad.md").exists()
    assert not (tmp_path / "bad.json").exists()
    assert math.isfinite(report.max_abs_deviation or 0.0)
