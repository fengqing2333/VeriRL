from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from verirl.diagnostics import analyze_rollouts, diagnose_gradients
from verirl.diagnostics.report import render_markdown_report
from verirl.schema import RolloutRecord, RolloutValidationError


def _record(
    step: int,
    cid: str,
    *,
    kl: float | None = None,
    entropy: float | None = None,
    clip: float | None = None,
) -> RolloutRecord:
    return RolloutRecord(
        step=step,
        prompt_id="q",
        group_id="g",
        completion_id=cid,
        prompt="synthetic prompt",
        completion="synthetic completion",
        completion_tokens=10,
        task_reward=0.0,
        aux_rewards={},
        total_reward=0.0,
        action_type="call",
        error_tag="none",
        eval_success=None,
        kl_mean=kl,
        entropy_mean=entropy,
        clip_frac=clip,
        metadata={"synthetic": True},
    )


def test_telemetry_trends_keep_missing_distinct_from_observed_zero() -> None:
    records = [
        _record(0, "c0", kl=0.0, entropy=0.5, clip=0.25),
        _record(0, "c1"),
        _record(1, "c0", entropy=0.6),
        _record(1, "c1", entropy=0.6),
        _record(2, "c0", kl=0.2, entropy=0.7, clip=0.3),
        _record(2, "c1", kl=0.1, entropy=0.5, clip=0.5),
    ]
    report = analyze_rollouts(records)
    telemetry = report.training_telemetry
    by_step = {row.step: row for row in telemetry.per_step}
    assert by_step[0].kl_mean == 0.0 and by_step[0].kl_count == 1
    assert by_step[1].kl_mean is None and by_step[1].kl_count == 0
    assert by_step[1].clip_frac is None and by_step[1].clip_count == 0
    assert by_step[2].kl_mean == pytest.approx(0.15)
    assert by_step[2].clip_frac == pytest.approx(0.4)

    trends = {trend.metric: trend for trend in telemetry.trends}
    assert trends["kl_mean"].observed_points == 2
    assert trends["kl_mean"].start_step == 0
    assert trends["kl_mean"].end_step == 2
    assert trends["kl_mean"].delta == pytest.approx(0.15)
    assert trends["entropy_mean"].observed_points == 3
    assert trends["entropy_mean"].delta == pytest.approx(0.1)
    assert trends["clip_frac"].observed_points == 2
    assert trends["clip_frac"].delta == pytest.approx(0.15)

    markdown = render_markdown_report(report)
    assert "Training Telemetry Trends" in markdown
    assert "0.0000 (1/2)" in markdown
    assert "N/A (0/2)" in markdown
    assert "not zero-filled" in markdown


def test_absent_telemetry_is_unavailable_not_zero_and_clip_is_bounded() -> None:
    report = analyze_rollouts([_record(0, "c0"), _record(0, "c1")])
    telemetry = report.training_telemetry
    assert all(row.kl_mean is None for row in telemetry.per_step)
    assert all(row.entropy_mean is None for row in telemetry.per_step)
    assert all(row.clip_frac is None for row in telemetry.per_step)
    assert all(not trend.available for trend in telemetry.trends)
    assert all(trend.observed_points == 0 for trend in telemetry.trends)
    assert "No KL, entropy, or clip_frac telemetry was observed" in render_markdown_report(
        report
    )
    payload = report.to_dict()
    assert payload["training_telemetry"]["per_step"][0]["kl_mean"] is None
    assert payload["training_telemetry"]["per_step"][0]["clip_frac"] is None

    with pytest.raises(RolloutValidationError, match="in \\[0, 1\\]"):
        _record(0, "bad", clip=1.01)
    with pytest.raises(RolloutValidationError, match="finite"):
        _record(0, "bad", clip=float("nan"))


def test_gradient_norms_cosines_and_zero_boundaries_match_hand_calculation() -> None:
    result = diagnose_gradients(
        {
            "policy": [3.0, 4.0],
            "kl": [4.0, 3.0],
            "total": [6.0, 7.0],
        }
    )
    assert result.available is True
    assert result.status == "available"
    assert result.norms["policy"] == pytest.approx(5.0)
    assert result.norms["kl"] == pytest.approx(5.0)
    assert result.norms["total"] == pytest.approx(math.sqrt(85.0))
    pairs = {(row.left, row.right): row for row in result.cosine_pairs}
    assert pairs[("policy", "kl")].cosine == pytest.approx(24.0 / 25.0)
    assert pairs[("policy", "kl")].defined is True
    assert pairs[("policy", "total")].cosine == pytest.approx(46.0 / (5.0 * math.sqrt(85)))
    assert pairs[("kl", "total")].cosine == pytest.approx(45.0 / (5.0 * math.sqrt(85)))

    with_zero = diagnose_gradients({"policy": [0.0, 0.0], "kl": [1.0, 0.0]})
    zero_pair = with_zero.cosine_pairs[0]
    assert with_zero.zero_norm_components == ["policy"]
    assert with_zero.norms["policy"] == 0.0
    assert zero_pair.cosine is None
    assert zero_pair.defined is False
    assert "zero norm" in str(zero_pair.reason)

    both_zero = diagnose_gradients({"a": [0.0, 0.0], "b": [0.0, 0.0]})
    assert both_zero.cosine_pairs[0].cosine is None
    assert both_zero.cosine_pairs[0].reason == "zero_norm_vector"

    tolerance = diagnose_gradients(
        {"tiny": [1e-6, 0.0], "normal": [1.0, 0.0]}, zero_tolerance=1e-5
    )
    assert tolerance.norms["tiny"] == pytest.approx(1e-6)
    assert tolerance.zero_norm_components == ["tiny"]
    assert tolerance.cosine_pairs[0].defined is False


def test_missing_gradients_are_explicitly_unavailable_and_invalid_vectors_rejected() -> None:
    partial = diagnose_gradients({"policy": [1.0, 2.0], "kl": None})
    assert partial.status == "partial"
    assert partial.available is False
    assert partial.norms["kl"] is None
    assert partial.unavailable_components == ["kl"]
    assert partial.cosine_pairs == []

    absent = diagnose_gradients({"policy": None, "kl": None})
    assert absent.status == "unavailable"
    assert absent.available is False
    assert absent.reason and "No gradient components" in absent.reason
    assert absent.norms == {"policy": None, "kl": None}

    with pytest.raises(ValueError, match="non-empty"):
        diagnose_gradients({})
    with pytest.raises(ValueError, match="1-D"):
        diagnose_gradients({"bad": [[1.0]]})
    with pytest.raises(ValueError, match="non-empty 1-D"):
        diagnose_gradients({"bad": []})
    with pytest.raises(ValueError, match="different lengths"):
        diagnose_gradients({"a": [1.0], "b": [1.0, 2.0]})
    with pytest.raises(ValueError, match="NaN or Inf"):
        diagnose_gradients({"bad": [float("nan")]})
    with pytest.raises(ValueError, match="non-empty mapping"):
        diagnose_gradients({})
    with pytest.raises(ValueError, match="zero_tolerance"):
        diagnose_gradients({"a": [1.0]}, zero_tolerance=-1.0)


def test_gradient_module_has_no_torch_dependency() -> None:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['torch']=None; "
            "from verirl.diagnostics import diagnose_gradients; "
            "r=diagnose_gradients({'a':[3.0,4.0]}); print(r.norms['a']); "
            "assert 'torch' not in [m for m in sys.modules if sys.modules[m] is not None]",
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "5.0"
