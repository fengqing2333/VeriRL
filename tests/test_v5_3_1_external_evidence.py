"""Public-only checks for the sanitized SmolLM2 reward recomputation."""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "examples/v5_3_smollm2_recomputation.json"
ACCEPTANCE = ROOT / "docs/V5_3_ACCEPTANCE.md"


def _payload() -> dict:
    return json.loads(SUMMARY.read_text(encoding="utf-8"))


def _mean(values: list[float]) -> float:
    return math.fsum(values) / len(values)


def _sample_std(values: list[float]) -> float:
    mean = _mean(values)
    return math.sqrt(math.fsum((value - mean) ** 2 for value in values) / (len(values) - 1))


def test_sanitized_recomputation_is_self_consistent_and_has_no_raw_text() -> None:
    payload = _payload()
    assert payload["passed"] is True
    assert payload["errors"] == []
    assert payload["evidence_class"] == "real_framework_recomputation"
    assert payload["synthetic"] is False
    assert payload["source"]["native_parquet_count"] == 5
    assert len(payload["source"]["native_file_sha256"]) == 5
    assert payload["source"]["native_hashes_match_provenance"] is True
    assert payload["source"]["sidecar_hash_matches_provenance"] is True
    assert payload["source"]["raw_text_published"] is False
    assert payload["recomputation"]["uses_verirl"] is False
    assert payload["recomputation"]["uses_production_aggregation"] is False
    assert payload["recomputation"]["reward_weights"] == [1.0, 0.25]
    assert payload["recomputation"]["std_ddof"] == 1
    assert payload["recomputation"]["advantage_epsilon"] == 1e-4

    def keys(value: object) -> set[str]:
        if isinstance(value, dict):
            result = set(value)
            for child in value.values():
                result.update(keys(child))
            return result
        if isinstance(value, list):
            result = set()
            for child in value:
                result.update(keys(child))
            return result
        return set()

    found = keys(payload)
    assert "prompt" not in found and "completion" not in found
    text = SUMMARY.read_text(encoding="utf-8")
    for private in (
        "C:/Users",
        "C:\\\\Users",
        "D:/Projects",
        "D:\\\\Projects",
        "FORBIDDEN_USER_PROFILE",
        "credentials",
        "api_key",
    ):
        assert private not in text, private


def test_group_arithmetic_reproduces_logged_advantages_and_summary_counts() -> None:
    payload = _payload()
    groups = payload["groups"]
    assert len(groups) == 20
    assert payload["summary"]["records"] == 80
    assert payload["summary"]["groups"] == 20
    assert payload["summary"]["steps"] == 5
    assert [group["step"] for group in groups] == sorted(group["step"] for group in groups)
    assert all(len(group["task_score"]) == 4 for group in groups)
    worst = 0.0
    all_wrong_aux = 0
    task_zero_std = 0
    total_zero_std = 0
    effective = 0
    for group in groups:
        task = group["task_score"]
        format_values = group["format_score"]
        weighted = [task[index] + 0.25 * format_values[index] for index in range(4)]
        assert group["weighted_total"] == weighted
        mean = _mean(weighted)
        std = _sample_std(weighted)
        assert math.isclose(group["mean_weighted_reward"], mean, rel_tol=0, abs_tol=1e-15)
        assert math.isclose(group["sample_std_weighted_reward"], std, rel_tol=0, abs_tol=1e-15)
        recomputed = [(value - mean) / (std + 1e-4) for value in weighted]
        assert all(
            math.isclose(left, right, rel_tol=0, abs_tol=1e-15)
            for left, right in zip(recomputed, group["recomputed_advantage"], strict=True)
        )
        deviations = [
            abs(left - right)
            for left, right in zip(recomputed, group["logged_advantage"], strict=True)
        ]
        worst = max(worst, max(deviations))
        successes = sum(value >= 0.5 for value in task)
        assert group["task_success_count"] == successes
        assert group["effective_contrast"] == (0 < successes < 4)
        assert group["all_wrong_aux_variance"] == (
            successes == 0 and _sample_std(format_values) > 1e-12
        )
        all_wrong_aux += int(group["all_wrong_aux_variance"])
        task_zero_std += int(_sample_std(task) <= 1e-12)
        total_zero_std += int(std <= 1e-12)
        effective += int(group["effective_contrast"])
    assert worst == payload["summary"]["max_abs_advantage_deviation"]
    assert worst == 7.885319397438195e-08
    assert payload["summary"]["nonzero_logged_advantages"] == 56
    assert all_wrong_aux == payload["summary"]["all_wrong_aux_variance_groups"] == 11
    assert task_zero_std == payload["summary"]["task_zero_std_groups"] == 17
    assert total_zero_std == payload["summary"]["total_zero_std_groups"] == 6
    assert effective == payload["summary"]["effective_contrast_groups"] == 3
    assert payload["summary"]["task_success_records"] == 4
    assert payload["summary"]["task_mean"] == 0.05
    assert payload["summary"]["task_success_by_step"] == {
        "1": 3,
        "2": 1,
        "3": 0,
        "4": 0,
        "5": 0,
    }
    assert payload["summary"]["format_mean_by_step"] == {
        "1": 0.3125,
        "2": 0.1875,
        "3": 0.3125,
        "4": 0.1875,
        "5": 0.1875,
    }
    assert payload["summary"]["task_mean_by_step"] == {
        "1": 0.1875,
        "2": 0.0625,
        "3": 0.0,
        "4": 0.0,
        "5": 0.0,
    }
    assert payload["summary"]["alternative_epsilon_0_2_max_abs_advantage_deviation"] > 0.9
    assert payload["trainer_state_checks"]["checked"] is True
    assert payload["trainer_state_checks"]["sample_std_ddof"] == 1
    assert payload["trainer_state_checks"]["max_abs_difference"] < 1e-5


def test_acceptance_errata_matches_public_summary() -> None:
    payload = _payload()
    document = ACCEPTANCE.read_text(encoding="utf-8")
    assert "V5.3.1 evidence erratum" in document
    old_first = "Final-step format reward mean `0.1875`; task reward was zero throughout."
    old_second = "RTX 4070. Task reward was zero; evidence validates conversion/provenance"
    assert old_first not in document
    assert old_second not in document
    assert "`3, 1, 0, 0, 0`" in document
    assert "`4/80`" in document
    assert "`11/20`" in document
    assert "`0.05`" in document
    assert "`7.885319397438195e-08`" in document
    assert "`0.9218779160426214`" in document
    assert "`ddof=1`" in document
    assert "`1e-4`" in document
    assert "GRPOConfig.epsilon = 0.2" in document
    assert "unweighted sum of reward-function outputs" in document
    assert payload["summary"]["task_success_records"] == 4
    assert payload["summary"]["all_wrong_aux_variance_groups"] == 11
    assert "../examples/v5_3_smollm2_recomputation.json" in document
    assert (ACCEPTANCE.parent / "../examples/v5_3_smollm2_recomputation.json").resolve().is_file()
    assert "scripts/audit_v5_3_external.py" in document
