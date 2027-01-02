from __future__ import annotations

import hashlib
import json
import os
import statistics
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from verirl.adapters import convert_trl_native_with_report
from verirl.adapters.trl_native import _verify_native_content
from verirl.diagnostics import (
    AdvantageAuditConfig,
    DiagnosticConfig,
    analyze_rollouts,
    audit_logged_advantages,
    compute_group_advantages,
)
from verirl.schema import RolloutRecord, dump_rollouts, load_rollouts


def _native_group(
    step: int,
    group: int,
    *,
    task: list[float] | None = None,
    style: list[float] | None = None,
) -> list[dict[str, object]]:
    task = task or [1.0, 0.0, 1.0, 0.0]
    style = style or [0.0, 1.0, 0.0, 1.0]
    totals = [value + 0.25 * aux for value, aux in zip(task, style, strict=True)]
    mean = sum(totals) / 4
    std = statistics.stdev(totals)
    advantages = [(value - mean) / (std + 1e-4) for value in totals]
    prompt = f"synthetic native prompt {step}-{group}"
    rows: list[dict[str, object]] = []
    for candidate in range(4):
        rows.append(
            {
                "step": step,
                "prompt": prompt,
                "completion": f"answer-{step}-{group}-{candidate}",
                "task_score": task[candidate],
                "format_score": style[candidate],
                "advantage": advantages[candidate],
                "_native_source_file": f"completions_{step:05d}.parquet",
                "_native_source_row": group * 4 + candidate,
            }
        )
    return rows


def _native_rows(steps: int = 2, groups_per_step: int = 2) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for step in range(1, steps + 1):
        for group in range(groups_per_step):
            rows.extend(_native_group(step, group))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
        newline="\n",
    )


def _write_provenance(
    path: Path,
    *,
    exported: Path | None,
    rows: int | None,
    include_export: bool = True,
    sha256: str | None = None,
    exported_rows: int | None = None,
) -> None:
    payload: dict[str, object] = {
        "trainer": {"name": "trl", "version": "0.29.1"},
        "configuration": {
            "logging_steps": 1,
            "gradient_accumulation_steps": 1,
            "steps_per_generation": 1,
            "num_iterations": 1,
            "num_generations": 4,
            "log_unique_prompts": False,
        },
        "runtime": {"world_size": 1},
    }
    if include_export:
        assert exported is not None
        payload["export"] = {
            "exported_jsonl": exported.name,
            "exported_jsonl_sha256": sha256
            if sha256 is not None
            else hashlib.sha256(exported.read_bytes()).hexdigest(),
            "exported_rows": rows if exported_rows is None else exported_rows,
            "native_files": {},
        }
    path.write_text(json.dumps(payload), encoding="utf-8", newline="\n")


def _convert(
    source: Path,
    provenance: Path,
    **kwargs: object,
):
    return convert_trl_native_with_report(
        source,
        task_reward_key="task_score",
        num_generations=4,
        aux_reward_weights={"format_score": 0.25},
        provenance_path=provenance,
        **kwargs,
    )


@pytest.mark.parametrize("loss", ["last_step", "middle_step", "one_group", "equal_length"])
def test_native_integrity_rejects_missing_or_replaced_rows_by_default(
    tmp_path: Path, loss: str
) -> None:
    original = tmp_path / "native.jsonl"
    candidate = tmp_path / "candidate.jsonl"
    provenance = tmp_path / "provenance.json"
    rows = _native_rows(steps=3)
    _write_jsonl(original, rows)
    _write_provenance(provenance, exported=original, rows=len(rows))
    changed = list(rows)
    if loss == "last_step":
        changed = rows[:-4]
    elif loss == "middle_step":
        changed = rows[:4] + rows[8:]
    elif loss == "one_group":
        # Drop only the first group from the middle step, keeping whole
        # candidate groups for every remaining prompt.
        changed = rows[:4] + rows[6:]
    else:
        changed = [dict(row) for row in rows]
        changed[0]["completion"] = "replaced but same row count"
    _write_jsonl(candidate, changed)
    with pytest.raises(ValueError, match="integrity|mismatch|record count|digest"):
        _convert(candidate, provenance)


def test_native_integrity_states_and_explicit_partial_analysis(tmp_path: Path) -> None:
    original = tmp_path / "native.jsonl"
    short = tmp_path / "short.jsonl"
    provenance = tmp_path / "provenance.json"
    rows = _native_rows(steps=2)
    _write_jsonl(original, rows)
    _write_provenance(provenance, exported=original, rows=len(rows))

    complete = _convert(original, provenance)
    assert complete.report.provenance is not None
    assert complete.report.provenance["schedule_verified"] is True
    assert complete.report.provenance["content_complete"] is True
    assert complete.report.provenance["integrity_status"] == "matched"
    metadata = complete.records[0].metadata["native_grouping"]
    assert metadata["schedule_verified"] is True
    assert metadata["content_complete"] is True
    assert metadata["provenance_verified"] is True
    complete_audit = audit_logged_advantages(
        complete.records, AdvantageAuditConfig(eps=1e-4, std_ddof=1)
    )
    assert complete_audit.verdict == "consistent"
    assert complete_audit.schedule_verified is True
    assert complete_audit.content_complete is True
    assert complete_audit.passed is True

    _write_jsonl(short, rows[:-4])
    partial = _convert(short, provenance, allow_partial_native=True)
    assert partial.report.provenance is not None
    assert partial.report.provenance["schedule_verified"] is True
    assert partial.report.provenance["content_complete"] is False
    assert partial.report.provenance["observed_records"] == len(rows) - 4
    assert partial.report.provenance["expected_records"] == len(rows)
    metadata = partial.records[0].metadata["native_grouping"]
    assert metadata["schedule_verified"] is True
    assert metadata["content_complete"] is False
    assert metadata["provenance_verified"] is False
    partial_audit = audit_logged_advantages(
        partial.records, AdvantageAuditConfig(eps=1e-4, std_ddof=1)
    )
    assert partial_audit.verdict == "consistent"
    assert partial_audit.schedule_verified is True
    assert partial_audit.content_complete is False
    assert partial_audit.passed is False
    markdown = _audit_markdown(partial_audit)
    assert "Source schedule verified" in markdown
    assert "Source content complete" in markdown
    assert "False" in markdown


def test_native_integrity_without_expected_count_or_digest_is_reported_not_invented(
    tmp_path: Path,
) -> None:
    source = tmp_path / "native.jsonl"
    provenance = tmp_path / "provenance.json"
    _write_jsonl(source, _native_rows(steps=2)[:8])
    _write_provenance(provenance, exported=None, rows=None, include_export=False)
    result = _convert(source, provenance)
    assert result.report.provenance is not None
    assert result.report.provenance["schedule_verified"] is True
    assert result.report.provenance["content_complete"] is None
    assert any(
        warning.code == "NATIVE_CONTENT_INTEGRITY_UNDECLARED"
        for warning in result.report.warnings
    )
    report = audit_logged_advantages(
        result.records, AdvantageAuditConfig(eps=1e-4, std_ddof=1)
    )
    assert report.verdict == "consistent"
    assert report.content_complete is None
    assert report.passed is True


def test_parquet_integrity_checks_actual_file_set_and_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import verirl.adapters.trl_native as native

    first = tmp_path / "completions_00001.parquet"
    second = tmp_path / "completions_00002.parquet"
    first.write_bytes(b"synthetic parquet placeholder one")
    second.write_bytes(b"synthetic parquet placeholder two")
    digest_one = hashlib.sha256(first.read_bytes()).hexdigest()
    digest_two = hashlib.sha256(second.read_bytes()).hexdigest()
    rows = _native_rows(steps=2)
    payload = {
        "export": {
            "native_files": {
                "completions_00001.parquet": digest_one,
                "completions_00002.parquet": digest_two,
            },
            "exported_rows": len(rows),
        }
    }
    monkeypatch.setattr(native, "_parquet_files", lambda path: [first, second])
    matched = _verify_native_content(
        tmp_path, rows, payload, source_name="provenance.json"
    )
    assert matched["content_complete"] is True
    assert matched["expected_records"] == len(rows)
    assert matched["observed_native_files"] == {
        first.name: digest_one,
        second.name: digest_two,
    }

    payload["export"]["native_files"][second.name] = "0" * 64
    mismatch = _verify_native_content(
        tmp_path, rows, payload, source_name="provenance.json"
    )
    assert mismatch["content_complete"] is False
    assert any(
        check["check"] == "native_file_sha256:completions_00002.parquet"
        and check["matched"] is False
        for check in mismatch["content_checks"]
    )

    third = tmp_path / "completions_00003.parquet"
    third.write_bytes(b"an undeclared extra file")
    monkeypatch.setattr(native, "_parquet_files", lambda path: [first, second, third])
    extra = _verify_native_content(
        tmp_path, rows, payload, source_name="provenance.json"
    )
    assert extra["content_complete"] is False
    assert any(
        check["check"] == "native_file_set" and check["matched"] is False
        for check in extra["content_checks"]
    )


def test_partial_native_conversion_cli_requires_explicit_flag_and_audit_fails(
    tmp_path: Path,
) -> None:
    original = tmp_path / "native.jsonl"
    candidate = tmp_path / "short.jsonl"
    provenance = tmp_path / "provenance.json"
    rows = _native_rows(steps=2)
    _write_jsonl(original, rows)
    _write_provenance(provenance, exported=original, rows=len(rows))
    _write_jsonl(candidate, rows[:-4])

    rejected_out = tmp_path / "rejected.jsonl"
    rejected = _run_cli(
        "convert",
        str(candidate),
        "--adapter",
        "trl-native",
        "--num-generations",
        "4",
        "--task-reward-key",
        "task_score",
        "--aux-reward-weight",
        "format_score=0.25",
        "--native-provenance",
        str(provenance),
        "--out",
        str(rejected_out),
    )
    assert rejected.returncode == 1
    assert "integrity" in rejected.stderr.lower()
    assert not rejected_out.exists()

    partial_out = tmp_path / "partial.jsonl"
    converted = _run_cli(
        "convert",
        str(candidate),
        "--adapter",
        "trl-native",
        "--num-generations",
        "4",
        "--task-reward-key",
        "task_score",
        "--aux-reward-weight",
        "format_score=0.25",
        "--native-provenance",
        str(provenance),
        "--allow-partial-native",
        "--out",
        str(partial_out),
    )
    assert converted.returncode == 0, converted.stderr
    assert "NATIVE_CONTENT_INTEGRITY_MISMATCH" in converted.stderr
    audit_json = tmp_path / "partial-audit.json"
    audit_md = tmp_path / "partial-audit.md"
    audited = _run_cli(
        "audit-advantages",
        str(partial_out),
        "--eps",
        "0.0001",
        "--std-ddof",
        "1",
        "--json",
        str(audit_json),
        "--out",
        str(audit_md),
    )
    assert audited.returncode == 1
    payload = json.loads(audit_json.read_text(encoding="utf-8"))
    assert payload["verdict"] == "consistent"
    assert payload["passed"] is False
    assert payload["schedule_verified"] is True
    assert payload["content_complete"] is False
    assert "Source content complete**: False" in audit_md.read_text(encoding="utf-8")
    diagnosed = analyze_rollouts(load_rollouts(partial_out))
    codes = {issue.code for issue in diagnosed.data_quality.issues}
    assert "NATIVE_CONTENT_INTEGRITY_PARTIAL" in codes
    assert "NATIVE_PROVENANCE_CONTENT_VERIFIED" not in codes


def _audit_markdown(report) -> str:
    from verirl.diagnostics.advantage_audit import render_advantage_audit_markdown

    return render_advantage_audit_markdown(report)


def _group_records(
    group_id: str,
    step: int,
    tasks: list[float],
    styles: list[float],
    *,
    batch_id: str,
    verified: bool = True,
    logged: list[float | None] | None = None,
) -> list[RolloutRecord]:
    totals = [task + 0.25 * style for task, style in zip(tasks, styles, strict=True)]
    mean = sum(totals) / 4
    std = statistics.stdev(totals)
    expected = [(value - mean) / (std + 1e-4) for value in totals]
    if logged is None:
        logged = expected
    records: list[RolloutRecord] = []
    for index, (task, style, total, advantage) in enumerate(
        zip(tasks, styles, totals, logged, strict=True)
    ):
        records.append(
            RolloutRecord(
                step=step,
                prompt_id=f"prompt-{group_id}",
                group_id=group_id,
                completion_id=f"c{index}",
                prompt=f"synthetic prompt {group_id}",
                completion=f"synthetic completion {index}",
                completion_tokens=2,
                task_reward=task,
                aux_rewards={"style": style},
                total_reward=total,
                action_type="answer",
                error_tag="none",
                logged_advantage=advantage,
                aux_weights={"style": 0.25},
                group_size=4,
                source_line=index + 1,
                metadata={
                    "synthetic": True,
                    "native_grouping": {
                        "advantage_batch_id": batch_id,
                        "batch_boundaries_verified": verified,
                        "schedule_verified": verified,
                        "content_complete": True if verified else None,
                        "provenance_verified": verified,
                    },
                },
            )
        )
    return records


def _normalization_records() -> list[RolloutRecord]:
    return [
        *_group_records(
            "all-wrong-aux",
            7,
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 1.0],
            batch_id="batch-7",
        ),
        *_group_records(
            "mixed",
            7,
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            batch_id="batch-7",
        ),
    ]


def _manual_normalization(
    records: list[RolloutRecord], normalization: str
) -> tuple[list[float], dict[str, float]]:
    groups: dict[str, list[float]] = {}
    for record in records:
        groups.setdefault(record.group_id, []).append(record.total_reward)
    batches: dict[str, list[float]] = {}
    for record in records:
        batch = record.metadata["native_grouping"]["advantage_batch_id"]
        batches.setdefault(batch, []).append(record.total_reward)
    batch_std = {
        key: statistics.stdev(values) if len(values) > 1 else 0.0
        for key, values in batches.items()
    }
    advantages: list[float] = []
    denominators: dict[str, float] = {}
    for group_id, values in groups.items():
        mean = sum(values) / len(values)
        group_std = statistics.stdev(values)
        if normalization == "group":
            denominator = group_std
        elif normalization == "batch":
            first = next(
                record for record in records if record.group_id == group_id
            )
            denominator = batch_std[
                first.metadata["native_grouping"]["advantage_batch_id"]
            ]
        else:
            denominator = None
        denominators[group_id] = denominator
        if denominator is None:
            advantages.extend(value - mean for value in values)
        else:
            advantages.extend((value - mean) / (denominator + 1e-4) for value in values)
    return advantages, denominators


@pytest.mark.parametrize("normalization", ["group", "batch", "none"])
def test_diagnose_uses_shared_normalization_and_recomputes_batch_counterfactual(
    normalization: str,
) -> None:
    records = _normalization_records()
    report = analyze_rollouts(
        records,
        DiagnosticConfig(
            eps=1e-4,
            std_ddof=1,
            normalization=normalization,
            config_source="unit-test",
        ),
    )
    expected, denominators = _manual_normalization(records, normalization)
    assert report.total_abs_advantage == pytest.approx(
        sum(abs(value) for value in expected), rel=0, abs=1e-12
    )
    assert report.config.normalization == normalization
    assert report.config.config_source == "unit-test"
    for group in report.group_index:
        assert group.denominator_std == pytest.approx(
            denominators[group.group_id], abs=1e-12
        )
        assert group.total_abs_advantage > 0
        audit_group = next(
            item
            for item in audit_logged_advantages(
                records,
                AdvantageAuditConfig(
                    eps=1e-4, std_ddof=1, normalization=normalization
                ),
            ).groups
            if item.group_id == group.group_id
        )
        assert group.total_abs_advantage == pytest.approx(
            sum(abs(item.recomputed_advantage) for item in audit_group.items),
            abs=1e-12,
        )

    scaled = [
        replace(
            record,
            total_reward=record.task_reward
            + 0.1 * (record.total_reward - record.task_reward),
            aux_weights={"style": 0.025},
        )
        for record in records
    ]
    scaled_expected, _ = _manual_normalization(scaled, normalization)
    all_wrong_sum = sum(
        abs(value)
        for value, record in zip(scaled_expected, scaled, strict=True)
        if record.group_id == "all-wrong-aux"
    )
    total_sum = sum(abs(value) for value in scaled_expected)
    assert report.scaled_total_abs_advantage == pytest.approx(
        total_sum, abs=1e-12
    )
    assert report.step_metrics[0].scaled_total_abs_advantage == pytest.approx(
        total_sum, abs=1e-12
    )
    assert report.scaled_01x_aux_advantage_ratio == pytest.approx(
        all_wrong_sum / total_sum, abs=1e-12
    )


def test_batch_normalization_requires_verified_batch_boundaries() -> None:
    records = [
        replace(
            record,
            metadata={
                "synthetic": True,
                "native_grouping": {
                    **record.metadata["native_grouping"],
                    "batch_boundaries_verified": False,
                    "schedule_verified": False,
                    "provenance_verified": False,
                },
            },
        )
        for record in _normalization_records()
    ]
    with pytest.raises(ValueError, match="batch|boundary|verified"):
        analyze_rollouts(
            records,
            DiagnosticConfig(eps=1e-4, std_ddof=1, normalization="batch"),
        )
    with pytest.raises(ValueError, match="batch|boundary|verified"):
        audit_logged_advantages(
            records,
            AdvantageAuditConfig(eps=1e-4, std_ddof=1, normalization="batch"),
        )


def test_cli_diagnose_normalization_and_config_source_match_api(tmp_path: Path) -> None:
    records = _normalization_records()
    source = tmp_path / "normalization.jsonl"
    dump_rollouts(records, source)
    expected = analyze_rollouts(
        records,
        DiagnosticConfig(
            eps=1e-4,
            std_ddof=1,
            normalization="batch",
            config_source="unit-test",
        ),
    )
    json_out = tmp_path / "diagnostic.json"
    md_out = tmp_path / "diagnostic.md"
    result = _run_cli(
        "diagnose",
        str(source),
        "--eps",
        "0.0001",
        "--std-ddof",
        "1",
        "--normalization",
        "batch",
        "--json",
        str(json_out),
        "--out",
        str(md_out),
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["config"]["normalization"] == "batch"
    assert payload["config"]["config_source"] == "cli:diagnose"
    assert payload["config"]["std_ddof"] == 1
    assert payload["config"]["eps"] == pytest.approx(1e-4)
    assert payload["total_abs_advantage"] == pytest.approx(
        expected.total_abs_advantage, abs=1e-12
    )
    assert payload["step_metrics"][0]["scaled_total_abs_advantage"] == pytest.approx(
        expected.scaled_total_abs_advantage, abs=1e-12
    )
    for group in payload["group_index"]:
        assert group["normalization"] == "batch"
        assert group["denominator_std"] is not None
        assert group["total_abs_advantage"] > 0
    markdown = md_out.read_text(encoding="utf-8")
    assert "std_batch(ddof=1)" in markdown
    assert "cli:diagnose" in markdown


def _audit_case_records(logged: list[float | None]) -> list[RolloutRecord]:
    records = _group_records(
        "combined-anomaly",
        1,
        [1.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, 1.0],
        batch_id="batch-1",
        logged=logged,
    )
    return records


def _expected_advantages(records: list[RolloutRecord]) -> list[float]:
    totals = [record.total_reward for record in records]
    return compute_group_advantages(totals, eps=1e-4, ddof=1)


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


def test_combined_inconsistency_and_missing_advantage_preserves_both_and_is_nonzero(
    tmp_path: Path,
) -> None:
    base = _audit_case_records([0.0, 0.0, 0.0, 0.0])
    expected = _expected_advantages(base)
    logged: list[float | None] = list(expected)
    logged[0] = expected[0] + 9.0
    logged[1] = None
    records = _audit_case_records(logged)
    report = audit_logged_advantages(
        records, AdvantageAuditConfig(eps=1e-4, std_ddof=1, tolerance=1e-5)
    )
    group = report.groups[0]
    assert report.verdict == "inconsistent"
    assert report.passed is False
    assert group.status == "outside_tolerance"
    assert group.within_tolerance is False
    assert group.inconsistent_records == 1
    assert group.missing_logged_advantage_records == 1
    assert report.groups_outside_tolerance == 1
    assert report.groups_missing_logged_advantage == 1
    assert report.groups_with_mixed_evidence == 1
    assert report.max_abs_deviation == pytest.approx(9.0, abs=1e-6)

    markdown = _audit_markdown(report)
    assert "Verdict**: `inconsistent`" in markdown
    assert "Outside tolerance**: 1" in markdown
    assert "Missing logged advantage**: 1" in markdown
    assert "confirmed" in markdown.lower()

    source = tmp_path / "combined.jsonl"
    dump_rollouts(records, source)
    json_out = tmp_path / "combined.json"
    md_out = tmp_path / "combined.md"
    result = _run_cli(
        "audit-advantages",
        str(source),
        "--eps",
        "0.0001",
        "--std-ddof",
        "1",
        "--tolerance",
        "1e-5",
        "--out",
        str(md_out),
        "--json",
        str(json_out),
    )
    assert result.returncode == 1, result.stderr
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["verdict"] == "inconsistent"
    assert payload["passed"] is False
    assert payload["groups"][0]["status"] == "outside_tolerance"
    assert payload["groups"][0]["inconsistent_records"] == 1
    assert payload["groups"][0]["missing_logged_advantage_records"] == 1
    assert payload["config"]["config_source"] == "cli:audit-advantages"
    assert payload["groups_outside_tolerance"] == 1
    assert payload["groups_missing_logged_advantage"] == 1
    disk_markdown = md_out.read_text(encoding="utf-8")
    assert "Verdict**: `inconsistent`" in disk_markdown
    assert "missing" in disk_markdown.lower()


def test_missing_only_is_insufficient_and_uncomputable_withholds_anomaly_claims(
    tmp_path: Path,
) -> None:
    base = _audit_case_records([0.0, 0.0, 0.0, 0.0])
    expected = _expected_advantages(base)
    logged: list[float | None] = list(expected)
    logged[1] = None
    missing_records = _audit_case_records(logged)
    report = audit_logged_advantages(
        missing_records, AdvantageAuditConfig(eps=1e-4, std_ddof=1)
    )
    assert report.verdict == "insufficient_evidence"
    assert report.groups_outside_tolerance == 0
    assert report.groups_missing_logged_advantage == 1
    assert report.groups[0].status == "missing_logged_advantage"
    assert report.passed is False

    source = tmp_path / "missing.jsonl"
    dump_rollouts(missing_records, source)
    result = _run_cli("audit-advantages", str(source), "--eps", "0.0001", "--std-ddof", "1")
    assert result.returncode == 1
    assert "Verdict**: `insufficient_evidence`" in result.stdout

    uncomputable = [
        replace(record, task_reward=None, total_reward=0.25 * record.aux_rewards["style"])
        for record in missing_records
    ]
    unavailable = audit_logged_advantages(
        uncomputable, AdvantageAuditConfig(eps=1e-4, std_ddof=1)
    )
    assert unavailable.verdict == "unavailable"
    assert unavailable.passed is None
    assert unavailable.groups_outside_tolerance == 0
    assert unavailable.groups_missing_logged_advantage == 0
    assert all(group.status != "outside_tolerance" for group in unavailable.groups)
