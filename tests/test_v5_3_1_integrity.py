"""V5.3.1 semantic counterexamples: evidence status, merging and CI gates.

All inputs in this module are generated synthetic records.  No local
development directory, historical run, network service or installed old wheel
is required.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from verirl import __version__
from verirl.streaming import (
    StreamingConfig,
    StreamingLimits,
    evaluate_stream_gates,
    normalize_integrity_evidence,
    stream_rollouts,
)

ROOT = Path(__file__).resolve().parents[1]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record(
    *,
    step: int = 1,
    group: str = "group-a",
    candidate: int = 0,
    total: float = 0.0,
    task: float | None = 0.0,
    logged: float | None = 0.0,
    group_size: int | None = 4,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "step": step,
        "prompt_id": f"prompt-{group}",
        "group_id": group,
        "completion_id": f"candidate-{candidate}",
        "prompt": "synthetic prompt text",
        "completion": "synthetic completion text",
        "completion_tokens": 3,
        "task_reward": task,
        "aux_rewards": {"style": total - (0.0 if task is None else task)},
        "total_reward": total,
        "action_type": "answer",
        "error_tag": "none",
        "eval_success": None,
        "logged_advantage": logged,
        "group_size": group_size,
        "source_line": candidate + 1,
        "source_fields": {},
        "truncated": False,
        "metadata": {"synthetic": True, **(metadata or {})},
    }


def _meta(
    *,
    shard_index: int | None = 0,
    shard_count: int | None = 1,
    run_id: str | None = "run-a",
    fingerprint: str | None = "cfg-a",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {"synthetic": True}
    if run_id is not None:
        result["run_id"] = run_id
    if fingerprint is not None:
        result["run_config_fingerprint"] = fingerprint
    if shard_index is not None:
        result["shard_index"] = shard_index
    if shard_count is not None:
        result["shard_count"] = shard_count
    result.update(extra or {})
    return result


def _logged(values: list[float], *, eps: float = 1e-4, ddof: int = 1) -> list[float]:
    count = len(values)
    mean = math.fsum(values) / count
    variance = math.fsum((value - mean) ** 2 for value in values) / (count - ddof)
    std = math.sqrt(variance)
    return [(value - mean) / (std + eps) for value in values]


def _group_values(*, step: int = 1, group: str = "group-a") -> list[dict[str, Any]]:
    totals = [0.0, 0.25, 0.0, 0.25]
    advantages = _logged(totals)
    return [
        _record(
            step=step,
            group=group,
            candidate=index,
            total=total,
            logged=advantages[index],
            metadata=_meta(),
        )
        for index, total in enumerate(totals)
    ]


def _write(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
        newline="\n",
    )
    return path


def _shards(
    tmp_path: Path,
    rows: list[dict[str, Any]],
    parts: list[int],
    *,
    prefix: str = "shard",
) -> list[Path]:
    assert sum(parts) == len(rows)
    paths: list[Path] = []
    start = 0
    for index, length in enumerate(parts):
        part = copy.deepcopy(rows[start : start + length])
        for row in part:
            row["metadata"]["shard_index"] = index
            row["metadata"]["shard_count"] = len(parts)
        paths.append(_write(tmp_path / f"{prefix}-{index}.jsonl", part))
        start += length
    return paths


def _run_cli(
    tmp_path: Path,
    paths: list[Path],
    name: str,
    *flags: str,
) -> tuple[subprocess.CompletedProcess[str], Path, Path]:
    html = tmp_path / f"{name}.html"
    backend = tmp_path / f"{name}.json"
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "verirl.cli",
            "stream",
            *(str(path) for path in paths),
            "--out",
            str(html),
            "--json",
            str(backend),
            "--eps",
            "0.0001",
            "--std-ddof",
            "1",
            *flags,
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return process, html, backend


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def test_complete_metadata_is_verified_and_legacy_booleans_are_true(tmp_path: Path) -> None:
    source = _write(tmp_path / "complete.jsonl", _group_values())
    data = stream_rollouts(source, config=StreamingConfig(eps=1e-4, std_ddof=1))
    integrity = data["integrity"]
    assert integrity["status"] == "verified"
    assert integrity["reasons"] == []
    assert data["audit"]["verdict"] == "consistent"
    assert data["audit"]["passed"] is True
    assert integrity["sorted_input_verified"] is True
    assert integrity["group_contiguity_verified"] is True
    assert integrity["declared_group_sizes_verified"] is True
    assert integrity["shard_membership_verified"] is True
    for name in (
        "input_order",
        "group_contiguity",
        "run_identity",
        "run_config_fingerprint",
        "shard_membership",
        "shard_order",
        "shard_count",
        "declared_group_sizes",
    ):
        assert integrity["dimensions"][name]["status"] == "verified", name
    assert integrity["dimensions"]["native_schedule"]["applicable"] is False
    assert data["gates"]["status"] == "not_requested"
    assert data["gates"]["exit_code"] == 0


def test_run_identity_conflicts_are_refused_cross_file_group_mix_and_midfile(
    tmp_path: Path,
) -> None:
    rows = _group_values()

    # Same group split across two files, with the second file claiming run B.
    grouped = _shards(tmp_path / "cross", rows, [2, 2])
    second = rows[2:]
    for row in second:
        row["metadata"]["run_id"] = "run-b"
    _write(grouped[1], second)
    with pytest.raises(ValueError, match=r"run_identity_conflict"):
        stream_rollouts(grouped, config=StreamingConfig(eps=1e-4, std_ddof=1))

    # A different group from another run must not be merged either.
    one = _group_values(step=1, group="group-a")
    two = _group_values(step=2, group="group-b")
    for row in two:
        row["metadata"]["run_id"] = "run-b"
    paths = _shards(tmp_path / "mix", one + two, [4, 4])
    with pytest.raises(ValueError, match=r"run_identity_conflict"):
        stream_rollouts(paths, config=StreamingConfig(eps=1e-4, std_ddof=1))

    # The same switch inside one physical file is refused too.
    mixed = _group_values(step=1, group="group-a") + _group_values(step=2, group="group-b")
    for row in mixed[4:]:
        row["metadata"]["run_id"] = "run-b"
    path = _write(tmp_path / "midfile.jsonl", mixed)
    with pytest.raises(ValueError, match=r"run_identity_conflict"):
        stream_rollouts(path, config=StreamingConfig(eps=1e-4, std_ddof=1))


def test_explicit_incompatible_configuration_fingerprints_are_refused(tmp_path: Path) -> None:
    rows = _group_values()
    for row in rows[2:]:
        row["metadata"]["run_config_fingerprint"] = "cfg-b"
    path = _write(tmp_path / "fingerprint.jsonl", rows)
    with pytest.raises(ValueError, match=r"run_config_fingerprint_conflict"):
        stream_rollouts(path, config=StreamingConfig(eps=1e-4, std_ddof=1))

    # Supported alias, and a conflicting pair on the same record.
    rows = _group_values()
    for row in rows:
        del row["metadata"]["run_config_fingerprint"]
        row["metadata"]["config_fingerprint"] = "cfg-alias"
    path = _write(tmp_path / "fingerprint-alias.jsonl", rows)
    assert (
        stream_rollouts(path, config=StreamingConfig(eps=1e-4, std_ddof=1))["integrity"]["status"]
        == "verified"
    )
    rows[0]["metadata"]["run_config_fingerprint"] = "cfg-other"
    path = _write(tmp_path / "fingerprint-two-keys.jsonl", rows)
    with pytest.raises(ValueError, match=r"run_config_fingerprint_conflict"):
        stream_rollouts(path, config=StreamingConfig(eps=1e-4, std_ddof=1))


def test_ordinary_per_step_metadata_variation_is_not_a_run_conflict(tmp_path: Path) -> None:
    rows = _group_values()
    for index, row in enumerate(rows):
        row["metadata"]["training_observation"] = {
            "loss": index / 10,
            "note": f"step-value-{index}",
        }
        row["metadata"]["rank"] = 0
    data = stream_rollouts(
        _write(tmp_path / "varying-metadata.jsonl", rows),
        config=StreamingConfig(eps=1e-4, std_ddof=1),
    )
    assert data["integrity"]["status"] == "verified"
    assert data["audit"]["verdict"] == "consistent"


def test_shard_identity_order_and_count_counterexamples(tmp_path: Path) -> None:
    rows = _group_values()
    paths = _shards(tmp_path / "order", rows, [2, 2])
    # Reverse the supplied physical order while metadata still says 0,1.
    with pytest.raises(ValueError, match=r"shard order|never reordered"):
        stream_rollouts([paths[1], paths[0]], config=StreamingConfig(eps=1e-4, std_ddof=1))

    # A missing index cannot erase conflicting evidence from the other rows.
    partial = [json.loads(line) for line in paths[0].read_text(encoding="utf-8").splitlines()]
    del partial[0]["metadata"]["shard_index"]
    paths[0].write_text("".join(json.dumps(row) + "\n" for row in partial), encoding="utf-8")
    with pytest.raises(ValueError, match="shard order"):
        stream_rollouts([paths[1], paths[0]], config=StreamingConfig(eps=1e-4, std_ddof=1))

    duplicate = _shards(tmp_path / "duplicate", rows, [2, 2])
    for path in duplicate:
        payload = path.read_text(encoding="utf-8")
        path.write_text(payload.replace('"shard_index": 1', '"shard_index": 0'), encoding="utf-8")
    with pytest.raises(ValueError, match=r"index collision"):
        stream_rollouts(duplicate, config=StreamingConfig(eps=1e-4, std_ddof=1))

    out_of_range = _shards(tmp_path / "range", rows, [2, 2])
    payload = out_of_range[1].read_text(encoding="utf-8")
    out_of_range[1].write_text(
        payload.replace('"shard_index": 1', '"shard_index": 2'), encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"out-of-range"):
        stream_rollouts(out_of_range, config=StreamingConfig(eps=1e-4, std_ddof=1))

    gap = _group_values()
    gap_shards = _shards(tmp_path / "gap", gap, [1, 1, 2])
    payload = gap_shards[2].read_text(encoding="utf-8")
    gap_shards[2].write_text(
        payload.replace('"shard_index": 2', '"shard_index": 3'), encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"out-of-range"):
        stream_rollouts(gap_shards, config=StreamingConfig(eps=1e-4, std_ddof=1))

    count_gap = _group_values()
    count_shards = _shards(tmp_path / "count-gap", count_gap, [1, 1, 2])
    payload = count_shards[1].read_text(encoding="utf-8")
    count_shards[1].write_text(
        payload.replace('"shard_count": 3', '"shard_count": 2'), encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"shard_count"):
        stream_rollouts(count_shards, config=StreamingConfig(eps=1e-4, std_ddof=1))

    expected = _shards(tmp_path / "expected", rows, [2, 2])
    with pytest.raises(ValueError, match=r"Expected 3 explicit shards"):
        stream_rollouts(
            expected,
            config=StreamingConfig(eps=1e-4, std_ddof=1),
            expected_shards=3,
        )


def test_inside_shard_changes_empty_shard_and_count_conflicts_are_refused(
    tmp_path: Path,
) -> None:
    rows = _group_values()
    rows[1]["metadata"]["shard_index"] = 1
    path = _write(tmp_path / "inside-index.jsonl", rows)
    with pytest.raises(ValueError, match=r"shard_index_conflict"):
        stream_rollouts(path, config=StreamingConfig(eps=1e-4, std_ddof=1))

    rows = _group_values()
    rows[1]["metadata"]["shard_count"] = 2
    path = _write(tmp_path / "inside-count.jsonl", rows)
    with pytest.raises(ValueError, match=r"shard_count_conflict"):
        stream_rollouts(path, config=StreamingConfig(eps=1e-4, std_ddof=1))

    first = _write(tmp_path / "first.jsonl", _group_values())
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match=r"empty"):
        stream_rollouts([first, empty], config=StreamingConfig(eps=1e-4, std_ddof=1))

    second = tmp_path / "second.jsonl"
    second.write_text("", encoding="utf-8")
    rows = _group_values(step=2, group="group-b")
    for row in rows:
        row["metadata"]["shard_index"] = 1
        row["metadata"]["shard_count"] = 2
    _write(second, rows)
    first_rows = json.loads(first.read_text(encoding="utf-8").splitlines()[0])
    assert first_rows["metadata"]["shard_count"] == 1
    with pytest.raises(ValueError, match=r"declares 1 shards|shard_count"):
        stream_rollouts([first, second], config=StreamingConfig(eps=1e-4, std_ddof=1))


def test_legitimate_cross_shard_group_and_partial_shard_evidence(tmp_path: Path) -> None:
    paths = _shards(tmp_path / "cross-ok", _group_values(), [2, 2])
    data = stream_rollouts(
        paths,
        config=StreamingConfig(eps=1e-4, std_ddof=1),
        limits=StreamingLimits(max_group_records_in_memory=1),
    )
    assert data["total_groups"] == 1 and data["total_records"] == 4
    assert data["integrity"]["status"] == "verified"
    assert data["integrity"]["shard_membership_verified"] is True
    assert data["source"]["shards"][0]["records"] == 2
    assert data["source"]["shards"][1]["records"] == 2
    assert all(
        candidate["source_file_index"] in {1, 2}
        for group in data["groups"]
        for candidate in group["candidates"]
    )

    # Count-only evidence proves the supplied count claim, not per-file identity.
    rows = _group_values()
    for row in rows:
        row["metadata"].pop("shard_index")
        row["metadata"].pop("shard_count")
        row["metadata"]["shard_count"] = 1
    path = _write(tmp_path / "count-only.jsonl", rows)
    data = stream_rollouts(path, config=StreamingConfig(eps=1e-4, std_ddof=1))
    dims = data["integrity"]["dimensions"]
    assert dims["shard_count"]["status"] == "verified"
    assert dims["shard_membership"]["status"] == "unknown"
    assert dims["shard_order"]["status"] == "unknown"
    assert data["integrity"]["status"] == "unknown"
    assert "shard_membership_verified" in data["integrity"]
    assert data["integrity"]["shard_membership_verified"] is False

    # Partial index metadata cannot be promoted to a verified shard identity.
    rows = _group_values()
    rows[0]["metadata"].pop("shard_index")
    path = _write(tmp_path / "partial-index.jsonl", rows)
    data = stream_rollouts(path, config=StreamingConfig(eps=1e-4, std_ddof=1))
    membership = data["integrity"]["dimensions"]["shard_membership"]
    assert membership["status"] == "unknown"
    assert "shard_membership_indices_partial" in membership["reason_codes"]
    assert membership["coverage"]["files_with_partial_index"] == 1
    assert membership["coverage"]["records_with_index"] == 3


def test_count_claim_with_foreign_expected_shard_number_is_refused(tmp_path: Path) -> None:
    paths = _shards(tmp_path / "two", _group_values(), [2, 2])
    with pytest.raises(ValueError, match=r"Expected 3 explicit shards"):
        stream_rollouts(
            paths,
            config=StreamingConfig(eps=1e-4, std_ddof=1),
            expected_shards=3,
        )
    # Matching external count does not fabricate absent index metadata.
    rows = _group_values()
    for row in rows:
        row["metadata"].pop("shard_index")
        row["metadata"].pop("shard_count")
    path = _write(tmp_path / "no-shard-metadata.jsonl", rows)
    data = stream_rollouts(
        path,
        config=StreamingConfig(eps=1e-4, std_ddof=1),
        expected_shards=1,
    )
    assert data["source"]["externally_expected_shards"] == 1
    assert data["integrity"]["dimensions"]["shard_count"]["status"] == "unknown"
    assert data["integrity"]["dimensions"]["shard_count"]["coverage"]["supplied_shards"] == 1


def test_single_file_without_source_metadata_is_unknown_but_observed_rows_audit(
    tmp_path: Path,
) -> None:
    rows = []
    for index in range(4):
        row = _record(
            total=0.0,
            task=0.0,
            logged=0.0,
            group_size=None,
            metadata={},
        )
        row["completion_id"] = f"c{index}"
        rows.append(row)
    data = stream_rollouts(
        _write(tmp_path / "no-metadata.jsonl", rows),
        config=StreamingConfig(eps=1e-4, std_ddof=1),
    )
    integrity = data["integrity"]
    assert data["audit"]["verdict"] == "consistent"
    assert data["audit"]["passed"] is False
    assert integrity["status"] == "unknown"
    assert integrity["declared_group_sizes_verified"] is False
    assert integrity["shard_membership_verified"] is False
    assert "run_identity_missing" in integrity["reasons"]
    assert "group_size_missing" in integrity["reasons"]
    assert integrity["dimensions"]["run_identity"]["coverage"]["records_with_run_id"] == 0


def test_removed_declaration_is_unknown_while_declared_short_group_is_refused(
    tmp_path: Path,
) -> None:
    rows = []
    for index in range(4):
        row = _record(total=0.0, task=0.0, logged=0.0, group_size=None, metadata={})
        row["completion_id"] = f"c{index}"
        rows.append(row)
    three = _write(tmp_path / "three-equal.jsonl", rows[:3])
    data = stream_rollouts(three, config=StreamingConfig(eps=1e-4, std_ddof=1))
    assert data["total_records"] == 3
    assert data["audit"]["verdict"] == "consistent"
    assert data["integrity"]["status"] == "unknown"
    assert data["audit"]["passed"] is False
    assert data["overview"]["total_abs_advantage"] == 0.0

    declared = _write(
        tmp_path / "declared-missing.jsonl",
        [dict(row, group_size=4) for row in rows[:3]],
    )
    with pytest.raises(ValueError, match=r"group_size_mismatch"):
        stream_rollouts(declared, config=StreamingConfig(eps=1e-4, std_ddof=1))


def test_partial_contradictory_and_last_group_declarations(tmp_path: Path) -> None:
    rows = _group_values()
    rows[1]["group_size"] = None
    rows[2]["group_size"] = None
    rows[3]["group_size"] = None
    data = stream_rollouts(
        _write(tmp_path / "partial.jsonl", rows),
        config=StreamingConfig(eps=1e-4, std_ddof=1),
    )
    group = data["integrity"]["dimensions"]["declared_group_sizes"]
    assert group["status"] == "unknown"
    assert "group_size_partial" in group["reason_codes"]
    assert group["coverage"]["groups_fully_declared"] == 0
    assert group["coverage"]["groups_partially_declared"] == 1
    assert group["coverage"]["records_with_declared_group_size"] == 1

    contradictory = _group_values()
    contradictory[1]["group_size"] = 5
    with pytest.raises(ValueError, match=r"stream_conflicting_group_sizes"):
        stream_rollouts(
            _write(tmp_path / "contradictory.jsonl", contradictory),
            config=StreamingConfig(eps=1e-4, std_ddof=1),
        )

    complete = _group_values()
    last = _group_values(step=2, group="group-b")[:3]
    with pytest.raises(ValueError, match=r"group_size_mismatch"):
        stream_rollouts(
            _write(tmp_path / "last-truncated.jsonl", complete + last),
            config=StreamingConfig(eps=1e-4, std_ddof=1),
        )

    # A final group with no declaration is unknown, not refuted: absence is not evidence.
    no_declaration = copy.deepcopy(last)
    for row in no_declaration:
        row["group_size"] = None
    data = stream_rollouts(
        _write(tmp_path / "last-undeclared.jsonl", complete + no_declaration),
        config=StreamingConfig(eps=1e-4, std_ddof=1),
    )
    assert data["integrity"]["dimensions"]["declared_group_sizes"]["status"] == "unknown"
    assert (
        data["integrity"]["dimensions"]["declared_group_sizes"]["coverage"]["groups_fully_declared"]
        == 1
    )


def test_gate_exit_codes_and_priority_on_tiny_input(tmp_path: Path) -> None:
    source = _write(tmp_path / "tiny.jsonl", _group_values())
    original = _sha(source)
    for name, flags, expected in (
        ("default", (), 0),
        ("numeric-gate", ("--fail-on", "inconsistent"), 0),
        ("strict", ("--strict-integrity",), 0),
        ("both", ("--fail-on", "inconsistent", "--strict-integrity"), 0),
    ):
        process, html, backend = _run_cli(tmp_path, [source], name, *flags)
        assert process.returncode == expected, (name, process.stdout, process.stderr)
        payload = _json(backend)
        assert payload["integrity"]["status"] == "verified"
        assert payload["audit"]["verdict"] == "consistent"
        assert payload["gates"]["exit_code"] == expected
        assert payload["gates"]["status"] in {"passed", "not_requested"}
        assert "audit consistent · integrity verified" in process.stdout
        text = html.read_text(encoding="utf-8")
        assert f'"version":"{__version__}"' in text
        if flags:
            assert '"exit_code":0' in text
    assert _sha(source) == original


def test_damaged_logged_advantage_default_report_gate_and_traceability(tmp_path: Path) -> None:
    rows = _group_values()
    rows[0]["logged_advantage"] = 9.0
    source = _write(tmp_path / "damaged.jsonl", rows)
    original = _sha(source)
    default, html, backend = _run_cli(tmp_path, [source], "damaged-default")
    assert default.returncode == 0, default.stderr
    payload = _json(backend)
    assert payload["audit"]["verdict"] == "inconsistent"
    assert payload["integrity"]["status"] == "verified"
    assert payload["gates"]["status"] == "not_requested"
    group = next(item for item in payload["groups"] if item["group_id"] == "group-a")
    candidate = next(item for item in group["candidates"] if item["completion_id"] == "candidate-0")
    assert candidate["source_file"] == "damaged.jsonl"
    assert candidate["source_file_index"] == 1
    assert candidate["source_line"] == 1
    assert candidate["confirmed_inconsistent"] is True
    assert abs(candidate["recomputed_advantage"] - candidate["logged_advantage"]) > 1e-4
    assert "confirmed_audit_mismatch" in group["anomaly_types"]
    text = html.read_text(encoding="utf-8")
    assert '"verdict":"inconsistent"' in text

    gated, html2, backend2 = _run_cli(
        tmp_path,
        [source],
        "damaged-gated",
        "--fail-on",
        "inconsistent",
        "--strict-integrity",
    )
    assert gated.returncode == 10, (gated.stdout, gated.stderr)
    assert html2.exists() and backend2.exists()
    assert _json(backend2)["gates"] == {
        "fail_on": "inconsistent",
        "strict_integrity": True,
        "status": "failed",
        "exit_code": 10,
        "reasons": ["audit_inconsistent"],
        "audit_verdict": "inconsistent",
        "integrity_status": "verified",
    }
    assert "Report was persisted before the gate exit code was returned." in gated.stdout
    assert _sha(source) == original
    embedded = html2.read_text(encoding="utf-8")
    assert '"status":"failed"' in embedded
    assert '"exit_code":10' in embedded
    assert "CI gate: " in embedded


def test_missing_advantage_unknown_integrity_and_gate_precedence(tmp_path: Path) -> None:
    rows = _group_values()
    rows[1]["logged_advantage"] = None
    source = _write(tmp_path / "missing-advantage.jsonl", rows)
    default, _, backend = _run_cli(tmp_path, [source], "missing-default")
    assert default.returncode == 0
    payload = _json(backend)
    assert payload["audit"]["verdict"] == "insufficient_evidence"
    assert payload["integrity"]["status"] == "verified"
    assert payload["gates"]["exit_code"] == 0

    gated, _, backend = _run_cli(
        tmp_path, [source], "missing-gated", "--fail-on", "inconsistent", "--strict-integrity"
    )
    assert gated.returncode == 11, (gated.stdout, gated.stderr)
    gate = _json(backend)["gates"]
    assert gate["exit_code"] == 11
    assert "logged_advantage_or_audit_evidence_missing" in gate["reasons"]
    assert gate["integrity_status"] == "verified"

    # Unknown completeness alone is exit 12 in strict mode but remains exit 0 by default.
    no_meta = []
    for index in range(4):
        row = _record(total=0.0, task=0.0, logged=0.0, group_size=None, metadata={})
        row["completion_id"] = f"c{index}"
        no_meta.append(row)
    no_meta[1]["logged_advantage"] = None
    unknown = _write(tmp_path / "unknown.jsonl", no_meta)
    plain, _, _ = _run_cli(tmp_path, [unknown], "unknown-default")
    assert plain.returncode == 0
    strict, _, strict_json = _run_cli(tmp_path, [unknown], "unknown-strict", "--strict-integrity")
    assert strict.returncode == 12
    assert _json(strict_json)["gates"]["reasons"] == ["integrity_unknown"]
    both, _, both_json = _run_cli(
        tmp_path, [unknown], "unknown-both", "--fail-on", "inconsistent", "--strict-integrity"
    )
    assert both.returncode == 11  # Insufficient audit evidence precedes integrity at exit 11.
    assert "integrity_unknown" in _json(both_json)["gates"]["reasons"]

    # Numeric inconsistency has priority over integrity in the combined gate.
    no_meta[0]["total_reward"] = 0.25
    no_meta[0]["aux_rewards"] = {"style": 0.25}
    no_meta[0]["logged_advantage"] = 9.0
    broken_unknown = _write(tmp_path / "broken-unknown.jsonl", no_meta)
    priority, _, priority_json = _run_cli(
        tmp_path,
        [broken_unknown],
        "priority",
        "--fail-on",
        "inconsistent",
        "--strict-integrity",
    )
    assert priority.returncode == 10
    assert _json(priority_json)["gates"]["reasons"] == ["audit_inconsistent", "integrity_unknown"]


def test_structural_failure_preserves_inputs_and_existing_outputs(tmp_path: Path) -> None:
    rows = _group_values()
    for row in rows[2:]:
        row["metadata"]["run_id"] = "run-b"
    source = _write(tmp_path / "conflict.jsonl", rows)
    original = _sha(source)
    html = tmp_path / "existing.html"
    backend = tmp_path / "existing.json"
    html.write_text("old-html-sentinel", encoding="utf-8")
    backend.write_text("old-json-sentinel", encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "verirl.cli",
            "stream",
            str(source),
            "--out",
            str(html),
            "--json",
            str(backend),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert process.returncode == 3
    assert "run_identity_conflict" in process.stderr
    assert _sha(source) == original
    assert html.read_text(encoding="utf-8") == "old-html-sentinel"
    assert backend.read_text(encoding="utf-8") == "old-json-sentinel"


def test_cli_parameter_io_path_and_privacy_failures_are_safe(tmp_path: Path) -> None:
    rows = _group_values()
    marker = "C:/V53_PRIVATE/私有用户/secret-record-42.txt"
    for index, row in enumerate(rows):
        row["group_id"] = marker
        row["prompt_id"] = marker
        row["completion_id"] = f"{marker}-{index}"
        row["prompt"] = marker
        row["completion"] = marker
        row["metadata"]["run_id"] = marker
        row["metadata"]["run_config_fingerprint"] = marker
    source = _write(tmp_path / "private.jsonl", rows)
    original = _sha(source)
    html = tmp_path / "private.html"
    backend = tmp_path / "private.json"
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    base = [sys.executable, "-m", "verirl.cli", "stream", str(source)]

    missing = subprocess.run(
        [*base, "--eps", "0", "--out", str(tmp_path / "missing.html")],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert missing.returncode == 2
    assert "error[stream_parameters]" in missing.stderr
    assert not (tmp_path / "missing.html").exists()

    not_found = subprocess.run(
        [
            sys.executable,
            "-m",
            "verirl.cli",
            "stream",
            str(tmp_path / "does-not-exist.jsonl"),
            "--out",
            str(tmp_path / "not-found.html"),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert not_found.returncode == 4
    assert str(tmp_path) not in not_found.stderr
    assert not (tmp_path / "not-found.html").exists()

    conflict = subprocess.run(
        [*base, "--out", str(source)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert conflict.returncode == 3
    assert "--out" in conflict.stderr and "protected input" in conflict.stderr
    assert str(tmp_path) not in conflict.stderr and marker not in conflict.stderr
    assert _sha(source) == original

    generated = subprocess.run(
        [
            *base,
            "--out",
            str(html),
            "--json",
            str(backend),
            "--include-samples",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert generated.returncode == 0, (generated.stdout, generated.stderr)
    combined = html.read_text(encoding="utf-8") + backend.read_text(encoding="utf-8")
    for secret in (marker, "V53_PRIVATE", "私有用户", "secret-record-42", str(tmp_path)):
        assert secret not in combined, secret
    assert "[REDACTED_PATH]" in combined
    assert _sha(source) == original

    # Structural messages also avoid raw group/completion/file values.
    conflict_rows = _group_values()
    for row in conflict_rows:
        row["group_id"] = marker
    conflict_rows[1]["completion_id"] = conflict_rows[0]["completion_id"]
    invalid = _write(tmp_path / "private-conflict.jsonl", conflict_rows)
    failed, _, _ = _run_cli(tmp_path, [invalid], "private-conflict")
    assert failed.returncode == 3
    assert "V53_PRIVATE" not in failed.stderr and "私有用户" not in failed.stderr
    assert str(tmp_path) not in failed.stderr


def test_legacy_report_without_dimensions_is_never_promoted(tmp_path: Path) -> None:
    legacy = {
        "total_records": 4,
        "integrity": {
            "sorted_input_verified": True,
            "group_contiguity_verified": True,
            "declared_group_sizes_verified": True,
            "shard_membership_verified": True,
            "schedule_verified": True,
            "content_complete": True,
        },
    }
    view = normalize_integrity_evidence(legacy)
    assert view["status"] == "unknown"
    assert view["legacy_report"] is True
    assert view["legacy_booleans_ignored"] is True
    assert view["sorted_input_verified"] is False
    assert view["declared_group_sizes_verified"] is False
    assert view["schedule_verified"] is None
    assert all(item["status"] == "unknown" for item in view["dimensions"].values())
    assert all(
        "legacy_report_missing_dimensions" in item["reason_codes"]
        for item in view["dimensions"].values()
    )
    historical = ROOT / "examples/v5_3_smollm2_360m_stream.json"
    old = normalize_integrity_evidence(json.loads(historical.read_text(encoding="utf-8")))
    assert old["status"] == "unknown" and old["legacy_report"] is True


def test_round_trip_report_and_gate_are_consistent_for_programmatic_api(tmp_path: Path) -> None:
    rows = _group_values()
    source = _write(tmp_path / "programmatic.jsonl", rows)
    data = stream_rollouts(
        source,
        config=StreamingConfig(eps=1e-4, std_ddof=1),
        fail_on="inconsistent",
        strict_integrity=True,
    )
    assert data["gates"]["status"] == "passed"
    assert data["gates"]["exit_code"] == 0
    assert (
        data["integrity"]["dimensions"]["run_identity"]["coverage"]["records_with_run_id"]
        == data["total_records"]
    )
    with pytest.raises(ValueError, match="fail_on"):
        stream_rollouts(source, fail_on="anything")


def test_gate_api_maps_unavailable_audit_to_exit_11_without_promoting_old_reports() -> None:
    legacy = {
        "total_records": 4,
        "integrity": {"sorted_input_verified": True},
        "audit": {"available": False, "verdict": "unavailable"},
    }
    gate = evaluate_stream_gates(legacy, fail_on="inconsistent", strict_integrity=True)
    assert gate["exit_code"] == 11
    assert gate["reasons"] == ["audit_unavailable", "integrity_unknown"]
    assert gate["status"] == "failed"
    clean_legacy = {
        "total_records": 4,
        "integrity": {"sorted_input_verified": True},
        "audit": {"available": True, "verdict": "consistent"},
    }
    assert evaluate_stream_gates(clean_legacy, fail_on="inconsistent")["exit_code"] == 0
    assert evaluate_stream_gates(clean_legacy, strict_integrity=True)["exit_code"] == 12
