from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from verirl.schema import RolloutValidationError, load_rollouts
from verirl.streaming import (
    StreamingConfig,
    StreamingLimits,
    stream_rollouts,
)
from verirl.visualization import WorkbenchExperiment, build_workbench_data

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "examples/v5_1_trl_math_100g_rollouts.jsonl"


def _lines(path: Path, count: int | None = None) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return lines if count is None else lines[:count]


def _write_lines(path: Path, lines: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8", newline="\n")
    return path


def _record(
    *,
    step: int,
    group: str,
    candidate: int,
    group_size: int = 4,
    total: float = 0.0,
    task: float | None = 0.0,
    logged: float | None = None,
    metadata: dict[str, object] | None = None,
    prompt_id: str | None = None,
) -> dict[str, object]:
    return {
        "step": step,
        "prompt_id": prompt_id or f"prompt-{group}",
        "group_id": group,
        "completion_id": f"c{candidate}",
        "prompt": f"synthetic prompt {group}",
        "completion": f"synthetic completion {candidate}",
        "completion_tokens": 3,
        "task_reward": task,
        "aux_rewards": {"style": (total - (task or 0.0)) / 0.25 if total >= (task or 0.0) else 0.0},
        "total_reward": total,
        "action_type": "answer",
        "error_tag": "none",
        "eval_success": None,
        "logged_advantage": logged,
        "aux_weights": {"style": 0.25},
        "group_size": group_size,
        "source_line": candidate + 1,
        "source_fields": {},
        "truncated": False,
        "metadata": {"synthetic": True, **(metadata or {})},
    }


def _write_records(path: Path, records: list[dict[str, object]]) -> Path:
    return _write_lines(path, [json.dumps(row) for row in records])


def _mean_std(rows: list[dict[str, object]], ddof: int) -> tuple[float, float]:
    totals = [float(row["total_reward"]) for row in rows]
    count = len(totals)
    mean = math.fsum(value / count for value in totals)
    centered = [value - mean for value in totals]
    scale = max(abs(value) for value in centered)
    if scale == 0.0:
        return mean, 0.0
    variance = math.fsum((value / scale) ** 2 for value in centered) / (count - ddof)
    return mean, scale * math.sqrt(variance)


def _batch_record(
    *,
    step: int,
    group: str,
    candidate: int,
    batch_id: str,
    groups: int,
    batch_std: float,
    task: float | None = None,
) -> dict[str, object]:
    index = candidate + (int(group.split("g")[-1]) % groups) * 4
    value = [0.0, 0.25, 0.5, 0.75][index % 4]
    metadata = {
        "native_grouping": {
            "advantage_batch_id": batch_id,
            "batch_boundaries_verified": True,
            "schedule_verified": True,
            "content_complete": True,
        }
    }
    return _record(
        step=step,
        group=group,
        candidate=candidate,
        total=value,
        task=(value if task is None else task),
        metadata=metadata,
    )


def _close(left: float | None, right: float | None, tolerance: float = 1e-12) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return abs(left - right) <= tolerance


def test_v53_stream_matches_full_backend_on_public_real_a() -> None:
    full = build_workbench_data(
        [
            WorkbenchExperiment(
                label="A",
                records=load_rollouts(PUBLIC),
                normalization="group",
                eps=0.0001,
                std_ddof=1,
                tolerance=1e-5,
            )
        ]
    )["experiments"][0]
    stream = stream_rollouts(
        PUBLIC,
        config=StreamingConfig(eps=0.0001, std_ddof=1, tolerance=1e-5),
        limits=StreamingLimits(max_detail_groups=5, max_candidates_per_group=2),
    )
    for key in (
        "total_records",
        "num_steps",
        "total_groups",
        "total_zero_var_groups",
        "task_zero_var_groups",
        "all_wrong_aux_var_groups",
        "effective_contrast_groups",
        "mean_total_reward",
        "mean_task_reward",
        "mean_aux_reward",
        "total_abs_advantage",
        "scaled_total_abs_advantage",
        "all_wrong_aux_abs_advantage",
        "aux_advantage_ratio",
        "scaled_01x_aux_advantage_ratio",
        "eval_labeled_records",
    ):
        assert _close(stream["overview"][key], full["overview"][key]), key
    for key in (
        "verdict",
        "total_groups",
        "compared_groups",
        "within_tolerance_groups",
        "records_with_logged_advantage",
        "records_missing_logged_advantage",
        "max_abs_deviation",
        "schedule_verified",
        "content_complete",
    ):
        assert stream["audit"][key] == full["audit"][key], key
    assert stream["groups_displayed"] == 5
    assert stream["groups_total"] == 100 and stream["groups_truncated"] is True
    assert max(len(group["candidates"]) for group in stream["groups"]) == 2
    assert stream["group_stats"] == full["group_stats"]


@pytest.mark.skipif(
    not (ROOT / "runs/v5_2/real/C1_none/rollouts.jsonl").exists(),
    reason="historical real C normalization evidence is local-only",
)
@pytest.mark.parametrize("label,mode,ddof", [("C1_none", "none", 1), ("C2_batch", "batch", 1)])
def test_v53_stream_real_none_and_batch_match_full_audit(label: str, mode: str, ddof: int) -> None:
    source = ROOT / "runs/v5_2/real" / label / "rollouts.jsonl"
    full = build_workbench_data(
        [
            WorkbenchExperiment(
                label=label,
                records=load_rollouts(source),
                normalization=mode,
                eps=0.0001,
                std_ddof=ddof,
                tolerance=1e-5,
            )
        ]
    )["experiments"][0]
    stream = stream_rollouts(
        source,
        config=StreamingConfig(normalization=mode, eps=0.0001, std_ddof=ddof, tolerance=1e-5),
    )
    assert stream["audit"]["verdict"] == full["audit"]["verdict"] == "consistent"
    assert _close(stream["audit"]["max_abs_deviation"], full["audit"]["max_abs_deviation"])
    assert _close(stream["total_abs_advantage"], full["overview"]["total_abs_advantage"])
    assert _close(
        stream["scaled_total_abs_advantage"], full["overview"]["scaled_total_abs_advantage"]
    )


def test_v53_explicit_shards_cross_file_groups_and_spill_match_single_file(
    tmp_path: Path,
) -> None:
    lines = _lines(PUBLIC, 40)
    single = _write_lines(tmp_path / "single.jsonl", lines)
    paths = [
        _write_lines(tmp_path / "part-000.jsonl", lines[:7]),
        _write_lines(tmp_path / "part-001.jsonl", lines[7:18]),
        _write_lines(tmp_path / "part-002.jsonl", lines[18:]),
    ]
    cfg = StreamingConfig(eps=0.0001, std_ddof=1)
    expected = stream_rollouts(single, config=cfg)
    split = stream_rollouts(
        paths,
        config=cfg,
        expected_shards=3,
        limits=StreamingLimits(max_group_records_in_memory=1),
    )
    for key in (
        "total_records",
        "total_groups",
        "num_steps",
        "mean_total_reward",
        "total_abs_advantage",
        "scaled_total_abs_advantage",
        "all_wrong_aux_abs_advantage",
    ):
        assert _close(split[key], expected[key]), key
    assert split["audit"]["verdict"] == expected["audit"]["verdict"] == "consistent"
    assert split["audit"]["max_abs_deviation"] == expected["audit"]["max_abs_deviation"]
    assert split["group_stats"] == expected["group_stats"]
    assert split["source"]["shard_count"] == 3
    assert [row["records"] for row in split["source"]["shards"]] == [7, 11, 22]
    assert split["resources"]["temporary_disk_peak_bytes"] > 0
    assert split["groups"][0]["candidates"][0]["source_file_index"] in {1, 2, 3}


def test_v53_single_large_group_uses_disk_and_bounded_candidate_detail(tmp_path: Path) -> None:
    count = 5000
    rows = []
    for index in range(count):
        task = float(index % 2)
        total = task + 0.25 * float(index % 3)
        rows.append(
            _record(
                step=7,
                group="huge-group",
                candidate=index,
                group_size=count,
                total=total,
                task=task,
            )
        )
    mean, std = _mean_std(rows, 1)
    for row in rows:
        row["logged_advantage"] = (float(row["total_reward"]) - mean) / (std + 0.0001)
        row["completion_id"] = f"c{int(row['completion_id'][1:]):05d}"
    path = _write_records(tmp_path / "huge.jsonl", rows)
    data = stream_rollouts(
        path,
        config=StreamingConfig(eps=0.0001, std_ddof=1),
        limits=StreamingLimits(
            max_detail_groups=2,
            max_candidates_per_group=3,
            max_group_records_in_memory=8,
        ),
        temp_dir=tmp_path / "temp",
    )
    assert data["total_records"] == count and data["total_groups"] == 1
    assert data["groups"][0]["group_id"] == "huge-group"
    assert data["groups"][0]["observed_records"] == count
    assert len(data["groups"][0]["candidates"]) == 3
    assert data["groups"][0]["candidates_total"] == count
    assert data["groups"][0]["candidates_truncated"] is True
    assert data["groups"][0]["source_lines_total"] == count
    assert data["audit"]["verdict"] == "consistent"
    assert data["resources"]["temporary_disk_peak_bytes"] > 0
    expected_abs = math.fsum(abs(float(row["logged_advantage"])) for row in rows)
    assert _close(data["total_abs_advantage"], expected_abs, 1e-8)


def test_v53_spilled_group_rejects_duplicate_ids_and_cleans_temporary_files(
    tmp_path: Path,
) -> None:
    rows = [
        _record(step=1, group="spilled", candidate=index, group_size=11, total=float(index))
        for index in range(10)
    ]
    # This ID was spilled into the disk uniqueness index before the duplicate arrives.
    rows.append(dict(rows[0]))
    source = _write_records(tmp_path / "duplicate-after-spill.jsonl", rows)
    temp_parent = tmp_path / "temp"
    temp_parent.mkdir()
    with pytest.raises(ValueError, match=r"stream_duplicate_completion_id"):
        stream_rollouts(
            source,
            config=StreamingConfig(std_ddof=0),
            limits=StreamingLimits(max_group_records_in_memory=4),
            temp_dir=temp_parent,
        )
    assert list(temp_parent.iterdir()) == []


def test_v53_rank_prompt_size_and_duplicate_conflicts_fail(tmp_path: Path) -> None:
    base = [_record(step=1, group="g", candidate=i) for i in range(4)]
    cases: list[tuple[list[dict[str, object]], str]] = []
    rank = [dict(row) for row in base]
    for row in rank:
        row["metadata"] = {"synthetic": True, "rank": 0}
    rank[1]["metadata"] = {"synthetic": True, "rank": 1}
    cases.append((rank, "conflicting rank"))
    prompt = [dict(row) for row in base]
    prompt[1]["prompt_id"] = "different-prompt"
    cases.append((prompt, "conflicting prompt"))
    size = [dict(row) for row in base]
    size[1]["group_size"] = 5
    cases.append((size, "conflicting declared sizes"))
    duplicate = [dict(row) for row in base]
    duplicate[1]["completion_id"] = duplicate[0]["completion_id"]
    cases.append((duplicate, "Duplicate completion_id"))
    for index, (rows, expected) in enumerate(cases):
        path = _write_records(tmp_path / f"conflict-{index}.jsonl", rows)
        with pytest.raises(ValueError, match=expected):
            stream_rollouts(path, config=StreamingConfig(std_ddof=0))


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("tail", "declared 4 records"),
        ("next-group", "declared 4 records"),
        ("unsorted", "not sorted"),
        ("corrupt", "invalid JSON"),
        ("empty", "empty"),
    ],
)
def test_v53_malformed_or_incomplete_input_fails_closed(
    tmp_path: Path, kind: str, expected: str
) -> None:
    path = tmp_path / f"{kind}.jsonl"
    if kind == "empty":
        path.write_text("", encoding="utf-8")
    elif kind == "corrupt":
        _write_lines(path, ['{"broken":'])
    elif kind == "unsorted":
        rows = [_record(step=2, group="b", candidate=i) for i in range(4)]
        rows += [_record(step=1, group="c", candidate=i) for i in range(4)]
        _write_records(path, rows)
    elif kind == "tail":
        _write_records(path, [_record(step=1, group="g", candidate=i) for i in range(3)])
    else:
        rows = [_record(step=1, group="a", candidate=i) for i in range(3)]
        rows += [_record(step=1, group="b", candidate=i) for i in range(4)]
        _write_records(path, rows)
    with pytest.raises((ValueError, RolloutValidationError), match=expected):
        stream_rollouts(path, config=StreamingConfig(std_ddof=0))


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("expected", "Expected 3 explicit shards"),
        ("declared", "declares 1 shards"),
        ("duplicate-index", "index collision"),
    ],
)
def test_v53_missing_or_duplicate_shard_manifest_is_rejected(
    tmp_path: Path, kind: str, expected: str
) -> None:
    metadata = {"shard_count": 2 if kind in {"expected", "duplicate-index"} else 1}
    if kind == "duplicate-index":
        metadata["shard_index"] = 0
    rows_first = [
        _record(
            step=1,
            group="g",
            candidate=index,
            metadata=metadata,
        )
        for index in range(4)
    ]
    rows_second = [
        _record(
            step=2,
            group="h",
            candidate=index,
            metadata=metadata,
        )
        for index in range(4)
    ]
    first = _write_records(tmp_path / "first.jsonl", rows_first)
    second = _write_records(tmp_path / "second.jsonl", rows_second)
    kwargs = {"expected_shards": 3} if kind == "expected" else {}
    with pytest.raises(ValueError, match=expected):
        stream_rollouts([first, second], config=StreamingConfig(std_ddof=0), **kwargs)


def test_v53_batch_waits_for_full_verified_batch_and_rejects_reappearance(
    tmp_path: Path,
) -> None:
    # Four groups, one verified batch, with values varying across the batch.
    groups = []
    for group_index in range(4):
        rows = [
            _batch_record(
                step=1,
                group=f"synthetic_g{group_index}",
                candidate=candidate,
                batch_id="batch-0",
                groups=4,
                batch_std=1.0,
            )
            for candidate in range(4)
        ]
        groups.extend(rows)
    totals = [float(row["total_reward"]) for row in groups]
    count = len(totals)
    overall_mean = math.fsum(value / count for value in totals)
    scale = max(abs(value - overall_mean) for value in totals)
    batch_std = scale * math.sqrt(
        math.fsum(((value - overall_mean) / scale) ** 2 for value in totals) / (count - 1)
    )
    for row in groups:
        group_number = int(str(row["group_id"]).split("g")[-1])
        siblings = [groups[group_number * 4 + i] for i in range(4)]
        group_mean = math.fsum(float(item["total_reward"]) for item in siblings) / 4
        row["logged_advantage"] = (float(row["total_reward"]) - group_mean) / (batch_std + 0.0001)
    source = _write_records(tmp_path / "batch.jsonl", groups)
    data = stream_rollouts(
        source,
        config=StreamingConfig(normalization="batch", eps=0.0001, std_ddof=1, tolerance=1e-5),
    )
    assert data["total_groups"] == 4 and data["total_records"] == 16
    assert data["audit"]["verdict"] == "consistent"
    assert data["audit"]["max_abs_deviation"] < 1e-12
    assert data["audit"]["schedule_verified"] is True
    assert data["audit"]["content_complete"] is True

    # The same verified ID may not reappear after another batch was closed.
    other = []
    for group_index, batch in enumerate(("batch-0", "batch-1", "batch-0")):
        other.extend(
            _batch_record(
                step=1,
                group=f"other_g{group_index}",
                candidate=candidate,
                batch_id=batch,
                groups=3,
                batch_std=1.0,
            )
            for candidate in range(4)
        )
    bad = _write_records(tmp_path / "batch-gap.jsonl", other)
    with pytest.raises(ValueError, match="non-contiguous"):
        stream_rollouts(bad, config=StreamingConfig(normalization="batch", std_ddof=1))

    bounded = _write_records(tmp_path / "batch-bounded.jsonl", groups[:8])
    with pytest.raises(ValueError, match="max-batch-records"):
        stream_rollouts(
            bounded,
            config=StreamingConfig(normalization="batch", std_ddof=1),
            limits=StreamingLimits(max_batch_records=4),
        )


def test_v53_interruption_and_disk_bound_leave_no_temporary_group_files(
    tmp_path: Path,
) -> None:
    rows = [_record(step=1, group="g", candidate=i, group_size=5) for i in range(4)]
    source = _write_records(tmp_path / "tail.jsonl", rows)
    temp_parent = tmp_path / "temp"
    temp_parent.mkdir()
    with pytest.raises(ValueError, match="declared 5 records"):
        stream_rollouts(
            source,
            temp_dir=temp_parent,
            limits=StreamingLimits(max_group_records_in_memory=2),
            config=StreamingConfig(std_ddof=0),
        )
    assert list(temp_parent.iterdir()) == []

    complete = [_record(step=1, group="g", candidate=i) for i in range(4)]
    for index, row in enumerate(complete):
        row["total_reward"] = float(index) / 4
        row["aux_rewards"] = {"style": float(index)}
    source2 = _write_records(tmp_path / "disk-bound.jsonl", complete)
    with pytest.raises(ValueError, match="temporary disk bound"):
        stream_rollouts(
            source2,
            limits=StreamingLimits(max_group_records_in_memory=1, max_temp_bytes=10),
            config=StreamingConfig(std_ddof=0),
        )
    assert list(temp_parent.iterdir()) == []


def test_v53_stream_cli_protects_shards_and_hides_private_samples(tmp_path: Path) -> None:
    source = tmp_path / "private.jsonl"
    rows = [
        _record(
            step=1,
            group="alpha",
            candidate=index,
            total=float(index) / 4,
            task=0.0,
            prompt_id="C:/V53_PRIVATE/私有 文件/记录 42.txt",
        )
        for index in range(4)
    ]
    for row in rows:
        row["aux_rewards"] = {"style": float(row["total_reward"]) / 0.25}
        row["completion"] = "C:/V53_PRIVATE/私有 文件/回答 42.txt"
    _write_records(source, rows)
    original = hashlib.sha256(source.read_bytes()).hexdigest()
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    command = [
        sys.executable,
        "-m",
        "verirl.cli",
        "stream",
        str(source),
        "--out",
        str(source),
    ]
    protected = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert protected.returncode != 0
    assert "--out" in protected.stderr and "protected input" in protected.stderr
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original

    html = tmp_path / "stream.html"
    backend = tmp_path / "stream.json"
    generated = subprocess.run(
        [
            *command[:5],
            "--include-samples",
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
    assert generated.returncode == 0, generated.stderr
    text = html.read_text(encoding="utf-8") + backend.read_text(encoding="utf-8")
    assert "V53_PRIVATE" not in text
    assert "私有 文件" not in text
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original
    data = json.loads(backend.read_text(encoding="utf-8"))
    assert data["groups"][0]["candidates"][0]["text_hidden"] is False
    assert "[REDACTED_PATH]" in data["groups"][0]["candidates"][0]["completion"]
