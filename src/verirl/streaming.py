"""Bounded-memory, fail-closed diagnostics for canonically ordered JSONL logs.

The first V5.3 contract is deliberately explicit: one logical run consists of
explicitly ordered shards whose records are nondecreasing by ``(step, group_id)``.
Groups may span chunk, line-buffer and file boundaries but never interleave.
Only one group is held in memory; a large group spills to a private temporary
file and is rescanned to preserve two-pass numerical definitions.  Batch
normalization waits for the entire verified batch and has an explicit in-flight
record bound.  No input file is ever opened for writing.
"""

from __future__ import annotations

import hashlib
import heapq
import math
import os
import pickle
import sqlite3
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from verirl.diagnostics.advantages import (
    compute_normalized_advantages,
    validate_normalization,
    verified_batch_id,
)
from verirl.numerics import (
    finite_fsum,
    require_ddof,
    require_integer,
    require_nonnegative_finite,
    require_positive_finite,
    require_real,
    stable_mean_std,
    strict_json_loads,
)
from verirl.schema import RolloutRecord, RolloutValidationError
from verirl.visualization.data import _sanitize_nested
from verirl.visualization.sanitize import sanitize_label, sanitize_text


@dataclass(frozen=True, slots=True)
class StreamingConfig:
    """Numerical settings shared with the full diagnostic/audit definitions."""

    normalization: str = "group"
    eps: float = 1e-8
    std_ddof: int = 0
    tolerance: float = 1e-5
    task_success_threshold: float = 0.5
    std_tol: float = 1e-12
    config_source: str = "api:stream"

    def __post_init__(self) -> None:
        validate_normalization(self.normalization)
        require_positive_finite(self.eps, "eps")
        require_ddof(self.std_ddof)
        require_nonnegative_finite(self.tolerance, "tolerance")
        require_real(self.task_success_threshold, "task_success_threshold")
        require_nonnegative_finite(self.std_tol, "std_tol")
        if not isinstance(self.config_source, str) or not self.config_source:
            raise ValueError("config_source must be a non-empty string.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "normalization": self.normalization,
            "eps": self.eps,
            "std_ddof": self.std_ddof,
            "tolerance": self.tolerance,
            "task_success_threshold": self.task_success_threshold,
            "std_tol": self.std_tol,
            "config_source": self.config_source,
        }


@dataclass(frozen=True, slots=True)
class StreamingLimits:
    """Bounds for detail, in-flight state and temporary disk, never aggregates."""

    max_detail_groups: int = 100
    max_candidates_per_group: int = 50
    max_source_lines_per_group: int = 40
    max_group_records_in_memory: int = 4096
    max_batch_records: int = 100_000
    max_temp_bytes: int = 2 * 1024 * 1024 * 1024

    def __post_init__(self) -> None:
        for name in (
            "max_detail_groups",
            "max_candidates_per_group",
            "max_source_lines_per_group",
            "max_group_records_in_memory",
            "max_batch_records",
            "max_temp_bytes",
        ):
            require_integer(getattr(self, name), name, minimum=1)

    def to_dict(self) -> dict[str, int]:
        return {
            "max_detail_groups": self.max_detail_groups,
            "max_candidates_per_group": self.max_candidates_per_group,
            "max_source_lines_per_group": self.max_source_lines_per_group,
            "max_group_records_in_memory": self.max_group_records_in_memory,
            "max_batch_records": self.max_batch_records,
            "max_temp_bytes": self.max_temp_bytes,
        }


class _NeumaierSum:
    def __init__(self) -> None:
        self.total = 0.0
        self.correction = 0.0

    def add(self, value: float) -> None:
        updated = self.total + value
        if abs(self.total) >= abs(value):
            self.correction += (self.total - updated) + value
        else:
            self.correction += (value - updated) + self.total
        self.total = updated

    def value(self) -> float:
        result = self.total + self.correction
        if not math.isfinite(result):
            raise ValueError("Numeric overflow while aggregating a streaming sum.")
        return float(result)


class _GroupBuffer:
    """One group's records, spilling only when the in-memory bound is reached."""

    def __init__(
        self,
        engine: _Engine,
        *,
        step: int,
        group_id: str,
    ) -> None:
        self.engine = engine
        self.step = step
        self.group_id = group_id
        self.records: list[tuple[RolloutRecord, int, str, int]] = []
        self.count = 0
        self.spilled = False
        self.path: Path | None = None
        self.bytes = 0
        self.prompt_id: str | None = None
        self.declared_size: int | None = None
        self.rank: int | None = None
        self.batch_id: str | None = None
        self.source_lines: list[int] = []
        self.seen_ids: set[str] = set()
        self.id_path: Path | None = None
        self.id_conn: sqlite3.Connection | None = None
        self.id_bytes = 0

    def add(self, record: RolloutRecord, shard_index: int, shard_name: str, line: int) -> None:
        if self.prompt_id is None:
            self.prompt_id = record.prompt_id
        elif record.prompt_id != self.prompt_id:
            raise ValueError(
                f"Group {record.group_id!r} at step {record.step} contains conflicting prompt IDs."
            )
        if record.group_size is not None:
            if self.declared_size is None:
                self.declared_size = record.group_size
            elif self.declared_size != record.group_size:
                raise ValueError(
                    f"Group {record.group_id!r} at step {record.step} has conflicting "
                    "declared sizes."
                )
        rank = _rank(record)
        if rank is not None:
            if self.rank is None:
                self.rank = rank
            elif self.rank != rank:
                raise ValueError(
                    f"Group {record.group_id!r} at step {record.step} has conflicting rank values."
                )
        if self.engine.config.normalization == "batch":
            batch_id = verified_batch_id(record)
            if self.batch_id is None:
                self.batch_id = batch_id
            elif self.batch_id != batch_id:
                raise ValueError(
                    f"Group {record.group_id!r} at step {record.step} spans verified batches."
                )
        completion_id = record.completion_id
        if self.id_conn is None:
            if completion_id in self.seen_ids:
                raise ValueError(
                    f"Duplicate completion_id {completion_id!r} in group "
                    f"{record.group_id!r} at step {record.step}."
                )
            self.seen_ids.add(completion_id)
        else:
            try:
                self.id_conn.execute("INSERT INTO seen(completion_id) VALUES (?)", (completion_id,))
                self.id_conn.commit()
            except sqlite3.IntegrityError as exc:
                raise ValueError(
                    f"Duplicate completion_id {completion_id!r} in group "
                    f"{record.group_id!r} at step {record.step}."
                ) from exc
            self._charge_id_spool()
        item = (record, shard_index, shard_name, line)
        if not self.spilled and len(self.records) >= self.engine.limits.max_group_records_in_memory:
            self._spill()
        if self.spilled:
            self._append(item)
        else:
            self.records.append(item)
        self.source_lines.append(line)
        self.count += 1

    def _spill(self) -> None:
        if self.spilled:
            return
        self.path = self.engine.new_spool_path()
        self.spilled = True
        self.id_path = self.engine.new_spool_path()
        self.id_conn = sqlite3.connect(self.id_path)
        self.id_conn.execute("PRAGMA journal_mode=OFF")
        self.id_conn.execute("PRAGMA synchronous=OFF")
        self.id_conn.execute("CREATE TABLE seen(completion_id TEXT PRIMARY KEY) WITHOUT ROWID")
        self.id_conn.executemany(
            "INSERT INTO seen(completion_id) VALUES (?)",
            ((value,) for value in self.seen_ids),
        )
        self.id_conn.commit()
        self.seen_ids.clear()
        self._charge_id_spool()
        for record in self.records:
            self._append(record)
        self.records.clear()

    def _charge_id_spool(self) -> None:
        assert self.id_path is not None
        after = self.id_path.stat().st_size
        delta = after - self.id_bytes
        if delta:
            self.id_bytes = after
            self.engine.charge_spool(delta)

    def _append(self, item: tuple[RolloutRecord, int, str, int]) -> None:
        assert self.path is not None
        before = self.path.stat().st_size if self.path.exists() else 0
        with self.path.open("ab") as handle:
            pickle.dump(item, handle, protocol=5)
        after = self.path.stat().st_size
        delta = after - before
        self.bytes = after
        self.engine.charge_spool(delta)

    def iter_records(self) -> Iterator[tuple[RolloutRecord, int, str, int]]:
        if not self.spilled:
            yield from self.records
            return
        assert self.path is not None
        with self.path.open("rb") as handle:
            while True:
                try:
                    yield pickle.load(handle)
                except EOFError:
                    return

    def close(self) -> None:
        if self.path is not None:
            self.engine.charge_spool(-self.bytes)
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
            self.path = None
        if self.id_conn is not None:
            self.id_conn.close()
            self.id_conn = None
        if self.id_path is not None:
            self.engine.charge_spool(-self.id_bytes)
            try:
                self.id_path.unlink()
            except FileNotFoundError:
                pass
            self.id_path = None
        self.seen_ids.clear()
        self.records.clear()


def _rank(record: RolloutRecord) -> int | None:
    value = record.metadata.get("rank")
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    native = record.metadata.get("native_grouping")
    if isinstance(native, Mapping):
        value = native.get("rank")
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


def _display_id(raw: str, *, max_chars: int = 100) -> str:
    """Keep public IDs unchanged; give redacted/truncated IDs a stable suffix."""
    label = sanitize_label(raw, max_chars=max_chars)
    if label == raw:
        return label
    suffix = f" [id {hashlib.sha256(raw.encode('utf-8')).hexdigest()[:8]}]"
    return sanitize_label(raw, max_chars=max_chars - len(suffix)).rstrip() + suffix


def _spec_matches(spec: str, step: int, group_id: str) -> bool:
    if ":" in spec:
        raw_step, expected = spec.split(":", 1)
        if raw_step.isdigit():
            return int(raw_step) == step and expected == group_id
    return spec == group_id


class _Engine:
    def __init__(
        self,
        config: StreamingConfig,
        limits: StreamingLimits,
        case_labels: Mapping[str, str],
        *,
        include_samples: bool,
        expected_shards: int | None,
        title: str,
        generated_at: str | None,
        temp_parent: str | Path | None,
    ) -> None:
        self.config = config
        self.limits = limits
        self.case_labels = dict(case_labels)
        self.case_displays = {label: _display_id(label) for label in sorted(self.case_labels)}
        self.include_samples = include_samples
        self.expected_shards = expected_shards
        self.title = sanitize_label(title, max_chars=140) or "VeriRL Streaming Diagnostics"
        self.generated_at = generated_at
        self.temp_parent = temp_parent
        self.temp_object: tempfile.TemporaryDirectory[str] | None = None

        self.total_records = 0
        self.total_groups = 0
        self.total_steps = 0
        self.first_step: int | None = None
        self.last_step: int | None = None
        self.previous_key: tuple[int, str] | None = None
        self.current: _GroupBuffer | None = None
        self.input_files: list[Path] = []

        self.sum_total = _NeumaierSum()
        self.sum_task = _NeumaierSum()
        self.sum_aux = _NeumaierSum()
        self.task_records = 0
        self.eval_records = 0
        self.task_success_count = 0
        self.synthetic_records = 0
        self.synthetic_missing = 0
        self.native_seen = False
        self.schedule_any_false = False
        self.schedule_any_not_true = False
        self.content_any_false = False
        self.content_any_not_true = False

        self.total_zero_var_groups = 0
        self.task_zero_var_groups = 0
        self.all_wrong_groups = 0
        self.effective_contrast_groups = 0
        self.total_abs_advantage = 0.0
        self.scaled_total_abs_advantage = 0.0
        self.all_wrong_abs_advantage = 0.0
        self.scaled_all_wrong_abs_advantage = 0.0

        self.logged_records = 0
        self.compared_records = 0
        self.compared_groups = 0
        self.within_groups = 0
        self.outside_groups = 0
        self.missing_groups = 0
        self.mixed_groups = 0
        self.insufficient_groups = 0
        self.max_abs_deviation: float | None = None

        self.details: list[tuple[tuple[Any, ...], int, dict[str, Any]]] = []
        self.detail_serial = 0
        self.named_groups = 0
        self.label_targets: dict[str, tuple[int, str]] = {}
        self.matched_labels: set[str] = set()

        self.batch_groups: list[_GroupBuffer] = []
        self.batch_id: str | None = None
        self.batch_records = 0
        self.closed_batch_ids: set[str] = set()

        self.shard_rows: list[dict[str, Any]] = []
        self.shard_declared_indices: list[int | None] = []
        self.declared_shard_counts: set[int] = set()
        self.spool_current = 0
        self.spool_peak = 0
        self.spool_files = 0
        self.parse_seconds = 0.0
        self.compute_seconds = 0.0

    def __enter__(self) -> _Engine:
        self.temp_object = tempfile.TemporaryDirectory(
            prefix="verirl-stream-", dir=self.temp_parent
        )
        return self

    def __exit__(self, kind: Any, value: Any, traceback: Any) -> None:
        if self.current is not None:
            self.current.close()
        for group in self.batch_groups:
            group.close()
        if self.temp_object is not None:
            self.temp_object.cleanup()

    def new_spool_path(self) -> Path:
        assert self.temp_object is not None
        self.spool_files += 1
        return Path(self.temp_object.name) / f"group_{self.spool_files:06d}.pickle"

    def charge_spool(self, delta: int) -> None:
        updated = self.spool_current + delta
        if updated > self.limits.max_temp_bytes:
            raise ValueError(
                f"Streaming temporary disk bound exceeded: {updated} > "
                f"{self.limits.max_temp_bytes} bytes."
            )
        self.spool_current = updated
        self.spool_peak = max(self.spool_peak, updated)

    def run(self, paths: Sequence[Path]) -> None:
        if self.expected_shards is not None and len(paths) != self.expected_shards:
            raise ValueError(
                f"Expected {self.expected_shards} explicit shards, received {len(paths)}."
            )
        for index, path in enumerate(paths):
            records_in_shard = 0
            declared_index: int | None = None
            declared_index_seen = False
            with path.open("r", encoding="utf-8") as handle:
                for line_number, raw_line in enumerate(handle, start=1):
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    started = time.perf_counter()
                    try:
                        payload = strict_json_loads(stripped)
                    except ValueError as exc:
                        raise RolloutValidationError(
                            f"{path.name} line {line_number}: invalid JSON ({exc})",
                            line_number=line_number,
                        ) from exc
                    if not isinstance(payload, dict):
                        raise RolloutValidationError(
                            f"{path.name} line {line_number}: expected a JSON object.",
                            line_number=line_number,
                        )
                    record = RolloutRecord.from_dict(payload, line_number=line_number)
                    self.parse_seconds += time.perf_counter() - started
                    metadata = record.metadata
                    shard_count = metadata.get("shard_count")
                    if shard_count is not None:
                        if (
                            isinstance(shard_count, bool)
                            or not isinstance(shard_count, int)
                            or shard_count < 1
                        ):
                            raise ValueError(
                                f"{path.name} line {line_number}: invalid metadata.shard_count."
                            )
                        self.declared_shard_counts.add(shard_count)
                    shard_index = metadata.get("shard_index")
                    if shard_index is not None:
                        if (
                            isinstance(shard_index, bool)
                            or not isinstance(shard_index, int)
                            or shard_index < 0
                        ):
                            raise ValueError(
                                f"{path.name} line {line_number}: invalid metadata.shard_index."
                            )
                        if declared_index_seen and shard_index != declared_index:
                            raise ValueError(
                                f"{path.name} mixes metadata.shard_index values {declared_index} "
                                f"and {shard_index}."
                            )
                        declared_index_seen = True
                        declared_index = shard_index
                    started = time.perf_counter()
                    self._accept(record, index, path.name, line_number)
                    self.compute_seconds += time.perf_counter() - started
                    records_in_shard += 1
            if not records_in_shard:
                raise ValueError(f"Input shard {index + 1} is empty.")
            self.input_files.append(path)
            self.shard_declared_indices.append(declared_index)
            self.shard_rows.append(
                {
                    "order": index + 1,
                    "name": sanitize_label(path.name),
                    "records": records_in_shard,
                    "bytes": path.stat().st_size,
                    "declared_shard_index": declared_index,
                }
            )
        self._finish_current()
        self._flush_batch()
        self._validate_shards()
        if self.total_records == 0:
            raise ValueError("Streaming input contains no records; empty runs are not accepted.")

    def _validate_shards(self) -> None:
        count = len(self.input_files)
        if len(self.declared_shard_counts) > 1:
            raise ValueError(
                f"Conflicting metadata shard counts: {sorted(self.declared_shard_counts)}."
            )
        if self.declared_shard_counts:
            declared = next(iter(self.declared_shard_counts))
            if declared != count:
                raise ValueError(
                    f"Input declares {declared} shards but {count} explicit shards were supplied."
                )
            self.expected_shards = declared
        if self.expected_shards is not None and self.expected_shards != count:
            raise ValueError(f"Expected {self.expected_shards} shards but received {count}.")
        indices = [
            declared if declared is not None else index
            for index, declared in enumerate(self.shard_declared_indices)
        ]
        if len(set(indices)) != len(indices):
            raise ValueError(f"Shard index collision or duplicate supplied shard: {indices}.")
        expected_indices = set(range(count))
        if set(indices) != expected_indices:
            raise ValueError(
                f"Missing or out-of-range shard indices: observed {sorted(indices)}, "
                f"expected {sorted(expected_indices)}."
            )

    def _accept(self, record: RolloutRecord, shard_index: int, shard_name: str, line: int) -> None:
        key = (record.step, record.group_id)
        if self.previous_key is not None and key < self.previous_key:
            raise ValueError(
                f"Input is not sorted by (step, group_id): {key} follows {self.previous_key} "
                f"at {shard_name} line {line}."
            )
        if self.first_step is None:
            self.first_step = record.step
        if record.step != self.last_step:
            if self.current is not None:
                self._finish_current()
            self.total_steps += 1
            self.last_step = record.step
        if self.current is None or key != self.previous_key:
            self._finish_current()
            self.current = _GroupBuffer(self, step=record.step, group_id=record.group_id)
        assert self.current is not None
        self.current.add(record, shard_index, shard_name, line)
        self.previous_key = key
        self.total_records += 1
        self.sum_total.add(record.total_reward)
        if record.task_reward is None:
            self.current_task_missing = True
        else:
            self.task_records += 1
            self.sum_task.add(record.task_reward)
            if record.task_reward >= self.config.task_success_threshold:
                self.task_success_count += 1
        self.sum_aux.add(record.aux_reward_total)
        self.eval_records += int(record.eval_success is not None)
        self.logged_records += int(record.logged_advantage is not None)
        if record.metadata.get("synthetic") is True:
            self.synthetic_records += 1
        else:
            self.synthetic_missing += 1
        self._note_native_evidence(record)

    def _note_native_evidence(self, record: RolloutRecord) -> None:
        grouping = record.metadata.get("native_grouping")
        if not isinstance(grouping, Mapping):
            return
        self.native_seen = True
        if "schedule_verified" in grouping:
            schedule = grouping.get("schedule_verified")
            schedule = schedule if isinstance(schedule, bool) else None
        elif grouping.get("integrity_status") == "no_provenance":
            schedule = None
        else:
            schedule = grouping.get("provenance_verified")
            schedule = schedule if isinstance(schedule, bool) else None
        content = grouping.get("content_complete")
        content = content if isinstance(content, bool) else None
        if schedule is False:
            self.schedule_any_false = True
        if schedule is not True:
            self.schedule_any_not_true = True
        if content is False:
            self.content_any_false = True
        if content is not True:
            self.content_any_not_true = True

    def _finish_current(self) -> None:
        group = self.current
        self.current = None
        if group is None:
            return
        if group.declared_size is not None and group.count != group.declared_size:
            group.close()
            raise ValueError(
                f"Group {group.group_id!r} at step {group.step} declared {group.declared_size} "
                f"records but the stream ended the group after {group.count}."
            )
        self.total_groups += 1
        if self.config.std_ddof == 1 and group.count < 2:
            group.close()
            raise ValueError(
                f"Group {group.group_id!r} at step {group.step} has {group.count} record; "
                "sample standard deviation (std_ddof=1) requires at least two."
            )
        if self.config.normalization == "batch":
            if self.batch_groups and group.batch_id != self.batch_id:
                self._flush_batch()
            if not self.batch_groups:
                self.batch_id = group.batch_id
            if group.count > self.limits.max_batch_records - self.batch_records:
                group.close()
                raise ValueError(
                    f"Verified batch exceeds --max-batch-records={self.limits.max_batch_records}."
                )
            self.batch_groups.append(group)
            self.batch_records += group.count
            return
        try:
            self._process_single(group)
        except BaseException:
            group.close()
            raise

    def _flush_batch(self) -> None:
        if not self.batch_groups:
            return
        batch_id = self.batch_groups[0].batch_id
        assert batch_id is not None
        if batch_id in self.closed_batch_ids:
            raise ValueError(f"Verified batch {batch_id!r} is non-contiguous in the stream.")
        total = {
            (group.step, group.group_id): [row[0].total_reward for row in group.iter_records()]
            for group in self.batch_groups
        }
        keys = [(group.step, group.group_id) for group in self.batch_groups]
        scaled = {
            (group.step, group.group_id): [
                finite_fsum(
                    [
                        0.0 if row[0].task_reward is None else row[0].task_reward,
                        0.1
                        * (
                            row[0].total_reward
                            - (0.0 if row[0].task_reward is None else row[0].task_reward)
                        ),
                    ],
                    "scaled counterfactual",
                )
                for row in group.iter_records()
            ]
            for group in self.batch_groups
        }
        batch_ids = {key: batch_id for key in keys}
        ddofs = {
            key: self.config.std_ddof if group.count > 1 else 0
            for key, group in zip(keys, self.batch_groups, strict=True)
        }
        normalized = compute_normalized_advantages(
            total,
            normalization="batch",
            eps=self.config.eps,
            std_ddof=self.config.std_ddof,
            batch_ids=batch_ids,
            effective_group_ddofs=ddofs,
            name="total rewards",
        )
        normalized_scaled = compute_normalized_advantages(
            scaled,
            normalization="batch",
            eps=self.config.eps,
            std_ddof=self.config.std_ddof,
            batch_ids=batch_ids,
            effective_group_ddofs=ddofs,
            name="scaled counterfactual rewards",
        )
        for group in self.batch_groups:
            key = (group.step, group.group_id)
            self._finish_with_advantages(
                group,
                result=normalized[key],
                scaled_advantages=normalized_scaled[key].advantages,
            )
            group.close()
        self.closed_batch_ids.add(batch_id)
        self.batch_groups.clear()
        self.batch_records = 0
        self.batch_id = None

    def _process_single(self, group: _GroupBuffer) -> None:
        ddof = self.config.std_ddof if group.count > 1 else 0
        mean, std = self._buffer_mean_std(group, lambda r: r.total_reward, ddof, "total rewards")
        denominator = std + self.config.eps if self.config.normalization == "group" else None
        if denominator is not None and not math.isfinite(denominator):
            raise ValueError("Numeric overflow while forming a streaming denominator.")

        def advantages() -> Iterator[float]:
            for record, _, _, _ in group.iter_records():
                centered = record.total_reward - mean
                value = centered if denominator is None else centered / denominator
                if not math.isfinite(value):
                    raise ValueError("Numeric overflow while computing a streaming advantage.")
                yield float(value)

        class _Result:
            pass

        result = _Result()
        result.mean = mean
        result.std = std
        result.denominator_std = std if self.config.normalization == "group" else None
        self._finish_with_advantages(group, result=result, scaled_advantages=None)
        group.close()

    def _buffer_mean_std(
        self,
        group: _GroupBuffer,
        getter: Any,
        ddof: int,
        name: str,
    ) -> tuple[float, float]:
        if not group.spilled:
            return stable_mean_std(
                [getter(row[0]) for row in group.iter_records()], ddof=ddof, name=name
            )
        count = group.count
        mean = finite_fsum(
            (float(getter(row[0])) / count for row in group.iter_records()), f"mean of {name}"
        )
        scale = 0.0
        for row in group.iter_records():
            scale = max(scale, abs(float(getter(row[0])) - mean))
        if scale == 0.0:
            return mean, 0.0
        variance = finite_fsum(
            (((float(getter(row[0])) - mean) / scale) ** 2 for row in group.iter_records()),
            f"variance of {name}",
        ) / (count - ddof)
        std = scale * math.sqrt(variance)
        if not math.isfinite(std):
            raise ValueError(f"Numeric overflow while computing {name}.")
        return mean, std

    def _finish_with_advantages(
        self,
        group: _GroupBuffer,
        *,
        result: Any,
        scaled_advantages: Sequence[float] | None,
    ) -> None:
        key = (group.step, group.group_id)
        ddof = self.config.std_ddof if group.count > 1 else 0
        task_complete = all(row[0].task_reward is not None for row in group.iter_records())
        aux_mean, aux_std = self._buffer_mean_std(
            group, lambda record: record.aux_reward_total, ddof, "auxiliary rewards"
        )
        if task_complete:
            _, task_std = self._buffer_mean_std(
                group, lambda record: float(record.task_reward), ddof, "task rewards"
            )
            success = sum(
                row[0].task_reward >= self.config.task_success_threshold
                for row in group.iter_records()
            )
            task_zero = task_std <= self.config.std_tol
            all_wrong = success == 0 and aux_std > self.config.std_tol
            contrast = 0 < success < group.count
        else:
            task_std = None
            success = 0
            task_zero = False
            all_wrong = False
            contrast = False
        total_zero = result.std <= self.config.std_tol
        self.total_zero_var_groups += int(total_zero)
        self.task_zero_var_groups += int(task_zero)
        self.all_wrong_groups += int(all_wrong)
        self.effective_contrast_groups += int(contrast)

        if scaled_advantages is None:
            scaled_rewards = [
                finite_fsum(
                    [
                        0.0 if row[0].task_reward is None else row[0].task_reward,
                        0.1
                        * (
                            row[0].total_reward
                            - (0.0 if row[0].task_reward is None else row[0].task_reward)
                        ),
                    ],
                    "scaled counterfactual",
                )
                for row in group.iter_records()
            ]
            scaled_values = list(
                compute_normalized_advantages(
                    {key: scaled_rewards},
                    normalization=self.config.normalization,
                    eps=self.config.eps,
                    std_ddof=self.config.std_ddof,
                    effective_group_ddofs={key: ddof},
                    name="scaled counterfactual rewards",
                )[key].advantages
            )
        else:
            scaled_values = list(scaled_advantages)

        if self.config.normalization == "group":
            advantage_values = (
                (record.total_reward - result.mean) / (result.denominator_std + self.config.eps)
                for record, _, _, _ in group.iter_records()
            )
        elif self.config.normalization == "none":
            advantage_values = (
                record.total_reward - result.mean for record, _, _, _ in group.iter_records()
            )
        else:
            advantage_values = (
                (record.total_reward - result.mean) / (result.denominator_std + self.config.eps)
                for record, _, _, _ in group.iter_records()
            )

        group_abs = 0.0
        scaled_group_abs = 0.0
        missing = 0
        inconsistent = 0
        max_deviation: float | None = None
        positive = 0
        candidate_rows: list[dict[str, Any]] = []
        for index, ((record, _shard_index, _shard_name, _line), advantage, scaled) in enumerate(
            zip(group.iter_records(), advantage_values, scaled_values, strict=True)
        ):
            if not math.isfinite(advantage) or not math.isfinite(scaled):
                raise ValueError("Non-finite streaming advantage.")
            group_abs += abs(advantage)
            scaled_group_abs += abs(scaled)
            if task_complete and success == 0 and advantage > 0:
                positive += 1
            if record.logged_advantage is None:
                missing += 1
            else:
                deviation = abs(advantage - record.logged_advantage)
                max_deviation = (
                    deviation if max_deviation is None else max(max_deviation, deviation)
                )
                if deviation > self.config.tolerance:
                    inconsistent += 1
            if index < self.limits.max_candidates_per_group:
                candidate_rows.append(self._candidate(record, advantage, scaled, deviation=None))
        # Recompute per-candidate deviations for the retained candidate rows.
        candidate_rows = self._candidate_details(group, candidate_rows)
        self.total_abs_advantage += group_abs
        self.scaled_total_abs_advantage += scaled_group_abs
        if all_wrong:
            self.all_wrong_abs_advantage += group_abs
            self.scaled_all_wrong_abs_advantage += scaled_group_abs

        status: str
        reason: str | None = None
        if inconsistent:
            self.outside_groups += 1
            status = "outside_tolerance"
            if missing:
                self.mixed_groups += 1
                self.missing_groups += 1
                reason = (
                    f"Confirmed {inconsistent} candidate(s) outside tolerance and {missing} "
                    "candidate(s) with no logged advantage; both are retained."
                )
            else:
                self.compared_groups += 1
                self.compared_records += group.count
                reason = f"Confirmed {inconsistent} candidate(s) outside tolerance."
        elif missing:
            self.missing_groups += 1
            status = "missing_logged_advantage"
            reason = (
                "At least one candidate has no logged advantage; no complete comparison is claimed."
            )
        else:
            self.compared_groups += 1
            self.within_groups += 1
            self.compared_records += group.count
            status = "compared"
        if max_deviation is not None:
            self.max_abs_deviation = (
                max_deviation
                if self.max_abs_deviation is None
                else max(self.max_abs_deviation, max_deviation)
            )

        labels = [
            raw
            for raw, spec in self.case_labels.items()
            if _spec_matches(spec, group.step, group.group_id)
        ]
        for label in labels:
            previous = self.label_targets.get(label)
            if previous is None:
                self.label_targets[label] = key
            elif previous != key:
                raise ValueError(
                    f"Ambiguous --case-label {label!r} matches both {previous} and {key}; "
                    "use step:GROUP."
                )
            self.matched_labels.add(label)
        if labels:
            self.named_groups += 1
            if self.named_groups > self.limits.max_detail_groups:
                raise ValueError(
                    f"Requested --case-label targets require at least {self.named_groups} "
                    f"groups but --max-detail-groups is {self.limits.max_detail_groups}."
                )

        anomaly: list[str] = []
        if status == "outside_tolerance":
            anomaly.append("confirmed_audit_mismatch")
        if missing:
            anomaly.append("missing_logged_advantage")
        if all_wrong:
            anomaly.append("all_wrong_aux_variance")
        if task_complete and success == group.count:
            anomaly.append("all_task_success")
        if total_zero:
            anomaly.append("zero_total_variance")
        if task_complete and not contrast:
            anomaly.append("no_task_contrast")
        if positive:
            anomaly.append("positive_advantage_without_task_success")
        if status == "outside_tolerance":
            severity, rank = "critical", 3
        elif missing or all_wrong:
            severity, rank = "attention", 2
        elif anomaly:
            severity, rank = "review", 1
        else:
            severity, rank = "normal", 0
        display_group = _display_id(group.group_id, max_chars=200)
        detail = {
            "step": group.step,
            "group_id": display_group,
            "prompt_ids": [
                _display_id(prompt)
                for prompt in sorted({row[0].prompt_id for row in group.iter_records()})[:20]
            ],
            "observed_records": group.count,
            "declared_group_size": group.declared_size,
            "mean_total_reward": result.mean,
            "total_reward_std": result.std,
            "task_success_count": success if task_complete else None,
            "task_reward_std": task_std,
            "aux_reward_std": aux_std,
            "all_wrong_aux_variance": all_wrong,
            "effective_contrast": contrast,
            "source_lines": sorted(group.source_lines)[: self.limits.max_source_lines_per_group],
            "source_lines_total": group.count,
            "source_lines_truncated": group.count > self.limits.max_source_lines_per_group,
            "normalization": self.config.normalization,
            "denominator_std": result.denominator_std,
            "total_abs_advantage": group_abs,
            "positive_advantage_without_success": positive if task_complete else None,
            "anomaly_types": anomaly,
            "severity": severity,
            "case_labels": [self.case_displays[label] for label in labels],
            "audit_status": status,
            "audit_reason": reason,
            "audit_inconsistent_records": inconsistent,
            "audit_missing_records": missing,
            "candidates": candidate_rows,
            "candidates_total": group.count,
            "candidates_displayed": len(candidate_rows),
            "candidates_truncated": group.count > len(candidate_rows),
        }
        selection_key = (
            bool(labels),
            rank,
            int(all_wrong),
            group_abs,
            -group.step,
            display_group,
        )
        self._retain(detail, selection_key)

    def _candidate(
        self,
        record: RolloutRecord,
        recomputed: float,
        scaled: float,
        *,
        deviation: float | None,
    ) -> dict[str, Any]:
        del deviation, scaled
        auxiliary = {_display_id(name): value for name, value in sorted(record.aux_rewards.items())}
        native = record.metadata.get("native_source")
        native_file = None
        native_row = None
        if isinstance(native, Mapping):
            if isinstance(native.get("file"), str):
                native_file = sanitize_label(Path(native["file"]).name)
            value = native.get("row_index")
            if isinstance(value, int) and not isinstance(value, bool):
                native_row = value
        return {
            "completion_id": _display_id(record.completion_id),
            "task_reward": record.task_reward,
            "aux_rewards": auxiliary,
            "total_reward": record.total_reward,
            "logged_advantage": record.logged_advantage,
            "recomputed_advantage": recomputed,
            "deviation": (
                None
                if record.logged_advantage is None
                else abs(recomputed - record.logged_advantage)
            ),
            "confirmed_inconsistent": (
                record.logged_advantage is not None
                and abs(recomputed - record.logged_advantage) > self.config.tolerance
            ),
            "action_type": _display_id(record.action_type, max_chars=80),
            "error_tag": _display_id(record.error_tag, max_chars=80),
            "completion_tokens": record.completion_tokens,
            "truncated": record.truncated,
            "eval_success": record.eval_success,
            "source_line": record.source_line,
            "native_file": native_file,
            "native_row": native_row,
            "source_physical_line": record.source_line,
            "prompt": sanitize_text(record.prompt) if self.include_samples else None,
            "completion": sanitize_text(record.completion) if self.include_samples else None,
            "text_hidden": not self.include_samples,
            "text_policy": "sanitized_sample" if self.include_samples else "hidden_by_default",
        }

    def _candidate_details(
        self,
        group: _GroupBuffer,
        rows: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        # Fill traceable physical locations without retaining any extra records.
        for index, (row, (_, shard_index, shard_name, line)) in enumerate(
            zip(rows, group.iter_records(), strict=False)
        ):
            del index
            row["source_file_index"] = shard_index + 1
            row["source_file"] = sanitize_label(shard_name)
            row["source_line"] = line
            row["source_physical_line"] = line
        return rows

    def _retain(self, detail: dict[str, Any], key: tuple[Any, ...]) -> None:
        item = (key, self.detail_serial, detail)
        self.detail_serial += 1
        if len(self.details) < self.limits.max_detail_groups:
            heapq.heappush(self.details, item)
        elif key > self.details[0][0]:
            heapq.heapreplace(self.details, item)

    def finish(self) -> dict[str, Any]:
        if self.total_records == 0:
            raise ValueError("Streaming input contains no records.")
        missing = sorted(set(self.case_labels) - self.matched_labels)
        if missing:
            raise ValueError(f"Case labels did not match any group: {missing}.")
        selected = sorted(
            self.details,
            key=lambda item: (
                -int(item[2]["case_labels"] != []),
                -{"critical": 3, "attention": 2, "review": 1, "normal": 0}[item[2]["severity"]],
                item[2]["step"],
                item[2]["group_id"],
            ),
        )
        groups: list[dict[str, Any]] = []
        for index, (_, _, detail) in enumerate(selected):
            detail["key"] = f"g{index}"
            groups.append(detail)
        task_rate = (
            self.task_success_count / self.total_records
            if self.task_records == self.total_records
            else None
        )
        mean_total = self.sum_total.value() / self.total_records
        mean_task = self.sum_task.value() / self.task_records if self.task_records else None
        mean_aux = self.sum_aux.value() / self.total_records
        total_abs = self.total_abs_advantage
        scaled_abs = self.scaled_total_abs_advantage
        group_stats = {
            "total_groups": self.total_groups,
            "total_zero_var_groups": self.total_zero_var_groups,
            "task_zero_var_groups": self.task_zero_var_groups,
            "all_wrong_aux_var_groups": self.all_wrong_groups,
            "effective_contrast_groups": self.effective_contrast_groups,
            "total_zero_var_rate": self.total_zero_var_groups / self.total_groups,
            "task_zero_var_rate": self.task_zero_var_groups / self.total_groups,
            "all_wrong_aux_var_rate": self.all_wrong_groups / self.total_groups,
            "effective_contrast_rate": self.effective_contrast_groups / self.total_groups,
        }
        schedule: bool | None
        if not self.native_seen:
            schedule, content = None, None
        else:
            schedule = (
                False
                if self.schedule_any_false
                else True
                if not self.schedule_any_not_true
                else None
            )
            content = (
                False if self.content_any_false else True if not self.content_any_not_true else None
            )
        if self.outside_groups:
            verdict = "inconsistent"
        elif self.missing_groups or self.insufficient_groups:
            verdict = "insufficient_evidence"
        elif self.compared_groups == self.total_groups and self.compared_groups > 0:
            verdict = "consistent"
        else:
            verdict = "insufficient_evidence"
        passed = (
            None
            if verdict == "unavailable"
            else bool(verdict == "consistent" and schedule is not False and content is not False)
        )
        embedded_named = sum(bool(group["case_labels"]) for group in groups)
        timestamp = self.generated_at or datetime.now(UTC).isoformat(timespec="seconds")
        synthetic = (
            "synthetic"
            if self.synthetic_records == self.total_records
            else "mixed"
            if self.synthetic_records
            else "not_marked_synthetic"
        )
        payload = {
            "schema_version": "verirl.stream.v1",
            "generated_at": timestamp,
            "version": __import__("verirl").__version__,
            "title": self.title,
            "synthetic_label": synthetic,
            "config": self.config.to_dict(),
            "limits": self.limits.to_dict(),
            "privacy": {
                "include_samples": self.include_samples,
                "default_policy": (
                    "Prompts/completions and arbitrary metadata are not embedded by default. "
                    "Explicit samples are bounded and redacted."
                ),
                "sampling_note": "Pattern redaction is best-effort, not an anonymity guarantee.",
            },
            "source": {
                "shards": self.shard_rows,
                "shard_count": len(self.shard_rows),
                "projected_shard_indices": [
                    declared if declared is not None else index
                    for index, declared in enumerate(self.shard_declared_indices)
                ],
                "contract": (
                    "Explicit ordered shards of one logical run; nondecreasing (step, group_id); "
                    "contiguous complete groups."
                ),
            },
            "integrity": {
                "sorted_input_verified": True,
                "group_contiguity_verified": True,
                "declared_group_sizes_verified": True,
                "shard_membership_verified": True,
                "physical_file_and_line_retained_for_details": True,
                "schedule_verified": schedule,
                "content_complete": content,
            },
            "total_records": self.total_records,
            "total_groups": self.total_groups,
            "num_steps": self.total_steps,
            "step_range": [self.first_step, self.last_step],
            "mean_total_reward": mean_total,
            "mean_task_reward": mean_task,
            "mean_aux_reward": mean_aux,
            "task_pass_rate": task_rate,
            "eval_labeled_records": self.eval_records,
            "eval_label_coverage": self.eval_records / self.total_records,
            "missing_task_records": self.total_records - self.task_records,
            "total_abs_advantage": total_abs,
            "scaled_total_abs_advantage": scaled_abs,
            "all_wrong_aux_abs_advantage": self.all_wrong_abs_advantage,
            "scaled_all_wrong_aux_abs_advantage": self.scaled_all_wrong_abs_advantage,
            "aux_advantage_ratio": (
                self.all_wrong_abs_advantage / total_abs if total_abs else None
            ),
            "scaled_01x_aux_advantage_ratio": (
                self.scaled_all_wrong_abs_advantage / scaled_abs if scaled_abs else None
            ),
            "overview": {
                "total_records": self.total_records,
                "num_steps": self.total_steps,
                "step_min": self.first_step,
                "step_max": self.last_step,
                "mean_total_reward": mean_total,
                "mean_task_reward": mean_task,
                "mean_aux_reward": mean_aux,
                "task_pass_rate": task_rate,
                "total_groups": self.total_groups,
                **{key: value for key, value in group_stats.items() if key != "total_groups"},
                "total_abs_advantage": total_abs,
                "scaled_total_abs_advantage": scaled_abs,
                "all_wrong_aux_abs_advantage": self.all_wrong_abs_advantage,
                "scaled_all_wrong_aux_abs_advantage": self.scaled_all_wrong_abs_advantage,
                "aux_advantage_ratio": (
                    self.all_wrong_abs_advantage / total_abs if total_abs else None
                ),
                "scaled_01x_aux_advantage_ratio": (
                    self.scaled_all_wrong_abs_advantage / scaled_abs if scaled_abs else None
                ),
                "eval_labeled_records": self.eval_records,
                "eval_label_coverage": self.eval_records / self.total_records,
            },
            "group_stats": group_stats,
            "advantages": {
                "normalization": self.config.normalization,
                "eps": self.config.eps,
                "std_ddof": self.config.std_ddof,
                "tolerance": self.config.tolerance,
                "logged_records": self.logged_records,
                "missing_records": self.total_records - self.logged_records,
                "max_abs_deviation": self.max_abs_deviation,
                "note": (
                    "Scalar advantages only. Streaming v1 emits exact global counts/sums and "
                    "bounded details; no approximate quantiles or histogram are substituted."
                ),
            },
            "audit": {
                "available": True,
                "reason": None,
                "config": self.config.to_dict(),
                "total_records": self.total_records,
                "total_groups": self.total_groups,
                "compared_records": self.compared_records,
                "records_with_logged_advantage": self.logged_records,
                "records_missing_logged_advantage": self.total_records - self.logged_records,
                "record_coverage": self.compared_records / self.total_records,
                "compared_groups": self.compared_groups,
                "within_tolerance_groups": self.within_groups,
                "groups_outside_tolerance": self.outside_groups,
                "groups_missing_logged_advantage": self.missing_groups,
                "groups_with_mixed_evidence": self.mixed_groups,
                "groups_insufficient_size": self.insufficient_groups,
                "max_abs_deviation": self.max_abs_deviation,
                "source_file": None,
                "schedule_verified": schedule,
                "content_complete": content,
                "verdict": verdict,
                "passed": passed,
            },
            "groups_total": self.total_groups,
            "groups_displayed": len(groups),
            "groups_truncated": self.total_groups > len(groups),
            "groups_selection": (
                "Named cases first; then audit severity, all-wrong auxiliary variance, "
                "absolute scalar advantage, step and stable group ID. Aggregates cover every group."
            ),
            "case_selection": {
                "requested_labels": len(self.case_labels),
                "matched_labels": len(self.matched_labels),
                "requested_distinct_groups": self.named_groups,
                "embedded_distinct_groups": embedded_named,
                "truncated_distinct_groups": self.named_groups - embedded_named,
                "detail_capacity": self.limits.max_detail_groups,
            },
            "groups": groups,
            "candidate_rows_total": sum(group["candidates_total"] for group in groups),
            "candidate_rows_displayed": sum(group["candidates_displayed"] for group in groups),
            "resources": {
                "temporary_disk_peak_bytes": self.spool_peak,
                "temporary_files_created": self.spool_files,
                "parse_seconds": self.parse_seconds,
                "compute_seconds": self.compute_seconds,
            },
            "scope": (
                "Observed scalar evidence only; not gradients, intent, reward-hacking proof, "
                "or a cross-run auto-merge."
            ),
        }
        return _sanitize_nested(payload)


def stream_rollouts(
    input_paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    *,
    config: StreamingConfig | None = None,
    limits: StreamingLimits | None = None,
    case_labels: Mapping[str, str] | None = None,
    include_samples: bool = False,
    expected_shards: int | None = None,
    title: str = "VeriRL Streaming Diagnostics",
    generated_at: str | None = None,
    temp_dir: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Read explicit ordered shards as one run and return a bounded report model."""
    if isinstance(input_paths, (str, os.PathLike)):
        paths = [Path(input_paths)]
    else:
        paths = [Path(path) for path in input_paths]
    if not paths:
        raise ValueError("At least one explicit input shard is required.")
    if expected_shards is not None:
        require_integer(expected_shards, "expected_shards", minimum=1)
    cfg = StreamingConfig() if config is None else config
    lim = StreamingLimits() if limits is None else limits
    labels = dict(case_labels or {})
    for label, spec in labels.items():
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Case label names must be non-empty strings.")
        if not isinstance(spec, str) or not spec:
            raise ValueError("Case label specs must be non-empty group identifiers.")
    if temp_dir is not None:
        Path(temp_dir).mkdir(parents=True, exist_ok=True)
    with _Engine(
        cfg,
        lim,
        labels,
        include_samples=include_samples,
        expected_shards=expected_shards,
        title=title,
        generated_at=generated_at,
        temp_parent=temp_dir,
    ) as engine:
        engine.run(paths)
        return engine.finish()
