"""Import TRL 0.29 native per-completion logs produced by ``log_completions``.

TRL writes one parquet file per logging event with columns such as ``step``,
``prompt``, ``completion``, per-reward-function values, and ``advantage``.
These rows do not carry prompt/group IDs. The adapter therefore requires an
explicit group size and reconstructs contiguous groups inside each native step,
rejecting mixed prompts, incomplete groups, and ambiguous shards.

The base installation has no pandas/pyarrow dependency. JSONL exports are read
with the standard library; reading parquet requires optional ``pandas`` and
``pyarrow`` (normally present in a TRL training environment).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from verirl.adapters.report import ConversionReport, ConversionResult
from verirl.numerics import (
    finite_fsum,
    require_integer,
    strict_json_loads,
)
from verirl.schema import RolloutRecord, dump_rollouts

_NATIVE_RESERVED = {
    "step",
    "prompt",
    "completion",
    "advantage",
    "completion_tokens",
    "truncated",
    "action_type",
    "error_tag",
    "eval_success",
    "logprob_mean",
    "entropy_mean",
    "kl_mean",
    "clip_frac",
    "_native_source_file",
    "_native_source_row",
    "_trainer_version",
}

_VERIFIED_TRL_VERSION = "0.29.1"
_SINGLE_BATCH_FIELDS = (
    "logging_steps",
    "gradient_accumulation_steps",
    "steps_per_generation",
    "num_iterations",
)


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Field {name!r} must be numeric, got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Field {name!r} must be finite, got {value!r}.")
    return result


def _normalize_value(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                payload = strict_json_loads(line)
            except ValueError as exc:
                raise ValueError(
                    f"{path.name}:{line_number}: invalid JSON ({exc})."
                ) from exc
            if not isinstance(payload, dict):
                raise ValueError(f"{path.name}:{line_number}: expected a JSON object.")
            payload["_source_line"] = line_number
            payload.setdefault("_native_source_file", path.name)
            payload.setdefault("_native_source_row", line_number - 1)
            rows.append(payload)
    return rows


def _discover_provenance(input_path: str | Path, explicit: str | Path | None) -> Path | None:
    if explicit is not None:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"Native TRL provenance file does not exist: {path}")
        return path
    path = Path(input_path)
    if not path.is_dir():
        return None
    candidates = [path / "provenance.json"]
    if path.name == "completions":
        candidates.append(path.parent / "provenance.json")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_native_content(
    input_path: str | Path,
    rows: Sequence[Mapping[str, Any]],
    payload: Mapping[str, Any],
    *,
    source_name: str,
) -> dict[str, Any]:
    """Compare the supplied artifact with counts/digests declared by its manifest.

    A manifest may describe an exported JSONL or raw parquet files.  Only the
    artifact actually supplied is hashed.  Absence of expectations remains
    unknown; a declared mismatch is never relabeled as verified.
    """
    path = Path(input_path)
    is_jsonl = path.is_file() and path.suffix.lower() in {".jsonl", ".ndjson"}
    export = payload.get("export")
    checks: list[dict[str, Any]] = []
    expected_records: int | None = None
    observed_digest: str | None = None
    expected_digest: str | None = None
    expected_files: dict[str, str] | None = None
    observed_files: dict[str, str] | None = None

    if isinstance(export, Mapping):
        if "exported_rows" in export and export["exported_rows"] is not None:
            expected_records = require_integer(
                export["exported_rows"], "export.exported_rows", minimum=0
            )
            checks.append(
                {
                    "check": "record_count",
                    "expected": expected_records,
                    "observed": len(rows),
                    "matched": len(rows) == expected_records,
                }
            )
        if is_jsonl:
            digest_value = export.get("exported_jsonl_sha256")
            if digest_value is not None:
                if not isinstance(digest_value, str):
                    raise ValueError(
                        f"{source_name}: export.exported_jsonl_sha256 must be a string."
                    )
                expected_digest = digest_value
                observed_digest = _file_sha256(path)
                checks.append(
                    {
                        "check": "exported_jsonl_sha256",
                        "expected": expected_digest,
                        "observed": observed_digest,
                        "matched": observed_digest == expected_digest,
                    }
                )
        else:
            declared_files = export.get("native_files")
            if declared_files is not None:
                if not isinstance(declared_files, Mapping):
                    raise ValueError(
                        f"{source_name}: export.native_files must be an object."
                    )
                for name, digest_value in declared_files.items():
                    if (
                        not isinstance(name, str)
                        or not name
                        or not isinstance(digest_value, str)
                    ):
                        raise ValueError(
                            f"{source_name}: export.native_files must map file names "
                            "to SHA-256 strings."
                        )
                if declared_files:
                    expected_files = dict(declared_files)
                    observed_files = {
                        file_path.name: _file_sha256(file_path)
                        for file_path in _parquet_files(path)
                    }
                    checks.append(
                        {
                            "check": "native_file_set",
                            "expected": sorted(expected_files),
                            "observed": sorted(observed_files),
                            "matched": set(expected_files) == set(observed_files),
                        }
                    )
                    for name in sorted(set(expected_files) & set(observed_files)):
                        checks.append(
                            {
                                "check": f"native_file_sha256:{name}",
                                "expected": expected_files[name],
                                "observed": observed_files[name],
                                "matched": observed_files[name] == expected_files[name],
                            }
                        )

    if not checks:
        return {
            "schedule_verified": True,
            "content_complete": None,
            "integrity_status": "undeclared",
            "provenance_verified": False,
            "expected_records": None,
            "observed_records": len(rows),
            "observed_digest": None,
            "expected_digest": None,
            "content_checks": [],
        }
    mismatches = [check for check in checks if not check["matched"]]
    complete = not mismatches
    return {
        "schedule_verified": True,
        "content_complete": complete,
        "integrity_status": "matched" if complete else "mismatch",
        "provenance_verified": complete,
        "expected_records": expected_records,
        "observed_records": len(rows),
        "observed_digest": observed_digest,
        "expected_digest": expected_digest,
        "expected_native_files": expected_files,
        "observed_native_files": observed_files,
        "content_checks": checks,
    }


def _validate_single_batch_provenance(
    payload: Mapping[str, Any],
    *,
    requested_num_generations: int,
    source_name: str,
) -> dict[str, Any]:
    """Verify the installed TRL contract for one generation batch per logged step."""
    trainer = payload.get("trainer")
    if not isinstance(trainer, Mapping):
        raise ValueError(f"{source_name}: missing 'trainer' object in native provenance.")
    if trainer.get("name") not in (None, "trl"):
        raise ValueError(f"{source_name}: provenance trainer is not TRL.")
    version = trainer.get("version")
    if version != _VERIFIED_TRL_VERSION:
        raise ValueError(
            f"{source_name}: native provenance trainer version {version!r} is not the "
            f"verified TRL {_VERIFIED_TRL_VERSION}."
        )
    configuration = payload.get("configuration")
    if not isinstance(configuration, Mapping):
        raise ValueError(f"{source_name}: missing 'configuration' object in native provenance.")
    missing = [name for name in _SINGLE_BATCH_FIELDS if name not in configuration]
    if missing:
        raise ValueError(
            f"{source_name}: native provenance cannot verify the logging schedule; "
            f"missing configuration fields {missing}."
        )
    values: dict[str, int] = {}
    unsupported: list[str] = []
    for name in _SINGLE_BATCH_FIELDS:
        value = require_integer(configuration[name], name, minimum=1)
        values[name] = value
        if value != 1:
            unsupported.append(f"{name}={value}")
    if unsupported:
        raise ValueError(
            f"{source_name}: unsupported TRL logging schedule ({', '.join(unsupported)}). "
            "TRL 0.29.1 keeps a bounded deque of the latest generation batch and tags all "
            "logged rows with the current step; multiple generation batches can share or "
            "be evicted before a logged step. The native adapter refuses to infer groups "
            "unless exactly one generation batch per logged step is verified."
        )
    configured_generations = configuration.get("num_generations")
    if configured_generations is not None:
        generations = require_integer(
            configured_generations, "num_generations", minimum=2
        )
        if generations != requested_num_generations:
            raise ValueError(
                f"{source_name}: num_generations={generations} in provenance does not "
                f"match the requested {requested_num_generations}."
            )
    runtime = payload.get("runtime", {})
    if isinstance(runtime, Mapping):
        for key in ("world_size", "num_processes"):
            if key in runtime:
                processes = require_integer(runtime[key], f"runtime.{key}", minimum=1)
                if processes != 1:
                    raise ValueError(
                        f"{source_name}: native provenance reports {processes} processes; "
                        "multi-rank contiguous row-order reconstruction is not supported."
                    )
    if configuration.get("log_unique_prompts") is True:
        raise ValueError(
            f"{source_name}: log_unique_prompts=True deduplicates candidates and cannot "
            "provide complete sampling groups."
        )
    return {
        "version": version,
        "verified": True,
        "source": source_name,
        "logging_steps": values["logging_steps"],
        "gradient_accumulation_steps": values["gradient_accumulation_steps"],
        "steps_per_generation": values["steps_per_generation"],
        "num_iterations": values["num_iterations"],
    }


def _load_sidecar(
    path: str | Path,
    *,
    num_generations: int,
    reward_columns: Sequence[str],
    native_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Validate observed generation-batch IDs and join them one-to-one to native rows."""
    sidecar_path = Path(path)
    if not sidecar_path.is_file():
        raise FileNotFoundError(f"Native group sidecar does not exist: {sidecar_path}")
    rows: list[dict[str, Any]] = []
    with sidecar_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = strict_json_loads(line)
            except ValueError as exc:
                raise ValueError(
                    f"{sidecar_path.name}:{line_number}: invalid sidecar JSON ({exc})."
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(f"{sidecar_path.name}:{line_number}: expected a JSON object.")
            rows.append(row)
    if len(rows) != len(native_rows):
        raise ValueError(
            f"Group sidecar record count ({len(rows)}) does not match native row count "
            f"({len(native_rows)}). Missing, evicted, or repeated generation batches cannot "
            "be joined uniquely; no group computation is claimed."
        )

    seen_groups: set[str] = set()
    closed_groups: set[str] = set()
    group_summaries: dict[str, tuple[str, str, int]] = {}
    for index, row in enumerate(rows):
        line = index + 1
        if require_integer(row.get("schema_version"), "schema_version") != 1:
            raise ValueError(f"Sidecar row {line}: unsupported schema_version.")
        batch = require_integer(
            row.get("generation_batch_index"), "generation_batch_index", minimum=0
        )
        group_index = require_integer(row.get("group_index"), "group_index", minimum=0)
        candidate = require_integer(row.get("candidate_index"), "candidate_index", minimum=0)
        if candidate >= num_generations:
            raise ValueError(f"Sidecar row {line}: candidate_index={candidate} exceeds group size.")
        group_id = row.get("group_id")
        prompt_id = row.get("prompt_id")
        if not isinstance(group_id, str) or not group_id.strip():
            raise ValueError(f"Sidecar row {line}: group_id must be a non-empty string.")
        if not isinstance(prompt_id, str) or not prompt_id.strip():
            raise ValueError(f"Sidecar row {line}: prompt_id must be a non-empty string.")
        if not isinstance(row.get("prompt"), str) or not isinstance(row.get("completion"), str):
            raise ValueError(f"Sidecar row {line}: prompt and completion must be strings.")
        if group_id in closed_groups:
            raise ValueError(f"Sidecar row {line}: group {group_id!r} is not contiguous.")
        if group_id not in seen_groups:
            if group_id in group_summaries:
                raise ValueError(f"Sidecar row {line}: duplicate group {group_id!r}.")
            seen_groups.add(group_id)
            group_summaries[group_id] = (prompt_id, row["prompt"], batch * 10**6 + group_index)
        else:
            summary = group_summaries[group_id]
            if summary[0] != prompt_id or summary[1] != row["prompt"]:
                raise ValueError(f"Sidecar row {line}: group {group_id!r} mixes prompt identities.")
        # Track group boundaries and candidate sequence.
        if index == 0 or rows[index - 1]["group_id"] != group_id:
            if index > 0:
                closed_groups.add(rows[index - 1]["group_id"])
            if candidate != 0:
                raise ValueError(
                    f"Sidecar row {line}: a new group must start with candidate_index=0."
                )
        else:
            expected_candidate = rows[index - 1]["candidate_index"] + 1
            if candidate != expected_candidate:
                raise ValueError(
                    f"Sidecar row {line}: candidate order is not contiguous "
                    f"(expected {expected_candidate}, got {candidate})."
                )
        rewards = row.get("rewards")
        if not isinstance(rewards, Mapping):
            raise ValueError(f"Sidecar row {line}: rewards must be an object.")
        for column in reward_columns:
            if column not in rewards:
                raise ValueError(f"Sidecar row {line}: reward column {column!r} is absent.")
            side_value = _finite_number(rewards[column], f"sidecar.rewards.{column}")
            native_value = _finite_number(
                native_rows[index][column], f"native.{column}"
            )
            if side_value != native_value:
                raise ValueError(
                    f"Group sidecar mismatch at native row {index + 1} in reward {column!r}; "
                    "the sidecar does not describe this exact native row."
                )
        if row["prompt"] != native_rows[index].get("prompt") or row["completion"] != native_rows[
            index
        ].get("completion"):
            raise ValueError(
                f"Group sidecar mismatch at native row {index + 1} in prompt/completion; "
                "the sidecar does not describe this exact native row."
            )
        side_advantage = row.get("advantage")
        native_advantage = native_rows[index].get("advantage")
        if (side_advantage is None) != (native_advantage is None):
            raise ValueError(
                f"Group sidecar mismatch at native row {index + 1} in advantage presence."
            )
        if side_advantage is not None:
            if _finite_number(side_advantage, "sidecar.advantage") != _finite_number(
                native_advantage, "native.advantage"
            ):
                raise ValueError(
                    f"Group sidecar mismatch at native row {index + 1} in advantage; "
                    "the sidecar does not describe this exact native row."
                )

    next_group_start = 0
    while next_group_start < len(rows):
        group_id = rows[next_group_start]["group_id"]
        group_end = next_group_start
        while group_end < len(rows) and rows[group_end]["group_id"] == group_id:
            group_end += 1
        if group_end - next_group_start != num_generations:
            raise ValueError(
                f"Group sidecar group {group_id!r} has {group_end - next_group_start} "
                f"candidates; expected {num_generations}."
            )
        next_group_start = group_end
    return rows


def _parquet_files(path: Path) -> list[Path]:
    if path.is_dir():
        completions = path / "completions"
        search = completions if completions.is_dir() else path
        files = sorted(search.glob("*.parquet"))
    else:
        files = [path]
    if not files:
        raise FileNotFoundError(f"No native TRL parquet files found at {path}.")
    return files


def _read_parquet(path: Path) -> list[dict[str, Any]]:
    try:
        import pandas as pd
    except ImportError as exc:
        raise ValueError(
            "Reading native TRL parquet requires the optional pandas/pyarrow packages. "
            "Run in the TRL environment, or export native rows to JSONL first."
        ) from exc
    rows: list[dict[str, Any]] = []
    for file_path in _parquet_files(path):
        try:
            frame = pd.read_parquet(file_path)
        except Exception as exc:
            raise ValueError(
                f"Could not read native TRL parquet {file_path.name!r}: {exc}"
            ) from exc
        for row_index, raw in enumerate(frame.to_dict(orient="records")):
            row = {key: _normalize_value(value) for key, value in raw.items()}
            row["_source_line"] = len(rows) + 1
            row["_native_source_file"] = file_path.name
            row["_native_source_row"] = row_index
            rows.append(row)
    return rows


def _load_rows(input_path: str | Path) -> list[dict[str, Any]]:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Native TRL log does not exist: {path}")
    if path.is_file() and path.suffix.lower() in {".jsonl", ".ndjson"}:
        return _read_jsonl(path)
    if path.suffix.lower() == ".parquet" or path.is_dir():
        return _read_parquet(path)
    raise ValueError(
        "Native TRL input must be a .jsonl file, a .parquet file, or a run/completions "
        f"directory; got {path.name!r}."
    )


def _reward_columns(
    rows: Sequence[Mapping[str, Any]],
    explicit: Sequence[str] | None,
) -> list[str]:
    if not rows:
        raise ValueError("Native TRL input has no rows.")
    if explicit is not None:
        columns = [str(column) for column in explicit]
        if not columns:
            raise ValueError("reward_columns must not be empty.")
        unknown = sorted(set(columns) - set(rows[0]))
        if unknown:
            raise ValueError(f"Declared reward columns are absent: {unknown}.")
        return columns
    candidate_columns = [
        key for key in rows[0] if key not in _NATIVE_RESERVED and not key.startswith("_")
    ]
    if not candidate_columns:
        raise ValueError("Native TRL input contains no reward-function columns.")
    for row in rows:
        for column in candidate_columns:
            if column not in row:
                raise ValueError(f"Reward column {column!r} is missing from a later row.")
            value = row[column]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"Native TRL column {column!r} is non-numeric. Use the generic "
                    "adapter for unrelated dataset columns or export only native rows."
                )
    return candidate_columns


def _step(row: Mapping[str, Any], line_number: int) -> int:
    value = row.get("step")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(
            f"Line {line_number}: native TRL step must be a non-negative integer, got {value!r}."
        )
    return value


def convert_trl_native_with_report(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    task_reward_key: str,
    num_generations: int,
    aux_reward_weights: Mapping[str, float] | None = None,
    trainer_version: str | None = None,
    reward_columns: Sequence[str] | None = None,
    provenance_path: str | Path | None = None,
    sidecar_path: str | Path | None = None,
    allow_partial_native: bool = False,
) -> ConversionResult:
    """Convert native TRL per-completion logs into strict rollout records."""
    if isinstance(num_generations, bool) or not isinstance(num_generations, int):
        raise ValueError("num_generations must be an integer.")
    if num_generations < 2:
        raise ValueError("num_generations must be >= 2 to reconstruct TRL groups.")
    if not isinstance(task_reward_key, str) or not task_reward_key:
        raise ValueError("An explicit task_reward_key is required for native TRL logs.")
    rows = _load_rows(input_path)
    reward_columns = _reward_columns(rows, reward_columns)
    provenance_info: dict[str, Any] | None = None
    provenance_file = _discover_provenance(input_path, provenance_path)
    if provenance_file is not None:
        try:
            provenance_payload = strict_json_loads(provenance_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(
                f"Could not read native TRL provenance {provenance_file.name}: {exc}"
            ) from exc
        if not isinstance(provenance_payload, Mapping):
            raise ValueError(f"{provenance_file.name}: expected a JSON provenance object.")
        provenance_info = _validate_single_batch_provenance(
            provenance_payload,
            requested_num_generations=num_generations,
            source_name=provenance_file.name,
        )
        integrity = _verify_native_content(
            input_path,
            rows,
            provenance_payload,
            source_name=provenance_file.name,
        )
        provenance_info.update(integrity)
        if integrity["content_complete"] is False and not allow_partial_native:
            details = "; ".join(
                f"{check['check']} expected {check['expected']!r}, "
                f"observed {check['observed']!r}"
                for check in integrity["content_checks"]
                if not check["matched"]
            )
            raise ValueError(
                f"{provenance_file.name}: native content integrity mismatch "
                f"(expected/observed record count or digest differs): {details}. "
                "Pass allow_partial_native=True (CLI: --allow-partial-native) only "
                "for explicitly labeled subset analysis."
            )
    if task_reward_key not in reward_columns:
        raise ValueError(
            f"Task reward key {task_reward_key!r} is not a native reward column. "
            f"Available reward columns: {reward_columns}."
        )
    requested_weights = {
        str(name): _finite_number(value, f"aux_reward_weights.{name}")
        for name, value in (aux_reward_weights or {}).items()
    }
    unknown_weights = sorted(set(requested_weights) - set(reward_columns))
    if unknown_weights:
        raise ValueError(f"Weights refer to unknown reward columns: {unknown_weights}.")
    task_weight = requested_weights.get(task_reward_key, 1.0)
    if task_weight != 1.0:
        raise ValueError(
            "The canonical total is task_reward + weighted auxiliary rewards; a native "
            f"task weight other than 1.0 ({task_weight}) is not representable. Rescale "
            "rewards or extend the schema explicitly."
        )
    aux_columns = [column for column in reward_columns if column != task_reward_key]
    aux_weights = {column: requested_weights.get(column, 1.0) for column in aux_columns}
    sidecar_rows = (
        None
        if sidecar_path is None
        else _load_sidecar(
            sidecar_path,
            num_generations=num_generations,
            reward_columns=reward_columns,
            native_rows=rows,
        )
    )

    report = ConversionReport(
        adapter="trl-native",
        source_records=len(rows),
        task_reward_key=task_reward_key,
        task_reward_key_source="explicit",
        provenance=(
            dict(provenance_info)
            if provenance_info is not None
            else {
                "schedule_verified": False,
                "content_complete": None,
                "integrity_status": "no_provenance",
                "provenance_verified": False,
                "expected_records": None,
                "observed_records": len(rows),
                "observed_digest": None,
                "expected_digest": None,
                "content_checks": [],
            }
        ),
    )
    report.field_paths.update(
        {
            "step": "step",
            "prompt": "prompt",
            "completion": "completion",
            "task_reward": task_reward_key,
            "total_reward": "@derived:task_reward+weighted_aux",
            "logged_advantage": "advantage",
            "group_size": (
                "@sidecar:num_generations"
                if sidecar_rows is not None
                else "@assumed:num_generations"
            ),
            "source_line": "@source:jsonl_line_or_parquet_row_order",
        }
    )
    for column in aux_columns:
        report.field_paths[f"aux_rewards.{column}"] = column
    if sidecar_rows is not None:
        report.field_paths["prompt_id"] = "@sidecar:prompt_id"
        report.field_paths["group_id"] = "@sidecar:group_id"
        report.field_paths["generation_batch_index"] = "@sidecar:generation_batch_index"
    report.warn(
        "NATIVE_GROUPING_FROM_ORDER",
        (
            "TRL 0.29 completions parquet has no prompt/group IDs. Groups and prompt IDs "
            "are joined row-for-row from the explicitly supplied generation sidecar; "
            "the native prompt is still checked for contiguous equal-prompt chunks."
            if sidecar_rows is not None
            else "TRL 0.29 completions parquet has no prompt/group IDs; groups are contiguous "
            f"chunks of {num_generations} equal-prompt rows within each native step. This "
            "requires one logged generation batch per step (for example logging_steps=1, "
            "steps_per_generation=1, gradient_accumulation_steps=1, num_iterations=1). "
            "Mixed prompts, incomplete chunks, duplicate prompts within a step, and steps "
            "spanning files are rejected."
        ),
        field_path="step/prompt",
    )
    if sidecar_rows is not None:
        report.warn(
            "NATIVE_GROUPING_FROM_SIDECAR",
            "Group and prompt IDs come from the collector's separately recorded "
            "generation-batch sidecar and were matched one-to-one with native rows by "
            "prompt, completion, every reward column, and trainer advantage. The sidecar "
            "does not add native columns or alter trainer arithmetic.",
            field_path="group_id/prompt_id",
        )
    if provenance_info is not None:
        if provenance_info["content_complete"] is None:
            report.warn(
                "NATIVE_CONTENT_INTEGRITY_UNDECLARED",
                "The provenance manifest declared no expected exported record count, "
                "export digest, or native file digests. Only the observed input scope "
                "is reported; completeness of the original run is unknown.",
                field_path="provenance.export",
            )
        elif provenance_info["content_complete"] is False:
            report.warn(
                "NATIVE_CONTENT_INTEGRITY_MISMATCH",
                "The supplied artifact does not match the count/digest declared by "
                "provenance. This conversion is explicitly partial: schedule checks "
                "passed, but content completeness and provenance verification are false.",
                field_path="provenance.export",
            )

    step_order: list[int] = []
    rows_by_step: dict[int, list[tuple[int, Mapping[str, Any]]]] = {}
    seen_prompt_hashes: dict[str, str] = {}
    seen_source_rows: set[tuple[str, Any]] = set()
    for line_number, row in enumerate(rows, start=1):
        source_key = (
            str(row.get("_native_source_file", "unknown")),
            row.get("_native_source_row"),
        )
        if source_key[1] is not None and source_key in seen_source_rows:
            raise ValueError(
                f"Line {line_number}: duplicate native source row {source_key}; "
                "the input repeats a logged candidate."
            )
        seen_source_rows.add(source_key)
        step = _step(row, line_number)
        if step not in rows_by_step:
            if step_order and step < step_order[-1]:
                raise ValueError(
                    f"Line {line_number}: native rows must keep non-decreasing step order "
                    "so group reconstruction is unambiguous."
                )
            step_order.append(step)
            rows_by_step[step] = []
        elif step != step_order[-1]:
            raise ValueError(
                f"Line {line_number}: step {step} appears after another step. Native "
                "rows must be contiguous by step."
            )
        rows_by_step[step].append((line_number, row))

    for step in step_order:
        files = {
            str(row.get("_native_source_file", "unknown"))
            for _, row in rows_by_step[step]
        }
        if len(files) > 1:
            raise ValueError(
                f"Step {step} spans native files {sorted(files)}. Multi-file shards need "
                "explicit stable prompt/group IDs and cannot be aligned by row order."
            )

    records: list[RolloutRecord] = []
    native_row_offset = 0
    sidecar_prompt_texts: dict[str, str] = {}
    for step in step_order:
        step_rows = rows_by_step[step]
        if len(step_rows) % num_generations:
            raise ValueError(
                f"Step {step} has {len(step_rows)} rows, not divisible by "
                f"num_generations={num_generations}; the group set is incomplete."
            )
        prompts_in_step: set[str] = set()
        for group_index in range(len(step_rows) // num_generations):
            chunk = step_rows[
                group_index * num_generations : (group_index + 1) * num_generations
            ]
            prompts = []
            for line_number, row in chunk:
                prompt = row.get("prompt")
                if not isinstance(prompt, str):
                    raise ValueError(
                        f"Line {line_number}: native TRL prompt must be a string in the "
                        "completions log."
                    )
                if not isinstance(row.get("completion"), str):
                    raise ValueError(
                        f"Line {line_number}: native TRL completion must be a string."
                    )
                prompts.append(prompt)
            if len(set(prompts)) != 1:
                raise ValueError(
                    f"Step {step}, group chunk {group_index}: rows mix multiple prompts. "
                    "The supplied num_generations or the native row order is unreliable."
                )
            prompt = prompts[0]
            if sidecar_rows is not None:
                sidecar_group = sidecar_rows[native_row_offset]
                group_id = str(sidecar_group["group_id"])
                prompt_id = str(sidecar_group["prompt_id"])
                previous_text = sidecar_prompt_texts.get(prompt_id)
                if previous_text is not None and previous_text != prompt:
                    raise ValueError(
                        f"Sidecar prompt_id {prompt_id!r} maps to multiple rendered prompts."
                    )
                sidecar_prompt_texts[prompt_id] = prompt
            else:
                if prompt in prompts_in_step:
                    raise ValueError(
                        f"Step {step}: prompt repeats across group chunks. Cannot distinguish "
                        "multiple dataset rows with identical rendered prompts."
                    )
                prompts_in_step.add(prompt)
                prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
                previous_prompt = seen_prompt_hashes.get(prompt_hash)
                if previous_prompt is not None and previous_prompt != prompt:
                    raise ValueError(f"SHA-256 prefix collision for prompt ID at step {step}.")
                seen_prompt_hashes[prompt_hash] = prompt
                prompt_id = f"native_p_{prompt_hash}"
                group_id = f"s{step:05d}_g{group_index:04d}"

            for candidate_index, (line_number, row) in enumerate(chunk):
                sidecar_row = (
                    None
                    if sidecar_rows is None
                    else sidecar_rows[native_row_offset + candidate_index]
                )
                completion = row["completion"]
                if "completion_tokens" in row:
                    token_value = row["completion_tokens"]
                    if isinstance(token_value, bool) or not isinstance(token_value, int):
                        raise ValueError(
                            f"Line {line_number}: completion_tokens must be an integer."
                        )
                    if token_value < 0:
                        raise ValueError(
                            f"Line {line_number}: completion_tokens must be non-negative."
                        )
                    token_source = "native_field"
                else:
                    token_value = len(completion.split())
                    token_source = "whitespace_estimate"
                if "truncated" in row:
                    truncated = row["truncated"]
                    if not isinstance(truncated, bool):
                        raise ValueError(
                            f"Line {line_number}: truncated must be a bool when present."
                        )
                    truncation_recorded = True
                else:
                    truncated = False
                    truncation_recorded = False
                reward_values = {
                    column: _finite_number(row[column], column)
                    for column in reward_columns
                }
                task_reward = reward_values[task_reward_key]
                aux_rewards = {
                    column: reward_values[column] for column in aux_columns
                }
                total_reward = finite_fsum(
                    [
                        task_reward,
                        *(
                            aux_weights[column] * aux_rewards[column]
                            for column in aux_columns
                        ),
                    ],
                    "the weighted total reward",
                )
                advantage = row.get("advantage")
                logged_advantage = (
                    None
                    if advantage is None
                    else _finite_number(advantage, "advantage")
                )
                version = trainer_version or row.get("_trainer_version") or "unspecified"
                schedule_verified = bool(
                    provenance_info is not None
                    and provenance_info.get("schedule_verified") is True
                )
                content_complete = (
                    None
                    if provenance_info is None
                    else provenance_info.get("content_complete")
                )
                if sidecar_row is not None:
                    advantage_batch_id = (
                        f"generation_batch_{sidecar_row['generation_batch_index']}"
                        if schedule_verified
                        else None
                    )
                else:
                    advantage_batch_id = (
                        f"native_step_{step}" if schedule_verified else None
                    )
                metadata = {
                    "native_trainer": {
                        "name": "trl",
                        "version": str(version),
                        "log_format": "log_completions per-completion rows",
                    },
                    "native_source": {
                        "file": str(row.get("_native_source_file", "unknown")),
                        "row_index": row.get("_native_source_row"),
                    },
                    "native_grouping": {
                        "basis": (
                            "observed_generation_batch_sidecar"
                            if sidecar_row is not None
                            else "contiguous_equal_prompt_rows_within_step"
                        ),
                        "assumed_num_generations": num_generations,
                        "file_level_sharding_supported": False,
                        "require_one_generation_batch_per_logged_step": True,
                        "schedule_verified": schedule_verified,
                        "content_complete": content_complete,
                        "integrity_status": (
                            "no_provenance"
                            if provenance_info is None
                            else provenance_info.get("integrity_status")
                        ),
                        "provenance_verified": bool(
                            schedule_verified and content_complete is True
                        ),
                        "advantage_batch_id": advantage_batch_id,
                        "batch_boundaries_verified": schedule_verified,
                        "expected_records": (
                            None
                            if provenance_info is None
                            else provenance_info.get("expected_records")
                        ),
                        "observed_records": (
                            len(rows)
                            if provenance_info is None
                            else provenance_info.get("observed_records")
                        ),
                    },
                    "truncation_recorded": truncation_recorded,
                    "completion_tokens_source": token_source,
                }
                source_fields = {
                    "step": "step",
                    "prompt_id": (
                        "@sidecar:prompt_id"
                        if sidecar_row is not None
                        else "@derived:sha256(native_prompt)"
                    ),
                    "group_id": (
                        "@sidecar:group_id"
                        if sidecar_row is not None
                        else "@derived:batch_num_generations"
                    ),
                    "completion_id": "@derived:candidate_offset",
                    "prompt": "prompt",
                    "completion": "completion",
                    "completion_tokens": (
                        "completion_tokens"
                        if token_source == "native_field"
                        else "@estimated:whitespace_tokens"
                    ),
                    "task_reward": task_reward_key,
                    "total_reward": "@derived:task_reward+weighted_aux",
                    "aux_rewards": "reward_columns_except_task_reward",
                    "logged_advantage": "advantage",
                    "group_size": (
                        "@sidecar:num_generations"
                        if sidecar_row is not None
                        else "@assumed:num_generations"
                    ),
                    "truncated": (
                        "truncated" if truncation_recorded else "@unknown:not_recorded"
                    ),
                }
                if sidecar_row is not None:
                    metadata["native_grouping"]["generation_batch_index"] = sidecar_row[
                        "generation_batch_index"
                    ]
                    metadata["native_grouping"]["generation_group_index"] = sidecar_row[
                        "group_index"
                    ]
                    metadata["native_grouping"]["observed_candidate_index"] = sidecar_row[
                        "candidate_index"
                    ]
                records.append(
                    RolloutRecord(
                        step=step,
                        prompt_id=prompt_id,
                        group_id=group_id,
                        completion_id=f"c{candidate_index}",
                        prompt=prompt,
                        completion=completion,
                        completion_tokens=token_value,
                        task_reward=task_reward,
                        aux_rewards=aux_rewards,
                        total_reward=total_reward,
                        action_type=str(row.get("action_type", "unknown")),
                        error_tag=str(row.get("error_tag", "not_provided")),
                        eval_success=row.get("eval_success"),
                        logprob_mean=row.get("logprob_mean"),
                        entropy_mean=row.get("entropy_mean"),
                        kl_mean=row.get("kl_mean"),
                        clip_frac=row.get("clip_frac"),
                        logged_advantage=logged_advantage,
                        aux_weights=aux_weights,
                        group_size=num_generations,
                        source_line=int(row["_source_line"]),
                        source_fields=source_fields,
                        truncated=truncated,
                        metadata=metadata,
                    )
                )
            native_row_offset += len(chunk)

    report.converted_records = len(records)
    report.warn(
        "NATIVE_TRUNCATION_NOT_RECORDED",
        "TRL 0.29 completions parquet does not include finish reasons or truncation "
        "flags. Records are not marked truncated unless an explicit exported field "
        "was supplied. Absence of a truncation mark is not proof of complete generation.",
        field_path="truncated",
    )
    report.warn(
        "NATIVE_TOKEN_COUNT_ESTIMATED",
        "TRL 0.29 completions parquet does not include token counts. Without an explicit "
        "completion_tokens field, whitespace token counts are marked as estimates. "
        "Length-based diagnostics must not be treated as tokenizer-exact.",
        field_path="completion_tokens",
    )
    if output_path is not None:
        dump_rollouts(records, output_path)
    return ConversionResult(records=records, report=report)
