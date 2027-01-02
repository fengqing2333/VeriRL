"""Explicit adapter for the official verl PPO rollout-dump JSONL contract.

Inspected against verl 0.10.0 ``ppo/v1/trainer_base.py``: its generation dump
contains input/output/score/step/uid but does **not** contain native scalar
advantages (advantages are token-level tensors computed later). This adapter
therefore never populates ``logged_advantage`` and never claims batch-boundary
or trainer-arithmetic verification. The grouping is reconstructed from UID.
No real verl trajectory was available for this release; tests are synthetic
contract tests, not real framework evidence.
"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from verirl.adapters.report import ConversionReport, ConversionResult
from verirl.numerics import strict_json_loads
from verirl.path_safety import ensure_safe_output_paths
from verirl.schema import RolloutRecord, RolloutValidationError, dump_rollouts


def convert_verl_rollout_jsonl_with_report(
    input_path: str | Path,
    output_path: str | Path | None,
    *,
    num_generations: int,
    trainer_version: str | None = None,
) -> ConversionResult:
    """Convert a confirmed rollout-dump shape without inventing advantages."""
    if isinstance(num_generations, bool) or not isinstance(num_generations, int):
        raise ValueError("num_generations must be an integer.")
    if num_generations < 2:
        raise ValueError("num_generations must be >= 2 for a verl rollout group.")
    ensure_safe_output_paths(
        [("verl rollout dump", input_path)],
        [("--out", output_path)],
    )
    source = Path(input_path)
    report = ConversionReport(
        adapter="verl-rollout",
        task_reward_key="score",
        task_reward_key_source="confirmed official dump field",
        provenance={
            "adapter": "verl-rollout",
            "inspected_package": "verl==0.10.0",
            "source_contract": "verl.trainer.ppo.v1.trainer_base._write_generations",
            "trainer_version": trainer_version,
            "native_advantage_available": False,
            "advantage_status": "not_present_in_rollout_dump",
            "grouping": "parsed from uid; not a trainer-provided group ID",
            "batch_boundaries_verified": False,
            "schedule_verified": None,
            "real_framework_trajectory_verified": False,
        },
    )
    report.field_paths = {
        "step": "step",
        "prompt": "input",
        "completion": "output",
        "task_reward": "score",
        "total_reward": "score",
        "logged_advantage": "@absent:not in official rollout dump",
        "prompt_id": "@parsed:uid prefix",
        "group_id": "@parsed:uid prefix",
        "completion_id": "uid",
        "source_line": "@source:jsonl_line",
        "completion_tokens": "@estimated:whitespace",
        "truncated": "@unknown:not recorded",
    }
    rows: list[tuple[int, int, str, str, str, str, float, bool]] = []
    seen_uid: set[str] = set()
    with source.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            report.source_records += 1
            try:
                payload = strict_json_loads(stripped)
                if not isinstance(payload, dict):
                    raise ValueError("expected a JSON object")
                required = ("step", "uid", "input", "output", "score")
                missing = [name for name in required if name not in payload]
                if missing:
                    raise ValueError(f"missing required fields {missing}")
                step = payload["step"]
                uid = payload["uid"]
                prompt = payload["input"]
                completion = payload["output"]
                score = payload["score"]
                if isinstance(step, bool) or not isinstance(step, int) or step < 0:
                    raise ValueError("step must be a non-negative integer")
                if not isinstance(uid, str) or not uid:
                    raise ValueError("uid must be a non-empty string")
                if not isinstance(prompt, str) or not isinstance(completion, str):
                    raise ValueError("input and output must be decoded strings")
                if (
                    isinstance(score, bool)
                    or not isinstance(score, (int, float))
                    or not math.isfinite(float(score))
                ):
                    raise ValueError("score must be one finite number")
                parts = uid.rsplit("_", 2)
                if len(parts) != 3 or not parts[1].isdigit() or not parts[2].isdigit():
                    raise ValueError(
                        "uid must have the observed sample_rollout_output numeric suffix"
                    )
                group_key = parts[0]
                if not group_key:
                    raise ValueError("uid has an empty sample prefix")
                if uid in seen_uid:
                    raise ValueError(f"duplicate uid {uid!r}")
            except ValueError as exc:
                raise RolloutValidationError(
                    f"verl rollout line {line_number}: {exc}", line_number=line_number
                ) from exc
            seen_uid.add(uid)
            synthetic = payload.get("synthetic") is True
            rows.append(
                (
                    step,
                    line_number,
                    group_key,
                    uid,
                    prompt,
                    completion,
                    float(score),
                    synthetic,
                )
            )
    if not rows:
        raise ValueError("verl rollout dump contains no records.")
    rows.sort(key=lambda item: (item[0], item[2], item[3]))
    groups: dict[tuple[int, str], list[tuple[int, int, str, str, str, str, float, bool]]] = (
        defaultdict(list)
    )
    for row in rows:
        groups[(row[0], row[2])].append(row)
    records: list[RolloutRecord] = []
    for (step, group_key), group_rows in groups.items():
        if len(group_rows) != num_generations:
            raise ValueError(
                f"verl group step={step} uid_prefix={group_key!r} has {len(group_rows)} "
                f"rows, expected num_generations={num_generations}."
            )
        for step_number, line_number, _, uid, prompt, output, score, synthetic in group_rows:
            metadata: dict[str, Any] = {
                "adapter": "verl_rollout",
                "native_advantage_available": False,
                "verl_uid": uid,
                "completion_tokens_source": "whitespace_estimate",
                "truncation_recorded": False,
            }
            if synthetic:
                metadata["synthetic"] = True
            records.append(
                RolloutRecord(
                    step=step_number,
                    prompt_id=group_key,
                    group_id=group_key,
                    completion_id=uid,
                    prompt=prompt,
                    completion=output,
                    completion_tokens=max(1, len(output.split())),
                    task_reward=score,
                    aux_rewards={},
                    total_reward=score,
                    action_type="unknown",
                    error_tag="not_provided",
                    eval_success=None,
                    logged_advantage=None,
                    aux_weights={},
                    group_size=num_generations,
                    source_line=line_number,
                    source_fields={
                        "task_reward": "score",
                        "logged_advantage": "@absent",
                    },
                    truncated=False,
                    metadata=metadata,
                )
            )
    for warning in (
        (
            "VERL_NATIVE_ADVANTAGE_ABSENT",
            "verl v0.10.0 rollout dumps have no scalar advantage. All logged_advantage "
            "values remain missing; audits are recomputation-only, not trainer-consistent.",
        ),
        (
            "VERL_GROUPING_PARSED_FROM_UID",
            "Groups and candidate order are reconstructed from the dump UID. No native "
            "batch-boundary evidence is supplied.",
        ),
        (
            "VERL_NO_INDEPENDENT_EVAL",
            "The dump has no eval_success labels; held-out claims remain unavailable.",
        ),
        (
            "VERL_LENGTH_AND_FINISH_UNKNOWN",
            "Completion length is a whitespace estimate and truncation is not recorded.",
        ),
    ):
        report.warn(warning[0], warning[1])
    report.converted_records = len(records)
    if output_path is not None:
        dump_rollouts(records, output_path, protected_inputs=[("verl rollout dump", source)])
    return ConversionResult(records=records, report=report)
