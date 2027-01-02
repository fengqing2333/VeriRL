"""Build a reproducible real-data diagnostic casebook for VeriRL V5.1.

Input is a canonical rollout JSONL converted from a real TRL run.  Real
records, explicitly labelled controlled copies, and evidence-gap controls are
kept separate in the output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from typing import Any

from verirl.diagnostics import (
    AdvantageAuditConfig,
    DiagnosticConfig,
    analyze_rollouts,
    audit_logged_advantages,
    compute_group_advantages,
)
from verirl.schema import RolloutRecord, load_rollouts


def _group_records(
    records: list[RolloutRecord], step: int, group_id: str
) -> list[RolloutRecord]:
    return [record for record in records if record.step == step and record.group_id == group_id]


def _raw_candidate(item: Any, record: RolloutRecord) -> dict[str, Any]:
    return {
        "completion_id": item.completion_id,
        "source_line": item.source_line,
        "native_source": record.metadata.get("native_source"),
        "prompt": record.prompt,
        "completion": record.completion,
        "task_reward": item.task_reward,
        "aux_rewards": item.aux_rewards,
        "aux_reward_total": item.aux_reward_total,
        "total_reward": item.total_reward,
        "recomputed_advantage": item.recomputed_advantage,
        "logged_advantage": item.logged_advantage,
        "abs_deviation": item.deviation,
    }


def _single_group_diagnosis(records: list[RolloutRecord]) -> dict[str, Any]:
    report = analyze_rollouts(
        records, DiagnosticConfig(eps=1e-4, std_ddof=1)
    )
    return {
        "total_records": report.total_records,
        "group_metrics_available": report.data_quality.group_metrics_available,
        "group_stats": None if report.group_stats is None else report.group_stats.to_dict(),
        "group_index": [group.to_dict() for group in report.group_index],
        "warnings": [warning.to_dict() for warning in report.warnings],
        "issue_codes": [issue.code for issue in report.data_quality.issues],
    }


def _with_weights(
    records: list[RolloutRecord], *, weight: float, label: str
) -> list[RolloutRecord]:
    result: list[RolloutRecord] = []
    for record in records:
        aux = record.aux_rewards["format_score"]
        task = 0.0 if record.task_reward is None else record.task_reward
        metadata = {
            **record.metadata,
            "synthetic_analysis_copy": {
                "label": label,
                "changed_fields": ["aux_weights", "total_reward", "logged_advantage"],
                "generated_text_unchanged": True,
            },
        }
        result.append(
            replace(
                record,
                aux_weights={"format_score": weight},
                total_reward=task + weight * aux,
                logged_advantage=None,
                metadata=metadata,
            )
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    records = load_rollouts(args.rollouts)
    baseline = analyze_rollouts(records, DiagnosticConfig(eps=1e-4, std_ddof=1))
    audit = audit_logged_advantages(
        records,
        AdvantageAuditConfig(
            eps=1e-4,
            std_ddof=1,
            tolerance=1e-5,
            normalization="group",
        ),
    )
    assert baseline.group_stats is not None
    groups_by_key: OrderedDict[tuple[int, str], list[RolloutRecord]] = OrderedDict()
    for record in records:
        groups_by_key.setdefault((record.step, record.group_id), []).append(record)
    index_by_key = {
        (group.step, group.group_id): group for group in baseline.group_index
    }
    audit_by_key = {
        (group.step, group.group_id): group for group in audit.groups
    }
    flagged_keys = [
        key for key, group in index_by_key.items() if group.all_wrong_aux_variance
    ]
    if not flagged_keys:
        raise ValueError("No natural all-wrong auxiliary-variance group was found.")
    flagged_key = flagged_keys[0]
    flagged_group = index_by_key[flagged_key]
    flagged_audit = audit_by_key[flagged_key]
    flagged_records = groups_by_key[flagged_key]

    candidates = {
        "all_correct": next(
            key
            for key, group in index_by_key.items()
            if group.task_success_count == group.observed_records
        ),
        "mixed": next(
            key
            for key, group in index_by_key.items()
            if 0 < group.task_success_count < group.observed_records
        ),
        "all_wrong_same_auxiliary": next(
            key
            for key, group in index_by_key.items()
            if group.task_success_count == 0 and group.aux_reward_std <= 1e-12
        ),
        "natural_all_wrong_auxiliary_variance": flagged_key,
    }
    controls: dict[str, Any] = {}
    for name, key in candidates.items():
        selected = groups_by_key[key]
        controls[name] = {
            "classification": "real_trl_rows",
            "step": key[0],
            "group_id": key[1],
            "prompt_ids": index_by_key[key].prompt_ids,
            "source_lines": index_by_key[key].source_lines,
            "diagnosis": _single_group_diagnosis(selected),
        }

    # Explicitly labelled modification: real text, changed auxiliary labels.
    all_correct_key = candidates["all_correct"]
    all_correct_aux_variant = [
        replace(
            record,
            aux_rewards={"format_score": float(index in (0, 2))},
            total_reward=float(record.task_reward or 0.0)
            + 0.25 * float(index in (0, 2)),
            logged_advantage=None,
            metadata={
                **record.metadata,
                "synthetic_analysis_copy": {
                    "label": "all_correct_auxiliary_variance_negative_control",
                    "changed_fields": ["aux_rewards", "total_reward", "logged_advantage"],
                    "generated_text_unchanged": True,
                },
            },
        )
        for index, record in enumerate(groups_by_key[all_correct_key])
    ]
    controls["synthetic_all_correct_auxiliary_variance"] = {
        "classification": "synthetic_modification_of_real_trl_rows",
        "step": all_correct_key[0],
        "group_id": all_correct_key[1],
        "diagnosis": _single_group_diagnosis(all_correct_aux_variant),
    }

    # Recall regression: all candidates fail, primary rewards vary below gate,
    # and auxiliary rewards vary.  This is a synthetic diagnostic control.
    false_negative_control = [
        replace(
            record,
            task_reward=value,
            aux_rewards={"format_score": aux},
            total_reward=value + 0.25 * aux,
            logged_advantage=None,
            metadata={
                **record.metadata,
                "synthetic_analysis_copy": {
                    "label": "all_wrong_varying_failed_task_rewards",
                    "changed_fields": [
                        "task_reward",
                        "aux_rewards",
                        "total_reward",
                        "logged_advantage",
                    ],
                    "generated_text_unchanged": True,
                },
            },
        )
        for record, value, aux in zip(
            groups_by_key[all_correct_key],
            [0.4, 0.3, 0.2, 0.1],
            [1.0, 0.0, 1.0, 0.0],
            strict=True,
        )
    ]
    controls["synthetic_all_wrong_varying_task"] = {
        "classification": "synthetic_modification_of_real_trl_rows",
        "step": all_correct_key[0],
        "group_id": all_correct_key[1],
        "task_success_threshold": 0.5,
        "diagnosis": _single_group_diagnosis(false_negative_control),
    }

    # Evidence gap: remove primary labels while keeping text and auxiliary reward.
    missing_task = [
        replace(
            record,
            task_reward=None,
            total_reward=0.25 * record.aux_rewards["format_score"],
            logged_advantage=None,
            metadata={
                **record.metadata,
                "synthetic_analysis_copy": {
                    "label": "missing_primary_task_rewards",
                    "changed_fields": ["task_reward", "total_reward", "logged_advantage"],
                    "generated_text_unchanged": True,
                },
            },
        )
        for record in flagged_records
    ]
    evidence_gap = {
        "classification": "synthetic_modification_of_real_trl_rows",
        "diagnosis": _single_group_diagnosis(missing_task),
        "advantage_audit": audit_logged_advantages(
            missing_task, AdvantageAuditConfig(eps=1e-4, std_ddof=1)
        ).to_dict(),
    }

    missing_one_advantage = [
        replace(record, logged_advantage=None) if index == 1 else record
        for index, record in enumerate(flagged_records)
    ]
    partial_advantage = audit_logged_advantages(
        missing_one_advantage,
        AdvantageAuditConfig(eps=1e-4, std_ddof=1, tolerance=1e-5),
    )

    weight_counterfactual: list[dict[str, Any]] = []
    for weight in (0.25, 0.025, 0.0):
        copied = _with_weights(
            flagged_records, weight=weight, label=f"fixed_generation_weight_{weight}"
        )
        totals = [record.total_reward for record in copied]
        advantages = compute_group_advantages(totals, eps=1e-4, ddof=1)
        pair = zip(flagged_records, advantages, strict=True)
        weight_counterfactual.append(
            {
                "weight": weight,
                "total_rewards": totals,
                "advantages": advantages,
                "total_abs_advantage": sum(abs(value) for value in advantages),
                "text_changed": False,
                "logged_advantage_cleared": True,
                "candidates": [
                    {
                        "completion_id": record.completion_id,
                        "completion": record.completion,
                        "advantage": advantage,
                    }
                    for record, advantage in pair
                ],
            }
        )

    casebook = {
        "schema": "verirl-v5.1-diagnostic-casebook",
        "source": {
            "rollouts_file": args.rollouts.name,
            "rollouts_sha256": hashlib.sha256(args.rollouts.read_bytes()).hexdigest(),
            "records": len(records),
            "groups": baseline.group_stats.total_groups,
            "diagnostic_config": baseline.config.to_dict(),
            "evidence_scope": (
                "Real TRL rows; no independent eval_success labels. Reward-shaping "
                "variance is not a reward-hacking or training-quality claim."
            ),
        },
        "natural_summary": baseline.group_stats.to_dict(),
        "flagged_group_keys": [
            {"step": step, "group_id": group_id} for step, group_id in flagged_keys
        ],
        "primary_natural_case": {
            "classification": "real_trl_rows",
            "step": flagged_group.step,
            "group_id": flagged_group.group_id,
            "prompt_ids": flagged_group.prompt_ids,
            "source_lines": flagged_group.source_lines,
            "mean_total_reward": flagged_group.mean_total_reward,
            "total_reward_std": flagged_group.total_reward_std,
            "task_success_count": flagged_group.task_success_count,
            "all_wrong_aux_variance": flagged_group.all_wrong_aux_variance,
            "trigger": (
                "task_success_count == 0 and auxiliary_reward_std > std_tol"
            ),
            "candidates": [
                _raw_candidate(item, record)
                for item, record in zip(
                    flagged_audit.items, flagged_records, strict=True
                )
            ],
        },
        "controls": controls,
        "evidence_gap": evidence_gap,
        "partial_missing_advantage": {
            "verdict": partial_advantage.verdict,
            "passed": partial_advantage.passed,
            "compared_groups": partial_advantage.compared_groups,
            "groups_missing_logged_advantage": partial_advantage.groups_missing_logged_advantage,
            "record_coverage": partial_advantage.record_coverage,
        },
        "weight_counterfactual": {
            "scope": (
                "Fixed real generated text, hand recomputed scalar advantages; not "
                "offline reweighting of a trainer run and not gradient contributions."
            ),
            "aggregation": "sum_then_normalize",
            "normalization": "group",
            "std_ddof": 1,
            "eps": 1e-4,
            "variants": weight_counterfactual,
        },
    }
    (args.out_dir / "diagnostic_casebook.json").write_text(
        json.dumps(casebook, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    lines = [
        "# V5.1 Diagnostic Reliability Casebook",
        "",
        f"Input: `{args.rollouts.name}` ({len(records)} real TRL rows). "
        "Independent `eval_success` labels are absent; the finding is a "
        "reward-shaping signal, not proof of reward hacking.",
        "",
        "## Natural flagged group",
        "",
        f"- Step {flagged_group.step}, group `{flagged_group.group_id}`, prompts "
        f"{flagged_group.prompt_ids}",
        f"- Task successes: {flagged_group.task_success_count}/"
        f"{flagged_group.observed_records}",
        f"- Task-reward standard deviation: {flagged_group.task_reward_std}",
        f"- Auxiliary-reward standard deviation: {flagged_group.aux_reward_std}",
        f"- Total-reward mean/std: {flagged_group.mean_total_reward} / "
        f"{flagged_group.total_reward_std}",
        "",
        "| Candidate | Source line | Native source | Completion | Task | Format | "
        "Total | Recomputed advantage | Logged advantage |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for candidate in casebook["primary_natural_case"]["candidates"]:
        native = candidate["native_source"] or {}
        lines.append(
            f"| `{candidate['completion_id']}` | {candidate['source_line']} | "
            f"`{native.get('file')}:{native.get('row_index')}` | "
            f"`{candidate['completion']}` | {candidate['task_reward']} | "
            f"{candidate['aux_rewards']['format_score']} | {candidate['total_reward']} | "
            f"{candidate['recomputed_advantage']:.12g} | "
            f"{candidate['logged_advantage']:.12g} |"
        )
    lines.extend(
        [
            "",
            "## Controls",
            "",
            "| Control | Evidence class | All-wrong aux-var groups | Group metrics |",
            "|---|---|---:|---|",
        ]
    )
    for name, control in controls.items():
        stats = control["diagnosis"]["group_stats"]
        count = "N/A" if stats is None else str(stats["all_wrong_aux_var_groups"])
        lines.append(
            f"| `{name}` | `{control['classification']}` | {count} | "
            f"{control['diagnosis']['group_metrics_available']} |"
        )
    lines.extend(
        [
            "",
            "## Evidence gaps",
            "",
            f"- Missing primary task labels: group metrics available = "
            f"`{evidence_gap['diagnosis']['group_metrics_available']}`; issue codes: "
            f"`{evidence_gap['diagnosis']['issue_codes']}`.",
            f"- One missing logged advantage: verdict = "
            f"`{partial_advantage.verdict}`, passed = `{partial_advantage.passed}`, "
            f"record coverage = `{partial_advantage.record_coverage}`.",
            "",
            "## Fixed-text weight counterfactual",
            "",
            "| Auxiliary weight | Total rewards | Recomputed advantages |",
            "|---:|---|---|",
        ]
    )
    for variant in weight_counterfactual:
        lines.append(
            f"| {variant['weight']} | `{variant['total_rewards']}` | "
            f"`{[round(value, 8) for value in variant['advantages']]}` |"
        )
    lines.extend(
        [
            "",
            "`eps=1e-4`, `ddof=1`, `sum_then_normalize`, group normalization. The "
            "0.1x weight preserves near-identical standardized advantages because the "
            "denominator scales too; setting the auxiliary weight to zero collapses "
            "this constant-task group to zero advantages. Fixed text is unchanged. "
            "These are scalar advantages, not actual gradients.",
            "",
        ]
    )
    (args.out_dir / "diagnostic_casebook.md").write_text(
        "\n".join(lines), encoding="utf-8", newline="\n"
    )
    print(
        json.dumps(
            {
                "natural_flagged_groups": len(flagged_keys),
                "flagged_group_id": flagged_group.group_id,
                "controls": len(controls),
                "missing_task_group_metrics_available": evidence_gap["diagnosis"][
                    "group_metrics_available"
                ],
                "partial_advantage_verdict": partial_advantage.verdict,
                "output_dir": str(args.out_dir),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
