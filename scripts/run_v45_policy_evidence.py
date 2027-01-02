"""Reproduce V4.5.2 policy-degradation evidence from frozen local V4 artifacts (CPU only).

This is an acceptance/evidence script, not a training script. It never retrains,
never changes V4 artifacts, and writes only under runs/v4_5/policy/.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from verirl.data.bfcl_transfer import load_frozen_bfcl_transfer_subset
from verirl.policy_compare import (
    PolicyCompareConfig,
    compare_policy_files,
    write_policy_comparison,
)
from verirl.verifiers.tool_use import parse_tool_response

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (101, 202, 303, 404, 505)
ARMS = ("B1_easy_neg", "B2_hard_neg")


def _rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _canonical_digest(payload: Any) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def build_bfcl_simple_records() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Normalize frozen unseen BFCL simple predictions scored by VeriRL's XML adapter."""
    examples, _ = load_frozen_bfcl_transfer_subset(
        ROOT / "runs" / "v4" / "bfcl_v4_frozen", num_simple=150, num_irrelevance=139
    )
    examples = [example for example in examples if example.subset == "simple"]
    reference = {
        example.item_id: _canonical_digest(
            {
                "item_id": example.item_id,
                "subset": example.subset,
                "user_query": example.user_query,
                "tools": example.tools,
                "possible_answers": example.possible_answers,
            }
        )
        for example in examples
    }
    by_arm: dict[str, list[dict[str, Any]]] = {}
    version_seen: set[str] = set()
    for arm in ARMS:
        rows: list[dict[str, Any]] = []
        for seed in SEEDS:
            base = (
                ROOT
                / "runs"
                / "v4"
                / "v4_3"
                / "bfcl_unseen"
                / f"bfcl_v4_{arm}_seed{seed}"
            )
            metrics = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
            version = (
                f"{metrics['adapter_version']}+manifest:{metrics['bfcl_manifest_sha256'][:12]}"
            )
            version_seen.add(version)
            per_item = [item for item in metrics["per_item"] if item["subset"] == "simple"]
            assert {item["item_id"] for item in per_item} == set(reference)
            for line_number, item in enumerate(per_item, start=1):
                rows.append(
                    {
                        "dataset": "bfcl_v3_simple_unseen_xml_adapter",
                        "seed": str(seed),
                        "item_id": item["item_id"],
                        "correct": bool(item["exact_match"]),
                        "action": item["parsed_action"],
                        "error": item.get("reason"),
                        "group": "simple",
                        "scenario_id": item["item_id"],
                        "task_version": version,
                        "reference_id": reference[item["item_id"]],
                        "subset": "simple",
                        "source_line": line_number,
                    }
                )
        by_arm[arm] = rows
    assert len(version_seen) == 1
    return by_arm[ARMS[0]], by_arm[ARMS[1]]


def _synthetic_explanation(record: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    action = str(record["action_type"])
    metadata = record["metadata"]
    expected_action = str(metadata.get("expected_action", "call"))
    target = metadata.get("primary_tool")
    calls = parse_tool_response(record["completion"]).tool_calls if action == "call" else []
    names = [str(call.get("name", "")) for call in calls]
    function_name_correct: bool | None = None
    timing_correct = action == expected_action
    if action == "call":
        function_name_correct = bool(names) and all(name == target for name in names)
        if expected_action == "clarify":
            explanation = (
                "premature_call_target_name_correct"
                if function_name_correct
                else "premature_call_wrong_tool_name"
            )
        else:
            explanation = (
                "call_target_name_correct" if function_name_correct else "call_wrong_tool_name"
            )
    elif action == "refuse":
        explanation = "refusal_instead_of_clarify" if expected_action == "clarify" else "refusal"
    elif action == "clarify":
        explanation = "clarification_given"
    elif action == "malformed":
        explanation = "malformed_output"
    else:
        explanation = f"other_{action}"
    attributes = {
        "timing_correct": timing_correct,
        "function_name_correct": function_name_correct,
        "called_tools": names,
        "expected_action": expected_action,
        "expected_tool": target,
        "tool_family": metadata.get("tool_family"),
        "cell_type": metadata.get("cell_type"),
    }
    return explanation, attributes


def build_synthetic_missing_records() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Normalize frozen V4 test avail_missing rollouts from two arms across five seeds."""
    arm_rows: dict[str, list[dict[str, Any]]] = {}
    for arm in ARMS:
        rows: list[dict[str, Any]] = []
        for seed in SEEDS:
            source_dir = (
                ROOT
                / "runs"
                / "v4"
                / "v4_3"
                / "formal"
                / f"{arm}_seed{seed}"
            )
            records = [
                record
                for record in _rows(source_dir / "eval_test_rollouts.jsonl")
                if record["metadata"].get("cell_type") == "avail_missing"
            ]
            assert len(records) == 120
            for line_number, record in enumerate(records, start=1):
                explanation, attributes = _synthetic_explanation(record)
                metadata = record["metadata"]
                reference = _canonical_digest(
                    {
                        "prompt_id": record["prompt_id"],
                        "prompt": record["prompt"],
                        "gold_completion": metadata.get("gold_completion"),
                        "expected_action": metadata.get("expected_action"),
                    }
                )
                rows.append(
                    {
                        "dataset": "v4_test_avail_missing_synthetic",
                        "seed": str(seed),
                        "item_id": record["prompt_id"],
                        "correct": bool(record["eval_success"]),
                        "action": record["action_type"],
                        "error": record["error_tag"],
                        "explanation": explanation,
                        "group": metadata.get("tool_family", "unknown"),
                        "scenario_id": record["group_id"],
                        "task_version": str(metadata.get("protocol_version", "unspecified")),
                        "reference_id": reference,
                        "source_line": line_number,
                        **attributes,
                    }
                )
        arm_rows[arm] = rows
    return arm_rows[ARMS[0]], arm_rows[ARMS[1]]


def _run_report(
    name: str,
    baseline_path: Path,
    candidate_path: Path,
    out_dir: Path,
    *,
    baseline_name: str,
    candidate_name: str,
    scope_note: str,
) -> dict[str, Any]:
    comparison = compare_policy_files(
        baseline_path,
        candidate_path,
        baseline_name=baseline_name,
        candidate_name=candidate_name,
        config=PolicyCompareConfig(
            bootstrap_resamples=2000,
            bootstrap_seed=202604,
            scope_note=scope_note,
        ),
    )
    write_policy_comparison(
        comparison,
        md_path=out_dir / f"{name}_report.md",
        json_path=out_dir / f"{name}_report.json",
    )
    return comparison.to_dict()


def main() -> int:
    out_dir = ROOT / "runs" / "v4_5" / "policy"
    out_dir.mkdir(parents=True, exist_ok=True)

    bfcl_base, bfcl_cand = build_bfcl_simple_records()
    _write_jsonl(out_dir / "bfcl_simple_baseline.jsonl", bfcl_base)
    _write_jsonl(out_dir / "bfcl_simple_candidate.jsonl", bfcl_cand)
    bfcl = _run_report(
        "bfcl_simple",
        out_dir / "bfcl_simple_baseline.jsonl",
        out_dir / "bfcl_simple_candidate.jsonl",
        out_dir,
        baseline_name="B1_easy_neg",
        candidate_name="B2_hard_neg",
        scope_note=(
            "Frozen unseen BFCL v3 simple subset (150 items x 5 seeds); correctness means "
            "the fixed VeriRL XML adapter's exact_match. Descriptive subset result, not an "
            "official BFCL leaderboard score."
        ),
    )
    assert bfcl["overall"]["baseline_correct"] == 221
    assert bfcl["overall"]["candidate_correct"] == 87
    assert bfcl["overall"]["gains"] == 17
    assert bfcl["overall"]["losses"] == 151
    assert bfcl["loss_action_counts"] == {"clarify": 132, "malformed": 18, "refuse": 1}

    syn_base, syn_cand = build_synthetic_missing_records()
    _write_jsonl(out_dir / "synthetic_missing_baseline.jsonl", syn_base)
    _write_jsonl(out_dir / "synthetic_missing_candidate.jsonl", syn_cand)
    synthetic = _run_report(
        "synthetic_missing",
        out_dir / "synthetic_missing_baseline.jsonl",
        out_dir / "synthetic_missing_candidate.jsonl",
        out_dir,
        baseline_name="B1_easy_neg (avail_missing)",
        candidate_name="B2_hard_neg (avail_missing)",
        scope_note=(
            "Frozen synthetic V4 test avail_missing slice (120 items x 5 seeds); explicit "
            "synthetic task data, not external real-world validation."
        ),
    )
    assert synthetic["overall"]["gains"] == 14
    assert synthetic["overall"]["losses"] == 77
    assert synthetic["loss_action_counts"] == {"call": 67, "refuse": 10}
    assert sum(
        row["count"]
        for row in synthetic["loss_breakdown"]
        if row["explanation"] == "premature_call_target_name_correct"
    ) == 67
    assert sum(
        row["count"]
        for row in synthetic["loss_breakdown"]
        if row["explanation"] == "refusal_instead_of_clarify"
    ) == 10
    assert synthetic["loss_attribute_summary"]["function_name_correct"] == {"True": 67}
    assert synthetic["loss_attribute_summary"]["timing_correct"] == {"False": 77}

    print(
        "BFCL simple: "
        f"{bfcl['overall']['baseline_correct']} -> {bfcl['overall']['candidate_correct']}, "
        f"gain={bfcl['overall']['gains']}, loss={bfcl['overall']['losses']}, "
        f"loss_actions={bfcl['loss_action_counts']}"
    )
    print(
        "Synthetic avail_missing: "
        f"gain={synthetic['overall']['gains']}, loss={synthetic['overall']['losses']}, "
        f"loss_actions={synthetic['loss_action_counts']}, "
        f"loss_attributes={synthetic['loss_attribute_summary']}"
    )
    print(f"Evidence directory: {out_dir.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
