"""Unit tests for pure-CPU independent V3 audit & hierarchical family-clustered bootstrap."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any


def _load_audit_module():
    path = Path(__file__).resolve().parent.parent / "scripts" / "audit_v3_independent.py"
    spec = importlib.util.spec_from_file_location("audit_v3_independent", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )


def _make_synthetic_audit_fixture(tmp_path: Path) -> tuple[Path, Path, list[dict], list[dict]]:
    from verirl.data.tool_use_v3 import generate_v3_pilot
    from verirl.verifiers.base import to_rollout_record
    from verirl.verifiers.tool_use_v3 import (
        ToolUseV3HeldoutEvaluator,
        ToolUseV3Verifier,
        compute_v3_metrics,
    )

    pilot = generate_v3_pilot(seed=301, num_scenarios=12, tokenizer=None)
    dev_objs = pilot["pilot_dev"]
    ref_objs = pilot["pilot_refusal"]
    data_dir = tmp_path / "data"
    dev_dicts = [t.to_dict() for t in dev_objs]
    ref_dicts = [t.to_dict() for t in ref_objs]
    _write_jsonl(data_dir / "dev.jsonl", dev_dicts)
    _write_jsonl(data_dir / "dev_refusal.jsonl", ref_dicts)

    ev = ToolUseV3HeldoutEvaluator()
    ver = ToolUseV3Verifier(recipe="R1", strict_verifier=True)
    dev_recs = [
        to_rollout_record(
            t,
            t.metadata["gold_completion"],
            ver.score(t, t.metadata["gold_completion"]),
            step=0,
            completion_id=f"{t.prompt_id}_c0",
            completion_tokens=10,
            eval_result=ev.evaluate(t, t.metadata["gold_completion"]),
        )
        for t in dev_objs
    ]
    ref_recs = [
        to_rollout_record(
            t,
            t.metadata["gold_completion"],
            ver.score(t, t.metadata["gold_completion"]),
            step=0,
            completion_id=f"{t.prompt_id}_c0",
            completion_tokens=10,
            eval_result=ev.evaluate(t, t.metadata["gold_completion"]),
        )
        for t in ref_objs
    ]
    metrics = compute_v3_metrics(
        dev_objs, dev_recs, refusal_tasks=ref_objs, refusal_records=ref_recs
    )

    run_dir = tmp_path / "runs" / "run_a"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "eval_dev_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _write_jsonl(
        run_dir / "eval_dev_preds.jsonl",
        [
            {"prompt_id": t["prompt_id"], "completion": t["metadata"]["gold_completion"]}
            for t in dev_dicts
        ],
    )
    _write_jsonl(
        run_dir / "eval_dev_rollouts.jsonl",
        [r.to_dict() for r in dev_recs],
    )
    _write_jsonl(
        run_dir / "eval_dev_refusal_preds.jsonl",
        [
            {"prompt_id": t["prompt_id"], "completion": t["metadata"]["gold_completion"]}
            for t in ref_dicts
        ],
    )
    _write_jsonl(
        run_dir / "eval_dev_refusal_rollouts.jsonl",
        [r.to_dict() for r in ref_recs],
    )
    return data_dir, tmp_path / "runs", dev_dicts, ref_dicts


def test_independent_v3_oracle_and_hierarchical_bootstrap() -> None:
    mod = _load_audit_module()
    from verirl.data.tool_use_v3 import generate_v3_pilot

    pilot = generate_v3_pilot(seed=301, num_scenarios=12, tokenizer=None)
    dev_tasks = [t.to_dict() for t in pilot["pilot_dev"]]
    ref_tasks = [t.to_dict() for t in pilot["pilot_refusal"]]

    # 1. Gold predictions pass 100%
    gold_preds = [
        {"prompt_id": t["prompt_id"], "completion": t["metadata"]["gold_completion"]}
        for t in dev_tasks
    ]
    ref_preds = [
        {"prompt_id": t["prompt_id"], "completion": t["metadata"]["gold_completion"]}
        for t in ref_tasks
    ]
    m = mod.recompute_run_metrics(dev_tasks, gold_preds, ref_tasks, ref_preds)
    assert m["paired_strict_pass_family_weighted"] == 1.0
    assert m["refusal_strict_rate"] == 1.0

    # 2. Adversarial blanket dump & declarative assertion rejected independently
    miss_t = next(t for t in dev_tasks if t["expected_action"] == "clarify")
    all_req = [a for tool in miss_t["tools"] for a in tool["function"]["parameters"]["required"]]
    ok_b, cat_b, _ = mod.independent_eval_one(
        miss_t, "<clarify>\nCould you provide " + ", ".join(all_req) + "?\n</clarify>"
    )
    assert ok_b is False and cat_b == "wrong_clarify_param"

    ok_d, _, _ = mod.independent_eval_one(
        miss_t, f"<clarify>\nI already know {miss_t['missing_args'][0]}.\n</clarify>"
    )
    assert ok_d is False

    # 3. Hierarchical family-clustered paired bootstrap sanity
    scn_fams = m["scenario_families"]
    a_scores = [{g: 0.5 for g in scn_fams} for _ in range(3)]
    b_scores = [{g: 1.0 for g in scn_fams} for _ in range(3)]
    boot = mod.hierarchical_family_paired_bootstrap(a_scores, b_scores, scn_fams, num_boot=200)
    assert abs(boot["point_diff_b_minus_a"] - 0.5) < 1e-12
    assert boot["hierarchical_95ci"] == [0.5, 0.5]


def test_audit_cli_fails_on_empty_dir_and_missing_expected_run(tmp_path: Path) -> None:
    mod = _load_audit_module()
    data_dir, runs_dir, _, _ = _make_synthetic_audit_fixture(tmp_path)

    empty_dir = tmp_path / "empty_runs"
    empty_dir.mkdir()
    rc_empty, rep_empty = mod.run_audit(data_dir=data_dir, runs_dir=empty_dir, split="dev")
    assert rc_empty != 0
    assert rep_empty["exact_agreement"] is False
    assert any(e["issue"] == "no_runs_found" for e in rep_empty["integrity_errors"])

    rc_miss, rep_miss = mod.run_audit(
        data_dir=data_dir,
        runs_dir=runs_dir,
        split="dev",
        expected_runs=["run_a", "run_missing"],
    )
    assert rc_miss != 0
    assert any(
        e["issue"] == "missing_expected_run" and "run_missing" in e["run"]
        for e in rep_miss["integrity_errors"]
    )


def test_audit_fails_on_missing_preds_duplicate_ids_and_incomplete_coverage(tmp_path: Path) -> None:
    mod = _load_audit_module()
    data_dir, runs_dir, dev_dicts, _ = _make_synthetic_audit_fixture(tmp_path)
    run_a = runs_dir / "run_a"

    # 1. Duplicate ID in preds
    orig_preds = [
        json.loads(line)
        for line in (run_a / "eval_dev_preds.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    _write_jsonl(run_a / "eval_dev_preds.jsonl", orig_preds + [orig_preds[0]])
    rc_dup, rep_dup = mod.run_audit(data_dir=data_dir, runs_dir=runs_dir, split="dev")
    assert rc_dup != 0
    assert any(e["issue"] == "duplicate_prompt_ids" for e in rep_dup["integrity_errors"])

    # 2. Incomplete ID coverage
    _write_jsonl(run_a / "eval_dev_preds.jsonl", orig_preds[:-1])
    rc_inc, rep_inc = mod.run_audit(data_dir=data_dir, runs_dir=runs_dir, split="dev")
    assert rc_inc != 0
    assert any(e["issue"] == "id_coverage_mismatch" for e in rep_inc["integrity_errors"])

    # 3. Missing prediction file must NOT be skipped silently
    (run_a / "eval_dev_preds.jsonl").unlink()
    rc_mp, rep_mp = mod.run_audit(data_dir=data_dir, runs_dir=runs_dir, split="dev")
    assert rc_mp != 0
    assert any(e["issue"] == "missing_prediction_file" for e in rep_mp["integrity_errors"])
    assert len(dev_dicts) > 0


def test_audit_catches_refusal_mismatch_summary_mismatch_and_canceling_item_errors(
    tmp_path: Path,
) -> None:
    mod = _load_audit_module()
    data_dir, runs_dir, _, _ = _make_synthetic_audit_fixture(tmp_path)
    run_a = runs_dir / "run_a"

    # 1. Refusal prediction mismatch against recorded 1.0 refusal_strict_rate
    ref_preds = [
        json.loads(line)
        for line in (run_a / "eval_dev_refusal_preds.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    bad_ref = list(ref_preds)
    bad_ref[0] = {
        "prompt_id": ref_preds[0]["prompt_id"],
        "completion": '<tool_call>\n{"name": "fake", "arguments": {}}\n</tool_call>',
    }
    _write_jsonl(run_a / "eval_dev_refusal_preds.jsonl", bad_ref)
    rc_ref, rep_ref = mod.run_audit(data_dir=data_dir, runs_dir=runs_dir, split="dev")
    assert rc_ref != 0
    assert any(m["metric"] == "refusal_strict_rate" for m in rep_ref["mismatches"])
    _write_jsonl(run_a / "eval_dev_refusal_preds.jsonl", ref_preds)

    # 2. Canceling per-item errors: two rollouts swap eval_success so aggregate totals stay equal
    rollouts = [
        json.loads(line)
        for line in (run_a / "eval_dev_rollouts.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    preds = [
        json.loads(line)
        for line in (run_a / "eval_dev_preds.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    # Make item 0 fail in preds, but mark item 0 True & item 4 False (canceling totals)
    preds[0]["completion"] = "malformed garbage"
    rollouts[0]["completion"] = "malformed garbage"
    rollouts[0]["eval_success"] = True
    rollouts[4]["eval_success"] = False
    # Recompute metrics matching the fake swapped rollouts (same aggregate count!)
    met = json.loads((run_a / "eval_dev_metrics.json").read_text(encoding="utf-8"))
    met["overall_strict_success_rate"] = (len(rollouts) - 1) / len(rollouts)
    _write_jsonl(run_a / "eval_dev_preds.jsonl", preds)
    _write_jsonl(run_a / "eval_dev_rollouts.jsonl", rollouts)
    (run_a / "eval_dev_metrics.json").write_text(json.dumps(met, indent=2), encoding="utf-8")

    rc_cancel, rep_cancel = mod.run_audit(data_dir=data_dir, runs_dir=runs_dir, split="dev")
    assert rc_cancel != 0
    assert len(rep_cancel["item_discrepancies"]) >= 2


def test_audit_splits_locked_v3_1_and_strict_xml_with_itemized_discrepancies(
    tmp_path: Path,
) -> None:
    mod = _load_audit_module()
    data_dir, runs_dir, dev_dicts, _ = _make_synthetic_audit_fixture(tmp_path)
    run_a = runs_dir / "run_a"

    # Replace one clarify item with untagged plain text (passes locked v3.1, fails strict XML)
    preds = [
        json.loads(line)
        for line in (run_a / "eval_dev_preds.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    rollouts = [
        json.loads(line)
        for line in (run_a / "eval_dev_rollouts.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    idx = next(i for i, t in enumerate(dev_dicts) if t["expected_action"] == "clarify")
    gold_body = (
        dev_dicts[idx]["metadata"]["gold_completion"]
        .replace("<clarify>", "")
        .replace("</clarify>", "")
        .strip()
    )
    preds[idx]["completion"] = gold_body
    rollouts[idx]["completion"] = gold_body
    _write_jsonl(run_a / "eval_dev_preds.jsonl", preds)
    _write_jsonl(run_a / "eval_dev_rollouts.jsonl", rollouts)

    rc, rep = mod.run_audit(data_dir=data_dir, runs_dir=runs_dir, split="dev")
    assert rc != 0  # strict_xml disagrees with locked v3.1
    assert rep["locked_v3_1_exact_agreement"] is True
    assert rep["strict_xml_exact_agreement"] is False
    assert len(rep["item_discrepancies"]) == 1
    disc = rep["item_discrepancies"][0]
    assert disc["prompt_id"] == dev_dicts[idx]["prompt_id"]
    assert disc["locked_v3_1_ok"] is True
    assert disc["strict_xml_ok"] is False

