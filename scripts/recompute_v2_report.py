"""Pure-CPU independent recomputation verifier for VeriRL v2.0 formal results.

Imports ZERO PyTorch / Transformers / PEFT modules. Rebuilds every primary table,
auxiliary table, position-swap stress table, per-prompt win/tie/loss, 2x2 interaction
contrast, and 5,000-replicate scenario-group paired bootstrap 95% CI strictly from
the frozen task JSONLs and saved per-prompt prediction JSONLs, then asserts exact
numerical alignment (<= 1e-9) against the GPU runner's saved summary JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from verirl.compare import (
    compute_v2_multiseed_paired_analysis,
    validate_predictions_against_tasks,
)
from verirl.data.tool_use_v2 import compute_split_digest
from verirl.verifiers.base import TaskExample, load_task_examples
from verirl.verifiers.evaluation import PredictionRecord, load_predictions
from verirl.verifiers.tool_use import ToolUseHeldoutEvaluator


def _check_position_swap_cpu(
    orig_examples: Sequence[TaskExample],
    orig_preds: Sequence[PredictionRecord],
    swap_examples: Sequence[TaskExample],
    swap_preds: Sequence[PredictionRecord],
) -> dict[str, Any]:
    evaluator = ToolUseHeldoutEvaluator()
    orig_pred_map = {p.prompt_id: p.completion for p in orig_preds}
    swap_pred_map = {p.prompt_id: p.completion for p in swap_preds}
    orig_ex_map = {ex.prompt_id: ex for ex in orig_examples}

    n_pairs = 0
    orig_ok = 0
    swap_ok = 0
    both_ok = 0
    action_flips = 0
    outcome_flips = 0

    for sw_ex in swap_examples:
        src_id = str(sw_ex.metadata["position_swap_source_prompt_id"])
        orig_ex = orig_ex_map[src_id]
        ev_o = evaluator.evaluate(orig_ex, orig_pred_map[src_id])
        ev_s = evaluator.evaluate(sw_ex, swap_pred_map[sw_ex.prompt_id])
        n_pairs += 1
        if ev_o.success:
            orig_ok += 1
        if ev_s.success:
            swap_ok += 1
        if ev_o.success and ev_s.success:
            both_ok += 1
        if ev_o.predicted_action != ev_s.predicted_action:
            action_flips += 1
        if ev_o.success != ev_s.success or ev_o.predicted_action != ev_s.predicted_action:
            outcome_flips += 1

    return {
        "num_pairs": n_pairs,
        "orig_success_count": orig_ok,
        "orig_success_rate": round(orig_ok / max(1, n_pairs), 4),
        "swap_success_count": swap_ok,
        "swap_success_rate": round(swap_ok / max(1, n_pairs), 4),
        "both_success_count": both_ok,
        "both_success_rate": round(both_ok / max(1, n_pairs), 4),
        "action_flip_count": action_flips,
        "action_flip_rate": round(action_flips / max(1, n_pairs), 4),
        "outcome_or_action_flip_count": outcome_flips,
        "outcome_or_action_flip_rate": round(outcome_flips / max(1, n_pairs), 4),
    }


def _assert_close_recursive(
    a: Any,
    b: Any,
    *,
    path: str = "$",
    tol: float = 1e-9,
    mismatches: list[str],
) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        keys = set(a.keys()) | set(b.keys())
        for k in sorted(keys):
            if k not in a or k not in b:
                mismatches.append(f"{path}.{k}: missing key (a={k in a}, b={k in b})")
            else:
                _assert_close_recursive(
                    a[k], b[k], path=f"{path}.{k}", tol=tol, mismatches=mismatches
                )
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            mismatches.append(f"{path}: list length {len(a)} != {len(b)}")
            return
        for idx, (xa, xb) in enumerate(zip(a, b, strict=True)):
            _assert_close_recursive(xa, xb, path=f"{path}[{idx}]", tol=tol, mismatches=mismatches)
    elif isinstance(a, float) or isinstance(b, float):
        a_num = isinstance(a, (int, float)) and not isinstance(a, bool)
        b_num = isinstance(b, (int, float)) and not isinstance(b, bool)
        if not (a_num and b_num):
            mismatches.append(f"{path}: type mismatch ({a!r} vs {b!r})")
        elif not math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=tol):
            mismatches.append(f"{path}: float mismatch ({a!r} vs {b!r})")
    else:
        if a != b:
            mismatches.append(f"{path}: value mismatch ({a!r} vs {b!r})")


def recompute_formal_on_cpu(
    *,
    data_dir: Path,
    formal_dir: Path,
    seeds: Sequence[int] = (17, 29, 53),
    arms: Sequence[str] = ("SFT", "A", "B", "C", "D", "E", "F"),
    num_bootstrap: int = 5000,
    bootstrap_seed: int = 2026,
) -> dict[str, Any]:
    assert "torch" not in sys.modules, "Pure-CPU recomputation must not import torch!"

    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    split_specs = {
        "id_test": (
            load_task_examples(data_dir / "id_test.jsonl"),
            load_task_examples(data_dir / "id_test_pos_swap.jsonl"),
        ),
        "ood_test": (
            load_task_examples(data_dir / "ood_test.jsonl"),
            load_task_examples(data_dir / "ood_test_pos_swap.jsonl"),
        ),
    }

    recomputed_analyses: dict[str, Any] = {}
    recomputed_swap: dict[str, dict[str, Any]] = {}

    for split_name, (main_exs, swap_exs) in split_specs.items():
        expected_digest = str(manifest["split_digests"][split_name])
        actual_digest = compute_split_digest(main_exs)
        if actual_digest != expected_digest:
            raise ValueError(
                f"Frozen manifest digest mismatch for {split_name}: "
                f"{actual_digest} != {expected_digest}"
            )
        swap_expected_digest = str(manifest["position_swap_stress_digests"][split_name])
        swap_actual_digest = compute_split_digest(swap_exs)
        if swap_actual_digest != swap_expected_digest:
            raise ValueError(
                f"Frozen manifest digest mismatch for {split_name}_pos_swap: "
                f"{swap_actual_digest} != {swap_expected_digest}"
            )

        arm_seed_preds: dict[str, dict[int, list[PredictionRecord]]] = {}
        recorded_digests: dict[tuple[str, int], str | None] = {}
        recomputed_swap[split_name] = {}

        for arm in arms:
            arm_seed_preds[arm] = {}
            per_seed_swap: dict[str, Any] = {}
            for seed in seeds:
                arm_folder = "SFT" if arm == "SFT" else f"arm_{arm}"
                run_dir = formal_dir / f"seed{seed}" / arm_folder
                preds = load_predictions(run_dir / f"predictions_{split_name}.jsonl")
                swap_preds = load_predictions(run_dir / f"predictions_{split_name}_pos_swap.jsonl")
                rec_swap_dig = swap_preds[0].metadata.get("split_digest") if swap_preds else None
                validate_predictions_against_tasks(
                    swap_exs,
                    swap_preds,
                    expected_split_digest=swap_expected_digest,
                    recorded_split_digest=str(rec_swap_dig) if rec_swap_dig is not None else None,
                    require_content_fingerprint=True,
                    label=f"{split_name}_pos_swap/{arm}/seed{seed}",
                )
                arm_seed_preds[arm][seed] = preds
                rec_dig = preds[0].metadata.get("split_digest") if preds else None
                recorded_digests[(arm, seed)] = str(rec_dig) if rec_dig is not None else None
                per_seed_swap[str(seed)] = _check_position_swap_cpu(
                    main_exs, preds, swap_exs, swap_preds
                )

            recomputed_swap[split_name][arm] = {
                "mean_orig_success_rate": round(
                    sum(v["orig_success_rate"] for v in per_seed_swap.values()) / len(seeds), 4
                ),
                "mean_swap_success_rate": round(
                    sum(v["swap_success_rate"] for v in per_seed_swap.values()) / len(seeds), 4
                ),
                "mean_action_flip_rate": round(
                    sum(v["action_flip_rate"] for v in per_seed_swap.values()) / len(seeds), 4
                ),
                "mean_outcome_or_action_flip_rate": round(
                    sum(v["outcome_or_action_flip_rate"] for v in per_seed_swap.values())
                    / len(seeds),
                    4,
                ),
                "per_seed": per_seed_swap,
            }

        recomputed_analyses[split_name] = compute_v2_multiseed_paired_analysis(
            main_exs,
            arm_seed_preds,
            seeds=list(seeds),
            arm_order=list(arms),
            expected_split_digest=expected_digest,
            recorded_digests=recorded_digests,
            num_bootstrap=num_bootstrap,
            bootstrap_seed=bootstrap_seed,
            split_name=split_name,
        )

    out_payload = {
        "pure_cpu_verified": True,
        "torch_imported": "torch" in sys.modules,
        "dataset_digest": manifest["dataset_digest"],
        "seeds": list(seeds),
        "arms": list(arms),
        "analyses": recomputed_analyses,
        "position_swap_summary": recomputed_swap,
    }

    # Verify exact match against GPU-runner saved formal_summary.json (must exist!)
    gpu_summary_path = formal_dir / "formal_summary.json"
    mismatches: list[str] = []
    if not gpu_summary_path.exists():
        mismatches.append(f"Missing GPU summary file: {gpu_summary_path}")
    else:
        gpu_summary = json.loads(gpu_summary_path.read_text(encoding="utf-8"))
        _assert_close_recursive(
            recomputed_analyses,
            gpu_summary["analyses"],
            path="$.analyses",
            mismatches=mismatches,
        )
        _assert_close_recursive(
            recomputed_swap,
            gpu_summary["position_swap_summary"],
            path="$.position_swap_summary",
            mismatches=mismatches,
        )
    out_payload["matches_gpu_summary"] = len(mismatches) == 0
    out_payload["mismatches"] = mismatches
    return out_payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pure-CPU independent v2.0 report recomputer.")
    parser.add_argument("--data-dir", default="runs/v2/data_frozen")
    parser.add_argument("--formal-dir", default="runs/v2/formal")
    parser.add_argument("--out-json", default="runs/v2/formal/cpu_recomputed_summary.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 53])
    parser.add_argument("--arms", nargs="+", default=["SFT", "A", "B", "C", "D", "E", "F"])
    args = parser.parse_args(argv)

    result = recompute_formal_on_cpu(
        data_dir=Path(args.data_dir),
        formal_dir=Path(args.formal_dir),
        seeds=args.seeds,
        arms=args.arms,
    )
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        f"[CPU RECOMPUTE] pure_cpu={result['pure_cpu_verified']} | "
        f"torch_imported={result['torch_imported']} | "
        f"matches_gpu_summary={result['matches_gpu_summary']} | "
        f"mismatches={len(result['mismatches'])} -> {out_path}"
    )
    if not result["matches_gpu_summary"]:
        for m in result["mismatches"][:20]:
            print(f"  MISMATCH: {m}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
