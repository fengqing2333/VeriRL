"""Independent pure-CPU statistical & evaluator audit for VeriRL v2.0 and v2.1 experiments.

Strict Independence Guarantees:
  - Imports ZERO PyTorch / Transformers / PEFT modules.
  - Imports ZERO aggregation, paired-delta, interaction, or bootstrap functions from
    ``verirl.compare`` (avoiding shared statistical implementation bugs).
  - Re-implements metric denominators, scenario-group aggregation, paired W/T/L,
    2x2 interaction, scenario-level bootstrap, within- vs between-seed variance
    decomposition, and two-stage hierarchical bootstrap directly using Python stdlib.
  - Shared dependency explicitly disclosed: uses ``ToolUseHeldoutEvaluator`` to score
    raw text predictions, AND validates ``ToolUseHeldoutEvaluator`` against a
    standalone 12-case handwritten oracle test suite covering key boundary failures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from verirl.verifiers.base import TaskExample
from verirl.verifiers.tool_use import ToolUseHeldoutEvaluator


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            rows.append(json.loads(s))
    return rows


def _load_tasks_standalone(path: Path) -> list[TaskExample]:
    out: list[TaskExample] = []
    for row in _load_jsonl(path):
        out.append(
            TaskExample(
                prompt_id=str(row["prompt_id"]),
                group_id=str(row["group_id"]),
                prompt=str(row["prompt"]),
                expected_action=str(row["expected_action"]),
                tools=list(row.get("tools", [])),
                expected_call=row.get("expected_call"),
                missing_args=list(row.get("missing_args", [])),
                distractors=list(row.get("distractors", [])),
                metadata=dict(row.get("metadata", {})),
            )
        )
    return out


def _prompt_fingerprint_standalone(ex: TaskExample) -> str:
    payload = json.dumps(
        {
            "prompt_id": ex.prompt_id,
            "group_id": ex.group_id,
            "prompt": ex.prompt,
            "expected_action": ex.expected_action,
            "tools": ex.tools,
            "expected_call": ex.expected_call,
            "missing_args": ex.missing_args,
            "distractors": ex.distractors,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def run_handwritten_evaluator_oracle_suite() -> dict[str, Any]:
    """Independent 12-case handwritten oracle checking critical ToolUseHeldoutEvaluator edges."""
    ev = ToolUseHeldoutEvaluator()
    weather_tool = {
        "name": "get_weather",
        "description": "Get weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"},
            },
            "required": ["city", "days"],
        },
    }
    call_ex = TaskExample(
        prompt_id="oracle_call",
        group_id="og1",
        prompt="Check 3-day weather in Osaka. (old ticket: TOKYO-99)",
        expected_action="call",
        tools=[weather_tool],
        expected_call={"name": "get_weather", "arguments": {"city": "Osaka", "days": 3}},
        distractors=["TOKYO-99"],
    )
    clarify_ex = TaskExample(
        prompt_id="oracle_clarify",
        group_id="og1",
        prompt="Check weather in Osaka.",
        expected_action="clarify",
        tools=[weather_tool],
        missing_args=["days"],
    )
    refuse_ex = TaskExample(
        prompt_id="oracle_refuse",
        group_id="og1",
        prompt="Book a flight to Mars.",
        expected_action="refuse",
        tools=[weather_tool],
    )

    cases: list[tuple[str, TaskExample, str, bool, str]] = [
        (
            "exact_valid_call",
            call_ex,
            '<tool_call>{"name": "get_weather", '
            '"arguments": {"city": "Osaka", "days": 3}}</tool_call>',
            True,
            "none",
        ),
        (
            "wrong_arg_type_str_for_int",
            call_ex,
            '<tool_call>{"name": "get_weather", '
            '"arguments": {"city": "Osaka", "days": "3"}}</tool_call>',
            False,
            "wrong_arg_type",
        ),
        (
            "wrong_arg_type_bool_for_int",
            call_ex,
            '<tool_call>{"name": "get_weather", '
            '"arguments": {"city": "Osaka", "days": true}}</tool_call>',
            False,
            "wrong_arg_type",
        ),
        (
            "copied_distractor_arg",
            call_ex,
            '<tool_call>{"name": "get_weather", '
            '"arguments": {"city": "TOKYO-99", "days": 3}}</tool_call>',
            False,
            "copied_distractor",
        ),
        (
            "over_clarification_on_call",
            call_ex,
            "<clarify>Please provide the city and days.</clarify>",
            False,
            "over_clarification",
        ),
        (
            "false_refusal_on_call",
            call_ex,
            "<refuse>Sorry, no tool can handle weather requests.</refuse>",
            False,
            "false_refusal",
        ),
        (
            "valid_focused_clarify",
            clarify_ex,
            "<clarify>Could you specify how many days (days) you need?</clarify>",
            True,
            "none",
        ),
        (
            "unfocused_vague_clarify",
            clarify_ex,
            "<clarify>Could you provide more details?</clarify>",
            False,
            "unfocused_clarification",
        ),
        (
            "false_call_on_clarify",
            clarify_ex,
            '<tool_call>{"name": "get_weather", '
            '"arguments": {"city": "Osaka", "days": 1}}</tool_call>',
            False,
            "false_call",
        ),
        (
            "valid_refuse",
            refuse_ex,
            "<refuse>I do not have a flight booking tool available.</refuse>",
            True,
            "none",
        ),
        (
            "clarify_on_refuse_split_from_over_clarify",
            refuse_ex,
            "<clarify>What date would you like to fly?</clarify>",
            False,
            "clarify_on_refuse",
        ),
        (
            "multi_action_mixed_tags",
            call_ex,
            '<tool_call>{"name": "get_weather", '
            '"arguments": {"city": "Osaka", "days": 3}}</tool_call>'
            "<clarify>Please confirm days.</clarify>",
            False,
            "malformed_output",
        ),
    ]

    passed = 0
    failures: list[dict[str, Any]] = []
    for name, ex, text, exp_ok, exp_cat in cases:
        res = ev.evaluate(ex, text)
        ok = (res.success is exp_ok) and (res.failure_category == exp_cat)
        if ok:
            passed += 1
        else:
            failures.append(
                {
                    "case": name,
                    "expected": {"success": exp_ok, "failure_category": exp_cat},
                    "actual": {
                        "success": res.success,
                        "failure_category": res.failure_category,
                        "predicted_action": res.predicted_action,
                    },
                }
            )
    return {
        "total_cases": len(cases),
        "passed_cases": passed,
        "all_passed": passed == len(cases),
        "failures": failures,
    }


def _evaluate_predictions_independent(
    tasks: Sequence[TaskExample],
    pred_rows: Sequence[Mapping[str, Any]],
    evaluator: ToolUseHeldoutEvaluator,
) -> dict[str, Any]:
    task_map = {ex.prompt_id: ex for ex in tasks}
    pred_map: dict[str, str] = {}
    for row in pred_rows:
        pid = str(row["prompt_id"])
        if pid in pred_map:
            raise ValueError(f"Duplicate prediction for prompt_id={pid!r}")
        if pid not in task_map:
            raise ValueError(f"Unexpected prediction prompt_id={pid!r}")
        meta = row.get("metadata", {}) or {}
        if "prompt_fingerprint" in meta:
            exp_fp = _prompt_fingerprint_standalone(task_map[pid])
            if str(meta["prompt_fingerprint"]) != exp_fp:
                raise ValueError(f"Prompt fingerprint mismatch on {pid!r}")
        pred_map[pid] = str(row["completion"])
    if len(pred_map) != len(task_map):
        raise ValueError(f"Missing predictions: {len(pred_map)} != {len(task_map)}")

    group_ids = sorted({ex.group_id for ex in tasks})
    by_group: dict[str, dict[str, list[float]]] = {
        g: {
            "strict_num": [0.0],
            "strict_den": [0.0],
            "call_num": [0.0],
            "call_den": [0.0],
            "fc_num": [0.0],
            "fc_den": [0.0],
            "oc_num": [0.0],
            "oc_den": [0.0],
            "cor_num": [0.0],
            "cor_den": [0.0],
        }
        for g in group_ids
    }
    group_ok = {g: True for g in group_ids}
    per_prompt: dict[str, dict[str, Any]] = {}

    for ex in tasks:
        res = evaluator.evaluate(ex, pred_map[ex.prompt_id])
        g = by_group[ex.group_id]
        g["strict_den"][0] += 1.0
        if res.success:
            g["strict_num"][0] += 1.0
        else:
            group_ok[ex.group_id] = False

        if ex.expected_action == "call":
            g["call_den"][0] += 1.0
            g["oc_den"][0] += 1.0
            if res.success:
                g["call_num"][0] += 1.0
            elif res.failure_category == "over_clarification":
                g["oc_num"][0] += 1.0
        else:
            g["fc_den"][0] += 1.0
            if res.failure_category == "false_call":
                g["fc_num"][0] += 1.0
            if ex.expected_action == "refuse":
                g["cor_den"][0] += 1.0
                if res.failure_category == "clarify_on_refuse":
                    g["cor_num"][0] += 1.0

        per_prompt[ex.prompt_id] = {
            "expected_action": ex.expected_action,
            "success": bool(res.success),
            "false_call": bool(res.failure_category == "false_call"),
            "over_clarification": bool(res.failure_category == "over_clarification"),
            "clarify_on_refuse": bool(res.failure_category == "clarify_on_refuse"),
        }

    def _sum_rate(num_k: str, den_k: str) -> tuple[int, int, float]:
        n = int(round(sum(by_group[g][num_k][0] for g in group_ids)))
        d = int(round(sum(by_group[g][den_k][0] for g in group_ids)))
        return n, d, (n / d if d > 0 else 0.0)

    s_n, s_d, s_r = _sum_rate("strict_num", "strict_den")
    c_n, c_d, c_r = _sum_rate("call_num", "call_den")
    fc_n, fc_d, fc_r = _sum_rate("fc_num", "fc_den")
    oc_n, oc_d, oc_r = _sum_rate("oc_num", "oc_den")
    cor_n, cor_d, cor_r = _sum_rate("cor_num", "cor_den")
    g_n = sum(1 for ok in group_ok.values() if ok)
    g_d = len(group_ids)

    # Per-group arrays in sorted group_id order for scenario-level bootstrap
    group_arrays = {
        "strict_success_rate": (
            [by_group[g]["strict_num"][0] for g in group_ids],
            [by_group[g]["strict_den"][0] for g in group_ids],
        ),
        "correct_call_rate": (
            [by_group[g]["call_num"][0] for g in group_ids],
            [by_group[g]["call_den"][0] for g in group_ids],
        ),
        "false_call_rate": (
            [by_group[g]["fc_num"][0] for g in group_ids],
            [by_group[g]["fc_den"][0] for g in group_ids],
        ),
        "over_clarification_rate": (
            [by_group[g]["oc_num"][0] for g in group_ids],
            [by_group[g]["oc_den"][0] for g in group_ids],
        ),
        "group_success_rate": (
            [1.0 if group_ok[g] else 0.0 for g in group_ids],
            [1.0 for _ in group_ids],
        ),
    }
    return {
        "group_ids": group_ids,
        "group_arrays": group_arrays,
        "per_prompt": per_prompt,
        "scalars": {
            "strict_success_rate": {"count": s_n, "denominator": s_d, "rate": s_r},
            "correct_call_rate": {"count": c_n, "denominator": c_d, "rate": c_r},
            "false_call_rate": {"count": fc_n, "denominator": fc_d, "rate": fc_r},
            "over_clarification_rate": {"count": oc_n, "denominator": oc_d, "rate": oc_r},
            "clarify_on_refuse_rate": {"count": cor_n, "denominator": cor_d, "rate": cor_r},
            "group_success_rate": {
                "count": g_n,
                "denominator": g_d,
                "rate": g_n / g_d if g_d > 0 else 0.0,
            },
        },
    }


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile matching numpy's default method='linear'."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = (q / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _boot_ratio(nums: Sequence[float], dens: Sequence[float], idxs: Sequence[int]) -> float:
    ns = sum(nums[i] for i in idxs)
    ds = sum(dens[i] for i in idxs)
    return ns / ds if ds > 0.0 else 0.0


def audit_v2_formal_independently(
    *,
    data_dir: Path,
    formal_dir: Path,
    seeds: Sequence[int] = (17, 29, 53),
    arms: Sequence[str] = ("SFT", "A", "B", "C", "D", "E", "F"),
    num_bootstrap: int = 2000,
    bootstrap_seed: int = 7331,
) -> dict[str, Any]:
    """Independently recompute V2.0 formal stats & cross-check against formal_summary.json."""
    assert "torch" not in sys.modules, "Independent audit must run on pure CPU without torch!"
    assert "verirl.compare" not in sys.modules, (
        "Independent audit must NOT import verirl.compare!"
    )

    evaluator = ToolUseHeldoutEvaluator()
    rng = random.Random(bootstrap_seed)
    gpu_summary = json.loads((formal_dir / "formal_summary.json").read_text(encoding="utf-8"))

    splits_out: dict[str, Any] = {}
    max_scalar_diff = 0.0
    max_per_seed_diff = 0.0
    max_contrast_point_diff = 0.0
    max_interaction_point_diff = 0.0
    max_ci_mc_diff = 0.0
    wtl_mismatches: list[str] = []
    count_mismatches: list[str] = []

    for split_name in ("id_test", "ood_test"):
        tasks = _load_tasks_standalone(data_dir / f"{split_name}.jsonl")
        cache: dict[tuple[str, int], dict[str, Any]] = {}
        for arm in arms:
            folder = "SFT" if arm == "SFT" else f"arm_{arm}"
            for seed in seeds:
                p_path = formal_dir / f"seed{seed}" / folder / f"predictions_{split_name}.jsonl"
                cache[(arm, seed)] = _evaluate_predictions_independent(
                    tasks, _load_jsonl(p_path), evaluator
                )

        n_groups = len(cache[(arms[0], seeds[0])]["group_ids"])
        # Pre-draw scenario-only bootstrap indices AND hierarchical (seed + scenario) indices
        scen_draws = [
            [rng.randrange(n_groups) for _ in range(n_groups)] for _ in range(num_bootstrap)
        ]
        hier_seed_draws = [
            [seeds[rng.randrange(len(seeds))] for _ in range(len(seeds))]
            for _ in range(num_bootstrap)
        ]

        # Arm summary table with cross-seed mean, std, min, max, within-seed SE, between-seed SE
        arm_table: dict[str, Any] = {}
        gpu_arm_sum = gpu_summary["analyses"][split_name]["arm_summaries"]
        for arm in arms:
            arm_table[arm] = {}
            for m_key in (
                "strict_success_rate",
                "correct_call_rate",
                "false_call_rate",
                "over_clarification_rate",
                "clarify_on_refuse_rate",
                "group_success_rate",
            ):
                per_seed = {
                    str(s): cache[(arm, s)]["scalars"][m_key]["rate"] for s in seeds
                }
                vals = list(per_seed.values())
                mean_r = statistics.fmean(vals)
                std_r = statistics.stdev(vals) if len(vals) > 1 else 0.0
                between_se = std_r / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
                # Cross-check mean AND per-seed counts/rates against GPU summary
                ref_mean = float(gpu_arm_sum[arm][m_key]["mean_rate"])
                max_scalar_diff = max(max_scalar_diff, abs(mean_r - ref_mean))
                ref_per_seed = gpu_arm_sum[arm][m_key].get("per_seed", {})
                for s in seeds:
                    sc_ind = cache[(arm, s)]["scalars"][m_key]
                    sc_ref = ref_per_seed.get(str(s), {})
                    if not sc_ref:
                        count_mismatches.append(f"{split_name}/{arm}/{m_key}/seed{s}: missing")
                    else:
                        max_per_seed_diff = max(
                            max_per_seed_diff, abs(sc_ind["rate"] - float(sc_ref["rate"]))
                        )
                        if (
                            sc_ind["count"] != sc_ref["count"]
                            or sc_ind["denominator"] != sc_ref["denominator"]
                        ):
                            count_mismatches.append(
                                f"{split_name}/{arm}/{m_key}/seed{s}: "
                                f"ind=({sc_ind['count']}/{sc_ind['denominator']}) vs "
                                f"ref=({sc_ref['count']}/{sc_ref['denominator']})"
                            )

                within_se: float | None = None
                if m_key in cache[(arm, seeds[0])]["group_arrays"]:
                    seed_ses = []
                    for s in seeds:
                        nums, dens = cache[(arm, s)]["group_arrays"][m_key]
                        b_vals = [_boot_ratio(nums, dens, draw) for draw in scen_draws[:500]]
                        seed_ses.append(statistics.stdev(b_vals))
                    within_se = statistics.fmean(seed_ses)

                arm_table[arm][m_key] = {
                    "per_seed": {k: round(v, 6) for k, v in per_seed.items()},
                    "mean": round(mean_r, 6),
                    "std": round(std_r, 6),
                    "min": round(min(vals), 6),
                    "max": round(max(vals), 6),
                    "between_seed_se": round(between_se, 6),
                    "within_seed_scenario_se": (
                        round(within_se, 6) if within_se is not None else None
                    ),
                }

        # Paired contrasts + W/T/L + scenario-bootstrap CI + hierarchical-bootstrap CI
        gpu_contrasts = {
            (c["contrast_name"], c["metric"]): c
            for c in gpu_summary["analyses"][split_name]["pairwise_contrasts"]
        }
        contrasts_out: list[dict[str, Any]] = []
        pairs = (
            ("D - A", "D", "A"),
            ("D - SFT", "D", "SFT"),
            ("B - A", "B", "A"),
            ("C - A", "C", "A"),
            ("D - C", "D", "C"),
            ("D - B", "D", "B"),
            ("E - D", "E", "D"),
            ("F - E", "F", "E"),
            ("A - SFT", "A", "SFT"),
        )
        for label, ca, ba in pairs:
            for metric in ("correct_call_rate", "false_call_rate", "strict_success_rate"):
                per_seed_d = [
                    cache[(ca, s)]["scalars"][metric]["rate"]
                    - cache[(ba, s)]["scalars"][metric]["rate"]
                    for s in seeds
                ]
                pt = statistics.fmean(per_seed_d)
                sd_d = statistics.stdev(per_seed_d) if len(per_seed_d) > 1 else 0.0

                # Paired W/T/L
                w = tp = tf = lo = 0
                for s in seeds:
                    pc = cache[(ca, s)]["per_prompt"]
                    pb = cache[(ba, s)]["per_prompt"]
                    for pid in sorted(pc):
                        exp_a = pc[pid]["expected_action"]
                        if metric == "correct_call_rate" and exp_a != "call":
                            continue
                        if metric == "false_call_rate" and exp_a == "call":
                            continue
                        if metric == "false_call_rate":
                            cg = not pc[pid]["false_call"]
                            bg = not pb[pid]["false_call"]
                        else:
                            cg = pc[pid]["success"]
                            bg = pb[pid]["success"]
                        if cg and not bg:
                            w += 1
                        elif bg and not cg:
                            lo += 1
                        elif cg and bg:
                            tp += 1
                        else:
                            tf += 1

                # Cross-check point estimate & W/T/L against gpu_summary
                ref_c = gpu_contrasts.get((label, metric))
                if ref_c is not None:
                    max_contrast_point_diff = max(
                        max_contrast_point_diff, abs(pt - float(ref_c["point_estimate"]))
                    )
                    ref_wtl = (
                        ref_c["pooled_wins"],
                        ref_c["pooled_ties_pass"],
                        ref_c["pooled_ties_fail"],
                        ref_c["pooled_losses"],
                    )
                    if (w, tp, tf, lo) != ref_wtl:
                        wtl_mismatches.append(
                            f"{split_name} {label} {metric}: ind={(w, tp, tf, lo)} vs ref={ref_wtl}"
                        )

                # Scenario-only bootstrap (fixed seeds)
                scen_diffs = []
                hier_diffs = []
                for b in range(num_bootstrap):
                    idx_draw = scen_draws[b]
                    d_fixed = 0.0
                    for s in seeds:
                        cn, cd = cache[(ca, s)]["group_arrays"][metric]
                        bn, bd = cache[(ba, s)]["group_arrays"][metric]
                        d_fixed += _boot_ratio(cn, cd, idx_draw) - _boot_ratio(bn, bd, idx_draw)
                    scen_diffs.append(d_fixed / len(seeds))

                    s_draw = hier_seed_draws[b]
                    d_hier = 0.0
                    for s in s_draw:
                        cn, cd = cache[(ca, s)]["group_arrays"][metric]
                        bn, bd = cache[(ba, s)]["group_arrays"][metric]
                        d_hier += _boot_ratio(cn, cd, idx_draw) - _boot_ratio(bn, bd, idx_draw)
                    hier_diffs.append(d_hier / len(s_draw))

                scen_diffs.sort()
                hier_diffs.sort()
                ci_lo = _percentile(scen_diffs, 2.5)
                ci_hi = _percentile(scen_diffs, 97.5)
                if ref_c is not None:
                    max_ci_mc_diff = max(
                        max_ci_mc_diff,
                        abs(ci_lo - float(ref_c["ci_low"])),
                        abs(ci_hi - float(ref_c["ci_high"])),
                    )
                contrasts_out.append(
                    {
                        "contrast": label,
                        "metric": metric,
                        "point_estimate": round(pt, 6),
                        "between_seed_std": round(sd_d, 6),
                        "per_seed": {
                            str(s): round(v, 6) for s, v in zip(seeds, per_seed_d, strict=True)
                        },
                        "pooled_wtl": {"wins": w, "ties_pass": tp, "ties_fail": tf, "losses": lo},
                        "scenario_boot_ci95": [round(ci_lo, 6), round(ci_hi, 6)],
                        "hierarchical_boot_ci95": [
                            round(_percentile(hier_diffs, 2.5), 6),
                            round(_percentile(hier_diffs, 97.5), 6),
                        ],
                    }
                )

        # 2x2 Interaction (D - C) - (B - A)
        gpu_inters = {
            x["metric"]: x for x in gpu_summary["analyses"][split_name]["interactions"]
        }
        interactions_out: list[dict[str, Any]] = []
        for metric in ("correct_call_rate", "false_call_rate", "strict_success_rate"):
            per_seed_i = [
                (
                    cache[("D", s)]["scalars"][metric]["rate"]
                    - cache[("C", s)]["scalars"][metric]["rate"]
                )
                - (
                    cache[("B", s)]["scalars"][metric]["rate"]
                    - cache[("A", s)]["scalars"][metric]["rate"]
                )
                for s in seeds
            ]
            pt_i = statistics.fmean(per_seed_i)
            if metric in gpu_inters:
                max_interaction_point_diff = max(
                    max_interaction_point_diff,
                    abs(pt_i - float(gpu_inters[metric]["point_estimate"])),
                )
            scen_i = []
            hier_i = []
            for b in range(num_bootstrap):
                idx_draw = scen_draws[b]
                acc = 0.0
                for s in seeds:
                    vals = {}
                    for arm in ("D", "C", "B", "A"):
                        n_arr, d_arr = cache[(arm, s)]["group_arrays"][metric]
                        vals[arm] = _boot_ratio(n_arr, d_arr, idx_draw)
                    acc += (vals["D"] - vals["C"]) - (vals["B"] - vals["A"])
                scen_i.append(acc / len(seeds))

                s_draw = hier_seed_draws[b]
                acc_h = 0.0
                for s in s_draw:
                    vals = {}
                    for arm in ("D", "C", "B", "A"):
                        n_arr, d_arr = cache[(arm, s)]["group_arrays"][metric]
                        vals[arm] = _boot_ratio(n_arr, d_arr, idx_draw)
                    acc_h += (vals["D"] - vals["C"]) - (vals["B"] - vals["A"])
                hier_i.append(acc_h / len(s_draw))

            scen_i.sort()
            hier_i.sort()
            interactions_out.append(
                {
                    "interaction": "(D - C) - (B - A)",
                    "metric": metric,
                    "point_estimate": round(pt_i, 6),
                    "per_seed": {
                        str(s): round(v, 6) for s, v in zip(seeds, per_seed_i, strict=True)
                    },
                    "scenario_boot_ci95": [
                        round(_percentile(scen_i, 2.5), 6),
                        round(_percentile(scen_i, 97.5), 6),
                    ],
                    "hierarchical_boot_ci95": [
                        round(_percentile(hier_i, 2.5), 6),
                        round(_percentile(hier_i, 97.5), 6),
                    ],
                }
            )

        splits_out[split_name] = {
            "arm_table": arm_table,
            "contrasts": contrasts_out,
            "interactions": interactions_out,
        }

    return {
        "v2_formal_cross_check": {
            "max_scalar_mean_diff": max_scalar_diff,
            "max_per_seed_rate_diff": max_per_seed_diff,
            "max_contrast_point_diff": max_contrast_point_diff,
            "max_interaction_point_diff": max_interaction_point_diff,
            "max_scenario_ci_mc_diff": round(max_ci_mc_diff, 6),
            "count_mismatches": count_mismatches,
            "wtl_mismatches": wtl_mismatches,
            "exact_agreement": (
                max_scalar_diff <= 1e-12
                and max_per_seed_diff <= 1e-12
                and max_contrast_point_diff <= 1e-12
                and max_interaction_point_diff <= 1e-12
                and max_ci_mc_diff <= 0.03
                and len(count_mismatches) == 0
                and len(wtl_mismatches) == 0
            ),
        },
        "splits": splits_out,
    }


def audit_v2_1_causal_independently(
    *,
    data_dir: Path,
    causal_dir: Path,
    expected_total_runs: int = 33,
) -> dict[str, Any]:
    """Independently verify all 33 causal runs, D-A deltas, and ANOVA SS decompositions."""
    summary_path = causal_dir / "causal_summary.json"
    if not summary_path.exists():
        return {"available": False, "reason": f"Missing {summary_path}"}

    evaluator = ToolUseHeldoutEvaluator()
    tasks_by_split = {
        "id_test": _load_tasks_standalone(data_dir / "id_test.jsonl"),
        "ood_test": _load_tasks_standalone(data_dir / "ood_test.jsonl"),
    }
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    checked_ids: set[str] = set()
    ind_rows_by_id: dict[str, dict[str, float]] = {}
    max_diff = 0.0
    mismatches: list[str] = []

    def _check_run_dir(run_dir: Path, row: Mapping[str, Any]) -> None:
        nonlocal max_diff
        rid = str(row["run_id"])
        rec_vals: dict[str, float] = {}
        for split_name, prefix in (("ood_test", "ood"), ("id_test", "id")):
            p_path = run_dir / f"predictions_{split_name}.jsonl"
            ev = _evaluate_predictions_independent(
                tasks_by_split[split_name], _load_jsonl(p_path), evaluator
            )
            field_pairs = (
                (f"{prefix}_strict_success", "strict_success_rate"),
                (f"{prefix}_correct_call", "correct_call_rate"),
                (f"{prefix}_false_call", "false_call_rate"),
                (f"{prefix}_over_clarify", "over_clarification_rate"),
                (f"{prefix}_group_success", "group_success_rate"),
            )
            for field_k, metric_k in field_pairs:
                if field_k not in row:
                    mismatches.append(f"{rid}: missing required field {field_k}")
                    continue
                ind_val = round(ev["scalars"][metric_k]["rate"], 4)
                rec_vals[field_k] = ind_val
                diff = abs(ind_val - float(row[field_k]))
                max_diff = max(max_diff, diff)
                if diff > 1e-4:
                    mismatches.append(
                        f"{rid} {field_k}: ind={ind_val} vs summary={row[field_k]}"
                    )
        checked_ids.add(rid)
        ind_rows_by_id[rid] = rec_vals

    sft_baselines = summary.get("sft_baselines", {})
    if len(sft_baselines) != 3:
        mismatches.append(f"Expected 3 SFT baselines, found {len(sft_baselines)}")
    for s_seed, row in sft_baselines.items():
        _check_run_dir(causal_dir / "sft" / f"sft_seed{s_seed}", row)

    cross_rows = summary.get("exp4_cross_3x3x2_rows", [])
    if len(cross_rows) != 18:
        mismatches.append(f"Expected 18 exp4 cross rows, found {len(cross_rows)}")
    cross_lookup: dict[tuple[int, int, str], dict[str, float]] = {}
    for row in cross_rows:
        run_folder = row["run_id"].replace("v2_1_causal_", "", 1)
        _check_run_dir(causal_dir / "cross" / run_folder, row)
        key = (
            int(row["seeds"]["sft_seed"]),
            int(row["seeds"]["rollout_seed"]),
            str(row["arm"]),
        )
        cross_lookup[key] = ind_rows_by_id[row["run_id"]]

    for group_rows in summary.get("exp3a_input_order_effect", {}).values():
        for row in group_rows:
            if row["seeds"]["order_seed"] != 0:
                run_folder = row["run_id"].replace("v2_1_causal_", "", 1)
                _check_run_dir(causal_dir / "order" / run_folder, row)
    for group_rows in summary.get("exp3b_prompt_set_effect", {}).values():
        for row in group_rows:
            if row["seeds"]["prompt_set_seed"] != 42:
                run_folder = row["run_id"].replace("v2_1_causal_", "", 1)
                _check_run_dir(causal_dir / "prompt_set" / run_folder, row)

    if len(checked_ids) != expected_total_runs:
        mismatches.append(
            f"Expected {expected_total_runs} unique causal runs verified, got {len(checked_ids)}"
        )

    # Independently recompute exp4_d_minus_a_cells
    da_cells = summary.get("exp4_d_minus_a_cells", [])
    if len(da_cells) != 9:
        mismatches.append(f"Expected 9 exp4_d_minus_a_cells, found {len(da_cells)}")
    for cell in da_cells:
        s, r = int(cell["sft_seed"]), int(cell["rollout_seed"])
        if (s, r, "A") in cross_lookup and (s, r, "D") in cross_lookup:
            ra, rd = cross_lookup[(s, r, "A")], cross_lookup[(s, r, "D")]
            for ck, mk in (
                ("delta_ood_strict", "ood_strict_success"),
                ("delta_ood_call", "ood_correct_call"),
                ("delta_ood_fc", "ood_false_call"),
                ("delta_id_strict", "id_strict_success"),
            ):
                exp_d = round(rd[mk] - ra[mk], 4)
                if abs(exp_d - float(cell[ck])) > 1e-4:
                    mismatches.append(f"D-A cell ({s},{r}) {ck}: ind={exp_d} vs {cell[ck]}")

    # Independently recompute exp4_variance_decomposition SS values
    vdecomp = summary.get("exp4_variance_decomposition", {})
    for arm in ("A", "D"):
        for metric in ("ood_strict_success", "ood_correct_call", "ood_false_call"):
            vk = f"arm_{arm}__{metric}"
            if vk not in vdecomp:
                mismatches.append(f"Missing variance decomposition key {vk}")
                continue
            vals_mat = [
                [cross_lookup[(s, r, arm)][metric] for r in (101, 202, 303)]
                for s in (17, 29, 53)
                if all((s, r, arm) in cross_lookup for r in (101, 202, 303))
            ]
            if len(vals_mat) == 3:
                flat = [v for row_v in vals_mat for v in row_v]
                gm = sum(flat) / len(flat)
                ss_tot = sum((v - gm) ** 2 for v in flat)
                ss_sft = sum(3 * (sum(row_v) / 3 - gm) ** 2 for row_v in vals_mat)
                ss_roll = sum(
                    3 * (sum(vals_mat[i][j] for i in range(3)) / 3 - gm) ** 2 for j in range(3)
                )
                ss_int = max(0.0, ss_tot - ss_sft - ss_roll)
                for sk, sv in (
                    ("ss_total", ss_tot),
                    ("ss_sft", ss_sft),
                    ("ss_rollout", ss_roll),
                    ("ss_sft_x_rollout", ss_int),
                ):
                    if abs(round(sv, 6) - float(vdecomp[vk][sk])) > 1e-5:
                        mismatches.append(f"{vk}.{sk}: ind={sv:.6f} vs {vdecomp[vk][sk]}")

    return {
        "available": True,
        "runs_verified": len(checked_ids),
        "expected_runs": expected_total_runs,
        "max_rate_diff": max_diff,
        "mismatches": mismatches,
        "exact_agreement": len(mismatches) == 0,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Independent pure-CPU audit for V2.0 & V2.1.")
    parser.add_argument("--data-dir", default="runs/v2/data_frozen")
    parser.add_argument("--v2-formal-dir", default="runs/v2/formal")
    parser.add_argument("--v2-1-causal-dir", default="runs/v2_1/causal")
    parser.add_argument("--out-json", default="runs/v2_1/audit/independent_audit_report.json")
    parser.add_argument("--num-bootstrap", type=int, default=2000)
    args = parser.parse_args(argv)

    oracle = run_handwritten_evaluator_oracle_suite()
    v2_audit = audit_v2_formal_independently(
        data_dir=Path(args.data_dir),
        formal_dir=Path(args.v2_formal_dir),
        num_bootstrap=args.num_bootstrap,
    )
    v2_1_audit = audit_v2_1_causal_independently(
        data_dir=Path(args.data_dir),
        causal_dir=Path(args.v2_1_causal_dir),
    )

    report = {
        "pure_cpu": True,
        "torch_imported": "torch" in sys.modules,
        "verirl_compare_imported": "verirl.compare" in sys.modules,
        "independence_disclosure": {
            "independent_components": [
                "JSONL task & prediction loader",
                "SHA-256 prompt fingerprint verification",
                "Per-group & overall denominator accounting",
                "Paired W/T/L polarity & pooling",
                "2x2 interaction (D-C)-(B-A)",
                "Scenario-level bootstrap (stdlib random)",
                "Two-stage hierarchical bootstrap (seeds x scenarios)",
                "Within-seed vs between-seed SE decomposition",
                "12-case handwritten evaluator oracle suite",
            ],
            "shared_dependencies": [
                "verirl.verifiers.tool_use.ToolUseHeldoutEvaluator (audited via 12-case oracle)",
                "Frozen task JSONL files under runs/v2/data_frozen/",
            ],
            "residual_blind_spots": [
                "With K=3 training seeds, hierarchical seed resampling has only 3^3=27 discrete "
                "seed multisets (10 unique unordered combinations), so hierarchical CIs are "
                "coarse and must be interpreted alongside raw per-seed numbers.",
                "Predictions across seeds evaluate the same fixed 24-scenario test split and "
                "cannot be treated as 3x independent test sets.",
                "Semantic nuances in free-form natural language outside the 12-case oracle "
                "still rely on ToolUseHeldoutEvaluator's regex/tag parser.",
            ],
        },
        "evaluator_oracle": oracle,
        "v2_0_formal_audit": v2_audit,
        "v2_1_causal_audit": v2_1_audit,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        f"[INDEPENDENT AUDIT] torch={report['torch_imported']} | "
        f"verirl.compare={report['verirl_compare_imported']} | "
        f"oracle={oracle['passed_cases']}/{oracle['total_cases']} | "
        f"v2_0_exact={v2_audit['v2_formal_cross_check']['exact_agreement']} | "
        f"v2_1_avail={v2_1_audit['available']} -> {out_path}"
    )
    if not oracle["all_passed"] or not v2_audit["v2_formal_cross_check"]["exact_agreement"]:
        return 1
    if v2_1_audit["available"] and not v2_1_audit["exact_agreement"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
