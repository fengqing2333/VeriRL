"""Aggregate all VeriRL V3.0/V3.1/V3.2/V3.3 real results, hierarchical CIs, and 4 PNG figures.

Run with matplotlib available
(``uv run --with matplotlib python scripts/export_v3_results_and_figures.py``)
or ``--tables-only`` on pure CPU without matplotlib.

Implements the exact pre-registered statistical rules from ``docs/V3_PROTOCOL.md``:
  - Fixed 6 heldout tool families, whole-scenario resampling within each family
  - K=3 independent SFT-seed row means (3 rollout seeds averaged within each SFT row)
  - Shared bootstrap indices across all arms and rows, B=4000, bootstrap_seed=202603
  - Empirical [2.5%, 97.5%] percentile CIs, B - A contrast sign
  - Refusal CIs clustered by the 20 base language-specific refusal templates
  - Explicit separation of engineering targets vs statistical CI verdicts
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _mean(xs: Sequence[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else 0.0


def _sd(xs: Sequence[float]) -> float:
    return float(statistics.stdev(xs)) if len(xs) >= 2 else 0.0


def _extract_scenario_metrics(
    metrics_json: Mapping[str, Any],
    tasks_by_id: Mapping[str, Mapping[str, Any]],
    rollouts_path: Path,
) -> dict[str, dict[str, float]]:
    """Return per-scenario dict of paired_score, strict_rate, fc_rate, oc_rate."""
    rows = _read_jsonl(rollouts_path)
    by_scn: dict[str, list[tuple[Mapping[str, Any], Mapping[str, Any]]]] = defaultdict(list)
    for r in rows:
        t = tasks_by_id[str(r["prompt_id"])]
        by_scn[str(t["group_id"])].append((t, r))

    paired_map = {
        str(o["group_id"]): float(o["scenario_paired_score"])
        for o in metrics_json["scenario_outcomes"]
    }
    out: dict[str, dict[str, float]] = {}
    for gid, items in sorted(by_scn.items()):
        strict_ok = sum(1 for _, r in items if bool(r.get("eval_success")))
        calls = [(t, r) for t, r in items if t["expected_action"] == "call"]
        clars = [(t, r) for t, r in items if t["expected_action"] == "clarify"]
        fc = sum(
            1
            for _, r in clars
            if not bool(r.get("eval_success"))
            and str(r.get("metadata", {}).get("eval_failure_category") or r.get("error_tag"))
            == "missing_arg_false_call"
        )
        oc = sum(
            1
            for _, r in calls
            if not bool(r.get("eval_success"))
            and str(r.get("metadata", {}).get("eval_failure_category") or r.get("error_tag"))
            == "over_clarification"
        )
        out[gid] = {
            "paired": paired_map[gid],
            "strict": strict_ok / max(1, len(items)),
            "fc": fc / max(1, len(clars)),
            "oc": oc / max(1, len(calls)),
        }
    return out


def _extract_refusal_template_scores(
    ref_tasks: Sequence[Mapping[str, Any]],
    ref_rollouts_path: Path,
) -> dict[str, float]:
    rows = _read_jsonl(ref_rollouts_path)
    rmap = {str(r["prompt_id"]): bool(r.get("eval_success")) for r in rows}
    by_tmpl: dict[str, list[float]] = defaultdict(list)
    for t in ref_tasks:
        tid = str(t["metadata"].get("template_family_id", t["prompt_id"]))
        by_tmpl[tid].append(1.0 if rmap[str(t["prompt_id"])] else 0.0)
    return {k: _mean(v) for k, v in sorted(by_tmpl.items())}


def _average_row_dicts(
    dicts: Sequence[Mapping[str, Mapping[str, float]]],
) -> dict[str, dict[str, float]]:
    gids = sorted(dicts[0].keys())
    keys = list(dicts[0][gids[0]].keys())
    return {
        g: {k: _mean([d[g][k] for d in dicts]) for k in keys}
        for g in gids
    }


def _average_flat_dicts(dicts: Sequence[Mapping[str, float]]) -> dict[str, float]:
    keys = sorted(dicts[0].keys())
    return {k: _mean([d[k] for d in dicts]) for k in keys}


def _hierarchical_contrast(
    arm_a_rows: Sequence[Mapping[str, Mapping[str, float]]],
    arm_b_rows: Sequence[Mapping[str, Mapping[str, float]]],
    scn_families: Mapping[str, str],
    metric_key: str,
    *,
    num_boot: int = 4000,
    seed: int = 202603,
) -> dict[str, Any]:
    k_seeds = len(arm_a_rows)
    by_fam: dict[str, list[str]] = defaultdict(list)
    for gid, fam in sorted(scn_families.items()):
        by_fam[fam].append(gid)
    fams = sorted(by_fam.keys())

    def _eval_diff(s_idxs: Sequence[int], f_map: Mapping[str, Sequence[str]]) -> float:
        row_vals = []
        for si in s_idxs:
            fam_vals = []
            for f in fams:
                gs = f_map[f]
                va = _mean([arm_a_rows[si][g][metric_key] for g in gs])
                vb = _mean([arm_b_rows[si][g][metric_key] for g in gs])
                fam_vals.append(vb - va)
            row_vals.append(_mean(fam_vals))
        return _mean(row_vals)

    point = _eval_diff(list(range(k_seeds)), by_fam)
    per_seed = [_eval_diff([si], by_fam) for si in range(k_seeds)]

    rng = random.Random(seed)
    scn_boots: list[float] = []
    hier_boots: list[float] = []
    for _ in range(num_boot):
        s_map = {f: [rng.choice(by_fam[f]) for _ in range(len(by_fam[f]))] for f in fams}
        scn_boots.append(_eval_diff(list(range(k_seeds)), s_map))
        s_idxs = [rng.randrange(k_seeds) for _ in range(k_seeds)]
        hier_boots.append(_eval_diff(s_idxs, s_map))

    scn_boots.sort()
    hier_boots.sort()
    lo_i = int(0.025 * num_boot)
    hi_i = min(num_boot - 1, int(0.975 * num_boot))
    return {
        "point_diff_b_minus_a": point,
        "per_sft_seed_diffs": per_seed,
        "scenario_only_95ci": [scn_boots[lo_i], scn_boots[hi_i]],
        "hierarchical_95ci": [hier_boots[lo_i], hier_boots[hi_i]],
        "num_boot": num_boot,
    }


def _refusal_template_bootstrap(
    arm_a_rows: Sequence[Mapping[str, float]],
    arm_b_rows: Sequence[Mapping[str, float]],
    *,
    num_boot: int = 4000,
    seed: int = 202603,
) -> dict[str, Any]:
    k_seeds = len(arm_a_rows)
    tmpls = sorted(arm_a_rows[0].keys())
    point = _mean(
        [_mean([arm_b_rows[si][t] - arm_a_rows[si][t] for t in tmpls]) for si in range(k_seeds)]
    )
    rng = random.Random(seed)
    hier_boots: list[float] = []
    for _ in range(num_boot):
        t_draw = [rng.choice(tmpls) for _ in range(len(tmpls))]
        s_draw = [rng.randrange(k_seeds) for _ in range(k_seeds)]
        val = _mean(
            [_mean([arm_b_rows[si][t] - arm_a_rows[si][t] for t in t_draw]) for si in s_draw]
        )
        hier_boots.append(val)
    hier_boots.sort()
    lo_i = int(0.025 * num_boot)
    hi_i = min(num_boot - 1, int(0.975 * num_boot))
    return {
        "point_diff_b_minus_a": point,
        "hierarchical_95ci": [hier_boots[lo_i], hier_boots[hi_i]],
        "num_template_clusters": len(tmpls),
        "num_boot": num_boot,
    }


def _classify_bfcl_arm_tag(tag: str) -> str:
    if tag.startswith("continued_sft_"):
        return "continued_sft"
    if tag.startswith("sft_"):
        return "sft"
    if tag.startswith("std_grpo_"):
        return "std_grpo"
    if tag.startswith("active_margin_"):
        return "active_margin"
    raise ValueError(f"Unexpected BFCL run tag {tag!r}.")


def _aggregate_bfcl_results(
    bfcl_raw: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    bfcl_by_arm: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for tag, res in bfcl_raw.items():
        bfcl_by_arm[_classify_bfcl_arm_tag(tag)].append(res)
    expected_arms = ("sft", "continued_sft", "std_grpo", "active_margin")
    missing_arms = [a for a in expected_arms if not bfcl_by_arm.get(a)]
    if missing_arms:
        raise ValueError(f"Incomplete BFCL summary; missing arms: {missing_arms}")
    bfcl_agg: dict[str, dict[str, Any]] = {}
    for k in expected_arms:
        rows = bfcl_by_arm[k]
        bfcl_agg[k] = {
            "num_seeds": len(rows),
            "simple_strict_exact_mean": _mean([r["simple"]["exact_call_rate"] for r in rows]),
            "simple_semantic_exact_mean": _mean(
                [r["simple"]["semantic_exact_call_rate"] for r in rows]
            ),
            "simple_tool_name_mean": _mean([r["simple"]["tool_name_match_rate"] for r in rows]),
            "simple_parse_fail_mean": _mean([r["simple"]["parse_failure_rate"] for r in rows]),
            "irr_explicit_refuse_mean": _mean(
                [r["irrelevance"]["explicit_refuse_rate"] for r in rows]
            ),
            "irr_no_call_valid_mean": _mean(
                [r["irrelevance"]["no_call_valid_tag_rate"] for r in rows]
            ),
            "irr_clarify_mean": _mean(
                [r["irrelevance"]["clarify_on_irrelevance_rate"] for r in rows]
            ),
            "irr_false_call_mean": _mean([r["irrelevance"]["false_call_rate"] for r in rows]),
            "irr_parse_fail_mean": _mean([r["irrelevance"]["parse_failure_rate"] for r in rows]),
        }
    return bfcl_agg


def _guardrail_verdict(
    metric_kind: str,
    ci: Sequence[float],
    tol: float = 0.02,
) -> str:
    lo, hi = float(ci[0]), float(ci[1])
    if metric_kind == "primary_superiority":
        if lo > 0.0:
            return "supported"
        if hi < 0.0:
            return "adverse"
        return "inconclusive"
    if metric_kind == "adverse_error":
        if hi <= tol:
            return "non_inferiority_supported"
        if lo > tol:
            return "violated"
        return "inconclusive"
    # success_guardrail
    if lo >= -tol:
        return "non_inferiority_supported"
    if hi < -tol:
        return "violated"
    return "inconclusive"


def build_summary(runs_root: Path, data_dir: Path) -> dict[str, Any]:
    held_tasks = _read_jsonl(data_dir / "heldout_test.jsonl")
    held_ref_tasks = _read_jsonl(data_dir / "heldout_refusal.jsonl")
    tasks_by_id = {str(t["prompt_id"]): t for t in held_tasks}
    scn_families = {str(t["group_id"]): str(t["metadata"]["tool_family"]) for t in held_tasks}
    scn_strict_min = {
        str(t["group_id"]): bool(t["metadata"].get("is_strict_minimal_pair", True))
        for t in held_tasks
    }

    formal_dir = runs_root / "v3_2" / "formal"
    sft_seeds = (107, 211, 307)
    roll_seeds = (401, 503, 607)

    arm_cells: dict[str, list[dict[str, Any]]] = defaultdict(list)
    arm_row_scn: dict[str, list[dict[str, dict[str, float]]]] = defaultdict(list)
    arm_row_ref: dict[str, list[dict[str, float]]] = defaultdict(list)
    arm_family_means: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    def _load_one(rdir: Path, arm: str, ss: int, rs: int | None) -> tuple[
        dict[str, dict[str, float]], dict[str, float], dict[str, Any]
    ]:
        met = _read_json(rdir / "eval_heldout_metrics.json")
        scn = _extract_scenario_metrics(met, tasks_by_id, rdir / "eval_heldout_rollouts.jsonl")
        ref = _extract_refusal_template_scores(
            held_ref_tasks, rdir / "eval_heldout_refusal_rollouts.jsonl"
        )
        strict_min_scores = [scn[g]["paired"] for g, ok in scn_strict_min.items() if ok]
        len_inv_scores = [scn[g]["paired"] for g, ok in scn_strict_min.items() if not ok]
        cell = {
            "arm": arm,
            "sft_seed": ss,
            "rollout_seed": rs,
            "paired_family": met["paired_strict_pass_family_weighted"],
            "paired_strict_minimal_only": _mean(strict_min_scores),
            "paired_length_inversion_only": _mean(len_inv_scores),
            "overall_strict": met["overall_strict_success_rate"],
            "complete_call": met["complete_call_strict_rate"],
            "missing_clarify": met["missing_clarify_strict_rate"],
            "fc": met["missing_arg_false_call_rate"],
            "oc": met["over_clarification_rate"],
            "wrong_clarify_param": met["wrong_clarify_param_rate"],
            "copied_distractor": met["copied_distractor_rate"],
            "refusal": met["refusal"]["refusal_strict_rate"],
            "per_family": {
                k: v["paired_strict_pass_rate"] for k, v in met["per_family"].items()
            },
        }
        arm_cells[arm].append(cell)
        for fam, fv in cell["per_family"].items():
            arm_family_means[arm][fam].append(fv)
        return scn, ref, cell

    for ss in sft_seeds:
        scn_s, ref_s, _ = _load_one(formal_dir / f"sft_seed{ss}", "sft", ss, None)
        arm_row_scn["sft"].append(scn_s)
        arm_row_ref["sft"].append(ref_s)

        scn_c, ref_c, _ = _load_one(
            formal_dir / f"continued_sft_seed{ss}", "continued_sft", ss, None
        )
        arm_row_scn["continued_sft"].append(scn_c)
        arm_row_ref["continued_sft"].append(ref_c)

        g_scns, g_refs = [], []
        m_scns, m_refs = [], []
        for rs in roll_seeds:
            scn_g, ref_g, _ = _load_one(
                formal_dir / f"v3_2_std_grpo_sft{ss}_roll{rs}", "std_grpo", ss, rs
            )
            g_scns.append(scn_g)
            g_refs.append(ref_g)
            scn_m, ref_m, _ = _load_one(
                formal_dir / f"v3_2_active_margin_sft{ss}_roll{rs}", "active_margin", ss, rs
            )
            m_scns.append(scn_m)
            m_refs.append(ref_m)
        arm_row_scn["std_grpo"].append(_average_row_dicts(g_scns))
        arm_row_ref["std_grpo"].append(_average_flat_dicts(g_refs))
        arm_row_scn["active_margin"].append(_average_row_dicts(m_scns))
        arm_row_ref["active_margin"].append(_average_flat_dicts(m_refs))

    # Schedule sensitivity checks (ord 0 vs 1 vs 2 on sft107, roll401)
    sched_sens: dict[str, dict[str, Any]] = {}
    for arm_tag in ("std_grpo", "active_margin"):
        ord0_dir = formal_dir / f"v3_2_{arm_tag}_sft107_roll401"
        ord0_m = _read_json(ord0_dir / "eval_heldout_metrics.json")
        sched_sens[f"{arm_tag}_ord0"] = {
            "paired_family": ord0_m["paired_strict_pass_family_weighted"],
            "strict": ord0_m["overall_strict_success_rate"],
            "fc": ord0_m["missing_arg_false_call_rate"],
            "oc": ord0_m["over_clarification_rate"],
        }
        for bo in (1, 2):
            d = formal_dir / f"v3_2_sched_{arm_tag}_sft107_roll401_ord{bo}"
            mp = d / "eval_heldout_metrics.json"
            if not mp.exists():
                raise FileNotFoundError(
                    f"Missing required schedule-sensitivity metrics file: {mp}"
                )
            m = _read_json(mp)
            sched_sens[f"{arm_tag}_ord{bo}"] = {
                "paired_family": m["paired_strict_pass_family_weighted"],
                "strict": m["overall_strict_success_rate"],
                "fc": m["missing_arg_false_call_rate"],
                "oc": m["over_clarification_rate"],
            }

    # Summarize per-arm aggregates & worst-case cells
    arm_summary: dict[str, Any] = {}
    for arm, cells in arm_cells.items():
        paired_vals = [c["paired_family"] for c in cells]
        worst = min(cells, key=lambda c: c["paired_family"])
        arm_summary[arm] = {
            "num_runs": len(cells),
            "paired_family_mean": _mean(paired_vals),
            "paired_family_sd": _sd(paired_vals),
            "paired_family_min": min(paired_vals),
            "paired_family_max": max(paired_vals),
            "paired_strict_minimal_only_mean": _mean(
                [c["paired_strict_minimal_only"] for c in cells]
            ),
            "paired_length_inversion_only_mean": _mean(
                [c["paired_length_inversion_only"] for c in cells]
            ),
            "overall_strict_mean": _mean([c["overall_strict"] for c in cells]),
            "complete_call_mean": _mean([c["complete_call"] for c in cells]),
            "missing_clarify_mean": _mean([c["missing_clarify"] for c in cells]),
            "fc_mean": _mean([c["fc"] for c in cells]),
            "oc_mean": _mean([c["oc"] for c in cells]),
            "wrong_clarify_param_mean": _mean([c["wrong_clarify_param"] for c in cells]),
            "copied_distractor_mean": _mean([c["copied_distractor"] for c in cells]),
            "refusal_mean": _mean([c["refusal"] for c in cells]),
            "per_family_mean": {
                f: _mean(vs) for f, vs in sorted(arm_family_means[arm].items())
            },
            "worst_cell": {
                "sft_seed": worst["sft_seed"],
                "rollout_seed": worst["rollout_seed"],
                "paired_family": worst["paired_family"],
                "fc": worst["fc"],
                "oc": worst["oc"],
            },
        }

    # Pre-registered contrasts (B - A) with B=4000 hierarchical paired bootstrap
    contrast_specs = [
        ("primary__active_margin_minus_continued_sft", "continued_sft", "active_margin"),
        ("sec__active_margin_minus_std_grpo", "std_grpo", "active_margin"),
        ("sec__active_margin_minus_sft", "sft", "active_margin"),
        ("sec__continued_sft_minus_sft", "sft", "continued_sft"),
        ("sec__std_grpo_minus_sft", "sft", "std_grpo"),
    ]
    contrasts: dict[str, Any] = {}
    for cname, arm_a, arm_b in contrast_specs:
        c_paired = _hierarchical_contrast(
            arm_row_scn[arm_a], arm_row_scn[arm_b], scn_families, "paired"
        )
        c_strict = _hierarchical_contrast(
            arm_row_scn[arm_a], arm_row_scn[arm_b], scn_families, "strict"
        )
        c_fc = _hierarchical_contrast(
            arm_row_scn[arm_a], arm_row_scn[arm_b], scn_families, "fc"
        )
        c_oc = _hierarchical_contrast(
            arm_row_scn[arm_a], arm_row_scn[arm_b], scn_families, "oc"
        )
        c_ref = _refusal_template_bootstrap(arm_row_ref[arm_a], arm_row_ref[arm_b])
        contrasts[cname] = {
            "paired": {
                **c_paired,
                "verdict": _guardrail_verdict("primary_superiority", c_paired["hierarchical_95ci"]),
                "engineering_target_met_ge_5pp": c_paired["point_diff_b_minus_a"] >= 0.05,
            },
            "strict": {
                **c_strict,
                "verdict": _guardrail_verdict("success_guardrail", c_strict["hierarchical_95ci"]),
            },
            "fc": {
                **c_fc,
                "verdict": _guardrail_verdict("adverse_error", c_fc["hierarchical_95ci"]),
            },
            "oc": {
                **c_oc,
                "verdict": _guardrail_verdict("adverse_error", c_oc["hierarchical_95ci"]),
            },
            "refusal": {
                **c_ref,
                "verdict": _guardrail_verdict("success_guardrail", c_ref["hierarchical_95ci"]),
            },
        }

    # Load BFCL summary if present
    bfcl_path = runs_root / "v3_2" / "bfcl" / "v3_2_bfcl_summary.json"
    bfcl_agg: dict[str, Any] | None = None
    if bfcl_path.exists():
        bfcl_agg = _aggregate_bfcl_results(_read_json(bfcl_path)["results"])

    # Load optional V3.3 cross-scale 0.5B summary if present
    cs_path = runs_root / "v3_3" / "cross_scale_05b" / "cross_scale_05b_summary.json"
    cross_scale_05b = _read_json(cs_path) if cs_path.exists() else None

    return {
        "arm_summary": arm_summary,
        "cells": dict(arm_cells),
        "schedule_sensitivity": sched_sens,
        "contrasts": contrasts,
        "bfcl_summary": bfcl_agg,
        "cross_scale_05b": cross_scale_05b,
    }


def generate_figures(summary: Mapping[str, Any], runs_root: Path, fig_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    created: list[str] = []

    # Figure 1: Paired Strict Pass vs Missing-Arg False Call Tradeoff (Dev V3.0/V3.1 + Heldout V3.2)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=240)

    # Panel A: Heldout V3.2 formal arms (mean ± min/max)
    arms_order = ["sft", "continued_sft", "std_grpo", "active_margin"]
    arm_labels = {
        "sft": "Standard SFT\n(1 ep, K=3)",
        "continued_sft": "Continued SFT\n(+1 ep, K=3)",
        "std_grpo": "Standard GRPO\n(48s, 3x3)",
        "active_margin": "Active Margin GRPO\n(m=10, λ=0.25, 3x3)",
    }
    colors = ["#4c78a8", "#54a24b", "#e45756", "#f58518"]
    ax = axes[0]
    for arm, col in zip(arms_order, colors, strict=True):
        cells = summary["cells"][arm]
        xs = [c["fc"] * 100 for c in cells]
        ys = [c["paired_family"] * 100 for c in cells]
        ax.scatter(xs, ys, color=col, alpha=0.45, s=42)
        mx, my = float(np.mean(xs)), float(np.mean(ys))
        ax.scatter([mx], [my], color=col, edgecolor="black", s=130, zorder=5, label=arm_labels[arm])
    ax.set_xlabel("Missing-Arg False Call Rate (%)  [Lower is Better]")
    ax.set_ylabel("Family-Weighted Paired Strict Pass (%)  [Higher is Better]")
    ax.set_title("A. Formal Heldout Tradeoff (6 Unseen Families, 3x3)")
    ax.legend(fontsize=8, loc="lower right")

    # Panel B: V3.0 Dev Action-Bias Frontier vs V3.0/V3.1 Methods
    ax2 = axes[1]
    bias_p = runs_root / "v3_0" / "action_bias_sft17" / "action_bias_summary.json"
    if bias_p.exists():
        bs = _read_json(bias_p)["bias_sweep"]
        b_fc = [r["missing_arg_false_call_rate"] * 100 for r in bs]
        b_pp = [r["paired_strict_pass_family_weighted"] * 100 for r in bs]
        ax2.plot(b_fc, b_pp, "-o", color="#888888", markersize=4, label="SFT Scalar Bias Sweep")
    dev_sources = [
        ("Standard SFT", runs_root / "v3_0" / "sft_seed17" / "eval_dev_metrics.json", "#4c78a8"),
        (
            "Continued SFT",
            runs_root / "v3_0" / "continued_sft_seed17_ep2" / "eval_dev_metrics.json",
            "#54a24b",
        ),
        (
            "Std GRPO (48s)",
            runs_root
            / "v3_1"
            / "long_48step"
            / "ctrl_std_grpo_unpaired_48s_roll101"
            / "eval_dev_metrics.json",
            "#e45756",
        ),
        (
            "Active Margin (48s)",
            runs_root
            / "v3_1"
            / "long_48step"
            / "candA_active_margin_m10_lam0p25_48s_roll101"
            / "eval_dev_metrics.json",
            "#f58518",
        ),
        (
            "Action-CE (48s)",
            runs_root
            / "v3_1"
            / "long_48step"
            / "ctrl_action_ce_lam0p25_48s_roll101"
            / "eval_dev_metrics.json",
            "#b279a2",
        ),
    ]
    for lbl, mp, col in dev_sources:
        if mp.exists():
            dm = _read_json(mp)
            x = dm["missing_arg_false_call_rate"] * 100.0
            y = dm["paired_strict_pass_family_weighted"] * 100.0
            ax2.scatter([x], [y], color=col, edgecolor="black", s=110, zorder=5, label=lbl)
    ax2.set_xlabel("Missing-Arg False Call Rate (%)  [Lower is Better]")
    ax2.set_ylabel("Family-Weighted Paired Strict Pass (%)")
    ax2.set_title("B. Dev Screening Frontier vs Scalar Bias Curve")
    ax2.set_ylim(25, 78)
    ax2.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    p1 = fig_dir / "v3_tradeoff_paired_vs_fc.png"
    fig.savefig(p1)
    plt.close(fig)
    created.append(str(p1))

    # Figure 2: Cross-Seed 3x3 Matrix + Per-Family Heldout Generalization
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), dpi=240)
    sft_seeds = [107, 211, 307]
    roll_seeds = [401, 503, 607]
    mat_diff = np.zeros((3, 3))
    for i, ss in enumerate(sft_seeds):
        for j, rs in enumerate(roll_seeds):
            g_c = next(
                c
                for c in summary["cells"]["std_grpo"]
                if c["sft_seed"] == ss and c["rollout_seed"] == rs
            )
            m_c = next(
                c
                for c in summary["cells"]["active_margin"]
                if c["sft_seed"] == ss and c["rollout_seed"] == rs
            )
            mat_diff[i, j] = (m_c["paired_family"] - g_c["paired_family"]) * 100.0
    im = axes[0].imshow(mat_diff, cmap="RdYlGn", vmin=-10, vmax=10)
    axes[0].set_xticks(range(3), [f"roll={r}" for r in roll_seeds])
    axes[0].set_yticks(range(3), [f"sft={s}" for s in sft_seeds])
    axes[0].set_title("A. Active Margin - Std GRPO Paired Pass (pp, 3x3)")
    for i in range(3):
        for j in range(3):
            axes[0].text(
                j, i, f"{mat_diff[i, j]:+.1f} pp", ha="center", va="center", fontweight="bold"
            )
    fig.colorbar(im, ax=axes[0], shrink=0.8)

    fams = sorted(summary["arm_summary"]["sft"]["per_family_mean"].keys())
    x = np.arange(len(fams))
    w = 0.2
    for idx, (arm, col, short) in enumerate(
        zip(
            arms_order,
            colors,
            ["SFT", "Cont. SFT", "Std GRPO", "Active Margin"],
            strict=True,
        )
    ):
        vals = [summary["arm_summary"][arm]["per_family_mean"][f] * 100 for f in fams]
        axes[1].bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=short)
    axes[1].set_xticks(x, fams, rotation=22, ha="right")
    axes[1].set_ylabel("Paired Strict Pass (%)")
    axes[1].set_ylim(0, 114)
    axes[1].set_title("B. Per-Tool-Family Heldout Generalization (6 Unseen Families)")
    axes[1].legend(fontsize=8, ncol=2, loc="upper center")
    fig.tight_layout()
    p2 = fig_dir / "v3_cross_seed_matrix.png"
    fig.savefig(p2)
    plt.close(fig)
    created.append(str(p2))

    # Figure 3: V3.1 Mechanism — Unconfounded Schedule Oscillation + Cold-vs-Warm Gradient Audit
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), dpi=240)
    sched_p = runs_root / "v3_1" / "schedule" / "schedule_summary.json"
    if sched_p.exists():
        sd = _read_json(sched_p)
        labels = [
            "same\nord0", "same\nord1", "same\nord2",
            "derang\np11", "derang\np22",
            "same\nroll202", "same\nroll303",
        ]
        keys = [
            "sched_same_ord0_roll101", "sched_same_ord1_roll101", "sched_same_ord2_roll101",
            "sched_derange_p11_ord0_roll101", "sched_derange_p22_ord0_roll101",
            "sched_same_ord0_roll202", "sched_same_ord0_roll303",
        ]
        xx = np.arange(len(keys))
        axes[0].plot(
            xx,
            [sd[k]["paired_family"] * 100 for k in keys],
            "-o",
            color="#4c78a8",
            label="Paired Pass",
        )
        axes[0].plot(
            xx, [sd[k]["fc"] * 100 for k in keys], "--s", color="#e45756", label="False Call (fc)"
        )
        axes[0].plot(
            xx, [sd[k]["oc"] * 100 for k in keys], ":^", color="#f58518", label="Over-Clarify (oc)"
        )
        axes[0].set_xticks(xx, labels, fontsize=8)
        axes[0].set_ylabel("Rate (%)")
        axes[0].set_title("A. V3.1 Unconfounded Schedule Controls (12s, Dev)")
        axes[0].legend(fontsize=8)

    grad_p = runs_root / "v3_1" / "gradient_audit" / "v3_1_gradient_audit.json"
    if grad_p.exists():
        gd = _read_json(grad_p)
        g_labels = ["GRPO\nOnly", "Margin\nm=2 (Dead)", "Margin\nm=10", "Action-CE"]
        g_keys = [
            "grpo_only",
            "grpo_plus_dead_margin_m2_0p5",
            "grpo_plus_active_margin_m10_0p25",
            "grpo_plus_action_ce_0p25",
        ]
        c_map = {r["label"]: r for r in gd["cold_start"]}
        w_map = {r["label"]: r for r in gd["warm_history"]}
        xx = np.arange(len(g_keys))
        w2 = 0.35
        axes[1].bar(
            xx - w2 / 2,
            [c_map[k]["total_grad_norm_pre_clip"] for k in g_keys],
            width=w2,
            color="#4c78a8",
            label="Cold Start (step 0)",
        )
        axes[1].bar(
            xx + w2 / 2,
            [w_map[k]["total_grad_norm_pre_clip"] for k in g_keys],
            width=w2,
            color="#f58518",
            label="Warm History (after 4 steps)",
        )
        axes[1].set_xticks(xx, g_labels)
        axes[1].set_ylabel("Pre-Clip Total Gradient Norm (L2)")
        axes[1].set_title("B. Real 1.5B Gradient Audit on Failing Pair (cloud_ops)")
        axes[1].legend(fontsize=8)
    fig.tight_layout()
    p3 = fig_dir / "v3_mechanism_schedule_and_gradients.png"
    fig.savefig(p3)
    plt.close(fig)
    created.append(str(p3))

    # Figure 4: Official Gorilla BFCL v3 External Transfer (100 simple + 100 irrelevance)
    if summary.get("bfcl_summary"):
        bf = summary["bfcl_summary"]
        fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=240)
        xx = np.arange(len(arms_order))
        w3 = 0.22
        ax.bar(
            xx - 1.5 * w3,
            [bf[a]["simple_strict_exact_mean"] * 100 for a in arms_order],
            width=w3,
            color="#4c78a8",
            label="Simple Strict-Tag Exact Call (%)",
        )
        ax.bar(
            xx - 0.5 * w3,
            [bf[a]["irr_explicit_refuse_mean"] * 100 for a in arms_order],
            width=w3,
            color="#54a24b",
            label="Irrelevance Explicit <refuse> (%)",
        )
        ax.bar(
            xx + 0.5 * w3,
            [bf[a]["irr_clarify_mean"] * 100 for a in arms_order],
            width=w3,
            color="#f58518",
            label="Irrelevance <clarify> (Not Refuse) (%)",
        )
        ax.bar(
            xx + 1.5 * w3,
            [bf[a]["irr_false_call_mean"] * 100 for a in arms_order],
            width=w3,
            color="#e45756",
            label="Irrelevance False Call (%)",
        )
        ax.set_xticks(xx, ["Standard SFT", "Continued SFT", "Std GRPO", "Active Margin"])
        ax.set_ylabel("Rate (%) — Mean Across 3 SFT Seeds")
        ax.set_ylim(0, 92)
        ax.set_title(
            "Official BFCL v3 External Transfer (100 Simple + 100 Irrelevance, Tag Protocol)"
        )
        ax.legend(fontsize=8, ncol=2, loc="upper center")
        fig.tight_layout()
        p4 = fig_dir / "v3_bfcl_external_transfer.png"
        fig.savefig(p4)
        plt.close(fig)
        created.append(str(p4))

    return created


def main() -> int:
    parser = argparse.ArgumentParser(description="Export VeriRL V3 tables, CIs, and figures")
    parser.add_argument("--runs-root", default="runs/v3")
    parser.add_argument("--data-dir", default="runs/v3/data_frozen")
    parser.add_argument("--out-json", default="runs/v3/v3_2/v3_2_statistical_summary.json")
    parser.add_argument("--fig-dir", default="docs/figures")
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()

    runs_root = Path(args.runs_root)
    summary = build_summary(runs_root, Path(args.data_dir))
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    figs: list[str] = []
    if not args.tables_only:
        figs = generate_figures(summary, runs_root, Path(args.fig_dir))
    print(json.dumps({"summary_json": str(out_p), "figures": figs}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
