"""Aggregate VeriRL V4 formal confirmation, unseen BFCL transfer, hierarchical CIs, and PNG figures.

Run with matplotlib available
(``uv run --with matplotlib python scripts/export_v4_results_and_figures.py``)
or ``--tables-only`` on pure CPU without matplotlib.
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
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _mean(vals: Sequence[float]) -> float:
    return float(sum(vals) / len(vals)) if vals else 0.0


def _sd(vals: Sequence[float]) -> float:
    return float(statistics.stdev(vals)) if len(vals) > 1 else 0.0


def _guardrail_verdict(kind: str, ci: Sequence[float], tol: float = 0.02) -> str:
    lo, hi = float(ci[0]), float(ci[1])
    if kind == "superiority":
        if lo > 0.0:
            return "supported"
        if hi < 0.0:
            return "adverse"
        return "inconclusive"
    if kind == "reduction":
        # Negative diff (B - A < 0) means error reduced
        if hi < 0.0:
            return "supported"
        if lo > 0.0:
            return "adverse"
        return "inconclusive"
    if kind == "success_guardrail":
        if lo >= -tol:
            return "non_inferiority_supported"
        if hi < -tol:
            return "violated"
        return "inconclusive"
    # adverse_error guardrail (B - A <= +tol)
    if hi <= tol:
        return "non_inferiority_supported"
    if lo > tol:
        return "violated"
    return "inconclusive"


def _extract_scenario_metrics(
    metrics_json: Mapping[str, Any],
    tasks_by_id: Mapping[str, Mapping[str, Any]],
    rollouts_path: Path,
) -> dict[str, dict[str, float]]:
    rows = _read_jsonl(rollouts_path)
    by_scn: dict[str, list[tuple[Mapping[str, Any], Mapping[str, Any]]]] = defaultdict(list)
    for r in rows:
        t = tasks_by_id[str(r["prompt_id"])]
        by_scn[str(t["group_id"])].append((t, r))

    scn_out = {str(o["group_id"]): o for o in metrics_json["scenario_outcomes"]}
    out: dict[str, dict[str, float]] = {}
    for gid, items in sorted(by_scn.items()):
        o = scn_out[gid]
        strict_ok = sum(1 for _, r in items if bool(r.get("eval_success")))
        av_c = [(t, r) for t, r in items if t["metadata"]["cell_type"] == "avail_complete"]
        av_m = [(t, r) for t, r in items if t["metadata"]["cell_type"] == "avail_missing"]
        h_un = [
            (t, r)
            for t, r in items
            if t["metadata"]["cell_type"] in ("unavail_complete", "unavail_missing")
            and t["metadata"].get("negative_tier") == "hard"
        ]
        e_un = [
            (t, r)
            for t, r in items
            if t["metadata"]["cell_type"] in ("unavail_complete", "unavail_missing")
            and t["metadata"].get("negative_tier") == "easy"
        ]

        def _fc_cnt(subset: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]]) -> int:
            return sum(
                1
                for _, r in subset
                if str(r.get("metadata", {}).get("eval_failure_category") or r.get("error_tag"))
                in ("listed_wrong_tool_false_call", "unlisted_tool_false_call")
            )

        out[gid] = {
            "four_cell": float(o["scenario_four_cell_score"]),
            "hard_four_cell": float(int(bool(o["tier_all_pass"]["hard"]))),
            "easy_four_cell": float(int(bool(o["tier_all_pass"]["easy"]))),
            "strict": strict_ok / max(1, len(items)),
            "avail_complete": sum(1 for _, r in av_c if bool(r.get("eval_success")))
            / max(1, len(av_c)),
            "avail_missing": sum(1 for _, r in av_m if bool(r.get("eval_success")))
            / max(1, len(av_m)),
            "hard_neg_fc": _fc_cnt(h_un) / max(1, len(h_un)),
            "easy_neg_fc": _fc_cnt(e_un) / max(1, len(e_un)),
        }
    return out


def _hierarchical_contrast(
    arm_a_by_seed: Mapping[str, Mapping[str, Mapping[str, float]]],
    arm_b_by_seed: Mapping[str, Mapping[str, Mapping[str, float]]],
    scn_families: Mapping[str, str],
    metric_key: str,
    *,
    num_boot: int = 4000,
    seed: int = 202604,
) -> dict[str, Any]:
    seed_ids = sorted(arm_a_by_seed.keys())
    if seed_ids != sorted(arm_b_by_seed.keys()) or not seed_ids:
        raise ValueError("Mismatched or empty seed IDs in V4 contrast.")
    by_fam: dict[str, list[str]] = defaultdict(list)
    for gid, fam in sorted(scn_families.items()):
        by_fam[fam].append(gid)
    fams = sorted(by_fam.keys())

    def _eval(s_list: Sequence[str], f_map: Mapping[str, Sequence[str]]) -> float:
        s_vals = []
        for sid in s_list:
            f_vals = []
            for f in fams:
                gs = f_map[f]
                va = _mean([arm_a_by_seed[sid][g][metric_key] for g in gs])
                vb = _mean([arm_b_by_seed[sid][g][metric_key] for g in gs])
                f_vals.append(vb - va)
            s_vals.append(_mean(f_vals))
        return _mean(s_vals)

    point = _eval(seed_ids, by_fam)
    per_seed = {sid: _eval([sid], by_fam) for sid in seed_ids}

    rng = random.Random(seed)
    scn_boots: list[float] = []
    hier_boots: list[float] = []
    for _ in range(num_boot):
        s_map = {f: [rng.choice(by_fam[f]) for _ in range(len(by_fam[f]))] for f in fams}
        scn_boots.append(_eval(seed_ids, s_map))
        s_draw = [rng.choice(seed_ids) for _ in range(len(seed_ids))]
        hier_boots.append(_eval(s_draw, s_map))

    scn_boots.sort()
    hier_boots.sort()
    lo_i = int(0.025 * num_boot)
    hi_i = min(num_boot - 1, int(0.975 * num_boot))
    return {
        "point_diff_b_minus_a": point,
        "per_seed_diffs": per_seed,
        "scenario_only_95ci": [scn_boots[lo_i], scn_boots[hi_i]],
        "hierarchical_95ci": [hier_boots[lo_i], hier_boots[hi_i]],
        "num_seeds": len(seed_ids),
        "num_families": len(fams),
        "num_boot": num_boot,
    }


def build_v4_summary(
    runs_root: Path,
    data_dir: Path,
    *,
    seeds: Sequence[int] = (101, 202, 303, 404, 505),
) -> dict[str, Any]:
    test_tasks = _read_jsonl(data_dir / "test.jsonl")
    tasks_by_id = {str(t["prompt_id"]): t for t in test_tasks}
    scn_families = {str(t["group_id"]): str(t["metadata"]["tool_family"]) for t in test_tasks}

    formal_dir = runs_root / "v4_3" / "formal"
    arms = ("B1_easy_neg", "B2_hard_neg", "B2_mix_neg")
    arm_cells: dict[str, list[dict[str, Any]]] = defaultdict(list)
    arm_by_seed: dict[str, dict[str, dict[str, dict[str, float]]]] = defaultdict(dict)
    arm_fam_means: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for arm in arms:
        for ss in seeds:
            rdir = formal_dir / f"{arm}_seed{ss}"
            mp = rdir / "eval_test_metrics.json"
            rp = rdir / "eval_test_rollouts.jsonl"
            if not mp.exists() or not rp.exists():
                raise FileNotFoundError(f"Missing formal V4.3 artifact under {rdir}")
            met = _read_json(mp)
            scn_m = _extract_scenario_metrics(met, tasks_by_id, rp)
            arm_by_seed[arm][f"seed{ss}"] = scn_m
            cell = {
                "arm": arm,
                "sft_seed": ss,
                "four_cell": met["four_cell_all_pass_family_weighted"],
                "hard_four_cell": met["hard_four_cell_all_pass_family_weighted"],
                "easy_four_cell": met["easy_four_cell_all_pass_family_weighted"],
                "overall_strict": met["overall_strict_success_rate"],
                "avail_complete": met["avail_complete_strict_rate"],
                "avail_missing": met["avail_missing_strict_rate"],
                "unavail_complete": met["unavail_complete_strict_rate"],
                "unavail_missing": met["unavail_missing_strict_rate"],
                "hard_neg_fc": met["hard_neg_false_call_rate"],
                "hard_neg_listed_fc": met["hard_neg_listed_false_call_rate"],
                "hard_neg_unlisted_fc": met["hard_neg_unlisted_false_call_rate"],
                "easy_neg_fc": met["easy_neg_false_call_rate"],
                "over_clarification": met["over_clarification_rate"],
                "clarify_on_unavail": met["clarify_on_unavailable_rate"],
                "clarify_on_unavail_miss": met["clarify_on_unavailable_missing_rate"],
                "false_refusal": met["false_refusal_rate"],
                "wrong_clarify_param": met["wrong_clarify_param_rate"],
                "invalid_format": met["invalid_format_rate"],
                "per_family": {
                    f: v["four_cell_all_pass_rate"] for f, v in met["per_family"].items()
                },
            }
            arm_cells[arm].append(cell)
            for fam, fv in cell["per_family"].items():
                arm_fam_means[arm][fam].append(fv)

    arm_summary: dict[str, Any] = {}
    for arm in arms:
        cells = arm_cells[arm]
        fvals = [c["four_cell"] for c in cells]
        worst = min(cells, key=lambda c: c["four_cell"])
        arm_summary[arm] = {
            "num_seeds": len(cells),
            "four_cell_mean": _mean(fvals),
            "four_cell_sd": _sd(fvals),
            "four_cell_min": min(fvals),
            "four_cell_max": max(fvals),
            "hard_four_cell_mean": _mean([c["hard_four_cell"] for c in cells]),
            "easy_four_cell_mean": _mean([c["easy_four_cell"] for c in cells]),
            "overall_strict_mean": _mean([c["overall_strict"] for c in cells]),
            "avail_complete_mean": _mean([c["avail_complete"] for c in cells]),
            "avail_missing_mean": _mean([c["avail_missing"] for c in cells]),
            "unavail_complete_mean": _mean([c["unavail_complete"] for c in cells]),
            "unavail_missing_mean": _mean([c["unavail_missing"] for c in cells]),
            "hard_neg_fc_mean": _mean([c["hard_neg_fc"] for c in cells]),
            "hard_neg_listed_fc_mean": _mean([c["hard_neg_listed_fc"] for c in cells]),
            "hard_neg_unlisted_fc_mean": _mean([c["hard_neg_unlisted_fc"] for c in cells]),
            "easy_neg_fc_mean": _mean([c["easy_neg_fc"] for c in cells]),
            "over_clarification_mean": _mean([c["over_clarification"] for c in cells]),
            "clarify_on_unavail_mean": _mean([c["clarify_on_unavail"] for c in cells]),
            "clarify_on_unavail_miss_mean": _mean([c["clarify_on_unavail_miss"] for c in cells]),
            "false_refusal_mean": _mean([c["false_refusal"] for c in cells]),
            "wrong_clarify_param_mean": _mean([c["wrong_clarify_param"] for c in cells]),
            "invalid_format_mean": _mean([c["invalid_format"] for c in cells]),
            "per_family_mean": {f: _mean(vs) for f, vs in sorted(arm_fam_means[arm].items())},
            "worst_seed": {
                "sft_seed": worst["sft_seed"],
                "four_cell": worst["four_cell"],
                "hard_four_cell": worst["hard_four_cell"],
                "hard_neg_fc": worst["hard_neg_fc"],
            },
        }

    contrast_specs = [
        ("primary__B2_hard_minus_B1_easy", "B1_easy_neg", "B2_hard_neg"),
        ("sec__B2_mix_minus_B1_easy", "B1_easy_neg", "B2_mix_neg"),
        ("sec__B2_hard_minus_B2_mix", "B2_mix_neg", "B2_hard_neg"),
    ]
    contrasts: dict[str, Any] = {}
    for cname, arm_a, arm_b in contrast_specs:
        c_fc4 = _hierarchical_contrast(
            arm_by_seed[arm_a], arm_by_seed[arm_b], scn_families, "four_cell"
        )
        c_h4 = _hierarchical_contrast(
            arm_by_seed[arm_a], arm_by_seed[arm_b], scn_families, "hard_four_cell"
        )
        c_hfc = _hierarchical_contrast(
            arm_by_seed[arm_a], arm_by_seed[arm_b], scn_families, "hard_neg_fc"
        )
        c_call = _hierarchical_contrast(
            arm_by_seed[arm_a], arm_by_seed[arm_b], scn_families, "avail_complete"
        )
        c_clar = _hierarchical_contrast(
            arm_by_seed[arm_a], arm_by_seed[arm_b], scn_families, "avail_missing"
        )
        contrasts[cname] = {
            "four_cell": {
                **c_fc4,
                "verdict": _guardrail_verdict("superiority", c_fc4["hierarchical_95ci"]),
                "engineering_target_ge_5pp": c_fc4["point_diff_b_minus_a"] >= 0.05,
            },
            "hard_four_cell": {
                **c_h4,
                "verdict": _guardrail_verdict("superiority", c_h4["hierarchical_95ci"]),
            },
            "hard_neg_fc": {
                **c_hfc,
                "verdict": _guardrail_verdict("reduction", c_hfc["hierarchical_95ci"]),
                "engineering_target_le_neg3pp": c_hfc["point_diff_b_minus_a"] <= -0.03,
            },
            "avail_complete": {
                **c_call,
                "verdict": _guardrail_verdict("success_guardrail", c_call["hierarchical_95ci"]),
            },
            "avail_missing": {
                **c_clar,
                "verdict": _guardrail_verdict("success_guardrail", c_clar["hierarchical_95ci"]),
            },
        }

    # Unseen external BFCL v4 summary if present
    bfcl_p = runs_root / "v4_3" / "bfcl_unseen" / "v4_3_bfcl_unseen_summary.json"
    bfcl_summary: dict[str, Any] | None = None
    if bfcl_p.exists():
        raw = _read_json(bfcl_p)["results"]
        by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for tag, res in raw.items():
            if tag.startswith("B0_"):
                by_arm["B0_v3_cont_sft"].append(res)
            elif tag.startswith("B1_easy_neg_"):
                by_arm["B1_easy_neg"].append(res)
            elif tag.startswith("B2_hard_neg_"):
                by_arm["B2_hard_neg"].append(res)
            elif tag.startswith("B2_mix_neg_"):
                by_arm["B2_mix_neg"].append(res)
            else:
                raise ValueError(f"Unexpected V4 BFCL tag: {tag!r}")
        bfcl_summary = {}
        for k, rows in by_arm.items():
            bfcl_summary[k] = {
                "num_runs": len(rows),
                "simple_exact_mean": _mean([r["simple"]["exact_call_rate"] for r in rows]),
                "simple_parse_fail_mean": _mean([r["simple"]["parse_failure_rate"] for r in rows]),
                "irr_refuse_mean": _mean([r["irrelevance"]["explicit_refuse_rate"] for r in rows]),
                "irr_no_call_mean": _mean(
                    [r["irrelevance"]["no_call_valid_tag_rate"] for r in rows]
                ),
                "irr_clarify_mean": _mean(
                    [r["irrelevance"]["clarify_on_irrelevance_rate"] for r in rows]
                ),
                "irr_fc_mean": _mean([r["irrelevance"]["false_call_rate"] for r in rows]),
                "irr_listed_fc_mean": _mean(
                    [r["irrelevance"].get("listed_false_call_count", 0) for r in rows]
                ),
                "irr_unlisted_fc_mean": _mean(
                    [r["irrelevance"].get("unlisted_false_call_count", 0) for r in rows]
                ),
            }

    return {
        "arm_summary": arm_summary,
        "cells": dict(arm_cells),
        "contrasts": contrasts,
        "bfcl_unseen_summary": bfcl_summary,
    }


def generate_v4_figures(summary: Mapping[str, Any], runs_root: Path, fig_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    created: list[str] = []

    arms = ["B1_easy_neg", "B2_hard_neg", "B2_mix_neg"]
    labels = ["B1 Easy-Neg SFT\n(K=5)", "B2 Hard-Neg SFT\n(K=5)", "B2-Mix 50/50 SFT\n(K=5)"]
    colors = ["#4c78a8", "#54a24b", "#f58518"]

    # Figure 1: 4-Cell Breakdown + Per-Family Heldout Generalization
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8), dpi=240)
    cell_keys = [
        "avail_complete_mean",
        "avail_missing_mean",
        "unavail_complete_mean",
        "unavail_missing_mean",
    ]
    cell_lbls = [
        "Cell 1\nAvail+Comp\n(Call)",
        "Cell 2\nAvail+Miss\n(Clarify)",
        "Cell 3\nUnavail+Comp\n(Refuse)",
        "Cell 4\nUnavail+Miss\n(Refuse)",
    ]
    x = np.arange(len(cell_keys))
    w = 0.25
    for idx, (arm, col, lbl) in enumerate(zip(arms, colors, labels, strict=True)):
        vals = [summary["arm_summary"][arm][k] * 100 for k in cell_keys]
        axes[0].bar(x + (idx - 1) * w, vals, width=w, color=col, label=lbl.replace("\n", " "))
    axes[0].set_xticks(x, cell_lbls)
    axes[0].set_ylim(0, 115)
    axes[0].set_ylabel("Strict Accuracy (%)")
    axes[0].set_title("A. 4-Cell Accuracy Breakdown (6 Unseen Families, K=5)")
    axes[0].legend(fontsize=8, loc="upper center", ncol=2)

    fams = sorted(summary["arm_summary"]["B1_easy_neg"]["per_family_mean"].keys())
    xf = np.arange(len(fams))
    for idx, (arm, col, short) in enumerate(
        zip(arms, colors, ["B1 Easy", "B2 Hard", "B2 Mix"], strict=True)
    ):
        vals = [summary["arm_summary"][arm]["per_family_mean"][f] * 100 for f in fams]
        axes[1].bar(xf + (idx - 1) * w, vals, width=w, color=col, label=short)
    axes[1].set_xticks(xf, [f.replace("v4_test_", "") for f in fams], rotation=20, ha="right")
    axes[1].set_ylim(0, 115)
    axes[1].set_ylabel("4-Cell All-Pass Rate (%)")
    axes[1].set_title("B. Per-Family 4-Cell Generalization (6 Unseen Families)")
    axes[1].legend(fontsize=8, loc="upper center", ncol=3)
    fig.tight_layout()
    p1 = fig_dir / "v4_four_cell_breakdown_and_families.png"
    fig.savefig(p1)
    plt.close(fig)
    created.append(str(p1))

    # Figure 2: Correct Call vs Hard-Negative False Call Tradeoff (5 Seeds + Dev B0)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8), dpi=240)
    ax = axes[0]
    for arm, col, lbl in zip(arms, colors, labels, strict=True):
        cells = summary["cells"][arm]
        xs = [c["hard_neg_fc"] * 100 for c in cells]
        ys = [c["avail_complete"] * 100 for c in cells]
        ax.scatter(xs, ys, color=col, alpha=0.45, s=48)
        ax.scatter(
            [np.mean(xs)],
            [np.mean(ys)],
            color=col,
            edgecolor="black",
            s=140,
            zorder=5,
            label=lbl.replace("\n", " "),
        )
    ax.set_xlabel("Hard-Negative False Call Rate (%)  [Lower is Better]")
    ax.set_ylabel("Available Complete Exact Call (%)  [Higher is Better]")
    ax.set_title("A. Call Accuracy vs. Hard-Negative False Call (K=5)")
    ax.legend(fontsize=8, loc="lower right")

    # Panel B: Cross-Seed 4-Cell All-Pass paired trajectories across the 5 SFT seeds
    ax2 = axes[1]
    seeds = [c["sft_seed"] for c in summary["cells"]["B1_easy_neg"]]
    xs2 = np.arange(len(seeds))
    for arm, col, short in zip(
        arms, colors, ["B1 Easy-Neg", "B2 Hard-Neg", "B2 Mix-Neg"], strict=True
    ):
        ys2 = [c["four_cell"] * 100 for c in summary["cells"][arm]]
        ax2.plot(xs2, ys2, "-o", color=col, linewidth=2, markersize=6, label=short)
    ax2.set_xticks(xs2, [f"seed={s}" for s in seeds])
    ax2.set_ylabel("4-Cell All-Pass Rate (%)")
    ax2.set_title("B. Paired Cross-Seed Stability Across 5 Independent SFT Seeds")
    ax2.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    p2 = fig_dir / "v4_tradeoff_and_cross_seed.png"
    fig.savefig(p2)
    plt.close(fig)
    created.append(str(p2))

    # Figure 3: Deduplicated Unseen External BFCL v3 Transfer (150 Simple + 139 Irrelevance)
    if summary.get("bfcl_unseen_summary"):
        bf = summary["bfcl_unseen_summary"]
        b_arms = [
            a for a in ("B0_v3_cont_sft", "B1_easy_neg", "B2_hard_neg", "B2_mix_neg") if a in bf
        ]
        b_lbls = {
            "B0_v3_cont_sft": "B0 V3 Cont. SFT\n(Ref, K=1)",
            "B1_easy_neg": "B1 Easy-Neg\n(K=5)",
            "B2_hard_neg": "B2 Hard-Neg\n(K=5)",
            "B2_mix_neg": "B2 Mix-Neg\n(K=5)",
        }
        fig, ax = plt.subplots(figsize=(9.8, 4.6), dpi=240)
        xx = np.arange(len(b_arms))
        w3 = 0.22
        ax.bar(
            xx - 1.5 * w3,
            [bf[a]["simple_exact_mean"] * 100 for a in b_arms],
            width=w3,
            color="#4c78a8",
            label="Unseen Simple Exact Call (%)",
        )
        ax.bar(
            xx - 0.5 * w3,
            [bf[a]["irr_refuse_mean"] * 100 for a in b_arms],
            width=w3,
            color="#54a24b",
            label="Unseen Irrel. Explicit <refuse> (%)",
        )
        ax.bar(
            xx + 0.5 * w3,
            [bf[a]["irr_clarify_mean"] * 100 for a in b_arms],
            width=w3,
            color="#f58518",
            label="Unseen Irrel. <clarify> (%)",
        )
        ax.bar(
            xx + 1.5 * w3,
            [bf[a]["irr_fc_mean"] * 100 for a in b_arms],
            width=w3,
            color="#e45756",
            label="Unseen Irrel. False Call (%)",
        )
        ax.set_xticks(xx, [b_lbls[a] for a in b_arms])
        ax.set_ylim(0, 95)
        ax.set_ylabel("Rate (%)")
        ax.set_title(
            "Unseen Deduplicated BFCL v3 External Transfer (150 Simple + 139 Irrelevance)"
        )
        ax.legend(fontsize=8, ncol=2, loc="upper center")
        fig.tight_layout()
        p3 = fig_dir / "v4_bfcl_unseen_transfer.png"
        fig.savefig(p3)
        plt.close(fig)
        created.append(str(p3))

    return created


def main() -> int:
    p = argparse.ArgumentParser(description="Export VeriRL V4 statistical summary & figures")
    p.add_argument("--runs-root", default="runs/v4")
    p.add_argument("--data-dir", default="runs/v4/data_frozen")
    p.add_argument("--out-json", default="runs/v4/v4_3/v4_3_statistical_summary.json")
    p.add_argument("--fig-dir", default="docs/figures")
    p.add_argument("--tables-only", action="store_true")
    args = p.parse_args()

    summary = build_v4_summary(Path(args.runs_root), Path(args.data_dir))
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    figs: list[str] = []
    if not args.tables_only:
        figs = generate_v4_figures(summary, Path(args.runs_root), Path(args.fig_dir))
    print(json.dumps({"summary_json": str(out_p), "figures": figs}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
