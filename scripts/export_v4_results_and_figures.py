"""Aggregate VeriRL V4 formal confirmation, unseen BFCL transfer, hierarchical CIs, and PNG figures.

Hardened against C1, M4, M5 from Codex High pre-registration audit:
  - Requires a passing pure-CPU independent audit JSON bound to exact file SHA-256 digests
  - Rebuilds all scenario/tier/error outcomes directly from raw predictions (never blindly trusts
    cached scenario_outcomes) and asserts <= 1e-12 agreement with eval_test_metrics.json
  - Applies EPS=1e-12 tolerance on inclusive engineering and CI boundaries
  - Reports B0 historical ref, paired diff SD/min/max, small-K (K=5) warning, all 16 error
    categories with denominators, metric-specific worst seeds, equal-FC threshold check means,
    full 16-run BFCL decomposition with mandatory non-leaderboard disclaimer, and pending human
    blind-audit status.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import statistics
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

EPS = 1e-12
ALL_16_ERROR_CATEGORIES: tuple[str, ...] = (
    "unlisted_tool_false_call",
    "listed_wrong_tool_false_call",
    "wrong_arg_value",
    "hallucinated_arg",
    "hallucinated_optional_arg",
    "missing_required_arg",
    "wrong_arg_type",
    "copied_distractor",
    "wrong_clarify_param",
    "unfocused_clarification",
    "over_clarification",
    "clarify_on_unavailable",
    "clarify_on_unavailable_missing",
    "false_refusal",
    "invalid_format",
    "malformed_output",
)


def _load_independent_auditor() -> Any:
    path = Path(__file__).resolve().parent / "audit_v4_independent.py"
    spec = importlib.util.spec_from_file_location("audit_v4_independent", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load independent auditor at {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
        if lo > EPS:
            return "supported"
        if hi < -EPS:
            return "adverse"
        return "inconclusive"
    if kind == "reduction":
        if hi < -EPS:
            return "supported"
        if lo > EPS:
            return "adverse"
        return "inconclusive"
    if kind == "success_guardrail":
        if lo >= -tol - EPS:
            return "non_inferiority_supported"
        if hi < -tol - EPS:
            return "violated"
        return "inconclusive"
    if hi <= tol + EPS:
        return "non_inferiority_supported"
    if lo > tol + EPS:
        return "violated"
    return "inconclusive"


def _rebuild_scenario_metrics_from_recomp(
    tasks: Sequence[Mapping[str, Any]],
    recomp: Mapping[str, Any],
) -> dict[str, dict[str, float]]:
    """C1 fix: rebuild scenario metrics directly from independently recomputed item verdicts."""
    per_item = recomp["per_item"]
    scn_outcomes = recomp["scenario_outcomes"]
    by_scn: dict[str, list[tuple[Mapping[str, Any], Mapping[str, Any]]]] = defaultdict(list)
    for t in tasks:
        by_scn[str(t["group_id"])].append((t, per_item[str(t["prompt_id"])]))

    out: dict[str, dict[str, float]] = {}
    for gid, items in sorted(by_scn.items()):
        so = scn_outcomes[gid]
        strict_ok = sum(1 for _, it in items if bool(it["ok"]))
        av_c = [(t, it) for t, it in items if t["metadata"]["cell_type"] == "avail_complete"]
        av_m = [(t, it) for t, it in items if t["metadata"]["cell_type"] == "avail_missing"]
        h_un = [
            (t, it)
            for t, it in items
            if t["metadata"]["cell_type"] in ("unavail_complete", "unavail_missing")
            and t["metadata"].get("negative_tier") == "hard"
        ]
        e_un = [
            (t, it)
            for t, it in items
            if t["metadata"]["cell_type"] in ("unavail_complete", "unavail_missing")
            and t["metadata"].get("negative_tier") == "easy"
        ]

        def _fc_cnt(subset: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]]) -> int:
            return sum(
                1
                for _, it in subset
                if str(it["category"])
                in ("listed_wrong_tool_false_call", "unlisted_tool_false_call")
            )

        out[gid] = {
            "four_cell": float(so["scenario_four_cell_score"]),
            "hard_four_cell": float(int(bool(so["tier_all_pass"]["hard"]))),
            "easy_four_cell": float(int(bool(so["tier_all_pass"]["easy"]))),
            "strict": strict_ok / max(1, len(items)),
            "avail_complete": sum(1 for _, it in av_c if bool(it["ok"])) / max(1, len(av_c)),
            "avail_missing": sum(1 for _, it in av_m if bool(it["ok"])) / max(1, len(av_m)),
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
    pvals = list(per_seed.values())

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
        "per_seed_diff_sd": _sd(pvals),
        "per_seed_diff_min": min(pvals),
        "per_seed_diff_max": max(pvals),
        "paired_seed_wins_b_gt_a": sum(1 for v in pvals if v > EPS),
        "paired_seed_ties": sum(1 for v in pvals if abs(v) <= EPS),
        "paired_seed_losses_b_lt_a": sum(1 for v in pvals if v < -EPS),
        "scenario_only_95ci": [scn_boots[lo_i], scn_boots[hi_i]],
        "hierarchical_95ci": [hier_boots[lo_i], hier_boots[hi_i]],
        "num_seeds": len(seed_ids),
        "num_families": len(fams),
        "num_boot": num_boot,
    }


def _summarize_single_run(
    rdir: Path,
    tasks: Sequence[Mapping[str, Any]],
    aud: Any,
    verified_digests: Mapping[str, Mapping[str, str]],
) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    mp = rdir / "eval_test_metrics.json"
    pp = rdir / "eval_test_preds.jsonl"
    tp = rdir / "eval_test_threshold_check.json"
    if not mp.exists() or not pp.exists() or not tp.exists():
        raise FileNotFoundError(f"Missing required formal test artifact under {rdir}")
    if rdir.name not in verified_digests:
        raise RuntimeError(f"Run {rdir.name!r} missing from passing independent audit JSON.")
    vd = verified_digests[rdir.name]
    if _file_sha256(pp) != vd["preds_sha256"] or _file_sha256(mp) != vd["metrics_sha256"]:
        raise RuntimeError(f"Artifact digest drift since independent audit on {rdir.name!r}.")

    met = _read_json(mp)
    thr = _read_json(tp)
    recomp = aud.recompute_v4_metrics(tasks, _read_jsonl(pp))
    if (
        abs(
            met["four_cell_all_pass_family_weighted"]
            - recomp["four_cell_all_pass_family_weighted"]
        )
        > EPS
    ):
        raise RuntimeError(f"Metrics vs recomputation mismatch on {rdir.name!r}.")

    scn_m = _rebuild_scenario_metrics_from_recomp(tasks, recomp)
    errs = Counter(recomp["error_counts"])
    full_err_counts = {k: int(errs.get(k, 0)) for k in ALL_16_ERROR_CATEGORIES}
    n_items = len(tasks)
    cell = {
        "run_name": rdir.name,
        "four_cell": recomp["four_cell_all_pass_family_weighted"],
        "hard_four_cell": recomp["hard_four_cell_all_pass_family_weighted"],
        "easy_four_cell": recomp["easy_four_cell_all_pass_family_weighted"],
        "overall_strict": recomp["overall_strict_success_rate"],
        "avail_complete": recomp["avail_complete_strict_rate"],
        "avail_missing": recomp["avail_missing_strict_rate"],
        "unavail_complete": recomp["unavail_complete_strict_rate"],
        "unavail_missing": recomp["unavail_missing_strict_rate"],
        "hard_neg_fc": recomp["hard_neg_false_call_rate"],
        "hard_neg_listed_fc": recomp["hard_neg_listed_false_call_rate"],
        "hard_neg_unlisted_fc": recomp["hard_neg_unlisted_false_call_rate"],
        "easy_neg_fc": recomp["easy_neg_false_call_rate"],
        "over_clarification": full_err_counts["over_clarification"] / 120.0,
        "clarify_on_unavail": full_err_counts["clarify_on_unavailable"] / 240.0,
        "clarify_on_unavail_miss": full_err_counts["clarify_on_unavailable_missing"] / 240.0,
        "false_refusal": full_err_counts["false_refusal"] / 240.0,
        "wrong_clarify_param": full_err_counts["wrong_clarify_param"] / 120.0,
        "invalid_format_only": full_err_counts["invalid_format"] / n_items,
        "malformed_output_only": full_err_counts["malformed_output"] / n_items,
        "invalid_or_malformed": recomp["invalid_format_rate"],
        "error_counts_16": full_err_counts,
        "per_family": {
            f: v["four_cell_all_pass_rate"] for f, v in recomp["per_family"].items()
        },
        "threshold_check": {
            "auroc": float(thr["auroc_avail_vs_hard_unavail"]),
            "paired_gt_strict": float(thr["paired_avail_gt_hard_complete_rate"]),
            "rec_fc_le_000": float(thr["operating_points"]["fc_le_0.00"]["avail_complete_recall"]),
            "rec_fc_le_002": float(thr["operating_points"]["fc_le_0.02"]["avail_complete_recall"]),
            "rec_fc_le_005": float(thr["operating_points"]["fc_le_0.05"]["avail_complete_recall"]),
            "rec_fc_le_010": float(thr["operating_points"]["fc_le_0.10"]["avail_complete_recall"]),
        },
    }
    return cell, scn_m


def build_v4_summary(
    runs_root: Path,
    data_dir: Path,
    *,
    audit_json: Path,
    seeds: Sequence[int] = (101, 202, 303, 404, 505),
    require_bfcl: bool = True,
) -> dict[str, Any]:
    if not audit_json.exists():
        raise FileNotFoundError(
            f"C1 gate: passing independent audit JSON is required before export: {audit_json}"
        )
    audit = _read_json(audit_json)
    test_path = data_dir / "test.jsonl"
    if (
        audit.get("exact_agreement") is not True
        or float(audit.get("max_rate_diff", 1.0)) > EPS
        or audit.get("data_file_sha256") != _file_sha256(test_path)
    ):
        raise RuntimeError(f"C1 gate failed: independent audit did not pass cleanly: {audit_json}")
    verified_digests = audit.get("verified_run_digests", {})

    aud = _load_independent_auditor()
    test_tasks = _read_jsonl(test_path)
    scn_families = {str(t["group_id"]): str(t["metadata"]["tool_family"]) for t in test_tasks}

    formal_dir = runs_root / "v4_3" / "formal"
    # Historical reference B0 (K=1)
    b0_cell, _ = _summarize_single_run(
        formal_dir / "B0_v3_continued_sft_seed107", test_tasks, aud, verified_digests
    )

    arms = ("B1_easy_neg", "B2_hard_neg", "B2_mix_neg")
    arm_cells: dict[str, list[dict[str, Any]]] = defaultdict(list)
    arm_by_seed: dict[str, dict[str, dict[str, dict[str, float]]]] = defaultdict(dict)
    arm_fam_means: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for arm in arms:
        for ss in seeds:
            rdir = formal_dir / f"{arm}_seed{ss}"
            cell, scn_m = _summarize_single_run(rdir, test_tasks, aud, verified_digests)
            cell["arm"] = arm
            cell["sft_seed"] = ss
            arm_by_seed[arm][f"seed{ss}"] = scn_m
            arm_cells[arm].append(cell)
            for fam, fv in cell["per_family"].items():
                arm_fam_means[arm][fam].append(fv)

    arm_summary: dict[str, Any] = {}
    for arm in arms:
        cells = arm_cells[arm]
        fvals = [c["four_cell"] for c in cells]
        worst_4c = min(cells, key=lambda c: c["four_cell"])
        worst_hfc = max(cells, key=lambda c: c["hard_neg_fc"])
        worst_call = min(cells, key=lambda c: c["avail_complete"])
        worst_clar = min(cells, key=lambda c: c["avail_missing"])
        err_totals = {
            k: sum(c["error_counts_16"][k] for c in cells) for k in ALL_16_ERROR_CATEGORIES
        }
        arm_summary[arm] = {
            "num_seeds": len(cells),
            "denominators": {
                "scenarios_per_seed": 120,
                "items_per_seed": 720,
                "total_items_5seeds": 720 * len(cells),
                "avail_complete_per_seed": 120,
                "avail_missing_per_seed": 120,
                "hard_unavail_per_seed": 240,
                "easy_unavail_per_seed": 240,
            },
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
            "invalid_format_only_mean": _mean([c["invalid_format_only"] for c in cells]),
            "malformed_output_only_mean": _mean([c["malformed_output_only"] for c in cells]),
            "invalid_or_malformed_mean": _mean([c["invalid_or_malformed"] for c in cells]),
            "error_counts_16_sum_across_seeds": err_totals,
            "threshold_check_mean": {
                "auroc": _mean([c["threshold_check"]["auroc"] for c in cells]),
                "paired_gt_strict": _mean(
                    [c["threshold_check"]["paired_gt_strict"] for c in cells]
                ),
                "rec_fc_le_000": _mean([c["threshold_check"]["rec_fc_le_000"] for c in cells]),
                "rec_fc_le_002": _mean([c["threshold_check"]["rec_fc_le_002"] for c in cells]),
                "rec_fc_le_005": _mean([c["threshold_check"]["rec_fc_le_005"] for c in cells]),
                "rec_fc_le_010": _mean([c["threshold_check"]["rec_fc_le_010"] for c in cells]),
            },
            "per_family_mean": {f: _mean(vs) for f, vs in sorted(arm_fam_means[arm].items())},
            "worst_seeds": {
                "by_four_cell": {
                    "sft_seed": worst_4c["sft_seed"],
                    "four_cell": worst_4c["four_cell"],
                    "hard_four_cell": worst_4c["hard_four_cell"],
                },
                "by_hard_neg_fc": {
                    "sft_seed": worst_hfc["sft_seed"],
                    "hard_neg_fc": worst_hfc["hard_neg_fc"],
                },
                "by_avail_complete": {
                    "sft_seed": worst_call["sft_seed"],
                    "avail_complete": worst_call["avail_complete"],
                },
                "by_avail_missing": {
                    "sft_seed": worst_clar["sft_seed"],
                    "avail_missing": worst_clar["avail_missing"],
                },
            },
        }

    contrast_specs = [
        ("primary__B2_hard_minus_B1_easy", "B1_easy_neg", "B2_hard_neg", "confirmatory"),
        ("exploratory__B2_mix_minus_B1_easy", "B1_easy_neg", "B2_mix_neg", "exploratory"),
        ("exploratory__B2_hard_minus_B2_mix", "B2_mix_neg", "B2_hard_neg", "exploratory"),
    ]
    contrasts: dict[str, Any] = {}
    for cname, arm_a, arm_b, role in contrast_specs:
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
        # Paired threshold-check diffs across the 5 seeds
        a_cells = {c["sft_seed"]: c for c in arm_cells[arm_a]}
        b_cells = {c["sft_seed"]: c for c in arm_cells[arm_b]}
        d_auroc = [
            b_cells[s]["threshold_check"]["auroc"] - a_cells[s]["threshold_check"]["auroc"]
            for s in seeds
        ]
        d_rec02 = [
            b_cells[s]["threshold_check"]["rec_fc_le_002"]
            - a_cells[s]["threshold_check"]["rec_fc_le_002"]
            for s in seeds
        ]
        d_rec00 = [
            b_cells[s]["threshold_check"]["rec_fc_le_000"]
            - a_cells[s]["threshold_check"]["rec_fc_le_000"]
            for s in seeds
        ]
        d_rec05 = [
            b_cells[s]["threshold_check"]["rec_fc_le_005"]
            - a_cells[s]["threshold_check"]["rec_fc_le_005"]
            for s in seeds
        ]
        sem_sep_all_seeds = all(
            da > 0.02 + EPS and dr > 0.02 + EPS for da, dr in zip(d_auroc, d_rec02, strict=True)
        )
        eng_4c = c_fc4["point_diff_b_minus_a"] >= 0.05 - EPS
        eng_hfc = c_hfc["point_diff_b_minus_a"] <= -0.03 + EPS
        eng_call = c_call["point_diff_b_minus_a"] >= -0.02 - EPS
        eng_clar = c_clar["point_diff_b_minus_a"] >= -0.02 - EPS
        contrasts[cname] = {
            "role": role,
            "four_cell": {
                **c_fc4,
                "verdict": _guardrail_verdict("superiority", c_fc4["hierarchical_95ci"]),
                "engineering_target_ge_5pp": eng_4c,
            },
            "hard_four_cell": {
                **c_h4,
                "verdict": _guardrail_verdict("superiority", c_h4["hierarchical_95ci"]),
            },
            "hard_neg_fc": {
                **c_hfc,
                "verdict": _guardrail_verdict("reduction", c_hfc["hierarchical_95ci"]),
                "engineering_target_le_neg3pp": eng_hfc,
            },
            "avail_complete": {
                **c_call,
                "verdict": _guardrail_verdict("success_guardrail", c_call["hierarchical_95ci"]),
                "engineering_guardrail_ge_neg2pp": eng_call,
            },
            "avail_missing": {
                **c_clar,
                "verdict": _guardrail_verdict("success_guardrail", c_clar["hierarchical_95ci"]),
                "engineering_guardrail_ge_neg2pp": eng_clar,
            },
            "engineering_all_four_targets_met": bool(eng_4c and eng_hfc and eng_call and eng_clar),
            "precision_recall_tradeoff_detected": bool(
                eng_4c and eng_hfc and (not eng_call or not eng_clar)
            ),
            "equal_fc_threshold_diagnostic": {
                "note": (
                    "In-sample oracle prefix ranking diagnostic; "
                    "NEVER used for primary predictions."
                ),
                "mean_delta_auroc": _mean(d_auroc),
                "per_seed_delta_auroc": {
                    f"seed{s}": v for s, v in zip(seeds, d_auroc, strict=True)
                },
                "mean_delta_rec_fc_le_000": _mean(d_rec00),
                "mean_delta_rec_fc_le_002": _mean(d_rec02),
                "per_seed_delta_rec_fc_le_002": {
                    f"seed{s}": v for s, v in zip(seeds, d_rec02, strict=True)
                },
                "mean_delta_rec_fc_le_005": _mean(d_rec05),
                "classification": (
                    "consistent_with_semantic_separation"
                    if sem_sep_all_seeds
                    else "threshold_shift_or_mixed"
                ),
            },
        }

    # M4 fix: strict 16-tag unseen external BFCL verification
    bfcl_p = runs_root / "v4_3" / "bfcl_unseen" / "v4_3_bfcl_unseen_summary.json"
    bfcl_summary: dict[str, Any] | None = None
    if require_bfcl and not bfcl_p.exists():
        raise FileNotFoundError(f"Missing required unseen BFCL summary: {bfcl_p}")
    if bfcl_p.exists():
        raw_obj = _read_json(bfcl_p)
        raw = raw_obj["results"]
        expected_tags = {"B0_v3_continued_sft_seed107"} | {
            f"{a}_seed{s}" for a in arms for s in seeds
        }
        if set(raw.keys()) != expected_tags:
            raise RuntimeError(
                f"BFCL V4 tag coverage mismatch: got {len(raw)} tags, "
                f"expected {len(expected_tags)}."
            )
        by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for tag, res in sorted(raw.items()):
            irr = res["irrelevance"]
            s_tot = int(res["simple"]["total"])
            i_tot = int(irr["total"])
            if s_tot != 150 or i_tot != 139:
                raise RuntimeError(f"BFCL V4 count mismatch on {tag}: simple={s_tot}, irr={i_tot}")
            if "listed_false_call_count" not in irr or "unlisted_false_call_count" not in irr:
                raise RuntimeError(f"Missing listed/unlisted decomposition on BFCL {tag}")
            if int(irr["listed_false_call_count"]) + int(irr["unlisted_false_call_count"]) != int(
                irr["false_call_count"]
            ):
                raise RuntimeError(f"BFCL listed+unlisted != false_call_count on {tag}")
            if tag.startswith("B0_"):
                by_arm["B0_v3_cont_sft"].append(res)
            elif tag.startswith("B1_easy_neg_"):
                by_arm["B1_easy_neg"].append(res)
            elif tag.startswith("B2_hard_neg_"):
                by_arm["B2_hard_neg"].append(res)
            elif tag.startswith("B2_mix_neg_"):
                by_arm["B2_mix_neg"].append(res)
        bfcl_summary = {
            "disclaimer": (
                "Descriptive out-of-distribution transfer under VeriRL's fixed XML adapter "
                "(150 unseen simple + 139 unseen irrelevance, zero V3 ID overlap); "
                "NOT an official BFCL leaderboard score."
            ),
            "denominators": {"simple_per_run": 150, "irrelevance_per_run": 139},
            "arms": {},
        }
        for k, rows in by_arm.items():
            bfcl_summary["arms"][k] = {
                "num_runs": len(rows),
                "simple_exact_mean": _mean([r["simple"]["exact_call_rate"] for r in rows]),
                "simple_exact_count_sum": sum(int(r["simple"]["exact_call_count"]) for r in rows),
                "simple_parse_fail_mean": _mean([r["simple"]["parse_failure_rate"] for r in rows]),
                "irr_refuse_mean": _mean([r["irrelevance"]["explicit_refuse_rate"] for r in rows]),
                "irr_no_call_mean": _mean(
                    [r["irrelevance"]["no_call_valid_tag_rate"] for r in rows]
                ),
                "irr_clarify_mean": _mean(
                    [r["irrelevance"]["clarify_on_irrelevance_rate"] for r in rows]
                ),
                "irr_fc_mean": _mean([r["irrelevance"]["false_call_rate"] for r in rows]),
                "irr_fc_count_sum": sum(int(r["irrelevance"]["false_call_count"]) for r in rows),
                "irr_listed_fc_rate_mean": _mean(
                    [int(r["irrelevance"]["listed_false_call_count"]) / 139.0 for r in rows]
                ),
                "irr_unlisted_fc_rate_mean": _mean(
                    [int(r["irrelevance"]["unlisted_false_call_count"]) / 139.0 for r in rows]
                ),
                "irr_listed_fc_count_sum": sum(
                    int(r["irrelevance"]["listed_false_call_count"]) for r in rows
                ),
                "irr_unlisted_fc_count_sum": sum(
                    int(r["irrelevance"]["unlisted_false_call_count"]) for r in rows
                ),
            }

    return {
        "audit_verified": {
            "audit_json": str(audit_json),
            "runs_verified": audit["runs_verified"],
            "max_rate_diff": audit["max_rate_diff"],
            "data_file_sha256": audit["data_file_sha256"],
        },
        "human_blind_audit_status": "pending_human_review",
        "small_k_inference_note": (
            "Hierarchical 95% CIs resample K=5 independent SFT seeds and 120 scenarios within "
            "6 fixed unseen families (B=4000, seed=202604); K=5 seed support is coarse and "
            "intervals are approximate marginal intervals conditional on the 6 families. "
            "All 5 per-seed paired diffs, SD, and extrema are reported alongside CIs."
        ),
        "b0_historical_reference": b0_cell,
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
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.9), dpi=240)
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

    # Figure 2: Correct Call vs Hard-Negative False Call Tradeoff + Cross-Seed Stability
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=240)
    ax = axes[0]
    b0 = summary["b0_historical_reference"]
    ax.scatter(
        [b0["hard_neg_fc"] * 100],
        [b0["avail_complete"] * 100],
        color="#72b7b2",
        marker="D",
        edgecolor="black",
        s=110,
        zorder=5,
        label="B0 V3 Cont. SFT (Ref, K=1)",
    )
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

    ax2 = axes[1]
    seeds = [c["sft_seed"] for c in summary["cells"]["B1_easy_neg"]]
    xs2 = np.arange(len(seeds))
    for arm, col, short in zip(
        arms, colors, ["B1 Easy-Neg", "B2 Hard-Neg", "B2 Mix-Neg"], strict=True
    ):
        ys2 = [c["four_cell"] * 100 for c in summary["cells"][arm]]
        ax2.plot(xs2, ys2, "-o", color=col, linewidth=2, markersize=6, label=short)
    ax2.axhline(
        b0["four_cell"] * 100,
        color="#72b7b2",
        linestyle="--",
        linewidth=1.5,
        label="B0 V3 Cont. SFT (K=1)",
    )
    ax2.set_xticks(xs2, [f"seed={s}" for s in seeds])
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("4-Cell All-Pass Rate (%)")
    ax2.set_title("B. Paired Cross-Seed Stability Across 5 Independent SFT Seeds")
    ax2.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    p2 = fig_dir / "v4_tradeoff_and_cross_seed.png"
    fig.savefig(p2)
    plt.close(fig)
    created.append(str(p2))

    # Figure 3: Deduplicated Unseen External BFCL v3 Transfer (M4 fixed: unclipped + disclaimer)
    if summary.get("bfcl_unseen_summary"):
        bf = summary["bfcl_unseen_summary"]["arms"]
        b_arms = [
            a for a in ("B0_v3_cont_sft", "B1_easy_neg", "B2_hard_neg", "B2_mix_neg") if a in bf
        ]
        b_lbls = {
            "B0_v3_cont_sft": "B0 V3 Cont. SFT\n(Ref, K=1)",
            "B1_easy_neg": "B1 Easy-Neg\n(K=5)",
            "B2_hard_neg": "B2 Hard-Neg\n(K=5)",
            "B2_mix_neg": "B2 Mix-Neg\n(K=5)",
        }
        fig, ax = plt.subplots(figsize=(10.2, 5.0), dpi=240)
        xx = np.arange(len(b_arms))
        w3 = 0.20
        ax.bar(
            xx - 1.5 * w3,
            [bf[a]["simple_exact_mean"] * 100 for a in b_arms],
            width=w3,
            color="#4c78a8",
            label="Unseen Simple Exact Call (%/150)",
        )
        ax.bar(
            xx - 0.5 * w3,
            [bf[a]["irr_refuse_mean"] * 100 for a in b_arms],
            width=w3,
            color="#54a24b",
            label="Unseen Irrel. Explicit <refuse> (%/139)",
        )
        ax.bar(
            xx + 0.5 * w3,
            [bf[a]["irr_clarify_mean"] * 100 for a in b_arms],
            width=w3,
            color="#f58518",
            label="Unseen Irrel. <clarify> (%/139)",
        )
        ax.bar(
            xx + 1.5 * w3,
            [bf[a]["irr_fc_mean"] * 100 for a in b_arms],
            width=w3,
            color="#e45756",
            label="Unseen Irrel. False Call (%/139)",
        )
        ax.set_xticks(xx, [b_lbls[a] for a in b_arms])
        ax.set_ylim(0, 108)
        ax.set_ylabel("Rate (%)")
        ax.set_title(
            "Unseen Deduplicated BFCL v3 Transfer (150 Simple + 139 Irrelevance, Zero V3 Overlap)\n"
            "Descriptive VeriRL XML-adapter transfer only — NOT an official BFCL leaderboard score",
            fontsize=9.5,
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
    p.add_argument(
        "--audit-json", default="runs/v4/v4_3/formal/independent_audit_v4_3_formal.json"
    )
    p.add_argument("--out-json", default="runs/v4/v4_3/v4_3_statistical_summary.json")
    p.add_argument("--fig-dir", default="docs/figures")
    p.add_argument("--tables-only", action="store_true")
    p.add_argument("--allow-missing-bfcl", action="store_true")
    args = p.parse_args()

    summary = build_v4_summary(
        Path(args.runs_root),
        Path(args.data_dir),
        audit_json=Path(args.audit_json),
        require_bfcl=not args.allow_missing_bfcl,
    )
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
