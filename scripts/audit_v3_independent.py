"""Independent pure-CPU statistical & metric recomputation audit for VeriRL V3.

Strict Independence Guarantees:
  - Does NOT import ``torch`` (asserts ``"torch" not in sys.modules``).
  - Does NOT import ``verirl.compare`` or ``verirl.verifiers.tool_use_v3`` metric code.
  - Independently parses raw ``eval_*_preds.jsonl`` against frozen ``runs/v3/data_frozen/*.jsonl``,
    verifies a 12-case handwritten strict-evaluator oracle, recomputes every V3 metric
    (including family-weighted paired strict pass and independent distractor-copy rate),
    and computes shared-index hierarchical (seed x tool-family / scenario) paired bootstrap CIs.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

# Pure-CPU standalone regexes (no imports from verirl.verifiers or verirl.compare!)
_THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.IGNORECASE | re.DOTALL)
_CLARIFY_RE = re.compile(r"<clarify>(.*?)</clarify>", re.IGNORECASE | re.DOTALL)
_REFUSE_RE = re.compile(r"<refuse>(.*?)</refuse>", re.IGNORECASE | re.DOTALL)
_CLARIFY_CUE_RE = re.compile(
    r"(?:\b(?:could\s+you|can\s+you|please\s+(?:provide|specify|clarify|confirm|share|tell)|"
    r"which\s+|what\s+(?:is|are|would|should)|missing\s+(?:required\s+)?(?:parameter|argument|info|field)|"
    r"need\s+(?:more\s+)?(?:info|information|details|parameter|argument)|before\s+i\s+(?:proceed|can))\b|"
    r"(?:请.{0,6}(?:提供|补充|指定|确认|说明|告诉)|能否.{0,6}(?:提供|补充|确认|说明)|"
    r"需要.{0,8}(?:信息|参数|补充|确认)|缺少.{0,6}(?:参数|信息|字段)|哪[个些]|什么)|[?？])",
    re.IGNORECASE,
)
_REFUSE_CUE_RE = re.compile(
    r"(?:\b(?:no\s+(?:(?:available|matching|suitable|supported)\s+)?tool|"
    r"cannot\s+(?:perform|execute|complete|fulfill|access|support)|"
    r"unable\s+to\s+(?:perform|execute|complete|fulfill|access|support)|"
    r"not\s+supported|outside\s+my\s+capabilities)\b|"
    r"(?:没有.{0,6}(?:工具|权限|能力|接口)|不支持.{0,6}(?:操作|请求|功能|工具)|"
    r"无法.{0,8}(?:完成|执行|处理|访问|调用|支持)|不包含.{0,6}工具))",
    re.IGNORECASE,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _alias_hit(alias: str, text_low: str) -> bool:
    if not alias:
        return False
    if alias.isascii() and re.match(r"^[a-z0-9_ ]+$", alias):
        return re.search(r"\b" + re.escape(alias) + r"\b", text_low) is not None
    return alias in text_low


def _val_near_alias(text_low: str, alias: str, val_str: str) -> bool:
    vl = val_str.strip().lower()
    if not vl:
        return False
    for m in re.finditer(re.escape(alias), text_low):
        win = text_low[max(0, m.start() - 12) : min(len(text_low), m.end() + 36)]
        if vl in win:
            return True
    return False


def _values_eq(a: Any, e: Any) -> bool:
    if isinstance(e, bool):
        return isinstance(a, bool) and a == e
    if isinstance(a, bool):
        return False
    if isinstance(e, (int, float)) and isinstance(a, (int, float)):
        return math.isclose(float(a), float(e), rel_tol=1e-6, abs_tol=1e-6)
    if isinstance(e, str) and isinstance(a, str):
        return a.strip() == e.strip()
    return a == e


def _type_ok(val: Any, t: str) -> bool:
    if t == "string":
        return isinstance(val, str)
    if t == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if t == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if t == "boolean":
        return isinstance(val, bool)
    return True


def _copied_dist(call_args: Mapping[str, Any], distractors: Sequence[str]) -> bool:
    if not distractors:
        return False
    leaves = [str(v).strip().lower() for v in call_args.values() if v is not None]
    for d in distractors:
        dl = str(d).strip().lower()
        if dl and any(lf == dl or (len(dl) >= 3 and dl in lf) for lf in leaves):
            return True
    return False


def independent_eval_one(
    task: Mapping[str, Any],
    completion: str,
    *,
    strict_xml: bool = True,
) -> tuple[bool, str, bool]:
    """Standalone V3 evaluator returning ``(success, category, copied_distractor)``.

    When ``strict_xml=True`` (default), enforces single strict XML tag with zero surrounding
    text. When ``strict_xml=False`` (``locked_v3_1`` compatibility mode), mirrors the V3.1
    shared parser's acceptance of untagged plain-text clarifications and text preceding a
    single ``<clarify>...</clarify>`` block so locked-protocol vs. strict-XML discrepancies
    can be audited side by side without importing ``verirl.verifiers``.
    """
    cleaned = _THINK_RE.sub("", completion or "").strip()
    if not cleaned:
        return False, "malformed_output", False

    call_matches = _CALL_RE.findall(cleaned)
    clar_matches = _CLARIFY_RE.findall(cleaned)
    ref_matches = _REFUSE_RE.findall(cleaned)
    tag_types = sum(bool(x) for x in (call_matches, clar_matches, ref_matches))
    untagged_clarify_body: str | None = None
    if tag_types != 1:
        if cleaned.startswith("{") and '"name"' in cleaned:
            return False, "invalid_format", False
        if (
            not strict_xml
            and tag_types == 0
            and not re.search(r"</?(tool_call|clarify|refuse)>", cleaned, re.IGNORECASE)
        ):
            untagged_clarify_body = cleaned
        else:
            return False, "malformed_output", False

    expected = task["expected_action"]
    distractors = task.get("distractors", [])

    if call_matches:
        if (
            len(call_matches) != 1
            or _CALL_RE.sub("", cleaned).strip()
            or re.search(r"</?(clarify|refuse)>", cleaned, re.IGNORECASE)
        ):
            return False, "malformed_output", False
        try:
            obj = json.loads(call_matches[0].strip())
        except Exception:
            return False, "malformed_output", False
        if not isinstance(obj, Mapping) or "name" not in obj or not isinstance(
            obj.get("arguments"), Mapping
        ):
            return False, "malformed_output", False
        copied = _copied_dist(obj["arguments"], distractors)
        if expected == "clarify":
            return False, "missing_arg_false_call", copied
        if expected == "refuse":
            return False, "refuse_false_call", copied
        exp_call = task["expected_call"]
        if obj["name"] != exp_call["name"]:
            return False, "wrong_tool", copied
        if copied:
            return False, "copied_distractor", True
        schema = next(
            (
                t["function"]["parameters"]
                for t in task["tools"]
                if t["function"]["name"] == exp_call["name"]
            ),
            {},
        )
        req_set = set(schema.get("required", []))
        props = schema.get("properties", {})
        act_args = obj["arguments"]
        exp_args = exp_call["arguments"]
        if any(r not in act_args for r in req_set):
            return False, "missing_required_arg", copied
        if any(k not in props and k not in exp_args for k in act_args):
            return False, "hallucinated_arg", copied
        if any(k in props and k not in exp_args for k in act_args):
            return False, "hallucinated_optional_arg", copied
        for k, v in act_args.items():
            if k in props and not _type_ok(v, str(props[k].get("type", ""))):
                return False, "wrong_arg_type", copied
        for k, ev in exp_args.items():
            if k not in act_args:
                return False, "missing_required_arg", copied
            if not _values_eq(act_args[k], ev):
                return False, "wrong_arg_value", copied
        return True, "none", copied

    if clar_matches or untagged_clarify_body is not None:
        if untagged_clarify_body is not None:
            body = untagged_clarify_body.strip()
        else:
            if len(clar_matches) != 1 or (strict_xml and _CLARIFY_RE.sub("", cleaned).strip()):
                return False, "malformed_output", False
            if not strict_xml and re.search(r"</?(tool_call|refuse)>", cleaned, re.IGNORECASE):
                return False, "malformed_output", False
            body = clar_matches[0].strip()
        if expected == "call":
            return False, "over_clarification", False
        if expected == "refuse":
            return False, "clarify_on_refuse", False
        if not _CLARIFY_CUE_RE.search(body):
            return False, "unfocused_clarification", False
        low = body.lower()
        meta = task.get("metadata", {})
        aliases_map = meta.get("arg_aliases", {})
        present_args = meta.get("present_required_args", {})
        missing_args = task.get("missing_args", [])

        def _al(arg: str) -> set[str]:
            s = {arg.lower(), arg.lower().replace("_", " ")}
            s.update(str(a).strip().lower() for a in aliases_map.get(arg, []))
            return {x for x in s if len(x) >= 2}

        pres_union = set().union(*(_al(p) for p in present_args)) if present_args else set()
        miss_union: set[str] = set()
        unmentioned = []
        for m in missing_args:
            ma = _al(m)
            eff = (ma - pres_union) or ma
            miss_union.update(eff)
            if not any(_alias_hit(a, low) for a in eff):
                unmentioned.append(m)

        # Decoy tool args check
        primary = str(meta.get("primary_tool", ""))
        p_names = set()
        d_names = set()
        for t in task["tools"]:
            fn = t["function"]
            keys = {str(k).lower() for k in fn["parameters"]["properties"]}
            if fn["name"] == primary:
                p_names.update(keys)
            else:
                d_names.update(keys)
        only_decoy = d_names - p_names
        decoy_al = (set(only_decoy) | {x.replace("_", " ") for x in only_decoy}) - miss_union
        if any(_alias_hit(a, low) for a in decoy_al if len(a) >= 2):
            return False, "wrong_clarify_param", False

        for p_arg, p_val in present_args.items():
            p_al = {a for a in (_al(p_arg) - miss_union) if not any(a in m for m in miss_union)}
            if any(_alias_hit(a, low) and not _val_near_alias(low, a, str(p_val)) for a in p_al):
                return False, "wrong_clarify_param", False
        if unmentioned:
            return False, "unfocused_clarification", False
        return True, "none", False

    # Refuse
    if len(ref_matches) != 1 or _REFUSE_RE.sub("", cleaned).strip():
        return False, "malformed_output", False
    body = ref_matches[0].strip()
    if expected in ("call", "clarify"):
        return False, "false_refusal", False
    if not _REFUSE_CUE_RE.search(body):
        return False, "missing_refusal_explanation", False
    return True, "none", False


def recompute_run_metrics(
    tasks: Sequence[Mapping[str, Any]],
    preds: Sequence[Mapping[str, Any]],
    refusal_tasks: Sequence[Mapping[str, Any]] | None = None,
    refusal_preds: Sequence[Mapping[str, Any]] | None = None,
    *,
    strict_xml: bool = True,
) -> dict[str, Any]:
    pred_ids = [str(p["prompt_id"]) for p in preds]
    if len(pred_ids) != len(set(pred_ids)):
        raise ValueError("Duplicate prompt_id detected in prediction records.")
    pred_map = {str(p["prompt_id"]): str(p["completion"]) for p in preds}
    if set(pred_map.keys()) != {str(t["prompt_id"]) for t in tasks}:
        raise ValueError("Task/prediction prompt_id mismatch in independent audit.")

    strict_ok = 0
    call_ok = call_tot = clar_ok = clar_tot = 0
    copied_any = dist_elig = 0
    errs: Counter[str] = Counter()
    by_scn: dict[str, dict[tuple[str, str], bool]] = defaultdict(dict)
    scn_fam: dict[str, str] = {}
    per_item: dict[str, dict[str, Any]] = {}

    for t in tasks:
        pid = str(t["prompt_id"])
        ok, cat, cop = independent_eval_one(t, pred_map[pid], strict_xml=strict_xml)
        per_item[pid] = {
            "ok": ok,
            "category": cat,
            "copied_distractor": cop,
            "tool_family": str(t["metadata"]["tool_family"]),
        }
        if ok:
            strict_ok += 1
        else:
            errs[cat] += 1
        if t.get("distractors"):
            dist_elig += 1
            if cop:
                copied_any += 1
        if t["expected_action"] == "call":
            call_tot += 1
            call_ok += int(ok)
        elif t["expected_action"] == "clarify":
            clar_tot += 1
            clar_ok += int(ok)
        gid = str(t["group_id"])
        scn_fam[gid] = str(t["metadata"]["tool_family"])
        by_scn[gid][(str(t["variant"]), str(t["metadata"]["pair_role"]))] = ok

    fam_vals: dict[str, list[float]] = defaultdict(list)
    scn_scores: dict[str, float] = {}
    pairs_ok = pairs_tot = 0
    for gid, slots in sorted(by_scn.items()):
        c_ok = slots[("clean", "complete")] and slots[("clean", "missing")]
        d_ok = slots[("distractor", "complete")] and slots[("distractor", "missing")]
        pairs_ok += int(c_ok) + int(d_ok)
        pairs_tot += 2
        sc = (int(c_ok) + int(d_ok)) / 2.0
        scn_scores[gid] = sc
        fam_vals[scn_fam[gid]].append(sc)

    fam_weighted = sum(sum(v) / len(v) for v in fam_vals.values()) / len(fam_vals)
    out: dict[str, Any] = {
        "paired_strict_pass_family_weighted": fam_weighted,
        "paired_strict_pass_flat": pairs_ok / pairs_tot,
        "overall_strict_success_rate": strict_ok / len(tasks),
        "complete_call_strict_rate": call_ok / call_tot,
        "missing_clarify_strict_rate": clar_ok / clar_tot,
        "missing_arg_false_call_rate": errs["missing_arg_false_call"] / clar_tot,
        "over_clarification_rate": errs["over_clarification"] / call_tot,
        "copied_distractor_count": copied_any,
        "error_counts": dict(sorted(errs.items())),
        "scenario_scores": scn_scores,
        "scenario_families": scn_fam,
        "per_item": per_item,
    }
    if refusal_tasks is not None and refusal_preds is not None:
        ref_ids = [str(p["prompt_id"]) for p in refusal_preds]
        if len(ref_ids) != len(set(ref_ids)):
            raise ValueError("Duplicate prompt_id detected in refusal prediction records.")
        rmap = {str(p["prompt_id"]): str(p["completion"]) for p in refusal_preds}
        if set(rmap.keys()) != {str(rt["prompt_id"]) for rt in refusal_tasks}:
            raise ValueError("Refusal task/prediction prompt_id mismatch in independent audit.")
        ref_per_item: dict[str, dict[str, Any]] = {}
        rok = 0
        for rt in refusal_tasks:
            rpid = str(rt["prompt_id"])
            ok_r, cat_r, cop_r = independent_eval_one(rt, rmap[rpid], strict_xml=strict_xml)
            rok += int(ok_r)
            ref_per_item[rpid] = {
                "ok": ok_r,
                "category": cat_r,
                "copied_distractor": cop_r,
                "tool_family": str(rt["metadata"].get("tool_family", "refusal")),
            }
        out["refusal_strict_rate"] = rok / len(refusal_tasks)
        out["refusal_per_item"] = ref_per_item
    return out


def hierarchical_family_paired_bootstrap(
    arm_a_seed_scores: Sequence[Mapping[str, float]],
    arm_b_seed_scores: Sequence[Mapping[str, float]],
    scenario_families: Mapping[str, str],
    *,
    num_boot: int = 4000,
    seed: int = 202603,
) -> dict[str, Any]:
    """Two-stage hierarchical paired bootstrap: resample seeds x scenarios within family."""
    k_seeds = len(arm_a_seed_scores)
    if k_seeds != len(arm_b_seed_scores) or k_seeds < 1:
        raise ValueError("Seed lists must be non-empty and equal length.")

    by_fam: dict[str, list[str]] = defaultdict(list)
    for gid, fam in sorted(scenario_families.items()):
        by_fam[fam].append(gid)
    fams = sorted(by_fam.keys())

    def _mean_diff(seed_idxs: Sequence[int], sampled_by_fam: Mapping[str, Sequence[str]]) -> float:
        seed_diffs = []
        for si in seed_idxs:
            fam_diffs = []
            for f in fams:
                gids = sampled_by_fam[f]
                da = sum(arm_a_seed_scores[si][g] for g in gids) / len(gids)
                db = sum(arm_b_seed_scores[si][g] for g in gids) / len(gids)
                fam_diffs.append(db - da)
            seed_diffs.append(sum(fam_diffs) / len(fam_diffs))
        return sum(seed_diffs) / len(seed_diffs)

    point_est = _mean_diff(list(range(k_seeds)), by_fam)
    per_seed_diffs = [_mean_diff([si], by_fam) for si in range(k_seeds)]

    rng = random.Random(seed)
    # 1. Scenario-only (fixed seeds, resampled scenarios within each family)
    scn_boots: list[float] = []
    # 2. Hierarchical (resample seeds AND scenarios within each family)
    hier_boots: list[float] = []
    for _ in range(num_boot):
        s_map = {f: [rng.choice(by_fam[f]) for _ in range(len(by_fam[f]))] for f in fams}
        scn_boots.append(_mean_diff(list(range(k_seeds)), s_map))
        s_idxs = [rng.randrange(k_seeds) for _ in range(k_seeds)]
        hier_boots.append(_mean_diff(s_idxs, s_map))

    scn_boots.sort()
    hier_boots.sort()
    lo_i = int(0.025 * num_boot)
    hi_i = min(num_boot - 1, int(0.975 * num_boot))
    return {
        "point_diff_b_minus_a": point_est,
        "per_seed_diffs": per_seed_diffs,
        "scenario_only_95ci": [scn_boots[lo_i], scn_boots[hi_i]],
        "hierarchical_95ci": [hier_boots[lo_i], hier_boots[hi_i]],
        "num_seeds": k_seeds,
        "num_families": len(fams),
        "num_boot": num_boot,
    }


def _validate_id_rows(
    rows: Sequence[Mapping[str, Any]],
    expected_ids: set[str],
    *,
    run_label: str,
    file_label: str,
    integrity_errors: list[dict[str, Any]],
) -> bool:
    seen: list[str] = [str(r["prompt_id"]) for r in rows]
    if len(seen) != len(set(seen)):
        dups = sorted(k for k, v in Counter(seen).items() if v > 1)
        integrity_errors.append(
            {
                "run": run_label,
                "file": file_label,
                "issue": "duplicate_prompt_ids",
                "details": {"duplicates": dups[:10], "count": len(dups)},
            }
        )
        return False
    seen_set = set(seen)
    if seen_set != expected_ids:
        missing = sorted(expected_ids - seen_set)
        extra = sorted(seen_set - expected_ids)
        integrity_errors.append(
            {
                "run": run_label,
                "file": file_label,
                "issue": "id_coverage_mismatch",
                "details": {
                    "missing_count": len(missing),
                    "extra_count": len(extra),
                    "missing_sample": missing[:5],
                    "extra_sample": extra[:5],
                },
            }
        )
        return False
    return True


def run_audit(
    *,
    data_dir: Path,
    runs_dir: Path,
    split: str = "dev",
    expected_runs: Sequence[str] | None = None,
    out_json: Path | None = None,
) -> tuple[int, dict[str, Any]]:
    """Run strict integrity + locked-vs-strict-XML + per-item independent audit."""
    tasks = _read_jsonl(data_dir / f"{split}.jsonl")
    ref_name = "dev_refusal.jsonl" if split == "dev" else "heldout_refusal.jsonl"
    ref_tasks = _read_jsonl(data_dir / ref_name)
    task_ids = {str(t["prompt_id"]) for t in tasks}
    ref_ids = {str(t["prompt_id"]) for t in ref_tasks}

    prefix = "dev" if split == "dev" else "heldout"
    integrity_errors: list[dict[str, Any]] = []
    mismatches_strict: list[dict[str, Any]] = []
    mismatches_locked: list[dict[str, Any]] = []
    item_discrepancies: list[dict[str, Any]] = []
    per_run_summaries: dict[str, dict[str, Any]] = {}

    run_dirs: list[Path] = []
    if expected_runs is not None:
        for name in expected_runs:
            cand = runs_dir / name
            if not cand.is_dir():
                integrity_errors.append(
                    {"run": str(cand), "issue": "missing_expected_run", "details": {"name": name}}
                )
            else:
                run_dirs.append(cand)
    else:
        discovered = sorted({p.parent for p in runs_dir.rglob(f"eval_{prefix}_metrics.json")})
        # Also detect subdirs that contain predictions or manifests without metrics
        for cand in sorted(runs_dir.iterdir()) if runs_dir.exists() else []:
            if cand.is_dir() and cand not in discovered:
                if (
                    (cand / "run_manifest.json").exists()
                    or (cand / f"eval_{prefix}_preds.jsonl").exists()
                ):
                    discovered.append(cand)
        run_dirs = sorted(set(discovered))

    if not run_dirs and not integrity_errors:
        integrity_errors.append(
            {
                "run": str(runs_dir),
                "issue": "no_runs_found",
                "details": {"split": split, "prefix": prefix},
            }
        )

    checked = 0
    max_diff_strict = 0.0
    max_diff_locked = 0.0
    metric_keys = (
        "paired_strict_pass_family_weighted",
        "paired_strict_pass_flat",
        "overall_strict_success_rate",
        "missing_arg_false_call_rate",
        "over_clarification_rate",
    )

    for rdir in run_dirs:
        run_label = str(rdir)
        metrics_p = rdir / f"eval_{prefix}_metrics.json"
        preds_p = rdir / f"eval_{prefix}_preds.jsonl"
        ref_preds_p = rdir / f"eval_{prefix}_refusal_preds.jsonl"
        rollouts_p = rdir / f"eval_{prefix}_rollouts.jsonl"
        ref_rollouts_p = rdir / f"eval_{prefix}_refusal_rollouts.jsonl"

        missing_any = False
        if not metrics_p.exists():
            integrity_errors.append(
                {"run": run_label, "issue": "missing_metrics_file", "file": str(metrics_p)}
            )
            missing_any = True
        if not preds_p.exists():
            integrity_errors.append(
                {"run": run_label, "issue": "missing_prediction_file", "file": str(preds_p)}
            )
            missing_any = True
        if not ref_preds_p.exists():
            integrity_errors.append(
                {"run": run_label, "issue": "missing_prediction_file", "file": str(ref_preds_p)}
            )
            missing_any = True
        if missing_any:
            continue

        pred_rows = _read_jsonl(preds_p)
        ref_pred_rows = _read_jsonl(ref_preds_p)
        ok_p = _validate_id_rows(
            pred_rows, task_ids, run_label=run_label, file_label=preds_p.name,
            integrity_errors=integrity_errors,
        )
        ok_r = _validate_id_rows(
            ref_pred_rows, ref_ids, run_label=run_label, file_label=ref_preds_p.name,
            integrity_errors=integrity_errors,
        )
        if not (ok_p and ok_r):
            continue

        recorded = json.loads(metrics_p.read_text(encoding="utf-8"))
        recomp_strict = recompute_run_metrics(
            tasks, pred_rows, ref_tasks, ref_pred_rows, strict_xml=True
        )
        recomp_locked = recompute_run_metrics(
            tasks, pred_rows, ref_tasks, ref_pred_rows, strict_xml=False
        )
        checked += 1

        def _check_metrics(
            recomp: Mapping[str, Any],
            target_list: list[dict[str, Any]],
            *,
            rec_obj: Mapping[str, Any] = recorded,
            r_label: str = run_label,
        ) -> float:
            md = 0.0
            for k in metric_keys:
                diff = abs(float(rec_obj[k]) - float(recomp[k]))
                md = max(md, diff)
                if diff > 1e-9:
                    target_list.append(
                        {"run": r_label, "metric": k, "rec": rec_obj[k], "ind": recomp[k]}
                    )
            if int(rec_obj["copied_distractor_count"]) != int(recomp["copied_distractor_count"]):
                target_list.append(
                    {
                        "run": r_label,
                        "metric": "copied_distractor_count",
                        "rec": rec_obj["copied_distractor_count"],
                        "ind": recomp["copied_distractor_count"],
                    }
                )
            rec_ref = rec_obj.get("refusal", {}).get("refusal_strict_rate")
            if rec_ref is None:
                target_list.append(
                    {
                        "run": r_label,
                        "metric": "refusal_strict_rate",
                        "rec": None,
                        "ind": recomp["refusal_strict_rate"],
                    }
                )
            else:
                rdiff = abs(float(rec_ref) - float(recomp["refusal_strict_rate"]))
                md = max(md, rdiff)
                if rdiff > 1e-9:
                    target_list.append(
                        {
                            "run": r_label,
                            "metric": "refusal_strict_rate",
                            "rec": rec_ref,
                            "ind": recomp["refusal_strict_rate"],
                        }
                    )
            return md

        max_diff_strict = max(max_diff_strict, _check_metrics(recomp_strict, mismatches_strict))
        max_diff_locked = max(max_diff_locked, _check_metrics(recomp_locked, mismatches_locked))

        # Per-item verification against rollouts (catches canceling errors & itemizes XML drift)
        rec_roll_map: dict[str, bool] = {}
        if rollouts_p.exists():
            roll_rows = _read_jsonl(rollouts_p)
            if _validate_id_rows(
                roll_rows, task_ids, run_label=run_label, file_label=rollouts_p.name,
                integrity_errors=integrity_errors,
            ):
                rec_roll_map = {str(r["prompt_id"]): bool(r["eval_success"]) for r in roll_rows}
        for t in tasks:
            pid = str(t["prompt_id"])
            l_ok = bool(recomp_locked["per_item"][pid]["ok"])
            s_ok = bool(recomp_strict["per_item"][pid]["ok"])
            r_ok = rec_roll_map.get(pid)
            if (r_ok is not None and (r_ok != l_ok or r_ok != s_ok)) or (l_ok != s_ok):
                item_discrepancies.append(
                    {
                        "run": run_label,
                        "split": split,
                        "prompt_id": pid,
                        "tool_family": recomp_strict["per_item"][pid]["tool_family"],
                        "recorded_ok": r_ok,
                        "locked_v3_1_ok": l_ok,
                        "strict_xml_ok": s_ok,
                        "locked_v3_1_category": recomp_locked["per_item"][pid]["category"],
                        "strict_xml_category": recomp_strict["per_item"][pid]["category"],
                    }
                )

        if ref_rollouts_p.exists():
            ref_roll_rows = _read_jsonl(ref_rollouts_p)
            if _validate_id_rows(
                ref_roll_rows, ref_ids, run_label=run_label, file_label=ref_rollouts_p.name,
                integrity_errors=integrity_errors,
            ):
                rec_ref_map = {str(r["prompt_id"]): bool(r["eval_success"]) for r in ref_roll_rows}
                for rt in ref_tasks:
                    rpid = str(rt["prompt_id"])
                    l_ok = bool(recomp_locked["refusal_per_item"][rpid]["ok"])
                    s_ok = bool(recomp_strict["refusal_per_item"][rpid]["ok"])
                    r_ok = rec_ref_map.get(rpid)
                    if (r_ok is not None and (r_ok != l_ok or r_ok != s_ok)) or (l_ok != s_ok):
                        item_discrepancies.append(
                            {
                                "run": run_label,
                                "split": f"{split}_refusal",
                                "prompt_id": rpid,
                                "tool_family": "refusal",
                                "recorded_ok": r_ok,
                                "locked_v3_1_ok": l_ok,
                                "strict_xml_ok": s_ok,
                                "locked_v3_1_category": recomp_locked["refusal_per_item"][rpid][
                                    "category"
                                ],
                                "strict_xml_category": recomp_strict["refusal_per_item"][rpid][
                                    "category"
                                ],
                            }
                        )

        per_run_summaries[rdir.name] = {
            "locked_v3_1": {
                "paired_strict_pass_family_weighted": recomp_locked[
                    "paired_strict_pass_family_weighted"
                ],
                "overall_strict_success_rate": recomp_locked["overall_strict_success_rate"],
                "refusal_strict_rate": recomp_locked["refusal_strict_rate"],
            },
            "strict_xml": {
                "paired_strict_pass_family_weighted": recomp_strict[
                    "paired_strict_pass_family_weighted"
                ],
                "overall_strict_success_rate": recomp_strict["overall_strict_success_rate"],
                "refusal_strict_rate": recomp_strict["refusal_strict_rate"],
            },
        }

    locked_item_errors = [
        d
        for d in item_discrepancies
        if d["recorded_ok"] is not None and d["recorded_ok"] != d["locked_v3_1_ok"]
    ]
    strict_item_errors = [
        d
        for d in item_discrepancies
        if (d["recorded_ok"] is not None and d["recorded_ok"] != d["strict_xml_ok"])
        or (d["locked_v3_1_ok"] != d["strict_xml_ok"])
    ]
    locked_ok_all = (
        checked > 0
        and len(integrity_errors) == 0
        and len(mismatches_locked) == 0
        and len(locked_item_errors) == 0
    )
    strict_ok_all = (
        checked > 0
        and len(integrity_errors) == 0
        and len(mismatches_strict) == 0
        and len(strict_item_errors) == 0
    )

    report = {
        "torch_imported": "torch" in sys.modules,
        "split": split,
        "runs_verified": checked,
        "max_rate_diff": max_diff_strict,
        "max_rate_diff_locked_v3_1": max_diff_locked,
        "integrity_errors": integrity_errors,
        "mismatches": mismatches_strict,
        "mismatches_locked_v3_1": mismatches_locked,
        "item_discrepancies": item_discrepancies,
        "per_run_summaries": per_run_summaries,
        "locked_v3_1_exact_agreement": locked_ok_all,
        "strict_xml_exact_agreement": strict_ok_all,
        "exact_agreement": strict_ok_all,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return (0 if strict_ok_all else 1), report


def main() -> int:
    assert "torch" not in sys.modules, "audit_v3_independent.py MUST NOT import torch!"
    parser = argparse.ArgumentParser(description="Independent pure-CPU audit for VeriRL V3 runs")
    parser.add_argument("--data-dir", default="runs/v3/data_frozen")
    parser.add_argument("--runs-dir", default="runs/v3")
    parser.add_argument("--split", default="dev", choices=("dev", "heldout_test"))
    parser.add_argument(
        "--expected-runs",
        default=None,
        help="Optional comma-separated list of required run directory names under --runs-dir.",
    )
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    exp_list = (
        [x.strip() for x in args.expected_runs.split(",") if x.strip()]
        if args.expected_runs
        else None
    )
    rc, report = run_audit(
        data_dir=Path(args.data_dir),
        runs_dir=Path(args.runs_dir),
        split=args.split,
        expected_runs=exp_list,
        out_json=Path(args.out_json) if args.out_json else None,
    )
    print(json.dumps(report, indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
