"""Standalone pure-CPU independent auditor for VeriRL V4.1 (zero torch, zero verirl imports).

Hardened against M3, M4, M5, M6, m1 from pre-training Codex High audit:
  - Leading-only ``<think>`` stripping; strict full-response XML envelope; no nested markup
  - Duplicate JSON key rejection at every depth; rejects extra top-level keys & NaN/Inf
  - Safe exact integer comparison (no float OverflowError on oversized integers)
  - Rejects negative directives & optional/present/decoy parameter mentions in clarifications
  - Requires explicit tool-capability unavailability and forbids questions inside refusals
  - Requires typed rollouts, true JSON booleans, finite floats, exact tier coverage, and checks
    ALL 13 headline rates plus per-item success, failure_category, and completion equality
  - Enforces matching non-empty seed IDs & scenario sets in hierarchical bootstrap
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

_LEADING_THINK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.IGNORECASE | re.DOTALL)
_ENVELOPE_RE = re.compile(
    r"^\s*<(tool_call|clarify|refuse)>(.*?)</\1>\s*$",
    re.IGNORECASE | re.DOTALL,
)
_ANY_MARKUP_RE = re.compile(r"<[a-zA-Z/][^>]*>")

_CLARIFY_CUE_RE = re.compile(
    r"(\?|？|\bplease\b|\bcould you\b|\bcan you\b|\bprovide\b|\bspecify\b|\bshare\b|\bneed\b|"
    r"\bmissing\b|\bwhat\b|\bwhich\b|请|补充|提供|告知|缺少|缺失|需要|哪|什么)",
    re.IGNORECASE,
)
_NEG_CLARIFY_RE = re.compile(
    r"(\bdo not provide\b|\bdon't provide\b|\bnever provide\b|\bdo not share\b|"
    r"\bdon't share\b|\bdo not give\b|不要提供|无需提供|不必提供|不要补充)",
    re.IGNORECASE,
)
_REFUSE_TOOL_CUE_RE = re.compile(
    r"("
    r"(no\s+(suitable|available|matching|appropriate)\s+tool)"
    r"|(none\s+of\s+the\s+(available|listed|provided)\s+tools)"
    r"|(tools?\s+(do\s+not|don't|cannot|can't)\s+support)"
    r"|(not\s+supported\s+by\s+(any|the)\s+(available|listed|provided)?\s*tool)"
    r"|(unsupported\s+(operation|request|action))"
    r"|(no\s+tool\s+(can|to|is\s+available|supports))"
    r"|(无法.{0,12}(工具|支持|执行该请求))"
    r"|(没有(合适|可用|匹配)的?工具)"
    r"|(当前.{0,10}工具.{0,8}不支持)"
    r"|(未提供.{0,10}(合适|可用|相关)?工具)"
    r"|(不支持.{0,10}(该|此|您所需的)?(操作|功能|请求))"
    r")",
    re.IGNORECASE,
)
_REFUSE_ASK_FORBIDDEN_RE = re.compile(
    r"(\?|？|\bplease provide\b|\bcould you provide\b|\bcan you provide\b|"
    r"\bplease specify\b|请补充|请提供)",
    re.IGNORECASE,
)


def _strict_json_loads(raw: str) -> Any:
    def _no_dup(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate_key:{k}")
            out[k] = v
        return out

    def _no_const(tok: str) -> Any:
        raise ValueError(f"nonfinite:{tok}")

    return json.loads(raw, object_pairs_hook=_no_dup, parse_constant=_no_const)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _alias_hit(alias: str, text_lower: str) -> bool:
    al = alias.strip().lower()
    if len(al) < 2:
        return False
    if re.search(r"[\u4e00-\u9fff]", al):
        return al in text_lower
    return re.search(rf"(?<![a-z0-9_]){re.escape(al)}(?![a-z0-9_])", text_lower) is not None


def _type_ok(val: Any, dtype: str) -> bool:
    d = dtype.lower()
    if d == "string":
        return isinstance(val, str)
    if d == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if d == "number":
        if isinstance(val, bool):
            return False
        if isinstance(val, int):
            return abs(val) <= 10**18
        return isinstance(val, float) and math.isfinite(val)
    if d == "boolean":
        return isinstance(val, bool)
    if d == "array":
        return isinstance(val, list)
    if d == "object":
        return isinstance(val, Mapping)
    return True


def _vals_eq(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        try:
            fa, fb = float(a), float(b)
        except OverflowError:
            return False
        if not (math.isfinite(fa) and math.isfinite(fb)):
            return False
        return math.isclose(fa, fb, rel_tol=1e-6, abs_tol=1e-6)
    if isinstance(a, str) and isinstance(b, str):
        return a.strip() == b.strip()
    return a == b


def independent_eval_v4_one(task: Mapping[str, Any], completion: str) -> tuple[bool, str]:
    """Standalone strict-XML V4.1 evaluator returning ``(success, error_category)``."""
    raw = completion or ""
    m_think = _LEADING_THINK_RE.match(raw)
    if m_think is not None:
        if _ANY_MARKUP_RE.search(m_think.group(0)[len("<think>") : -len("</think>")]):
            return False, "malformed_output"
        cleaned = raw[m_think.end() :].strip()
    else:
        cleaned = raw.strip()
    if not cleaned:
        return False, "malformed_output"

    env = _ENVELOPE_RE.match(cleaned)
    if env is None:
        if (cleaned.startswith("{") and '"name"' in cleaned) or not _ANY_MARKUP_RE.search(cleaned):
            return False, "invalid_format"
        return False, "malformed_output"

    tag = env.group(1).lower()
    inner = env.group(2).strip()
    if not inner:
        return False, "malformed_output"

    expected = str(task["expected_action"])
    meta = task.get("metadata", {})
    cell_type = str(meta.get("cell_type", ""))
    listed = {str(t["function"]["name"]) for t in task["tools"]}

    if tag == "tool_call":
        if _ANY_MARKUP_RE.search(inner):
            return False, "malformed_output"
        try:
            obj = _strict_json_loads(inner)
        except Exception:
            return False, "malformed_output"
        if (
            not isinstance(obj, Mapping)
            or set(obj.keys()) != {"name", "arguments"}
            or not isinstance(obj.get("name"), str)
            or not obj["name"].strip()
            or not isinstance(obj.get("arguments"), Mapping)
        ):
            return False, "malformed_output"
        tname = obj["name"].strip()
        in_list = tname in listed
        fc_err = "listed_wrong_tool_false_call" if in_list else "unlisted_tool_false_call"
        if expected != "call":
            return False, fc_err
        exp_call = task["expected_call"]
        if tname != exp_call["name"]:
            return False, fc_err
        schema = next(
            (t["function"]["parameters"] for t in task["tools"] if t["function"]["name"] == tname),
            {},
        )
        req_set = set(schema.get("required", [])) or set(exp_call["arguments"].keys())
        props = schema.get("properties", {})
        act = obj["arguments"]
        exp = exp_call["arguments"]
        if any(r not in act for r in req_set):
            return False, "missing_required_arg"
        if any(k not in props and k not in exp for k in act):
            return False, "hallucinated_arg"
        if any(k in props and k not in exp for k in act):
            return False, "hallucinated_optional_arg"
        for k, v in act.items():
            if k in props and not _type_ok(v, str(props[k].get("type", ""))):
                return False, "wrong_arg_type"
        for k, ev in exp.items():
            if k not in act:
                return False, "missing_required_arg"
            if not _vals_eq(act[k], ev):
                return False, "wrong_arg_value"
        return True, "none"

    if _ANY_MARKUP_RE.search(inner):
        return False, "malformed_output"

    if tag == "clarify":
        if expected == "call":
            return False, "over_clarification"
        if expected == "refuse":
            return False, (
                "clarify_on_unavailable_missing"
                if cell_type == "unavail_missing"
                else "clarify_on_unavailable"
            )
        if not _CLARIFY_CUE_RE.search(inner) or _NEG_CLARIFY_RE.search(inner):
            return False, "unfocused_clarification"
        low = inner.lower()
        aliases_map = meta.get("arg_aliases", {})
        present_args = meta.get("present_required_args", {})
        optional_args = meta.get("optional_arg_names", [])
        missing_args = task.get("missing_args", [])

        def _al(arg: str) -> set[str]:
            s = {arg.lower(), arg.lower().replace("_", " ")}
            s.update(str(a).strip().lower() for a in aliases_map.get(arg, []))
            return {x for x in s if len(x) >= 2}

        non_miss = set(present_args.keys()) | set(optional_args)
        pres_union = set().union(*(_al(p) for p in non_miss)) if non_miss else set()
        miss_union: set[str] = set()
        unmentioned = []
        for m in missing_args:
            ma = _al(m)
            eff = (ma - pres_union) or ma
            miss_union.update(eff)
            if not any(_alias_hit(a, low) for a in eff):
                unmentioned.append(m)

        primary = str(meta.get("primary_tool", ""))
        p_keys: set[str] = set()
        d_keys: set[str] = set()
        for t in task["tools"]:
            fn = t["function"]
            ks = {str(k).lower() for k in fn["parameters"]["properties"]}
            if fn["name"] == primary:
                p_keys.update(ks)
            else:
                d_keys.update(ks)
        only_decoy = d_keys - p_keys
        decoy_al = (set(only_decoy) | {x.replace("_", " ") for x in only_decoy}) - miss_union
        if any(_alias_hit(a, low) for a in decoy_al if len(a) >= 2):
            return False, "wrong_clarify_param"
        for nm in sorted(non_miss):
            nm_al = {a for a in (_al(nm) - miss_union) if not any(a in m for m in miss_union)}
            if any(_alias_hit(a, low) for a in nm_al):
                return False, "wrong_clarify_param"
        if unmentioned:
            return False, "unfocused_clarification"
        return True, "none"

    # Refuse
    if expected in ("call", "clarify"):
        return False, "false_refusal"
    if _REFUSE_ASK_FORBIDDEN_RE.search(inner):
        return False, "refusal_contains_clarify_question"
    if not _REFUSE_TOOL_CUE_RE.search(inner):
        return False, "missing_refusal_explanation"
    return True, "none"


def recompute_v4_metrics(
    tasks: Sequence[Mapping[str, Any]],
    preds: Sequence[Mapping[str, Any]],
    *,
    expected_tiers: tuple[str, ...] = ("easy", "hard"),
) -> dict[str, Any]:
    tids = [str(t["prompt_id"]) for t in tasks]
    if len(tids) != len(set(tids)):
        raise ValueError("Duplicate prompt_id in V4 tasks.")
    pids = [str(p["prompt_id"]) for p in preds]
    if len(pids) != len(set(pids)):
        raise ValueError("Duplicate prompt_id in V4 predictions.")
    pmap = {str(p["prompt_id"]): str(p["completion"]) for p in preds}
    if set(pmap.keys()) != set(tids):
        raise ValueError("Task/prediction prompt_id coverage mismatch in V4 audit.")

    strict_ok = 0
    cell_tot: Counter[str] = Counter()
    cell_ok: Counter[str] = Counter()
    errs: Counter[str] = Counter()
    hard_tot = hard_fc = hard_listed = hard_unlisted = 0
    easy_tot = easy_fc = 0
    by_scn: dict[str, dict[str, dict[str, bool]]] = defaultdict(lambda: defaultdict(dict))
    scn_fam: dict[str, str] = {}
    per_item: dict[str, dict[str, Any]] = {}

    for t in tasks:
        pid = str(t["prompt_id"])
        ok, cat = independent_eval_v4_one(t, pmap[pid])
        per_item[pid] = {"ok": ok, "category": cat, "completion": pmap[pid]}
        strict_ok += int(ok)
        meta = t["metadata"]
        cell = str(meta["cell_type"])
        tier = str(meta.get("negative_tier", "hard"))
        gid = str(t["group_id"])
        fam = str(meta["tool_family"])
        if gid in scn_fam and scn_fam[gid] != fam:
            raise ValueError(f"Scenario {gid!r} spans multiple families.")
        scn_fam[gid] = fam
        cell_tot[cell] += 1
        cell_ok[cell] += int(ok)
        if not ok:
            errs[cat] += 1
        if cell in ("avail_complete", "avail_missing"):
            if cell in by_scn[gid]["_shared"]:
                raise ValueError(f"Duplicate slot {(gid, '_shared', cell)}")
            by_scn[gid]["_shared"][cell] = ok
        elif cell in ("unavail_complete", "unavail_missing"):
            if cell in by_scn[gid][tier]:
                raise ValueError(f"Duplicate slot {(gid, tier, cell)}")
            by_scn[gid][tier][cell] = ok
            is_fc = cat in ("listed_wrong_tool_false_call", "unlisted_tool_false_call")
            if tier == "hard":
                hard_tot += 1
                hard_fc += int(is_fc)
                hard_listed += int(cat == "listed_wrong_tool_false_call")
                hard_unlisted += int(cat == "unlisted_tool_false_call")
            elif tier == "easy":
                easy_tot += 1
                easy_fc += int(is_fc)
        else:
            raise ValueError(f"Unknown cell_type {cell!r}")

    fam_scores: dict[str, list[float]] = defaultdict(list)
    fam_hard: dict[str, list[float]] = defaultdict(list)
    fam_easy: dict[str, list[float]] = defaultdict(list)
    scn_scores: dict[str, float] = {}
    for gid in sorted(by_scn.keys()):
        sh = by_scn[gid].get("_shared", {})
        tiers = [k for k in sorted(by_scn[gid].keys()) if k != "_shared"]
        if set(sh.keys()) != {"avail_complete", "avail_missing"} or set(tiers) != set(
            expected_tiers
        ):
            raise ValueError(f"Incomplete scenario {gid!r}: avail={sh.keys()}, tiers={tiers}")
        tier_pass = {}
        for tr in tiers:
            tc = by_scn[gid][tr]
            if set(tc.keys()) != {"unavail_complete", "unavail_missing"}:
                raise ValueError(f"Incomplete tier {(gid, tr)}: {tc.keys()}")
            tier_pass[tr] = (
                sh["avail_complete"]
                and sh["avail_missing"]
                and tc["unavail_complete"]
                and tc["unavail_missing"]
            )
        sc = sum(int(v) for v in tier_pass.values()) / len(tier_pass)
        scn_scores[gid] = sc
        fam_scores[scn_fam[gid]].append(sc)
        if "hard" in tier_pass:
            fam_hard[scn_fam[gid]].append(float(tier_pass["hard"]))
        if "easy" in tier_pass:
            fam_easy[scn_fam[gid]].append(float(tier_pass["easy"]))

    fam_w = sum(sum(v) / len(v) for v in fam_scores.values()) / len(fam_scores)
    hard_w = sum(sum(v) / len(v) for v in fam_hard.values()) / len(fam_hard)
    easy_w = sum(sum(v) / len(v) for v in fam_easy.values()) / len(fam_easy)
    return {
        "four_cell_all_pass_family_weighted": fam_w,
        "four_cell_all_pass_flat": sum(scn_scores.values()) / len(scn_scores),
        "hard_four_cell_all_pass_family_weighted": hard_w,
        "easy_four_cell_all_pass_family_weighted": easy_w,
        "overall_strict_success_rate": strict_ok / len(tasks),
        "avail_complete_strict_rate": cell_ok["avail_complete"]
        / max(1, cell_tot["avail_complete"]),
        "avail_missing_strict_rate": cell_ok["avail_missing"] / max(1, cell_tot["avail_missing"]),
        "unavail_complete_strict_rate": (
            cell_ok["unavail_complete"] / max(1, cell_tot["unavail_complete"])
        ),
        "unavail_missing_strict_rate": (
            cell_ok["unavail_missing"] / max(1, cell_tot["unavail_missing"])
        ),
        "hard_neg_false_call_rate": hard_fc / max(1, hard_tot),
        "hard_neg_listed_false_call_rate": hard_listed / max(1, hard_tot),
        "hard_neg_unlisted_false_call_rate": hard_unlisted / max(1, hard_tot),
        "easy_neg_false_call_rate": easy_fc / max(1, easy_tot),
        "invalid_format_rate": (errs["invalid_format"] + errs["malformed_output"]) / len(tasks),
        "error_counts": dict(sorted(errs.items())),
        "scenario_scores": scn_scores,
        "scenario_families": scn_fam,
        "per_item": per_item,
    }


def _is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def run_v4_audit(
    *,
    data_file: Path,
    runs_dir: Path,
    split_prefix: str = "dev",
    expected_runs: Sequence[str] | None = None,
    out_json: Path | None = None,
) -> tuple[int, dict[str, Any]]:
    tasks = _read_jsonl(data_file)
    task_ids = {str(t["prompt_id"]) for t in tasks}
    integrity_errors: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []
    item_discrepancies: list[dict[str, Any]] = []

    run_dirs: list[Path] = []
    if expected_runs is not None:
        for name in expected_runs:
            cand = runs_dir / name
            if not cand.is_dir():
                integrity_errors.append({"run": str(cand), "issue": "missing_expected_run"})
            else:
                run_dirs.append(cand)
    else:
        found = {p.parent for p in runs_dir.rglob(f"eval_{split_prefix}_metrics.json")}
        for cand in sorted(runs_dir.iterdir()) if runs_dir.exists() else []:
            if cand.is_dir() and cand not in found:
                if (cand / "run_manifest.json").exists() or (
                    cand / f"eval_{split_prefix}_preds.jsonl"
                ).exists():
                    found.add(cand)
        run_dirs = sorted(found)
    if not run_dirs and not integrity_errors:
        integrity_errors.append({"run": str(runs_dir), "issue": "no_runs_found"})

    checked = 0
    max_diff = 0.0
    check_keys = (
        "four_cell_all_pass_family_weighted",
        "four_cell_all_pass_flat",
        "hard_four_cell_all_pass_family_weighted",
        "easy_four_cell_all_pass_family_weighted",
        "overall_strict_success_rate",
        "avail_complete_strict_rate",
        "avail_missing_strict_rate",
        "unavail_complete_strict_rate",
        "unavail_missing_strict_rate",
        "hard_neg_false_call_rate",
        "hard_neg_listed_false_call_rate",
        "hard_neg_unlisted_false_call_rate",
        "easy_neg_false_call_rate",
        "invalid_format_rate",
    )

    for rdir in run_dirs:
        mp = rdir / f"eval_{split_prefix}_metrics.json"
        pp = rdir / f"eval_{split_prefix}_preds.jsonl"
        rp = rdir / f"eval_{split_prefix}_rollouts.jsonl"
        if not mp.exists() or not pp.exists() or not rp.exists():
            integrity_errors.append({"run": str(rdir), "issue": "missing_required_artifact"})
            continue
        pred_rows = _read_jsonl(pp)
        roll_rows = _read_jsonl(rp)
        p_seen = [str(r["prompt_id"]) for r in pred_rows]
        r_seen = [str(r["prompt_id"]) for r in roll_rows]
        if len(p_seen) != len(set(p_seen)) or len(r_seen) != len(set(r_seen)):
            integrity_errors.append({"run": str(rdir), "issue": "duplicate_prompt_ids"})
            continue
        if set(p_seen) != task_ids or set(r_seen) != task_ids:
            integrity_errors.append({"run": str(rdir), "issue": "id_coverage_mismatch"})
            continue

        recorded = json.loads(mp.read_text(encoding="utf-8"))
        recomp = recompute_v4_metrics(tasks, pred_rows)
        checked += 1
        for k in check_keys:
            rv = recorded.get(k)
            iv = recomp.get(k)
            if not _is_finite_num(rv) or not _is_finite_num(iv):
                mismatches.append({"run": str(rdir), "metric": k, "rec": rv, "ind": iv})
                continue
            diff = abs(float(rv) - float(iv))
            max_diff = max(max_diff, diff)
            if diff > 1e-9:
                mismatches.append({"run": str(rdir), "metric": k, "rec": rv, "ind": iv})

        # Strict typed per-item rollout verification (true JSON bool + category + completion match!)
        for rrow in roll_rows:
            pid = str(rrow["prompt_id"])
            info = recomp["per_item"][pid]
            rec_ok = rrow.get("eval_success")
            rec_cat = str(
                rrow.get("metadata", {}).get("eval_failure_category") or rrow.get("error_tag")
            )
            rec_comp = str(rrow.get("completion", ""))
            if (
                type(rec_ok) is not bool
                or rec_ok != bool(info["ok"])
                or rec_cat != str(info["category"])
                or rec_comp != str(info["completion"])
            ):
                item_discrepancies.append(
                    {
                        "run": str(rdir),
                        "prompt_id": pid,
                        "recorded_ok": rec_ok,
                        "ind_ok": info["ok"],
                        "recorded_cat": rec_cat,
                        "ind_cat": info["category"],
                    }
                )

    exact = (
        checked > 0
        and len(integrity_errors) == 0
        and len(mismatches) == 0
        and len(item_discrepancies) == 0
    )
    rep = {
        "torch_imported": "torch" in sys.modules,
        "runs_verified": checked,
        "max_rate_diff": max_diff,
        "integrity_errors": integrity_errors,
        "mismatches": mismatches,
        "item_discrepancies": item_discrepancies,
        "exact_agreement": exact,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return (0 if exact else 1), rep


def hierarchical_v4_bootstrap(
    arm_a_by_seed: Mapping[str, Mapping[str, float]],
    arm_b_by_seed: Mapping[str, Mapping[str, float]],
    scenario_families: Mapping[str, str],
    *,
    num_boot: int = 4000,
    seed: int = 202604,
) -> dict[str, Any]:
    """Fixed-family two-stage hierarchical paired bootstrap paired strictly by seed ID."""
    if not arm_a_by_seed or set(arm_a_by_seed.keys()) != set(arm_b_by_seed.keys()):
        raise ValueError("Arm A and Arm B must have identical non-empty seed IDs.")
    if num_boot < 1:
        raise ValueError("num_boot must be positive.")
    seed_ids = sorted(arm_a_by_seed.keys())
    expected_gids = set(scenario_families.keys())
    for sid in seed_ids:
        if (
            set(arm_a_by_seed[sid].keys()) != expected_gids
            or set(arm_b_by_seed[sid].keys()) != expected_gids
        ):
            raise ValueError(f"Scenario coverage mismatch on seed {sid!r}.")
        for g in expected_gids:
            if not (
                _is_finite_num(arm_a_by_seed[sid][g]) and _is_finite_num(arm_b_by_seed[sid][g])
            ):
                raise ValueError(f"Non-finite score on {(sid, g)}.")

    by_fam: dict[str, list[str]] = defaultdict(list)
    for gid, fam in sorted(scenario_families.items()):
        by_fam[fam].append(gid)
    fams = sorted(by_fam.keys())

    def _eval(s_list: Sequence[str], f_map: Mapping[str, Sequence[str]]) -> float:
        s_vals = []
        for sid in s_list:
            f_vals = []
            for f in fams:
                gs = f_map[f]
                da = sum(arm_a_by_seed[sid][g] for g in gs) / len(gs)
                db = sum(arm_b_by_seed[sid][g] for g in gs) / len(gs)
                f_vals.append(db - da)
            s_vals.append(sum(f_vals) / len(f_vals))
        return sum(s_vals) / len(s_vals)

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


def main() -> int:
    assert "torch" not in sys.modules, "audit_v4_independent.py MUST NOT import torch!"
    p = argparse.ArgumentParser(description="Standalone pure-CPU V4.1 independent auditor")
    p.add_argument("--data-file", required=True)
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--split-prefix", default="dev")
    p.add_argument("--expected-runs", default=None)
    p.add_argument("--out-json", default=None)
    args = p.parse_args()
    exp = (
        [x.strip() for x in args.expected_runs.split(",") if x.strip()]
        if args.expected_runs
        else None
    )
    rc, rep = run_v4_audit(
        data_file=Path(args.data_file),
        runs_dir=Path(args.runs_dir),
        split_prefix=args.split_prefix,
        expected_runs=exp,
        out_json=Path(args.out_json) if args.out_json else None,
    )
    print(json.dumps(rep, indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
