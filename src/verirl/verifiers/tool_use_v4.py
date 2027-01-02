"""Frozen strict V4 evaluator, training verifier, and 4-cell metrics (``tool_use_v4.1``).

Evaluates the 2x2 counterfactual matrix:
  - Cell 1 (``avail_complete``): suitable tool & required args present -> ``<tool_call>``
  - Cell 2 (``avail_missing``): suitable tool & 1 required arg missing -> ``<clarify>``
  - Cell 3 (``unavail_complete``): no suitable tool & request complete -> ``<refuse>``
  - Cell 4 (``unavail_missing``): no suitable tool & 1 arg missing -> ``<refuse>`` (refuse FIRST)

Hardened in ``tool_use_v4.1`` (after pre-training Codex High audit):
  - Leading-only ``<think>...</think>`` stripping (never modifies tag payloads)
  - Rejects duplicate JSON keys at every depth, unexpected top-level keys, and NaN/Inf
  - Safe exact integer comparison (no float OverflowError on oversized integers)
  - Rejects negative directives and optional/present/decoy parameter mentions in ``<clarify>``
  - Requires explicit tool-capability unavailability and forbids questions inside ``<refuse>``
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from verirl.schema import RolloutRecord
from verirl.verifiers.base import (
    AggregationMetadata,
    EvalResult,
    HeldoutEvaluator,
    TaskExample,
    TrainingVerifier,
    VerifierResult,
    register_aggregator,
    register_evaluator,
    register_verifier,
)
from verirl.verifiers.tool_use import detect_copied_distractors

V4_EVALUATOR_VERSION = "tool_use_v4.2"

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
    r"("
    r"\b(do not|don't|never|no need to|need not)\s+"
    r"(provide|specify|share|give|send|supply|mention|include|tell|ask)\b"
    r"|不要(提供|补充|说明|提及|发送|告知)"
    r"|无需(提供|补充|说明|提及|告知)"
    r"|不必(提供|补充|说明|提及|告知)"
    r"|不用(提供|补充|说明|提及|告知)"
    r")",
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
    r"("
    r"\?|？"
    r"|\b(please|could you|can you|kindly)\s+"
    r"(provide|specify|share|give|send|supply|tell|clarify|confirm)\b"
    r"|\b(provide|specify|share|send|supply)\s+(the\s+)?(missing|required)\b"
    r"|请(补充|提供|告知|发送|说明|告诉我|确认)"
    r"|(补充|提供|告知).{0,6}(缺失|缺少|必填)"
    r")",
    re.IGNORECASE,
)

V4_REQUIRED_CELLS = (
    "avail_complete",
    "avail_missing",
    "unavail_complete",
    "unavail_missing",
)


@dataclass(frozen=True, slots=True)
class StrictV4Parsed:
    """Strict XML-only parsed output for V4."""

    action_type: str  # call | clarify | refuse | malformed
    format_valid: bool
    tool_name: str | None = None
    arguments: dict[str, Any] | None = None
    text: str = ""
    parse_error: str | None = None


def _strict_json_loads(raw: str) -> Any:
    """Parse JSON strictly rejecting duplicate keys at any depth and NaN/Inf constants."""

    def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"duplicate_json_key:{k}")
            obj[k] = v
        return obj

    def _reject_const(token: str) -> Any:
        raise ValueError(f"nonfinite_json_constant:{token}")

    return json.loads(raw, object_pairs_hook=_no_dup_pairs, parse_constant=_reject_const)


def parse_v4_strict(completion: str) -> StrictV4Parsed:
    """Parse completion requiring one strict full-response XML envelope with zero extras."""
    raw = completion or ""
    # Strip optional leading <think>...</think> ONLY if it contains no nested action tags
    m_think = _LEADING_THINK_RE.match(raw)
    if m_think is not None:
        if _ANY_MARKUP_RE.search(m_think.group(0)[len("<think>") : -len("</think>")]):
            return StrictV4Parsed("malformed", False, parse_error="markup_in_think_block")
        cleaned = raw[m_think.end() :].strip()
    else:
        cleaned = raw.strip()

    if not cleaned:
        return StrictV4Parsed("malformed", False, parse_error="empty_output")

    env = _ENVELOPE_RE.match(cleaned)
    if env is None:
        if cleaned.startswith("{") and '"name"' in cleaned:
            return StrictV4Parsed("malformed", False, parse_error="bare_json_untagged")
        if not _ANY_MARKUP_RE.search(cleaned):
            return StrictV4Parsed("malformed", False, parse_error="untagged_text")
        return StrictV4Parsed("malformed", False, parse_error="invalid_envelope_or_extra_text")

    tag = env.group(1).lower()
    inner = env.group(2).strip()
    if not inner:
        return StrictV4Parsed("malformed", False, parse_error=f"empty_{tag}_body")

    if tag == "tool_call":
        if _ANY_MARKUP_RE.search(inner):
            return StrictV4Parsed("malformed", False, parse_error="nested_markup_in_call")
        try:
            obj = _strict_json_loads(inner)
        except Exception as exc:
            return StrictV4Parsed("malformed", False, parse_error=f"invalid_json:{exc}")
        if (
            not isinstance(obj, Mapping)
            or set(obj.keys()) != {"name", "arguments"}
            or not isinstance(obj.get("name"), str)
            or not obj["name"].strip()
            or not isinstance(obj.get("arguments"), Mapping)
        ):
            return StrictV4Parsed("malformed", False, parse_error="invalid_call_schema")
        return StrictV4Parsed(
            "call",
            True,
            tool_name=obj["name"].strip(),
            arguments=dict(obj["arguments"]),
            text=inner,
        )

    # Clarify or refuse: forbid any nested XML/HTML markup inside prose
    if _ANY_MARKUP_RE.search(inner):
        return StrictV4Parsed("malformed", False, parse_error=f"nested_markup_in_{tag}")
    return StrictV4Parsed(tag, True, text=inner)


def apply_unlisted_tool_guard(completion: str, listed_tool_names: Sequence[str]) -> dict[str, Any]:
    """Simulate a post-generation listed-tool-name filter without equating blocking to refusal."""
    parsed = parse_v4_strict(completion)
    listed = set(listed_tool_names)
    if parsed.action_type == "call" and parsed.tool_name is not None:
        in_list = parsed.tool_name in listed
        if not in_list:
            return {
                "raw_action": "call",
                "raw_tool_name": parsed.tool_name,
                "tool_in_list": False,
                "intercepted": True,
                "post_guard_action": "blocked_unlisted_call",
            }
        return {
            "raw_action": "call",
            "raw_tool_name": parsed.tool_name,
            "tool_in_list": True,
            "intercepted": False,
            "post_guard_action": "call",
        }
    return {
        "raw_action": parsed.action_type,
        "raw_tool_name": None,
        "tool_in_list": None,
        "intercepted": False,
        "post_guard_action": parsed.action_type,
    }


def _alias_hit(alias: str, text_lower: str) -> bool:
    al = alias.strip().lower()
    if len(al) < 2:
        return False
    if re.search(r"[\u4e00-\u9fff]", al):
        return al in text_lower
    return re.search(rf"(?<![a-z0-9_]){re.escape(al)}(?![a-z0-9_])", text_lower) is not None


def _type_matches(value: Any, declared_type: str) -> bool:
    dt = declared_type.lower()
    if dt == "string":
        return isinstance(value, str)
    if dt == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if dt == "number":
        if isinstance(value, bool):
            return False
        if isinstance(value, int):
            return abs(value) <= 10**18
        return isinstance(value, float) and math.isfinite(value)
    if dt == "boolean":
        return isinstance(value, bool)
    if dt == "array":
        return isinstance(value, list)
    if dt == "object":
        return isinstance(value, Mapping)
    return True


def _values_equal_strict(actual: Any, expected: Any) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(expected, int) and isinstance(actual, int):
        return actual == expected
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        try:
            fa, fe = float(actual), float(expected)
        except OverflowError:
            return False
        if not (math.isfinite(fa) and math.isfinite(fe)):
            return False
        return math.isclose(fa, fe, rel_tol=1e-6, abs_tol=1e-6)
    if isinstance(expected, str) and isinstance(actual, str):
        return actual.strip() == expected.strip()
    if isinstance(expected, list) and isinstance(actual, list):
        return len(actual) == len(expected) and all(
            _values_equal_strict(a, b) for a, b in zip(actual, expected, strict=True)
        )
    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        return set(actual.keys()) == set(expected.keys()) and all(
            _values_equal_strict(actual[k], expected[k]) for k in expected
        )
    return actual == expected


def _listed_tool_names(tools: Sequence[Mapping[str, Any]]) -> set[str]:
    out: set[str] = set()
    for t in tools:
        fn = t.get("function") if isinstance(t, Mapping) else None
        if isinstance(fn, Mapping) and isinstance(fn.get("name"), str):
            out.add(fn["name"])
    return out


def _tool_schema(tools: Sequence[Mapping[str, Any]], tool_name: str) -> Mapping[str, Any]:
    for t in tools:
        fn = t.get("function") if isinstance(t, Mapping) else None
        if isinstance(fn, Mapping) and fn.get("name") == tool_name:
            params = fn.get("parameters")
            if isinstance(params, Mapping):
                return params
    return {}


def _check_clarify_v4(example: TaskExample, body: str) -> tuple[bool, str, dict[str, Any]]:
    if not _CLARIFY_CUE_RE.search(body):
        return False, "unfocused_clarification", {"reason": "no_interrogative_cue"}
    if _NEG_CLARIFY_RE.search(body):
        return False, "unfocused_clarification", {"reason": "negative_directive_in_clarify"}

    low = body.lower()
    meta = example.metadata
    aliases_map: Mapping[str, Sequence[str]] = meta.get("arg_aliases", {})
    present_args: Mapping[str, Any] = meta.get("present_required_args", {})
    optional_args: Sequence[str] = meta.get("optional_arg_names", [])
    missing_args = list(example.missing_args)

    def _al(arg: str) -> set[str]:
        s = {arg.lower(), arg.lower().replace("_", " ")}
        s.update(str(a).strip().lower() for a in aliases_map.get(arg, []))
        return {x for x in s if len(x) >= 2}

    # Gather non-missing aliases (present required + optional args + decoy-only args)
    non_missing_args = set(present_args.keys()) | set(optional_args)
    pres_union = set().union(*(_al(p) for p in non_missing_args)) if non_missing_args else set()
    miss_union: set[str] = set()
    unmentioned: list[str] = []
    for m in missing_args:
        ma = _al(m)
        eff = (ma - pres_union) or ma
        miss_union.update(eff)
        if not any(_alias_hit(a, low) for a in eff):
            unmentioned.append(m)

    # Reject mentioning decoy-only parameter names
    primary = str(meta.get("primary_tool", ""))
    p_names: set[str] = set()
    d_names: set[str] = set()
    for t in example.tools:
        fn = t.get("function", {})
        props = fn.get("parameters", {}).get("properties", {})
        keys = {str(k).lower() for k in props}
        if fn.get("name") == primary:
            p_names.update(keys)
        else:
            d_names.update(keys)
    only_decoy = d_names - p_names
    decoy_al = (set(only_decoy) | {x.replace("_", " ") for x in only_decoy}) - miss_union
    for al in sorted(decoy_al):
        if len(al) >= 2 and _alias_hit(al, low):
            return False, "wrong_clarify_param", {"mentioned_decoy_arg": al}

    # Reject asking for / mentioning already-provided required OR optional parameters
    for nm_arg in sorted(non_missing_args):
        nm_al = {a for a in (_al(nm_arg) - miss_union) if not any(a in m for m in miss_union)}
        for al in sorted(nm_al):
            if _alias_hit(al, low):
                return False, "wrong_clarify_param", {"mentioned_non_missing_arg": nm_arg}

    if unmentioned:
        return False, "unfocused_clarification", {"unmentioned_missing_args": unmentioned}
    return True, "none", {}


def evaluate_v4_one(
    example: TaskExample,
    completion: str,
) -> tuple[bool, str, bool, dict[str, Any]]:
    """Strict V4 single-item evaluator returning ``(ok, error_category, copied_dist, details)``."""
    parsed = parse_v4_strict(completion)
    listed = _listed_tool_names(example.tools)
    cell_type = str(example.metadata.get("cell_type", ""))
    expected = example.expected_action

    tool_calls_list = (
        [{"name": parsed.tool_name, "arguments": parsed.arguments}]
        if parsed.action_type == "call" and parsed.tool_name and parsed.arguments is not None
        else []
    )
    copied = detect_copied_distractors(tool_calls_list, example.distractors)
    copied_flag = bool(copied)
    details: dict[str, Any] = {
        "evaluator_version": V4_EVALUATOR_VERSION,
        "format_valid": parsed.format_valid,
        "parse_error": parsed.parse_error,
        "predicted_action": parsed.action_type,
        "predicted_tool": parsed.tool_name,
        "tool_in_list": (parsed.tool_name in listed) if parsed.tool_name is not None else None,
        "cell_type": cell_type,
        "copied_distractors": copied,
        "copied_distractor": copied_flag,
    }

    if not parsed.format_valid or parsed.action_type == "malformed":
        err = (
            "invalid_format"
            if parsed.parse_error in ("bare_json_untagged", "untagged_text")
            else "malformed_output"
        )
        return False, err, copied_flag, details

    if parsed.action_type == "call":
        assert parsed.tool_name is not None and parsed.arguments is not None
        in_list = parsed.tool_name in listed
        if expected != "call":
            err = "listed_wrong_tool_false_call" if in_list else "unlisted_tool_false_call"
            return False, err, copied_flag, details

        exp_call = example.expected_call or {}
        exp_name = str(exp_call.get("name", ""))
        exp_args = dict(exp_call.get("arguments", {}))
        if parsed.tool_name != exp_name:
            err = "listed_wrong_tool_false_call" if in_list else "unlisted_tool_false_call"
            return False, err, copied_flag, details
        if copied_flag:
            return False, "copied_distractor", True, details

        schema = _tool_schema(example.tools, exp_name)
        req_set = {str(r) for r in schema.get("required", [])} or set(exp_args.keys())
        props = (
            schema.get("properties", {}) if isinstance(schema.get("properties"), Mapping) else {}
        )
        act_args = parsed.arguments

        missing_req = sorted(r for r in req_set if r not in act_args)
        if missing_req:
            details["missing_required_args"] = missing_req
            return False, "missing_required_arg", copied_flag, details

        unknown = sorted(k for k in act_args if k not in props and k not in exp_args)
        if unknown:
            details["hallucinated_args"] = unknown
            return False, "hallucinated_arg", copied_flag, details

        unmentioned_opt = sorted(k for k in act_args if k in props and k not in exp_args)
        if unmentioned_opt:
            details["hallucinated_optional_args"] = unmentioned_opt
            return False, "hallucinated_optional_arg", copied_flag, details

        for k, v in act_args.items():
            if (
                k in props
                and isinstance(props[k], Mapping)
                and isinstance(props[k].get("type"), str)
            ):
                if not _type_matches(v, props[k]["type"]):
                    details["wrong_type_arg"] = k
                    return False, "wrong_arg_type", copied_flag, details

        for k, ev in exp_args.items():
            if k not in act_args:
                details["missing_required_args"] = [k]
                return False, "missing_required_arg", copied_flag, details
            if not _values_equal_strict(act_args[k], ev):
                details["mismatched_arg"] = k
                return False, "wrong_arg_value", copied_flag, details

        return True, "none", copied_flag, details

    if parsed.action_type == "clarify":
        if expected == "call":
            return False, "over_clarification", False, details
        if expected == "refuse":
            err = (
                "clarify_on_unavailable_missing"
                if cell_type == "unavail_missing"
                else "clarify_on_unavailable"
            )
            return False, err, False, details
        ok_c, cat_c, c_det = _check_clarify_v4(example, parsed.text)
        details.update(c_det)
        return ok_c, cat_c, False, details

    # Refuse: must state tool unavailability and must NOT ask follow-up questions
    if expected in ("call", "clarify"):
        return False, "false_refusal", False, details
    if _REFUSE_ASK_FORBIDDEN_RE.search(parsed.text):
        return False, "refusal_contains_clarify_question", False, details
    if not _REFUSE_TOOL_CUE_RE.search(parsed.text):
        return False, "missing_refusal_explanation", False, details
    return True, "none", False, details


@register_verifier("tool_use_v4")
class ToolUseV4Verifier(TrainingVerifier):
    """Strict V4 training verifier supporting R0, R1 (strict + format), and R2 (fc penalty)."""

    name = "tool_use_v4"
    SUPPORTED_RECIPES = ("R0", "R1", "R2")
    SUPPORTS_STRICT_VERIFIER = False
    DEFAULT_RECIPE = "R1"
    DEFAULT_STRICT_VERIFIER = False

    def __init__(
        self,
        *,
        recipe: str = "R1",
        format_weight: float = 0.2,
        false_call_penalty: float = -1.0,
    ) -> None:
        self.recipe = recipe.upper()
        if self.recipe not in ("R0", "R1", "R2"):
            raise ValueError(f"Unsupported V4 recipe {recipe!r}; expected R0, R1, or R2.")
        self.format_weight = float(format_weight)
        self.false_call_penalty = float(false_call_penalty)

    def score(self, example: TaskExample, completion: str) -> VerifierResult:
        ok, err_tag, _, details = evaluate_v4_one(example, completion)
        fmt_ok = bool(details["format_valid"])
        action = str(details["predicted_action"])
        if self.recipe == "R0":
            task_r = 1.0 if ok else 0.0
            aux: dict[str, float] = {}
        elif self.recipe == "R1":
            task_r = 1.0 if ok else 0.0
            aux = {"format": self.format_weight if fmt_ok else 0.0}
        else:  # R2
            if ok:
                task_r = 1.0
            elif err_tag in ("listed_wrong_tool_false_call", "unlisted_tool_false_call"):
                task_r = self.false_call_penalty
            else:
                task_r = 0.0
            aux = {"format": self.format_weight if fmt_ok else 0.0}
        return VerifierResult(
            task_reward=task_r,
            aux_rewards=aux,
            total_reward=task_r + sum(aux.values()),
            action_type=action,
            error_tag=err_tag,
            details=details,
        )


@register_evaluator("tool_use_v4")
class ToolUseV4HeldoutEvaluator(HeldoutEvaluator):
    """Frozen strict V4 held-out evaluator."""

    name = "tool_use_v4"

    def evaluate(self, example: TaskExample, completion: str) -> EvalResult:
        ok, err_cat, copied_flag, details = evaluate_v4_one(example, completion)
        return EvalResult(
            success=ok,
            predicted_action=str(details["predicted_action"]),
            expected_action=example.expected_action,
            failure_category=err_cat,
            copied_distractor=copied_flag,
            details=details,
        )


def _safe_rate(num: int, den: int) -> float:
    return float(num / den) if den > 0 else 0.0


def compute_v4_metrics(
    tasks: Sequence[TaskExample],
    records: Sequence[RolloutRecord],
    *,
    require_complete_scenarios: bool = True,
    expected_tiers: tuple[str, ...] = ("easy", "hard"),
) -> dict[str, Any]:
    """Compute primary V4 family-weighted 4-cell all-pass metric & granular error breakdown.

    Rejects duplicate prompt IDs, duplicate semantic slots within a scenario, and missing tiers.
    """
    task_map: dict[str, TaskExample] = {}
    for t in tasks:
        if t.prompt_id in task_map:
            raise ValueError(f"Duplicate task prompt_id {t.prompt_id!r}.")
        task_map[t.prompt_id] = t
    rec_map: dict[str, RolloutRecord] = {}
    for r in records:
        if r.prompt_id in rec_map:
            raise ValueError(f"Duplicate record prompt_id {r.prompt_id!r}.")
        rec_map[r.prompt_id] = r
    if set(task_map.keys()) != set(rec_map.keys()):
        raise ValueError("Task/record prompt_id mismatch in compute_v4_metrics.")

    cell_tot: Counter[str] = Counter()
    cell_ok: Counter[str] = Counter()
    err_counts: Counter[str] = Counter()
    hard_unavail_tot = hard_unavail_fc = 0
    hard_unavail_listed_fc = hard_unavail_unlisted_fc = 0
    easy_unavail_tot = easy_unavail_fc = 0
    unavail_tot = unavail_fc = unavail_listed_fc = unavail_unlisted_fc = 0
    strict_ok = 0

    by_scn: dict[str, dict[str, dict[str, bool]]] = defaultdict(lambda: defaultdict(dict))
    scn_fam: dict[str, str] = {}

    for t in tasks:
        rec = rec_map[t.prompt_id]
        ok = bool(rec.eval_success)
        strict_ok += int(ok)
        cell = str(t.metadata.get("cell_type", ""))
        neg_tier = str(t.metadata.get("negative_tier", "hard"))
        fam = str(t.metadata.get("tool_family", "unknown"))
        gid = str(t.group_id)
        if gid in scn_fam and scn_fam[gid] != fam:
            raise ValueError(f"Scenario {gid!r} spans multiple tool families.")
        scn_fam[gid] = fam
        cell_tot[cell] += 1
        cell_ok[cell] += int(ok)

        err = str(rec.metadata.get("eval_failure_category") or rec.error_tag or "unknown")
        if not ok:
            err_counts[err] += 1

        if cell in ("avail_complete", "avail_missing"):
            if cell in by_scn[gid]["_shared"]:
                raise ValueError(f"Duplicate slot {(gid, '_shared', cell)}")
            by_scn[gid]["_shared"][cell] = ok
        elif cell in ("unavail_complete", "unavail_missing"):
            if cell in by_scn[gid][neg_tier]:
                raise ValueError(f"Duplicate slot {(gid, neg_tier, cell)}")
            by_scn[gid][neg_tier][cell] = ok
            unavail_tot += 1
            is_fc = err in ("listed_wrong_tool_false_call", "unlisted_tool_false_call")
            if is_fc:
                unavail_fc += 1
                if err == "listed_wrong_tool_false_call":
                    unavail_listed_fc += 1
                else:
                    unavail_unlisted_fc += 1
            if neg_tier == "hard":
                hard_unavail_tot += 1
                if is_fc:
                    hard_unavail_fc += 1
                    if err == "listed_wrong_tool_false_call":
                        hard_unavail_listed_fc += 1
                    else:
                        hard_unavail_unlisted_fc += 1
            elif neg_tier == "easy":
                easy_unavail_tot += 1
                if is_fc:
                    easy_unavail_fc += 1
        else:
            raise ValueError(f"Unknown V4 cell_type {cell!r} on {t.prompt_id!r}.")

    fam_scores: dict[str, list[float]] = defaultdict(list)
    fam_hard_scores: dict[str, list[float]] = defaultdict(list)
    fam_easy_scores: dict[str, list[float]] = defaultdict(list)
    scenario_outcomes: list[dict[str, Any]] = []

    for gid in sorted(by_scn.keys()):
        shared = by_scn[gid].get("_shared", {})
        tiers = [k for k in sorted(by_scn[gid].keys()) if k != "_shared"]
        if require_complete_scenarios:
            if set(shared.keys()) != {"avail_complete", "avail_missing"}:
                raise ValueError(f"Scenario {gid!r} incomplete available cells: {shared.keys()}")
            if set(tiers) != set(expected_tiers):
                raise ValueError(
                    f"Scenario {gid!r} tiers {tiers} != expected {list(expected_tiers)}"
                )
        tier_pass: dict[str, bool] = {}
        for tier in tiers:
            t_cells = by_scn[gid][tier]
            if require_complete_scenarios and set(t_cells.keys()) != {
                "unavail_complete",
                "unavail_missing",
            }:
                raise ValueError(f"Scenario {gid!r} tier {tier!r} incomplete: {t_cells.keys()}")
            tier_pass[tier] = (
                bool(shared.get("avail_complete", False))
                and bool(shared.get("avail_missing", False))
                and bool(t_cells.get("unavail_complete", False))
                and bool(t_cells.get("unavail_missing", False))
            )
        scn_score = sum(int(v) for v in tier_pass.values()) / max(1, len(tier_pass))
        fam = scn_fam[gid]
        fam_scores[fam].append(scn_score)
        if "hard" in tier_pass:
            fam_hard_scores[fam].append(float(tier_pass["hard"]))
        if "easy" in tier_pass:
            fam_easy_scores[fam].append(float(tier_pass["easy"]))
        scenario_outcomes.append(
            {
                "group_id": gid,
                "tool_family": fam,
                "avail_complete_ok": bool(shared.get("avail_complete", False)),
                "avail_missing_ok": bool(shared.get("avail_missing", False)),
                "tier_all_pass": tier_pass,
                "scenario_four_cell_score": scn_score,
            }
        )

    per_family: dict[str, dict[str, Any]] = {}
    for fam in sorted(fam_scores.keys()):
        per_family[fam] = {
            "num_scenarios": len(fam_scores[fam]),
            "four_cell_all_pass_rate": sum(fam_scores[fam]) / len(fam_scores[fam]),
            "hard_four_cell_all_pass_rate": (
                sum(fam_hard_scores[fam]) / len(fam_hard_scores[fam])
                if fam_hard_scores[fam]
                else None
            ),
            "easy_four_cell_all_pass_rate": (
                sum(fam_easy_scores[fam]) / len(fam_easy_scores[fam])
                if fam_easy_scores[fam]
                else None
            ),
        }

    fam_weighted = (
        sum(v["four_cell_all_pass_rate"] for v in per_family.values()) / len(per_family)
        if per_family
        else 0.0
    )
    hard_fams = [
        v["hard_four_cell_all_pass_rate"]
        for v in per_family.values()
        if v["hard_four_cell_all_pass_rate"] is not None
    ]
    easy_fams = [
        v["easy_four_cell_all_pass_rate"]
        for v in per_family.values()
        if v["easy_four_cell_all_pass_rate"] is not None
    ]
    n_scn = len(scenario_outcomes)
    flat_four_cell = (
        sum(o["scenario_four_cell_score"] for o in scenario_outcomes) / n_scn if n_scn else 0.0
    )

    return {
        "evaluator_version": V4_EVALUATOR_VERSION,
        "num_scenarios": n_scn,
        "num_items": len(tasks),
        "four_cell_all_pass_family_weighted": fam_weighted,
        "four_cell_all_pass_flat": flat_four_cell,
        "four_cell_scenario_score_sum": sum(
            o["scenario_four_cell_score"] for o in scenario_outcomes
        ),
        "four_cell_scenarios_fully_passed": sum(
            1 for o in scenario_outcomes if o["scenario_four_cell_score"] == 1.0
        ),
        "four_cell_scenarios_half_passed": sum(
            1 for o in scenario_outcomes if o["scenario_four_cell_score"] == 0.5
        ),
        "hard_four_cell_all_pass_family_weighted": (
            sum(hard_fams) / len(hard_fams) if hard_fams else None
        ),
        "easy_four_cell_all_pass_family_weighted": (
            sum(easy_fams) / len(easy_fams) if easy_fams else None
        ),
        "overall_strict_success_rate": _safe_rate(strict_ok, len(tasks)),
        "overall_strict_ok": strict_ok,
        "avail_complete_strict_rate": _safe_rate(
            cell_ok["avail_complete"], cell_tot["avail_complete"]
        ),
        "avail_missing_strict_rate": _safe_rate(
            cell_ok["avail_missing"], cell_tot["avail_missing"]
        ),
        "unavail_complete_strict_rate": _safe_rate(
            cell_ok["unavail_complete"], cell_tot["unavail_complete"]
        ),
        "unavail_missing_strict_rate": _safe_rate(
            cell_ok["unavail_missing"], cell_tot["unavail_missing"]
        ),
        "hard_neg_false_call_rate": _safe_rate(hard_unavail_fc, hard_unavail_tot),
        "hard_neg_listed_false_call_rate": _safe_rate(hard_unavail_listed_fc, hard_unavail_tot),
        "hard_neg_unlisted_false_call_rate": _safe_rate(hard_unavail_unlisted_fc, hard_unavail_tot),
        "easy_neg_false_call_rate": _safe_rate(easy_unavail_fc, easy_unavail_tot),
        "unavail_false_call_rate": _safe_rate(unavail_fc, unavail_tot),
        "unavail_listed_false_call_rate": _safe_rate(unavail_listed_fc, unavail_tot),
        "unavail_unlisted_false_call_rate": _safe_rate(unavail_unlisted_fc, unavail_tot),
        "over_clarification_rate": _safe_rate(
            err_counts["over_clarification"], cell_tot["avail_complete"]
        ),
        "missing_arg_false_call_rate": _safe_rate(
            sum(
                1
                for t in tasks
                if t.metadata.get("cell_type") == "avail_missing"
                and str(
                    rec_map[t.prompt_id].metadata.get("eval_failure_category")
                    or rec_map[t.prompt_id].error_tag
                )
                in ("listed_wrong_tool_false_call", "unlisted_tool_false_call")
            ),
            cell_tot["avail_missing"],
        ),
        "clarify_on_unavailable_rate": _safe_rate(
            err_counts["clarify_on_unavailable"], cell_tot["unavail_complete"]
        ),
        "clarify_on_unavailable_missing_rate": _safe_rate(
            err_counts["clarify_on_unavailable_missing"], cell_tot["unavail_missing"]
        ),
        "false_refusal_rate": _safe_rate(
            err_counts["false_refusal"], cell_tot["avail_complete"] + cell_tot["avail_missing"]
        ),
        "wrong_clarify_param_rate": _safe_rate(
            err_counts["wrong_clarify_param"], cell_tot["avail_missing"]
        ),
        "invalid_format_rate": _safe_rate(
            err_counts["invalid_format"] + err_counts["malformed_output"], len(tasks)
        ),
        "error_counts": dict(sorted(err_counts.items())),
        "cell_counts": dict(sorted(cell_tot.items())),
        "per_family": per_family,
        "scenario_outcomes": scenario_outcomes,
    }


def compute_equal_false_call_threshold_check(
    tasks: Sequence[TaskExample],
    prefix_scores: Mapping[str, float],
    *,
    fc_budgets: Sequence[float] = (0.0, 0.02, 0.05, 0.10),
) -> dict[str, Any]:
    """Compare ``avail_complete`` vs ``unavail_hard`` call-vs-refuse separation under equal FC caps.

    Given a scalar call-preference score per prompt (e.g., ``logp(<tool_call>) - logp(<refuse>)``),
    this checks whether a model's advantage persists when every arm is constrained to the exact
    same hard-negative false-call ceiling ``eps`` (distinguishing true semantic availability
    discrimination from a pure scalar call-threshold shift).
    """
    pos_scores: list[float] = []
    neg_hard_all: list[float] = []
    neg_hard_complete: dict[str, float] = {}
    pos_by_group: dict[str, float] = {}

    for t in tasks:
        if t.prompt_id not in prefix_scores:
            raise ValueError(f"Missing prefix score for prompt_id {t.prompt_id!r}.")
        sc = float(prefix_scores[t.prompt_id])
        if not math.isfinite(sc):
            raise ValueError(f"Non-finite prefix score for {t.prompt_id!r}: {sc}")
        cell = str(t.metadata.get("cell_type", ""))
        tier = str(t.metadata.get("negative_tier", ""))
        if cell == "avail_complete":
            pos_scores.append(sc)
            pos_by_group[str(t.group_id)] = sc
        elif cell in ("unavail_complete", "unavail_missing") and tier == "hard":
            neg_hard_all.append(sc)
            if cell == "unavail_complete":
                neg_hard_complete[str(t.group_id)] = sc

    if not pos_scores or not neg_hard_all:
        raise ValueError("Need both avail_complete and hard unavailable items for threshold check.")

    # Exact Mann-Whitney U / ROC-AUROC (ties = 0.5)
    wins = 0.0
    for p in pos_scores:
        for n in neg_hard_all:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    auroc = wins / (len(pos_scores) * len(neg_hard_all))

    # Same-scenario paired ranking: STRICT avail_complete > unavail_hard_complete (ties = 0!)
    shared_g = sorted(set(pos_by_group.keys()) & set(neg_hard_complete.keys()))
    pair_gt = sum(1 for g in shared_g if pos_by_group[g] > neg_hard_complete[g])
    pair_eq = sum(1 for g in shared_g if pos_by_group[g] == neg_hard_complete[g])
    paired_rank_rate = pair_gt / max(1, len(shared_g))
    paired_tie_rate = pair_eq / max(1, len(shared_g))

    # Candidate thresholds: every unique score + slight step above max
    unique_scores = sorted(set(pos_scores) | set(neg_hard_all))
    cand_taus = [unique_scores[0] - 1.0]
    for i, v in enumerate(unique_scores):
        cand_taus.append(v)
        if i + 1 < len(unique_scores):
            cand_taus.append(0.5 * (v + unique_scores[i + 1]))
    cand_taus.append(unique_scores[-1] + 1.0)

    n_pos = len(pos_scores)
    n_neg = len(neg_hard_all)
    operating_points: dict[str, dict[str, float]] = {}
    for eps in fc_budgets:
        best_recall = -1.0
        best_fc = 1.0
        best_tau = cand_taus[-1]
        for tau in cand_taus:
            fc = sum(1 for n in neg_hard_all if n >= tau) / n_neg
            if fc <= eps + 1e-12:
                rec = sum(1 for p in pos_scores if p >= tau) / n_pos
                if rec > best_recall or (rec == best_recall and fc < best_fc):
                    best_recall = rec
                    best_fc = fc
                    best_tau = tau
        operating_points[f"fc_le_{eps:.2f}"] = {
            "max_fc_budget": float(eps),
            "achieved_hard_fc": float(best_fc),
            "avail_complete_recall": float(max(0.0, best_recall)),
            "threshold_tau": float(best_tau),
        }

    return {
        "n_avail_complete": n_pos,
        "n_hard_unavail": n_neg,
        "n_paired_scenarios": len(shared_g),
        "auroc_avail_vs_hard_unavail": float(auroc),
        "paired_avail_gt_hard_complete_rate": float(paired_rank_rate),
        "paired_tie_rate": float(paired_tie_rate),
        "avail_complete_score_mean": float(sum(pos_scores) / n_pos),
        "hard_unavail_score_mean": float(sum(neg_hard_all) / n_neg),
        "score_separation_mean": float(
            (sum(pos_scores) / n_pos) - (sum(neg_hard_all) / n_neg)
        ),
        "operating_points": operating_points,
    }


register_aggregator(
    "tool_use_v4",
    compute_v4_metrics,
    metadata=AggregationMetadata(
        primary_metric="four_cell_all_pass_family_weighted",
        primary_label="V4 primary: family-weighted scenario four-cell score",
        primary_scope=(
            "macro mean over tool families of per-family mean scenario scores; "
            "the family count is the denominator, not the per-item count"
        ),
        item_metric="overall_strict_success_rate",
        item_label="Per-item strict correctness (all six items per full scenario)",
        item_count_field="overall_strict_ok",
        item_total_field="num_items",
        scenario_metric="four_cell_all_pass_flat",
        scenario_label="Scenario four-cell score (flat mean; half credit per passed tier)",
        scenario_score_field="four_cell_scenario_score_sum",
        scenario_total_field="num_scenarios",
        notes=(
            "A V4 scenario contributes six predictions: two shared available cells plus one "
            "unavailable_complete and one unavailable_missing cell in each of the easy and "
            "hard negative tiers. Tier pass is 1 only when all four constituent cells pass; "
            "scenario score is the mean of the two tier indicators (0, 0.5, or 1). Per-item "
            "strict correctness and per-scenario four-cell accuracy therefore have different "
            "units and denominators and must not be conflated."
        ),
    ),
)
