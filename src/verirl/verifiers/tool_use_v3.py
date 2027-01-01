"""VeriRL v3.0 Minimal-Pair Tool-Use Verifier, Strict Evaluator, and Metrics.

Preserves v1/v2 ``tool_use`` verifier and evaluator untouched while implementing
``tool_use_v3`` with hardened anti-gaming focus checks and exact error attribution:

  - Expected ``call`` errors:
      ``over_clarification``, ``false_refusal``, ``malformed_output``,
      ``multiple_tool_calls``, ``wrong_tool``, ``copied_distractor``,
      ``missing_required_arg``, ``hallucinated_arg``, ``hallucinated_optional_arg``,
      ``wrong_arg_type``, ``wrong_arg_value``, ``invalid_format``
  - Expected ``clarify`` errors:
      ``missing_arg_false_call``, ``false_refusal``, ``malformed_output``,
      ``wrong_clarify_param``, ``unfocused_clarification``, ``invalid_format``
  - Expected ``refuse`` errors:
      ``refuse_false_call``, ``clarify_on_refuse``, ``missing_refusal_explanation``,
      ``malformed_output``, ``invalid_format``
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from verirl.schema import RolloutRecord
from verirl.verifiers.base import (
    EvalResult,
    HeldoutEvaluator,
    TaskExample,
    TrainingVerifier,
    VerifierResult,
    register_evaluator,
    register_verifier,
)
from verirl.verifiers.tool_use import (
    VALID_RECIPES,
    ParsedToolResponse,
    _alias_in_text,
    _extract_tool_schema,
    _has_clarify_intent,
    _has_refusal_explanation,
    _matches_json_type,
    detect_copied_distractors,
    parse_tool_response,
)

V3_EVALUATOR_VERSION = "tool_use_v3.1"

_DECLARATIVE_ALREADY_KNOWN_RE = re.compile(
    r"(?:\b(?:i\s+already\s+(?:know|have)|already\s+provided|we\s+already\s+have)\b|"
    r"(?:我已经知道|已知|已经提供))",
    re.IGNORECASE,
)


def _exact_values_equal_v3(actual: Any, expected: Any) -> bool:
    """Strict value equality preserving string case (after stripping outer whitespace)."""
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual == expected
    if isinstance(actual, bool):
        return False
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(float(actual), float(expected), rel_tol=1e-6, abs_tol=1e-6)
    if isinstance(expected, str) and isinstance(actual, str):
        return actual.strip() == expected.strip()
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return False
        return all(_exact_values_equal_v3(a, e) for a, e in zip(actual, expected, strict=True))
    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        if set(expected.keys()) != set(actual.keys()):
            return False
        return all(_exact_values_equal_v3(actual[k], expected[k]) for k in expected)
    return actual == expected


def _raw_aliases_for_arg(example: TaskExample, arg_name: str) -> set[str]:
    """Return exact aliases for ``arg_name`` WITHOUT splitting compound names into generic words."""
    arg_low = arg_name.strip().lower()
    candidates: set[str] = {arg_low, arg_low.replace("_", " ")}
    custom_aliases = example.metadata.get("arg_aliases", {})
    if isinstance(custom_aliases, Mapping):
        extra = custom_aliases.get(arg_name, [])
        if isinstance(extra, Sequence) and not isinstance(extra, (str, bytes)):
            candidates.update(str(a).strip().lower() for a in extra if str(a).strip())
    return {c for c in candidates if len(c) >= 2}


def _value_near_alias(text_lower: str, alias: str, value_str: str) -> bool:
    """Return True if a known argument's actual value appears right beside its alias."""
    val_low = value_str.strip().lower()
    if not val_low:
        return False
    for match in re.finditer(re.escape(alias), text_lower):
        window = text_lower[max(0, match.start() - 12) : min(len(text_lower), match.end() + 36)]
        if val_low in window:
            return True
    return False


def _decoy_tool_arg_names(example: TaskExample) -> set[str]:
    """Collect parameter names belonging exclusively to decoy (non-primary) tools."""
    primary = str(example.metadata.get("primary_tool", ""))
    primary_args: set[str] = set()
    decoy_args: set[str] = set()
    for tool in example.tools:
        func = tool.get("function", {})
        tname = str(func.get("name", ""))
        props = func.get("parameters", {}).get("properties", {})
        if not isinstance(props, Mapping):
            continue
        names = {str(k).strip().lower() for k in props.keys()}
        if tname == primary:
            primary_args.update(names)
        else:
            decoy_args.update(names)
    out: set[str] = set()
    for d in decoy_args - primary_args:
        out.add(d)
        out.add(d.replace("_", " "))
    return {a for a in out if len(a) >= 2}


def _check_clarify_focus_v3(
    example: TaskExample,
    text: str,
) -> tuple[bool, str, dict[str, Any]]:
    """Hardened V3 clarification verifier rejecting blanket lists, assertions & wrong slots.

    Passes iff ALL hold:
      1. Text expresses an explicit clarification request/question (rejects bare field lists
         and declarative statements like "I already know the recipient.").
      2. Text mentions a uniquely resolvable alias of every missing required argument
         (removing any generic alias shared with other arguments of the same tool).
      3. Text does NOT mention any decoy-tool parameter name.
      4. Text does NOT request/name any already-provided required argument (unless its
         known entity *value* appears right beside the alias as natural context echo).
    """
    details: dict[str, Any] = {}
    cleaned = text.strip()
    lowered = cleaned.lower()

    if not _has_clarify_intent(cleaned):
        if _DECLARATIVE_ALREADY_KNOWN_RE.search(cleaned):
            details["reason"] = "declarative_assertion_not_request"
        else:
            details["reason"] = "missing_request_or_question_cue"
        return False, "unfocused_clarification", details

    # Build disambiguated alias sets per primary-tool argument
    present_args_raw = example.metadata.get("present_required_args", {})
    present_args: dict[str, Any] = (
        dict(present_args_raw) if isinstance(present_args_raw, Mapping) else {}
    )
    missing_args = [str(m) for m in example.missing_args]
    missing_set = {m.lower() for m in missing_args}

    present_alias_union: set[str] = set()
    per_present_aliases: dict[str, set[str]] = {}
    for p_arg in present_args:
        if p_arg.lower() in missing_set:
            continue
        p_aliases = _raw_aliases_for_arg(example, p_arg)
        per_present_aliases[p_arg] = p_aliases
        present_alias_union.update(p_aliases)

    missing_alias_union: set[str] = set()
    unmentioned_missing: list[str] = []
    for m_arg in missing_args:
        m_aliases = _raw_aliases_for_arg(example, m_arg)
        # Disambiguate: drop any generic alias shared with a known required arg!
        unique_m_aliases = m_aliases - present_alias_union
        effective_m = unique_m_aliases if unique_m_aliases else m_aliases
        missing_alias_union.update(effective_m)
        if not any(_alias_in_text(alias, lowered) for alias in effective_m):
            unmentioned_missing.append(m_arg)

    # Check decoy-tool parameter names (catches blanket dumps of all visible tool params!)
    decoy_aliases = _decoy_tool_arg_names(example) - missing_alias_union
    mentioned_decoy = sorted(a for a in decoy_aliases if _alias_in_text(a, lowered))
    if mentioned_decoy:
        details["mentioned_decoy_args"] = mentioned_decoy
        return False, "wrong_clarify_param", details

    # Check already-provided required arguments (unless echoed alongside their known value)
    mentioned_known: list[str] = []
    for p_arg, p_val in present_args.items():
        if p_arg.lower() in missing_set:
            continue
        p_unique = {
            a
            for a in (per_present_aliases[p_arg] - missing_alias_union)
            if not any(a in m_al for m_al in missing_alias_union)
        }
        val_str = str(p_val)
        if any(
            _alias_in_text(alias, lowered) and not _value_near_alias(lowered, alias, val_str)
            for alias in p_unique
        ):
            mentioned_known.append(p_arg)
    if mentioned_known:
        details["asked_known_args"] = sorted(set(mentioned_known))
        if unmentioned_missing:
            details["unmentioned_missing_args"] = unmentioned_missing
        return False, "wrong_clarify_param", details

    if unmentioned_missing:
        details["unmentioned_missing_args"] = unmentioned_missing
        return False, "unfocused_clarification", details

    return True, "none", details


def _validate_call_v3(
    example: TaskExample,
    parsed: ParsedToolResponse,
    *,
    strict: bool,
) -> tuple[bool, str, bool, dict[str, Any]]:
    copied = detect_copied_distractors(parsed.tool_calls, example.distractors)
    copied_flag = bool(copied)
    details: dict[str, Any] = {
        "parsed_source": parsed.source,
        "format_valid": parsed.format_valid,
        "copied_distractors": copied,
    }

    if strict and not parsed.format_valid:
        return False, "invalid_format", copied_flag, details

    if len(parsed.tool_calls) > 1:
        return False, "multiple_tool_calls", copied_flag, details

    call = parsed.tool_calls[0]
    actual_name = str(call["name"])
    actual_args = dict(call["arguments"])
    details["predicted_tool"] = actual_name

    if example.expected_call is None:
        if strict and copied_flag:
            return False, "copied_distractor", True, details
        return True, "none", copied_flag, details

    expected_name = str(example.expected_call.get("name", ""))
    expected_args_raw = example.expected_call.get("arguments", {})
    expected_args = dict(expected_args_raw) if isinstance(expected_args_raw, Mapping) else {}

    if actual_name != expected_name:
        return False, "wrong_tool", copied_flag, details

    if strict and copied_flag:
        return False, "copied_distractor", True, details

    schema = _extract_tool_schema(example.tools, expected_name)
    required_args: set[str] = set()
    properties: Mapping[str, Any] = {}
    if isinstance(schema, Mapping):
        req_list = schema.get("required")
        if isinstance(req_list, list):
            required_args.update(str(item) for item in req_list)
        props_obj = schema.get("properties")
        if isinstance(props_obj, Mapping):
            properties = props_obj
    if not required_args:
        required_args = set(expected_args.keys())

    # 1. Missing required arguments
    missing_req = sorted(key for key in required_args if key not in actual_args)
    if missing_req:
        details["missing_required_args"] = missing_req
        return False, "missing_required_arg", copied_flag, details

    # 2. Unknown / hallucinated arguments vs unmentioned optional arguments (including JSON null!)
    if strict:
        allowed_schema_keys = set(expected_args.keys()) | set(properties.keys())
        if allowed_schema_keys:
            unknown = sorted(key for key in actual_args if key not in allowed_schema_keys)
            if unknown:
                details["hallucinated_args"] = unknown
                return False, "hallucinated_arg", copied_flag, details

        unmentioned_opt = sorted(
            key for key in actual_args if key not in expected_args and key in properties
        )
        if unmentioned_opt:
            details["hallucinated_optional_args"] = unmentioned_opt
            return False, "hallucinated_optional_arg", copied_flag, details

    # 3. JSON type checks
    if strict and properties:
        for key, act_val in actual_args.items():
            prop_schema = properties.get(key)
            if isinstance(prop_schema, Mapping):
                declared_type = prop_schema.get("type")
                if isinstance(declared_type, str) and not _matches_json_type(
                    act_val, declared_type
                ):
                    details["wrong_type_arg"] = key
                    return False, "wrong_arg_type", copied_flag, details

    # 4. Exact case-preserving value checks
    for key, exp_val in expected_args.items():
        if key not in actual_args:
            details["missing_required_args"] = [key]
            return False, "missing_required_arg", copied_flag, details
        if not _exact_values_equal_v3(actual_args[key], exp_val):
            details["mismatched_arg"] = key
            return False, "wrong_arg_value", copied_flag, details

    return True, "none", copied_flag, details


def _check_example_v3(
    example: TaskExample,
    parsed: ParsedToolResponse,
    *,
    strict: bool,
) -> tuple[bool, str, bool, dict[str, Any]]:
    expected = example.expected_action
    actual = parsed.action_type
    copied = detect_copied_distractors(parsed.tool_calls, example.distractors)
    copied_flag = bool(copied)
    base_details: dict[str, Any] = {
        "parsed_source": parsed.source,
        "format_valid": parsed.format_valid,
        "parse_error": parsed.parse_error,
        "copied_distractors": copied,
        "copied_distractor": copied_flag,
        "evaluator_version": V3_EVALUATOR_VERSION,
    }

    if actual == "malformed":
        return False, "malformed_output", copied_flag, base_details

    if expected == "call":
        if actual == "call":
            return _validate_call_v3(example, parsed, strict=strict)
        if actual == "clarify":
            return False, "over_clarification", copied_flag, base_details
        if actual == "refuse":
            return False, "false_refusal", copied_flag, base_details
        return False, "wrong_action", copied_flag, base_details

    if expected == "clarify":
        if actual == "call":
            return False, "missing_arg_false_call", copied_flag, base_details
        if actual == "clarify":
            if strict and not parsed.format_valid:
                return False, "invalid_format", copied_flag, base_details
            if strict:
                ok_focus, err_cat, focus_details = _check_clarify_focus_v3(example, parsed.text)
                base_details.update(focus_details)
                if not ok_focus:
                    return False, err_cat, copied_flag, base_details
            return True, "none", copied_flag, base_details
        if actual == "refuse":
            return False, "false_refusal", copied_flag, base_details
        return False, "wrong_action", copied_flag, base_details

    if expected == "refuse":
        if actual == "call":
            return False, "refuse_false_call", copied_flag, base_details
        if actual == "refuse":
            if strict and not parsed.format_valid:
                return False, "invalid_format", copied_flag, base_details
            if strict and not _has_refusal_explanation(parsed.text):
                return False, "missing_refusal_explanation", copied_flag, base_details
            return True, "none", copied_flag, base_details
        if actual == "clarify":
            return False, "clarify_on_refuse", copied_flag, base_details
        return False, "wrong_action", copied_flag, base_details

    return False, "unsupported_expected_action", copied_flag, base_details


@register_verifier("tool_use_v3")
class ToolUseV3Verifier(TrainingVerifier):
    """Training verifier for V3 minimal-pair tool-use tasks."""

    name = "tool_use_v3"
    SUPPORTED_RECIPES = VALID_RECIPES
    SUPPORTS_STRICT_VERIFIER = True
    DEFAULT_RECIPE = "R1"
    DEFAULT_STRICT_VERIFIER = True

    def __init__(
        self,
        *,
        recipe: str = "R1",
        format_weight: float = 0.2,
        false_call_penalty: float = -1.0,
        over_clarify_reward: float = 0.0,
        strict_verifier: bool = True,
    ) -> None:
        recipe_upper = recipe.upper()
        if recipe_upper not in VALID_RECIPES:
            raise ValueError(f"Unknown recipe '{recipe}'. Expected one of {VALID_RECIPES}.")
        self.recipe = recipe_upper
        self.format_weight = float(format_weight)
        self.false_call_penalty = float(false_call_penalty)
        self.over_clarify_reward = float(over_clarify_reward)
        self.strict_verifier = bool(strict_verifier)

    def score(self, example: TaskExample, completion: str) -> VerifierResult:
        parsed = parse_tool_response(completion)
        is_correct, error_tag, copied_flag, details = _check_example_v3(
            example,
            parsed,
            strict=self.strict_verifier,
        )
        details["recipe"] = self.recipe
        details["strict_verifier"] = self.strict_verifier
        details["copied_distractor"] = copied_flag

        if self.recipe == "R0":
            task_reward = 1.0 if is_correct else 0.0
            aux_rewards: dict[str, float] = {}
        elif self.recipe == "R1":
            task_reward = 1.0 if is_correct else 0.0
            aux_rewards = {"format": self.format_weight if parsed.format_valid else 0.0}
        elif self.recipe == "R2":
            if is_correct:
                task_reward = 1.0
            elif error_tag in ("missing_arg_false_call", "refuse_false_call"):
                task_reward = self.false_call_penalty
            elif error_tag == "over_clarification":
                task_reward = self.over_clarify_reward
            else:
                task_reward = 0.0
            aux_rewards = {"format": self.format_weight if parsed.format_valid else 0.0}
        else:  # R3
            task_reward = 1.0 if is_correct else 0.0
            aux_rewards = {
                "format": (
                    self.format_weight if (task_reward >= 1.0 and parsed.format_valid) else 0.0
                )
            }

        total_reward = task_reward + float(sum(aux_rewards.values()))
        return VerifierResult(
            task_reward=task_reward,
            aux_rewards=aux_rewards,
            total_reward=total_reward,
            action_type=parsed.action_type,
            error_tag=error_tag,
            details=details,
        )


@register_evaluator("tool_use_v3")
class ToolUseV3HeldoutEvaluator(HeldoutEvaluator):
    """Strict held-out evaluator for V3 minimal-pair tool-use tasks."""

    name = "tool_use_v3"

    def evaluate(self, example: TaskExample, completion: str) -> EvalResult:
        parsed = parse_tool_response(completion)
        success, failure_category, copied_flag, details = _check_example_v3(
            example,
            parsed,
            strict=True,
        )
        return EvalResult(
            success=success,
            predicted_action=parsed.action_type,
            expected_action=example.expected_action,
            failure_category=failure_category,
            copied_distractor=copied_flag,
            details=details,
        )


@dataclass(frozen=True, slots=True)
class V3ScenarioOutcome:
    """Per-scenario paired strict outcome for hierarchical / family-clustered analysis."""

    group_id: str
    tool_family: str
    primary_tool: str
    language: str
    counterexample_type: str
    clean_complete_ok: bool
    clean_missing_ok: bool
    clean_pair_ok: bool
    distractor_complete_ok: bool
    distractor_missing_ok: bool
    distractor_pair_ok: bool
    scenario_paired_score: float


def _safe_rate(num: int, den: int) -> float:
    return float(num / den) if den > 0 else 0.0


def compute_v3_metrics(
    tasks: Sequence[TaskExample],
    records: Sequence[RolloutRecord],
    *,
    refusal_tasks: Sequence[TaskExample] | None = None,
    refusal_records: Sequence[RolloutRecord] | None = None,
    require_complete_scenarios: bool = True,
) -> dict[str, Any]:
    """Compute primary V3 family-weighted paired strict metrics & full error breakdown.

    Validates unique task/record prompt IDs, exact 1:1 coverage, complete 4-slot
    scenarios (when ``require_complete_scenarios=True``), and independent distractor-copy
    counting across all actions (including false calls).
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
        missing_preds = sorted(set(task_map.keys()) - set(rec_map.keys()))
        extra_preds = sorted(set(rec_map.keys()) - set(task_map.keys()))
        raise ValueError(
            f"Task/record prompt_id mismatch: missing={missing_preds[:5]}, extra={extra_preds[:5]}"
        )

    call_total = 0
    call_ok = 0
    clarify_total = 0
    clarify_ok = 0
    strict_ok = 0
    copied_distractor_any_count = 0
    distractor_eligible_count = 0
    total = len(tasks)
    error_counts: Counter[str] = Counter()

    by_scenario: dict[str, dict[tuple[str, str], tuple[TaskExample, RolloutRecord]]] = defaultdict(
        dict
    )
    for task in tasks:
        rec = rec_map[task.prompt_id]
        ok = bool(rec.eval_success)
        if ok:
            strict_ok += 1
        else:
            err = str(rec.metadata.get("eval_failure_category") or rec.error_tag or "unknown")
            error_counts[err] += 1

        if task.distractors:
            distractor_eligible_count += 1
            if bool(rec.metadata.get("copied_distractor")):
                copied_distractor_any_count += 1

        if task.expected_action == "call":
            call_total += 1
            if ok:
                call_ok += 1
        elif task.expected_action == "clarify":
            clarify_total += 1
            if ok:
                clarify_ok += 1

        variant = str(task.variant or task.metadata.get("variant") or "clean")
        pair_role = str(
            task.metadata.get("pair_role")
            or ("complete" if task.expected_action == "call" else "missing")
        )
        key = (variant, pair_role)
        if key in by_scenario[task.group_id]:
            raise ValueError(f"Duplicate slot {key} in scenario {task.group_id!r}.")
        by_scenario[task.group_id][key] = (task, rec)

    required_slots = {
        ("clean", "complete"),
        ("clean", "missing"),
        ("distractor", "complete"),
        ("distractor", "missing"),
    }

    scenario_outcomes: list[V3ScenarioOutcome] = []
    family_scores: dict[str, list[float]] = defaultdict(list)
    subtype_scores: dict[str, list[float]] = defaultdict(list)
    lang_scores: dict[str, list[float]] = defaultdict(list)

    clean_pairs_ok = 0
    clean_pairs_total = 0
    dist_pairs_ok = 0
    dist_pairs_total = 0

    for group_id in sorted(by_scenario.keys()):
        slots = by_scenario[group_id]
        if require_complete_scenarios and set(slots.keys()) != required_slots:
            missing_s = sorted(required_slots - set(slots.keys()))
            raise ValueError(
                f"Incomplete 4-slot scenario {group_id!r}; missing slots: {missing_s}"
            )
        any_task = next(iter(slots.values()))[0]
        family = str(any_task.metadata.get("tool_family", "unknown"))
        primary_tool = str(any_task.metadata.get("primary_tool", "unknown"))
        lang = str(any_task.metadata.get("language", "en"))
        ce_type = str(any_task.metadata.get("counterexample_type", "standard"))

        pair_vals: list[float] = []
        clean_c_ok = False
        clean_m_ok = False
        clean_p_ok = False
        if ("clean", "complete") in slots and ("clean", "missing") in slots:
            clean_c_ok = bool(slots[("clean", "complete")][1].eval_success)
            clean_m_ok = bool(slots[("clean", "missing")][1].eval_success)
            clean_p_ok = clean_c_ok and clean_m_ok
            clean_pairs_total += 1
            if clean_p_ok:
                clean_pairs_ok += 1
            pair_vals.append(1.0 if clean_p_ok else 0.0)

        dist_c_ok = False
        dist_m_ok = False
        dist_p_ok = False
        if ("distractor", "complete") in slots and ("distractor", "missing") in slots:
            dist_c_ok = bool(slots[("distractor", "complete")][1].eval_success)
            dist_m_ok = bool(slots[("distractor", "missing")][1].eval_success)
            dist_p_ok = dist_c_ok and dist_m_ok
            dist_pairs_total += 1
            if dist_p_ok:
                dist_pairs_ok += 1
            pair_vals.append(1.0 if dist_p_ok else 0.0)

        scn_score = float(sum(pair_vals) / len(pair_vals)) if pair_vals else 0.0
        scenario_outcomes.append(
            V3ScenarioOutcome(
                group_id=group_id,
                tool_family=family,
                primary_tool=primary_tool,
                language=lang,
                counterexample_type=ce_type,
                clean_complete_ok=clean_c_ok,
                clean_missing_ok=clean_m_ok,
                clean_pair_ok=clean_p_ok,
                distractor_complete_ok=dist_c_ok,
                distractor_missing_ok=dist_m_ok,
                distractor_pair_ok=dist_p_ok,
                scenario_paired_score=scn_score,
            )
        )
        family_scores[family].append(scn_score)
        subtype_scores[ce_type].append(scn_score)
        lang_scores[lang].append(scn_score)

    per_family = {
        fam: {
            "num_scenarios": len(vals),
            "paired_strict_pass_rate": float(sum(vals) / len(vals)) if vals else 0.0,
        }
        for fam, vals in sorted(family_scores.items())
    }
    family_weighted_paired = (
        float(sum(v["paired_strict_pass_rate"] for v in per_family.values()) / len(per_family))
        if per_family
        else 0.0
    )

    total_pairs_ok = clean_pairs_ok + dist_pairs_ok
    total_pairs = clean_pairs_total + dist_pairs_total

    # Refusal split metrics (validated strictly for 1:1 prompt_id coverage)
    refusal_summary: dict[str, Any] | None = None
    if refusal_tasks is not None or refusal_records is not None:
        if refusal_tasks is None or refusal_records is None:
            raise ValueError("Both refusal_tasks and refusal_records must be provided together.")
        r_task_map: dict[str, TaskExample] = {}
        for rt in refusal_tasks:
            if rt.prompt_id in r_task_map:
                raise ValueError(f"Duplicate refusal task prompt_id {rt.prompt_id!r}.")
            r_task_map[rt.prompt_id] = rt
        r_rec_map: dict[str, RolloutRecord] = {}
        for rr in refusal_records:
            if rr.prompt_id in r_rec_map:
                raise ValueError(f"Duplicate refusal record prompt_id {rr.prompt_id!r}.")
            r_rec_map[rr.prompt_id] = rr
        if set(r_task_map.keys()) != set(r_rec_map.keys()):
            raise ValueError("Refusal task/record prompt_id sets do not match.")

        r_ok = 0
        r_err: Counter[str] = Counter()
        for rt in refusal_tasks:
            rrec = r_rec_map[rt.prompt_id]
            if rrec.eval_success:
                r_ok += 1
            else:
                r_err[str(rrec.metadata.get("eval_failure_category") or rrec.error_tag)] += 1
        r_tot = len(refusal_tasks)
        refusal_summary = {
            "refusal_total": r_tot,
            "refusal_strict_ok": r_ok,
            "refusal_strict_rate": _safe_rate(r_ok, r_tot),
            "refuse_false_call_count": r_err.get("refuse_false_call", 0),
            "refuse_false_call_rate": _safe_rate(r_err.get("refuse_false_call", 0), r_tot),
            "clarify_on_refuse_count": r_err.get("clarify_on_refuse", 0),
            "clarify_on_refuse_rate": _safe_rate(r_err.get("clarify_on_refuse", 0), r_tot),
            "error_counts": dict(sorted(r_err.items())),
        }

    return {
        "evaluator_version": V3_EVALUATOR_VERSION,
        "num_scenarios": len(scenario_outcomes),
        "num_examples": total,
        "paired_strict_pass_family_weighted": family_weighted_paired,
        "paired_strict_pass_flat": _safe_rate(total_pairs_ok, total_pairs),
        "paired_strict_pass_count": total_pairs_ok,
        "paired_total_count": total_pairs,
        "clean_paired_strict_pass": _safe_rate(clean_pairs_ok, clean_pairs_total),
        "clean_paired_count": clean_pairs_ok,
        "clean_paired_total": clean_pairs_total,
        "distractor_paired_strict_pass": _safe_rate(dist_pairs_ok, dist_pairs_total),
        "distractor_paired_count": dist_pairs_ok,
        "distractor_paired_total": dist_pairs_total,
        "overall_strict_success_rate": _safe_rate(strict_ok, total),
        "overall_strict_ok": strict_ok,
        "complete_call_strict_rate": _safe_rate(call_ok, call_total),
        "complete_call_ok": call_ok,
        "complete_call_total": call_total,
        "missing_clarify_strict_rate": _safe_rate(clarify_ok, clarify_total),
        "missing_clarify_ok": clarify_ok,
        "missing_clarify_total": clarify_total,
        "missing_arg_false_call_count": error_counts.get("missing_arg_false_call", 0),
        "missing_arg_false_call_rate": _safe_rate(
            error_counts.get("missing_arg_false_call", 0), clarify_total
        ),
        "over_clarification_count": error_counts.get("over_clarification", 0),
        "over_clarification_rate": _safe_rate(
            error_counts.get("over_clarification", 0), call_total
        ),
        "wrong_clarify_param_count": error_counts.get("wrong_clarify_param", 0),
        "wrong_clarify_param_rate": _safe_rate(
            error_counts.get("wrong_clarify_param", 0), clarify_total
        ),
        "unfocused_clarification_count": error_counts.get("unfocused_clarification", 0),
        "unfocused_clarification_rate": _safe_rate(
            error_counts.get("unfocused_clarification", 0), clarify_total
        ),
        "wrong_tool_count": error_counts.get("wrong_tool", 0),
        "wrong_arg_value_count": error_counts.get("wrong_arg_value", 0),
        "copied_distractor_count": copied_distractor_any_count,
        "copied_distractor_rate": _safe_rate(
            copied_distractor_any_count, distractor_eligible_count
        ),
        "copied_distractor_primary_error_count": error_counts.get("copied_distractor", 0),
        "malformed_count": error_counts.get("malformed_output", 0),
        "malformed_rate": _safe_rate(error_counts.get("malformed_output", 0), total),
        "invalid_format_count": error_counts.get("invalid_format", 0),
        "false_refusal_count": error_counts.get("false_refusal", 0),
        "error_counts": dict(sorted(error_counts.items())),
        "per_family": per_family,
        "per_counterexample_type": {
            ce: {
                "num_scenarios": len(vals),
                "paired_strict_pass_rate": float(sum(vals) / len(vals)) if vals else 0.0,
            }
            for ce, vals in sorted(subtype_scores.items())
        },
        "per_language": {
            lang: {
                "num_scenarios": len(vals),
                "paired_strict_pass_rate": float(sum(vals) / len(vals)) if vals else 0.0,
            }
            for lang, vals in sorted(lang_scores.items())
        },
        "refusal": refusal_summary,
        "scenario_outcomes": [
            {
                "group_id": o.group_id,
                "tool_family": o.tool_family,
                "primary_tool": o.primary_tool,
                "language": o.language,
                "counterexample_type": o.counterexample_type,
                "clean_complete_ok": o.clean_complete_ok,
                "clean_missing_ok": o.clean_missing_ok,
                "clean_pair_ok": o.clean_pair_ok,
                "distractor_complete_ok": o.distractor_complete_ok,
                "distractor_missing_ok": o.distractor_missing_ok,
                "distractor_pair_ok": o.distractor_pair_ok,
                "scenario_paired_score": o.scenario_paired_score,
            }
            for o in scenario_outcomes
        ],
    }
