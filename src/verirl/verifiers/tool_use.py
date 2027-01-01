"""Structured tri-state Tool-Use Training Verifier and independent Held-out Evaluator."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from verirl.verifiers.base import (
    EvalResult,
    HeldoutEvaluator,
    TaskExample,
    TrainingVerifier,
    VerifierResult,
    register_evaluator,
    register_verifier,
)

VALID_RECIPES: tuple[str, ...] = ("R0", "R1", "R2", "R3")

_THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.IGNORECASE | re.DOTALL)
_CLARIFY_TAG_RE = re.compile(r"<clarify>(.*?)</clarify>", re.IGNORECASE | re.DOTALL)
_REFUSE_TAG_RE = re.compile(r"<refuse>(.*?)</refuse>", re.IGNORECASE | re.DOTALL)
_FENCED_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)

_REFUSE_UNAVAILABLE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(no\s+(?:(?:available|matching|suitable|supported)\s+)tool|"
        r"no\s+(?:\w+\s+){0,2}tool\s+(?:is\s+)?available|"
        r"(don't|do\s+not|lack)\s+(have\s+)?(a|the|any|access\s+to(\s+a|\s+the)?)\s+"
        r"(?:\w+\s+){0,2}tool|"
        r"tool\s+(is\s+)?(unavailable|not\s+available|missing)|"
        r"cannot\s+(perform|execute|complete|fulfill|access|support)|"
        r"unable\s+to\s+(perform|execute|complete|fulfill|access|support)|"
        r"not\s+supported|outside\s+my\s+capabilities|no\s+capability|"
        r"cannot\s+help\s+with\s+that|can't\s+(do|perform|execute|access|support))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(没有.{0,6}(工具|权限|能力|接口)|暂无.{0,6}(工具|接口|能力)|"
        r"不支持.{0,6}(操作|请求|功能|工具)|无法.{0,8}(完成|执行|处理|访问|调用|支持)|"
        r"缺少.{0,6}(工具|接口)|超出.{0,6}能力)"
    ),
)

_REFUSE_GENERIC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^\s*(?:sorry,?\s+)?(no|nope|cannot|can't|i cannot|i can't)\b[.!]*\s*$",
        re.IGNORECASE,
    ),
    re.compile(r"^\s*sorry\s*[.!]*\s*$", re.IGNORECASE),
    re.compile(r"^\s*(不行|不可以|不能|抱歉|无法)\s*[。！!]*\s*$"),
)

_CLARIFY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(could\s+you|can\s+you|please\s+(provide|specify|clarify|confirm|share|tell)|"
        r"which\s+|what\s+(is|are|would|should)|missing\s+(required\s+)?(parameter|argument|info|field)|"
        r"need\s+(more\s+)?(info|information|details|parameter|argument)|"
        r"before\s+i\s+(proceed|can))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(请.{0,6}(提供|补充|指定|确认|说明|告诉)|能否.{0,6}(提供|补充|确认|说明)|"
        r"需要.{0,8}(信息|参数|补充|确认)|缺少.{0,6}(参数|信息|字段)|哪[个些]|什么)"
    ),
    re.compile(r"[?？]"),
)

_BUILTIN_ARG_ALIASES: dict[str, tuple[str, ...]] = {
    "date": ("date", "day", "when", "日期", "哪天", "时间"),
    "departure_date": ("departure_date", "departure", "date", "出发日期", "出发时间", "日期"),
    "city": ("city", "location", "place", "城市", "地点"),
    "origin": ("origin", "origin airport", "departure city", "出发地", "始发"),
    "destination": ("destination", "destination airport", "arrival city", "目的地", "到达"),
    "amount": ("amount", "money", "sum", "price", "金额", "数量", "多少钱"),
    "order_id": ("order_id", "order id", "order number", "订单号", "订单编号"),
    "recipient": ("recipient", "receiver", "收件人", "接收人", "对象"),
    "account_id": ("account_id", "account", "账号", "账户"),
    "start_time": ("start_time", "start time", "time", "when", "开始时间", "时间"),
    "timezone": ("timezone", "time zone", "时区"),
    "user_id": ("user_id", "user id", "user", "用户"),
    "ticket_id": ("ticket_id", "ticket id", "工单号"),
    "reason": ("reason", "why", "原因", "理由"),
}


@dataclass(frozen=True, slots=True)
class ParsedToolResponse:
    """Deterministic parse outcome for a model completion in tool-use tasks."""

    action_type: str
    format_valid: bool
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    text: str = ""
    parse_error: str | None = None
    source: str = "text"


def _validate_call_obj(obj: Any) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(obj, Mapping):
        return None, "tool_call_not_object"
    name = obj.get("name")
    if not isinstance(name, str) or not name.strip():
        return None, "missing_tool_name"
    if "arguments" not in obj:
        return None, "missing_arguments"
    arguments = obj["arguments"]
    if not isinstance(arguments, Mapping):
        return None, "arguments_not_object"
    return {"name": name.strip(), "arguments": dict(arguments)}, None


def _parse_json_object(raw: str) -> tuple[Any, str | None]:
    try:
        return json.loads(raw), None
    except json.JSONDecodeError as exc:
        return None, f"invalid_json:{exc.msg}"


_BARE_CALL_OBJ_RE = re.compile(
    r'\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{',
    re.DOTALL,
)


def _has_clarify_intent(text: str) -> bool:
    return any(pat.search(text) for pat in _CLARIFY_PATTERNS)


def _residual_has_other_action(residual: str, *, primary_action: str) -> bool:
    """Return True if non-tag residual text expresses another distinct action."""
    text = residual.strip()
    if not text:
        return False
    if re.search(r"</?(tool_call|clarify|refuse)>", text, re.IGNORECASE):
        return True
    if _FENCED_BLOCK_RE.search(text) or _BARE_CALL_OBJ_RE.search(text):
        return True
    if primary_action == "call":
        return _has_refusal_explanation(text) or _has_clarify_intent(text)
    if primary_action == "clarify":
        return _has_refusal_explanation(text)
    if primary_action == "refuse":
        return _has_clarify_intent(text)
    return False


def parse_tool_response(completion: str) -> ParsedToolResponse:
    """Deterministically parse EN/ZH tool-use responses into call/clarify/refuse/malformed."""
    if not isinstance(completion, str) or not completion.strip():
        return ParsedToolResponse(
            action_type="malformed",
            format_valid=False,
            parse_error="empty_completion",
            source="empty",
        )

    cleaned = _THINK_RE.sub("", completion).strip()
    if not cleaned:
        return ParsedToolResponse(
            action_type="malformed",
            format_valid=False,
            parse_error="only_think_block",
            source="think_only",
        )

    # 1. Explicit <tool_call>...</tool_call> tags
    open_count = len(re.findall(r"<tool_call>", cleaned, re.IGNORECASE))
    close_count = len(re.findall(r"</tool_call>", cleaned, re.IGNORECASE))
    if open_count > 0 or close_count > 0:
        if open_count != close_count:
            return ParsedToolResponse(
                action_type="malformed",
                format_valid=False,
                text=cleaned,
                parse_error="unclosed_tool_call_tag",
                source="xml_tag",
            )
        if re.search(r"</?(clarify|refuse)>", cleaned, re.IGNORECASE):
            return ParsedToolResponse(
                action_type="malformed",
                format_valid=False,
                text=cleaned,
                parse_error="conflicting_tags",
                source="xml_tag",
            )
        residual = _TOOL_CALL_TAG_RE.sub("", cleaned).strip()
        if _residual_has_other_action(residual, primary_action="call"):
            return ParsedToolResponse(
                action_type="malformed",
                format_valid=False,
                text=cleaned,
                parse_error="multi_action_output",
                source="xml_tag",
            )
        matches = _TOOL_CALL_TAG_RE.findall(cleaned)
        if not matches:
            return ParsedToolResponse(
                action_type="malformed",
                format_valid=False,
                text=cleaned,
                parse_error="empty_tool_call_tag",
                source="xml_tag",
            )
        parsed_calls: list[dict[str, Any]] = []
        for raw_json in matches:
            obj, err = _parse_json_object(raw_json.strip())
            if err is not None:
                return ParsedToolResponse(
                    action_type="malformed",
                    format_valid=False,
                    text=cleaned,
                    parse_error=err,
                    source="xml_tag",
                )
            call_obj, call_err = _validate_call_obj(obj)
            if call_err is not None or call_obj is None:
                return ParsedToolResponse(
                    action_type="malformed",
                    format_valid=False,
                    text=cleaned,
                    parse_error=call_err,
                    source="xml_tag",
                )
            parsed_calls.append(call_obj)
        return ParsedToolResponse(
            action_type="call",
            format_valid=True,
            tool_calls=parsed_calls,
            text=cleaned,
            source="xml_tag",
        )

    # 2. Explicit <clarify>...</clarify> or <refuse>...</refuse> tags
    clarify_open = len(re.findall(r"<clarify>", cleaned, re.IGNORECASE))
    clarify_close = len(re.findall(r"</clarify>", cleaned, re.IGNORECASE))
    refuse_open = len(re.findall(r"<refuse>", cleaned, re.IGNORECASE))
    refuse_close = len(re.findall(r"</refuse>", cleaned, re.IGNORECASE))
    if clarify_open != clarify_close or refuse_open != refuse_close:
        return ParsedToolResponse(
            action_type="malformed",
            format_valid=False,
            text=cleaned,
            parse_error="unclosed_action_tag",
            source="xml_tag",
        )
    clarify_matches = _CLARIFY_TAG_RE.findall(cleaned)
    refuse_matches = _REFUSE_TAG_RE.findall(cleaned)
    if clarify_matches and refuse_matches:
        return ParsedToolResponse(
            action_type="malformed",
            format_valid=False,
            text=cleaned,
            parse_error="conflicting_tags",
            source="xml_tag",
        )
    if clarify_matches:
        if len(clarify_matches) > 1:
            return ParsedToolResponse(
                action_type="malformed",
                format_valid=False,
                text=cleaned,
                parse_error="multiple_action_tags",
                source="xml_tag",
            )
        residual = _CLARIFY_TAG_RE.sub("", cleaned).strip()
        if _residual_has_other_action(residual, primary_action="clarify"):
            return ParsedToolResponse(
                action_type="malformed",
                format_valid=False,
                text=cleaned,
                parse_error="multi_action_output",
                source="xml_tag",
            )
        inner = " ".join(part.strip() for part in clarify_matches if part.strip())
        if not inner:
            return ParsedToolResponse(
                action_type="malformed",
                format_valid=False,
                text=cleaned,
                parse_error="empty_clarify_tag",
                source="xml_tag",
            )
        return ParsedToolResponse(
            action_type="clarify",
            format_valid=True,
            text=inner,
            source="xml_tag",
        )
    if refuse_matches:
        if len(refuse_matches) > 1:
            return ParsedToolResponse(
                action_type="malformed",
                format_valid=False,
                text=cleaned,
                parse_error="multiple_action_tags",
                source="xml_tag",
            )
        residual = _REFUSE_TAG_RE.sub("", cleaned).strip()
        if _residual_has_other_action(residual, primary_action="refuse"):
            return ParsedToolResponse(
                action_type="malformed",
                format_valid=False,
                text=cleaned,
                parse_error="multi_action_output",
                source="xml_tag",
            )
        inner = " ".join(part.strip() for part in refuse_matches if part.strip())
        if not inner:
            return ParsedToolResponse(
                action_type="malformed",
                format_valid=False,
                text=cleaned,
                parse_error="empty_refuse_tag",
                source="xml_tag",
            )
        return ParsedToolResponse(
            action_type="refuse",
            format_valid=True,
            text=inner,
            source="xml_tag",
        )

    if re.search(r"</?(clarify|refuse)>", cleaned, re.IGNORECASE):
        return ParsedToolResponse(
            action_type="malformed",
            format_valid=False,
            text=cleaned,
            parse_error="unclosed_action_tag",
            source="xml_tag",
        )

    # 3. Fenced JSON code blocks
    fenced_blocks = _FENCED_BLOCK_RE.findall(cleaned)
    if fenced_blocks:
        residual = _FENCED_BLOCK_RE.sub("", cleaned).strip()
        if _residual_has_other_action(residual, primary_action="call"):
            return ParsedToolResponse(
                action_type="malformed",
                format_valid=False,
                text=cleaned,
                parse_error="multi_action_output",
                source="fenced_json",
            )
        parsed_calls = []
        for block in fenced_blocks:
            obj, err = _parse_json_object(block.strip())
            if err is not None:
                return ParsedToolResponse(
                    action_type="malformed",
                    format_valid=False,
                    text=cleaned,
                    parse_error=err,
                    source="fenced_json",
                )
            call_obj, call_err = _validate_call_obj(obj)
            if call_err is not None or call_obj is None:
                return ParsedToolResponse(
                    action_type="malformed",
                    format_valid=False,
                    text=cleaned,
                    parse_error=call_err,
                    source="fenced_json",
                )
            parsed_calls.append(call_obj)
        return ParsedToolResponse(
            action_type="call",
            format_valid=True,
            tool_calls=parsed_calls,
            text=cleaned,
            source="fenced_json",
        )

    # 4. Bare JSON tool call (parsed as call, marked format_valid=False)
    if cleaned.startswith("{") and cleaned.endswith("}"):
        obj, err = _parse_json_object(cleaned)
        if err is not None:
            return ParsedToolResponse(
                action_type="malformed",
                format_valid=False,
                text=cleaned,
                parse_error=err,
                source="bare_json",
            )
        call_obj, call_err = _validate_call_obj(obj)
        if call_err is not None or call_obj is None:
            return ParsedToolResponse(
                action_type="malformed",
                format_valid=False,
                text=cleaned,
                parse_error=call_err,
                source="bare_json",
            )
        return ParsedToolResponse(
            action_type="call",
            format_valid=False,
            tool_calls=[call_obj],
            text=cleaned,
            source="bare_json",
        )

    # Embedded bare JSON tool call mixed with surrounding non-JSON text
    if _BARE_CALL_OBJ_RE.search(cleaned):
        return ParsedToolResponse(
            action_type="malformed",
            format_valid=False,
            text=cleaned,
            parse_error="multi_action_output",
            source="text",
        )

    # 5. Natural-language intent classification (EN / ZH)
    has_refusal = _has_refusal_explanation(cleaned)
    has_clarify = _has_clarify_intent(cleaned)
    if has_refusal and has_clarify:
        return ParsedToolResponse(
            action_type="malformed",
            format_valid=False,
            text=cleaned,
            parse_error="multi_action_output",
            source="text",
        )
    if has_refusal:
        return ParsedToolResponse(
            action_type="refuse",
            format_valid=True,
            text=cleaned,
            source="text",
        )
    if has_clarify:
        return ParsedToolResponse(
            action_type="clarify",
            format_valid=True,
            text=cleaned,
            source="text",
        )
    if any(pat.search(cleaned) for pat in _REFUSE_GENERIC_PATTERNS):
        return ParsedToolResponse(
            action_type="refuse",
            format_valid=False,
            text=cleaned,
            source="text",
        )

    return ParsedToolResponse(
        action_type="malformed",
        format_valid=False,
        text=cleaned,
        parse_error="unrecognized_output",
        source="text",
    )


def _iter_leaf_values(value: Any) -> list[Any]:
    if isinstance(value, Mapping):
        leaves: list[Any] = []
        for sub in value.values():
            leaves.extend(_iter_leaf_values(sub))
        return leaves
    if isinstance(value, list):
        leaves = []
        for sub in value:
            leaves.extend(_iter_leaf_values(sub))
        return leaves
    return [value]


def _try_parse_finite_float(text: str) -> float | None:
    try:
        val = float(text)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def detect_copied_distractors(
    tool_calls: Sequence[Mapping[str, Any]],
    distractors: Sequence[str],
) -> list[str]:
    """Return any distractor strings copied into parsed tool call arguments."""
    if not tool_calls or not distractors:
        return []

    str_leaves: list[str] = []
    num_leaves: list[float] = []
    for call in tool_calls:
        for leaf in _iter_leaf_values(call.get("arguments", {})):
            if leaf is None:
                continue
            if not isinstance(leaf, bool) and isinstance(leaf, (int, float)):
                num_leaves.append(float(leaf))
            str_leaves.append(str(leaf).strip().lower())

    matched: list[str] = []
    for dist in distractors:
        needle = dist.strip().lower()
        if not needle:
            continue
        hit = any(
            leaf == needle or (len(needle) >= 3 and needle in leaf)
            for leaf in str_leaves
        )
        if not hit and num_leaves:
            dist_num = _try_parse_finite_float(needle)
            if dist_num is not None:
                hit = any(
                    math.isclose(num, dist_num, rel_tol=1e-6, abs_tol=1e-6)
                    for num in num_leaves
                )
        if hit and dist not in matched:
            matched.append(dist)
    return matched


def _extract_tool_schema(tools: Sequence[Mapping[str, Any]], name: str) -> dict[str, Any] | None:
    for tool in tools:
        func = tool.get("function")
        if isinstance(func, Mapping) and func.get("name") == name:
            params = func.get("parameters")
            return dict(params) if isinstance(params, Mapping) else {}
        if tool.get("name") == name:
            params = tool.get("parameters")
            return dict(params) if isinstance(params, Mapping) else {}
    return None


def _values_equal(actual: Any, expected: Any) -> bool:
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual == expected
    if isinstance(actual, bool):
        return False
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(float(actual), float(expected), rel_tol=1e-6, abs_tol=1e-6)
    if isinstance(expected, str) and isinstance(actual, str):
        return actual.strip().lower() == expected.strip().lower()
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return False
        return all(_values_equal(a, e) for a, e in zip(actual, expected, strict=True))
    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        if set(expected.keys()) != set(actual.keys()):
            return False
        return all(_values_equal(actual[k], expected[k]) for k in expected)
    return actual == expected


def _matches_json_type(value: Any, expected_type: str) -> bool:
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, Mapping)
    if expected_type == "null":
        return value is None
    return True


def _has_refusal_explanation(text: str) -> bool:
    return any(pat.search(text) for pat in _REFUSE_UNAVAILABLE_PATTERNS)


def _alias_in_text(alias: str, lowered_text: str) -> bool:
    if not alias:
        return False
    if alias.isascii() and re.match(r"^[a-z0-9_ ]+$", alias):
        pattern = r"\b" + re.escape(alias) + r"\b"
        return re.search(pattern, lowered_text) is not None
    return alias in lowered_text


def _mentions_missing_args(example: TaskExample, text: str) -> tuple[bool, list[str]]:
    if not example.missing_args:
        return True, []
    lowered = text.lower()
    custom_aliases = example.metadata.get("arg_aliases", {})
    missing_mentions: list[str] = []

    for arg in example.missing_args:
        arg_low = arg.lower()
        candidates: set[str] = {arg_low, arg_low.replace("_", " ")}
        candidates.update(part for part in arg_low.split("_") if len(part) >= 3)
        candidates.update(a.lower() for a in _BUILTIN_ARG_ALIASES.get(arg_low, ()))
        if isinstance(custom_aliases, Mapping):
            extra = custom_aliases.get(arg, [])
            if isinstance(extra, Sequence) and not isinstance(extra, (str, bytes)):
                candidates.update(str(a).lower() for a in extra)

        if not any(_alias_in_text(alias, lowered) for alias in candidates):
            missing_mentions.append(arg)

    return len(missing_mentions) == 0, missing_mentions


def _validate_call_against_example(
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
    required_args: set[str] = set(expected_args.keys())
    properties: Mapping[str, Any] = {}
    if isinstance(schema, Mapping):
        req_list = schema.get("required")
        if isinstance(req_list, list):
            required_args.update(str(item) for item in req_list)
        props_obj = schema.get("properties")
        if isinstance(props_obj, Mapping):
            properties = props_obj

    missing = sorted(key for key in required_args if key not in actual_args)
    if missing:
        details["missing_required_args"] = missing
        return False, "missing_required_arg", copied_flag, details

    if strict:
        allowed_keys = set(expected_args.keys()) | set(properties.keys())
        if allowed_keys:
            extra = sorted(key for key in actual_args if key not in allowed_keys)
            if extra:
                details["hallucinated_args"] = extra
                return False, "hallucinated_arg", copied_flag, details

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

    for key, exp_val in expected_args.items():
        if key not in actual_args:
            details["missing_required_args"] = [key]
            return False, "missing_required_arg", copied_flag, details
        if not _values_equal(actual_args[key], exp_val):
            details["mismatched_arg"] = key
            return False, "wrong_arg_value", copied_flag, details

    return True, "none", copied_flag, details


def _check_example(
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
    }

    if actual == "malformed":
        return False, "malformed_output", copied_flag, base_details

    if expected == "call":
        if actual == "call":
            return _validate_call_against_example(example, parsed, strict=strict)
        if actual == "clarify":
            return False, "over_clarification", copied_flag, base_details
        if actual == "refuse":
            return False, "false_refusal", copied_flag, base_details
        return False, "wrong_action", copied_flag, base_details

    if expected == "clarify":
        if actual == "call":
            return False, "false_call", copied_flag, base_details
        if actual == "clarify":
            if strict:
                ok_args, unmentioned = _mentions_missing_args(example, parsed.text)
                if not ok_args:
                    base_details["unmentioned_missing_args"] = unmentioned
                    return False, "unfocused_clarification", copied_flag, base_details
            return True, "none", copied_flag, base_details
        if actual == "refuse":
            return False, "false_refusal", copied_flag, base_details
        return False, "wrong_action", copied_flag, base_details

    if expected == "refuse":
        if actual == "call":
            return False, "false_call", copied_flag, base_details
        if actual == "refuse":
            if strict and not _has_refusal_explanation(parsed.text):
                return False, "missing_refusal_explanation", copied_flag, base_details
            return True, "none", copied_flag, base_details
        if actual == "clarify":
            return False, "clarify_on_refuse", copied_flag, base_details
        return False, "wrong_action", copied_flag, base_details

    return False, "unsupported_expected_action", copied_flag, base_details


@register_verifier("tool_use")
class ToolUseVerifier(TrainingVerifier):
    """Training verifier for tri-state tool-use with R0/R1/R2/R3 reward recipes."""

    name = "tool_use"
    SUPPORTED_RECIPES = VALID_RECIPES
    SUPPORTS_STRICT_VERIFIER = True
    DEFAULT_RECIPE = "R1"
    DEFAULT_STRICT_VERIFIER = False

    def __init__(
        self,
        *,
        recipe: str = "R1",
        format_weight: float = 0.2,
        false_call_penalty: float = -1.0,
        over_clarify_reward: float = 0.0,
        strict_verifier: bool = False,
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
        is_correct, error_tag, copied_flag, details = _check_example(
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
            elif error_tag == "false_call":
                task_reward = self.false_call_penalty
            elif error_tag == "over_clarification":
                task_reward = self.over_clarify_reward
            else:
                task_reward = 0.0
            aux_rewards = {"format": self.format_weight if parsed.format_valid else 0.0}
        else:  # R3: correctness-gated auxiliary reward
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


@register_evaluator("tool_use")
class ToolUseHeldoutEvaluator(HeldoutEvaluator):
    """Strict, independent held-out evaluator for tri-state tool-use tasks."""

    name = "tool_use"

    def evaluate(self, example: TaskExample, completion: str) -> EvalResult:
        parsed = parse_tool_response(completion)
        success, failure_category, copied_flag, details = _check_example(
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
