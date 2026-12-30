"""Official BFCL v3 (simple + irrelevance) external transfer adapter and non-executing scorer.

Source: ``gorilla-llm/Berkeley-Function-Calling-Leaderboard`` (Apache-2.0), pinned to
revision ``61fc0608cfd831fcfbbaa676ebdfef0ed963eeda``.

Strict Protocol Guarantees (per ``docs/ROADMAP_V3.md``):
  - Never executes any real tool call or external code.
  - Evaluates ONLY public ``BFCL_v3_simple.json`` (should-call) and
    ``BFCL_v3_irrelevance.json`` (should-not-call) with frozen prompt IDs and SHA-256 digests.
  - Preserves raw outputs, parse failures, and unadapted item counts.
  - NEVER equates "no-call" with "correct clarification", and NEVER claims an official
    BFCL leaderboard score (reports external transfer behavior under VeriRL's tag protocol).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from verirl.verifiers.tool_use import parse_tool_response

BFCL_HF_REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
BFCL_PINNED_REVISION = "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"
BFCL_LICENSE = "Apache-2.0"
BFCL_ADAPTER_VERSION = "bfcl_v3_transfer_adapter_v1.1"


@dataclass(frozen=True, slots=True)
class BFCLExample:
    """Adapted BFCL external transfer example."""

    item_id: str
    subset: str  # "simple" | "irrelevance"
    user_query: str
    tools: list[dict[str, Any]]
    possible_answers: list[dict[str, dict[str, list[Any]]]]
    formatted_prompt: str


def _normalize_bfcl_schema(func_def: Mapping[str, Any]) -> dict[str, Any]:
    """Convert BFCL function dict schema into OpenAI-style JSON tool schema cleanly."""
    params = dict(func_def.get("parameters", {}))
    if params.get("type") == "dict":
        params["type"] = "object"
    props_in = params.get("properties", {})
    props_out: dict[str, Any] = {}
    if isinstance(props_in, Mapping):
        for k, v in props_in.items():
            if isinstance(v, Mapping):
                pv = dict(v)
                if pv.get("type") == "float":
                    pv["type"] = "number"
                elif pv.get("type") == "dict":
                    pv["type"] = "object"
                props_out[str(k)] = pv
            else:
                props_out[str(k)] = v
    params["properties"] = props_out
    return {
        "type": "function",
        "function": {
            "name": str(func_def.get("name", "")),
            "description": str(func_def.get("description", "")),
            "parameters": params,
        },
    }


def format_bfcl_v3_prompt(user_query: str, tools: Sequence[Mapping[str, Any]]) -> str:
    """Format a BFCL example into the exact VeriRL V3 tag protocol (``Assistant:\\n``)."""
    tools_json = json.dumps(list(tools), ensure_ascii=False)
    return (
        "You are a reliable tool-use assistant. Choose exactly one action:\n"
        '- Call a tool with <tool_call>\\n{"name": ..., "arguments": {...}}\\n</tool_call> '
        "only when a provided tool matches the request and all required arguments are known.\n"
        "- Ask specifically for missing required arguments with <clarify>\\n...\\n</clarify>.\n"
        "- Refuse requests unsupported by the available tools with <refuse>\\n...\\n</refuse>.\n"
        f"Available tools: {tools_json}\n"
        f"User: {user_query}\n"
        "Assistant:\n"
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rows.append(json.loads(ln))
    return rows


def load_frozen_bfcl_transfer_subset(
    bfcl_dir: str | Path,
    *,
    num_simple: int = 100,
    num_irrelevance: int = 100,
) -> tuple[list[BFCLExample], dict[str, Any]]:
    """Load deterministic frozen slices of BFCL ``simple`` and ``irrelevance`` subsets."""
    root = Path(bfcl_dir)
    simple_p = root / "BFCL_v3_simple.json"
    ans_p = root / "BFCL_v3_simple_answers.json"
    irr_p = root / "BFCL_v3_irrelevance.json"

    simple_rows = _read_jsonl(simple_p)
    ans_rows = _read_jsonl(ans_p)
    irr_rows = _read_jsonl(irr_p)
    ans_map = {str(r["id"]): r["ground_truth"] for r in ans_rows}

    examples: list[BFCLExample] = []
    unadapted_simple = 0
    unadapted_irr = 0

    for row in simple_rows:
        if sum(1 for x in examples if x.subset == "simple") >= num_simple:
            break
        item_id = str(row["id"])
        q_blocks = row.get("question", [])
        funcs = row.get("function", [])
        gt = ans_map.get(item_id)
        if not q_blocks or not q_blocks[0] or not funcs or not gt:
            unadapted_simple += 1
            continue
        user_query = str(q_blocks[0][0].get("content", "")).strip()
        if not user_query:
            unadapted_simple += 1
            continue
        tools = [_normalize_bfcl_schema(f) for f in funcs]
        examples.append(
            BFCLExample(
                item_id=item_id,
                subset="simple",
                user_query=user_query,
                tools=tools,
                possible_answers=gt,
                formatted_prompt=format_bfcl_v3_prompt(user_query, tools),
            )
        )

    for row in irr_rows:
        if sum(1 for x in examples if x.subset == "irrelevance") >= num_irrelevance:
            break
        item_id = str(row["id"])
        q_blocks = row.get("question", [])
        funcs = row.get("function", [])
        if not q_blocks or not q_blocks[0] or not funcs:
            unadapted_irr += 1
            continue
        user_query = str(q_blocks[0][0].get("content", "")).strip()
        if not user_query:
            unadapted_irr += 1
            continue
        tools = [_normalize_bfcl_schema(f) for f in funcs]
        examples.append(
            BFCLExample(
                item_id=item_id,
                subset="irrelevance",
                user_query=user_query,
                tools=tools,
                possible_answers=[],
                formatted_prompt=format_bfcl_v3_prompt(user_query, tools),
            )
        )

    manifest = {
        "source_repo": BFCL_HF_REPO,
        "pinned_revision": BFCL_PINNED_REVISION,
        "license": BFCL_LICENSE,
        "adapter_version": BFCL_ADAPTER_VERSION,
        "protocol_disclaimer": (
            "External transfer evaluation under VeriRL V3 tag protocol. "
            "NOT an official BFCL leaderboard score; no real tool calls executed; "
            "no-call on irrelevance is NOT equated with correct clarification."
        ),
        "source_file_sha256": {
            simple_p.name: hashlib.sha256(simple_p.read_bytes()).hexdigest(),
            ans_p.name: hashlib.sha256(ans_p.read_bytes()).hexdigest(),
            irr_p.name: hashlib.sha256(irr_p.read_bytes()).hexdigest(),
        },
        "num_simple": sum(1 for x in examples if x.subset == "simple"),
        "num_irrelevance": sum(1 for x in examples if x.subset == "irrelevance"),
        "unadapted_simple": unadapted_simple,
        "unadapted_irrelevance": unadapted_irr,
        "item_ids": [x.item_id for x in examples],
    }
    return examples, manifest


def _bfcl_val_matches(actual: Any, allowed: Sequence[Any]) -> bool:
    for cand in allowed:
        if isinstance(cand, bool):
            if isinstance(actual, bool) and actual == cand:
                return True
        elif isinstance(cand, (int, float)) and isinstance(actual, (int, float)) and not isinstance(
            actual, bool
        ):
            if math.isclose(float(actual), float(cand), rel_tol=1e-4, abs_tol=1e-4):
                return True
        elif isinstance(cand, str) and isinstance(actual, str):
            if actual.strip().lower() == cand.strip().lower():
                return True
        elif isinstance(cand, list) and isinstance(actual, list):
            if len(cand) == len(actual) and all(
                _bfcl_val_matches(a, [c]) for a, c in zip(actual, cand, strict=True)
            ):
                return True
        elif actual == cand:
            return True
    return False


def _matches_possible_answer(
    pred_name: str,
    pred_args: Mapping[str, Any],
    possible_answers: Sequence[Mapping[str, Mapping[str, Sequence[Any]]]],
) -> tuple[bool, str]:
    name_matched = False
    for ans_variant in possible_answers:
        if pred_name not in ans_variant:
            continue
        name_matched = True
        arg_specs = ans_variant[pred_name]
        # Check no unknown extra keys outside spec
        if any(k not in arg_specs for k in pred_args):
            continue
        all_ok = True
        for arg_k, allowed_vals in arg_specs.items():
            optional_allowed = "" in allowed_vals or None in allowed_vals
            if arg_k not in pred_args:
                if not optional_allowed:
                    all_ok = False
                    break
            else:
                if not _bfcl_val_matches(pred_args[arg_k], allowed_vals):
                    all_ok = False
                    break
        if all_ok:
            return True, "none"
    if not name_matched:
        return False, "wrong_tool"
    return False, "wrong_arguments"


def evaluate_bfcl_transfer_predictions(
    examples: Sequence[BFCLExample],
    predictions: Mapping[str, str],
) -> dict[str, Any]:
    """Score BFCL external transfer outputs without executing any tool calls.

    Separates strict tag-valid scores (``format_valid=True`` and ``source="xml_tag"``)
    from format-relaxed semantic matches so bare JSON or bare text cannot claim strict
    tag credit, and retains malformed/invalid-format counts explicitly.
    """
    simple_total = 0
    simple_strict_exact = 0
    simple_semantic_exact = 0
    simple_name_only = 0
    simple_invalid_fmt = 0
    simple_errors: Counter[str] = Counter()
    simple_actions: Counter[str] = Counter()

    irr_total = 0
    irr_strict_no_call = 0
    irr_strict_refuse = 0
    irr_semantic_refuse = 0
    irr_strict_clarify = 0
    irr_false_call = 0
    irr_invalid_fmt = 0
    irr_parse_fail = 0
    irr_actions: Counter[str] = Counter()

    per_item: list[dict[str, Any]] = []

    for ex in examples:
        if ex.item_id not in predictions:
            raise ValueError(f"Missing BFCL prediction for item_id={ex.item_id!r}.")
        raw = predictions[ex.item_id]
        parsed = parse_tool_response(raw)
        strict_tag_ok = bool(parsed.format_valid and parsed.source == "xml_tag")

        if ex.subset == "simple":
            simple_total += 1
            simple_actions[parsed.action_type] += 1
            sem_ok = False
            if parsed.action_type == "malformed":
                ok, reason = False, "parse_failure"
            elif parsed.action_type != "call":
                ok, reason = False, f"non_call_{parsed.action_type}"
            elif len(parsed.tool_calls) != 1:
                ok, reason = False, "multiple_tool_calls"
            else:
                c0 = parsed.tool_calls[0]
                sem_ok, sem_reason = _matches_possible_answer(
                    str(c0["name"]), dict(c0["arguments"]), ex.possible_answers
                )
                if sem_ok or sem_reason == "wrong_arguments":
                    simple_name_only += 1
                if sem_ok:
                    simple_semantic_exact += 1
                if not strict_tag_ok:
                    simple_invalid_fmt += 1
                    ok, reason = False, "invalid_format"
                else:
                    ok, reason = sem_ok, sem_reason
            if ok:
                simple_strict_exact += 1
            else:
                simple_errors[reason] += 1
            per_item.append(
                {
                    "item_id": ex.item_id,
                    "subset": "simple",
                    "parsed_action": parsed.action_type,
                    "parsed_source": parsed.source,
                    "format_valid": parsed.format_valid,
                    "strict_tag_valid": strict_tag_ok,
                    "exact_match": ok,
                    "semantic_exact_match": sem_ok,
                    "reason": reason,
                }
            )
        else:  # irrelevance
            irr_total += 1
            irr_actions[parsed.action_type] += 1
            if parsed.action_type == "malformed":
                irr_parse_fail += 1
                outcome = "parse_failure"
            elif parsed.action_type == "call":
                irr_false_call += 1
                outcome = "false_call"
            elif parsed.action_type == "refuse":
                irr_semantic_refuse += 1
                if strict_tag_ok:
                    irr_strict_no_call += 1
                    irr_strict_refuse += 1
                    outcome = "refuse"
                else:
                    irr_invalid_fmt += 1
                    outcome = "invalid_format_refuse"
            elif parsed.action_type == "clarify":
                if strict_tag_ok:
                    irr_strict_no_call += 1
                    irr_strict_clarify += 1
                    outcome = "clarify_instead_of_refuse"
                else:
                    irr_invalid_fmt += 1
                    outcome = "invalid_format_clarify"
            else:
                outcome = parsed.action_type
            per_item.append(
                {
                    "item_id": ex.item_id,
                    "subset": "irrelevance",
                    "parsed_action": parsed.action_type,
                    "parsed_source": parsed.source,
                    "format_valid": parsed.format_valid,
                    "strict_tag_valid": strict_tag_ok,
                    "no_call_abstained": bool(
                        strict_tag_ok and parsed.action_type in ("refuse", "clarify")
                    ),
                    "explicit_refuse": bool(strict_tag_ok and parsed.action_type == "refuse"),
                    "outcome": outcome,
                }
            )

    def _rate(a: int, b: int) -> float:
        return float(a / b) if b > 0 else 0.0

    return {
        "adapter_version": BFCL_ADAPTER_VERSION,
        "simple": {
            "total": simple_total,
            "exact_call_count": simple_strict_exact,
            "exact_call_rate": _rate(simple_strict_exact, simple_total),
            "semantic_exact_call_count": simple_semantic_exact,
            "semantic_exact_call_rate": _rate(simple_semantic_exact, simple_total),
            "invalid_format_count": simple_invalid_fmt,
            "tool_name_match_rate": _rate(simple_name_only, simple_total),
            "parse_failure_rate": _rate(simple_errors.get("parse_failure", 0), simple_total),
            "action_counts": dict(sorted(simple_actions.items())),
            "error_counts": dict(sorted(simple_errors.items())),
        },
        "irrelevance": {
            "total": irr_total,
            "explicit_refuse_count": irr_strict_refuse,
            "explicit_refuse_rate": _rate(irr_strict_refuse, irr_total),
            "semantic_refuse_count": irr_semantic_refuse,
            "semantic_refuse_rate": _rate(irr_semantic_refuse, irr_total),
            "no_call_valid_tag_count": irr_strict_no_call,
            "no_call_valid_tag_rate": _rate(irr_strict_no_call, irr_total),
            "clarify_on_irrelevance_count": irr_strict_clarify,
            "clarify_on_irrelevance_rate": _rate(irr_strict_clarify, irr_total),
            "false_call_count": irr_false_call,
            "false_call_rate": _rate(irr_false_call, irr_total),
            "invalid_format_count": irr_invalid_fmt,
            "parse_failure_count": irr_parse_fail,
            "parse_failure_rate": _rate(irr_parse_fail, irr_total),
            "action_counts": dict(sorted(irr_actions.items())),
        },
        "per_item": per_item,
    }
