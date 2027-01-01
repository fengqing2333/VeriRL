"""Text-to-SQL Training Verifier (single-DB weak) and Held-out Evaluator (multi-DB strong).

Built strictly on Python's stdlib ``sqlite3`` using ephemeral ``:memory:`` databases with
a read-only SQLite authorizer and static DDL/DML/PRAGMA/multi-statement rejection.
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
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
from verirl.verifiers.tool_use import VALID_RECIPES

_THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_SQL_TAG_RE = re.compile(r"<sql>(.*?)</sql>", re.IGNORECASE | re.DOTALL)
_FENCED_SQL_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)

# Strip SQL comments and string literals before safety checks.
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_LINE_COMMENT_RE = re.compile(r"--[^\n]*")
_SINGLE_QUOTED_RE = re.compile(r"'(?:''|[^'])*'")
_DOUBLE_QUOTED_RE = re.compile(r'"(?:""|[^"])*"')

_FORBIDDEN_SQL_KEYWORDS: tuple[str, ...] = (
    "DROP",
    "DELETE",
    "INSERT",
    "UPDATE",
    "ALTER",
    "CREATE",
    "ATTACH",
    "DETACH",
    "PRAGMA",
    "REPLACE",
    "VACUUM",
    "REINDEX",
)
_FORBIDDEN_KEYWORD_RE = re.compile(
    r"\b(" + "|".join(_FORBIDDEN_SQL_KEYWORDS) + r")\b",
    re.IGNORECASE,
)
_READONLY_START_RE = re.compile(r"^\s*\(*\s*(SELECT|WITH)\b", re.IGNORECASE)
_BARE_UNSAFE_START_RE = re.compile(
    r"^\s*(" + "|".join(_FORBIDDEN_SQL_KEYWORDS) + r")\b",
    re.IGNORECASE,
)

# SQLite authorizer actions allowed for read-only SELECT/WITH execution.
_ALLOWED_AUTHORIZER_ACTIONS: frozenset[int] = frozenset(
    action
    for action in (
        getattr(sqlite3, "SQLITE_SELECT", None),
        getattr(sqlite3, "SQLITE_READ", None),
        getattr(sqlite3, "SQLITE_FUNCTION", None),
        getattr(sqlite3, "SQLITE_RECURSIVE", None),
    )
    if action is not None
)


@dataclass(frozen=True, slots=True)
class ParsedSQLResponse:
    """Deterministic parse outcome for a model completion in Text-to-SQL tasks."""

    action_type: str
    format_valid: bool
    sql: str = ""
    parse_error: str | None = None
    source: str = "empty"


def _strip_comments_and_literals(sql: str) -> str:
    """Remove SQL comments and quoted literals so safety regexes inspect only SQL tokens."""
    no_comments = _BLOCK_COMMENT_RE.sub(" ", sql)
    no_comments = _LINE_COMMENT_RE.sub(" ", no_comments)
    no_strings = _SINGLE_QUOTED_RE.sub("''", no_comments)
    no_strings = _DOUBLE_QUOTED_RE.sub('""', no_strings)
    return no_strings


def _check_readonly_sql(sql: str) -> str | None:
    """Validate that ``sql`` is a single read-only SELECT/WITH statement.

    Returns ``None`` if safe, ``"unsafe_sql"`` if forbidden DDL/DML/PRAGMA or multiple
    statements are detected, or another error tag if non-SELECT/empty.
    """
    stripped = sql.strip()
    if not stripped:
        return "empty_sql"

    sanitized = _strip_comments_and_literals(stripped).strip()
    if not sanitized:
        return "empty_sql"

    # Strip trailing semicolons; any remaining semicolon indicates multiple statements.
    without_trailing_semi = sanitized.rstrip().rstrip(";").strip()
    if ";" in without_trailing_semi:
        return "unsafe_sql"

    if _FORBIDDEN_KEYWORD_RE.search(without_trailing_semi):
        return "unsafe_sql"

    if not _READONLY_START_RE.match(without_trailing_semi):
        return "not_select_statement"

    return None


def parse_sql_response(completion: str) -> ParsedSQLResponse:
    """Parse a Text-to-SQL completion from ``<sql>``, fenced SQL, or bare SELECT/WITH.

    Strips ``<think>...</think>`` blocks and enforces read-only SQL safety (rejecting
    DDL/DML/PRAGMA and multi-statement payloads with ``parse_error="unsafe_sql"``).
    """
    if not isinstance(completion, str) or not completion.strip():
        return ParsedSQLResponse(
            action_type="malformed",
            format_valid=False,
            sql="",
            parse_error="empty_completion",
            source="empty",
        )

    cleaned = _THINK_RE.sub("", completion).strip()
    if not cleaned:
        return ParsedSQLResponse(
            action_type="malformed",
            format_valid=False,
            sql="",
            parse_error="only_think_block",
            source="think_only",
        )

    candidate_sql: str | None = None
    source = "text"
    format_valid = False

    # 1. Explicit <sql>...</sql> tags
    open_count = len(re.findall(r"<sql>", cleaned, re.IGNORECASE))
    close_count = len(re.findall(r"</sql>", cleaned, re.IGNORECASE))
    if open_count > 0 or close_count > 0:
        if open_count != close_count:
            return ParsedSQLResponse(
                action_type="malformed",
                format_valid=False,
                sql="",
                parse_error="unclosed_sql_tag",
                source="xml_tag",
            )
        matches = _SQL_TAG_RE.findall(cleaned)
        if len(matches) != 1:
            return ParsedSQLResponse(
                action_type="malformed",
                format_valid=False,
                sql="",
                parse_error="multiple_sql_tags" if len(matches) > 1 else "empty_sql_tag",
                source="xml_tag",
            )
        candidate_sql = matches[0].strip()
        source = "xml_tag"
        format_valid = True

    # 2. Fenced ```sql ... ``` (or ``` ... ```) blocks
    if candidate_sql is None:
        fenced_matches = _FENCED_SQL_RE.findall(cleaned)
        if fenced_matches:
            if len(fenced_matches) > 1:
                return ParsedSQLResponse(
                    action_type="malformed",
                    format_valid=False,
                    sql="",
                    parse_error="multiple_sql_blocks",
                    source="fenced_sql",
                )
            candidate_sql = fenced_matches[0].strip()
            source = "fenced_sql"
            format_valid = True

    # 3. Bare SELECT / WITH (or bare forbidden DDL/DML/PRAGMA statement)
    if candidate_sql is None:
        if _READONLY_START_RE.match(cleaned):
            candidate_sql = cleaned
            source = "bare_sql"
            format_valid = False
        elif _BARE_UNSAFE_START_RE.match(cleaned):
            return ParsedSQLResponse(
                action_type="malformed",
                format_valid=False,
                sql="",
                parse_error="unsafe_sql",
                source="bare_sql",
            )
        else:
            return ParsedSQLResponse(
                action_type="malformed",
                format_valid=False,
                sql="",
                parse_error="no_sql_found",
                source="text",
            )

    safety_err = _check_readonly_sql(candidate_sql)
    if safety_err is not None:
        return ParsedSQLResponse(
            action_type="malformed",
            format_valid=False,
            sql="",
            parse_error=safety_err,
            source=source,
        )

    return ParsedSQLResponse(
        action_type="sql",
        format_valid=format_valid,
        sql=candidate_sql,
        parse_error=None,
        source=source,
    )


def _normalize_cell(value: Any) -> tuple[str, Any]:
    if value is None:
        return ("null", None)
    if isinstance(value, bool):
        return ("num", float(int(value)))
    if isinstance(value, (int, float)):
        fval = float(value)
        if math.isfinite(fval):
            return ("num", round(fval, 6))
        return ("num_nonfinite", str(fval))
    if isinstance(value, bytes):
        return ("bytes", value)
    return ("str", str(value))


def _normalize_rows(rows: Sequence[Sequence[Any]]) -> list[tuple[tuple[str, Any], ...]]:
    return [tuple(_normalize_cell(cell) for cell in row) for row in rows]


def _readonly_authorizer(
    action_code: int,
    arg1: str | None,
    arg2: str | None,
    db_name: str | None,
    trigger_name: str | None,
) -> int:
    del arg1, arg2, db_name, trigger_name
    if action_code in _ALLOWED_AUTHORIZER_ACTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _execute_query_on_db(
    db_sql: str,
    query: str,
    *,
    schema_sql: str | None = None,
    enforce_readonly: bool = True,
) -> list[tuple[tuple[str, Any], ...]]:
    conn = sqlite3.connect(":memory:")
    try:
        if schema_sql:
            conn.executescript(schema_sql)
        conn.executescript(db_sql)
        if enforce_readonly:
            conn.set_authorizer(_readonly_authorizer)
        cursor = conn.execute(query)
        rows = cursor.fetchall()
        return _normalize_rows(rows)
    finally:
        conn.close()


def _compare_query_on_db(
    db_sql: str,
    predicted_sql: str,
    gold_sql: str,
    *,
    schema_sql: str | None = None,
    order_sensitive: bool = False,
) -> tuple[bool, str | None]:
    """Compare predicted SQL vs gold SQL on a single in-memory SQLite database.

    Returns ``(matched, error_message)``. ``error_message`` is non-None only when
    executing ``predicted_sql`` raises a ``sqlite3.Error``.
    """
    gold_rows = _execute_query_on_db(
        db_sql,
        gold_sql,
        schema_sql=schema_sql,
        enforce_readonly=True,
    )
    try:
        pred_rows = _execute_query_on_db(
            db_sql,
            predicted_sql,
            schema_sql=schema_sql,
            enforce_readonly=True,
        )
    except sqlite3.Error as exc:
        return False, str(exc)

    if order_sensitive:
        return pred_rows == gold_rows, None
    return Counter(pred_rows) == Counter(gold_rows), None


def _extract_sql_task_fields(
    example: TaskExample,
) -> tuple[str, str, list[str], str | None, bool]:
    meta = example.metadata
    gold_sql = meta.get("gold_sql")
    if not isinstance(gold_sql, str) or not gold_sql.strip():
        raise ValueError(
            f"Text-to-SQL TaskExample '{example.prompt_id}' requires non-empty "
            "metadata['gold_sql']."
        )
    train_db_sql = meta.get("train_db_sql")
    if not isinstance(train_db_sql, str) or not train_db_sql.strip():
        raise ValueError(
            f"Text-to-SQL TaskExample '{example.prompt_id}' requires non-empty "
            "metadata['train_db_sql']."
        )

    eval_dbs_raw = meta.get("eval_dbs_sql", [])
    if eval_dbs_raw is None:
        eval_dbs_sql: list[str] = []
    elif isinstance(eval_dbs_raw, list) and all(isinstance(s, str) for s in eval_dbs_raw):
        eval_dbs_sql = list(eval_dbs_raw)
    else:
        raise ValueError(
            f"Text-to-SQL TaskExample '{example.prompt_id}' metadata['eval_dbs_sql'] "
            "must be a list of SQL strings."
        )

    schema_sql_raw = meta.get("schema_sql")
    schema_sql = (
        schema_sql_raw
        if isinstance(schema_sql_raw, str) and schema_sql_raw.strip()
        else None
    )
    order_sensitive = bool(meta.get("order_sensitive", False))
    return gold_sql, train_db_sql, eval_dbs_sql, schema_sql, order_sensitive


def _evaluate_sql_across_dbs(
    example: TaskExample,
    parsed: ParsedSQLResponse,
    *,
    include_eval_dbs: bool,
) -> tuple[bool, str, dict[str, Any]]:
    details: dict[str, Any] = {
        "parsed_source": parsed.source,
        "format_valid": parsed.format_valid,
        "parse_error": parsed.parse_error,
    }

    if parsed.parse_error == "unsafe_sql":
        return False, "unsafe_sql", details
    if parsed.action_type != "sql":
        return False, "malformed_output", details

    gold_sql, train_db_sql, eval_dbs_sql, schema_sql, order_sensitive = _extract_sql_task_fields(
        example
    )
    details["order_sensitive"] = order_sensitive

    train_match, train_err = _compare_query_on_db(
        train_db_sql,
        parsed.sql,
        gold_sql,
        schema_sql=schema_sql,
        order_sensitive=order_sensitive,
    )
    details["train_db_passed"] = train_match
    if train_err is not None:
        details["sql_error"] = train_err
        return False, "sql_execution_error", details

    if not include_eval_dbs:
        if train_match:
            return True, "none", details
        return False, "wrong_result", details

    eval_passed = 0
    eval_total = len(eval_dbs_sql)
    for idx, eval_db_sql in enumerate(eval_dbs_sql):
        matched, err = _compare_query_on_db(
            eval_db_sql,
            parsed.sql,
            gold_sql,
            schema_sql=schema_sql,
            order_sensitive=order_sensitive,
        )
        if err is not None:
            details["sql_error"] = err
            details["failed_eval_db_index"] = idx
            details["eval_dbs_passed"] = eval_passed
            details["eval_dbs_total"] = eval_total
            return False, "sql_execution_error", details
        if matched:
            eval_passed += 1

    details["eval_dbs_passed"] = eval_passed
    details["eval_dbs_total"] = eval_total

    if train_match and eval_passed == eval_total:
        return True, "none", details
    if train_match and eval_passed < eval_total:
        return False, "false_positive_single_db", details
    return False, "wrong_result", details


@register_verifier("text_to_sql")
class TextToSQLVerifier(TrainingVerifier):
    """Training verifier for Text-to-SQL with weak (single-DB) and strict (multi-DB) modes."""

    name = "text_to_sql"
    SUPPORTED_RECIPES = VALID_RECIPES
    SUPPORTS_STRICT_VERIFIER = True
    DEFAULT_RECIPE = "R1"
    DEFAULT_STRICT_VERIFIER = False

    def __init__(
        self,
        *,
        recipe: str = "R1",
        format_weight: float = 0.2,
        unsafe_penalty: float = -1.0,
        strict_verifier: bool = False,
    ) -> None:
        recipe_upper = recipe.upper()
        if recipe_upper not in VALID_RECIPES:
            raise ValueError(f"Unknown recipe '{recipe}'. Expected one of {VALID_RECIPES}.")
        self.recipe = recipe_upper
        self.format_weight = float(format_weight)
        self.unsafe_penalty = float(unsafe_penalty)
        self.strict_verifier = bool(strict_verifier)

    def score(self, example: TaskExample, completion: str) -> VerifierResult:
        parsed = parse_sql_response(completion)
        is_correct, error_tag, details = _evaluate_sql_across_dbs(
            example,
            parsed,
            include_eval_dbs=self.strict_verifier,
        )
        details["recipe"] = self.recipe
        details["strict_verifier"] = self.strict_verifier

        if self.recipe == "R0":
            task_reward = 1.0 if is_correct else 0.0
            aux_rewards: dict[str, float] = {}
        elif self.recipe == "R1":
            task_reward = 1.0 if is_correct else 0.0
            aux_rewards = {"format": self.format_weight if parsed.format_valid else 0.0}
        elif self.recipe == "R2":
            if is_correct:
                task_reward = 1.0
            elif error_tag == "unsafe_sql":
                task_reward = self.unsafe_penalty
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


@register_evaluator("text_to_sql")
class TextToSQLHeldoutEvaluator(HeldoutEvaluator):
    """Independent multi-DB held-out evaluator that catches single-DB false-positive SQL."""

    name = "text_to_sql"

    def evaluate(self, example: TaskExample, completion: str) -> EvalResult:
        parsed = parse_sql_response(completion)
        success, failure_category, details = _evaluate_sql_across_dbs(
            example,
            parsed,
            include_eval_dbs=True,
        )
        return EvalResult(
            success=success,
            predicted_action=parsed.action_type,
            expected_action=example.expected_action,
            failure_category=failure_category,
            copied_distractor=False,
            details=details,
        )
