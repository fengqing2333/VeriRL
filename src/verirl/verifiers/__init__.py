"""Pluggable Training Verifiers and independent Held-out Evaluators."""

from verirl.verifiers import text_to_sql as text_to_sql  # Registers built-in 'text_to_sql' plugin
from verirl.verifiers import tool_use as tool_use  # Registers built-in 'tool_use' plugin
from verirl.verifiers import tool_use_v3 as tool_use_v3  # Registers built-in 'tool_use_v3' plugin
from verirl.verifiers.base import (
    EvalResult,
    HeldoutEvaluator,
    TaskExample,
    TrainingVerifier,
    VerifierResult,
    get_evaluator,
    get_verifier,
    list_evaluators,
    list_verifiers,
    load_task_examples,
    register_evaluator,
    register_verifier,
    to_rollout_record,
)
from verirl.verifiers.evaluation import (
    EvalSummary,
    PredictionRecord,
    evaluate_predictions,
    load_predictions,
    render_eval_markdown,
    write_eval_report,
)
from verirl.verifiers.text_to_sql import (
    ParsedSQLResponse,
    TextToSQLHeldoutEvaluator,
    TextToSQLVerifier,
    parse_sql_response,
)
from verirl.verifiers.tool_use import (
    VALID_RECIPES,
    ParsedToolResponse,
    ToolUseHeldoutEvaluator,
    ToolUseVerifier,
    detect_copied_distractors,
    parse_tool_response,
)
from verirl.verifiers.tool_use_v3 import (
    V3_EVALUATOR_VERSION,
    ToolUseV3HeldoutEvaluator,
    ToolUseV3Verifier,
    compute_v3_metrics,
)

__all__ = [
    "EvalResult",
    "EvalSummary",
    "HeldoutEvaluator",
    "ParsedSQLResponse",
    "ParsedToolResponse",
    "PredictionRecord",
    "TaskExample",
    "TextToSQLHeldoutEvaluator",
    "TextToSQLVerifier",
    "ToolUseHeldoutEvaluator",
    "ToolUseV3HeldoutEvaluator",
    "ToolUseV3Verifier",
    "ToolUseVerifier",
    "TrainingVerifier",
    "V3_EVALUATOR_VERSION",
    "VALID_RECIPES",
    "VerifierResult",
    "compute_v3_metrics",
    "detect_copied_distractors",
    "evaluate_predictions",
    "get_evaluator",
    "get_verifier",
    "list_evaluators",
    "list_verifiers",
    "load_predictions",
    "load_task_examples",
    "parse_sql_response",
    "parse_tool_response",
    "register_evaluator",
    "register_verifier",
    "render_eval_markdown",
    "to_rollout_record",
    "write_eval_report",
]
