"""Pluggable Training Verifiers and independent Held-out Evaluators."""

from verirl.verifiers import text_to_sql as text_to_sql  # Registers built-in 'text_to_sql'
from verirl.verifiers import tool_use as tool_use  # Registers built-in 'tool_use'
from verirl.verifiers import tool_use_v3 as tool_use_v3  # Registers built-in 'tool_use_v3'
from verirl.verifiers import tool_use_v4 as tool_use_v4  # Registers built-in 'tool_use_v4'
from verirl.verifiers.base import (
    AggregationMetadata,
    EvalResult,
    HeldoutEvaluator,
    PluginCapabilities,
    TaskExample,
    TrainingVerifier,
    VerifierResult,
    build_verifier,
    get_aggregation_metadata,
    get_aggregator,
    get_evaluator,
    get_plugin_capabilities,
    get_verifier,
    list_evaluators,
    list_plugin_capabilities,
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
from verirl.verifiers.tool_use_v4 import (
    ToolUseV4HeldoutEvaluator,
    ToolUseV4Verifier,
    compute_v4_metrics,
)

__all__ = [
    "AggregationMetadata",
    "EvalResult",
    "EvalSummary",
    "HeldoutEvaluator",
    "ParsedSQLResponse",
    "ParsedToolResponse",
    "PluginCapabilities",
    "PredictionRecord",
    "TaskExample",
    "TextToSQLHeldoutEvaluator",
    "TextToSQLVerifier",
    "ToolUseHeldoutEvaluator",
    "ToolUseV3HeldoutEvaluator",
    "ToolUseV3Verifier",
    "ToolUseV4HeldoutEvaluator",
    "ToolUseV4Verifier",
    "ToolUseVerifier",
    "TrainingVerifier",
    "V3_EVALUATOR_VERSION",
    "VALID_RECIPES",
    "VerifierResult",
    "build_verifier",
    "compute_v3_metrics",
    "compute_v4_metrics",
    "detect_copied_distractors",
    "evaluate_predictions",
    "get_aggregation_metadata",
    "get_aggregator",
    "get_evaluator",
    "get_plugin_capabilities",
    "get_verifier",
    "list_evaluators",
    "list_plugin_capabilities",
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
