"""Framework-agnostic RLVR reward hacking diagnostics and reporting."""

from verirl.diagnostics.gradients import (
    CosineResult,
    GradientDiagnostics,
    diagnose_gradients,
)
from verirl.diagnostics.metrics import (
    ActionLengthDrift,
    CategoryDrift,
    DataQualityIssue,
    DataQualitySummary,
    DiagnosticConfig,
    DiagnosticReport,
    DiagnosticWarning,
    GroupVarianceSummary,
    HackingCase,
    MetricTrend,
    RewardSuccessGap,
    StepLengthStats,
    StepMetrics,
    StepTelemetry,
    TrainingTelemetrySummary,
    analyze_rollouts,
    assess_data_quality,
    compute_group_advantages,
)
from verirl.diagnostics.report import render_markdown_report, write_report

__all__ = [
    "ActionLengthDrift",
    "CategoryDrift",
    "CosineResult",
    "DataQualityIssue",
    "DataQualitySummary",
    "DiagnosticConfig",
    "DiagnosticReport",
    "DiagnosticWarning",
    "GroupVarianceSummary",
    "GradientDiagnostics",
    "HackingCase",
    "MetricTrend",
    "RewardSuccessGap",
    "StepTelemetry",
    "StepLengthStats",
    "StepMetrics",
    "TrainingTelemetrySummary",
    "analyze_rollouts",
    "assess_data_quality",
    "compute_group_advantages",
    "diagnose_gradients",
    "render_markdown_report",
    "write_report",
]
