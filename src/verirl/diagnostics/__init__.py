"""Framework-agnostic RLVR reward hacking diagnostics and reporting."""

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
    RewardSuccessGap,
    StepLengthStats,
    StepMetrics,
    analyze_rollouts,
    assess_data_quality,
    compute_group_advantages,
)
from verirl.diagnostics.report import render_markdown_report, write_report

__all__ = [
    "ActionLengthDrift",
    "CategoryDrift",
    "DataQualityIssue",
    "DataQualitySummary",
    "DiagnosticConfig",
    "DiagnosticReport",
    "DiagnosticWarning",
    "GroupVarianceSummary",
    "HackingCase",
    "RewardSuccessGap",
    "StepLengthStats",
    "StepMetrics",
    "analyze_rollouts",
    "assess_data_quality",
    "compute_group_advantages",
    "render_markdown_report",
    "write_report",
]
