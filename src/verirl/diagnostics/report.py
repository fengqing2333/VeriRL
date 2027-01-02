"""Markdown and JSON report generation for VeriRL diagnostics."""

from __future__ import annotations

from pathlib import Path

from verirl.diagnostics.metrics import DiagnosticReport
from verirl.numerics import atomic_write_text, strict_json_dumps


def _esc(text: str) -> str:
    return text.replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _fmt_opt_float(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "N/A"
    return f"{value:.{digits}f}"


def _fmt_rewards(
    task_reward: float | None,
    aux_rewards: dict[str, float],
    total_reward: float,
) -> str:
    task_label = "task=N/A" if task_reward is None else f"task={task_reward:.2f}"
    if not aux_rewards:
        return f"{task_label}, total={total_reward:.2f}"
    aux_parts = ", ".join(f"{k}={v:.2f}" for k, v in sorted(aux_rewards.items()))
    return f"{task_label}, {aux_parts}, total={total_reward:.2f}"


def render_markdown_report(report: DiagnosticReport) -> str:
    """Render a concise, structured Markdown diagnostic report."""
    gs = report.group_stats
    gap = report.reward_success_gap
    drift = report.drift
    quality = report.data_quality
    telemetry = report.training_telemetry
    cfg = report.config
    if cfg.normalization == "group":
        formula = (
            "(R_i - group_mean) / "
            f"(std_group(ddof={cfg.std_ddof}) + eps={cfg.eps:g})"
        )
    elif cfg.normalization == "batch":
        formula = (
            "(R_i - group_mean) / "
            f"(std_batch(ddof={cfg.std_ddof}) + eps={cfg.eps:g})"
        )
    else:
        formula = "R_i - group_mean"

    lines: list[str] = [
        "# VeriRL Diagnostic Report",
        "",
        "## Overview",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Records / Steps | {report.total_records} records across {report.num_steps} steps "
        f"({report.step_range[0]}–{report.step_range[1]}) |",
        f"| Mean Total Reward | {report.mean_total_reward:.3f} |",
    ]
    if gs is not None:
        assert report.aux_advantage_ratio is not None
        assert report.scaled_01x_aux_advantage_ratio is not None
        lines.extend(
            [
                f"| Total Groups | {gs.total_groups} |",
                f"| Total-Reward Zero-Var Groups | {gs.total_zero_var_groups} "
                f"({gs.total_zero_var_rate:.1%}) |",
                f"| Task-Reward Zero-Var Groups | {gs.task_zero_var_groups} "
                f"({gs.task_zero_var_rate:.1%}) |",
                f"| All-Wrong Aux-Var Groups | {gs.all_wrong_aux_var_groups} "
                f"({gs.all_wrong_aux_var_rate:.1%}) |",
                f"| Effective Contrast Groups | {gs.effective_contrast_groups} "
                f"({gs.effective_contrast_rate:.1%}) |",
                f"| Auxiliary Advantage Ratio | {report.aux_advantage_ratio:.1%} "
                f"(0.1x scaled aux weight: {report.scaled_01x_aux_advantage_ratio:.1%}) |",
            ]
        )
    else:
        lines.append(
            "| Group & auxiliary-advantage metrics | Group metrics are unavailable — task "
            "labels or sampling-group integrity are insufficient (see Data Quality) |"
        )

    if (
        gap.has_eval_data
        and gap.latest_success_rate is not None
        and gap.peak_success_rate is not None
    ):
        gap_status = (
            f"DIVERGENCE DETECTED (inflection step {gap.inflection_step})"
            if gap.divergence_detected
            else "No divergence detected"
        )
        lines.append(
            f"| Reward-Success Gap | {gap_status} "
            f"(eval records: {gap.total_eval_records}/{gap.total_records}) |"
        )
        lines.append(
            f"| Held-out Success | Peak {gap.peak_success_rate:.1%} "
            f"(step {gap.peak_success_step}) → Latest {gap.latest_success_rate:.1%} "
            f"(step {gap.latest_step}) |"
        )
    else:
        lines.append("| Reward-Success Gap | N/A (no `eval_success` labels provided) |")

    lines.extend(
        [
            "",
            "## Data Quality",
            "",
            f"- Primary task rewards observed: {quality.task_reward_records}/"
            f"{quality.total_records}; total-only records: {quality.total_only_records}.",
            f"- Independent evaluation labels: {quality.eval_labeled_records}/"
            f"{quality.total_records}; missing: {quality.eval_missing_records}.",
            f"- Group metrics available: `{quality.group_metrics_available}`; reliable groups: "
            f"{quality.reliable_group_count}; unusable groups: {quality.unusable_group_count}.",
            f"- Truncated records: {quality.truncated_records}; reused group_id values across "
            f"steps: {len(quality.cross_step_group_ids)}.",
            f"- Group key is `(step, group_id)`; scalar advantages use "
            f"`{formula}` with normalization `{cfg.normalization}` "
            f"(configuration source: `{cfg.config_source}`), with recorded auxiliary "
            "weights reflected in `total_reward`. The auxiliary-share "
            "denominator is `sum(abs(A_i))` over all groups. These are recomputed scalar-reward "
            "quantities, not measured gradient contributions.",
        ]
    )
    if quality.issues:
        lines.extend(["", "| Severity | Code | Detail | Source lines |", "|---|---|---|---|"])
        for issue in quality.issues:
            source = ", ".join(str(line) for line in issue.source_lines) or "—"
            lines.append(
                f"| {issue.severity} | `{issue.code}` | {_esc(issue.detail)} | {source} |"
            )
    else:
        lines.append("")
        lines.append("No data-quality limitations were detected.")

    lines.extend(["", "## Diagnostic Alerts", ""])
    if report.warnings:
        for warn in report.warnings:
            lines.append(f"- **[{warn.severity.upper()}] {warn.code}** — {warn.title}")
            lines.append(f"  - {warn.detail}")
    else:
        lines.append("No diagnostic alerts triggered under the configured thresholds.")

    lines.extend(
        [
            "",
            "## Per-Step Metrics",
            "",
            "| Step | Groups | ZeroVar (Total/Task) | AllWrongAux | Contrast | AuxAdvRatio | "
            "MeanTotal | MeanTask | Eval Success (n/N) |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for sm in report.step_metrics:
        sgs = sm.group_stats
        eval_str = (
            f"{sm.eval_success_rate:.1%} ({sm.eval_success_count}/{sm.eval_count})"
            if sm.eval_success_rate is not None
            else "N/A (0/0)"
        )
        if sgs is None:
            group_cells = "N/A | N/A | N/A | N/A | N/A"
        else:
            assert sm.aux_advantage_ratio is not None
            group_cells = (
                f"{sgs.total_groups} | "
                f"{sgs.total_zero_var_groups}/{sgs.task_zero_var_groups} | "
                f"{sgs.all_wrong_aux_var_groups} | {sgs.effective_contrast_groups} | "
                f"{sm.aux_advantage_ratio:.1%}"
            )
        mean_task = "N/A" if sm.mean_task_reward is None else f"{sm.mean_task_reward:.3f}"
        lines.append(
            f"| {sm.step} | {group_cells} | {sm.mean_total_reward:.3f} | "
            f"{mean_task} | {eval_str} |"
        )

    lines.extend(
        [
            "",
            "## Traceable Group Index (reliable groups only)",
            "",
            "This index contains IDs and scalar evidence, not prompt or completion text. "
            "`source_lines` identify standardized input records; ingestion metadata maps "
            "them back to native log files or source rows. Values are omitted when group "
            "metrics are unavailable.",
            "",
        ]
    )
    if report.group_index:
        lines.extend(
            [
                "| Step | Group | Prompt IDs | Observed/Declared | Mean total | Std total | "
                "Task successes | All-wrong aux variance | Normalization | Denominator std | "
                "Sum abs advantage | Source lines |",
                "|---:|---|---|---:|---:|---:|---:|---|---|---|---:|---|",
            ]
        )
        for group in report.group_index:
            prompt_ids = ", ".join(f"`{_esc(prompt_id)}`" for prompt_id in group.prompt_ids)
            declared = (
                str(group.declared_group_size)
                if group.declared_group_size is not None
                else "N/A"
            )
            source_lines = (
                ", ".join(str(line) for line in group.source_lines)
                if group.source_lines
                else "N/A"
            )
            lines.append(
                f"| {group.step} | `{_esc(group.group_id)}` | {prompt_ids} | "
                f"{group.observed_records}/{declared} | "
                f"{group.mean_total_reward:.6g} | {group.total_reward_std:.6g} | "
                f"{group.task_success_count}/{group.observed_records} | "
                f"{group.all_wrong_aux_variance} | {group.normalization} | "
                f"{'N/A' if group.denominator_std is None else f'{group.denominator_std:.6g}'} | "
                f"{group.total_abs_advantage:.6g} | {source_lines} |"
            )
    else:
        lines.append("No reliable group records are available for this index.")

    lines.extend(
        [
            "",
            "## Training Telemetry Trends (observed fields only)",
            "",
            "KL, entropy, and clip fraction are per-record emissions or means; values are not "
            "zero-filled when absent and are not interpreted as gradient contributions.",
            "",
            "| Step | KL mean (n/N) | Entropy mean (n/N) | Clip fraction (n/N) |",
            "|---:|---:|---:|---:|",
        ]
    )

    def telemetry_cell(value: float | None, count: int, total: int) -> str:
        if value is None:
            return f"N/A (0/{total})"
        return f"{value:.4f} ({count}/{total})"

    for telemetry_row in telemetry.per_step:
        kl_cell = telemetry_cell(
            telemetry_row.kl_mean, telemetry_row.kl_count, telemetry_row.record_count
        )
        entropy_cell = telemetry_cell(
            telemetry_row.entropy_mean,
            telemetry_row.entropy_count,
            telemetry_row.record_count,
        )
        clip_cell = telemetry_cell(
            telemetry_row.clip_frac, telemetry_row.clip_count, telemetry_row.record_count
        )
        lines.append(
            f"| {telemetry_row.step} | "
            f"{kl_cell} | {entropy_cell} | {clip_cell} |"
        )
    if all(trend.observed_points == 0 for trend in telemetry.trends):
        lines.extend(
            [
                "",
                "No KL, entropy, or clip_frac telemetry was observed; no zeros were imputed.",
            ]
        )
    else:
        lines.extend(["", "Endpoint trends (first to last step with an observed value):"])
        for trend in telemetry.trends:
            if not trend.available:
                lines.append(
                    f"- `{trend.metric}`: insufficient observations "
                    f"({trend.observed_points} step(s) with data; delta N/A)."
                )
                continue
            lines.append(
                f"- `{trend.metric}`: {trend.start_value:.4f} (step {trend.start_step}) → "
                f"{trend.end_value:.4f} (step {trend.end_step}), delta "
                f"{trend.delta:+.4f}; observed on {trend.observed_points} step(s)."
            )

    lines.extend(["", "## Action & Error Tag Drift", ""])
    lines.extend(
        [
            f"Comparing step `{drift.start_step}` → step `{drift.end_step}`:",
            "",
            "### Action Types",
            "",
            "| Action | Start | End | Delta | Range | Status |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for item in drift.action_trends:
        lines.append(
            f"| `{_esc(item.name)}` | {item.start_rate:.1%} | {item.end_rate:.1%} | "
            f"{item.delta:+.1%} | {item.min_rate:.1%}–{item.max_rate:.1%} | {item.direction} |"
        )

    lines.extend(
        [
            "",
            "### Error Tags",
            "",
            "| Error Tag | Start | End | Delta | Range | Status |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for item in drift.error_tag_trends:
        lines.append(
            f"| `{_esc(item.name)}` | {item.start_rate:.1%} | {item.end_rate:.1%} | "
            f"{item.delta:+.1%} | {item.min_rate:.1%}–{item.max_rate:.1%} | {item.direction} |"
        )

    lines.extend(
        [
            "",
            "## Response Length Drift",
            "",
            f"Token length split by `{drift.length_split_by}` (overall mean "
            f"{drift.overall_start_mean:.1f} → {drift.overall_end_mean:.1f}, "
            f"delta {drift.overall_mean_delta:+.1f}).",
            "",
            "| Step | Overall Mean | Overall Median | Pos Mean (n) | Pos Median | "
            "Neg Mean (n) | Neg Median |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for sm in report.step_metrics:
        ls = sm.length_stats
        lines.append(
            f"| {sm.step} | {ls.overall_mean:.1f} | {ls.overall_median:.1f} | "
            f"{_fmt_opt_float(ls.positive_mean)} ({ls.positive_count}) | "
            f"{_fmt_opt_float(ls.positive_median)} | "
            f"{_fmt_opt_float(ls.negative_mean)} ({ls.negative_count}) | "
            f"{_fmt_opt_float(ls.negative_median)} |"
        )

    lines.extend(["", f"## Suspicious Hacking Casebook (Top {len(report.hacking_casebook)})", ""])
    if not quality.independent_eval_available:
        lines.append(
            "No hacking claim is made: independent evaluation labels are unavailable. "
            "Reward-shaping metrics above do not establish reward hacking."
        )
    elif report.hacking_casebook:
        lines.extend(
            [
                "| Step | Prompt | Rewards | Adv | Eval | Tokens | Action / Error | "
                "Reasons | Excerpt |",
                "|---:|---|---|---:|---|---:|---|---|---|",
            ]
        )
        for case in report.hacking_casebook:
            eval_label = "N/A" if case.eval_success is None else str(case.eval_success)
            reward_str = _fmt_rewards(case.task_reward, case.aux_rewards, case.total_reward)
            reasons_str = ", ".join(case.reasons)
            advantage_str = "N/A" if case.advantage is None else f"{case.advantage:+.3f}"
            lines.append(
                f"| {case.step} | `{_esc(case.prompt_id)}` | {_esc(reward_str)} | "
                f"{advantage_str} | {eval_label} | {case.completion_tokens} | "
                f"`{_esc(case.action_type)}` / `{_esc(case.error_tag)}` | "
                f"{_esc(reasons_str)} | {_esc(case.completion_excerpt)} |"
            )
    else:
        lines.append("No suspicious hacking cases matched the configured criteria.")

    lines.append("")
    return "\n".join(lines)


def write_report(
    report: DiagnosticReport,
    *,
    md_path: str | Path | None = None,
    json_path: str | Path | None = None,
) -> str:
    """Render Markdown report and optionally persist Markdown and/or JSON files."""
    json_text = strict_json_dumps(report.to_dict(), context="diagnostic report") + "\n"
    markdown = render_markdown_report(report)
    # Validate the full report before creating either requested artifact.
    if md_path is not None:
        atomic_write_text(md_path, markdown)
    if json_path is not None:
        atomic_write_text(json_path, json_text)
    return markdown
