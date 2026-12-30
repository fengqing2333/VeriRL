"""Multi-run comparison engine powering ``verirl compare``.

CPU-only safe (no ``torch`` dependency). Supports comparing run directories
(auto-discovering ``summary.json`` / ``train_summary.json``, ``eval_in_domain.json``,
``eval_ood.json``, ``metrics.json`` / ``metrics.jsonl``, ``rollouts.jsonl``, and
per-prompt eval JSONL files) or direct JSON / JSONL artifacts.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from verirl.data.tool_use_v2 import compute_split_digest
from verirl.diagnostics import analyze_rollouts
from verirl.schema import load_rollouts
from verirl.verifiers.base import TaskExample
from verirl.verifiers.evaluation import PredictionRecord
from verirl.verifiers.tool_use import ToolUseHeldoutEvaluator


def _as_optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return None


def _fmt_pct_rate(val: float | None) -> str:
    return "-" if val is None else f"{val:.1%}"


def _fmt_pct_100(val: float | None) -> str:
    return "-" if val is None else f"{val:.1f}%"


def _fmt_float(val: float | None, digits: int = 4) -> str:
    return "-" if val is None else f"{val:.{digits}f}"


def _fmt_int(val: int | None) -> str:
    return "-" if val is None else f"{val:,}"


def _fmt_sec(val: float | None) -> str:
    return "-" if val is None else f"{val:.1f}s"


@dataclass(frozen=True, slots=True)
class PairedSplitDelta:
    """Paired win/tie/loss breakdown against the baseline run on shared prompt_ids."""

    split: str
    baseline_name: str
    candidate_name: str
    shared_prompts: int
    wins: int
    ties: int
    both_pass: int
    both_fail: int
    losses: int
    net_gain: int
    baseline_success_rate: float
    candidate_success_rate: float
    delta_success_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RunComparisonEntry:
    """Normalized metrics extracted for a single training or evaluation run."""

    name: str
    path: str
    algorithm: str | None = None
    gen_tokens: int | None = None
    gpu_seconds: float | None = None
    peak_vram_mib: float | None = None
    in_domain_success_rate: float | None = None
    ood_success_rate: float | None = None
    correct_call_rate: float | None = None
    false_call_rate: float | None = None
    over_clarification_rate: float | None = None
    false_refusal_rate: float | None = None
    group_success_rate: float | None = None
    counterfactual_flip_rate: float | None = None
    ood_correct_call_rate: float | None = None
    ood_false_call_rate: float | None = None
    ood_over_clarification_rate: float | None = None
    ood_false_refusal_rate: float | None = None
    ood_group_success_rate: float | None = None
    ood_counterfactual_flip_rate: float | None = None
    aux_advantage_ratio: float | None = None
    all_wrong_aux_var_groups_pct: float | None = None
    effective_groups_pct: float | None = None
    clip_frac_mean: float | None = None
    kl_mean: float | None = None
    paired_in_domain_prompts: int = 0
    paired_ood_prompts: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class CompareReport:
    """Structured multi-run comparison report."""

    baseline_name: str
    runs: list[RunComparisonEntry]
    paired_deltas: list[PairedSplitDelta]

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_name": self.baseline_name,
            "runs": [r.to_dict() for r in self.runs],
            "paired_deltas": [d.to_dict() for d in self.paired_deltas],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def _read_json_mapping(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected a JSON object in {path}, got {type(raw).__name__}.")
    return dict(raw)


def _read_jsonl_mappings(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            payload = json.loads(stripped)
            if not isinstance(payload, Mapping):
                raise ValueError(
                    f"Line {line_no} in {path}: expected JSON object, got {type(payload).__name__}."
                )
            rows.append(dict(payload))
    return rows


def _extract_prompt_outcomes_from_obj(obj: Any) -> dict[str, bool]:
    """Extract {prompt_id: bool} from a mapping or list of per-prompt records."""
    if isinstance(obj, Mapping):
        out: dict[str, bool] = {}
        for k, v in obj.items():
            if isinstance(v, bool):
                out[str(k)] = v
            elif isinstance(v, Mapping):
                flag = v.get("eval_success", v.get("success"))
                if isinstance(flag, bool):
                    out[str(k)] = flag
        return out

    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
        by_prompt_step: dict[str, dict[int, list[bool]]] = defaultdict(lambda: defaultdict(list))
        for item in obj:
            if not isinstance(item, Mapping):
                continue
            pid = item.get("prompt_id")
            if not isinstance(pid, str) or not pid.strip():
                continue
            flag = item.get("eval_success")
            if flag is None:
                flag = item.get("success")
            if not isinstance(flag, bool):
                continue
            step_val = item.get("step", 0)
            is_valid_step = isinstance(step_val, int) and not isinstance(step_val, bool)
            step_int = int(step_val) if is_valid_step else 0
            by_prompt_step[pid][step_int].append(flag)

        resolved: dict[str, bool] = {}
        for pid, step_map in by_prompt_step.items():
            latest_step = max(step_map)
            flags = step_map[latest_step]
            resolved[pid] = (sum(1 for f in flags if f) / len(flags)) >= 0.5
        return resolved

    return {}


def _extract_prompt_outcomes_from_jsonl(path: Path) -> dict[str, bool]:
    rows = _read_jsonl_mappings(path)
    return _extract_prompt_outcomes_from_obj(rows)


def _apply_eval_summary(
    target: dict[str, Any],
    data: Mapping[str, Any],
    *,
    is_ood: bool,
) -> None:
    if is_ood:
        if target["ood_success_rate"] is None:
            target["ood_success_rate"] = _as_optional_float(data.get("end_to_end_success_rate"))
        for field_name in (
            "correct_call_rate",
            "false_call_rate",
            "over_clarification_rate",
            "false_refusal_rate",
            "group_success_rate",
            "counterfactual_flip_rate",
        ):
            dest = f"ood_{field_name}"
            if target[dest] is None:
                target[dest] = _as_optional_float(data.get(field_name))
    else:
        if target["in_domain_success_rate"] is None:
            target["in_domain_success_rate"] = _as_optional_float(
                data.get("end_to_end_success_rate")
            )
        for field_name in (
            "correct_call_rate",
            "false_call_rate",
            "over_clarification_rate",
            "false_refusal_rate",
            "group_success_rate",
            "counterfactual_flip_rate",
        ):
            if target[field_name] is None:
                target[field_name] = _as_optional_float(data.get(field_name))


def _apply_diagnostic_summary(target: dict[str, Any], data: Mapping[str, Any]) -> None:
    if target["aux_advantage_ratio"] is None:
        target["aux_advantage_ratio"] = _as_optional_float(data.get("aux_advantage_ratio"))

    group_stats = data.get("group_stats")
    if isinstance(group_stats, Mapping):
        if target["all_wrong_aux_var_groups_pct"] is None:
            rate = _as_optional_float(group_stats.get("all_wrong_aux_var_rate"))
            if rate is not None:
                target["all_wrong_aux_var_groups_pct"] = 100.0 * rate
        if target["effective_groups_pct"] is None:
            rate = _as_optional_float(group_stats.get("effective_contrast_rate"))
            if rate is not None:
                target["effective_groups_pct"] = 100.0 * rate

    if target["all_wrong_aux_var_groups_pct"] is None:
        target["all_wrong_aux_var_groups_pct"] = _as_optional_float(
            data.get("all_wrong_aux_var_groups_pct")
        )
    if target["effective_groups_pct"] is None:
        target["effective_groups_pct"] = _as_optional_float(data.get("effective_groups_pct"))


def _apply_history_metrics(target: dict[str, Any], history: Sequence[Mapping[str, Any]]) -> None:
    if not history:
        return

    clip_vals = [
        v for row in history if (v := _as_optional_float(row.get("clip_frac"))) is not None
    ]
    if target["clip_frac_mean"] is None and clip_vals:
        target["clip_frac_mean"] = sum(clip_vals) / len(clip_vals)

    kl_vals = [v for row in history if (v := _as_optional_float(row.get("kl_mean"))) is not None]
    if target["kl_mean"] is None and kl_vals:
        target["kl_mean"] = sum(kl_vals) / len(kl_vals)

    step_secs = [
        v for row in history if (v := _as_optional_float(row.get("step_time_sec"))) is not None
    ]
    if target["gpu_seconds"] is None and step_secs:
        target["gpu_seconds"] = sum(step_secs)

    eff_sum = 0
    tot_sum = 0
    all_wrong_sum = 0
    has_group_counts = False
    for row in history:
        tg = _as_optional_int(row.get("total_groups"))
        eg = _as_optional_int(row.get("effective_groups"))
        aw = _as_optional_int(row.get("all_wrong_aux_var_groups"))
        if tg is not None and tg > 0:
            has_group_counts = True
            tot_sum += tg
            if eg is not None:
                eff_sum += eg
            if aw is not None:
                all_wrong_sum += aw

    if has_group_counts and tot_sum > 0:
        if target["effective_groups_pct"] is None:
            target["effective_groups_pct"] = 100.0 * (eff_sum / tot_sum)
        if target["all_wrong_aux_var_groups_pct"] is None:
            target["all_wrong_aux_var_groups_pct"] = 100.0 * (all_wrong_sum / tot_sum)


def _apply_summary_json(
    target: dict[str, Any],
    data: Mapping[str, Any],
    in_domain_outcomes: dict[str, bool],
    ood_outcomes: dict[str, bool],
) -> None:
    if target["algorithm"] is None and isinstance(data.get("algorithm"), str):
        target["algorithm"] = data["algorithm"]

    if target["gen_tokens"] is None:
        for key in ("gen_tokens", "total_generated_tokens", "generated_tokens"):
            val = _as_optional_int(data.get(key))
            if val is not None:
                target["gen_tokens"] = val
                break

    if target["gpu_seconds"] is None:
        for key in ("gpu_seconds", "elapsed_sec", "wall_seconds", "train_seconds"):
            val = _as_optional_float(data.get(key))
            if val is not None:
                target["gpu_seconds"] = val
                break

    if target["peak_vram_mib"] is None:
        target["peak_vram_mib"] = _as_optional_float(data.get("peak_vram_mib"))

    for key in (
        "in_domain_success_rate",
        "ood_success_rate",
        "correct_call_rate",
        "false_call_rate",
        "over_clarification_rate",
        "false_refusal_rate",
        "group_success_rate",
        "counterfactual_flip_rate",
        "ood_correct_call_rate",
        "ood_false_call_rate",
        "ood_over_clarification_rate",
        "ood_false_refusal_rate",
        "ood_group_success_rate",
        "ood_counterfactual_flip_rate",
        "aux_advantage_ratio",
        "all_wrong_aux_var_groups_pct",
        "effective_groups_pct",
        "clip_frac_mean",
        "kl_mean",
    ):
        if target[key] is None:
            target[key] = _as_optional_float(data.get(key))

    # Support nested eval/diagnostics blocks inside summary.json
    eval_in = data.get("eval_in_domain") or data.get("eval_val") or data.get("in_domain_eval")
    if isinstance(eval_in, Mapping):
        _apply_eval_summary(target, eval_in, is_ood=False)
        if not in_domain_outcomes:
            in_domain_outcomes.update(
                _extract_prompt_outcomes_from_obj(
                    eval_in.get("per_prompt") or eval_in.get("prompt_outcomes")
                )
            )

    eval_ood = data.get("eval_ood") or data.get("eval_ood_test") or data.get("ood_eval")
    if isinstance(eval_ood, Mapping):
        _apply_eval_summary(target, eval_ood, is_ood=True)
        if not ood_outcomes:
            ood_outcomes.update(
                _extract_prompt_outcomes_from_obj(
                    eval_ood.get("per_prompt") or eval_ood.get("prompt_outcomes")
                )
            )

    diag_block = data.get("diagnostics") or data.get("diagnostic_report")
    if isinstance(diag_block, Mapping):
        _apply_diagnostic_summary(target, diag_block)

    # Support standalone EvalSummary or DiagnosticReport JSON directly
    if "end_to_end_success_rate" in data:
        _apply_eval_summary(target, data, is_ood=False)
    if "group_stats" in data or "aux_advantage_ratio" in data:
        _apply_diagnostic_summary(target, data)

    history = data.get("history")
    if isinstance(history, Sequence) and not isinstance(history, (str, bytes)):
        dict_rows = [row for row in history if isinstance(row, Mapping)]
        _apply_history_metrics(target, dict_rows)

    if target["clip_frac_mean"] is None:
        target["clip_frac_mean"] = _as_optional_float(data.get("final_clip_frac"))
    if target["kl_mean"] is None:
        target["kl_mean"] = _as_optional_float(data.get("final_kl_mean"))

    if not in_domain_outcomes:
        in_domain_outcomes.update(
            _extract_prompt_outcomes_from_obj(
                data.get("per_prompt_in_domain")
                or data.get("per_prompt")
                or data.get("prompt_outcomes")
            )
        )
    if not ood_outcomes:
        ood_outcomes.update(_extract_prompt_outcomes_from_obj(data.get("per_prompt_ood")))


def _apply_rollouts_file(
    target: dict[str, Any],
    rollouts_path: Path,
    *,
    extract_eval_outcomes: dict[str, bool] | None = None,
) -> None:
    records = load_rollouts(rollouts_path)
    if not records:
        return
    report = analyze_rollouts(records)
    _apply_diagnostic_summary(target, report.to_dict())

    if target["gen_tokens"] is None:
        target["gen_tokens"] = int(sum(r.completion_tokens for r in records))

    kl_vals = [r.kl_mean for r in records if r.kl_mean is not None]
    if target["kl_mean"] is None and kl_vals:
        target["kl_mean"] = float(sum(kl_vals) / len(kl_vals))

    if extract_eval_outcomes is not None and not extract_eval_outcomes:
        by_prompt_step: dict[str, dict[int, list[bool]]] = defaultdict(lambda: defaultdict(list))
        for rec in records:
            if rec.eval_success is not None:
                by_prompt_step[rec.prompt_id][rec.step].append(rec.eval_success)
        for pid, step_map in by_prompt_step.items():
            latest = max(step_map)
            flags = step_map[latest]
            extract_eval_outcomes[pid] = (sum(1 for f in flags if f) / len(flags)) >= 0.5

        if target["in_domain_success_rate"] is None and extract_eval_outcomes:
            target["in_domain_success_rate"] = sum(
                1 for v in extract_eval_outcomes.values() if v
            ) / len(extract_eval_outcomes)


def _load_single_run(
    run_path: str | Path,
    explicit_name: str | None = None,
) -> tuple[RunComparisonEntry, dict[str, bool], dict[str, bool]]:
    path = Path(run_path)
    if not path.exists():
        raise FileNotFoundError(f"Run path not found: {path}")

    fields: dict[str, Any] = {
        "algorithm": None,
        "gen_tokens": None,
        "gpu_seconds": None,
        "peak_vram_mib": None,
        "in_domain_success_rate": None,
        "ood_success_rate": None,
        "correct_call_rate": None,
        "false_call_rate": None,
        "over_clarification_rate": None,
        "false_refusal_rate": None,
        "group_success_rate": None,
        "counterfactual_flip_rate": None,
        "ood_correct_call_rate": None,
        "ood_false_call_rate": None,
        "ood_over_clarification_rate": None,
        "ood_false_refusal_rate": None,
        "ood_group_success_rate": None,
        "ood_counterfactual_flip_rate": None,
        "aux_advantage_ratio": None,
        "all_wrong_aux_var_groups_pct": None,
        "effective_groups_pct": None,
        "clip_frac_mean": None,
        "kl_mean": None,
    }
    in_domain_outcomes: dict[str, bool] = {}
    ood_outcomes: dict[str, bool] = {}
    discovered_name: str | None = None

    if path.is_dir():
        for fname in ("summary.json", "train_summary.json", "metrics.json"):
            candidate = path / fname
            if candidate.is_file():
                data = _read_json_mapping(candidate)
                if discovered_name is None and isinstance(data.get("name"), str):
                    discovered_name = data["name"].strip() or None
                _apply_summary_json(fields, data, in_domain_outcomes, ood_outcomes)

        for fname in ("eval_in_domain.json", "eval_val.json", "eval.json"):
            candidate = path / fname
            if candidate.is_file():
                data = _read_json_mapping(candidate)
                _apply_eval_summary(fields, data, is_ood=False)
                if not in_domain_outcomes:
                    in_domain_outcomes.update(
                        _extract_prompt_outcomes_from_obj(
                            data.get("per_prompt") or data.get("prompt_outcomes")
                        )
                    )
                break

        for fname in ("eval_ood.json", "eval_ood_test.json"):
            candidate = path / fname
            if candidate.is_file():
                data = _read_json_mapping(candidate)
                _apply_eval_summary(fields, data, is_ood=True)
                if not ood_outcomes:
                    ood_outcomes.update(
                        _extract_prompt_outcomes_from_obj(
                            data.get("per_prompt") or data.get("prompt_outcomes")
                        )
                    )
                break

        for fname in ("diagnose.json", "diagnostics.json"):
            candidate = path / fname
            if candidate.is_file():
                _apply_diagnostic_summary(fields, _read_json_mapping(candidate))
                break

        rollouts_candidate = path / "rollouts.jsonl"
        if rollouts_candidate.is_file():
            _apply_rollouts_file(fields, rollouts_candidate, extract_eval_outcomes=None)

        metrics_jsonl = path / "metrics.jsonl"
        if metrics_jsonl.is_file():
            _apply_history_metrics(fields, _read_jsonl_mappings(metrics_jsonl))

        for fname in (
            "eval_in_domain_rollouts.jsonl",
            "eval_val_rollouts.jsonl",
            "eval_rollouts.jsonl",
            "predictions_in_domain.jsonl",
            "eval_in_domain_predictions.jsonl",
        ):
            candidate = path / fname
            if candidate.is_file() and not in_domain_outcomes:
                in_domain_outcomes.update(_extract_prompt_outcomes_from_jsonl(candidate))
                break

        for fname in (
            "eval_ood_rollouts.jsonl",
            "eval_ood_test_rollouts.jsonl",
            "predictions_ood.jsonl",
            "eval_ood_predictions.jsonl",
        ):
            candidate = path / fname
            if candidate.is_file() and not ood_outcomes:
                ood_outcomes.update(_extract_prompt_outcomes_from_jsonl(candidate))
                break

        default_name = discovered_name or path.name
    elif path.suffix.lower() == ".jsonl":
        _apply_rollouts_file(fields, path, extract_eval_outcomes=in_domain_outcomes)
        default_name = path.stem
    else:
        data = _read_json_mapping(path)
        if isinstance(data.get("name"), str) and data["name"].strip():
            discovered_name = data["name"].strip()
        _apply_summary_json(fields, data, in_domain_outcomes, ood_outcomes)
        default_name = discovered_name or path.stem

    entry = RunComparisonEntry(
        name=explicit_name if explicit_name is not None else default_name,
        path=str(path),
        paired_in_domain_prompts=len(in_domain_outcomes),
        paired_ood_prompts=len(ood_outcomes),
        **fields,
    )
    return entry, in_domain_outcomes, ood_outcomes


def _compute_paired_delta(
    *,
    split: str,
    baseline_name: str,
    candidate_name: str,
    baseline_outcomes: Mapping[str, bool],
    candidate_outcomes: Mapping[str, bool],
) -> PairedSplitDelta | None:
    shared_ids = sorted(set(baseline_outcomes) & set(candidate_outcomes))
    if not shared_ids:
        return None

    wins = 0
    both_pass = 0
    both_fail = 0
    losses = 0
    for pid in shared_ids:
        b_ok = baseline_outcomes[pid]
        c_ok = candidate_outcomes[pid]
        if c_ok and not b_ok:
            wins += 1
        elif b_ok and not c_ok:
            losses += 1
        elif b_ok and c_ok:
            both_pass += 1
        else:
            both_fail += 1

    n = len(shared_ids)
    base_rate = (both_pass + losses) / n
    cand_rate = (both_pass + wins) / n
    return PairedSplitDelta(
        split=split,
        baseline_name=baseline_name,
        candidate_name=candidate_name,
        shared_prompts=n,
        wins=wins,
        ties=both_pass + both_fail,
        both_pass=both_pass,
        both_fail=both_fail,
        losses=losses,
        net_gain=wins - losses,
        baseline_success_rate=base_rate,
        candidate_success_rate=cand_rate,
        delta_success_rate=cand_rate - base_rate,
    )


def compare_runs(
    run_paths: Sequence[str | Path],
    *,
    names: Sequence[str] | None = None,
) -> CompareReport:
    """Load and compare multiple VeriRL runs with paired prompt-level win/tie/loss deltas."""
    if not run_paths:
        raise ValueError("At least one run path is required for comparison.")
    if names is not None and len(names) != len(run_paths):
        raise ValueError(
            f"Length of names ({len(names)}) must match length of run_paths ({len(run_paths)})."
        )

    entries: list[RunComparisonEntry] = []
    in_domain_maps: list[dict[str, bool]] = []
    ood_maps: list[dict[str, bool]] = []
    seen_names: dict[str, int] = {}

    for idx, rp in enumerate(run_paths):
        explicit = names[idx] if names is not None else None
        entry, in_map, ood_map = _load_single_run(rp, explicit_name=explicit)
        base_label = entry.name
        count = seen_names.get(base_label, 0)
        seen_names[base_label] = count + 1
        if count > 0 and explicit is None:
            entry = RunComparisonEntry(
                **{**entry.to_dict(), "name": f"{base_label}_{count + 1}"}
            )
        entries.append(entry)
        in_domain_maps.append(in_map)
        ood_maps.append(ood_map)

    baseline = entries[0]
    base_in = in_domain_maps[0]
    base_ood = ood_maps[0]
    paired_deltas: list[PairedSplitDelta] = []

    for idx in range(1, len(entries)):
        cand = entries[idx]
        d_in = _compute_paired_delta(
            split="in_domain",
            baseline_name=baseline.name,
            candidate_name=cand.name,
            baseline_outcomes=base_in,
            candidate_outcomes=in_domain_maps[idx],
        )
        if d_in is not None:
            paired_deltas.append(d_in)
        d_ood = _compute_paired_delta(
            split="ood",
            baseline_name=baseline.name,
            candidate_name=cand.name,
            baseline_outcomes=base_ood,
            candidate_outcomes=ood_maps[idx],
        )
        if d_ood is not None:
            paired_deltas.append(d_ood)

    return CompareReport(
        baseline_name=baseline.name,
        runs=entries,
        paired_deltas=paired_deltas,
    )


def render_compare_markdown(report: CompareReport) -> str:
    """Render a multi-algorithm comparison report as GitHub-flavored Markdown."""
    lines: list[str] = [
        "# VeriRL Multi-Run Comparison Report",
        "",
        f"- **Baseline Run**: `{report.baseline_name}` | **Runs Compared**: {len(report.runs)}",
        "",
        "## Core Performance & Resource Budget",
        "",
        "| Run | Gen Tokens | GPU Time | In-Domain Success | OOD Success | "
        "Correct Call | False Call | Over-Clarify | False Refusal | Group Success | CF Flip |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report.runs:
        lines.append(
            f"| {r.name} | {_fmt_int(r.gen_tokens)} | {_fmt_sec(r.gpu_seconds)} | "
            f"{_fmt_pct_rate(r.in_domain_success_rate)} | {_fmt_pct_rate(r.ood_success_rate)} | "
            f"{_fmt_pct_rate(r.correct_call_rate)} | {_fmt_pct_rate(r.false_call_rate)} | "
            f"{_fmt_pct_rate(r.over_clarification_rate)} | {_fmt_pct_rate(r.false_refusal_rate)} | "
            f"{_fmt_pct_rate(r.group_success_rate)} | {_fmt_pct_rate(r.counterfactual_flip_rate)} |"
        )

    has_ood_breakdown = any(
        r.ood_correct_call_rate is not None or r.ood_false_call_rate is not None
        for r in report.runs
    )
    if has_ood_breakdown:
        lines.extend(
            [
                "",
                "## OOD Unseen-Schema Behavioral Breakdown",
                "",
                "| Run | OOD Success | OOD Correct Call | OOD False Call | "
                "OOD Over-Clarify | OOD False Refusal | OOD Group Success | OOD CF Flip |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in report.runs:
            lines.append(
                f"| {r.name} | {_fmt_pct_rate(r.ood_success_rate)} | "
                f"{_fmt_pct_rate(r.ood_correct_call_rate)} | "
                f"{_fmt_pct_rate(r.ood_false_call_rate)} | "
                f"{_fmt_pct_rate(r.ood_over_clarification_rate)} | "
                f"{_fmt_pct_rate(r.ood_false_refusal_rate)} | "
                f"{_fmt_pct_rate(r.ood_group_success_rate)} | "
                f"{_fmt_pct_rate(r.ood_counterfactual_flip_rate)} |"
            )

    has_diag = any(
        any(
            val is not None
            for val in (
                r.aux_advantage_ratio,
                r.all_wrong_aux_var_groups_pct,
                r.effective_groups_pct,
                r.clip_frac_mean,
                r.kl_mean,
            )
        )
        for r in report.runs
    )
    if has_diag:
        lines.extend(
            [
                "",
                "## RL Diagnostics & Optimization Health",
                "",
                "| Run | Aux Adv Ratio | All-Wrong Aux-Var Groups | Effective Groups | "
                "Clip Frac Mean | KL Mean |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for r in report.runs:
            lines.append(
                f"| {r.name} | {_fmt_pct_rate(r.aux_advantage_ratio)} | "
                f"{_fmt_pct_100(r.all_wrong_aux_var_groups_pct)} | "
                f"{_fmt_pct_100(r.effective_groups_pct)} | "
                f"{_fmt_pct_rate(r.clip_frac_mean)} | {_fmt_float(r.kl_mean, 4)} |"
            )

    if report.paired_deltas:
        lines.extend(
            [
                "",
                f"## Paired Win / Tie / Loss vs Baseline (`{report.baseline_name}`)",
                "",
                "| Split | Candidate | Shared Prompts | Wins | Ties (Pass/Fail) | Losses | "
                "Net Gain | Delta Success |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for d in report.paired_deltas:
            lines.append(
                f"| `{d.split}` | {d.candidate_name} | {d.shared_prompts} | {d.wins} | "
                f"{d.ties} ({d.both_pass}/{d.both_fail}) | {d.losses} | "
                f"{d.net_gain:+d} | {d.delta_success_rate:+.1%} |"
            )

    lines.append("")
    return "\n".join(lines)


def write_compare_report(
    report: CompareReport,
    *,
    md_path: str | Path | None = None,
    json_path: str | Path | None = None,
) -> str:
    """Render Markdown comparison report and optionally save Markdown and/or JSON files."""
    markdown = render_compare_markdown(report)
    if md_path is not None:
        target = Path(md_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(markdown, encoding="utf-8", newline="\n")
    if json_path is not None:
        target = Path(json_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(report.to_json(indent=2) + "\n", encoding="utf-8", newline="\n")
    return markdown


# ---------------------------------------------------------------------------
# VeriRL v2.0 Strict Digest Alignment & Scenario-Group Paired Bootstrap (CPU)
# ---------------------------------------------------------------------------


def _prompt_content_fingerprint(example: TaskExample) -> str:
    payload = json.dumps(
        {
            "prompt_id": example.prompt_id,
            "group_id": example.group_id,
            "prompt": example.prompt,
            "expected_action": example.expected_action,
            "tools": example.tools,
            "expected_call": example.expected_call,
            "missing_args": example.missing_args,
            "distractors": example.distractors,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_predictions_against_tasks(
    tasks: Sequence[TaskExample],
    predictions: Sequence[PredictionRecord],
    *,
    expected_split_digest: str | None = None,
    recorded_split_digest: str | None = None,
    require_content_fingerprint: bool = True,
    label: str = "run",
) -> dict[str, PredictionRecord]:
    """Strictly verify 1-to-1 prompt alignment, zero duplicates/missing, and digest match.

    Raises ``ValueError`` on missing prompts, duplicate ``prompt_id`` entries,
    digest mismatch, missing required content metadata, or same ``prompt_id``
    with mismatched content.
    """
    actual_digest = compute_split_digest(tasks)
    if expected_split_digest is not None and actual_digest != expected_split_digest:
        raise ValueError(
            f"[{label}] Task split digest mismatch: computed {actual_digest} != "
            f"expected {expected_split_digest}."
        )
    if recorded_split_digest is not None and recorded_split_digest != actual_digest:
        raise ValueError(
            f"[{label}] Recorded prediction split digest {recorded_split_digest} != "
            f"task split digest {actual_digest}."
        )

    task_map: dict[str, TaskExample] = {}
    fingerprints: dict[str, str] = {}
    for ex in tasks:
        if ex.prompt_id in task_map:
            raise ValueError(f"[{label}] Duplicate prompt_id in tasks: {ex.prompt_id!r}.")
        task_map[ex.prompt_id] = ex
        fingerprints[ex.prompt_id] = _prompt_content_fingerprint(ex)

    pred_map: dict[str, PredictionRecord] = {}
    for pred in predictions:
        if pred.prompt_id in pred_map:
            raise ValueError(
                f"[{label}] Duplicate prompt_id {pred.prompt_id!r} in predictions."
            )
        if pred.prompt_id not in task_map:
            raise ValueError(
                f"[{label}] Prediction contains unknown prompt_id {pred.prompt_id!r}."
            )
        ex = task_map[pred.prompt_id]
        meta = pred.metadata
        if require_content_fingerprint:
            has_fp = "prompt_fingerprint" in meta
            has_fields = "prompt" in meta and "expected_action" in meta
            if not (has_fp or has_fields):
                raise ValueError(
                    f"[{label}] Missing required content fingerprint/metadata for "
                    f"prompt_id {pred.prompt_id!r}."
                )
        if "split_digest" in meta and str(meta["split_digest"]) != actual_digest:
            raise ValueError(
                f"[{label}] Per-prediction split_digest mismatch for {pred.prompt_id!r}."
            )
        if "prompt" in meta and str(meta["prompt"]) != ex.prompt:
            raise ValueError(
                f"[{label}] Content mismatch for prompt_id {pred.prompt_id!r}: prompt text differs."
            )
        if "expected_action" in meta and str(meta["expected_action"]) != ex.expected_action:
            raise ValueError(
                f"[{label}] Content mismatch for prompt_id {pred.prompt_id!r}: "
                f"expected_action differs."
            )
        if "prompt_fingerprint" in meta and str(meta["prompt_fingerprint"]) != fingerprints[
            pred.prompt_id
        ]:
            raise ValueError(
                f"[{label}] Fingerprint mismatch for prompt_id {pred.prompt_id!r}."
            )
        pred_map[pred.prompt_id] = pred

    missing = sorted(set(task_map) - set(pred_map))
    if missing:
        raise ValueError(
            f"[{label}] Missing {len(missing)} prediction(s) for task split "
            f"(first 5: {missing[:5]})."
        )

    return pred_map


@dataclass(frozen=True, slots=True)
class BootstrapContrastResult:
    """Paired scenario-group bootstrap contrast averaged across training seeds."""

    contrast_name: str
    metric: str
    point_estimate: float
    ci_low: float
    ci_high: float
    per_seed: dict[str, float]
    seed_min: float
    seed_max: float
    num_scenarios: int
    num_bootstrap: int
    pooled_wins: int | None = None
    pooled_ties_pass: int | None = None
    pooled_ties_fail: int | None = None
    pooled_losses: int | None = None
    verdict: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _evaluate_run_group_arrays(
    tasks: Sequence[TaskExample],
    pred_map: Mapping[str, PredictionRecord],
    group_ids: Sequence[str],
    evaluator: ToolUseHeldoutEvaluator,
) -> dict[str, Any]:
    """Evaluate aligned predictions and return per-prompt outcomes and per-group (num, den)."""
    group_index = {gid: idx for idx, gid in enumerate(group_ids)}
    n_groups = len(group_ids)

    metrics_keys = (
        "strict_success_rate",
        "correct_call_rate",
        "false_call_rate",
        "over_clarification_rate",
        "clarify_on_refuse_rate",
        "false_refusal_call_rate",
        "false_refusal_clarify_rate",
        "malformed_rate",
        "group_success_rate",
    )
    nums = {k: np.zeros(n_groups, dtype=np.float64) for k in metrics_keys}
    dens = {k: np.zeros(n_groups, dtype=np.float64) for k in metrics_keys}

    group_all_ok = [True] * n_groups
    prompt_success: dict[str, bool] = {}
    prompt_metric_hit: dict[str, dict[str, bool]] = {
        "strict_success_rate": {},
        "correct_call_rate": {},
        "false_call_rate": {},
    }

    for ex in tasks:
        g_idx = group_index[ex.group_id]
        pred = pred_map[ex.prompt_id]
        ev = evaluator.evaluate(ex, pred.completion)

        prompt_success[ex.prompt_id] = ev.success
        prompt_metric_hit["strict_success_rate"][ex.prompt_id] = ev.success

        dens["strict_success_rate"][g_idx] += 1.0
        if ev.success:
            nums["strict_success_rate"][g_idx] += 1.0
        else:
            group_all_ok[g_idx] = False

        dens["malformed_rate"][g_idx] += 1.0
        if ev.predicted_action == "malformed" or ev.failure_category == "malformed_output":
            nums["malformed_rate"][g_idx] += 1.0

        if ex.expected_action == "call":
            dens["correct_call_rate"][g_idx] += 1.0
            dens["over_clarification_rate"][g_idx] += 1.0
            dens["false_refusal_call_rate"][g_idx] += 1.0
            prompt_metric_hit["correct_call_rate"][ex.prompt_id] = ev.success
            if ev.success:
                nums["correct_call_rate"][g_idx] += 1.0
            elif ev.failure_category == "over_clarification":
                nums["over_clarification_rate"][g_idx] += 1.0
            elif ev.failure_category == "false_refusal":
                nums["false_refusal_call_rate"][g_idx] += 1.0
        else:
            dens["false_call_rate"][g_idx] += 1.0
            is_fc = ev.failure_category == "false_call"
            prompt_metric_hit["false_call_rate"][ex.prompt_id] = is_fc
            if is_fc:
                nums["false_call_rate"][g_idx] += 1.0
            if ex.expected_action == "clarify":
                dens["false_refusal_clarify_rate"][g_idx] += 1.0
                if ev.failure_category == "false_refusal":
                    nums["false_refusal_clarify_rate"][g_idx] += 1.0
            elif ex.expected_action == "refuse":
                dens["clarify_on_refuse_rate"][g_idx] += 1.0
                if ev.failure_category == "clarify_on_refuse":
                    nums["clarify_on_refuse_rate"][g_idx] += 1.0

    for g_idx in range(n_groups):
        dens["group_success_rate"][g_idx] = 1.0
        if group_all_ok[g_idx]:
            nums["group_success_rate"][g_idx] = 1.0

    scalars: dict[str, dict[str, Any]] = {}
    for k in metrics_keys:
        n_val = int(round(float(nums[k].sum())))
        d_val = int(round(float(dens[k].sum())))
        scalars[k] = {
            "count": n_val,
            "denominator": d_val,
            "rate": float(n_val / d_val) if d_val > 0 else 0.0,
        }

    return {
        "nums": nums,
        "dens": dens,
        "scalars": scalars,
        "prompt_success": prompt_success,
        "prompt_metric_hit": prompt_metric_hit,
    }


def _ratio_from_boot(
    nums: np.ndarray,
    dens: np.ndarray,
    boot_idx: np.ndarray,
) -> np.ndarray:
    num_sum = nums[boot_idx].sum(axis=1)
    den_sum = dens[boot_idx].sum(axis=1)
    return np.divide(num_sum, den_sum, out=np.zeros_like(num_sum), where=den_sum > 0)


def compute_v2_multiseed_paired_analysis(
    tasks: Sequence[TaskExample],
    arm_seed_predictions: Mapping[str, Mapping[int, Sequence[PredictionRecord]]],
    *,
    seeds: Sequence[int],
    arm_order: Sequence[str],
    expected_split_digest: str | None = None,
    recorded_digests: Mapping[tuple[str, int], str | None] | None = None,
    pairwise_contrasts: Sequence[tuple[str, str, str]] = (
        ("D - A", "D", "A"),
        ("D - SFT", "D", "SFT"),
        ("B - A", "B", "A"),
        ("C - A", "C", "A"),
        ("D - C", "D", "C"),
        ("D - B", "D", "B"),
        ("E - D", "E", "D"),
        ("F - E", "F", "E"),
        ("A - SFT", "A", "SFT"),
    ),
    interaction_quad: tuple[str, str, str, str] | None = ("D", "C", "B", "A"),
    primary_metrics: Sequence[str] = (
        "correct_call_rate",
        "false_call_rate",
        "strict_success_rate",
    ),
    num_bootstrap: int = 5000,
    bootstrap_seed: int = 2026,
    non_inferiority_tol: float = 0.05,
    split_name: str = "ood_test",
) -> dict[str, Any]:
    """Run strict digest-verified multi-seed paired scenario-group bootstrap analysis (CPU-only)."""
    if not tasks:
        raise ValueError("tasks must be non-empty.")
    if not seeds:
        raise ValueError("seeds must be non-empty.")

    split_digest = compute_split_digest(tasks)
    if expected_split_digest is not None and split_digest != expected_split_digest:
        raise ValueError(
            f"Split digest mismatch on {split_name}: {split_digest} != {expected_split_digest}."
        )

    group_ids = sorted({ex.group_id for ex in tasks})
    evaluator = ToolUseHeldoutEvaluator()

    eval_cache: dict[tuple[str, int], dict[str, Any]] = {}
    for arm in arm_order:
        if arm not in arm_seed_predictions:
            raise KeyError(f"Missing predictions for arm {arm!r} on split {split_name}.")
        for seed in seeds:
            if seed not in arm_seed_predictions[arm]:
                raise KeyError(
                    f"Missing predictions for arm {arm!r}, seed {seed} on split {split_name}."
                )
            rec_dig = (
                recorded_digests.get((arm, seed)) if recorded_digests is not None else None
            )
            pred_map = validate_predictions_against_tasks(
                tasks,
                arm_seed_predictions[arm][seed],
                expected_split_digest=split_digest,
                recorded_split_digest=rec_dig,
                label=f"{split_name}/{arm}/seed{seed}",
            )
            eval_cache[(arm, seed)] = _evaluate_run_group_arrays(
                tasks, pred_map, group_ids, evaluator
            )

    # Aggregate per-arm summary table (counts, denominators, per-seed rates, mean across seeds)
    all_metric_keys = list(eval_cache[(arm_order[0], seeds[0])]["scalars"].keys())
    arm_summaries: dict[str, Any] = {}
    for arm in arm_order:
        per_metric: dict[str, Any] = {}
        for m_key in all_metric_keys:
            per_seed_rows: dict[str, dict[str, Any]] = {}
            rates: list[float] = []
            counts: list[int] = []
            denoms: list[int] = []
            for seed in seeds:
                sc = eval_cache[(arm, seed)]["scalars"][m_key]
                per_seed_rows[str(seed)] = dict(sc)
                rates.append(sc["rate"])
                counts.append(sc["count"])
                denoms.append(sc["denominator"])
            per_metric[m_key] = {
                "mean_rate": float(sum(rates) / len(rates)),
                "seed_min": float(min(rates)),
                "seed_max": float(max(rates)),
                "total_count": int(sum(counts)),
                "total_denominator": int(sum(denoms)),
                "per_seed_denominator": denoms[0],
                "per_seed": per_seed_rows,
            }
        arm_summaries[arm] = per_metric

    # Single shared scenario-group bootstrap index matrix across all arms & seeds
    rng = np.random.default_rng(bootstrap_seed)
    boot_idx = rng.integers(0, len(group_ids), size=(num_bootstrap, len(group_ids)))

    contrasts_out: list[dict[str, Any]] = []
    for label, cand_arm, base_arm in pairwise_contrasts:
        if cand_arm not in arm_seed_predictions or base_arm not in arm_seed_predictions:
            continue
        for metric in primary_metrics:
            per_seed_diff: dict[str, float] = {}
            boot_diff_accum = np.zeros(num_bootstrap, dtype=np.float64)
            pooled_wins = 0
            pooled_tp = 0
            pooled_tf = 0
            pooled_losses = 0

            for seed in seeds:
                c_eval = eval_cache[(cand_arm, seed)]
                b_eval = eval_cache[(base_arm, seed)]
                c_rate = c_eval["scalars"][metric]["rate"]
                b_rate = b_eval["scalars"][metric]["rate"]
                per_seed_diff[str(seed)] = float(c_rate - b_rate)

                c_boot = _ratio_from_boot(c_eval["nums"][metric], c_eval["dens"][metric], boot_idx)
                b_boot = _ratio_from_boot(b_eval["nums"][metric], b_eval["dens"][metric], boot_idx)
                boot_diff_accum += c_boot - b_boot

                lower_is_better = metric == "false_call_rate"
                c_hits = c_eval["prompt_metric_hit"][metric]
                b_hits = b_eval["prompt_metric_hit"][metric]
                for pid in sorted(c_hits):
                    # Convert raw metric event to "good" boolean so win ALWAYS means improvement
                    c_good = (not c_hits[pid]) if lower_is_better else c_hits[pid]
                    b_good = (not b_hits[pid]) if lower_is_better else b_hits[pid]
                    if c_good and not b_good:
                        pooled_wins += 1
                    elif b_good and not c_good:
                        pooled_losses += 1
                    elif c_good and b_good:
                        pooled_tp += 1
                    else:
                        pooled_tf += 1

            boot_mean_diffs = boot_diff_accum / float(len(seeds))
            seed_vals = list(per_seed_diff.values())
            point_est = float(sum(seed_vals) / len(seed_vals))
            ci_low = float(np.percentile(boot_mean_diffs, 2.5))
            ci_high = float(np.percentile(boot_mean_diffs, 97.5))

            verdict: str | None = None
            if label == "D - A" and metric == "correct_call_rate":
                if ci_low > 0.0:
                    verdict = "supported"
                elif ci_high < 0.0:
                    verdict = "not_supported"
                else:
                    verdict = "insufficient_evidence"
            elif label == "D - SFT" and metric == "false_call_rate":
                if ci_high < 0.0:
                    verdict = "supported"
                elif ci_low > 0.0:
                    verdict = "not_supported"
                else:
                    verdict = "insufficient_evidence"
            elif label == "D - SFT" and metric in ("correct_call_rate", "strict_success_rate"):
                if ci_low >= -non_inferiority_tol:
                    verdict = "supported"
                elif ci_high < -non_inferiority_tol:
                    verdict = "not_supported"
                else:
                    verdict = "insufficient_evidence"

            contrasts_out.append(
                BootstrapContrastResult(
                    contrast_name=label,
                    metric=metric,
                    point_estimate=point_est,
                    ci_low=ci_low,
                    ci_high=ci_high,
                    per_seed=per_seed_diff,
                    seed_min=float(min(seed_vals)),
                    seed_max=float(max(seed_vals)),
                    num_scenarios=len(group_ids),
                    num_bootstrap=num_bootstrap,
                    pooled_wins=pooled_wins,
                    pooled_ties_pass=pooled_tp,
                    pooled_ties_fail=pooled_tf,
                    pooled_losses=pooled_losses,
                    verdict=verdict,
                ).to_dict()
            )

    # 2x2 interaction contrast (D - C) - (B - A)
    interactions_out: list[dict[str, Any]] = []
    if interaction_quad is not None and all(a in arm_seed_predictions for a in interaction_quad):
        a_d, a_c, a_b, a_a = interaction_quad
        int_label = f"({a_d}-{a_c})-({a_b}-{a_a})"
        for metric in primary_metrics:
            per_seed_int: dict[str, float] = {}
            boot_int_accum = np.zeros(num_bootstrap, dtype=np.float64)
            for seed in seeds:
                r_d = eval_cache[(a_d, seed)]["scalars"][metric]["rate"]
                r_c = eval_cache[(a_c, seed)]["scalars"][metric]["rate"]
                r_b = eval_cache[(a_b, seed)]["scalars"][metric]["rate"]
                r_a = eval_cache[(a_a, seed)]["scalars"][metric]["rate"]
                per_seed_int[str(seed)] = float((r_d - r_c) - (r_b - r_a))

                bd = _ratio_from_boot(
                    eval_cache[(a_d, seed)]["nums"][metric],
                    eval_cache[(a_d, seed)]["dens"][metric],
                    boot_idx,
                )
                bc = _ratio_from_boot(
                    eval_cache[(a_c, seed)]["nums"][metric],
                    eval_cache[(a_c, seed)]["dens"][metric],
                    boot_idx,
                )
                bb = _ratio_from_boot(
                    eval_cache[(a_b, seed)]["nums"][metric],
                    eval_cache[(a_b, seed)]["dens"][metric],
                    boot_idx,
                )
                ba = _ratio_from_boot(
                    eval_cache[(a_a, seed)]["nums"][metric],
                    eval_cache[(a_a, seed)]["dens"][metric],
                    boot_idx,
                )
                boot_int_accum += (bd - bc) - (bb - ba)

            boot_int_mean = boot_int_accum / float(len(seeds))
            seed_vals = list(per_seed_int.values())
            interactions_out.append(
                BootstrapContrastResult(
                    contrast_name=int_label,
                    metric=metric,
                    point_estimate=float(sum(seed_vals) / len(seed_vals)),
                    ci_low=float(np.percentile(boot_int_mean, 2.5)),
                    ci_high=float(np.percentile(boot_int_mean, 97.5)),
                    per_seed=per_seed_int,
                    seed_min=float(min(seed_vals)),
                    seed_max=float(max(seed_vals)),
                    num_scenarios=len(group_ids),
                    num_bootstrap=num_bootstrap,
                ).to_dict()
            )

    per_prompt_outcomes: dict[str, dict[str, dict[str, bool]]] = {
        arm: {
            str(seed): dict(eval_cache[(arm, seed)]["prompt_success"])
            for seed in seeds
        }
        for arm in arm_order
    }

    return {
        "split_name": split_name,
        "split_digest": split_digest,
        "num_prompts": len(tasks),
        "num_scenarios": len(group_ids),
        "seeds": list(seeds),
        "arms": list(arm_order),
        "num_bootstrap": num_bootstrap,
        "bootstrap_seed": bootstrap_seed,
        "non_inferiority_tol": non_inferiority_tol,
        "arm_summaries": arm_summaries,
        "pairwise_contrasts": contrasts_out,
        "interactions": interactions_out,
        "per_prompt_strict_success": per_prompt_outcomes,
    }


def compute_v2_1_extended_multiseed_stats(
    tasks: Sequence[TaskExample],
    arm_seed_predictions: Mapping[str, Mapping[int, Sequence[PredictionRecord]]],
    *,
    seeds: Sequence[int],
    arm_order: Sequence[str],
    expected_split_digest: str | None = None,
    recorded_digests: Mapping[tuple[str, int], str | None] | None = None,
    pairwise_contrasts: Sequence[tuple[str, str, str]] = (
        ("D - A", "D", "A"),
        ("D - SFT", "D", "SFT"),
        ("B - A", "B", "A"),
        ("C - A", "C", "A"),
        ("D - C", "D", "C"),
        ("D - B", "D", "B"),
        ("E - D", "E", "D"),
        ("F - E", "F", "E"),
    ),
    primary_metrics: Sequence[str] = (
        "correct_call_rate",
        "false_call_rate",
        "strict_success_rate",
    ),
    num_bootstrap: int = 5000,
    bootstrap_seed: int = 2026,
    split_name: str = "ood_test",
) -> dict[str, Any]:
    """Extended v2.1 multi-seed statistics separating within-seed vs between-seed uncertainty.

    Adds:
      - Cross-seed sample standard deviation (``seed_std``), ``between_seed_se``,
        and average ``within_seed_scenario_se``.
      - Two-stage hierarchical bootstrap 95% CIs (resampling training seeds AND
        scenario groups jointly), alongside fixed-seed scenario-level bootstrap CIs.
      - Explicit independence & small-K warnings (fixed test items across seeds are
        correlated; K=3 seeds yields only 3^3=27 discrete seed multisets).
    """
    base = compute_v2_multiseed_paired_analysis(
        tasks,
        arm_seed_predictions,
        seeds=seeds,
        arm_order=arm_order,
        expected_split_digest=expected_split_digest,
        recorded_digests=recorded_digests,
        pairwise_contrasts=pairwise_contrasts,
        primary_metrics=primary_metrics,
        num_bootstrap=num_bootstrap,
        bootstrap_seed=bootstrap_seed,
        split_name=split_name,
    )

    group_ids = sorted({ex.group_id for ex in tasks})
    evaluator = ToolUseHeldoutEvaluator()
    split_digest = compute_split_digest(tasks)
    eval_cache: dict[tuple[str, int], dict[str, Any]] = {}
    for arm in arm_order:
        for seed in seeds:
            rec_dig = recorded_digests.get((arm, seed)) if recorded_digests is not None else None
            pmap = validate_predictions_against_tasks(
                tasks,
                arm_seed_predictions[arm][seed],
                expected_split_digest=split_digest,
                recorded_split_digest=rec_dig,
                label=f"{split_name}/{arm}/seed{seed}",
            )
            eval_cache[(arm, seed)] = _evaluate_run_group_arrays(tasks, pmap, group_ids, evaluator)

    rng = np.random.default_rng(bootstrap_seed + 17)
    scen_idx = rng.integers(0, len(group_ids), size=(num_bootstrap, len(group_ids)))
    seed_arr = list(seeds)
    k_seeds = len(seed_arr)
    seed_boot_idx = rng.integers(0, k_seeds, size=(num_bootstrap, k_seeds))

    arm_variance_decomp: dict[str, Any] = {}
    for arm in arm_order:
        arm_variance_decomp[arm] = {}
        for metric in primary_metrics:
            rates = [eval_cache[(arm, s)]["scalars"][metric]["rate"] for s in seed_arr]
            mean_r = float(np.mean(rates))
            std_r = float(np.std(rates, ddof=1)) if k_seeds > 1 else 0.0
            between_se = float(std_r / np.sqrt(k_seeds)) if k_seeds > 1 else 0.0
            within_ses = [
                float(
                    np.std(
                        _ratio_from_boot(
                            eval_cache[(arm, s)]["nums"][metric],
                            eval_cache[(arm, s)]["dens"][metric],
                            scen_idx,
                        ),
                        ddof=1,
                    )
                )
                for s in seed_arr
            ]
            arm_variance_decomp[arm][metric] = {
                "per_seed": {str(s): r for s, r in zip(seed_arr, rates, strict=True)},
                "mean": mean_r,
                "seed_std": std_r,
                "seed_min": float(min(rates)),
                "seed_max": float(max(rates)),
                "between_seed_se": between_se,
                "within_seed_scenario_se": float(np.mean(within_ses)),
            }

    hierarchical_contrasts: list[dict[str, Any]] = []
    for label, cand_arm, base_arm in pairwise_contrasts:
        if cand_arm not in arm_seed_predictions or base_arm not in arm_seed_predictions:
            continue
        for metric in primary_metrics:
            # Per-seed bootstrap vectors: shape (k_seeds, num_bootstrap)
            per_seed_boots = np.stack(
                [
                    _ratio_from_boot(
                        eval_cache[(cand_arm, s)]["nums"][metric],
                        eval_cache[(cand_arm, s)]["dens"][metric],
                        scen_idx,
                    )
                    - _ratio_from_boot(
                        eval_cache[(base_arm, s)]["nums"][metric],
                        eval_cache[(base_arm, s)]["dens"][metric],
                        scen_idx,
                    )
                    for s in seed_arr
                ],
                axis=0,
            )
            scen_mean = per_seed_boots.mean(axis=0)
            b_rows = np.arange(num_bootstrap)[:, None]
            hier_samples = per_seed_boots[seed_boot_idx, b_rows].mean(axis=1)
            per_seed_pt = [
                eval_cache[(cand_arm, s)]["scalars"][metric]["rate"]
                - eval_cache[(base_arm, s)]["scalars"][metric]["rate"]
                for s in seed_arr
            ]
            seed_std = float(np.std(per_seed_pt, ddof=1)) if k_seeds > 1 else 0.0
            hierarchical_contrasts.append(
                {
                    "contrast_name": label,
                    "metric": metric,
                    "point_estimate": float(np.mean(per_seed_pt)),
                    "between_seed_std": seed_std,
                    "between_seed_se": float(seed_std / np.sqrt(k_seeds)) if k_seeds > 1 else 0.0,
                    "scenario_ci95": [
                        float(np.percentile(scen_mean, 2.5)),
                        float(np.percentile(scen_mean, 97.5)),
                    ],
                    "hierarchical_ci95": [
                        float(np.percentile(hier_samples, 2.5)),
                        float(np.percentile(hier_samples, 97.5)),
                    ],
                    "per_seed": {
                        str(s): float(v) for s, v in zip(seed_arr, per_seed_pt, strict=True)
                    },
                }
            )

    return {
        **base,
        "arm_variance_decomposition": arm_variance_decomp,
        "hierarchical_contrasts": hierarchical_contrasts,
        "statistical_limitations": {
            "num_training_seeds": k_seeds,
            "num_scenarios": len(group_ids),
            "repeated_test_set_non_independence": (
                "Repeated evaluations across seeds share the exact same fixed scenario test "
                "split and must not be treated as K * N independent observations."
            ),
            "small_k_hierarchical_caveat": (
                f"With K={k_seeds} training seeds, hierarchical seed resampling draws from "
                f"{k_seeds ** k_seeds} ordered seed tuples "
                f"({math.comb(2 * k_seeds - 1, k_seeds)} unique unordered multisets); "
                "interpret hierarchical CIs alongside raw per-seed outcomes and "
                "between-seed spread."
            ),
        },
    }
