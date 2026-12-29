"""Multi-run comparison engine powering ``verirl compare``.

CPU-only safe (no ``torch`` dependency). Supports comparing run directories
(auto-discovering ``summary.json`` / ``train_summary.json``, ``eval_in_domain.json``,
``eval_ood.json``, ``metrics.json`` / ``metrics.jsonl``, ``rollouts.jsonl``, and
per-prompt eval JSONL files) or direct JSON / JSONL artifacts.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from verirl.diagnostics import analyze_rollouts
from verirl.schema import load_rollouts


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
