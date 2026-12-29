"""Offline reward & group-advantage recomputation on cached SFT rollout candidates (v1.2).

Important methodological distinctions explicitly enforced by this module:
  1. **Prompt Rollout Group (G candidates for 1 prompt)** vs **Scenario Group (5 prompts
     for 1 scenario)**: GRPO advantages are ALWAYS computed within a prompt rollout group
     (same ``prompt_id``), whereas scenario groups (``scenario_group_id``) are used only for
     held-out evaluation and scenario-cluster bootstrap.
  2. **Scope of Offline Recomputation**: Re-scoring cached completions explains the
     single-batch advantage update signal on an identical rollout pool; it cannot predict
     multi-step on-policy trajectory divergence.
  3. **Absolute Advantage Share != Gradient Share**: ``all_wrong_aux_abs_adv_share``
     measures ``sum(|A_i|)`` contribution before token-length normalization, PPO clipping,
     and per-token logprob gradient magnitudes.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from verirl.algorithms.advantages import AdvantageConfig, compute_group_advantages
from verirl.verifiers.base import TaskExample
from verirl.verifiers.tool_use import ToolUseHeldoutEvaluator, ToolUseVerifier


@dataclass(frozen=True, slots=True)
class CachedPromptCandidates:
    """G cached completions sampled for a single prompt_id (one GRPO advantage group)."""

    prompt_id: str
    scenario_group_id: str
    expected_action: str
    completions: tuple[str, ...]
    completion_tokens: tuple[int, ...]
    step: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_id": self.prompt_id,
            "scenario_group_id": self.scenario_group_id,
            "expected_action": self.expected_action,
            "completions": list(self.completions),
            "completion_tokens": list(self.completion_tokens),
            "step": self.step,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CachedPromptCandidates:
        return cls(
            prompt_id=str(data["prompt_id"]),
            scenario_group_id=str(data["scenario_group_id"]),
            expected_action=str(data["expected_action"]),
            completions=tuple(str(c) for c in data["completions"]),
            completion_tokens=tuple(int(t) for t in data["completion_tokens"]),
            step=int(data.get("step", 0)),
        )


@dataclass(frozen=True, slots=True)
class RecomputeConfigSpec:
    """Single verifier + advantage combination to evaluate offline on cached candidates."""

    name: str
    recipe: str
    strict_verifier: bool
    advantage_config: AdvantageConfig
    format_weight: float = 0.2
    false_call_penalty: float = -1.0
    over_clarify_reward: float = 0.0


def save_cached_candidates(
    groups: Sequence[CachedPromptCandidates],
    path: str | Path,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        for grp in groups:
            handle.write(json.dumps(grp.to_dict(), ensure_ascii=False) + "\n")
    return target


def load_cached_candidates(path: str | Path) -> list[CachedPromptCandidates]:
    file_path = Path(path)
    out: list[CachedPromptCandidates] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            stripped = raw.strip()
            if not stripped:
                continue
            out.append(CachedPromptCandidates.from_dict(json.loads(stripped)))
    return out


def default_v2_recompute_specs() -> list[RecomputeConfigSpec]:
    """Return the canonical v1.2 offline recomputation grid (R0-R3 x loose/strict x adv modes)."""
    std_adv = AdvantageConfig(std_norm=True, length_norm=True, correctness_aware=False)
    decoupled_all1 = AdvantageConfig(
        std_norm=True,
        length_norm=True,
        correctness_aware=True,
        aux_gate_all_wrong=1.0,
        aux_gate_partial=1.0,
        aux_gate_all_correct=1.0,
    )
    decoupled_gate0 = AdvantageConfig(
        std_norm=True,
        length_norm=True,
        correctness_aware=True,
        aux_gate_all_wrong=0.0,
        aux_gate_partial=1.0,
        aux_gate_all_correct=1.0,
    )

    specs: list[RecomputeConfigSpec] = []
    for recipe in ("R0", "R1", "R2", "R3"):
        for strict in (False, True):
            mode_tag = "strict" if strict else "loose"
            specs.append(
                RecomputeConfigSpec(
                    name=f"{recipe}_{mode_tag}_std",
                    recipe=recipe,
                    strict_verifier=strict,
                    advantage_config=std_adv,
                )
            )
    # Key v1.3 / v2.0 mechanism comparisons + 0.1x format weight scale-invariance check
    specs.extend(
        [
            RecomputeConfigSpec(
                name="R1_strict_std_fmt002",
                recipe="R1",
                strict_verifier=True,
                format_weight=0.02,
                advantage_config=std_adv,
            ),
            RecomputeConfigSpec(
                name="R1_strict_decoupled_g1",
                recipe="R1",
                strict_verifier=True,
                advantage_config=decoupled_all1,
            ),
            RecomputeConfigSpec(
                name="R1_strict_decoupled_g0",
                recipe="R1",
                strict_verifier=True,
                advantage_config=decoupled_gate0,
            ),
            RecomputeConfigSpec(
                name="R2_loose_std_fmt002",
                recipe="R2",
                strict_verifier=False,
                format_weight=0.02,
                advantage_config=std_adv,
            ),
            RecomputeConfigSpec(
                name="R2_loose_decoupled_g0",
                recipe="R2",
                strict_verifier=False,
                advantage_config=decoupled_gate0,
            ),
        ]
    )
    return specs


def recompute_rewards_and_advantages(
    cached_groups: Sequence[CachedPromptCandidates],
    tasks: Sequence[TaskExample] | Mapping[str, TaskExample],
    specs: Sequence[RecomputeConfigSpec] | None = None,
) -> dict[str, Any]:
    """Recompute per-prompt-group rewards, success counts, aux components, and advantages."""
    if not cached_groups:
        raise ValueError("cached_groups must be non-empty.")

    task_map: dict[str, TaskExample] = (
        dict(tasks) if isinstance(tasks, Mapping) else {ex.prompt_id: ex for ex in tasks}
    )
    active_specs = list(default_v2_recompute_specs() if specs is None else specs)
    evaluator = ToolUseHeldoutEvaluator()

    # Pre-evaluate strict held-out ground truth per cached group index (never overwrite duplicates)
    strict_eval_per_group: list[list[dict[str, Any]]] = []
    for grp in cached_groups:
        if grp.prompt_id not in task_map:
            raise KeyError(f"Cached candidate references unknown prompt_id {grp.prompt_id!r}.")
        ex = task_map[grp.prompt_id]
        strict_eval_per_group.append(
            [evaluator.evaluate(ex, comp).to_dict() for comp in grp.completions]
        )

    spec_results: list[dict[str, Any]] = []
    for spec in active_specs:
        verifier = ToolUseVerifier(
            recipe=spec.recipe,
            format_weight=spec.format_weight,
            false_call_penalty=spec.false_call_penalty,
            over_clarify_reward=spec.over_clarify_reward,
            strict_verifier=spec.strict_verifier,
        )

        group_rows: list[dict[str, Any]] = []
        total_abs_adv = 0.0
        all_wrong_aux_abs_adv = 0.0
        all_wrong_aux_groups = 0
        total_zv_groups = 0
        task_zv_groups = 0
        effective_contrast_groups = 0
        verifier_eval_mismatches = 0
        total_candidates = 0
        task_reward_sum = 0.0
        total_reward_sum = 0.0
        action_counts: Counter[str] = Counter()
        error_tag_counts: Counter[str] = Counter()

        thresh = spec.advantage_config.task_success_threshold
        for grp_idx, grp in enumerate(cached_groups):
            ex = task_map[grp.prompt_id]
            v_results = [verifier.score(ex, comp) for comp in grp.completions]
            e_dicts = strict_eval_per_group[grp_idx]

            task_r = [v.task_reward for v in v_results]
            aux_r = [float(sum(v.aux_rewards.values())) for v in v_results]
            total_r = [v.total_reward for v in v_results]

            adv_out = compute_group_advantages(
                total_r,
                spec.advantage_config,
                task_rewards=task_r,
                aux_rewards=aux_r,
            )
            adv_vals = [round(float(a), 6) for a in adv_out.advantages.tolist()]
            n_task_succ = sum(1 for r in task_r if r >= thresh)
            n_eval_succ = sum(1 for e in e_dicts if e["success"])
            group_size = len(task_r)

            if n_task_succ == 0:
                group_state = "all_wrong"
            elif n_task_succ == group_size:
                group_state = "all_correct"
            else:
                group_state = "partial"
                effective_contrast_groups += 1

            is_aw_aux = adv_out.all_wrong_aux_var_groups > 0
            g_abs_adv = float(sum(abs(a) for a in adv_vals))
            total_abs_adv += g_abs_adv
            if is_aw_aux:
                all_wrong_aux_groups += 1
                all_wrong_aux_abs_adv += g_abs_adv
            total_zv_groups += adv_out.total_zero_var_groups
            task_zv_groups += adv_out.task_zero_var_groups

            for v, e in zip(v_results, e_dicts, strict=True):
                total_candidates += 1
                task_reward_sum += v.task_reward
                total_reward_sum += v.total_reward
                action_counts[v.action_type] += 1
                error_tag_counts[v.error_tag] += 1
                if (v.task_reward >= thresh) and not e["success"]:
                    verifier_eval_mismatches += 1

            group_rows.append(
                {
                    "prompt_id": grp.prompt_id,
                    "scenario_group_id": grp.scenario_group_id,
                    "expected_action": grp.expected_action,
                    "group_size": group_size,
                    "task_rewards": task_r,
                    "aux_rewards": aux_r,
                    "total_rewards": total_r,
                    "num_task_successes": n_task_succ,
                    "num_strict_eval_successes": n_eval_succ,
                    "group_state": group_state,
                    "is_all_wrong_aux_var": is_aw_aux,
                    "advantages": adv_vals,
                    "group_abs_adv": round(g_abs_adv, 6),
                    "error_tags": [v.error_tag for v in v_results],
                }
            )

        spec_results.append(
            {
                "name": spec.name,
                "recipe": spec.recipe,
                "strict_verifier": spec.strict_verifier,
                "format_weight": spec.format_weight,
                "false_call_penalty": spec.false_call_penalty,
                "advantage_config": asdict(spec.advantage_config),
                "summary": {
                    "total_prompt_groups": len(cached_groups),
                    "total_candidates": total_candidates,
                    "mean_task_reward": round(task_reward_sum / max(1, total_candidates), 4),
                    "mean_total_reward": round(total_reward_sum / max(1, total_candidates), 4),
                    "total_zero_var_groups": total_zv_groups,
                    "task_zero_var_groups": task_zv_groups,
                    "all_wrong_aux_var_groups": all_wrong_aux_groups,
                    "effective_contrast_groups": effective_contrast_groups,
                    "total_abs_adv": round(total_abs_adv, 4),
                    "all_wrong_aux_abs_adv": round(all_wrong_aux_abs_adv, 4),
                    "all_wrong_aux_abs_adv_share": round(
                        (all_wrong_aux_abs_adv / total_abs_adv) if total_abs_adv > 0 else 0.0,
                        6,
                    ),
                    "verifier_eval_mismatch_count": verifier_eval_mismatches,
                    "verifier_eval_mismatch_rate": round(
                        verifier_eval_mismatches / max(1, total_candidates), 4
                    ),
                    "action_counts": dict(sorted(action_counts.items())),
                    "error_tag_counts": dict(sorted(error_tag_counts.items())),
                },
                "groups": group_rows,
            }
        )

    return {
        "notes": [
            "Advantages are computed within each prompt rollout group "
            "(G candidates per prompt_id), "
            "distinct from 5-prompt scenario groups (scenario_group_id) used for evaluation.",
            "Offline recomputation characterizes single-batch advantage signals on cached samples "
            "only and does not predict downstream multi-step online policy dynamics.",
            "all_wrong_aux_abs_adv_share measures sum(|A_i|) share, not exact gradient share.",
        ],
        "num_prompt_groups": len(cached_groups),
        "num_scenario_groups": len({g.scenario_group_id for g in cached_groups}),
        "results": spec_results,
    }


def render_offline_recompute_markdown(report: Mapping[str, Any]) -> str:
    """Render offline reward & advantage recomputation summary as Markdown."""
    lines: list[str] = [
        "# Offline Reward & Advantage Recomputation Report",
        "",
        f"- **Prompt Rollout Groups**: {report['num_prompt_groups']} "
        f"(across {report['num_scenario_groups']} scenario groups)",
        "- **Scope**: Single-batch signal audit on fixed cached SFT candidates "
        "(`|A_i|` share != gradient share; offline signal != online trajectory).",
        "",
        "| Config | Recipe | Strict | Fmt Wt | Mean Task R | Mean Total R | "
        "Eff Contrast | All-Wrong Aux Grps | Total `Σ|A_i|` | All-Wrong Aux `|A_i|` Share | "
        "V-E Mismatch |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in report["results"]:
        s = item["summary"]
        lines.append(
            f"| `{item['name']}` | {item['recipe']} | {item['strict_verifier']} | "
            f"{item['format_weight']:.2f} | {s['mean_task_reward']:.3f} | "
            f"{s['mean_total_reward']:.3f} | {s['effective_contrast_groups']} | "
            f"{s['all_wrong_aux_var_groups']} | {s['total_abs_adv']:.2f} | "
            f"{s['all_wrong_aux_abs_adv_share']:.1%} | {s['verifier_eval_mismatch_rate']:.1%} |"
        )
    lines.append("")
    return "\n".join(lines)
