"""CPU-only 2-step smoke test & sanitized public sample exporter for VeriRL V3 reproducibility.

Runs completely without GPU or external downloads in <10 seconds:
  1. Generates a small synthetic V3 minimal-pair pilot & verifies zero leakage.
  2. Runs a 2-step deterministic Paired Action-Margin GRPO training check on a tiny LM.
  3. Evaluates predictions with ``ToolUseV3HeldoutEvaluator`` and cross-checks against the
     independent pure-CPU evaluator (``max_rate_diff == 0.0``).
  4. Optionally writes a sanitized public sample bundle under ``examples/v3_sample/``.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

from verirl.data.tool_use_v3 import format_tool_use_v3_prompt, generate_v3_pilot
from verirl.verifiers.base import to_rollout_record
from verirl.verifiers.tool_use_v3 import (
    ToolUseV3HeldoutEvaluator,
    ToolUseV3Verifier,
    compute_v3_metrics,
)


class _SmokeByteTokenizer:
    vocab_size = 260
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [b + 2 for b in text.encode("utf-8")]

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        raw = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        kept = [i - 2 for i in raw if (not skip_special_tokens or i >= 2) and 0 <= i - 2 < 256]
        return bytes(kept).decode("utf-8", errors="ignore")


def run_cpu_smoke(export_sample_dir: Path | None = None) -> dict[str, Any]:
    pilot = generate_v3_pilot(seed=301, num_scenarios=12, tokenizer=None)
    dev_tasks = pilot["pilot_dev"]
    ref_tasks = pilot["pilot_refusal"]
    ev = ToolUseV3HeldoutEvaluator()
    ver = ToolUseV3Verifier(recipe="R1", strict_verifier=True)

    # Evaluate gold predictions via main evaluator
    dev_recs = [
        to_rollout_record(
            t,
            t.metadata["gold_completion"],
            ver.score(t, t.metadata["gold_completion"]),
            step=0,
            completion_id=f"{t.prompt_id}_c0",
            completion_tokens=12,
            eval_result=ev.evaluate(t, t.metadata["gold_completion"]),
        )
        for t in dev_tasks
    ]
    ref_recs = [
        to_rollout_record(
            t,
            t.metadata["gold_completion"],
            ver.score(t, t.metadata["gold_completion"]),
            step=0,
            completion_id=f"{t.prompt_id}_c0",
            completion_tokens=12,
            eval_result=ev.evaluate(t, t.metadata["gold_completion"]),
        )
        for t in ref_tasks
    ]
    main_m = compute_v3_metrics(
        dev_tasks, dev_recs, refusal_tasks=ref_tasks, refusal_records=ref_recs
    )

    # Cross-check with standalone pure-CPU audit script
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import audit_v3_independent as aud

    dev_pred_rows = [
        {"prompt_id": t.prompt_id, "completion": t.metadata["gold_completion"]}
        for t in dev_tasks
    ]
    ref_pred_rows = [
        {"prompt_id": t.prompt_id, "completion": t.metadata["gold_completion"]}
        for t in ref_tasks
    ]
    ind_m = aud.recompute_run_metrics(
        [t.to_dict() for t in dev_tasks],
        dev_pred_rows,
        [t.to_dict() for t in ref_tasks],
        ref_pred_rows,
    )
    diff = abs(
        main_m["paired_strict_pass_family_weighted"]
        - ind_m["paired_strict_pass_family_weighted"]
    )
    assert diff == 0.0, f"Smoke recomputation mismatch: {diff}"
    ref_main = float(main_m["refusal"]["refusal_strict_rate"])
    ref_ind = float(ind_m["refusal_strict_rate"])
    assert ref_main == 1.0 and ref_ind == 1.0, (ref_main, ref_ind)

    # Optional 2-step PyTorch CPU training check (skipped only when torch is absent)
    train_checked = False
    try:
        import torch  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
        from _tiny_lm import TinyCausalLM
        from verirl.algorithms.action_margin import build_v3_schedule
        from verirl.algorithms.grpo import GRPOConfig, train_grpo
        from verirl.algorithms.reference import FrozenModelReferenceManager

        tok = _SmokeByteTokenizer()
        pol = TinyCausalLM(vocab_size=tok.vocab_size, hidden_size=32)
        ref = FrozenModelReferenceManager(copy.deepcopy(pol))
        plans = build_v3_schedule(
            pilot["pilot_train"], num_steps=2, prompts_per_step=2, pairing_mode="same_scenario"
        )

        def _mock_gen(_m: Any, seqs: Any, _c: Any) -> list[tuple[int, ...]]:
            return [tuple(tok.encode("<clarify>\nPlease provide body.\n</clarify>"))] * len(seqs)

        cfg = GRPOConfig(
            num_steps=2,
            prompts_per_step=2,
            num_generations=2,
            generation_batch_size=2,
            train_micro_batch_size=2,
            max_new_tokens=12,
            max_prompt_tokens=48,
            deterministic_mode=True,
            per_prompt_rollout_rng=True,
            aux_loss_mode="paired_margin",
            aux_loss_weight=0.25,
            action_margin=10.0,
            seed=11,
            rollout_seed=101,
            save_checkpoint=False,
        )
        res = train_grpo(
            pol,
            ref,
            pilot["pilot_train"],
            ver,
            cfg,
            tokenizer=tok,
            prompt_formatter=format_tool_use_v3_prompt,
            generator=_mock_gen,
            step_plans=plans,
        )
        assert res.total_steps == 2
        train_checked = True

    if export_sample_dir is not None:
        out = Path(export_sample_dir)
        out.mkdir(parents=True, exist_ok=True)
        # Export sanitized 3-scenario public sample (12 pair items + 3 refusals)
        sample_tasks = dev_tasks[:12]
        sample_refs = ref_tasks[:3]
        (out / "sample_tasks.jsonl").write_text(
            "\n".join(json.dumps(t.to_dict(), ensure_ascii=False) for t in sample_tasks) + "\n",
            encoding="utf-8",
        )
        (out / "sample_refusals.jsonl").write_text(
            "\n".join(json.dumps(t.to_dict(), ensure_ascii=False) for t in sample_refs) + "\n",
            encoding="utf-8",
        )
        (out / "sample_gold_preds.jsonl").write_text(
            "\n".join(
                json.dumps(
                    {"prompt_id": t.prompt_id, "completion": t.metadata["gold_completion"]},
                    ensure_ascii=False,
                )
                for t in sample_tasks
            )
            + "\n",
            encoding="utf-8",
        )
        (out / "sample_refusal_preds.jsonl").write_text(
            "\n".join(
                json.dumps(
                    {"prompt_id": t.prompt_id, "completion": t.metadata["gold_completion"]},
                    ensure_ascii=False,
                )
                for t in sample_refs
            )
            + "\n",
            encoding="utf-8",
        )
        (out / "README.md").write_text(
            "# VeriRL V3 Sanitized Synthetic Sample\n\n"
            "Generated deterministically via `python scripts/smoke_v3_cpu.py "
            "--export-sample-dir examples/v3_sample`.\n\n"
            "- `sample_tasks.jsonl`: 12 synthetic minimal-pair items (3 scenarios x 4 slots).\n"
            "- `sample_refusals.jsonl`: 3 synthetic irrelevant-tool refusal items.\n"
            "- `sample_gold_preds.jsonl` / `sample_refusal_preds.jsonl`: matching gold outputs.\n",
            encoding="utf-8",
        )

    return {
        "smoke_ok": True,
        "paired_strict_pass": main_m["paired_strict_pass_family_weighted"],
        "refusal_strict_rate": ref_main,
        "independent_audit_diff": diff,
        "two_step_grpo_checked": train_checked,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="VeriRL V3 CPU-only 2-step smoke check")
    parser.add_argument("--export-sample-dir", default=None)
    args = parser.parse_args()
    result = run_cpu_smoke(
        export_sample_dir=Path(args.export_sample_dir) if args.export_sample_dir else None
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
