"""V3.3 Cross-Scale Verification Runner (Qwen2.5-0.5B-Instruct, locked V3.2 protocol contrast).

Runs the exact locked 4-arm representative contrast (Standard SFT, Continued SFT,
Standard GRPO 48s, Active Paired Action-Margin 48s) on ``Qwen/Qwen2.5-0.5B-Instruct``
(loaded from local cache ``.cache/qwen25_05b`` when present, bf16, no
quantization changes) evaluated on the frozen 6-family unseen heldout split.
"""

from __future__ import annotations

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

# Reuse exact deterministic SFT & GRPO helpers from scripts/run_v3.py
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _resolve_and_validate_inputs(
    model_dir: str,
    data_dir: Path,
    *,
    allow_hf_id: bool = False,
) -> tuple[str, dict[str, str]]:
    """Validate local model directory & frozen dataset manifest digests before running."""
    mpath = Path(model_dir)
    if mpath.exists():
        cfg_p = mpath / "config.json"
        if not cfg_p.exists():
            raise FileNotFoundError(f"Model directory missing config.json: {cfg_p}")
        resolved_model = str(mpath)
    elif allow_hf_id:
        resolved_model = model_dir
    else:
        raise FileNotFoundError(
            f"Local model directory does not exist: {model_dir!r}. "
            "Pass an existing local model directory or --allow-hf-id to load a Hub ID."
        )

    manifest_p = data_dir / "manifest.json"
    if not manifest_p.exists():
        raise FileNotFoundError(f"Frozen data manifest missing: {manifest_p}")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    expected_digests = dict(manifest.get("audit", {}).get("split_digests", {}))
    if not expected_digests:
        raise ValueError(f"Frozen manifest missing audit.split_digests: {manifest_p}")
    return resolved_model, expected_digests


def main() -> int:
    parser = argparse.ArgumentParser(description="VeriRL V3.3 Cross-Scale 0.5B Verification")
    parser.add_argument(
        "--model-dir",
        default=".cache/qwen25_05b",
        help="Local cache dir (or Hugging Face model ID with --allow-hf-id).",
    )
    parser.add_argument(
        "--allow-hf-id",
        action="store_true",
        help="Allow resolving --model-dir as a remote/cached Hugging Face model ID.",
    )
    parser.add_argument("--data-dir", default="runs/v3/data_frozen")
    parser.add_argument("--out-dir", default="runs/v3/v3_3/cross_scale_05b")
    parser.add_argument("--sft-seed", type=int, default=107)
    parser.add_argument("--rollout-seed", type=int, default=401)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    data_dir = Path(args.data_dir)
    model_ref, expected_digests = _resolve_and_validate_inputs(
        args.model_dir, data_dir, allow_hf_id=args.allow_hf_id
    )
    # Input validation also runs in CPU-only environments without the train extra.
    import run_v3 as rv3

    splits = rv3._load_frozen_v3_splits(data_dir, allow_heldout=True)
    for split_name in ("train", "heldout_test", "heldout_refusal"):
        actual = rv3.compute_split_digest(splits[split_name])
        exp = expected_digests.get(split_name)
        if exp and actual != exp:
            raise ValueError(
                f"Frozen split digest mismatch for {split_name}: got {actual}, expected {exp}"
            )

    sft_dir = out_dir / f"sft_05b_seed{args.sft_seed}"
    sft_m = rv3.run_sft_job(
        suite="v3_3_cross_scale_05b",
        run_id=f"v3_3_05b_sft_seed{args.sft_seed}",
        run_dir=sft_dir,
        model_name=model_ref,
        train_tasks=splits["train"],
        eval_tasks=splits["heldout_test"],
        eval_refusal_tasks=splits["heldout_refusal"],
        sft_seed=args.sft_seed,
        num_epochs=1,
        split_prefix="heldout",
    )

    csft_dir = out_dir / f"continued_sft_05b_seed{args.sft_seed}"
    csft_m = rv3.run_sft_job(
        suite="v3_3_cross_scale_05b",
        run_id=f"v3_3_05b_continued_sft_seed{args.sft_seed}",
        run_dir=csft_dir,
        model_name=model_ref,
        train_tasks=splits["train"],
        eval_tasks=splits["heldout_test"],
        eval_refusal_tasks=splits["heldout_refusal"],
        sft_seed=args.sft_seed + 1000,
        num_epochs=1,
        learning_rate=5e-5,
        init_checkpoint_dir=sft_dir / "checkpoint",
        split_prefix="heldout",
    )

    grpo_m = rv3.run_grpo_job(
        suite="v3_3_cross_scale_05b",
        run_id=f"v3_3_05b_std_grpo_sft{args.sft_seed}_roll{args.rollout_seed}",
        run_dir=out_dir / f"std_grpo_05b_sft{args.sft_seed}_roll{args.rollout_seed}",
        model_name=model_ref,
        sft_checkpoint_dir=sft_dir / "checkpoint",
        train_tasks=splits["train"],
        eval_tasks=splits["heldout_test"],
        eval_refusal_tasks=splits["heldout_refusal"],
        num_steps=48,
        pairing_mode="unpaired_balanced",
        rollout_seed=args.rollout_seed,
        split_prefix="heldout",
    )

    margin_m = rv3.run_grpo_job(
        suite="v3_3_cross_scale_05b",
        run_id=f"v3_3_05b_active_margin_sft{args.sft_seed}_roll{args.rollout_seed}",
        run_dir=out_dir / f"active_margin_05b_sft{args.sft_seed}_roll{args.rollout_seed}",
        model_name=model_ref,
        sft_checkpoint_dir=sft_dir / "checkpoint",
        train_tasks=splits["train"],
        eval_tasks=splits["heldout_test"],
        eval_refusal_tasks=splits["heldout_refusal"],
        num_steps=48,
        pairing_mode="same_scenario",
        aux_loss_mode="paired_margin",
        aux_loss_weight=0.25,
        action_margin=10.0,
        rollout_seed=args.rollout_seed,
        split_prefix="heldout",
    )

    summary = {
        "resolved_model": model_ref,
        "data_digests": {
            k: expected_digests[k]
            for k in ("train", "heldout_test", "heldout_refusal")
            if k in expected_digests
        },
        "sft_seed": args.sft_seed,
        "rollout_seed": args.rollout_seed,
        "arms": {
            k: {
                "paired_family": v["paired_strict_pass_family_weighted"],
                "overall_strict": v["overall_strict_success_rate"],
                "fc": v["missing_arg_false_call_rate"],
                "oc": v["over_clarification_rate"],
                "refusal": v["refusal"]["refusal_strict_rate"],
            }
            for k, v in (
                ("sft", sft_m),
                ("continued_sft", csft_m),
                ("std_grpo", grpo_m),
                ("active_margin", margin_m),
            )
        },
    }
    rv3._write_json(out_dir / "cross_scale_05b_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
