"""Verification runner for VeriRL v2.1.3 advantage & real parameter-gradient audit.

Modes:
  - ``--mode toy``: Runs all 8 controlled regimes on a deterministic small LM (CPU FP32)
    with both ``kl_coef=0.0`` (pure policy gradient isolation) and ``kl_coef=0.04``
    (showing residual KL gradient when ``pi != ref``).
  - ``--mode real``: Runs single-step fixed-rollout D/E/F gradient verification on real
    ``Qwen/Qwen2.5-1.5B-Instruct`` LoRA weights using real cached V2.0 all-wrong-aux
    and partial-success rollout groups from ``runs/v2/formal/``.
  - ``--mode both``: Runs both toy and real verification suites.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from collections.abc import Sequence  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from verirl.algorithms.gradient_audit import (  # noqa: E402
    measure_single_step_gradients,
    run_toy_gradient_regime_suite,
)


def _load_named_adapter_weights(ckpt_dir: Path, adapter_name: str = "policy") -> dict[str, Any]:
    from safetensors.torch import load_file

    candidates = [
        ckpt_dir / adapter_name / "adapter_model.safetensors",
        ckpt_dir / "adapter_model.safetensors",
    ]
    for path in candidates:
        if path.exists():
            return load_file(str(path))
    raise FileNotFoundError(
        f"No adapter_model.safetensors found under {ckpt_dir} (adapter={adapter_name!r})."
    )


def run_real_qwen_gradient_verification(
    *,
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    sft_ckpt_dir: Path = Path("runs/v2/formal/seed17/SFT/checkpoint"),
    post_rl_ckpt_dir: Path = Path("runs/v2/formal/seed17/arm_D/checkpoint"),
    trajectory_audit_path: Path = Path(
        "runs/v2_1/determinism/seed29_F_det_r1/trajectory_audit.json"
    ),
    rollouts_path: Path = Path("runs/v2/formal/seed17/arm_D/rollouts.jsonl"),
) -> dict[str, Any]:
    """Verify real D/E/F policy, KL, total gradients & AdamW updates on Qwen2.5-1.5B LoRA."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from verirl.algorithms.reference import setup_dual_adapter_policy
    from verirl.rollout.determinism import (
        DeterminismConfig,
        apply_determinism_mode,
        seed_all_rngs,
    )
    from verirl.schema import load_rollouts

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for --mode real Qwen2.5-1.5B verification.")

    device = torch.device("cuda:0")
    det_cfg = DeterminismConfig(
        enabled=True,
        strict_algorithms=True,
        warn_only=False,
        attention_backend="math",
        allow_tf32=False,
        precision="bf16",
    )
    det_report = apply_determinism_mode(det_cfg)
    seed_all_rngs(17)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    # Prefer EXACT recorded token IDs (including EOS) from v2.1.1 trajectory_audit.json;
    # fall back to approximate text retokenization only if trajectory_audit.json is absent.
    token_replay_mode = "exact_trajectory_token_ids"
    real_groups: dict[str, dict[str, Any]] = {}
    if trajectory_audit_path.exists():
        traj = json.loads(trajectory_audit_path.read_text(encoding="utf-8"))
        for st_rec in traj.get("steps", []):
            p_ids_all = st_rec["input_token_ids"]
            c_ids_all = st_rec["generated_token_ids"]
            t_all = st_rec["task_rewards"]
            a_all = st_rec["aux_rewards"]
            pids = st_rec["prompt_ids"]
            g_size = len(t_all) // max(1, len(pids))
            for g_i, pid in enumerate(pids):
                lo, hi = g_i * g_size, (g_i + 1) * g_size
                t_g = [float(x) for x in t_all[lo:hi]]
                a_g = [float(x) for x in a_all[lo:hi]]
                if (
                    "real_all_wrong_aux_group" not in real_groups
                    and max(t_g) < 0.5
                    and min(t_g) == max(t_g)
                    and min(a_g) != max(a_g)
                ):
                    real_groups["real_all_wrong_aux_group"] = {
                        "source_step": int(st_rec["step"]),
                        "source_prompt_id": pid,
                        "prompt_ids": p_ids_all[lo:hi],
                        "completion_ids": c_ids_all[lo:hi],
                        "task_rewards": t_g,
                        "aux_rewards": a_g,
                    }
                if "real_partial_contrast_group" not in real_groups and min(t_g) < 0.5 <= max(t_g):
                    real_groups["real_partial_contrast_group"] = {
                        "source_step": int(st_rec["step"]),
                        "source_prompt_id": pid,
                        "prompt_ids": p_ids_all[lo:hi],
                        "completion_ids": c_ids_all[lo:hi],
                        "task_rewards": t_g,
                        "aux_rewards": a_g,
                    }

    if len(real_groups) < 2:
        token_replay_mode = "approximate_text_retokenization"
        records = load_rollouts(rollouts_path)
        by_group: dict[tuple[int, str], list[Any]] = {}
        for rec in records:
            by_group.setdefault((rec.step, rec.group_id), []).append(rec)
        all_wrong_group: list[Any] | None = None
        partial_group: list[Any] | None = None
        for (_st, _gid), recs in sorted(by_group.items()):
            tasks = [r.task_reward for r in recs]
            auxs = [r.aux_reward_total for r in recs]
            if (
                all_wrong_group is None
                and max(tasks) < 0.5
                and min(tasks) == max(tasks)
                and min(auxs) != max(auxs)
            ):
                all_wrong_group = recs
            if partial_group is None and min(tasks) < 0.5 <= max(tasks):
                partial_group = recs
        if all_wrong_group is None or partial_group is None:
            raise RuntimeError(
                f"Could not locate both real all-wrong and partial groups in {rollouts_path}."
            )

        def _tokenize_group(recs: list[Any]) -> dict[str, Any]:
            p_ids: list[list[int]] = []
            c_ids: list[list[int]] = []
            for r in recs:
                pe = tokenizer(
                    r.prompt, add_special_tokens=True, truncation=True, max_length=512
                )["input_ids"]
                ce = tokenizer(
                    r.completion, add_special_tokens=False, truncation=True, max_length=128
                )["input_ids"]
                if not ce:
                    ce = [int(tokenizer.eos_token_id)]
                p_ids.append([int(x) for x in pe])
                c_ids.append([int(x) for x in ce])
            return {
                "source_step": recs[0].step,
                "source_prompt_id": recs[0].prompt_id,
                "prompt_ids": p_ids,
                "completion_ids": c_ids,
                "task_rewards": [float(r.task_reward) for r in recs],
                "aux_rewards": [float(r.aux_reward_total) for r in recs],
            }

        real_groups = {
            "real_all_wrong_aux_group": _tokenize_group(all_wrong_group),
            "real_partial_contrast_group": _tokenize_group(partial_group),
        }

    # Scenario A: Exact SFT init (pi == ref -> KL gradient == 0; isolates pure policy gradient)
    # Scenario B: Mid-RL policy (pi != ref, post_rl vs SFT ref -> shows residual KL gradient!)
    scenarios: dict[str, Any] = {}

    for scen_name, pol_ckpt in (
        ("at_sft_init_pi_eq_ref", sft_ckpt_dir),
        ("mid_rl_policy_pi_ne_ref", post_rl_ckpt_dir),
    ):
        torch.cuda.empty_cache()
        base = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device)
        base.config.use_cache = False
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()

        # Load SFT as ref adapter and pol_ckpt as policy adapter
        sft_peft = PeftModel.from_pretrained(base, str(sft_ckpt_dir), is_trainable=True)
        dual_mgr = setup_dual_adapter_policy(
            sft_peft,
            ref_adapter_name="ref",
            policy_adapter_name="policy",
            delete_source_adapter=True,
        )
        if pol_ckpt != sft_ckpt_dir:
            pol_state = _load_named_adapter_weights(pol_ckpt, adapter_name="policy")
            expected_policy_params = [
                (name, param)
                for name, param in dual_mgr.model.named_parameters()
                if ".policy." in name
            ]
            matched = 0
            with torch.no_grad():
                for name, param in expected_policy_params:
                    cand_key = name.replace(".policy.", ".")
                    if cand_key not in pol_state:
                        raise KeyError(
                            f"Missing policy adapter tensor {cand_key!r} in {pol_ckpt}"
                        )
                    param.copy_(
                        pol_state[cand_key].to(device=param.device, dtype=param.dtype)
                    )
                    matched += 1
            if matched != len(expected_policy_params) or matched == 0:
                raise RuntimeError(
                    f"Incomplete policy adapter load: matched={matched}, "
                    f"expected={len(expected_policy_params)}"
                )
        dual_mgr.activate_policy()

        # Compute exact ref_logps under ref adapter for both groups
        from verirl.rollout.logprobs import (
            build_prompt_completion_tensors,
            compute_completion_logprobs,
        )

        scen_out: dict[str, Any] = {}
        for g_label in ("real_all_wrong_aux_group", "real_partial_contrast_group"):
            g_data = real_groups[g_label]
            p_ids = g_data["prompt_ids"]
            c_ids = g_data["completion_ids"]
            t_rews = g_data["task_rewards"]
            a_rews = g_data["aux_rewards"]
            inp, att, cm = build_prompt_completion_tensors(
                p_ids, c_ids, pad_id, left_pad_prompts=True, device=device
            )
            with dual_mgr.reference_context() as ref_m, torch.amp.autocast(
                device_type="cuda", dtype=torch.bfloat16
            ):
                ref_lp = compute_completion_logprobs(
                    ref_m, inp, att, cm, chunk_size=128, use_cache=False
                ).token_logprobs.detach()

            dual_mgr.activate_policy()
            scen_out[g_label] = {
                "source_step": g_data["source_step"],
                "source_prompt_id": g_data["source_prompt_id"],
                "token_replay_mode": token_replay_mode,
                **measure_single_step_gradients(
                    dual_mgr.model,
                    prompt_ids=p_ids,
                    completion_ids=c_ids,
                    pad_token_id=pad_id,
                    task_rewards=t_rews,
                    aux_rewards=a_rews,
                    group_sizes=[len(t_rews)],
                    ref_logps_override=ref_lp,
                    kl_coef=0.04,
                    kl_estimator="k3",
                    learning_rate=2.0e-5,
                    max_grad_norm=1.0,
                    bf16=True,
                    chunk_size=128,
                    device=device,
                ),
            }

            if g_label == "real_all_wrong_aux_group":
                a_scaled = [round(x * 0.1, 6) for x in a_rews]
                scen_out["real_all_wrong_aux_group_0.1x_weight"] = {
                    "source_step": g_data["source_step"],
                    "source_prompt_id": g_data["source_prompt_id"],
                    "token_replay_mode": token_replay_mode,
                    **measure_single_step_gradients(
                        dual_mgr.model,
                        prompt_ids=p_ids,
                        completion_ids=c_ids,
                        pad_token_id=pad_id,
                        task_rewards=t_rews,
                        aux_rewards=a_scaled,
                        group_sizes=[len(t_rews)],
                        ref_logps_override=ref_lp,
                        kl_coef=0.04,
                        kl_estimator="k3",
                        learning_rate=2.0e-5,
                        max_grad_norm=1.0,
                        bf16=True,
                        chunk_size=128,
                        device=device,
                    ),
                }

        scenarios[scen_name] = scen_out
        del dual_mgr, sft_peft, base
        torch.cuda.empty_cache()

    return {
        "model_name": model_name,
        "token_replay_mode": token_replay_mode,
        "determinism_report": det_report,
        "scenarios": scenarios,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VeriRL v2.1.3 advantage & gradient verification.")
    parser.add_argument("--mode", choices=["toy", "real", "both"], default="toy")
    parser.add_argument("--out-dir", default="runs/v2_1/gradient_audit")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {}

    if args.mode in ("toy", "both"):
        payload["toy_kl_0"] = run_toy_gradient_regime_suite(kl_coef_zero=True)
        payload["toy_kl_004"] = run_toy_gradient_regime_suite(kl_coef_zero=False, kl_coef=0.04)
        print("[TOY GRADIENT AUDIT] kl=0 invariants:", payload["toy_kl_0"]["invariants"])
        print("[TOY GRADIENT AUDIT] kl=0.04 invariants:", payload["toy_kl_004"]["invariants"])

    if args.mode in ("real", "both"):
        payload["real_qwen_1.5b"] = run_real_qwen_gradient_verification()
        print("[REAL QWEN GRADIENT AUDIT] Completed.")

    out_path = out_dir / f"gradient_audit_{args.mode}.json"
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"Saved -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
