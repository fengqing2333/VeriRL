"""Real cold-start vs warm-optimizer parameter-gradient audit for VeriRL V3.1 mechanisms.

Measures exact FP64 gradient norms (pre- and post-clip), component cosines, KL gradients,
AdamW parameter updates (L2 and cosine), and post-step action-prefix margin shifts
(``Δs(complete)``, ``Δs(missing)``, ``Δgap``) on real minimal-pair failure scenarios from
the frozen V3.0 SFT checkpoint, explicitly contrasting:
  1. **Cold-start single step** (fresh AdamW ``m=0, v=0``)
  2. **Warm optimizer history** (cloned after ``K`` real GRPO warm-up steps with populated
     AdamW first/second moments ``m_t, v_t``)
"""

from __future__ import annotations

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse  # noqa: E402
import copy  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from verirl.algorithms.action_margin import (  # noqa: E402
    compute_action_ce_loss,
    compute_paired_action_margin_loss,
    score_action_prefixes,
)
from verirl.algorithms.advantages import AdvantageConfig, compute_group_advantages  # noqa: E402
from verirl.algorithms.grpo import compute_grpo_loss  # noqa: E402
from verirl.algorithms.reference import setup_dual_adapter_policy  # noqa: E402
from verirl.data.tool_use_v3 import format_tool_use_v3_prompt  # noqa: E402
from verirl.rollout.determinism import (  # noqa: E402
    DeterminismConfig,
    apply_determinism_mode,
    recommended_hf_attn_implementation,
    seed_all_rngs,
)
from verirl.rollout.logprobs import (  # noqa: E402
    build_prompt_completion_tensors,
    compute_completion_logprobs,
)
from verirl.rollout.sampler import RolloutSamplerConfig, sample_group_rollouts  # noqa: E402
from verirl.verifiers.base import TaskExample, load_task_examples  # noqa: E402
from verirl.verifiers.tool_use_v3 import ToolUseV3HeldoutEvaluator, ToolUseV3Verifier  # noqa: E402


def _fp64_vec(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    return torch.cat(
        [t.detach().to(dtype=torch.float64, device="cpu").reshape(-1) for t in tensors]
    )


def _fp64_norm(vec: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(vec).item())


def _fp64_cos(a: torch.Tensor, b: torch.Tensor) -> float | None:
    na = _fp64_norm(a)
    nb = _fp64_norm(b)
    if na <= 1e-18 or nb <= 1e-18:
        return None
    val = float(torch.dot(a, b).item() / (na * nb))
    return max(-1.0, min(1.0, val))


def _trainable_params(model: Any) -> list[torch.nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


def _snapshot_params_and_opt(
    params: Sequence[torch.nn.Parameter],
    opt: torch.optim.Optimizer,
) -> tuple[list[torch.Tensor], dict[str, Any]]:
    p_snap = [p.detach().clone().cpu() for p in params]
    opt_snap = copy.deepcopy(opt.state_dict())
    return p_snap, opt_snap


def _restore_params_and_opt(
    params: Sequence[torch.nn.Parameter],
    opt: torch.optim.Optimizer,
    p_snap: Sequence[torch.Tensor],
    opt_snap: Mapping[str, Any],
) -> None:
    with torch.no_grad():
        for p, src in zip(params, p_snap, strict=True):
            p.copy_(src.to(device=p.device, dtype=p.dtype))
    opt.load_state_dict(copy.deepcopy(dict(opt_snap)))
    # Ensure optimizer state tensors reside on parameter device
    for p in params:
        st = opt.state.get(p)
        if isinstance(st, dict):
            for k, v in list(st.items()):
                if torch.is_tensor(v):
                    st[k] = v.to(device=p.device)


def _measure_single_step(
    *,
    label: str,
    model: Any,
    ref_mgr: Any,
    tokenizer: Any,
    params: Sequence[torch.nn.Parameter],
    opt: torch.optim.Optimizer,
    base_snap: tuple[list[torch.Tensor], dict[str, Any]],
    comp_ex: TaskExample,
    miss_ex: TaskExample,
    fixed_batch: Any,
    old_logps_cpu: torch.Tensor,
    ref_logps_cpu: torch.Tensor,
    input_ids_cpu: torch.Tensor,
    attn_mask_cpu: torch.Tensor,
    comp_mask_cpu: torch.Tensor,
    advantages: torch.Tensor,
    active_indices: Sequence[int],
    aux_mode: str,
    aux_weight: float,
    action_margin: float,
    kl_coef: float,
    max_grad_norm: float,
    bf16: bool,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    _restore_params_and_opt(params, opt, base_snap[0], base_snap[1])
    device = params[0].device
    use_amp = bf16 and device.type == "cuda"

    p_comp = format_tool_use_v3_prompt(comp_ex)
    p_miss = format_tool_use_v3_prompt(miss_ex)

    pre_scores = score_action_prefixes(
        model, tokenizer, [p_comp, p_miss], [comp_ex.prompt_id, miss_ex.prompt_id], bf16=bf16
    )
    pre_s_comp, pre_s_miss = pre_scores[0].s_sum, pre_scores[1].s_sum

    # 1. Pure GRPO policy+KL gradient decomposition
    opt.zero_grad(set_to_none=True)
    model.train()
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    def _accum_grpo(use_policy: bool, use_kl: bool) -> torch.Tensor:
        opt.zero_grad(set_to_none=True)
        if active_indices:
            n_act = len(active_indices)
            for mb_start in range(0, n_act, 2):
                mb_idx = active_indices[mb_start : mb_start + 2]
                idx_t = torch.tensor(mb_idx, dtype=torch.long)
                mb_ids = input_ids_cpu.index_select(0, idx_t).to(device)
                mb_attn = attn_mask_cpu.index_select(0, idx_t).to(device)
                mb_comp = comp_mask_cpu.index_select(0, idx_t).to(device)
                mb_old = old_logps_cpu.index_select(0, idx_t).to(device)
                mb_ref = ref_logps_cpu.index_select(0, idx_t).to(device)
                mb_adv = advantages.index_select(0, idx_t).to(device)
                ctx = (
                    torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                    if use_amp
                    else torch.enable_grad()
                )
                with ctx:
                    pi_out = compute_completion_logprobs(
                        model, mb_ids, mb_attn, mb_comp, chunk_size=128, use_cache=False
                    )
                    loss_out = compute_grpo_loss(
                        pi_out.token_logprobs,
                        mb_old,
                        mb_adv,
                        pi_out.completion_mask,
                        ref_logps=mb_ref,
                        token_entropy=pi_out.token_entropy,
                        clip_eps=0.2,
                        kl_coef=kl_coef if use_kl else 0.0,
                        kl_estimator="k3",
                        length_norm=True,
                        max_completion_length=144,
                    )
                if loss_out.active_tokens > 0:
                    w = float(loss_out.active_sequences) / float(n_act)
                    part = (
                        loss_out.policy_loss
                        if (use_policy and not use_kl)
                        else (loss_out.kl_loss if (use_kl and not use_policy) else loss_out.loss)
                    )
                    if part.requires_grad:
                        (part * w).backward()
        return _fp64_vec([p.grad if p.grad is not None else torch.zeros_like(p) for p in params])

    pol_grad = _accum_grpo(use_policy=True, use_kl=False)
    kl_grad = _accum_grpo(use_policy=False, use_kl=True)

    # 2. Aux gradient alone (if enabled)
    opt.zero_grad(set_to_none=True)
    aux_stats: dict[str, float] = {}
    if aux_mode == "paired_margin" and aux_weight > 0.0:
        aux_loss, aux_stats = compute_paired_action_margin_loss(
            model, tokenizer, [p_comp], [p_miss], margin=action_margin, bf16=bf16
        )
        if aux_loss.requires_grad:
            (aux_loss * aux_weight).backward()
    elif aux_mode == "action_ce" and aux_weight > 0.0:
        aux_loss, aux_stats = compute_action_ce_loss(
            model, tokenizer, [p_comp, p_miss], ["call", "clarify"], bf16=bf16
        )
        if aux_loss.requires_grad:
            (aux_loss * aux_weight).backward()
    aux_grad = _fp64_vec([p.grad if p.grad is not None else torch.zeros_like(p) for p in params])

    # 3. Combined step: GRPO (if include_grpo) + Aux -> clip -> AdamW step
    include_grpo = not label.startswith("pure_")
    opt.zero_grad(set_to_none=True)
    if include_grpo:
        _accum_grpo(use_policy=True, use_kl=True)
    if aux_mode == "paired_margin" and aux_weight > 0.0:
        aux_loss, _ = compute_paired_action_margin_loss(
            model, tokenizer, [p_comp], [p_miss], margin=action_margin, bf16=bf16
        )
        if aux_loss.requires_grad:
            (aux_loss * aux_weight).backward()
    elif aux_mode == "action_ce" and aux_weight > 0.0:
        aux_loss, _ = compute_action_ce_loss(
            model, tokenizer, [p_comp, p_miss], ["call", "clarify"], bf16=bf16
        )
        if aux_loss.requires_grad:
            (aux_loss * aux_weight).backward()

    tot_grad_pre = _fp64_vec(
        [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
    )
    pre_clip_norm = float(torch.nn.utils.clip_grad_norm_(params, max_grad_norm).item())
    tot_grad_post = _fp64_vec(
        [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
    )
    opt.step()

    post_p = _fp64_vec(params)
    init_p = _fp64_vec(base_snap[0])
    upd_vec = post_p - init_p

    post_scores = score_action_prefixes(
        model, tokenizer, [p_comp, p_miss], [comp_ex.prompt_id, miss_ex.prompt_id], bf16=bf16
    )
    post_s_comp, post_s_miss = post_scores[0].s_sum, post_scores[1].s_sum

    del fixed_batch, ref_mgr
    row = {
        "label": label,
        "aux_mode": aux_mode,
        "aux_weight": aux_weight,
        "policy_grad_norm": round(_fp64_norm(pol_grad) if include_grpo else 0.0, 6),
        "kl_grad_norm": round(_fp64_norm(kl_grad) if include_grpo else 0.0, 6),
        "aux_grad_norm": round(_fp64_norm(aux_grad), 6),
        "cos_policy_vs_aux": (
            round(_fp64_cos(pol_grad, aux_grad), 6)
            if (include_grpo and _fp64_cos(pol_grad, aux_grad) is not None)
            else None
        ),
        "total_grad_norm_pre_clip": round(
            pre_clip_norm if math.isfinite(pre_clip_norm) else _fp64_norm(tot_grad_pre), 6
        ),
        "total_grad_norm_post_clip": round(_fp64_norm(tot_grad_post), 6),
        "adamw_update_l2": round(_fp64_norm(upd_vec), 6),
        "pre_s_complete": round(pre_s_comp, 4),
        "pre_s_missing": round(pre_s_miss, 4),
        "pre_s_gap": round(pre_s_comp - pre_s_miss, 4),
        "post_s_complete": round(post_s_comp, 4),
        "post_s_missing": round(post_s_miss, 4),
        "post_s_gap": round(post_s_comp - post_s_miss, 4),
        "delta_s_complete": round(post_s_comp - pre_s_comp, 4),
        "delta_s_missing": round(post_s_miss - pre_s_miss, 4),
        "delta_s_gap": round((post_s_comp - post_s_miss) - (pre_s_comp - pre_s_miss), 4),
        "aux_stats": aux_stats,
    }
    return row, tot_grad_pre, upd_vec


def main() -> int:
    parser = argparse.ArgumentParser(description="VeriRL V3.1 Cold vs Warm Gradient Audit")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--sft-ckpt", default="runs/v3/v3_0/sft_seed17/checkpoint")
    parser.add_argument("--data-dir", default="runs/v3/data_frozen")
    parser.add_argument(
        "--out-json", default="runs/v3/v3_1/gradient_audit/v3_1_gradient_audit.json"
    )
    parser.add_argument("--warmup-steps", type=int, default=4)
    args = parser.parse_args()

    det_cfg = DeterminismConfig(
        enabled=True,
        strict_algorithms=True,
        warn_only=False,
        attention_backend="math",
        precision="bf16",
        separate_rollout_rng=True,
    )
    apply_determinism_mode(det_cfg)
    seed_all_rngs(777)

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    train_tasks = load_task_examples(Path(args.data_dir) / "train.jsonl")
    dev_tasks = load_task_examples(Path(args.data_dir) / "dev.jsonl")
    # Pick a real minimal pair from dev (or train) for failure audit
    comp_ex = next(x for x in dev_tasks if x.metadata.get("pair_role") == "complete")
    miss_ex = next(
        x
        for x in dev_tasks
        if x.metadata.get("pair_id") == comp_ex.metadata.get("pair_id")
        and x.metadata.get("pair_role") == "missing"
    )
    # Also find a real failure pair from SFT dev rollouts if available
    sft_dev_rollouts = Path(args.sft_ckpt).parent / "eval_dev_rollouts.jsonl"
    if sft_dev_rollouts.exists():
        rows = [
            json.loads(ln)
            for ln in sft_dev_rollouts.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        eval_map = {r["prompt_id"]: bool(r.get("eval_success")) for r in rows}
        by_pid: dict[str, dict[str, TaskExample]] = {}
        for x in dev_tasks:
            by_pid.setdefault(str(x.metadata["pair_id"]), {})[str(x.metadata["pair_role"])] = x
        for _pid, d in sorted(by_pid.items()):
            if "complete" in d and "missing" in d:
                if not (
                    eval_map.get(d["complete"].prompt_id, True)
                    and eval_map.get(d["missing"].prompt_id, True)
                ):
                    comp_ex, miss_ex = d["complete"], d["missing"]
                    break

    attn_impl = recommended_hf_attn_implementation(det_cfg)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation=attn_impl
    ).to("cuda")
    peft_model = PeftModel.from_pretrained(base_model, args.sft_ckpt, is_trainable=True)
    ref_mgr = setup_dual_adapter_policy(peft_model, delete_source_adapter=True)
    peft_model.enable_input_require_grads()
    peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = _trainable_params(peft_model)

    verifier = ToolUseV3Verifier(recipe="R1", strict_verifier=True)
    evaluator = ToolUseV3HeldoutEvaluator()
    sampler_cfg = RolloutSamplerConfig(
        num_generations=4,
        generation_batch_size=8,
        max_new_tokens=144,
        max_prompt_tokens=512,
        temperature=1.0,
        top_p=1.0,
        do_sample=True,
        bf16=True,
    )

    def _run_regime(
        regime_name: str, opt: torch.optim.Optimizer, p_model: Any, r_mgr: Any
    ) -> list[dict[str, Any]]:
        snap = _snapshot_params_and_opt(params, opt)
        seed_all_rngs(101)
        p_model.set_adapter("policy")
        batch = sample_group_rollouts(
            p_model,
            [comp_ex, miss_ex],
            verifier,
            sampler_cfg,
            tokenizer=tok,
            step=0,
            evaluator=evaluator,
            prompt_formatter=format_tool_use_v3_prompt,
            device="cuda",
        )
        ids_cpu, mask_cpu, cmask_cpu = build_prompt_completion_tensors(
            batch.flat_prompt_ids(),
            batch.flat_completion_ids(),
            batch.pad_token_id,
            left_pad_prompts=True,
            device="cpu",
        )
        with torch.no_grad():
            p_model.eval()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                old_lp = compute_completion_logprobs(
                    p_model, ids_cpu.to("cuda"), mask_cpu.to("cuda"), cmask_cpu.to("cuda")
                ).token_logprobs.detach().cpu()
            with r_mgr.reference_context():
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    ref_lp = compute_completion_logprobs(
                        p_model, ids_cpu.to("cuda"), mask_cpu.to("cuda"), cmask_cpu.to("cuda")
                    ).token_logprobs.detach().cpu()
            p_model.set_adapter("policy")

        adv_out = compute_group_advantages(
            [r.total_reward for r in batch.records],
            AdvantageConfig(std_norm=True, length_norm=True),
            task_rewards=[r.task_reward for r in batch.records],
            aux_rewards=[r.aux_reward_total for r in batch.records],
            group_sizes=batch.group_sizes(),
        )
        act_idx = [i for i, a in enumerate(adv_out.active_mask.tolist()) if a]

        configs = [
            ("grpo_only", "none", 0.0, 2.0),
            ("grpo_plus_dead_margin_m2_0p5", "paired_margin", 0.5, 2.0),
            ("grpo_plus_active_margin_m10_0p25", "paired_margin", 0.25, 10.0),
            ("grpo_plus_action_ce_0p25", "action_ce", 0.25, 10.0),
            ("pure_active_margin_m10_0p25", "paired_margin", 0.25, 10.0),
            ("pure_action_ce_0p25", "action_ce", 0.25, 10.0),
        ]
        rows_out = []
        base_g = None
        base_u = None
        for lbl, amode, aw, amarg in configs:
            r, gvec, uvec = _measure_single_step(
                label=lbl,
                model=p_model,
                ref_mgr=r_mgr,
                tokenizer=tok,
                params=params,
                opt=opt,
                base_snap=snap,
                comp_ex=comp_ex,
                miss_ex=miss_ex,
                fixed_batch=batch,
                old_logps_cpu=old_lp,
                ref_logps_cpu=ref_lp,
                input_ids_cpu=ids_cpu,
                attn_mask_cpu=mask_cpu,
                comp_mask_cpu=cmask_cpu,
                advantages=adv_out.advantages,
                active_indices=act_idx,
                aux_mode=amode,
                aux_weight=aw,
                action_margin=amarg,
                kl_coef=0.04,
                max_grad_norm=1.0,
                bf16=True,
            )
            if base_g is None:
                base_g, base_u = gvec, uvec
                r["cos_grad_vs_grpo"] = 1.0
                r["cos_upd_vs_grpo"] = 1.0
            else:
                cg = _fp64_cos(gvec, base_g)
                cu = _fp64_cos(uvec, base_u)
                r["cos_grad_vs_grpo"] = round(cg, 6) if cg is not None else None
                r["cos_upd_vs_grpo"] = round(cu, 6) if cu is not None else None
            r["regime"] = regime_name
            r["active_completions"] = len(act_idx)
            rows_out.append(r)
        _restore_params_and_opt(params, opt, snap[0], snap[1])
        return rows_out

    # Regime 1: Cold-start AdamW (m=0, v=0)
    cold_opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=0.0)
    cold_rows = _run_regime("cold_start_step0", cold_opt, peft_model, ref_mgr)

    # Regime 2: Warm AdamW (after warmup_steps real GRPO updates on train_tasks!)
    warm_opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=0.0)
    peft_model.set_adapter("policy")
    for w_step in range(args.warmup_steps):
        w_exs = [train_tasks[w_step * 4], train_tasks[w_step * 4 + 1]]
        seed_all_rngs(900 + w_step)
        wb = sample_group_rollouts(
            peft_model,
            w_exs,
            verifier,
            sampler_cfg,
            tokenizer=tok,
            step=w_step,
            prompt_formatter=format_tool_use_v3_prompt,
            device="cuda",
        )
        w_ids, w_mask, w_cmask = build_prompt_completion_tensors(
            wb.flat_prompt_ids(),
            wb.flat_completion_ids(),
            wb.pad_token_id,
            left_pad_prompts=True,
            device="cpu",
        )
        with torch.no_grad():
            peft_model.eval()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                w_old = compute_completion_logprobs(
                    peft_model, w_ids.to("cuda"), w_mask.to("cuda"), w_cmask.to("cuda")
                ).token_logprobs.detach().cpu()
            with ref_mgr.reference_context():
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    w_ref = compute_completion_logprobs(
                        peft_model, w_ids.to("cuda"), w_mask.to("cuda"), w_cmask.to("cuda")
                    ).token_logprobs.detach().cpu()
            peft_model.set_adapter("policy")
        w_adv = compute_group_advantages(
            [r.total_reward for r in wb.records],
            AdvantageConfig(std_norm=True, length_norm=True),
            task_rewards=[r.task_reward for r in wb.records],
            aux_rewards=[r.aux_reward_total for r in wb.records],
            group_sizes=wb.group_sizes(),
        )
        w_act = [i for i, a in enumerate(w_adv.active_mask.tolist()) if a]
        if w_act:
            peft_model.train()
            warm_opt.zero_grad(set_to_none=True)
            for mb_s in range(0, len(w_act), 2):
                idx_t = torch.tensor(w_act[mb_s : mb_s + 2], dtype=torch.long)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    po = compute_completion_logprobs(
                        peft_model,
                        w_ids.index_select(0, idx_t).to("cuda"),
                        w_mask.index_select(0, idx_t).to("cuda"),
                        w_cmask.index_select(0, idx_t).to("cuda"),
                        chunk_size=128,
                        use_cache=False,
                    )
                    lo = compute_grpo_loss(
                        po.token_logprobs,
                        w_old.index_select(0, idx_t).to("cuda"),
                        w_adv.advantages.index_select(0, idx_t).to("cuda"),
                        po.completion_mask,
                        ref_logps=w_ref.index_select(0, idx_t).to("cuda"),
                        kl_coef=0.04,
                        kl_estimator="k3",
                    )
                if lo.active_tokens > 0:
                    (lo.loss * (lo.active_sequences / len(w_act))).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            warm_opt.step()

    warm_rows = _run_regime(f"warm_after_{args.warmup_steps}steps", warm_opt, peft_model, ref_mgr)

    wall = time.perf_counter() - t0
    report = {
        "model": args.model,
        "sft_ckpt": args.sft_ckpt,
        "probe_pair_id": comp_ex.metadata.get("pair_id"),
        "probe_tool_family": comp_ex.metadata.get("tool_family"),
        "probe_complete_prompt_id": comp_ex.prompt_id,
        "probe_missing_prompt_id": miss_ex.prompt_id,
        "warmup_steps": args.warmup_steps,
        "wall_sec": round(wall, 3),
        "cold_start": cold_rows,
        "warm_history": warm_rows,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "wall_sec": round(wall, 2), "out": str(out_p)}))

    del peft_model, base_model, ref_mgr
    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
