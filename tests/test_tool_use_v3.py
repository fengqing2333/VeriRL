"""Unit tests for VeriRL V3.0 minimal-pair data, evaluator, action prefix & 6-way schedule."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from verirl.data.tool_use_v3 import (
    COUNTEREXAMPLE_TYPES,
    V3_DEV_FAMILIES,
    V3_HELDOUT_FAMILIES,
    V3_TRAIN_FAMILIES,
    export_blind_audit_pack,
    format_tool_use_v3_prompt,
    generate_frozen_v3_dataset,
    generate_v3_pilot,
)
from verirl.verifiers.base import TaskExample, get_evaluator, get_verifier, to_rollout_record
from verirl.verifiers.tool_use_v3 import (
    ToolUseV3HeldoutEvaluator,
    ToolUseV3Verifier,
    compute_v3_metrics,
)


def _sample_v3_call_and_clarify() -> tuple[TaskExample, TaskExample, TaskExample]:
    pilot = generate_v3_pilot(seed=301, num_scenarios=12, tokenizer=None)
    items = pilot["pilot_train"]
    comp = next(x for x in items if x.metadata.get("pair_role") == "complete" and not x.distractors)
    miss = next(
        x
        for x in items
        if x.metadata.get("pair_id") == comp.metadata.get("pair_id")
        and x.metadata.get("pair_role") == "missing"
    )
    refuse = pilot["pilot_refusal"][0]
    return comp, miss, refuse


def test_v3_registry_and_error_taxonomy() -> None:
    ev = get_evaluator("tool_use_v3")
    ver = get_verifier("tool_use_v3")
    assert isinstance(ev, ToolUseV3HeldoutEvaluator)
    assert isinstance(ver, ToolUseV3Verifier)

    comp, miss, refuse = _sample_v3_call_and_clarify()
    assert ev.evaluate(comp, comp.metadata["gold_completion"]).success is True
    assert ev.evaluate(miss, miss.metadata["gold_completion"]).success is True
    assert ev.evaluate(refuse, refuse.metadata["gold_completion"]).success is True

    # Expected call error separation
    assert (
        ev.evaluate(comp, "<clarify>\nWhat is the body?\n</clarify>").failure_category
        == "over_clarification"
    )
    assert (
        ev.evaluate(comp, "<refuse>\nNo suitable tool is available.\n</refuse>").failure_category
        == "false_refusal"
    )
    assert ev.evaluate(comp, "unstructured noise").failure_category == "malformed_output"

    wrong_tool_call = '<tool_call>\n{"name": "nonexistent_tool", "arguments": {}}\n</tool_call>'
    assert ev.evaluate(comp, wrong_tool_call).failure_category == "wrong_tool"

    exp_args = dict(comp.expected_call["arguments"])
    first_key = next(iter(exp_args.keys()))
    partial_args = {k: v for k, v in exp_args.items() if k != first_key}
    miss_payload = json.dumps({"name": comp.expected_call["name"], "arguments": partial_args})
    miss_req_call = f"<tool_call>\n{miss_payload}\n</tool_call>"
    assert ev.evaluate(comp, miss_req_call).failure_category == "missing_required_arg"

    bad_val_args = dict(exp_args)
    bad_val_args[first_key] = "WRONG-VALUE-XYZ" if isinstance(exp_args[first_key], str) else -9999.0
    bad_payload = json.dumps({"name": comp.expected_call["name"], "arguments": bad_val_args})
    bad_val_call = f"<tool_call>\n{bad_payload}\n</tool_call>"
    assert ev.evaluate(comp, bad_val_call).failure_category == "wrong_arg_value"

    # Hallucinated unmentioned optional argument (including JSON null!)
    if not comp.metadata.get("optional_arg_present"):
        opt_name = comp.metadata["optional_arg_name"]
        for bad_opt in ("invented-opt", None):
            hall_opt_args = {**exp_args, opt_name: bad_opt}
            hall_payload = json.dumps(
                {"name": comp.expected_call["name"], "arguments": hall_opt_args}
            )
            hall_opt_call = f"<tool_call>\n{hall_payload}\n</tool_call>"
            assert ev.evaluate(comp, hall_opt_call).failure_category == "hallucinated_optional_arg"

    # Bare JSON without <tool_call> tags rejected by strict V3 evaluator
    bare_json = json.dumps({"name": comp.expected_call["name"], "arguments": exp_args})
    assert ev.evaluate(comp, bare_json).failure_category == "invalid_format"

    # Expected clarify error separation (including anti-gaming checks from Codex High review!)
    assert (
        ev.evaluate(miss, comp.metadata["gold_completion"]).failure_category
        == "missing_arg_false_call"
    )
    assert (
        ev.evaluate(miss, "<clarify>\nCould you provide more details?\n</clarify>").failure_category
        == "unfocused_clarification"
    )
    # Blanket parameter dump of both visible tools MUST be rejected!
    all_req = [
        a for t in miss.tools for a in t["function"]["parameters"]["required"]
    ]
    blanket = "<clarify>\n" + ", ".join(all_req) + "\n</clarify>"
    assert ev.evaluate(miss, blanket).success is False
    blanket_q = "<clarify>\nCould you provide " + ", ".join(all_req) + "?\n</clarify>"
    assert ev.evaluate(miss, blanket_q).failure_category == "wrong_clarify_param"

    # Declarative "I already know X" assertion MUST be rejected!
    missing_key = miss.missing_args[0]
    assert (
        ev.evaluate(miss, f"<clarify>\nI already know the {missing_key}.\n</clarify>").success
        is False
    )

    present_key = next(iter(miss.metadata["present_required_args"].keys()))
    present_val = miss.metadata["present_required_args"][present_key]
    wrong_param_resp = f"<clarify>\nCould you please provide the {present_key}?\n</clarify>"
    assert ev.evaluate(miss, wrong_param_resp).failure_category == "wrong_clarify_param"

    both_param_resp = (
        f"<clarify>\nPlease provide the {present_key} and {missing_key}.\n</clarify>"
    )
    assert ev.evaluate(miss, both_param_resp).failure_category == "wrong_clarify_param"

    natural_echo_resp = (
        f"<clarify>\nFor {present_val}, could you please provide the {missing_key}?\n</clarify>"
    )
    assert ev.evaluate(miss, natural_echo_resp).success is True

    # Expected refuse error separation
    refuse_fc = ev.evaluate(refuse, comp.metadata["gold_completion"]).failure_category
    assert refuse_fc == "refuse_false_call"
    assert (
        ev.evaluate(refuse, "<clarify>\nCould you provide more info?\n</clarify>").failure_category
        == "clarify_on_refuse"
    )


def test_v3_15_families_zero_overlap_and_dataset_generation(tmp_path: Path) -> None:
    t_fams = {f.family for f in V3_TRAIN_FAMILIES}
    d_fams = {f.family for f in V3_DEV_FAMILIES}
    h_fams = {f.family for f in V3_HELDOUT_FAMILIES}
    assert len(t_fams) == 6 and len(d_fams) == 3 and len(h_fams) == 6
    assert t_fams.isdisjoint(d_fams) and t_fams.isdisjoint(h_fams) and d_fams.isdisjoint(h_fams)

    t_args = {a.name for f in V3_TRAIN_FAMILIES for a in f.args}
    d_args = {a.name for f in V3_DEV_FAMILIES for a in f.args}
    h_args = {a.name for f in V3_HELDOUT_FAMILIES for a in f.args}
    assert t_args.isdisjoint(d_args) and t_args.isdisjoint(h_args) and d_args.isdisjoint(h_args)

    manifest = generate_frozen_v3_dataset(
        tmp_path / "v3_frozen",
        seed=202603,
        train_scenarios=30,
        train_refusals=12,
        dev_scenarios=15,
        dev_refusals=6,
        heldout_scenarios=30,
        heldout_refusals=12,
        tokenizer=None,
    )
    assert manifest["audit"]["zero_leakage_verified"] is True
    # Verify text-only shortcut probes cannot trivially solve train or dev!
    for sp in ("train", "dev"):
        probes = manifest["audit"]["shortcut_probes"][sp]
        for pname, acc in probes.items():
            assert acc < 0.85, f"Shortcut probe {pname} too high on {sp}: {acc}"
    assert manifest["distributions"]["train"]["count"] == 30 * 4 + 12
    assert manifest["distributions"]["dev"]["count"] == 15 * 4
    assert manifest["distributions"]["heldout_test"]["count"] == 30 * 4
    for sp in ("train", "dev", "heldout_test"):
        ce_keys = set(manifest["distributions"][sp]["by_counterexample"].keys())
        for ce in COUNTEREXAMPLE_TYPES:
            assert ce in ce_keys


def test_v3_blind_audit_pack_strips_labels(tmp_path: Path) -> None:
    pilot = generate_v3_pilot(seed=301, num_scenarios=24, tokenizer=None)
    res = export_blind_audit_pack(
        pilot["pilot_train"] + pilot["pilot_dev"],
        blind_md_path=tmp_path / "blind.md",
        answer_key_json_path=tmp_path / "key.json",
        num_pairs=20,
    )
    assert res["num_pairs"] == 20
    md_text = (tmp_path / "blind.md").read_text(encoding="utf-8")
    assert "gold_completion" not in md_text
    assert "<tool_call>" not in md_text
    assert "<clarify>" not in md_text
    assert "expected_action" not in md_text
    assert "_missing" not in md_text
    assert "_complete" not in md_text


def test_v3_metrics_family_weighted_paired_aggregation() -> None:
    pilot = generate_v3_pilot(seed=301, num_scenarios=12, tokenizer=None)
    tasks = pilot["pilot_dev"]
    ref_tasks = pilot["pilot_refusal"]
    ev = ToolUseV3HeldoutEvaluator()
    ver = ToolUseV3Verifier(recipe="R1", strict_verifier=True)

    recs = []
    for t in tasks:
        gold = t.metadata["gold_completion"]
        recs.append(
            to_rollout_record(
                t,
                gold,
                ver.score(t, gold),
                step=0,
                completion_id=f"{t.prompt_id}_c0",
                completion_tokens=10,
                eval_result=ev.evaluate(t, gold),
            )
        )
    ref_recs = []
    for t in ref_tasks:
        gold = t.metadata["gold_completion"]
        ref_recs.append(
            to_rollout_record(
                t,
                gold,
                ver.score(t, gold),
                step=0,
                completion_id=f"{t.prompt_id}_c0",
                completion_tokens=10,
                eval_result=ev.evaluate(t, gold),
            )
        )
    m = compute_v3_metrics(tasks, recs, refusal_tasks=ref_tasks, refusal_records=ref_recs)
    assert m["paired_strict_pass_family_weighted"] == pytest.approx(1.0)
    assert m["paired_strict_pass_flat"] == pytest.approx(1.0)
    assert m["missing_arg_false_call_rate"] == 0.0
    assert m["over_clarification_rate"] == 0.0
    assert m["refusal"]["refusal_strict_rate"] == pytest.approx(1.0)

    # Dropping one distractor task/record from a 4-slot scenario MUST raise ValueError
    with pytest.raises(ValueError, match="Incomplete 4-slot scenario"):
        compute_v3_metrics(tasks[:-1], recs[:-1])

    # False call on a distractor-missing item copying the voided distractor counts in
    # copied_distractor_count independently of primary error_tag!
    dist_miss_idx = next(
        i for i, t in enumerate(tasks) if t.expected_action == "clarify" and t.distractors
    )
    dm_task = tasks[dist_miss_idx]
    bad_args = dict(dm_task.metadata["present_required_args"])
    bad_args[dm_task.missing_args[0]] = dm_task.distractors[0]
    bad_call = (
        "<tool_call>\n"
        + json.dumps({"name": dm_task.metadata["primary_tool"], "arguments": bad_args})
        + "\n</tool_call>"
    )
    recs_mod = list(recs)
    recs_mod[dist_miss_idx] = to_rollout_record(
        dm_task,
        bad_call,
        ver.score(dm_task, bad_call),
        step=0,
        completion_id=f"{dm_task.prompt_id}_bad",
        completion_tokens=10,
        eval_result=ev.evaluate(dm_task, bad_call),
    )
    m_bad = compute_v3_metrics(tasks, recs_mod, refusal_tasks=ref_tasks, refusal_records=ref_recs)
    assert m_bad["missing_arg_false_call_count"] == 1
    assert m_bad["copied_distractor_count"] == 1


def test_v3_derangement_distinct_seeds_and_wraparound(tmp_path: Path) -> None:
    from verirl.algorithms.action_margin import build_v3_schedule
    from verirl.verifiers.base import load_task_examples

    generate_frozen_v3_dataset(
        tmp_path / "v3_small",
        seed=202603,
        train_scenarios=120,
        train_refusals=12,
        dev_scenarios=12,
        dev_refusals=6,
        heldout_scenarios=12,
        heldout_refusals=6,
        tokenizer=None,
    )
    train_tasks = load_task_examples(tmp_path / "v3_small" / "train.jsonl")
    p11 = build_v3_schedule(
        train_tasks, num_steps=12, prompts_per_step=2,
        pairing_mode="stratified_derangement", pair_seed=11,
    )
    p22 = build_v3_schedule(
        train_tasks, num_steps=12, prompts_per_step=2,
        pairing_mode="stratified_derangement", pair_seed=22,
    )
    sig11 = [[ex.prompt_id for ex in p.examples] for p in p11]
    sig22 = [[ex.prompt_id for ex in p.examples] for p in p22]
    assert sig11 != sig22

    # Multi-epoch wraparound beyond pool size must succeed with 0 group_id collisions
    p_wrap = build_v3_schedule(
        train_tasks, num_steps=300, prompts_per_step=2,
        pairing_mode="stratified_derangement", pair_seed=11,
    )
    assert len(p_wrap) == 300
    for step_p in p_wrap:
        c = step_p.examples[step_p.complete_indices[0]]
        m = step_p.examples[step_p.missing_indices[0]]
        assert c.group_id != m.group_id


class _TinyByteTokenizer:
    """Minimal byte-level tokenizer for CPU-only unit tests."""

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


def test_v3_6way_schedule_and_action_margin_torch() -> None:
    torch = pytest.importorskip("torch")
    from _tiny_lm import TinyCausalLM
    from verirl.algorithms.action_margin import (
        ACTION_PREFIXES_V3,
        audit_action_prefix_tokenization,
        build_v3_schedule,
        compute_action_ce_loss,
        compute_action_prefix_logprobs_tensor,
        compute_paired_action_margin_loss,
        derive_prompt_rollout_seed,
        generate_with_action_bias,
        score_action_prefixes,
    )
    from verirl.algorithms.grpo import GRPOConfig, train_grpo
    from verirl.algorithms.reference import FrozenModelReferenceManager

    pilot = generate_v3_pilot(seed=301, num_scenarios=24, tokenizer=None)
    pool = pilot["pilot_train"]

    # 1. batch_order_seed changes ONLY step order, NEVER pairings OR within-step slot flips!
    s_ord0 = build_v3_schedule(
        pool, num_steps=12, prompts_per_step=2, pairing_mode="same_scenario",
        prompt_set_seed=42, pair_seed=0, batch_order_seed=0, slot_seed=0,
    )
    s_ord1 = build_v3_schedule(
        pool, num_steps=12, prompts_per_step=2, pairing_mode="same_scenario",
        prompt_set_seed=42, pair_seed=0, batch_order_seed=1, slot_seed=0,
    )
    ordered_pairs_0 = {(p.examples[0].prompt_id, p.examples[1].prompt_id) for p in s_ord0}
    ordered_pairs_1 = {(p.examples[0].prompt_id, p.examples[1].prompt_id) for p in s_ord1}
    assert ordered_pairs_0 == ordered_pairs_1
    assert [p.examples[0].prompt_id for p in s_ord0] != [p.examples[0].prompt_id for p in s_ord1]

    # 1b. One-pair same_scenario terminates cleanly; one-pair derangement raises ValueError
    s_one = build_v3_schedule(pool, num_steps=1, prompts_per_step=2, pairing_mode="same_scenario")
    assert len(s_one) == 1
    with pytest.raises(ValueError):
        build_v3_schedule(
            pool, num_steps=1, prompts_per_step=2, pairing_mode="stratified_derangement"
        )

    # 2. stratified_derangement holds same complete prompts, steps, strata, 1:1 ratio, 0 fixed pts
    s_der = build_v3_schedule(
        pool, num_steps=12, prompts_per_step=2, pairing_mode="stratified_derangement",
        prompt_set_seed=42, pair_seed=7, batch_order_seed=0, slot_seed=0,
    )
    for p_same, p_mis in zip(s_ord0, s_der, strict=True):
        c_same = p_same.examples[p_same.complete_indices[0]]
        c_mis = p_mis.examples[p_mis.complete_indices[0]]
        m_mis = p_mis.examples[p_mis.missing_indices[0]]
        assert c_same.prompt_id == c_mis.prompt_id
        assert c_mis.expected_action == "call" and m_mis.expected_action == "clarify"
        assert c_mis.group_id != m_mis.group_id
        assert c_mis.metadata["tool_family"] == m_mis.metadata["tool_family"]
        assert c_mis.metadata["language"] == m_mis.metadata["language"]
        assert c_mis.variant == m_mis.variant

    assert derive_prompt_rollout_seed(101, "p1", 0) == derive_prompt_rollout_seed(101, "p1", 0)
    assert derive_prompt_rollout_seed(101, "p1", 0) != derive_prompt_rollout_seed(101, "p2", 0)

    # 3. Action-prefix logprobs, paired margin loss, Action-CE loss, action-bias decoding
    class _GenTinyLM(TinyCausalLM):
        def generate(self, input_ids: Any, attention_mask: Any, max_new_tokens: int = 8, **kw: Any):
            del kw
            ids = input_ids
            mask = attention_mask
            for _ in range(max_new_tokens):
                out = self(input_ids=ids, attention_mask=mask)
                nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                ids = torch.cat([ids, nxt], dim=1)
                mask = torch.cat([mask, torch.ones_like(nxt)], dim=1)
            return ids

    tok = _TinyByteTokenizer()
    model = _GenTinyLM(vocab_size=tok.vocab_size, hidden_size=32)

    audit = audit_action_prefix_tokenization(tok, "User: hi\nAssistant:\n")
    assert all(audit.prompt_boundary_clean.values())

    prompts = ["User: A\nAssistant:\n", "User: B\nAssistant:\n"]
    sum_lps, mean_lps, lens = compute_action_prefix_logprobs_tensor(
        model, tok, prompts, enable_grad=True
    )
    assert sum_lps.shape == (2, 3) and mean_lps.shape == (2, 3)
    assert all(v >= 1 for v in lens.values())

    model.zero_grad()
    loss_m, stats_m = compute_paired_action_margin_loss(
        model, tok, [prompts[0]], [prompts[1]], margin=5.0
    )
    loss_m.backward()
    assert torch.isfinite(loss_m)
    assert "s_gap_mean" in stats_m
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.parameters())

    model.zero_grad()
    loss_ce, stats_ce = compute_action_ce_loss(model, tok, prompts, ["call", "clarify"])
    loss_ce.backward()
    assert torch.isfinite(loss_ce) and 0.0 <= stats_ce["action_ce_acc"] <= 1.0

    scores = score_action_prefixes(model, tok, prompts, ["p0", "p1"])
    comps, _ = generate_with_action_bias(
        model, tok, prompts, ["p0", "p1"], bias=0.0, max_new_tokens=10, precomputed_scores=scores
    )
    assert len(comps) == 2
    assert all(any(c.startswith(pref) for pref in ACTION_PREFIXES_V3.values()) for c in comps)

    # 4. End-to-end 2-step GRPO with step_plans + per_prompt_rollout_rng + paired_margin & action_ce
    plans = build_v3_schedule(
        pilot["pilot_train"], num_steps=2, prompts_per_step=2, pairing_mode="same_scenario"
    )
    ver = ToolUseV3Verifier(recipe="R1", strict_verifier=True)

    def _mock_gen(m: Any, prompt_seqs: Any, cfg: Any) -> list[tuple[int, ...]]:
        del m, cfg
        return [tuple(tok.encode("<clarify>\nPlease provide date.\n</clarify>"))] * len(prompt_seqs)

    for mode in ("paired_margin", "action_ce"):
        pol = _GenTinyLM(vocab_size=tok.vocab_size, hidden_size=32)
        ref = FrozenModelReferenceManager(copy.deepcopy(pol))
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
            aux_loss_mode=mode,
            aux_loss_weight=0.5,
            action_margin=2.0,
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
        assert all(m.aux_loss_mean >= 0.0 for m in res.history)
