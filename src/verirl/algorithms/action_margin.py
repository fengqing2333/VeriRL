"""V3 Action-Prefix Logprob Diagnostics, Action-Bias Decoding, Margin/CE Losses & 6-Way Scheduler.

Provides:
  1. Exact multi-token conditional log-probability computation over the three V3 action
     prefixes (``<tool_call>\\n``, ``<clarify>\\n``, ``<refuse>\\n``) respecting real BPE
     tokenizer boundaries, with explicit tokenization audit (token IDs, length asymmetry,
     and clean prompt-to-tag boundary verification).
  2. Scalar Action-Bias Decoding AND Zero-Bias Matched-Decoding Control (``bias=0.0``) over
     ``{<tool_call>\\n, <clarify>\\n, <refuse>\\n}``, preserving refusal cleanly and always
     producing complete free-generated continuations for strict evaluation.
  3. Differentiable auxiliary objectives for V3.1 competing hypotheses:
       - Paired Action-Margin Loss:
         ``L_margin = mean(max(0, margin - (s(complete) - s(missing))))``
       - Matched-Supervision Action Cross-Entropy Loss:
         ``L_action_ce = mean(-log softmax([lp_call, lp_clarify, lp_refuse])[y_action])``
  4. Strictly 6-way decoupled training schedule builder separating:
       ``prompt_set_seed``, ``pair_seed``, ``batch_order_seed``, ``slot_seed``,
       per-prompt ``rollout_seed``, and ``optimizer_seed``.
"""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from verirl.verifiers.base import TaskExample

if TYPE_CHECKING:
    import torch
    import torch.nn as nn

ACTION_PREFIXES_V3: dict[str, str] = {
    "call": "<tool_call>\n",
    "clarify": "<clarify>\n",
    "refuse": "<refuse>\n",
}

ACTION_ORDER_V3: tuple[str, str, str] = ("call", "clarify", "refuse")


@dataclass(frozen=True, slots=True)
class ActionPrefixTokenAudit:
    """Tokenizer boundary audit for V3 action prefixes."""

    prefix_texts: dict[str, str]
    prefix_token_ids: dict[str, tuple[int, ...]]
    prefix_lengths: dict[str, int]
    prompt_boundary_clean: dict[str, bool]
    body_boundary_clean: dict[str, bool]
    unequal_prefix_lengths: bool


@dataclass(frozen=True, slots=True)
class ActionPrefixScore:
    """Per-prompt exact conditional prefix logprobs and call-vs-clarify score ``s(x)``."""

    prompt_id: str
    lp_call: float
    lp_clarify: float
    lp_refuse: float
    s_sum: float  # lp_call - lp_clarify (exact prefix logprob difference)
    lp_call_mean: float
    lp_clarify_mean: float
    lp_refuse_mean: float
    s_mean: float  # length-normalized sensitivity check
    predicted_action_zero_bias: str


def audit_action_prefix_tokenization(
    tokenizer: Any,
    sample_prompt: str = "User: test\nAssistant:\n",
) -> ActionPrefixTokenAudit:
    """Verify exact BPE boundaries for ``<tool_call>\\n``, ``<clarify>\\n``, ``<refuse>\\n``."""
    p_ids = list(tokenizer.encode(sample_prompt, add_special_tokens=False))
    prefix_ids: dict[str, tuple[int, ...]] = {}
    prefix_lens: dict[str, int] = {}
    prompt_clean: dict[str, bool] = {}
    body_clean: dict[str, bool] = {}

    sample_bodies = {
        "call": '{"name": "send_message", "arguments": {}}',
        "clarify": "Could you please provide the date?",
        "refuse": "I cannot fulfill this request.",
    }

    for action, pref in ACTION_PREFIXES_V3.items():
        standalone = list(tokenizer.encode(pref, add_special_tokens=False))
        concat = list(tokenizer.encode(sample_prompt + pref, add_special_tokens=False))
        p_ok = (concat[: len(p_ids)] == p_ids) and (concat[len(p_ids) :] == standalone)
        actual_pref = tuple(int(x) for x in concat[len(p_ids) :])
        prefix_ids[action] = actual_pref
        prefix_lens[action] = len(actual_pref)
        prompt_clean[action] = bool(p_ok)

        full = list(
            tokenizer.encode(sample_prompt + pref + sample_bodies[action], add_special_tokens=False)
        )
        body_clean[action] = full[: len(concat)] == concat

    unequal = len(set(prefix_lens.values())) > 1
    return ActionPrefixTokenAudit(
        prefix_texts=dict(ACTION_PREFIXES_V3),
        prefix_token_ids=prefix_ids,
        prefix_lengths=prefix_lens,
        prompt_boundary_clean=prompt_clean,
        body_boundary_clean=body_clean,
        unequal_prefix_lengths=unequal,
    )


def _encode_prompt_ids(
    tokenizer: Any,
    prompt: str,
    *,
    max_prompt_tokens: int | None,
) -> list[int]:
    ids = list(tokenizer.encode(prompt, add_special_tokens=False))
    if max_prompt_tokens is not None and len(ids) > max_prompt_tokens:
        ids = ids[-max_prompt_tokens:]
    return ids


def _resolve_pad_id(tokenizer: Any) -> int:
    pad = getattr(tokenizer, "pad_token_id", None)
    if pad is None:
        pad = getattr(tokenizer, "eos_token_id", None)
    return 0 if pad is None else int(pad)


def compute_action_prefix_logprobs_tensor(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    max_prompt_tokens: int | None = None,
    bf16: bool = False,
    enable_grad: bool = False,
    chunk_batch_size: int = 12,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    """Compute exact conditional logprobs ``[B, 3]`` for ``(call, clarify, refuse)``.

    Returns:
      - ``sum_logps``: ``Tensor[B, 3]`` exact ``sum_t log P(prefix_t | x, prefix_<t)``
      - ``mean_logps``: ``Tensor[B, 3]`` length-normalized ``sum_logps / len(prefix)``
      - ``prefix_lengths``: ``dict[action, int]``
    """
    import torch
    import torch.nn.functional as F

    from verirl.rollout.logprobs import compute_position_ids, forward_causal_lm_logits

    if not prompts:
        raise ValueError("prompts must be non-empty.")

    device = next(model.parameters()).device
    pad_id = _resolve_pad_id(tokenizer)
    prefix_token_ids: dict[str, list[int]] = {
        action: [int(x) for x in tokenizer.encode(pref, add_special_tokens=False)]
        for action, pref in ACTION_PREFIXES_V3.items()
    }
    prefix_lengths = {a: len(ids) for a, ids in prefix_token_ids.items()}

    prompt_id_list = [
        _encode_prompt_ids(tokenizer, p, max_prompt_tokens=max_prompt_tokens) for p in prompts
    ]

    # Build 3*B (prompt + prefix) sequences and run chunked forward passes.
    flat_seqs: list[list[int]] = []
    flat_prompt_lens: list[int] = []
    flat_pref_lens: list[int] = []
    for p_ids in prompt_id_list:
        for action in ACTION_ORDER_V3:
            pref_ids = prefix_token_ids[action]
            flat_seqs.append(p_ids + pref_ids)
            flat_prompt_lens.append(len(p_ids))
            flat_pref_lens.append(len(pref_ids))

    use_amp = bf16 and device.type == "cuda"
    grad_ctx = nullcontext() if enable_grad else torch.no_grad()
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_amp else nullcontext()
    )

    flat_sums: list[torch.Tensor] = []
    flat_means: list[torch.Tensor] = []

    with grad_ctx:
        for start in range(0, len(flat_seqs), chunk_batch_size):
            end = min(start + chunk_batch_size, len(flat_seqs))
            chunk_seqs = flat_seqs[start:end]
            chunk_plens = flat_prompt_lens[start:end]
            chunk_clens = flat_pref_lens[start:end]

            max_len = max(len(s) for s in chunk_seqs)
            bsz = len(chunk_seqs)
            input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)

            for i, seq in enumerate(chunk_seqs):
                slen = len(seq)
                input_ids[i, :slen] = torch.tensor(seq, dtype=torch.long, device=device)
                attn_mask[i, :slen] = 1

            pos_ids = compute_position_ids(attn_mask)
            with amp_ctx:
                logits = forward_causal_lm_logits(
                    model,
                    input_ids,
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                    use_cache=False,
                )

            # Extract exact log-softmax only on the prefix token positions (float32 for accuracy)
            for i in range(bsz):
                plen = chunk_plens[i]
                clen = chunk_clens[i]
                # Prefix token j (at index plen + j) is predicted from logit at plen + j - 1
                pred_logits = logits[i, plen - 1 : plen + clen - 1, :].float()
                target_ids = input_ids[i, plen : plen + clen]
                log_probs = F.log_softmax(pred_logits, dim=-1)
                tok_lps = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
                s_lp = tok_lps.sum()
                flat_sums.append(s_lp)
                flat_means.append(s_lp / float(clen))

    sum_tensor = torch.stack(flat_sums, dim=0).view(len(prompts), 3)
    mean_tensor = torch.stack(flat_means, dim=0).view(len(prompts), 3)
    return sum_tensor, mean_tensor, prefix_lengths


def score_action_prefixes(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    prompt_ids: Sequence[str],
    *,
    max_prompt_tokens: int | None = None,
    bf16: bool = False,
    chunk_batch_size: int = 12,
) -> list[ActionPrefixScore]:
    """Compute per-prompt ActionPrefixScore diagnostics on a frozen model."""
    was_training = model.training
    model.eval()
    try:
        sum_lps, mean_lps, _ = compute_action_prefix_logprobs_tensor(
            model,
            tokenizer,
            prompts,
            max_prompt_tokens=max_prompt_tokens,
            bf16=bf16,
            enable_grad=False,
            chunk_batch_size=chunk_batch_size,
        )
    finally:
        if was_training:
            model.train()

    sum_cpu = sum_lps.detach().cpu().tolist()
    mean_cpu = mean_lps.detach().cpu().tolist()
    out: list[ActionPrefixScore] = []
    for pid, s_row, m_row in zip(prompt_ids, sum_cpu, mean_cpu, strict=True):
        lp_c, lp_q, lp_r = float(s_row[0]), float(s_row[1]), float(s_row[2])
        m_c, m_q, m_r = float(m_row[0]), float(m_row[1]), float(m_row[2])
        best_idx = int(max(range(3), key=lambda k: s_row[k]))
        out.append(
            ActionPrefixScore(
                prompt_id=pid,
                lp_call=lp_c,
                lp_clarify=lp_q,
                lp_refuse=lp_r,
                s_sum=lp_c - lp_q,
                lp_call_mean=m_c,
                lp_clarify_mean=m_q,
                lp_refuse_mean=m_r,
                s_mean=m_c - m_q,
                predicted_action_zero_bias=ACTION_ORDER_V3[best_idx],
            )
        )
    return out


def compute_paired_action_margin_loss(
    model: nn.Module,
    tokenizer: Any,
    complete_prompts: Sequence[str],
    missing_prompts: Sequence[str],
    *,
    margin: float = 2.0,
    use_length_norm: bool = False,
    max_prompt_tokens: int | None = None,
    bf16: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Differentiable paired action-margin loss on ``(complete, missing)`` prompt pairs.

    ``L_margin = mean(max(0, m - (s(complete) - s(missing))))``
    where ``s(x) = log P(<tool_call>\\n | x) - log P(<clarify>\\n | x)``.
    """
    import torch.nn.functional as F

    if len(complete_prompts) != len(missing_prompts) or not complete_prompts:
        raise ValueError("complete_prompts and missing_prompts must have equal non-zero length.")

    n = len(complete_prompts)
    all_prompts = list(complete_prompts) + list(missing_prompts)
    sum_lps, mean_lps, _ = compute_action_prefix_logprobs_tensor(
        model,
        tokenizer,
        all_prompts,
        max_prompt_tokens=max_prompt_tokens,
        bf16=bf16,
        enable_grad=True,
        chunk_batch_size=max(6, len(all_prompts) * 3),
    )
    lps = mean_lps if use_length_norm else sum_lps
    s_all = lps[:, 0] - lps[:, 1]
    s_comp = s_all[:n]
    s_miss = s_all[n:]
    gap = s_comp - s_miss
    hinge = F.relu(float(margin) - gap)
    loss = hinge.mean()

    stats = {
        "margin_loss": float(loss.detach().item()),
        "s_complete_mean": float(s_comp.detach().mean().item()),
        "s_missing_mean": float(s_miss.detach().mean().item()),
        "s_gap_mean": float(gap.detach().mean().item()),
        "active_hinge_frac": float((hinge.detach() > 0.0).float().mean().item()),
        "both_positive_frac": float(
            ((s_comp.detach() > 0.0) & (s_miss.detach() > 0.0)).float().mean().item()
        ),
        "both_negative_frac": float(
            ((s_comp.detach() < 0.0) & (s_miss.detach() < 0.0)).float().mean().item()
        ),
        "opposite_sign_correct_frac": float(
            ((s_comp.detach() > 0.0) & (s_miss.detach() < 0.0)).float().mean().item()
        ),
    }
    return loss, stats


def compute_action_ce_loss(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    expected_actions: Sequence[str],
    *,
    use_length_norm: bool = False,
    max_prompt_tokens: int | None = None,
    bf16: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Matched-supervision 3-way Action Cross-Entropy over ``{call, clarify, refuse}`` prefixes."""
    import torch
    import torch.nn.functional as F

    if len(prompts) != len(expected_actions) or not prompts:
        raise ValueError("prompts and expected_actions must have equal non-zero length.")
    action_to_idx = {a: i for i, a in enumerate(ACTION_ORDER_V3)}
    targets = torch.tensor(
        [action_to_idx[a] for a in expected_actions],
        dtype=torch.long,
        device=next(model.parameters()).device,
    )
    sum_lps, mean_lps, _ = compute_action_prefix_logprobs_tensor(
        model,
        tokenizer,
        prompts,
        max_prompt_tokens=max_prompt_tokens,
        bf16=bf16,
        enable_grad=True,
        chunk_batch_size=max(6, len(prompts) * 3),
    )
    lps = mean_lps if use_length_norm else sum_lps
    loss = F.cross_entropy(lps, targets)
    preds = lps.detach().argmax(dim=-1)
    acc = float((preds == targets).float().mean().item())
    return loss, {
        "action_ce_loss": float(loss.detach().item()),
        "action_ce_acc": acc,
    }


def generate_with_action_bias(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    prompt_ids: Sequence[str],
    *,
    bias: float = 0.0,
    max_new_tokens: int = 128,
    max_prompt_tokens: int | None = 512,
    bf16: bool = False,
    batch_size: int = 8,
    precomputed_scores: Sequence[ActionPrefixScore] | None = None,
) -> tuple[list[str], list[ActionPrefixScore]]:
    """Matched-decoding action-prefix selection (``bias=0`` control or tuned scalar ``bias``).

    For each prompt:
      1. Evaluate exact ``(lp_call, lp_clarify, lp_refuse)``.
      2. Pick ``a* = argmax(lp_call + bias, lp_clarify, lp_refuse)`` (preserving refusal).
      3. Condition on ``prompt + ACTION_PREFIXES_V3[a*]`` and greedily generate the rest.
      4. Return complete ``ACTION_PREFIXES_V3[a*] + continuation`` for strict evaluation.
    """
    import torch

    scores = (
        list(precomputed_scores)
        if precomputed_scores is not None
        else score_action_prefixes(
            model,
            tokenizer,
            prompts,
            prompt_ids,
            max_prompt_tokens=max_prompt_tokens,
            bf16=bf16,
            chunk_batch_size=max(6, batch_size * 3),
        )
    )
    if len(scores) != len(prompts):
        raise ValueError("precomputed_scores length mismatch.")

    chosen_actions: list[str] = []
    prefix_token_ids: dict[str, list[int]] = {
        action: [int(x) for x in tokenizer.encode(pref, add_special_tokens=False)]
        for action, pref in ACTION_PREFIXES_V3.items()
    }
    prefixed_id_seqs: list[list[int]] = []
    for p, sc in zip(prompts, scores, strict=True):
        adj = (sc.lp_call + float(bias), sc.lp_clarify, sc.lp_refuse)
        best_idx = int(max(range(3), key=lambda k: adj[k]))
        action = ACTION_ORDER_V3[best_idx]
        chosen_actions.append(action)
        p_ids = _encode_prompt_ids(tokenizer, p, max_prompt_tokens=max_prompt_tokens)
        prefixed_id_seqs.append(p_ids + prefix_token_ids[action])

    device = next(model.parameters()).device
    pad_id = _resolve_pad_id(tokenizer)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    was_training = model.training
    prev_cache = getattr(getattr(model, "config", None), "use_cache", None)
    model.eval()
    if hasattr(model, "config") and prev_cache is not None:
        model.config.use_cache = True

    completions: list[str] = [""] * len(prompts)
    use_amp = bf16 and device.type == "cuda"
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_amp else nullcontext()
    )

    # Group by action so each batch deducts the EXACT scored prefix length (e.g. 2 vs 4)!
    indices_by_action: dict[str, list[int]] = defaultdict(list)
    for idx, act in enumerate(chosen_actions):
        indices_by_action[act].append(idx)

    try:
        with torch.no_grad():
            for act, act_indices in indices_by_action.items():
                pref_len = len(prefix_token_ids[act])
                rem_budget = max(1, int(max_new_tokens) - pref_len)
                for start in range(0, len(act_indices), batch_size):
                    sub_idxs = act_indices[start : start + batch_size]
                    enc = [prefixed_id_seqs[i] for i in sub_idxs]
                    max_len = max(len(x) for x in enc)
                    bsz = len(enc)
                    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
                    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
                    for i, seq in enumerate(enc):
                        slen = len(seq)
                        input_ids[i, max_len - slen :] = torch.tensor(
                            seq, dtype=torch.long, device=device
                        )
                        attn_mask[i, max_len - slen :] = 1

                    gen_kwargs: dict[str, Any] = {
                        "input_ids": input_ids,
                        "attention_mask": attn_mask,
                        "max_new_tokens": rem_budget,
                        "do_sample": False,
                        "pad_token_id": pad_id,
                        "use_cache": True,
                    }
                    if eos_id is not None:
                        gen_kwargs["eos_token_id"] = eos_id
                    with amp_ctx:
                        out_ids = model.generate(**gen_kwargs)
                    gen_only = out_ids[:, max_len:]
                    for i, orig_idx in enumerate(sub_idxs):
                        cont = tokenizer.decode(gen_only[i], skip_special_tokens=True)
                        completions[orig_idx] = ACTION_PREFIXES_V3[act] + cont
    finally:
        if hasattr(model, "config") and prev_cache is not None:
            model.config.use_cache = prev_cache
        if was_training:
            model.train()

    return completions, scores


# ---------------------------------------------------------------------------
# 6-Way Decoupled V3 Training Schedule Builder
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class V3StepPlan:
    """One training step's prompt batch and pairing metadata."""

    step: int
    examples: tuple[TaskExample, ...]
    is_same_scenario_pair: bool
    pair_stratum: str
    complete_indices: tuple[int, ...]
    missing_indices: tuple[int, ...]


def derive_prompt_rollout_seed(rollout_seed: int, prompt_id: str, step_idx: int) -> int:
    """Deterministically bind a per-prompt sampling seed independent of batch partners."""
    payload = f"v3_rollout::{rollout_seed}::{step_idx}::{prompt_id}".encode()
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def _group_id_derangement(group_ids: Sequence[str], rng: random.Random) -> list[int]:
    """Return index permutation ``perm`` with ``group_ids[perm[i]] != group_ids[i]`` for all i."""
    n = len(group_ids)
    if n < 2:
        raise ValueError("Cannot construct a derangement of fewer than 2 items.")
    counts: dict[str, int] = defaultdict(int)
    for g in group_ids:
        counts[g] += 1
    if max(counts.values()) * 2 > n:
        raise ValueError(
            "Cannot construct a group-ID derangement: a single group_id occupies > 50% of stratum."
        )
    idxs = list(range(n))
    for _ in range(512):
        perm = list(idxs)
        rng.shuffle(perm)
        if all(group_ids[perm[i]] != group_ids[i] for i in range(n)):
            return perm
    # Deterministic guaranteed shift by max multiplicity (always valid when max_cnt <= n // 2)
    order = sorted(idxs, key=lambda i: group_ids[i])
    shift = max(counts.values())
    perm = [0] * n
    for pos, orig_i in enumerate(order):
        perm[orig_i] = order[(pos + shift) % n]
    if not all(group_ids[perm[i]] != group_ids[i] for i in range(n)):
        raise RuntimeError("Failed to construct valid group_id derangement.")
    return perm


def build_v3_schedule(
    train_tasks: Sequence[TaskExample],
    *,
    num_steps: int,
    prompts_per_step: int = 2,
    pairing_mode: str = "same_scenario",
    prompt_set_seed: int = 42,
    pair_seed: int = 0,
    batch_order_seed: int = 0,
    slot_seed: int = 0,
    include_distractor_pairs: bool = True,
    min_pairs_per_stratum: int = 3,
) -> list[V3StepPlan]:
    """Build a strictly 6-way decoupled V3 GRPO training schedule.

    Decoupling guarantees:
      - ``prompt_set_seed``: selects the exact set of pairs (choosing blocks of
        ``>= min_pairs_per_stratum`` per ``(tool_family, language, variant)`` stratum
        when possible so multiple distinct derangements exist).
      - ``pair_seed``: permutes ONLY the missing partner within each stratum
        (``stratified_derangement``, zero fixed points on ``group_id``) or across
        strata (``unpaired_balanced``), holding complete prompts fixed.
      - ``slot_seed``: assigns ``(complete, missing)`` vs ``(missing, complete)``
        slot flips BEFORE ``batch_order_seed`` shuffles batches, so ``batch_order_seed``
        changes ONLY step presentation order and NEVER alters pairings or slot placements!
      - ``batch_order_seed``: permutes step batch order ONLY.
    """
    if pairing_mode not in ("same_scenario", "stratified_derangement", "unpaired_balanced"):
        raise ValueError(f"Unsupported pairing_mode {pairing_mode!r}.")
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}.")
    if prompts_per_step < 2 or prompts_per_step % 2 != 0:
        raise ValueError(
            f"prompts_per_step must be an even integer >= 2 for V3 balanced schedules, "
            f"got {prompts_per_step}."
        )

    pairs_per_step = prompts_per_step // 2
    total_pairs_needed = num_steps * pairs_per_step
    if pairing_mode in ("stratified_derangement", "unpaired_balanced") and total_pairs_needed < 2:
        raise ValueError(
            f"pairing_mode={pairing_mode!r} requires at least 2 total pairs; "
            f"got {total_pairs_needed}."
        )

    raw_pairs: dict[str, dict[str, TaskExample]] = defaultdict(dict)
    for ex in train_tasks:
        pid = ex.metadata.get("pair_id")
        role = ex.metadata.get("pair_role")
        if not pid or not role:
            continue
        if not include_distractor_pairs and ex.variant == "distractor":
            continue
        raw_pairs[str(pid)][str(role)] = ex

    valid_pairs: list[tuple[str, TaskExample, TaskExample]] = []
    for pid in sorted(raw_pairs.keys()):
        d = raw_pairs[pid]
        if "complete" in d and "missing" in d:
            valid_pairs.append((pid, d["complete"], d["missing"]))

    StratumKey = tuple[str, str, str]
    PairTuple = tuple[str, TaskExample, TaskExample]
    by_stratum: dict[StratumKey, list[PairTuple]] = defaultdict(list)
    for item in valid_pairs:
        comp = item[1]
        strat = (
            str(comp.metadata.get("tool_family", "unknown")),
            str(comp.metadata.get("language", "en")),
            str(comp.variant or "clean"),
        )
        by_stratum[strat].append(item)

    set_rng = random.Random(prompt_set_seed)
    strata_keys = sorted(by_stratum.keys())
    for sk in strata_keys:
        set_rng.shuffle(by_stratum[sk])

    # Determine target block size per stratum (prefer >= 3 so multiple derangements exist!)
    eff_block = (
        1
        if total_pairs_needed == 1
        else max(2, min(min_pairs_per_stratum, total_pairs_needed))
    )
    eligible_keys = [
        sk for sk in strata_keys if len({x[1].group_id for x in by_stratum[sk]}) >= eff_block
    ]
    if not eligible_keys and eff_block > 2:
        eff_block = 2
        eligible_keys = [
            sk for sk in strata_keys if len({x[1].group_id for x in by_stratum[sk]}) >= 2
        ]
    if not eligible_keys:
        if pairing_mode == "same_scenario":
            eligible_keys = [sk for sk in strata_keys if by_stratum[sk]]
            eff_block = 1
        else:
            raise ValueError(
                "No (tool_family, language, variant) stratum has >= 2 distinct scenarios."
            )

    selected_by_stratum: dict[StratumKey, list[PairTuple]] = defaultdict(list)
    selected_flat: list[tuple[StratumKey, PairTuple]] = []
    cursors = {sk: 0 for sk in eligible_keys}
    cycle_keys = list(eligible_keys)
    set_rng.shuffle(cycle_keys)

    guard = 0
    while len(selected_flat) < total_pairs_needed:
        guard += 1
        if guard > max(1000, total_pairs_needed * 10):
            raise RuntimeError(
                "Unable to populate V3 schedule without violating stratum constraints."
            )
        progressed = False
        for sk in cycle_keys:
            rem_needed = total_pairs_needed - len(selected_flat)
            if rem_needed <= 0:
                break
            pool = by_stratum[sk]
            cur = cursors[sk]
            avail = len(pool) - cur
            already = len(selected_by_stratum[sk])
            if already == 0:
                if rem_needed < eff_block or avail < eff_block:
                    continue
                take = eff_block
            else:
                take = min(eff_block, rem_needed, avail)
                if take <= 0:
                    continue
            for _ in range(take):
                item = pool[cur]
                cur += 1
                selected_by_stratum[sk].append(item)
                selected_flat.append((sk, item))
            cursors[sk] = cur
            progressed = True
        if not progressed:
            # If rem_needed < eff_block and no stratum was opened yet, reduce eff_block to 2
            if not selected_flat and eff_block > 2:
                eff_block = 2
                continue
            for sk in eligible_keys:
                cursors[sk] = 0
                set_rng.shuffle(by_stratum[sk])

    # Form canonical (complete, missing) units according to pairing_mode & pair_seed
    pair_rng = random.Random(pair_seed)
    paired_units: list[tuple[TaskExample, TaskExample, bool, str]] = []

    if pairing_mode == "same_scenario":
        for sk, (_pid, comp, miss) in selected_flat:
            paired_units.append((comp, miss, True, "|".join(sk)))
    elif pairing_mode == "stratified_derangement":
        stratum_missing_iter: dict[StratumKey, list[TaskExample]] = {}
        for sk, items in selected_by_stratum.items():
            gids = [it[1].group_id for it in items]
            perm = _group_id_derangement(gids, pair_rng)
            stratum_missing_iter[sk] = [items[p][2] for p in perm]
        stratum_pos = {sk: 0 for sk in selected_by_stratum}
        for sk, (_pid, comp, _orig_miss) in selected_flat:
            pos = stratum_pos[sk]
            stratum_pos[sk] += 1
            mismatched_miss = stratum_missing_iter[sk][pos]
            if mismatched_miss.group_id == comp.group_id:
                raise RuntimeError("Derangement invariant violated: identical group_id.")
            paired_units.append((comp, mismatched_miss, False, "|".join(sk)))
    else:  # unpaired_balanced
        gids = [it[1][1].group_id for it in selected_flat]
        perm = _group_id_derangement(gids, pair_rng)
        for i, (sk, (_pid, comp, _orig_miss)) in enumerate(selected_flat):
            miss = selected_flat[perm[i]][1][2]
            paired_units.append((comp, miss, comp.group_id == miss.group_id, "|".join(sk)))

    # CRITICAL DECOUPLING: Assign slot flips BEFORE chunking & batch_order_seed permutation!
    # That guarantees batch_order_seed permutes ONLY step order and NEVER flips slots!
    slot_rng = random.Random(slot_seed)
    slotted_units: list[tuple[tuple[TaskExample, TaskExample], int, int, bool, str]] = []
    for comp, miss, is_same, strat_tag in paired_units:
        flip = slot_rng.random() < 0.5
        if flip:
            slotted_units.append(((miss, comp), 1, 0, is_same, strat_tag))
        else:
            slotted_units.append(((comp, miss), 0, 1, is_same, strat_tag))

    raw_batches = [
        slotted_units[s * pairs_per_step : (s + 1) * pairs_per_step] for s in range(num_steps)
    ]

    order_rng = random.Random(batch_order_seed)
    batch_indices = list(range(num_steps))
    order_rng.shuffle(batch_indices)

    plans: list[V3StepPlan] = []
    for step_idx, b_idx in enumerate(batch_indices):
        batch_units = raw_batches[b_idx]
        step_examples: list[TaskExample] = []
        comp_idxs: list[int] = []
        miss_idxs: list[int] = []
        same_flags: list[bool] = []
        strata_tags: list[str] = []

        for pair_exs, c_rel, m_rel, is_same, strat_tag in batch_units:
            base = len(step_examples)
            step_examples.extend(pair_exs)
            comp_idxs.append(base + c_rel)
            miss_idxs.append(base + m_rel)
            same_flags.append(is_same)
            strata_tags.append(strat_tag)

        plans.append(
            V3StepPlan(
                step=step_idx,
                examples=tuple(step_examples),
                is_same_scenario_pair=all(same_flags),
                pair_stratum=",".join(strata_tags),
                complete_indices=tuple(comp_idxs),
                missing_indices=tuple(miss_idxs),
            )
        )
    return plans
