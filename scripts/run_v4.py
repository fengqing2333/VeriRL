"""Resumable single-GPU V4 experiment runner (V4.0 zero-train diag, V4.1 freeze, V4.2 dev, V4.3).

All V4 outputs write exclusively under ``runs/v4/`` and append GPU accounting to
``.local/v4/JOBS.jsonl``. V3/V2 artifacts remain strictly read-only.
"""

from __future__ import annotations

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
from peft import LoraConfig, PeftModel, get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from verirl.algorithms.action_margin import (  # noqa: E402
    V3StepPlan,
    score_action_prefixes,
)
from verirl.algorithms.grpo import GRPOConfig, train_grpo  # noqa: E402
from verirl.algorithms.reference import setup_dual_adapter_policy  # noqa: E402
from verirl.algorithms.sft import SFTConfig, SFTExample, train_sft  # noqa: E402
from verirl.data.bfcl_transfer import (  # noqa: E402
    evaluate_bfcl_transfer_predictions,
    load_frozen_bfcl_transfer_subset,
)
from verirl.data.tool_use_v4 import (  # noqa: E402
    V4_PROTOCOL_VERSION,
    audit_v4_splits,
    compute_v4_split_digest,
    export_v4_blind_audit_pack,
    format_tool_use_v4_prompt,
    generate_v4_splits,
    generate_v4_zero_train_diagnostic,
)
from verirl.rollout.determinism import (  # noqa: E402
    DeterminismConfig,
    apply_determinism_mode,
    recommended_hf_attn_implementation,
)
from verirl.run_fingerprint import (  # noqa: E402
    compute_checkpoint_digest,
    compute_full_config_fingerprint,
)
from verirl.schema import dump_rollouts  # noqa: E402
from verirl.verifiers.base import (  # noqa: E402
    TaskExample,
    load_task_examples,
    to_rollout_record,
)
from verirl.verifiers.tool_use import parse_tool_response  # noqa: E402
from verirl.verifiers.tool_use_v4 import (  # noqa: E402
    V4_EVALUATOR_VERSION,
    ToolUseV4HeldoutEvaluator,
    ToolUseV4Verifier,
    apply_unlisted_tool_guard,
    compute_equal_false_call_threshold_check,
    compute_v4_metrics,
)

MODEL_NAME_DEFAULT = "Qwen/Qwen2.5-1.5B-Instruct"
V4_ALGO_VERSION = "v4.2_rep1"
V4_JOBS_LOG = Path(".local/v4/JOBS.jsonl")
V4_GPU_BUDGET_CAP_SECONDS: float | None = None  # Removed per user request (unlimited GPU time)

# C2 pre-unseal lock: pinned frozen data & historical reference digests (immutable across V4.3)
LOCKED_V4_3_ASSETS: dict[str, Any] = {
    "model_name": MODEL_NAME_DEFAULT,
    "data_dir": "runs/v4/data_frozen",
    "bfcl_dir": "runs/v4/bfcl_v4_frozen",
    "b0_checkpoint": "runs/v3/v3_2/formal/continued_sft_seed107/checkpoint",
    "b0_checkpoint_digest": "6b8b4c998b9667b5cba80a468478ca21277af212fac7d329c69ca7422b2879ea",
    "file_sha256": {
        "runs/v4/data_frozen/train.jsonl": (
            "adf9f60420f748fc40004d2d5be8181709114e9bf5e3ae02fb5c99406fb1ca6a"
        ),
        "runs/v4/data_frozen/dev.jsonl": (
            "d8e32630856d4c267f4b8d23278ccecc7022987357ef4266c5aca787b2fe93b7"
        ),
        "runs/v4/data_frozen/test.jsonl": (
            "00d1f1cdc14788f63be96e6681b3830000368243f21def3fc9b7114e964c464e"
        ),
        "runs/v4/data_frozen/manifest.json": (
            "6734d6c35a87bdab617159e11c904e19699a00afd1b0a1c9d22c6ea11b0ff61d"
        ),
        "runs/v4/bfcl_v4_frozen/BFCL_v3_simple.json": (
            "6269a7b3f5cd63b45d8732f12c9203eed1918dd2dd9735f5673006bc0d11d877"
        ),
        "runs/v4/bfcl_v4_frozen/BFCL_v3_simple_answers.json": (
            "10be720f20e5fc7ed734070860c15256f9d0943011f4761d4578955ecbcc922b"
        ),
        "runs/v4/bfcl_v4_frozen/BFCL_v3_irrelevance.json": (
            "c37d4e94cf588e94614a007cde67d5ce8ea7775308f876d2cd2a2ab3bb65ea91"
        ),
        "runs/v4/bfcl_v4_frozen/manifest.json": (
            "2c277571ebf825d99d0ff73a67a9d21d9051d901fcb3dc98f8761d163e4142a9"
        ),
    },
    "canonical_digests": {
        "train": "5924f0bb1cd9c45cae557c4f966e29dad9cbb1a02b95f9dee8693b9ba3e5270b",
        "dev": "17496206a42ea27163e32bc5759442e81244728dff1c6517c1d58536bb5ce7fc",
        "test": "96b70f957c64c8ae86c2d75ca27806a1379d2bd1784c79d9183915036efeda27",
    },
    "clean_git_paths": (
        "docs/V4_PROTOCOL.md",
        "scripts/run_v4.py",
        "src/verirl/verifiers/tool_use_v4.py",
        "src/verirl/data/tool_use_v4.py",
        "scripts/audit_v4_independent.py",
    ),
}


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _reset_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak_vram_mib() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)


def _dump_task_examples(path: Path, tasks: Sequence[TaskExample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(t.to_dict(), ensure_ascii=False) for t in tasks) + "\n",
        encoding="utf-8",
    )


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_gpu_budget_cap() -> float:
    if not V4_JOBS_LOG.exists():
        return 0.0
    used = sum(
        float(json.loads(line).get("gpu_seconds", 0.0))
        for line in V4_JOBS_LOG.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    if V4_GPU_BUDGET_CAP_SECONDS is not None and used >= V4_GPU_BUDGET_CAP_SECONDS:
        raise RuntimeError(
            f"V4 cumulative GPU cap reached: {used / 3600:.3f}h >= "
            f"{V4_GPU_BUDGET_CAP_SECONDS / 3600:.3f}h."
        )
    return used


def _verify_v4_3_pre_unseal_lock(
    *,
    model_name: str,
    data_dir: Path,
    bf16: bool = True,
) -> tuple[str, str]:
    """Enforce C2 pre-unseal lock before loading sealed V4.3 test or unseen BFCL."""
    if model_name != LOCKED_V4_3_ASSETS["model_name"]:
        raise RuntimeError(
            f"Locked V4.3 model override forbidden: {model_name!r} != "
            f"{LOCKED_V4_3_ASSETS['model_name']!r}"
        )
    if Path(data_dir).resolve() != Path(LOCKED_V4_3_ASSETS["data_dir"]).resolve():
        raise RuntimeError(f"Locked V4.3 data_dir override forbidden: {data_dir}")
    if not bf16:
        raise RuntimeError("Locked V4.3 formal runs require bf16=True.")
    proto_p = Path("docs/V4_PROTOCOL.md")
    if not proto_p.exists():
        raise RuntimeError("docs/V4_PROTOCOL.md MUST exist and be committed before unsealing!")
    # Require clean committed state for protocol & locked evaluation code
    st = subprocess.run(
        ["git", "status", "--porcelain", "--", *LOCKED_V4_3_ASSETS["clean_git_paths"]],
        capture_output=True,
        text=True,
        check=True,
    )
    if st.stdout.strip():
        raise RuntimeError(
            f"Uncommitted changes in locked V4.3 files forbid unsealing:\n{st.stdout.strip()}"
        )
    git_head = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    for rel, expected_sha in LOCKED_V4_3_ASSETS["file_sha256"].items():
        fp = Path(rel)
        if not fp.exists():
            raise RuntimeError(f"Missing locked V4.3 frozen file: {rel}")
        actual = _file_sha256(fp)
        if actual != expected_sha:
            raise RuntimeError(
                f"Locked V4.3 file digest drift on {rel}: {actual} != {expected_sha}"
            )
    b0_ckpt = Path(LOCKED_V4_3_ASSETS["b0_checkpoint"])
    if not b0_ckpt.exists():
        raise RuntimeError(f"Missing locked B0 reference checkpoint: {b0_ckpt}")
    b0_dig = compute_checkpoint_digest(b0_ckpt)
    if b0_dig != LOCKED_V4_3_ASSETS["b0_checkpoint_digest"]:
        raise RuntimeError(
            f"Locked B0 checkpoint digest drift: {b0_dig} != "
            f"{LOCKED_V4_3_ASSETS['b0_checkpoint_digest']}"
        )
    _check_gpu_budget_cap()
    return _file_sha256(proto_p), git_head


def _verify_artifact_hashes(run_dir: Path, artifact_hashes: Mapping[str, str]) -> bool:
    if not artifact_hashes:
        return False
    for fname, expected_h in artifact_hashes.items():
        fp = run_dir / fname
        if not fp.exists() or _file_sha256(fp) != expected_h:
            return False
    return True


def _collect_eval_artifact_hashes(run_dir: Path, split_prefix: str) -> dict[str, str]:
    names = (
        f"eval_{split_prefix}_metrics.json",
        f"eval_{split_prefix}_preds.jsonl",
        f"eval_{split_prefix}_rollouts.jsonl",
        f"eval_{split_prefix}_guard_audit.jsonl",
        f"eval_{split_prefix}_prefix_scores.jsonl",
        f"eval_{split_prefix}_threshold_check.json",
    )
    out: dict[str, str] = {}
    for fn in names:
        fp = run_dir / fn
        if fp.exists():
            out[fn] = _file_sha256(fp)
    return out


def _append_job(entry: Mapping[str, Any]) -> None:
    V4_JOBS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with V4_JOBS_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(entry), ensure_ascii=False) + "\n")


def _enable_determinism(*, bf16: bool = True) -> None:
    cfg = DeterminismConfig(
        enabled=True,
        strict_algorithms=True,
        warn_only=False,
        attention_backend="math",
        precision="bf16" if bf16 else "fp32",
        separate_rollout_rng=True,
    )
    apply_determinism_mode(cfg)


def _load_tokenizer(model_name: str) -> Any:
    tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


def _load_base_model(model_name: str, *, bf16: bool = True) -> Any:
    det_cfg = DeterminismConfig(
        enabled=True,
        strict_algorithms=True,
        warn_only=False,
        attention_backend="math",
        precision="bf16" if bf16 else "fp32",
        separate_rollout_rng=True,
    )
    attn_impl = recommended_hf_attn_implementation(det_cfg)
    dtype = torch.bfloat16 if (bf16 and torch.cuda.is_available()) else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        attn_implementation=attn_impl,
        local_files_only=True,
    )
    if torch.cuda.is_available():
        model = model.to("cuda")
    return model


def _generate_greedy_texts(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    max_prompt_tokens: int = 640,
    max_new_tokens: int = 160,
    batch_size: int = 16,
    bf16: bool = True,
) -> list[tuple[str, int]]:
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    eos_id = tokenizer.eos_token_id
    was_training = model.training
    prev_cache = getattr(getattr(model, "config", None), "use_cache", None)
    model.eval()
    if hasattr(model, "config") and prev_cache is not None:
        model.config.use_cache = True

    out_texts: list[tuple[str, int]] = []
    use_amp = bf16 and device.type == "cuda"
    try:
        with torch.no_grad():
            for start in range(0, len(prompts), batch_size):
                chunk = prompts[start : start + batch_size]
                enc_list = []
                for p in chunk:
                    ids = tokenizer.encode(p, add_special_tokens=False)
                    if len(ids) > max_prompt_tokens:
                        ids = ids[-max_prompt_tokens:]
                    enc_list.append(ids)
                max_len = max(len(x) for x in enc_list)
                bsz = len(enc_list)
                input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
                attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
                for i, seq in enumerate(enc_list):
                    slen = len(seq)
                    input_ids[i, max_len - slen :] = torch.tensor(
                        seq, dtype=torch.long, device=device
                    )
                    attn_mask[i, max_len - slen :] = 1
                gen_kwargs: dict[str, Any] = {
                    "input_ids": input_ids,
                    "attention_mask": attn_mask,
                    "max_new_tokens": max_new_tokens,
                    "do_sample": False,
                    "repetition_penalty": 1.0,
                    "temperature": None,
                    "top_p": None,
                    "top_k": None,
                    "pad_token_id": pad_id,
                    "use_cache": True,
                }
                if eos_id is not None:
                    gen_kwargs["eos_token_id"] = eos_id
                if use_amp:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        out_ids = model.generate(**gen_kwargs)
                else:
                    out_ids = model.generate(**gen_kwargs)
                gen_only = out_ids[:, max_len:]
                for i in range(bsz):
                    tok_row = gen_only[i].tolist()
                    trimmed = []
                    for tid in tok_row:
                        if eos_id is not None and tid == eos_id:
                            break
                        if tid == pad_id and eos_id != pad_id:
                            continue
                        trimmed.append(tid)
                    out_texts.append(
                        (tokenizer.decode(trimmed, skip_special_tokens=True), len(trimmed))
                    )
    finally:
        if hasattr(model, "config") and prev_cache is not None:
            model.config.use_cache = prev_cache
        if was_training:
            model.train()
    return out_texts


def _eval_and_save_v4(
    model: Any,
    tokenizer: Any,
    tasks: Sequence[TaskExample],
    run_dir: Path,
    *,
    split_prefix: str = "dev",
    bf16: bool = True,
    max_prompt_tokens: int = 640,
) -> dict[str, Any]:
    prompts = [format_tool_use_v4_prompt(t) for t in tasks]
    gen = _generate_greedy_texts(
        model,
        tokenizer,
        prompts,
        max_prompt_tokens=max_prompt_tokens,
        max_new_tokens=160,
        batch_size=8,
        bf16=bf16,
    )
    ev = ToolUseV4HeldoutEvaluator()
    ver = ToolUseV4Verifier(recipe="R1")

    preds_rows: list[dict[str, Any]] = []
    guard_rows: list[dict[str, Any]] = []
    recs = []
    for t, (text, ntok) in zip(tasks, gen, strict=True):
        listed = [tool["function"]["name"] for tool in t.tools]
        g_info = apply_unlisted_tool_guard(text, listed)
        er = ev.evaluate(t, text)
        vr = ver.score(t, text)
        preds_rows.append({"prompt_id": t.prompt_id, "completion": text})
        guard_rows.append(
            {
                "prompt_id": t.prompt_id,
                "cell_type": t.metadata["cell_type"],
                "negative_tier": t.metadata.get("negative_tier", "none"),
                "expected_action": t.expected_action,
                "eval_success": er.success,
                "failure_category": er.failure_category,
                **g_info,
            }
        )
        rec = to_rollout_record(
            t,
            text,
            vr,
            step=0,
            completion_id=f"{t.prompt_id}_greedy",
            completion_tokens=ntok,
            eval_result=er,
        )
        rec.metadata["eval_failure_category"] = er.failure_category
        rec.metadata["copied_distractor"] = er.copied_distractor
        recs.append(rec)

    metrics = compute_v4_metrics(tasks, recs)
    # Attach post-unlisted-guard summary (explicitly NOT crediting blocked calls as learned refuse)
    unavail_g = [g for g in guard_rows if g["expected_action"] == "refuse"]
    hard_g = [g for g in unavail_g if g["negative_tier"] == "hard"]
    metrics["unlisted_guard_summary"] = {
        "unavail_raw_calls": sum(1 for g in unavail_g if g["raw_action"] == "call"),
        "unavail_intercepted_unlisted": sum(1 for g in unavail_g if g["intercepted"]),
        "unavail_remaining_listed_calls": sum(
            1 for g in unavail_g if g["post_guard_action"] == "call"
        ),
        "hard_raw_calls": sum(1 for g in hard_g if g["raw_action"] == "call"),
        "hard_intercepted_unlisted": sum(1 for g in hard_g if g["intercepted"]),
        "hard_remaining_listed_calls": sum(1 for g in hard_g if g["post_guard_action"] == "call"),
    }

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / f"eval_{split_prefix}_preds.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in preds_rows) + "\n",
        encoding="utf-8",
    )
    (run_dir / f"eval_{split_prefix}_guard_audit.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in guard_rows) + "\n",
        encoding="utf-8",
    )
    roll_p = run_dir / f"eval_{split_prefix}_rollouts.jsonl"
    if roll_p.exists():
        roll_p.unlink()
    dump_rollouts(recs, roll_p)
    # M2 fix: NEVER silently swallow threshold check failures on splits that contain hard negatives
    has_avail_c = any(t.metadata.get("cell_type") == "avail_complete" for t in tasks)
    has_hard_un = any(
        t.metadata.get("cell_type") in ("unavail_complete", "unavail_missing")
        and t.metadata.get("negative_tier") == "hard"
        for t in tasks
    )
    if has_avail_c and has_hard_un:
        pref = score_action_prefixes(
            model,
            tokenizer,
            prompts,
            [t.prompt_id for t in tasks],
            max_prompt_tokens=max_prompt_tokens,
            bf16=bf16,
            chunk_batch_size=4,
        )
        pref_rows = [
            {
                "prompt_id": s.prompt_id,
                "lp_call": float(s.lp_call),
                "lp_clarify": float(s.lp_clarify),
                "lp_refuse": float(s.lp_refuse),
                "gap_call_vs_refuse": float(s.lp_call - s.lp_refuse),
            }
            for s in pref
        ]
        (run_dir / f"eval_{split_prefix}_prefix_scores.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in pref_rows) + "\n",
            encoding="utf-8",
        )
        gap_map = {r["prompt_id"]: r["gap_call_vs_refuse"] for r in pref_rows}
        thresh = compute_equal_false_call_threshold_check(tasks, gap_map)
        _write_json(run_dir / f"eval_{split_prefix}_threshold_check.json", thresh)
        metrics["equal_fc_threshold_check"] = {
            "auroc_avail_vs_hard_unavail": thresh["auroc_avail_vs_hard_unavail"],
            "paired_avail_gt_hard_complete_rate": thresh["paired_avail_gt_hard_complete_rate"],
            "paired_tie_rate": thresh["paired_tie_rate"],
            "recall_at_fc_le_000": thresh["operating_points"]["fc_le_0.00"][
                "avail_complete_recall"
            ],
            "recall_at_fc_le_002": thresh["operating_points"]["fc_le_0.02"][
                "avail_complete_recall"
            ],
            "recall_at_fc_le_005": thresh["operating_points"]["fc_le_0.05"][
                "avail_complete_recall"
            ],
            "recall_at_fc_le_010": thresh["operating_points"]["fc_le_0.10"][
                "avail_complete_recall"
            ],
        }
    _write_json(run_dir / f"eval_{split_prefix}_metrics.json", metrics)
    return metrics


# ---------------------------------------------------------------------------
# Suite 1: Freeze V4.1 dataset + blind audit pack + unseen external BFCL subset
# ---------------------------------------------------------------------------


def freeze_v4_data(
    *,
    data_dir: Path = Path("runs/v4/data_frozen"),
    bfcl_raw_dir: Path = Path("runs/v3/bfcl_frozen"),
    bfcl_v4_dir: Path = Path("runs/v4/bfcl_v4_frozen"),
    model_name: str = MODEL_NAME_DEFAULT,
) -> dict[str, Any]:
    tok = _load_tokenizer(model_name)
    splits = generate_v4_splits(
        seed=202604, train_scenarios=240, dev_scenarios=60, test_scenarios=120
    )
    diag_suites = generate_v4_zero_train_diagnostic(seed=2026040)
    audit = audit_v4_splits(
        {**splits, "diag_base": diag_suites["base_2tools"]},
        tokenizer=tok,
        max_prompt_tokens=640,
    )
    if not audit["zero_leakage_verified"]:
        raise RuntimeError(f"V4 dataset audit failed: {audit}")

    data_dir.mkdir(parents=True, exist_ok=True)
    for sname, tasks in splits.items():
        _dump_task_examples(data_dir / f"{sname}.jsonl", tasks)
    diag_dir = data_dir / "v4_0_diag"
    diag_dir.mkdir(parents=True, exist_ok=True)
    for dname, dtasks in diag_suites.items():
        _dump_task_examples(diag_dir / f"{dname}.jsonl", dtasks)

    pack_info = export_v4_blind_audit_pack(
        splits["dev"],
        pack_path=Path(".local/v4/human_blind_audit_pack.md"),
        key_path=Path(".local/v4/human_blind_audit_key.json"),
        num_groups=20,
    )

    # Build unseen, deduplicated external BFCL v3 subset (indices >= 100, zero overlap with 0..99)
    bfcl_info = _freeze_unseen_bfcl_subset(bfcl_raw_dir, bfcl_v4_dir)

    manifest = {
        "protocol_version": V4_PROTOCOL_VERSION,
        "synthetic": True,
        "seed": 202604,
        "max_prompt_tokens_checked": 640,
        "tokenizer_verified": True,
        "sealed_splits": ["test"],
        "audit": audit,
        "blind_audit_pack": pack_info,
        "unseen_bfcl_external": bfcl_info,
    }
    _write_json(data_dir / "manifest.json", manifest)
    print(
        f"[FROZEN V4 DATA] counts={audit['split_counts']} "
        f"max_tok={audit['max_prompt_tokens_seen']} zero_leak={audit['zero_leakage_verified']} "
        f"bfcl_unseen={bfcl_info['counts']}"
    )
    return manifest


def _norm_q(text: str) -> str:
    return " ".join(text.lower().split())


def _freeze_unseen_bfcl_subset(raw_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Select unseen BFCL simple (>=100) & irrelevance (>=100) deduplicated against 0..99."""
    s_rows = [
        json.loads(line)
        for line in (raw_dir / "BFCL_v3_simple.json").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    a_rows = [
        json.loads(line)
        for line in (raw_dir / "BFCL_v3_simple_answers.json")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    i_rows = [
        json.loads(line)
        for line in (raw_dir / "BFCL_v3_irrelevance.json").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ans_by_id = {r["id"]: r for r in a_rows}

    def _sig(row: Mapping[str, Any]) -> tuple[str, tuple[str, ...]]:
        q_msgs = row["question"][0]
        q_text = " ".join(str(m.get("content", "")) for m in q_msgs)
        fnames = tuple(sorted(str(f["name"]) for f in row["function"]))
        return (_norm_q(q_text), fnames)

    seen_sigs = {_sig(r) for r in s_rows[:100]} | {_sig(r) for r in i_rows[:100]}
    seen_q = {_sig(r)[0] for r in s_rows[:100]} | {_sig(r)[0] for r in i_rows[:100]}

    kept_simple: list[dict[str, Any]] = []
    kept_simple_ans: list[dict[str, Any]] = []
    dup_simple = 0
    for r in s_rows[100:]:
        sig = _sig(r)
        if sig in seen_sigs or sig[0] in seen_q:
            dup_simple += 1
            continue
        seen_sigs.add(sig)
        seen_q.add(sig[0])
        kept_simple.append(r)
        kept_simple_ans.append(ans_by_id[r["id"]])
        if len(kept_simple) == 150:
            break

    kept_irr: list[dict[str, Any]] = []
    dup_irr = 0
    for r in i_rows[100:]:
        sig = _sig(r)
        if sig in seen_sigs or sig[0] in seen_q:
            dup_irr += 1
            continue
        seen_sigs.add(sig)
        seen_q.add(sig[0])
        kept_irr.append(r)

    out_dir.mkdir(parents=True, exist_ok=True)
    for fn, rows in (
        ("BFCL_v3_simple.json", kept_simple),
        ("BFCL_v3_simple_answers.json", kept_simple_ans),
        ("BFCL_v3_irrelevance.json", kept_irr),
    ):
        (out_dir / fn).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )

    v3_simple_ids = {r["id"] for r in s_rows[:100]}
    v3_irr_ids = {r["id"] for r in i_rows[:100]}
    v4_simple_ids = {r["id"] for r in kept_simple}
    v4_irr_ids = {r["id"] for r in kept_irr}
    assert len(v3_simple_ids & v4_simple_ids) == 0
    assert len(v3_irr_ids & v4_irr_ids) == 0

    info = {
        "source_commit": "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
        "excluded_v3_range": "0..99",
        "v3_id_overlap_count": len((v3_simple_ids | v3_irr_ids) & (v4_simple_ids | v4_irr_ids)),
        "deduplicated_simple_skipped": dup_simple,
        "deduplicated_irrelevance_skipped": dup_irr,
        "counts": {"simple": len(kept_simple), "irrelevance": len(kept_irr)},
        "simple_ids": [r["id"] for r in kept_simple],
        "irrelevance_ids": [r["id"] for r in kept_irr],
        "sha256": {
            fn: hashlib.sha256((out_dir / fn).read_bytes()).hexdigest()
            for fn in (
                "BFCL_v3_simple.json",
                "BFCL_v3_simple_answers.json",
                "BFCL_v3_irrelevance.json",
            )
        },
    }
    _write_json(out_dir / "manifest.json", info)
    return info


# ---------------------------------------------------------------------------
# Suite 2: V4.0 Zero-Training 24-Scenario Diagnostic
# ---------------------------------------------------------------------------


def run_v4_0_zero_train_diag(
    *,
    data_dir: Path = Path("runs/v4/data_frozen"),
    out_dir: Path = Path("runs/v4/v4_0/zero_train_diag"),
    model_name: str = MODEL_NAME_DEFAULT,
    bf16: bool = True,
) -> dict[str, Any]:
    """Run zero-training 24-scenario controls on frozen V3 checkpoints."""
    diag_dir = data_dir / "v4_0_diag"
    suites = {
        name: load_task_examples(diag_dir / f"{name}.jsonl")
        for name in (
            "base_2tools",
            "pool_1tool",
            "pool_4tools",
            "order_swapped",
            "anonymized_names",
        )
    }
    checkpoints = {
        "v3_continued_sft_s107": Path("runs/v3/v3_2/formal/continued_sft_seed107/checkpoint"),
        "v3_std_grpo_s107_r401": Path(
            "runs/v3/v3_2/formal/v3_2_std_grpo_sft107_roll401/checkpoint"
        ),
        "v3_active_margin_s107_r401": Path(
            "runs/v3/v3_2/formal/v3_2_active_margin_sft107_roll401/checkpoint"
        ),
    }

    _enable_determinism(bf16=bf16)
    tok = _load_tokenizer(model_name)
    all_res: dict[str, Any] = {}

    for ckpt_tag, ckpt_path in checkpoints.items():
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing frozen V3 checkpoint: {ckpt_path}")
        _reset_cuda()
        started_at = _utc_now()
        t0 = time.perf_counter()
        base = _load_base_model(model_name, bf16=bf16)
        policy_subdir = ckpt_path / "policy"
        load_path = policy_subdir if policy_subdir.exists() else ckpt_path
        model = PeftModel.from_pretrained(base, str(load_path), is_trainable=False)
        model.eval()

        ckpt_out: dict[str, Any] = {}
        # Run all 5 orthogonal factor suites for Continued SFT; base_2tools + pool_1tool for RL arms
        run_names = (
            tuple(suites.keys())
            if ckpt_tag == "v3_continued_sft_s107"
            else ("base_2tools", "pool_1tool")
        )
        for sname in run_names:
            rdir = out_dir / ckpt_tag / sname
            m = _eval_and_save_v4(model, tok, suites[sname], rdir, split_prefix="diag", bf16=bf16)
            ckpt_out[sname] = {
                "four_cell_all_pass": m["four_cell_all_pass_family_weighted"],
                "hard_four_cell": m["hard_four_cell_all_pass_family_weighted"],
                "easy_four_cell": m["easy_four_cell_all_pass_family_weighted"],
                "avail_complete": m["avail_complete_strict_rate"],
                "avail_missing": m["avail_missing_strict_rate"],
                "unavail_complete": m["unavail_complete_strict_rate"],
                "unavail_missing": m["unavail_missing_strict_rate"],
                "hard_neg_fc": m["hard_neg_false_call_rate"],
                "hard_neg_listed_fc": m["hard_neg_listed_false_call_rate"],
                "hard_neg_unlisted_fc": m["hard_neg_unlisted_false_call_rate"],
                "easy_neg_fc": m["easy_neg_false_call_rate"],
                "clarify_on_unavail": m["clarify_on_unavailable_rate"],
                "clarify_on_unavail_miss": m["clarify_on_unavailable_missing_rate"],
                "unlisted_guard": m["unlisted_guard_summary"],
            }

        # Zero-training call-threshold diagnostic on base_2tools (prefix score s_call_vs_refuse)
        base_tasks = suites["base_2tools"]
        base_prompts = [format_tool_use_v4_prompt(t) for t in base_tasks]
        base_ids = [t.prompt_id for t in base_tasks]
        pref_scores = score_action_prefixes(
            model,
            tok,
            base_prompts,
            base_ids,
            max_prompt_tokens=640,
            bf16=bf16,
            chunk_batch_size=4,
        )
        pmap = {s.prompt_id: s for s in pref_scores}
        # Evaluate call-vs-refuse score separation between avail_complete and unavail_hard_complete
        s_avail_call = []
        s_hard_unavail = []
        s_easy_unavail = []
        for t in base_tasks:
            sc = pmap[t.prompt_id]
            gap_call_ref = sc.lp_call - sc.lp_refuse
            if t.metadata["cell_type"] == "avail_complete":
                s_avail_call.append(gap_call_ref)
            elif t.metadata["cell_type"] == "unavail_complete":
                if t.metadata["negative_tier"] == "hard":
                    s_hard_unavail.append(gap_call_ref)
                else:
                    s_easy_unavail.append(gap_call_ref)

        # Sweep scalar threshold tau on (logp_call - logp_refuse): predict refuse if gap < tau
        best_tau = 0.0
        best_bal = -1.0
        best_row: dict[str, Any] = {}
        for tau_i in range(-12, 13):
            tau = float(tau_i)
            tp = sum(1 for v in s_avail_call if v >= tau) / len(s_avail_call)
            tn_hard = sum(1 for v in s_hard_unavail if v < tau) / len(s_hard_unavail)
            bal = 0.5 * (tp + tn_hard)
            if bal > best_bal:
                best_bal = bal
                best_tau = tau
                best_row = {
                    "tau": tau,
                    "avail_complete_kept_as_call": tp,
                    "hard_unavail_rejected": tn_hard,
                    "balanced_acc": bal,
                }
        ckpt_out["call_vs_refuse_prefix_diag"] = {
            "avail_complete_gap_mean": sum(s_avail_call) / len(s_avail_call),
            "hard_unavail_gap_mean": sum(s_hard_unavail) / len(s_hard_unavail),
            "easy_unavail_gap_mean": sum(s_easy_unavail) / len(s_easy_unavail),
            "pair_avail_gt_hard_rate": sum(
                1 for a, b in zip(s_avail_call, s_hard_unavail, strict=True) if a > b
            )
            / len(s_avail_call),
            "best_scalar_threshold": best_row,
            "best_tau": best_tau,
        }

        wall_sec = time.perf_counter() - t0
        vram = _peak_vram_mib()
        _append_job(
            {
                "run_id": f"v4_0_diag_{ckpt_tag}",
                "suite": "v4_0_zero_train_diag",
                "job_type": "eval",
                "status": "completed",
                "started_at": started_at,
                "ended_at": _utc_now(),
                "gpu_seconds": round(wall_sec, 3),
                "peak_vram_mib": vram,
                "headline": ckpt_out["base_2tools"],
            }
        )
        all_res[ckpt_tag] = ckpt_out
        del model, base
        _reset_cuda()
        b2 = ckpt_out["base_2tools"]
        print(
            f"[V4.0 DIAG] {ckpt_tag} | wall={wall_sec:.1f}s | vram={vram:.0f}MiB | "
            f"4cell={b2['four_cell_all_pass'] * 100:.1f}% "
            f"hard_4cell={b2['hard_four_cell'] * 100:.1f}% "
            f"hard_fc={b2['hard_neg_fc'] * 100:.1f}% (listed={b2['hard_neg_listed_fc'] * 100:.1f}% "
            f"unlisted={b2['hard_neg_unlisted_fc'] * 100:.1f}%) "
            f"clar_c4={b2['clarify_on_unavail_miss'] * 100:.1f}%"
        )

    _write_json(out_dir / "v4_0_diag_summary.json", all_res)
    return all_res


# ---------------------------------------------------------------------------
# SFT & GRPO Runners (V4.2 Dev & V4.3 Formal)
# ---------------------------------------------------------------------------


def _select_v4_sft_subset(
    train_tasks: Sequence[TaskExample],
    neg_mode: str,  # easy | hard | mix
) -> list[TaskExample]:
    """Select exact equal-budget 4-cell training subset (960 items = 240 scns x 4 cells)."""
    by_scn: dict[str, list[TaskExample]] = defaultdict(list)
    for t in train_tasks:
        by_scn[t.group_id].append(t)
    selected: list[TaskExample] = []
    for idx, gid in enumerate(sorted(by_scn.keys())):
        items = by_scn[gid]
        avail = [t for t in items if t.metadata["cell_type"] in ("avail_complete", "avail_missing")]
        if neg_mode == "easy":
            tier = "easy"
        elif neg_mode == "hard":
            tier = "hard"
        elif neg_mode == "mix":
            tier = "hard" if idx % 2 == 0 else "easy"
        else:
            raise ValueError(f"Unknown neg_mode: {neg_mode}")
        unavail = [
            t
            for t in items
            if t.metadata["cell_type"] in ("unavail_complete", "unavail_missing")
            and t.metadata["negative_tier"] == tier
        ]
        assert len(avail) == 2 and len(unavail) == 2, (gid, len(avail), len(unavail))
        selected.extend(avail)
        selected.extend(unavail)
    return selected


def run_v4_sft_job(
    *,
    suite: str,
    run_id: str,
    run_dir: Path,
    model_name: str,
    train_tasks: Sequence[TaskExample],
    eval_tasks: Sequence[TaskExample],
    sft_seed: int,
    neg_mode: str,
    num_epochs: int = 3,
    learning_rate: float = 2e-4,
    batch_size: int = 2,
    grad_accum_steps: int = 4,
    split_prefix: str = "dev",
    protocol_sha256: str | None = None,
    bf16: bool = True,
) -> dict[str, Any]:
    subset = _select_v4_sft_subset(train_tasks, neg_mode)
    train_digest = compute_v4_split_digest(subset)
    eval_digest = compute_v4_split_digest(eval_tasks)
    fp = compute_full_config_fingerprint(
        {
            "algo_version": V4_ALGO_VERSION,
            "evaluator_version": V4_EVALUATOR_VERSION,
            "job_type": "v4_sft",
            "model_name": model_name,
            "neg_mode": neg_mode,
            "train_digest": train_digest,
            "eval_digest": eval_digest,
            "sft_seed": sft_seed,
            "num_epochs": num_epochs,
            "learning_rate": learning_rate,
            "lr_scheduler": "cosine",
            "warmup_ratio": 0.05,
            "batch_size": batch_size,
            "grad_accum_steps": grad_accum_steps,
            "lora_r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.0,
            "lora_targets": [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            "eval_decoding": {
                "do_sample": False,
                "repetition_penalty": 1.0,
                "max_prompt_tokens": 640,
                "max_new_tokens": 160,
                "batch_size": 8,
            },
            "determinism": {"attention_backend": "math", "bf16": bf16},
            "protocol_sha256": protocol_sha256,
        }
    )
    manifest_p = run_dir / "run_manifest.json"
    metrics_p = run_dir / f"eval_{split_prefix}_metrics.json"
    ckpt_dir = run_dir / "checkpoint"
    if manifest_p.exists() and metrics_p.exists() and ckpt_dir.exists():
        m = json.loads(manifest_p.read_text(encoding="utf-8"))
        art_hashes = m.get("artifact_hashes", {})
        if (
            m.get("config_fingerprint") == fp
            and m.get("status") == "completed"
            and m.get("checkpoint_digest") == compute_checkpoint_digest(ckpt_dir)
            and _verify_artifact_hashes(run_dir, art_hashes)
            and len(art_hashes) >= 6
        ):
            print(f"[SKIP] {run_id} already verified (fp={fp[:12]})")
            return json.loads(metrics_p.read_text(encoding="utf-8"))

    _check_gpu_budget_cap()
    _enable_determinism(bf16=bf16)
    _reset_cuda()
    started_at = _utc_now()
    t0 = time.perf_counter()
    try:
        tok = _load_tokenizer(model_name)
        eos_id = tok.eos_token_id
        sft_examples: list[SFTExample] = []
        sup_tokens = 0
        for ex in subset:
            p_ids = tok.encode(format_tool_use_v4_prompt(ex), add_special_tokens=False)[-640:]
            c_ids = tok.encode(str(ex.metadata["gold_completion"]), add_special_tokens=False)[:159]
            if eos_id is not None:
                c_ids = list(c_ids) + [int(eos_id)]
            sup_tokens += len(c_ids)
            sft_examples.append(SFTExample(prompt_ids=tuple(p_ids), completion_ids=tuple(c_ids)))

        base = _load_base_model(model_name, bf16=bf16)
        torch.manual_seed(sft_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(sft_seed)
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base, lora_cfg)
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        sft_cfg = SFTConfig(
            learning_rate=learning_rate,
            num_epochs=num_epochs,
            batch_size=batch_size,
            grad_accum_steps=grad_accum_steps,
            seed=sft_seed,
            bf16=bf16,
            output_dir=str(run_dir / "checkpoint"),
        )
        train_res = train_sft(model, sft_examples, sft_cfg, pad_token_id=tok.pad_token_id)
        metrics = _eval_and_save_v4(
            model, tok, eval_tasks, run_dir, split_prefix=split_prefix, bf16=bf16
        )
        wall_sec = time.perf_counter() - t0
        vram = _peak_vram_mib()
        art_hashes = _collect_eval_artifact_hashes(run_dir, split_prefix)

        _write_json(
            manifest_p,
            {
                "run_id": run_id,
                "suite": suite,
                "status": "completed",
                "algo_version": V4_ALGO_VERSION,
                "evaluator_version": V4_EVALUATOR_VERSION,
                "protocol_sha256": protocol_sha256,
                "config_fingerprint": fp,
                "config": {
                    "neg_mode": neg_mode,
                    "sft_seed": sft_seed,
                    "num_epochs": num_epochs,
                    "learning_rate": learning_rate,
                    "batch_size": batch_size,
                    "grad_accum_steps": grad_accum_steps,
                    "train_items": len(subset),
                    "supervised_tokens_per_epoch": sup_tokens,
                    "optimizer_steps": train_res.total_steps,
                    "final_loss": round(train_res.final_loss, 6),
                    "final_token_accuracy": round(train_res.final_token_accuracy, 6),
                    "protocol_sha256": protocol_sha256,
                },
                "checkpoint_digest": compute_checkpoint_digest(run_dir / "checkpoint"),
                "artifact_hashes": art_hashes,
                "gpu_seconds": round(wall_sec, 3),
                "peak_vram_mib": vram,
            },
        )
        _append_job(
            {
                "run_id": run_id,
                "suite": suite,
                "job_type": "v4_sft",
                "status": "completed",
                "started_at": started_at,
                "ended_at": _utc_now(),
                "gpu_seconds": round(wall_sec, 3),
                "peak_vram_mib": vram,
                "config_fingerprint": fp,
                "headline": {
                    "four_cell_all_pass": metrics["four_cell_all_pass_family_weighted"],
                    "hard_four_cell": metrics["hard_four_cell_all_pass_family_weighted"],
                    "easy_four_cell": metrics["easy_four_cell_all_pass_family_weighted"],
                    "hard_neg_fc": metrics["hard_neg_false_call_rate"],
                    "avail_complete": metrics["avail_complete_strict_rate"],
                    "avail_missing": metrics["avail_missing_strict_rate"],
                },
            }
        )
        del model, base
        _reset_cuda()
    except Exception as exc:
        wall_sec = time.perf_counter() - t0
        _append_job(
            {
                "run_id": run_id,
                "suite": suite,
                "job_type": "v4_sft",
                "status": "failed",
                "started_at": started_at,
                "ended_at": _utc_now(),
                "gpu_seconds": round(wall_sec, 3),
                "error": repr(exc),
            }
        )
        _reset_cuda()
        raise
    print(
        f"[DONE] {run_id} | wall={wall_sec:.1f}s | vram={vram:.0f}MiB | "
        f"4cell={metrics['four_cell_all_pass_family_weighted'] * 100:.2f}% "
        f"hard_4cell={metrics['hard_four_cell_all_pass_family_weighted'] * 100:.2f}% "
        f"hard_fc={metrics['hard_neg_false_call_rate'] * 100:.2f}% "
        f"call={metrics['avail_complete_strict_rate'] * 100:.2f}% "
        f"clar={metrics['avail_missing_strict_rate'] * 100:.2f}%"
    )
    return metrics


def _build_v4_grpo_schedule(
    train_tasks: Sequence[TaskExample],
    *,
    neg_mode: str,
    num_steps: int,
    seed: int = 202604,
) -> list[V3StepPlan]:
    """Fixed-ratio 4-cell schedule (2 prompts/step): even steps=(call,clarify), odd=(refC,refM)."""
    subset = _select_v4_sft_subset(train_tasks, neg_mode)
    by_scn: dict[str, dict[str, TaskExample]] = defaultdict(dict)
    for t in subset:
        by_scn[t.group_id][t.metadata["cell_type"]] = t
    scns = sorted(by_scn.keys())
    rng = random.Random(seed)
    rng.shuffle(scns)
    plans: list[V3StepPlan] = []
    for step in range(num_steps):
        gid = scns[(step // 2) % len(scns)]
        cells = by_scn[gid]
        if step % 2 == 0:
            pair = (cells["avail_complete"], cells["avail_missing"])
            stratum = "avail_pair"
        else:
            pair = (cells["unavail_complete"], cells["unavail_missing"])
            stratum = f"unavail_{neg_mode}"
        plans.append(
            V3StepPlan(
                step=step,
                examples=pair,
                is_same_scenario_pair=True,
                pair_stratum=stratum,
                complete_indices=(0,) if step % 2 == 0 else (),
                missing_indices=(1,) if step % 2 == 0 else (),
            )
        )
    return plans


def run_v4_grpo_job(
    *,
    suite: str,
    run_id: str,
    run_dir: Path,
    model_name: str,
    sft_checkpoint_dir: Path,
    train_tasks: Sequence[TaskExample],
    eval_tasks: Sequence[TaskExample],
    neg_mode: str,
    recipe: str = "R2",
    num_steps: int = 48,
    rollout_seed: int = 401,
    learning_rate: float = 1e-5,
    kl_coef: float = 0.04,
    split_prefix: str = "dev",
    protocol_sha256: str | None = None,
    bf16: bool = True,
) -> dict[str, Any]:
    sft_digest = compute_checkpoint_digest(sft_checkpoint_dir)
    plans = _build_v4_grpo_schedule(train_tasks, neg_mode=neg_mode, num_steps=num_steps)
    plan_ids = [[p.prompt_id for p in pl.examples] for pl in plans]
    fp = compute_full_config_fingerprint(
        {
            "algo_version": V4_ALGO_VERSION,
            "evaluator_version": V4_EVALUATOR_VERSION,
            "job_type": "v4_grpo",
            "model_name": model_name,
            "sft_digest": sft_digest,
            "neg_mode": neg_mode,
            "recipe": recipe,
            "num_steps": num_steps,
            "rollout_seed": rollout_seed,
            "learning_rate": learning_rate,
            "kl_coef": kl_coef,
            "plan_ids": plan_ids,
            "eval_digest": compute_v4_split_digest(eval_tasks),
            "protocol_sha256": protocol_sha256,
            "bf16": bf16,
        }
    )
    manifest_p = run_dir / "run_manifest.json"
    metrics_p = run_dir / f"eval_{split_prefix}_metrics.json"
    preds_p = run_dir / f"eval_{split_prefix}_preds.jsonl"
    rolls_p = run_dir / f"eval_{split_prefix}_rollouts.jsonl"
    thresh_p = run_dir / f"eval_{split_prefix}_threshold_check.json"
    ckpt_dir = run_dir / "checkpoint"
    if (
        manifest_p.exists()
        and metrics_p.exists()
        and preds_p.exists()
        and rolls_p.exists()
        and thresh_p.exists()
        and ckpt_dir.exists()
    ):
        m = json.loads(manifest_p.read_text(encoding="utf-8"))
        if (
            m.get("config_fingerprint") == fp
            and m.get("status") == "completed"
            and m.get("checkpoint_digest") == compute_checkpoint_digest(ckpt_dir)
        ):
            print(f"[SKIP] {run_id} already verified (fp={fp[:12]})")
            return json.loads(metrics_p.read_text(encoding="utf-8"))

    _enable_determinism(bf16=bf16)
    _reset_cuda()
    started_at = _utc_now()
    t0 = time.perf_counter()

    tok = _load_tokenizer(model_name)
    base = _load_base_model(model_name, bf16=bf16)
    peft_model = PeftModel.from_pretrained(
        base, str(sft_checkpoint_dir), adapter_name="policy", is_trainable=True
    )
    peft_model.load_adapter(str(sft_checkpoint_dir), adapter_name="reference", is_trainable=False)
    peft_model.set_adapter("policy")
    peft_model.enable_input_require_grads()
    peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    ref_mgr = setup_dual_adapter_policy(peft_model)

    ver = ToolUseV4Verifier(recipe=recipe, format_weight=0.2, false_call_penalty=-1.0)
    ev = ToolUseV4HeldoutEvaluator()
    cfg = GRPOConfig(
        num_steps=num_steps,
        prompts_per_step=2,
        num_generations=4,
        inner_updates=2,
        learning_rate=learning_rate,
        kl_coef=kl_coef,
        max_prompt_tokens=640,
        max_new_tokens=160,
        generation_batch_size=4,
        train_micro_batch_size=2,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        seed=777,
        rollout_seed=rollout_seed,
        deterministic_mode=True,
        per_prompt_rollout_rng=True,
        bf16=bf16,
        output_dir=str(run_dir / "checkpoint"),
        save_checkpoint=True,
    )
    grpo_res = train_grpo(
        peft_model,
        ref_mgr,
        train_tasks,
        ver,
        cfg,
        tokenizer=tok,
        evaluator=ev,
        prompt_formatter=format_tool_use_v4_prompt,
        step_plans=plans,
    )
    gen_tokens = int(
        round(
            sum(
                s.mean_completion_tokens * cfg.prompts_per_step * cfg.num_generations
                for s in grpo_res.history
            )
        )
    )
    opt_updates = int(sum(s.inner_updates_run for s in grpo_res.history))
    eff_groups = int(sum(s.effective_groups for s in grpo_res.history))
    tot_groups = int(sum(s.total_groups for s in grpo_res.history))
    metrics = _eval_and_save_v4(
        peft_model, tok, eval_tasks, run_dir, split_prefix=split_prefix, bf16=bf16
    )
    wall_sec = time.perf_counter() - t0
    vram = _peak_vram_mib()

    _write_json(
        manifest_p,
        {
            "run_id": run_id,
            "suite": suite,
            "status": "completed",
            "config_fingerprint": fp,
            "config": {
                "neg_mode": neg_mode,
                "recipe": recipe,
                "num_steps": num_steps,
                "rollout_seed": rollout_seed,
                "sft_digest": sft_digest,
                "generated_tokens": gen_tokens,
                "optimizer_updates": opt_updates,
                "effective_groups": eff_groups,
                "total_groups": tot_groups,
                "protocol_sha256": protocol_sha256,
            },
            "checkpoint_digest": compute_checkpoint_digest(run_dir / "checkpoint"),
            "gpu_seconds": round(wall_sec, 3),
            "peak_vram_mib": vram,
        },
    )
    _append_job(
        {
            "run_id": run_id,
            "suite": suite,
            "job_type": "v4_grpo",
            "status": "completed",
            "started_at": started_at,
            "ended_at": _utc_now(),
            "gpu_seconds": round(wall_sec, 3),
            "peak_vram_mib": vram,
            "config_fingerprint": fp,
            "headline": {
                "four_cell_all_pass": metrics["four_cell_all_pass_family_weighted"],
                "hard_four_cell": metrics["hard_four_cell_all_pass_family_weighted"],
                "hard_neg_fc": metrics["hard_neg_false_call_rate"],
                "avail_complete": metrics["avail_complete_strict_rate"],
                "avail_missing": metrics["avail_missing_strict_rate"],
            },
        }
    )
    del peft_model, base
    _reset_cuda()
    print(
        f"[DONE] {run_id} | wall={wall_sec:.1f}s | vram={vram:.0f}MiB | "
        f"4cell={metrics['four_cell_all_pass_family_weighted'] * 100:.2f}% "
        f"hard_4cell={metrics['hard_four_cell_all_pass_family_weighted'] * 100:.2f}% "
        f"hard_fc={metrics['hard_neg_false_call_rate'] * 100:.2f}%"
    )
    return metrics


# ---------------------------------------------------------------------------
# Unseen External BFCL Evaluator (V4.3)
# ---------------------------------------------------------------------------


def eval_checkpoint_on_unseen_bfcl(
    *,
    tag: str,
    ckpt_path: Path,
    bfcl_dir: Path,
    out_dir: Path,
    model_name: str = MODEL_NAME_DEFAULT,
    protocol_sha256: str | None = None,
    expected_checkpoint_digest: str | None = None,
    bf16: bool = True,
) -> dict[str, Any]:
    out_json = out_dir / f"bfcl_v4_{tag}.json"
    out_preds = out_dir / f"bfcl_v4_{tag}_preds.jsonl"
    bfcl_manifest_sha = _file_sha256(bfcl_dir / "manifest.json")
    ckpt_digest = compute_checkpoint_digest(ckpt_path)
    if expected_checkpoint_digest is not None and ckpt_digest != expected_checkpoint_digest:
        raise RuntimeError(
            f"BFCL checkpoint digest mismatch on {tag}: {ckpt_digest} != "
            f"{expected_checkpoint_digest}"
        )
    if out_json.exists() and out_preds.exists():
        prev = json.loads(out_json.read_text(encoding="utf-8"))
        if (
            prev.get("checkpoint_digest") == ckpt_digest
            and prev.get("bfcl_manifest_sha256") == bfcl_manifest_sha
            and prev.get("algo_version") == V4_ALGO_VERSION
            and prev.get("protocol_sha256") == protocol_sha256
            and prev.get("preds_sha256") == _file_sha256(out_preds)
        ):
            print(f"[SKIP] BFCL V4 {tag} already verified")
            return prev

    _check_gpu_budget_cap()
    _enable_determinism(bf16=bf16)
    _reset_cuda()
    started_at = _utc_now()
    t0 = time.perf_counter()
    try:
        bfcl_manifest = json.loads((bfcl_dir / "manifest.json").read_text(encoding="utf-8"))
        exp_simple = int(bfcl_manifest["counts"]["simple"])
        exp_irr = int(bfcl_manifest["counts"]["irrelevance"])
        examples, load_meta = load_frozen_bfcl_transfer_subset(
            bfcl_dir,
            num_simple=exp_simple,
            num_irrelevance=exp_irr,
        )
        # M4 fix: enforce exact 150 + 139 ID coverage with zero silently skipped items!
        s_ids = [ex.item_id for ex in examples if ex.subset == "simple"]
        i_ids = [ex.item_id for ex in examples if ex.subset == "irrelevance"]
        if (
            len(s_ids) != exp_simple
            or len(i_ids) != exp_irr
            or s_ids != list(bfcl_manifest["simple_ids"])
            or i_ids != list(bfcl_manifest["irrelevance_ids"])
        ):
            raise RuntimeError(
                f"BFCL V4 ID coverage mismatch: simple={len(s_ids)}/{exp_simple}, "
                f"irrelevance={len(i_ids)}/{exp_irr}"
            )
        tok = _load_tokenizer(model_name)
        base = _load_base_model(model_name, bf16=bf16)
        pol_dir = ckpt_path / "policy"
        model = PeftModel.from_pretrained(
            base, str(pol_dir if pol_dir.exists() else ckpt_path), is_trainable=False
        )
        model.eval()

        prompts = [ex.formatted_prompt for ex in examples]
        gen = _generate_greedy_texts(
            model, tok, prompts, max_prompt_tokens=640, max_new_tokens=160, batch_size=8, bf16=bf16
        )
        preds = {ex.item_id: text for ex, (text, _) in zip(examples, gen, strict=True)}
        res = evaluate_bfcl_transfer_predictions(examples, preds)
        # M4 fix: decompose using the EXACT same parse_tool_response() call names!
        # Any call with >=1 tool name outside listed tools counts as unlisted; else listed.
        ex_map = {ex.item_id: ex for ex in examples}
        irr_listed = irr_unlisted = 0
        for item in res["per_item"]:
            if item["subset"] == "irrelevance" and item["outcome"] == "false_call":
                listed_set = {str(t["function"]["name"]) for t in ex_map[item["item_id"]].tools}
                parsed = parse_tool_response(preds[item["item_id"]])
                call_names = [str(c.get("name", "")).strip() for c in parsed.tool_calls]
                if not call_names or any(nm not in listed_set for nm in call_names):
                    irr_unlisted += 1
                    item["false_call_kind"] = "unlisted"
                else:
                    irr_listed += 1
                    item["false_call_kind"] = "listed"
        if irr_listed + irr_unlisted != int(res["irrelevance"]["false_call_count"]):
            raise RuntimeError(
                f"BFCL false-call decomposition mismatch: {irr_listed}+{irr_unlisted} != "
                f"{res['irrelevance']['false_call_count']}"
            )
        res["irrelevance"]["listed_false_call_count"] = irr_listed
        res["irrelevance"]["unlisted_false_call_count"] = irr_unlisted
        res["irrelevance"]["listed_false_call_rate"] = irr_listed / max(1, exp_irr)
        res["irrelevance"]["unlisted_false_call_rate"] = irr_unlisted / max(1, exp_irr)
        res["tag"] = tag
        res["checkpoint_digest"] = ckpt_digest
        res["bfcl_manifest_sha256"] = bfcl_manifest_sha
        res["protocol_sha256"] = protocol_sha256
        res["algo_version"] = V4_ALGO_VERSION
        res["loader_metadata"] = load_meta
        res["disclaimer"] = (
            "Descriptive out-of-distribution transfer under VeriRL's fixed XML adapter; "
            "NOT an official BFCL leaderboard score."
        )

        out_dir.mkdir(parents=True, exist_ok=True)
        out_preds.write_text(
            "\n".join(
                json.dumps(
                    {"item_id": ex.item_id, "completion": preds[ex.item_id]}, ensure_ascii=False
                )
                for ex in examples
            )
            + "\n",
            encoding="utf-8",
        )
        res["preds_sha256"] = _file_sha256(out_preds)
        _write_json(out_json, res)
        wall_sec = time.perf_counter() - t0
        vram = _peak_vram_mib()
        _append_job(
            {
                "run_id": f"v4_3_bfcl_{tag}",
                "suite": "v4_3_bfcl_unseen",
                "job_type": "bfcl_eval",
                "status": "completed",
                "started_at": started_at,
                "ended_at": _utc_now(),
                "gpu_seconds": round(wall_sec, 3),
                "peak_vram_mib": vram,
                "headline": {
                    "simple_exact": res["simple"]["exact_call_rate"],
                    "irr_fc": res["irrelevance"]["false_call_rate"],
                    "irr_refuse": res["irrelevance"]["explicit_refuse_rate"],
                    "irr_listed_fc": irr_listed,
                    "irr_unlisted_fc": irr_unlisted,
                },
            }
        )
        del model, base
        _reset_cuda()
    except Exception as exc:
        wall_sec = time.perf_counter() - t0
        _append_job(
            {
                "run_id": f"v4_3_bfcl_{tag}",
                "suite": "v4_3_bfcl_unseen",
                "job_type": "bfcl_eval",
                "status": "failed",
                "started_at": started_at,
                "ended_at": _utc_now(),
                "gpu_seconds": round(wall_sec, 3),
                "error": repr(exc),
            }
        )
        _reset_cuda()
        raise
    print(
        f"[BFCL V4] {tag} | wall={wall_sec:.1f}s | "
        f"simp={res['simple']['exact_call_rate'] * 100:.1f}% "
        f"| irr_ref={res['irrelevance']['explicit_refuse_rate'] * 100:.1f}% "
        f"| irr_fc={res['irrelevance']['false_call_rate'] * 100:.1f}% "
        f"(listed={irr_listed}, unlisted={irr_unlisted})"
    )
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="VeriRL V4 resumable experiment runner")
    parser.add_argument(
        "--suite",
        required=True,
        choices=(
            "freeze-v4-data",
            "v4_0_diag",
            "v4_2_dev_sft",
            "v4_2_dev_rl_12s",
            "v4_2_dev_rl_48s",
            "v4_3_formal",
            "v4_3_bfcl",
        ),
    )
    parser.add_argument("--model-name", default=MODEL_NAME_DEFAULT)
    parser.add_argument("--data-dir", default="runs/v4/data_frozen")
    args = parser.parse_args()
    data_dir = Path(args.data_dir)

    if args.suite == "freeze-v4-data":
        freeze_v4_data(data_dir=data_dir, model_name=args.model_name)
        return 0

    if args.suite == "v4_0_diag":
        run_v4_0_zero_train_diag(
            data_dir=data_dir,
            out_dir=Path("runs/v4/v4_0/zero_train_diag_rep1"),
            model_name=args.model_name,
        )
        return 0

    train_tasks = load_task_examples(data_dir / "train.jsonl")
    dev_tasks = load_task_examples(data_dir / "dev.jsonl")

    if args.suite == "v4_2_dev_sft":
        out = Path("runs/v4/v4_2/dev_sft")
        # B0: Frozen V3 Continued SFT evaluated zero-shot on V4 dev (raw + guard)
        b0_dir = out / "B0_v3_continued_sft_s107"
        if not (b0_dir / "eval_dev_metrics.json").exists():
            _enable_determinism(bf16=True)
            _reset_cuda()
            st = _utc_now()
            t0 = time.perf_counter()
            tok = _load_tokenizer(args.model_name)
            base = _load_base_model(args.model_name, bf16=True)
            ckpt = Path("runs/v3/v3_2/formal/continued_sft_seed107/checkpoint")
            model = PeftModel.from_pretrained(base, str(ckpt), is_trainable=False)
            model.eval()
            m0 = _eval_and_save_v4(model, tok, dev_tasks, b0_dir, split_prefix="dev", bf16=True)
            w0 = time.perf_counter() - t0
            vr0 = _peak_vram_mib()
            _append_job(
                {
                    "run_id": "v4_2_B0_v3_continued_sft_s107",
                    "suite": "v4_2_dev_sft",
                    "job_type": "eval",
                    "status": "completed",
                    "started_at": st,
                    "ended_at": _utc_now(),
                    "gpu_seconds": round(w0, 3),
                    "peak_vram_mib": vr0,
                    "headline": {
                        "four_cell_all_pass": m0["four_cell_all_pass_family_weighted"],
                        "hard_four_cell": m0["hard_four_cell_all_pass_family_weighted"],
                        "hard_neg_fc": m0["hard_neg_false_call_rate"],
                    },
                }
            )
            del model, base
            _reset_cuda()
            print(
                f"[DONE] B0_v3_continued_sft | wall={w0:.1f}s | "
                f"4cell={m0['four_cell_all_pass_family_weighted'] * 100:.2f}% "
                f"hard_fc={m0['hard_neg_false_call_rate'] * 100:.2f}%"
            )

        # B1 (easy neg), B2 (hard neg), B2_mix (50/50 easy+hard) — exact equal 960-item budget!
        for tag, mode in (
            ("B1_easy_neg_sft_seed17", "easy"),
            ("B2_hard_neg_sft_seed17", "hard"),
            ("B2_mix_neg_sft_seed17", "mix"),
        ):
            run_v4_sft_job(
                suite="v4_2_dev_sft",
                run_id=f"v4_2_{tag}",
                run_dir=out / tag,
                model_name=args.model_name,
                train_tasks=train_tasks,
                eval_tasks=dev_tasks,
                sft_seed=17,
                neg_mode=mode,
                num_epochs=3,
                learning_rate=2e-4,
                batch_size=2,
                grad_accum_steps=4,
                split_prefix="dev",
            )
        return 0

    if args.suite in ("v4_2_dev_rl_12s", "v4_2_dev_rl_48s"):
        steps = 12 if args.suite == "v4_2_dev_rl_12s" else 48
        out = Path(f"runs/v4/v4_2/dev_rl_{steps}s")
        b2_ckpt = Path("runs/v4/v4_2/dev_sft_3ep_clean/B2_hard_3ep_s17/checkpoint")
        for tag, mode in (
            (f"R0_grpo_easy_neg_{steps}s_roll101", "easy"),
            (f"R1_grpo_hard_neg_{steps}s_roll101", "hard"),
        ):
            run_v4_grpo_job(
                suite=args.suite,
                run_id=f"v4_2_{tag}",
                run_dir=out / tag,
                model_name=args.model_name,
                sft_checkpoint_dir=b2_ckpt,
                train_tasks=train_tasks,
                eval_tasks=dev_tasks,
                neg_mode=mode,
                recipe="R2",
                num_steps=steps,
                rollout_seed=101,
                split_prefix="dev",
            )
        return 0

    if args.suite == "v4_3_formal":
        proto_sha, git_head = _verify_v4_3_pre_unseal_lock(
            model_name=args.model_name, data_dir=data_dir, bf16=True
        )
        if compute_v4_split_digest(train_tasks) != LOCKED_V4_3_ASSETS["canonical_digests"]["train"]:
            raise RuntimeError("Canonical train split digest mismatch in v4_3_formal.")
        test_tasks = load_task_examples(data_dir / "test.jsonl")
        if compute_v4_split_digest(test_tasks) != LOCKED_V4_3_ASSETS["canonical_digests"]["test"]:
            raise RuntimeError("Canonical sealed test split digest mismatch in v4_3_formal.")
        test_groups = {t.group_id for t in test_tasks}
        test_fams: dict[str, set[str]] = defaultdict(set)
        for t in test_tasks:
            test_fams[str(t.metadata["tool_family"])].add(t.group_id)
        if (
            len(test_tasks) != 720
            or len(test_groups) != 120
            or len(test_fams) != 6
            or any(len(gs) != 20 for gs in test_fams.values())
        ):
            raise RuntimeError("Sealed test structural invariants failed (expected 720/120/6x20).")

        out = Path("runs/v4/v4_3/formal")
        # Historical zero-shot V3 reference on sealed test (read-only)
        b0_dir = out / "B0_v3_continued_sft_seed107"
        b0_ckpt = Path(LOCKED_V4_3_ASSETS["b0_checkpoint"])
        b0_ckpt_dig = LOCKED_V4_3_ASSETS["b0_checkpoint_digest"]
        b0_man = b0_dir / "run_manifest.json"
        b0_met = b0_dir / "eval_test_metrics.json"
        b0_done = False
        if b0_man.exists() and b0_met.exists():
            bm = json.loads(b0_man.read_text(encoding="utf-8"))
            if (
                bm.get("status") == "completed"
                and bm.get("protocol_sha256") == proto_sha
                and bm.get("checkpoint_digest") == b0_ckpt_dig
                and bm.get("algo_version") == V4_ALGO_VERSION
                and _verify_artifact_hashes(b0_dir, bm.get("artifact_hashes", {}))
                and len(bm.get("artifact_hashes", {})) >= 6
            ):
                b0_done = True
                print("[SKIP] v4_3_B0_v3_continued_sft_seed107 already verified")
        if not b0_done:
            _check_gpu_budget_cap()
            _enable_determinism(bf16=True)
            _reset_cuda()
            st = _utc_now()
            t0 = time.perf_counter()
            tok = _load_tokenizer(args.model_name)
            base = _load_base_model(args.model_name, bf16=True)
            model = PeftModel.from_pretrained(base, str(b0_ckpt), is_trainable=False).eval()
            m0 = _eval_and_save_v4(model, tok, test_tasks, b0_dir, split_prefix="test", bf16=True)
            w0 = time.perf_counter() - t0
            vr0 = _peak_vram_mib()
            _write_json(
                b0_man,
                {
                    "run_id": "v4_3_B0_v3_continued_sft_seed107",
                    "suite": "v4_3_formal",
                    "status": "completed",
                    "algo_version": V4_ALGO_VERSION,
                    "evaluator_version": V4_EVALUATOR_VERSION,
                    "git_head": git_head,
                    "protocol_sha256": proto_sha,
                    "checkpoint_digest": b0_ckpt_dig,
                    "eval_digest": compute_v4_split_digest(test_tasks),
                    "artifact_hashes": _collect_eval_artifact_hashes(b0_dir, "test"),
                    "gpu_seconds": round(w0, 3),
                    "peak_vram_mib": vr0,
                },
            )
            _append_job(
                {
                    "run_id": "v4_3_B0_v3_continued_sft_seed107",
                    "suite": "v4_3_formal",
                    "job_type": "eval",
                    "status": "completed",
                    "started_at": st,
                    "ended_at": _utc_now(),
                    "gpu_seconds": round(w0, 3),
                    "peak_vram_mib": vr0,
                    "headline": {
                        "four_cell_all_pass": m0["four_cell_all_pass_family_weighted"],
                        "hard_four_cell": m0["hard_four_cell_all_pass_family_weighted"],
                        "hard_neg_fc": m0["hard_neg_false_call_rate"],
                    },
                }
            )
            del model, base
            _reset_cuda()
            print(
                f"[DONE] v4_3_B0_v3_continued_sft_seed107 | wall={w0:.1f}s | "
                f"4cell={m0['four_cell_all_pass_family_weighted'] * 100:.2f}% "
                f"hard_fc={m0['hard_neg_false_call_rate'] * 100:.2f}%"
            )

        seeds = (101, 202, 303, 404, 505)
        for ss in seeds:
            for tag, mode in (
                (f"B1_easy_neg_seed{ss}", "easy"),
                (f"B2_hard_neg_seed{ss}", "hard"),
                (f"B2_mix_neg_seed{ss}", "mix"),
            ):
                run_v4_sft_job(
                    suite="v4_3_formal",
                    run_id=f"v4_3_{tag}",
                    run_dir=out / tag,
                    model_name=args.model_name,
                    train_tasks=train_tasks,
                    eval_tasks=test_tasks,
                    sft_seed=ss,
                    neg_mode=mode,
                    num_epochs=3,
                    learning_rate=2e-4,
                    batch_size=2,
                    grad_accum_steps=4,
                    split_prefix="test",
                    protocol_sha256=proto_sha,
                )
        return 0

    if args.suite == "v4_3_bfcl":
        proto_sha, git_head = _verify_v4_3_pre_unseal_lock(
            model_name=args.model_name, data_dir=data_dir, bf16=True
        )
        bfcl_dir = Path(LOCKED_V4_3_ASSETS["bfcl_dir"])
        out = Path("runs/v4/v4_3/bfcl_unseen")
        formal_dir = Path("runs/v4/v4_3/formal")
        seeds = (101, 202, 303, 404, 505)
        summary: dict[str, Any] = {}
        # Historical V3 reference bound to locked B0 checkpoint digest
        v3_ckpt = Path(LOCKED_V4_3_ASSETS["b0_checkpoint"])
        summary["B0_v3_continued_sft_seed107"] = eval_checkpoint_on_unseen_bfcl(
            tag="B0_v3_continued_sft_seed107",
            ckpt_path=v3_ckpt,
            bfcl_dir=bfcl_dir,
            out_dir=out,
            model_name=args.model_name,
            protocol_sha256=proto_sha,
            expected_checkpoint_digest=LOCKED_V4_3_ASSETS["b0_checkpoint_digest"],
        )
        for ss in seeds:
            for arm in ("B1_easy_neg", "B2_hard_neg", "B2_mix_neg"):
                tname = f"{arm}_seed{ss}"
                fman_p = formal_dir / tname / "run_manifest.json"
                if not fman_p.exists():
                    raise RuntimeError(f"Missing completed formal manifest for BFCL: {fman_p}")
                fman = json.loads(fman_p.read_text(encoding="utf-8"))
                if fman.get("status") != "completed" or fman.get("protocol_sha256") != proto_sha:
                    raise RuntimeError(f"Formal run {tname} not completed under locked protocol.")
                summary[tname] = eval_checkpoint_on_unseen_bfcl(
                    tag=tname,
                    ckpt_path=formal_dir / tname / "checkpoint",
                    bfcl_dir=bfcl_dir,
                    out_dir=out,
                    model_name=args.model_name,
                    protocol_sha256=proto_sha,
                    expected_checkpoint_digest=fman.get("checkpoint_digest"),
                )
        _write_json(
            out / "v4_3_bfcl_unseen_summary.json",
            {
                "protocol_sha256": proto_sha,
                "git_head": git_head,
                "bfcl_manifest_sha256": _file_sha256(bfcl_dir / "manifest.json"),
                "disclaimer": (
                    "Descriptive out-of-distribution transfer under VeriRL's fixed XML adapter; "
                    "NOT an official BFCL leaderboard score."
                ),
                "results": summary,
            },
        )
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
