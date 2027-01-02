from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from verirl.compare import compute_v2_multiseed_paired_analysis
from verirl.data import compute_split_digest, export_v2_bundle, generate_tool_use_v2_splits
from verirl.verifiers import TaskExample, load_predictions


def _write_preds(
    path: Path,
    examples: list[TaskExample],
    *,
    split_digest: str,
    over_clarify: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for ex in examples:
            fp_payload = json.dumps(
                {
                    "prompt_id": ex.prompt_id,
                    "group_id": ex.group_id,
                    "prompt": ex.prompt,
                    "expected_action": ex.expected_action,
                    "tools": ex.tools,
                    "expected_call": ex.expected_call,
                    "missing_args": ex.missing_args,
                    "distractors": ex.distractors,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
            fp = hashlib.sha256(fp_payload.encode("utf-8")).hexdigest()
            comp = (
                "<clarify>Could you clarify all details first?</clarify>"
                if (over_clarify and ex.expected_action == "call")
                else str(ex.metadata["gold_completion"])
            )
            row = {
                "prompt_id": ex.prompt_id,
                "completion": comp,
                "step": 0,
                "completion_id": None,
                "completion_tokens": 12,
                "metadata": {
                    "split_digest": split_digest,
                    "prompt": ex.prompt,
                    "expected_action": ex.expected_action,
                    "prompt_fingerprint": fp,
                },
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_recompute_v2_report_matches_and_detects_missing_or_tampered(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    formal_dir = tmp_path / "formal"
    bundle = generate_tool_use_v2_splits(
        seed=42,
        train_groups=24,
        dev_groups=24,
        id_test_groups=24,
        ood_groups=16,
    )
    export_v2_bundle(bundle, data_dir, export_sft=False)
    manifest = bundle.manifest()

    seeds = [17, 29]
    arms = ["SFT", "A", "B", "C", "D", "E", "F"]

    for sd in seeds:
        for arm in arms:
            folder = "SFT" if arm == "SFT" else f"arm_{arm}"
            run_dir = formal_dir / f"seed{sd}" / folder
            for sn in ("id_test", "ood_test"):
                _write_preds(
                    run_dir / f"predictions_{sn}.jsonl",
                    bundle.splits[sn],
                    split_digest=manifest["split_digests"][sn],
                    over_clarify=(arm == "A"),
                )
                _write_preds(
                    run_dir / f"predictions_{sn}_pos_swap.jsonl",
                    bundle.position_swap_stress[sn],
                    split_digest=manifest["position_swap_stress_digests"][sn],
                    over_clarify=(arm == "A"),
                )

    # 1. Without formal_summary.json, recompute must report matches_gpu_summary=False
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "recompute_v2_report.py"

    proc_missing = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--data-dir",
            str(data_dir),
            "--formal-dir",
            str(formal_dir),
            "--out-json",
            str(tmp_path / "missing_out.json"),
            "--seeds",
            "17",
            "29",
        ],
        capture_output=True,
        text=True,
    )
    assert proc_missing.returncode == 1
    missing_payload = json.loads((tmp_path / "missing_out.json").read_text(encoding="utf-8"))
    assert missing_payload["torch_imported"] is False
    assert missing_payload["matches_gpu_summary"] is False
    assert any("Missing GPU summary" in m for m in missing_payload["mismatches"])

    # 2. Build matching formal_summary.json and verify pure-CPU exit 0 with 0 mismatches
    analyses = {}
    swap_summary = {}
    for sn in ("id_test", "ood_test"):
        arm_preds = {
            arm: {
                sd: load_predictions(
                    formal_dir
                    / f"seed{sd}"
                    / ("SFT" if arm == "SFT" else f"arm_{arm}")
                    / f"predictions_{sn}.jsonl"
                )
                for sd in seeds
            }
            for arm in arms
        }
        analyses[sn] = compute_v2_multiseed_paired_analysis(
            bundle.splits[sn],
            arm_preds,
            seeds=seeds,
            arm_order=arms,
            expected_split_digest=compute_split_digest(bundle.splits[sn]),
            num_bootstrap=5000,
            bootstrap_seed=2026,
            split_name=sn,
        )
        # Re-use exact structure from missing_payload for swap summary
        swap_summary[sn] = missing_payload["position_swap_summary"][sn]

    (formal_dir / "formal_summary.json").write_text(
        json.dumps(
            {"analyses": analyses, "position_swap_summary": swap_summary},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    proc_ok = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--data-dir",
            str(data_dir),
            "--formal-dir",
            str(formal_dir),
            "--out-json",
            str(tmp_path / "ok_out.json"),
            "--seeds",
            "17",
            "29",
        ],
        capture_output=True,
        text=True,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr
    ok_payload = json.loads((tmp_path / "ok_out.json").read_text(encoding="utf-8"))
    assert ok_payload["pure_cpu_verified"] is True
    assert ok_payload["torch_imported"] is False
    assert ok_payload["matches_gpu_summary"] is True
    assert ok_payload["mismatches"] == []

    # 3. Tamper with a position-swap prediction file (drop last line) -> must fail loudly!
    swap_file = formal_dir / "seed17" / "SFT" / "predictions_ood_test_pos_swap.jsonl"
    lines = swap_file.read_text(encoding="utf-8").splitlines()
    swap_file.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")

    proc_tamper = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--data-dir",
            str(data_dir),
            "--formal-dir",
            str(formal_dir),
            "--out-json",
            str(tmp_path / "tamper_out.json"),
            "--seeds",
            "17",
            "29",
        ],
        capture_output=True,
        text=True,
    )
    assert proc_tamper.returncode != 0
    assert "Missing 1 prediction" in proc_tamper.stderr
