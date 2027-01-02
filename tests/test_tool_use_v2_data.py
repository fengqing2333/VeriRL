from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from verirl.data import (
    V2_IN_DOMAIN_TOOL_SCHEMAS,
    V2_OOD_TOOL_SCHEMAS,
    DatasetAuditError,
    audit_tool_use_v2_splits,
    build_position_swap_stress_set,
    export_v2_bundle,
    generate_tool_use_v2_splits,
    render_dataset_audit_markdown,
)
from verirl.verifiers import TaskExample, ToolUseHeldoutEvaluator, load_task_examples


def test_v2_default_splits_counts_balance_zero_leakage_and_determinism() -> None:
    bundle_a = generate_tool_use_v2_splits(seed=42)
    bundle_b = generate_tool_use_v2_splits(seed=42)

    assert set(bundle_a.splits.keys()) == {"train", "dev", "id_test", "ood_test"}
    assert bundle_a.audit.dataset_digest == bundle_b.audit.dataset_digest
    assert bundle_a.audit.passed is True
    assert bundle_a.audit.errors == []

    # 48 / 24 / 24 / 24 groups => 240 / 120 / 120 / 120 examples
    assert bundle_a.audit.group_counts == {
        "train": 48,
        "dev": 24,
        "id_test": 24,
        "ood_test": 24,
    }
    assert bundle_a.audit.split_counts == {
        "train": 240,
        "dev": 120,
        "id_test": 120,
        "ood_test": 120,
    }

    # Zero within-split duplicates and zero cross-split overlaps across all keys
    assert bundle_a.audit.uniqueness["within_split_duplicates"] == {
        "prompt_text_only": 0,
        "order_invariant": 0,
        "formatted_input": 0,
        "truncated_tokens": 0,
    }
    assert bundle_a.audit.cross_split_overlaps == {
        "scenario_signature": 0,
        "prompt_text_only": 0,
        "order_invariant": 0,
        "formatted_input": 0,
        "truncated_tokens": 0,
    }
    assert bundle_a.audit.uniqueness["global_total_examples"] == 600
    assert bundle_a.audit.uniqueness["global_unique_prompt_text_only"] == 600
    assert bundle_a.audit.uniqueness["global_unique_order_invariant"] == 600
    assert bundle_a.audit.uniqueness["global_unique_formatted_inputs"] == 600
    assert bundle_a.audit.uniqueness["global_unique_truncated_tokens"] == 600

    # Exact in-domain 6x2x2=24 cell coverage: train=2 per cell, dev=1, id_test=1
    for split_name, expected_per_cell in (("train", 2), ("dev", 1), ("id_test", 1)):
        dist = bundle_a.audit.distributions[split_name]
        assert dist["by_language"] == {"en": bundle_a.audit.group_counts[split_name] // 2,
                                       "zh": bundle_a.audit.group_counts[split_name] // 2}
        assert dist["by_target_position"] == {"0": bundle_a.audit.group_counts[split_name] // 2,
                                              "1": bundle_a.audit.group_counts[split_name] // 2}
        assert dist["counterfactual_order_preserved"] is True
        cells = dist["by_tool_language_position"]
        assert len(cells) == 24
        assert all(cnt == expected_per_cell for cnt in cells.values())

    # OOD 4x2x2=16 cells across 24 groups: all 16 covered >=1 and exact balanced marginals
    ood_dist = bundle_a.audit.distributions["ood_test"]
    assert ood_dist["by_language"] == {"en": 12, "zh": 12}
    assert ood_dist["by_target_position"] == {"0": 12, "1": 12}
    assert ood_dist["by_tool"] == {s.name: 6 for s in V2_OOD_TOOL_SCHEMAS}
    assert len(ood_dist["by_tool_language_position"]) == 16
    assert all(cnt >= 1 for cnt in ood_dist["by_tool_language_position"].values())
    assert ood_dist["counterfactual_order_preserved"] is True

    # Each split has 48 call / 72 non-call in 24-group splits (96 / 144 in train)
    for split_name in ("dev", "id_test", "ood_test"):
        actions = bundle_a.audit.distributions[split_name]["by_expected_action"]
        assert actions == {"call": 48, "clarify": 48, "refuse": 24}


def test_v2_position_swap_stress_set_is_separate_and_valid() -> None:
    bundle = generate_tool_use_v2_splits(
        seed=7,
        train_groups=24,
        dev_groups=24,
        id_test_groups=24,
        ood_groups=16,
    )
    evaluator = ToolUseHeldoutEvaluator()

    assert set(bundle.position_swap_stress.keys()) == {"dev", "id_test", "ood_test"}
    for split_name in ("dev", "id_test", "ood_test"):
        orig = bundle.splits[split_name]
        swapped = bundle.position_swap_stress[split_name]
        assert len(swapped) == len(orig)
        orig_ids = {ex.prompt_id for ex in orig}
        for ex_o, ex_s in zip(orig, swapped, strict=True):
            assert ex_s.prompt_id not in orig_ids
            assert ex_s.prompt == ex_o.prompt
            assert ex_s.expected_action == ex_o.expected_action
            assert ex_s.tools == list(reversed(ex_o.tools))
            assert ex_s.metadata["is_position_swap_stress"] is True
            assert ex_s.metadata["position_swap_source_prompt_id"] == ex_o.prompt_id
            expected_pos = 1 - ex_o.metadata["target_tool_position"]
            assert ex_s.metadata["target_tool_position"] == expected_pos
            assert evaluator.evaluate(ex_s, ex_s.metadata["gold_completion"]).success is True


def test_v2_audit_catches_duplicates_leakage_and_imbalance() -> None:
    bundle = generate_tool_use_v2_splits(
        seed=11,
        train_groups=24,
        dev_groups=24,
        id_test_groups=24,
        ood_groups=16,
    )

    # 1. Inject cross-split leakage (copy a train example into dev with changed prompt_id)
    leaked_splits = {k: list(v) for k, v in bundle.splits.items()}
    leaked_ex = copy.deepcopy(leaked_splits["train"][0]).to_dict()
    leaked_ex["prompt_id"] = "leaked_copy_0"
    leaked_ex["group_id"] = "dev_leaked_g"
    leaked_splits["dev"].append(TaskExample.from_dict(leaked_ex))
    report_leak = audit_tool_use_v2_splits(leaked_splits, require_balance=False)
    assert report_leak.passed is False
    assert report_leak.cross_split_overlaps["formatted_input"] >= 1
    assert report_leak.cross_split_overlaps["order_invariant"] >= 1

    # 2. Inject position imbalance (flip all dev examples to target pos 0)
    imbal_splits = {k: list(v) for k, v in bundle.splits.items()}
    imbal_splits["dev"] = build_position_swap_stress_set(imbal_splits["dev"])
    # Swap only those currently at pos 1 so all become pos 0
    all_pos0: list[TaskExample] = []
    for ex in bundle.splits["dev"]:
        if ex.metadata["target_tool_position"] == 1:
            d = ex.to_dict()
            d["tools"] = list(reversed(d["tools"]))
            d["metadata"]["target_tool_position"] = 0
            all_pos0.append(TaskExample.from_dict(d))
        else:
            all_pos0.append(ex)
    imbal_splits["dev"] = all_pos0
    report_imbal = audit_tool_use_v2_splits(imbal_splits, require_balance=True)
    assert report_imbal.passed is False
    assert any("position" in err.lower() or "missing balanced cell" in err.lower()
               for err in report_imbal.errors)


def test_v2_resample_exhaustion_raises_audit_error_with_conflicts() -> None:
    tiny_refuse = ("Only one refuse prompt EN.",)
    with pytest.raises(DatasetAuditError) as exc_info:
        generate_tool_use_v2_splits(
            seed=42,
            train_groups=4,
            dev_groups=2,
            id_test_groups=2,
            ood_groups=2,
            refuse_prompts_en=tiny_refuse,
            max_resamples_per_group=5,
            require_balance=False,
        )
    assert exc_info.value.conflicts


def test_v2_export_manifest_audit_md_and_cli_script(tmp_path: Path) -> None:
    bundle = generate_tool_use_v2_splits(
        seed=42,
        train_groups=24,
        dev_groups=24,
        id_test_groups=24,
        ood_groups=16,
    )
    written = export_v2_bundle(bundle, tmp_path / "frozen_v2", export_sft=True)
    for key in ("train", "dev", "id_test", "ood_test", "dev_pos_swap", "id_test_pos_swap",
                "ood_test_pos_swap", "manifest", "audit_json", "audit_md"):
        assert written[key].exists()

    manifest = json.loads(written["manifest"].read_text(encoding="utf-8"))
    assert manifest["audit_passed"] is True
    assert manifest["dataset_digest"] == bundle.audit.dataset_digest
    assert len(manifest["group_provenance"]) == 24 + 24 + 24 + 16

    md_text = render_dataset_audit_markdown(bundle.audit)
    assert "Cross-Split Leakage Check" in md_text
    assert "`PASS`" in md_text

    reloaded_dev = load_task_examples(written["dev"])
    assert len(reloaded_dev) == 120

    # CLI end-to-end check with --protocol v2
    cli_out = tmp_path / "cli_v2"
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "generate_tool_use_data.py"),
            "--protocol",
            "v2",
            "--out-dir",
            str(cli_out),
            "--seed",
            "42",
            "--train-groups",
            "24",
            "--dev-groups",
            "24",
            "--id-test-groups",
            "24",
            "--ood-groups",
            "16",
            "--export-sft",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[audit] passed=True" in proc.stdout
    assert (cli_out / "manifest.json").exists()
    assert (cli_out / "id_test_pos_swap.jsonl").exists()


def test_v2_schemas_remain_strictly_disjoint_between_id_and_ood() -> None:
    id_tools = {s.name for s in V2_IN_DOMAIN_TOOL_SCHEMAS}
    ood_tools = {s.name for s in V2_OOD_TOOL_SCHEMAS}
    assert id_tools.isdisjoint(ood_tools)
    id_args = {a.name for s in V2_IN_DOMAIN_TOOL_SCHEMAS for a in s.args}
    ood_args = {a.name for s in V2_OOD_TOOL_SCHEMAS for a in s.args}
    assert id_args.isdisjoint(ood_args)
