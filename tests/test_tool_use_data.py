from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from verirl.data import (
    IN_DOMAIN_TOOL_SCHEMAS,
    OOD_TOOL_SCHEMAS,
    dump_task_examples,
    export_sft_jsonl,
    generate_tool_use_splits,
)
from verirl.verifiers import (
    PredictionRecord,
    ToolUseHeldoutEvaluator,
    ToolUseVerifier,
    evaluate_predictions,
    load_task_examples,
)


def _extract_tool_and_arg_names(examples: list[object]) -> tuple[set[str], set[str]]:
    tool_names: set[str] = set()
    arg_names: set[str] = set()
    for ex in examples:
        for tool in ex.tools:
            func = tool["function"]
            tool_names.add(func["name"])
            props = func["parameters"]["properties"]
            arg_names.update(props.keys())
    return tool_names, arg_names


def test_tool_use_generator_determinism() -> None:
    run_a = generate_tool_use_splits(seed=42, train_groups=12, val_groups=6, ood_groups=8)
    run_b = generate_tool_use_splits(seed=42, train_groups=12, val_groups=6, ood_groups=8)

    assert set(run_a.keys()) == {"train", "val", "ood_test"}
    for split in ("train", "val", "ood_test"):
        assert [ex.to_dict() for ex in run_a[split]] == [ex.to_dict() for ex in run_b[split]]


def test_ood_schemas_and_arg_names_strictly_disjoint_from_in_domain() -> None:
    in_tools = {s.name for s in IN_DOMAIN_TOOL_SCHEMAS}
    ood_tools = {s.name for s in OOD_TOOL_SCHEMAS}
    assert in_tools.isdisjoint(ood_tools)

    in_args = {a.name for s in IN_DOMAIN_TOOL_SCHEMAS for a in s.args}
    ood_args = {a.name for s in OOD_TOOL_SCHEMAS for a in s.args}
    assert in_args.isdisjoint(ood_args)

    splits = generate_tool_use_splits(seed=7, train_groups=12, val_groups=6, ood_groups=8)
    train_tools, train_args = _extract_tool_and_arg_names(splits["train"])
    val_tools, val_args = _extract_tool_and_arg_names(splits["val"])
    ood_gen_tools, ood_gen_args = _extract_tool_and_arg_names(splits["ood_test"])

    assert (train_tools | val_tools).isdisjoint(ood_gen_tools)
    assert (train_args | val_args).isdisjoint(ood_gen_args)


def test_generated_splits_tri_state_bilingual_counterfactuals_and_100pct_gold_pass() -> None:
    splits = generate_tool_use_splits(seed=99, train_groups=18, val_groups=6, ood_groups=8)
    evaluator = ToolUseHeldoutEvaluator()
    strict_verifier = ToolUseVerifier(recipe="R1", strict_verifier=True)

    for split_name, examples in splits.items():
        actions = {ex.expected_action for ex in examples}
        langs = {ex.metadata["language"] for ex in examples}
        assert actions == {"call", "clarify", "refuse"}, f"{split_name} missing tri-state action"
        assert langs == {"en", "zh"}, f"{split_name} missing bilingual coverage"
        assert any(ex.distractors for ex in examples), f"{split_name} missing distractors"
        assert any(
            ex.counterfactual_pair_id is not None and ex.variant == "perturbed" for ex in examples
        ), f"{split_name} missing counterfactual perturbations"

        preds = [
            PredictionRecord(prompt_id=ex.prompt_id, completion=ex.metadata["gold_completion"])
            for ex in examples
        ]
        for ex in examples:
            gold = ex.metadata["gold_completion"]
            assert evaluator.evaluate(ex, gold).success is True
            assert strict_verifier.score(ex, gold).task_reward == 1.0

        summary, _ = evaluate_predictions(examples, preds, strict_verifier, evaluator)
        assert summary.end_to_end_success_rate == 1.0
        assert summary.group_success_rate == 1.0
        assert summary.counterfactual_flip_rate == 0.0
        assert summary.distractor_copy_rate == 0.0


def test_jsonl_roundtrip_sft_export_and_cli_script(tmp_path: Path) -> None:
    splits = generate_tool_use_splits(seed=13, train_groups=4, val_groups=2, ood_groups=2)
    task_file = dump_task_examples(splits["train"], tmp_path / "train.jsonl")
    reloaded = load_task_examples(task_file)
    assert len(reloaded) == len(splits["train"])
    assert [ex.to_dict() for ex in reloaded] == [ex.to_dict() for ex in splits["train"]]

    sft_file = export_sft_jsonl(splits["train"], tmp_path / "train_sft.jsonl")
    rows = [json.loads(line) for line in sft_file.read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == len(splits["train"])
    assert all(
        "prompt" in r and "completion" in r and "Available tools:" in r["prompt"]
        for r in rows
    )

    cli_out = tmp_path / "cli_out"
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "generate_tool_use_data.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--out-dir",
            str(cli_out),
            "--seed",
            "42",
            "--train-groups",
            "4",
            "--val-groups",
            "2",
            "--ood-groups",
            "2",
            "--export-sft",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[train]" in proc.stdout
    assert "[ood_test]" in proc.stdout
    for name in ("train", "val", "ood_test"):
        assert (cli_out / f"{name}.jsonl").exists()
        assert (cli_out / f"{name}_sft.jsonl").exists()
