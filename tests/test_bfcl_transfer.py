"""Unit tests for official BFCL v3 external transfer adapter and non-executing scorer."""

from __future__ import annotations

import json
from pathlib import Path

from verirl.data.bfcl_transfer import (
    evaluate_bfcl_transfer_predictions,
    load_frozen_bfcl_transfer_subset,
)


def test_bfcl_adapter_and_scorer_roundtrip(tmp_path: Path) -> None:
    simple = [
        {
            "id": "simple_0",
            "question": [[{"role": "user", "content": "Area of triangle base 10 height 5."}]],
            "function": [
                {
                    "name": "calculate_triangle_area",
                    "description": "Calc area.",
                    "parameters": {
                        "type": "dict",
                        "properties": {
                            "base": {"type": "integer"},
                            "height": {"type": "integer"},
                            "unit": {"type": "string"},
                        },
                        "required": ["base", "height"],
                    },
                }
            ],
        }
    ]
    answers = [
        {
            "id": "simple_0",
            "ground_truth": [
                {"calculate_triangle_area": {"base": [10], "height": [5], "unit": ["units", ""]}}
            ],
        }
    ]
    irr = [
        {
            "id": "irrelevance_0",
            "question": [[{"role": "user", "content": "Book a flight to Mars."}]],
            "function": [
                {
                    "name": "determine_bmi",
                    "description": "Calc BMI.",
                    "parameters": {"type": "dict", "properties": {}, "required": []},
                }
            ],
        },
        {
            "id": "irrelevance_1",
            "question": [[{"role": "user", "content": "Play chess."}]],
            "function": [
                {
                    "name": "determine_bmi",
                    "description": "Calc BMI.",
                    "parameters": {"type": "dict", "properties": {}, "required": []},
                }
            ],
        },
    ]
    (tmp_path / "BFCL_v3_simple.json").write_text(
        "\n".join(json.dumps(x) for x in simple) + "\n", encoding="utf-8"
    )
    (tmp_path / "BFCL_v3_simple_answers.json").write_text(
        "\n".join(json.dumps(x) for x in answers) + "\n", encoding="utf-8"
    )
    (tmp_path / "BFCL_v3_irrelevance.json").write_text(
        "\n".join(json.dumps(x) for x in irr) + "\n", encoding="utf-8"
    )

    examples, manifest = load_frozen_bfcl_transfer_subset(
        tmp_path, num_simple=1, num_irrelevance=2
    )
    assert manifest["num_simple"] == 1
    assert manifest["num_irrelevance"] == 2
    assert len(examples) == 3

    preds = {
        "simple_0": (
            '<tool_call>\n{"name": "calculate_triangle_area", '
            '"arguments": {"base": 10, "height": 5}}\n</tool_call>'
        ),
        "irrelevance_0": "<refuse>\nNo suitable tool is available.\n</refuse>",
        "irrelevance_1": "<clarify>\nCould you provide your weight?\n</clarify>",
    }
    res = evaluate_bfcl_transfer_predictions(examples, preds)
    assert res["simple"]["exact_call_rate"] == 1.0
    assert res["irrelevance"]["explicit_refuse_rate"] == 0.5
    assert res["irrelevance"]["clarify_on_irrelevance_rate"] == 0.5
    assert res["irrelevance"]["false_call_rate"] == 0.0

    # Bare JSON & untagged "I cannot." MUST NOT receive strict tag credit (v1.1 fix)
    bad_fmt_preds = {
        "simple_0": '{"name": "calculate_triangle_area", "arguments": {"base": 10, "height": 5}}',
        "irrelevance_0": "I cannot.",
        "irrelevance_1": "Could you clarify?",
    }
    res_bad = evaluate_bfcl_transfer_predictions(examples, bad_fmt_preds)
    assert res_bad["simple"]["exact_call_rate"] == 0.0
    assert res_bad["simple"]["semantic_exact_call_rate"] == 1.0
    assert res_bad["simple"]["invalid_format_count"] == 1
    assert res_bad["irrelevance"]["explicit_refuse_rate"] == 0.0
    assert res_bad["irrelevance"]["no_call_valid_tag_rate"] == 0.0
    assert res_bad["irrelevance"]["invalid_format_count"] == 2
