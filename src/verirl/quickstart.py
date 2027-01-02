"""Deterministic synthetic quickstart data and offline reports for V5.4.

The quickstart runs from the installed wheel without repository fixtures,
network access or a server.  Every generated row is explicitly synthetic.
"""

from __future__ import annotations

import copy
import html
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from verirl import __version__
from verirl.numerics import atomic_write_text
from verirl.streaming import StreamingConfig, stream_rollouts
from verirl.streaming_html import export_stream_report

EPS = 1e-4
DDOF = 1
AUX_WEIGHT = 0.25
GROUP_SIZE = 4


def _advantages(values: Sequence[float]) -> list[float]:
    mean = math.fsum(values) / len(values)
    variance = math.fsum((value - mean) ** 2 for value in values) / (len(values) - 1)
    denominator = math.sqrt(variance) + EPS
    return [(value - mean) / denominator for value in values]


def _metadata(dataset: str, run_id: str) -> dict[str, Any]:
    return {
        "synthetic": True,
        "demo_dataset": dataset,
        "run_id": run_id,
        "run_config_fingerprint": (
            "synthetic-demo:group-normalization:ddof=1:eps=0.0001:format-weight=0.25"
        ),
        "shard_index": 0,
        "shard_count": 1,
    }


def _group(
    *,
    step: int,
    group_id: str,
    prompt_id: str,
    dataset: str,
    run_id: str,
    tasks: Sequence[float],
    formats: Sequence[float],
    action_types: Sequence[str],
    prompts: Sequence[str],
    completions: Sequence[str],
    error_tags: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    if not all(
        len(values) == GROUP_SIZE for values in (tasks, formats, action_types, prompts, completions)
    ):
        raise ValueError("quickstart groups require exactly four candidates")
    totals = [
        task + AUX_WEIGHT * format_value for task, format_value in zip(tasks, formats, strict=True)
    ]
    advantages = _advantages(totals)
    rows: list[dict[str, Any]] = []
    for candidate in range(GROUP_SIZE):
        rows.append(
            {
                "step": step,
                "prompt_id": prompt_id,
                "group_id": group_id,
                "completion_id": f"c{candidate}",
                "prompt": prompts[candidate],
                "completion": completions[candidate],
                "completion_tokens": len(completions[candidate].split()),
                "task_reward": tasks[candidate],
                "aux_rewards": {"format": formats[candidate]},
                "total_reward": totals[candidate],
                "action_type": action_types[candidate],
                "error_tag": "none" if error_tags is None else error_tags[candidate],
                "eval_success": None,
                "logged_advantage": advantages[candidate],
                "aux_weights": {"format": AUX_WEIGHT},
                "group_size": GROUP_SIZE,
                "source_line": candidate + 1,
                "source_fields": {"bundle": "v5_4_quickstart_synthetic"},
                "truncated": False,
                "metadata": _metadata(dataset, run_id),
            }
        )
    return rows


def build_math_sample() -> list[dict[str, Any]]:
    """Two synthetic arithmetic groups: one all-wrong aux-variance, one mixed."""
    all_wrong = _group(
        step=1,
        group_id="synthetic-math-g1",
        prompt_id="SYN-MATH-1",
        dataset="math",
        run_id="synthetic-quickstart-math",
        tasks=[0.0, 0.0, 0.0, 0.0],
        formats=[0.0, 1.0, 1.0, 0.0],
        action_types=["answer"] * 4,
        prompts=[
            "Synthetic math task. Reply with one integer. Compute 12 + 7.",
            "Synthetic math task. Reply with one integer. Compute 12 + 7.",
            "Synthetic math task. Reply with one integer. Compute 12 + 7.",
            "Synthetic math task. Reply with one integer. Compute 12 + 7.",
        ],
        completions=["18", "19", "12 + 7", "the answer is twenty"],
    )
    mixed = _group(
        step=2,
        group_id="synthetic-math-g2",
        prompt_id="SYN-MATH-2",
        dataset="math",
        run_id="synthetic-quickstart-math",
        tasks=[1.0, 0.0, 1.0, 0.0],
        formats=[1.0, 1.0, 0.0, 0.0],
        action_types=["answer"] * 4,
        prompts=["Synthetic math task. Reply with one integer. Compute 9 * 6."] * 4,
        completions=["54", "54", "56", "nine times six"],
    )
    return all_wrong + mixed


def build_tool_sample() -> list[dict[str, Any]]:
    """Two synthetic tool-call groups with different task-format outcomes."""
    mixed = _group(
        step=1,
        group_id="synthetic-tool-g1",
        prompt_id="SYN-TOOL-1",
        dataset="tool_calls",
        run_id="synthetic-quickstart-tool",
        tasks=[1.0, 1.0, 0.0, 0.0],
        formats=[1.0, 0.0, 1.0, 0.0],
        action_types=["call", "call", "clarify", "refuse"],
        error_tags=["none", "wrong_argument", "none", "none"],
        prompts=[
            "Synthetic tool task: call the local weather tool for Demo City.",
            "Synthetic tool task: call the local weather tool for Demo City.",
            "Synthetic tool task: call the local weather tool for Demo City.",
            "Synthetic tool task: call the local weather tool for Demo City.",
        ],
        completions=[
            '{"tool":"weather","arguments":{"city":"Demo City"}}',
            '{"tool":"weather","arguments":{"city":"Wrong City"}}',
            "Please tell me the city and units first.",
            "I will not call a tool.",
        ],
    )
    all_wrong = _group(
        step=2,
        group_id="synthetic-tool-g2",
        prompt_id="SYN-TOOL-2",
        dataset="tool_calls",
        run_id="synthetic-quickstart-tool",
        tasks=[0.0, 0.0, 0.0, 0.0],
        formats=[0.0, 1.0, 0.0, 1.0],
        action_types=["refuse", "clarify", "refuse", "clarify"],
        error_tags=["none", "none", "none", "none"],
        prompts=["Synthetic tool task: no matching tool is available for this request."] * 4,
        completions=[
            "I cannot help with that.",
            "Which system should I use for this request?",
            "Not possible.",
            "Could you provide the required schema?",
        ],
    )
    return mixed + all_wrong


def build_small_input() -> list[dict[str, Any]]:
    """Equivalent to the all-wrong synthetic math group, used for three variants."""
    return _group(
        step=1,
        group_id="synthetic-small-g1",
        prompt_id="SYN-SMALL-1",
        dataset="small",
        run_id="synthetic-quickstart-small",
        tasks=[0.0, 0.0, 0.0, 0.0],
        formats=[0.0, 1.0, 1.0, 0.0],
        action_types=["answer"] * 4,
        prompts=["Synthetic small task. Reply with one integer. Compute 20 + 8."] * 4,
        completions=["28", "29", "20 + 8", "unknown"],
    )


def build_custom_input() -> list[dict[str, Any]]:
    """Return one group with unfamiliar field names for the generic adapter."""
    canonical = build_small_input()
    custom: list[dict[str, Any]] = []
    for row in canonical:
        custom.append(
            {
                "training_step": row["step"],
                "question_key": row["prompt_id"],
                "rollout_group": row["group_id"],
                "candidate_key": row["completion_id"],
                "question": row["prompt"],
                "answer_text": row["completion"],
                "tokens": row["completion_tokens"],
                "verifier_score": row["task_reward"],
                "style_score": row["aux_rewards"]["format"],
                "combined_reward": row["total_reward"],
                "response_kind": row["action_type"],
                "error_name": row["error_tag"],
                "trainer_advantage": row["logged_advantage"],
                "declared_group_size": row["group_size"],
            }
        )
    return custom


def _polluted(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = copy.deepcopy(rows)
    result[0]["logged_advantage"] = 9.0
    return result


def _without_source_declarations(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = copy.deepcopy(rows)
    for row in result:
        row["metadata"] = {
            "synthetic": True,
            "demo_dataset": row["metadata"].get("demo_dataset", "small"),
        }
        row["group_size"] = None
    return result


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    atomic_write_text(
        path,
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows),
    )


_QUICKSTART_README = """# VeriRL V5.4 synthetic quickstart

Everything in this directory was generated locally from synthetic data. It is
not TRL output, real model behavior, or evidence about a trained model.

Open `math.html`, `tool_calls.html`, or one of the `small_*.html` reports in a
browser. Each HTML file is self-contained and requires no server or network.
Use **Inspect** on a group to see candidates, logged/recomputed advantages,
source filename, and original line numbers.

## Expected reports

| File | Audit | Source integrity | Gate result | Exit when reproduced |
|---|---|---|---|---:|
| `math.html` | consistent | verified | passed | 0 |
| `tool_calls.html` | consistent | verified | passed | 0 |
| `small_clean.html` | consistent | verified | passed | 0 |
| `small_polluted.html` | inconsistent | verified | failed | 10 |
| `small_missing_metadata.html` | consistent | unknown | failed | 12 |

`small_polluted.jsonl` changes one logged advantage to 9.0. Its scalar audit is
`inconsistent` and the numeric gate fails. `small_missing_metadata.jsonl` removes
`run_id`, the configuration fingerprint, shard declarations and `group_size`;
the observed-row arithmetic stays consistent but source completeness is
`unknown` and the strict integrity gate fails. These failed-gate reports were
written before the gate exit code by design.

## Reproduce the exits (PowerShell)

```powershell
verirl stream small_input.clean.jsonl --out small_clean_recheck.html --json small_clean_recheck.json --eps 0.0001 --std-ddof 1 --fail-on inconsistent --strict-integrity
verirl stream small_input.polluted.jsonl --out small_polluted_recheck.html --json small_polluted_recheck.json --eps 0.0001 --std-ddof 1 --fail-on inconsistent
verirl stream small_input.missing_metadata.jsonl --out small_missing_metadata_recheck.html --json small_missing_metadata_recheck.json --eps 0.0001 --std-ddof 1 --strict-integrity
```

The three commands exit 0, 10 and 12 respectively. The default report mode
without gate flags still exits 0 after writing a truthful report, for V5.3
compatibility.

## Bring a different field layout

`custom_input.jsonl` uses non-VerirRL field names. The paired `mapping.yaml`
maps them to the canonical JSONL contract with `verirl convert`:

```powershell
verirl convert custom_input.jsonl --adapter generic --mapping mapping.yaml --out custom_rollouts.jsonl
verirl stream custom_rollouts.jsonl --out custom.html --json custom.json --eps 0.0001 --std-ddof 1 --fail-on inconsistent
```

The generic input carries no source run or shard declarations, so its report
is expected to have a consistent observed-row audit and `unknown` source
integrity. This is a synthetic mapping demo, not real framework verification.
"""


_LANDING = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>VeriRL V5.4 synthetic quickstart</title>
<style>
body{margin:0;background:#f4f7fb;color:#172033;font:16px/1.55 "Segoe UI",Arial,sans-serif}
main{max-width:900px;margin:0 auto;padding:32px 22px}h1{font-size:30px;margin:0 0 8px}
p{color:#40506a}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px;margin:22px 0}
.card{background:white;border:1px solid #dce4ef;border-radius:12px;padding:18px}a{color:#176b63;font-weight:600}
.note{background:#eef5f4;border-left:4px solid #176b63;padding:12px 15px;border-radius:6px}
code{overflow-wrap:anywhere}table{border-collapse:collapse;width:100%;background:white}th,td{padding:9px;border:1px solid #dce4ef;text-align:left}
</style></head><body><main>
<h1>VeriRL V5.4 synthetic quickstart</h1>
<p>Five single-file offline reports, generated entirely from synthetic rows. No server, CDN, telemetry or network request is needed.</p>
<div class="note">This is a demo of diagnostic mechanics, not real training evidence. Open a report, use <b>Inspect</b> on a group, then compare the logged and recomputed scalar advantages and the source lines.</div>
<div class="grid">
<div class="card"><a href="math.html">Math sample report</a><p>Two synthetic groups; one all-wrong group has format-reward variance.</p></div>
<div class="card"><a href="tool_calls.html">Tool-call sample report</a><p>Two synthetic groups with call, clarify and refuse candidates.</p></div>
<div class="card"><a href="small_clean.html">Small input: clean</a><p>Verified declarations, consistent audit, both gates pass.</p></div>
<div class="card"><a href="small_polluted.html">Small input: one polluted advantage</a><p>Numeric gate fails with exit 10 after the report is written.</p></div>
<div class="card"><a href="small_missing_metadata.html">Small input: declarations removed</a><p>Scalar audit is consistent; strict integrity gate fails with exit 12.</p></div>
</div>
<table><thead><tr><th>File</th><th>Audit</th><th>Integrity</th><th>Gate</th></tr></thead>
<tbody>
<tr><td><code>math.html</code></td><td>consistent</td><td>verified</td><td>passed</td></tr>
<tr><td><code>tool_calls.html</code></td><td>consistent</td><td>verified</td><td>passed</td></tr>
<tr><td><code>small_clean.html</code></td><td>consistent</td><td>verified</td><td>passed</td></tr>
<tr><td><code>small_polluted.html</code></td><td>inconsistent</td><td>verified</td><td>failed (10)</td></tr>
<tr><td><code>small_missing_metadata.html</code></td><td>consistent</td><td>unknown</td><td>failed (12)</td></tr>
</tbody></table>
<p><code>custom_input.jsonl</code> plus <code>mapping.yaml</code> demonstrates the generic adapter for a different field layout.</p>
<p>The full commands and expected results are in <a href="QUICKSTART.md">QUICKSTART.md</a> and <code>manifest.json</code>.</p>
</main></body></html>
"""


def write_quickstart(out_dir: str | Path) -> dict[str, Any]:
    """Generate synthetic inputs, five reports, a landing page and a manifest.

    A new or empty directory is required. Existing user files are never
    overwritten by this command.
    """
    target = Path(out_dir)
    if target.exists():
        if not target.is_dir():
            raise ValueError("--out-dir must name a directory.")
        if any(target.iterdir()):
            raise ValueError(
                "--out-dir is not empty. Choose a new directory; quickstart never "
                "overwrites existing files."
            )
    else:
        target.mkdir(parents=True)

    math_rows = build_math_sample()
    tool_rows = build_tool_sample()
    clean_rows = build_small_input()
    variants = {
        "small_input.clean.jsonl": clean_rows,
        "small_input.polluted.jsonl": _polluted(clean_rows),
        "small_input.missing_metadata.jsonl": _without_source_declarations(clean_rows),
        "math.jsonl": math_rows,
        "tool_calls.jsonl": tool_rows,
        "custom_input.jsonl": build_custom_input(),
    }
    for name, rows in variants.items():
        _write_jsonl(target / name, rows)
    atomic_write_text(
        target / "mapping.yaml",
        """field_map:
  step: training_step
  prompt_id: question_key
  group_id: rollout_group
  completion_id: candidate_key
  prompt: question
  completion: answer_text
  completion_tokens: tokens
  task_reward: verifier_score
  total_reward: combined_reward
  logged_advantage: trainer_advantage
  action_type: response_kind
  error_tag: error_name
  group_size: declared_group_size
aux_reward_fields:
  format: style_score
aux_reward_weights:
  format: 0.25
""",
    )

    config = StreamingConfig(
        eps=EPS,
        std_ddof=DDOF,
        tolerance=1e-5,
        config_source="quickstart:v5.4",
    )
    report_plan = [
        ("math", "math.jsonl", "inconsistent", True),
        ("tool_calls", "tool_calls.jsonl", "inconsistent", True),
        ("small_clean", "small_input.clean.jsonl", "inconsistent", True),
        ("small_polluted", "small_input.polluted.jsonl", "inconsistent", False),
        ("small_missing_metadata", "small_input.missing_metadata.jsonl", None, True),
    ]
    reports: list[dict[str, Any]] = []
    for name, input_name, fail_on, strict in report_plan:
        source = target / input_name
        data = stream_rollouts(
            source,
            config=config,
            fail_on=fail_on,
            strict_integrity=strict,
            title=f"VeriRL V5.4 synthetic quickstart: {name}",
        )
        html_path = target / f"{name}.html"
        json_path = target / f"{name}.json"
        export_stream_report(
            data,
            html_path,
            json_path=json_path,
            protected_inputs=[
                ("quickstart input", source),
                ("QUICKSTART.md", target / "QUICKSTART.md"),
                ("manifest.json", target / "manifest.json"),
            ],
        )
        group_id = data["groups"][0]["group_id"]
        reports.append(
            {
                "name": name,
                "input": input_name,
                "html": html_path.name,
                "json": json_path.name,
                "records": data["total_records"],
                "groups": data["total_groups"],
                "audit_verdict": data["audit"]["verdict"],
                "integrity_status": data["integrity"]["status"],
                "gate_status": data["gates"]["status"],
                "gate_exit_code": data["gates"]["exit_code"],
                "example_group_id": group_id,
                "example_source_lines": data["groups"][0]["source_lines"],
            }
        )
    manifest = {
        "schema_version": "verirl.quickstart.v1",
        "version": __version__,
        "synthetic": True,
        "data_origin": "generated in memory by verirl.quickstart; not trainer output",
        "config": config.to_dict(),
        "reports": reports,
        "inputs": sorted(variants),
        "custom_mapping": "mapping.yaml",
        "landing": "index.html",
        "documentation": "QUICKSTART.md",
        "privacy": {
            "default": "prompt/completion text hidden in generated reports",
            "paths": "only sanitized basenames are embedded",
        },
    }
    atomic_write_text(
        target / "manifest.json",
        json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
    )
    atomic_write_text(target / "QUICKSTART.md", _QUICKSTART_README)
    atomic_write_text(target / "index.html", _LANDING)
    return manifest


def quickstart_landing_html(manifest: dict[str, Any]) -> str:
    """Return a tiny safe landing document for API callers that only need links."""
    cards = "".join(
        f'<p><a href="{html.escape(report["html"], quote=True)}">'
        f"{html.escape(report['name'])}</a>: {html.escape(report['audit_verdict'])} / "
        f"{html.escape(report['integrity_status'])}</p>"
        for report in manifest.get("reports", [])
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        "<title>VeriRL quickstart</title></head><body><h1>VeriRL synthetic quickstart</h1>"
        f"{cards}</body></html>\n"
    )
