"""Render and write the self-contained offline VeriRL HTML workbench."""

from __future__ import annotations

import base64
import hashlib
import html
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from verirl.numerics import atomic_write_text, validate_finite_tree
from verirl.path_safety import PathEntries, ensure_safe_output_paths
from verirl.visualization.assets import CSS, JS
from verirl.visualization.sanitize import sanitize_label

_BODY = r"""
<header class="topbar">
  <div class="brand">
    <div class="brand-mark" aria-hidden="true"></div>
    <div><div class="brand-title" id="report-title">VeriRL Workbench</div><div class="brand-sub">RLVR log diagnostics</div></div>
  </div>
  <div class="top-controls">
    <label for="experiment-select" class="small muted">Experiment</label>
    <select id="experiment-select" aria-label="Select experiment"></select>
    <button class="btn" id="shortcuts-button" type="button">Shortcuts <kbd>?</kbd></button>
  </div>
  <div class="top-spacer"></div>
  <div class="top-badges">
    <span class="badge brand" id="version-badge"></span>
    <span class="badge good" id="offline-badge"></span>
    <span class="badge info" id="privacy-badge"></span>
    <span class="badge neutral" id="generated-at"></span>
  </div>
</header>
<div class="shell">
  <aside class="sidebar">
    <div class="nav-label">Investigation</div>
    <nav class="nav-group" aria-label="Workbench sections">
      <button class="nav-btn" data-section="overview" type="button"><span class="nav-num">01</span>Health overview</button>
      <button class="nav-btn" data-section="rewards" type="button"><span class="nav-num">02</span>Reward components</button>
      <button class="nav-btn" data-section="advantages" type="button"><span class="nav-num">03</span>GRPO advantages</button>
      <button class="nav-btn" data-section="groups" type="button"><span class="nav-num">04</span>Groups &amp; cases</button>
      <button class="nav-btn" data-section="behavior" type="button"><span class="nav-num">05</span>Behavior degradation</button>
      <button class="nav-btn" data-section="integrity" type="button"><span class="nav-num">06</span>Integrity &amp; audit</button>
      <button class="nav-btn" data-section="compare" type="button"><span class="nav-num">07</span>Experiment compare</button>
      <button class="nav-btn" data-section="policy" type="button"><span class="nav-num">08</span>V4 policy comparison</button>
    </nav>
    <div class="sidebar-foot">All data is embedded. No server, CDN, telemetry, or runtime network request is used.</div>
  </aside>
  <main class="main">
    <section class="section" id="section-overview" aria-labelledby="overview-heading">
      <div class="section-head"><div><div class="eyebrow">01 · Triage</div><h2 id="overview-heading">Training health overview</h2><p class="lede">A fail-closed summary of observable numeric evidence, provenance completeness, and reward-shaping signals. This is not a training-quality or model-intent verdict.</p></div></div>
      <div id="health-hero" class="panel hero"></div>
      <div class="panel mt"><h3>Why this status</h3><ul id="health-reasons" class="reason-list mt"></ul></div>
      <div id="overview-cards" class="grid grid-4 mt"></div>
      <div class="grid grid-2 mt">
        <div class="panel"><div class="panel-title-row"><div><h3>Named anomaly cases</h3><p>Explicit labels supplied at export. Selecting a case opens its exact group and candidate rows.</p></div></div><div id="case-shortcuts" class="control-row"></div></div>
        <div class="panel"><div class="panel-title-row"><div><h3>Review notices</h3><p>Evidence limitations that affect what can be claimed.</p></div></div><div id="overview-warnings" class="stack"></div></div>
      </div>
      <div class="notice mt">Scope: scalar logged vs recomputed advantages only. They are not gradients, token-level losses, clipping statistics, optimizer updates, or proof of reward hacking.</div>
    </section>

    <section class="section" id="section-rewards" aria-labelledby="rewards-heading" hidden>
      <div class="section-head"><div><div class="eyebrow">02 · Reward telemetry</div><h2 id="rewards-heading">Reward components and trends</h2><p class="lede">Observed step means from the recorded components. Missing values are left absent, never zero-filled.</p></div></div>
      <div class="panel"><div class="kv-table"><div class="kv-row"><div class="kv-key">Scalar formula</div><div class="kv-value mono" id="reward-formula"></div></div><div class="kv-row"><div class="kv-key">Configuration</div><div class="kv-value" id="reward-source"></div></div></div></div>
      <div class="panel mt"><div class="panel-title-row"><div><h3>Step trend</h3><p>Select a component. The table below is an equivalent, paginated view.</p></div><div class="control-row"><label for="reward-component">Component</label><select id="reward-component"></select></div></div><div id="reward-chart" class="chart"></div><div id="reward-cards" class="grid grid-4 mt"></div></div>
      <details class="mt"><summary>Equivalent reward table · every step for the selected component</summary><div class="detail-content"><div class="table-wrap"><table><thead><tr><th class="num">Step</th><th class="num">Mean</th><th class="num">Observed rows</th><th class="num">Total rows</th></tr></thead><tbody id="reward-table-body"></tbody></table></div><div id="reward-pager" class="pager"></div></div></details>
    </section>

    <section class="section" id="section-advantages" aria-labelledby="advantages-heading" hidden>
      <div class="section-head"><div><div class="eyebrow">03 · Scalar arithmetic</div><h2 id="advantages-heading">GRPO advantage distribution</h2><p class="lede">The same normalization implementation used by the audit, with explicit epsilon, ddof, denominator, and configuration source.</p></div></div>
      <div class="panel"><div class="kv-table"><div class="kv-row"><div class="kv-key">Formula</div><div class="kv-value mono" id="adv-formula"></div></div><div class="kv-row"><div class="kv-key">Configuration</div><div class="kv-value" id="adv-source"></div></div></div></div>
      <div id="adv-cards" class="grid grid-4 mt"></div>
      <div class="panel mt"><div class="panel-title-row"><div><h3>Recomputed advantage histogram</h3><p>All recomputable rows; bins and counts are computed by the backend.</p></div></div><div id="adv-histogram" class="chart"></div></div>
      <details class="mt"><summary>Equivalent histogram table</summary><div class="detail-content"><div class="table-wrap"><table><thead><tr><th class="num">Lower bound</th><th class="num">Upper bound</th><th class="num">Count</th></tr></thead><tbody id="adv-bins-body"></tbody></table></div></div></details>
      <details class="mt"><summary>Per-step advantage statistics · paginated</summary><div class="detail-content"><div class="table-wrap"><table><thead><tr><th class="num">Step</th><th class="num">Records</th><th class="num">Mean</th><th class="num">Std</th><th class="num">Absolute sum</th><th class="num">Max deviation</th><th class="num">Missing logged</th></tr></thead><tbody id="adv-steps-body"></tbody></table></div><div id="adv-pager" class="pager"></div></div></details>
    </section>

    <section class="section" id="section-groups" aria-labelledby="groups-heading" hidden>
      <div class="section-head"><div><div class="eyebrow">04 · Anomaly locator</div><h2 id="groups-heading">Groups and candidate responses</h2><p class="lede">Anomaly overview → choose a step → filter groups → inspect candidate rewards, advantages, source lines, and (only when explicitly exported) sanitized excerpts.</p></div></div>
      <div id="groups-scope" class="notice"></div>
      <div class="panel mt"><div class="control-row"><label for="group-search">Search groups</label><input id="group-search" type="search" class="input-wide" placeholder="group id, prompt id, case label, signal"><label for="group-step">Step</label><select id="group-step"></select><label for="group-type">Signal</label><select id="group-type"></select><label for="group-sort">Sort</label><select id="group-sort"><option value="severity">Anomaly priority</option><option value="advantage">Absolute advantage</option><option value="success">Task-success count</option><option value="step">Step</option></select><label for="group-pagesize">Page</label><select id="group-pagesize"><option value="10">10</option><option value="25">25</option><option value="50">50</option></select></div><div id="group-filter-summary" class="tiny muted mt"></div></div>
      <div class="table-wrap mt"><table><thead><tr><th class="num">Step</th><th>Group</th><th>Observed signals</th><th class="num">Rows</th><th class="num">Task success</th><th class="num">Mean total</th><th class="num">Σ |advantage|</th><th>Audit</th><th>Inspect</th></tr></thead><tbody id="group-table-body"></tbody></table></div>
      <div id="group-pager" class="pager"></div>
      <div id="group-detail" class="detail-shell" hidden></div>
    </section>

    <section class="section" id="section-behavior" aria-labelledby="behavior-heading" hidden>
      <div class="section-head"><div><div class="eyebrow">05 · Behavior signals</div><h2 id="behavior-heading">Policy behavior degradation</h2><p class="lede">Observed training-log action, error, reward, and optional held-out signals. Absent evaluation labels never become inferred success.</p></div></div>
      <div id="behavior-flags" class="stack"></div>
      <div id="behavior-cards" class="grid grid-4 mt"></div>
      <div class="panel mt"><div class="panel-title-row"><div><h3>Task pass and held-out success</h3><p>Held-out series stays absent when eval labels are unavailable.</p></div></div><div id="behavior-chart" class="chart"></div></div>
      <div class="grid grid-2 mt"><div class="panel"><h3>Action category drift</h3><div id="behavior-action-drift" class="table-wrap mt"></div></div><div class="panel"><h3>Error tag drift</h3><div id="behavior-error-drift" class="table-wrap mt"></div></div></div>
      <details class="mt"><summary>Training telemetry trends · observed fields only</summary><div class="detail-content"><div class="table-wrap"><table><thead><tr><th>Metric</th><th>Status</th><th class="num">Start</th><th class="num">End</th><th class="num">Delta</th><th class="num">Observed points</th></tr></thead><tbody id="behavior-telemetry-body"></tbody></table></div></div></details>
      <details class="mt"><summary>Per-step behavior table · paginated</summary><div class="detail-content"><div class="table-wrap"><table><thead><tr><th class="num">Step</th><th class="num">Task pass</th><th class="num">Eval success</th><th class="num">Mean total</th><th class="num">Mean tokens</th><th>Primary action</th><th>Primary error tag</th></tr></thead><tbody id="behavior-steps-body"></tbody></table></div><div id="behavior-pager" class="pager"></div></div></details>
    </section>

    <section class="section" id="section-integrity" aria-labelledby="integrity-heading" hidden>
      <div class="section-head"><div><div class="eyebrow">06 · Evidence boundaries</div><h2 id="integrity-heading">Data integrity and numeric audit</h2><p class="lede">Three separate states: producer schedule verified, artifact content complete, and logged advantage numerically consistent.</p></div></div>
      <div id="integrity-cards" class="grid grid-4"></div>
      <div class="panel mt"><h3>Conversion provenance</h3><div id="integrity-provenance" class="mt"></div></div>
      <div class="panel mt"><h3>Diagnostic warnings</h3><div id="integrity-warnings" class="stack mt"></div></div>
      <div class="panel mt"><h3>Data-quality issues</h3><div class="table-wrap mt"><table><thead><tr><th>Severity</th><th>Code</th><th>Detail</th><th>Source lines · bounded</th></tr></thead><tbody id="integrity-issues-body"></tbody></table></div></div>
    </section>

    <section class="section" id="section-compare" aria-labelledby="compare-heading" hidden>
      <div class="section-head"><div><div class="eyebrow">07 · Cross-experiment</div><h2 id="compare-heading">Multi-experiment comparison</h2><p class="lede">Values and deltas are computed by the backend across the supplied experiments; mismatched sizes or normalizations are disclosed.</p></div></div>
      <div id="comparison-note"></div>
      <div class="panel mt"><div class="panel-title-row"><div><h3>Selected metric</h3><p>Bars show supplied values. The complete comparison table below is the equivalent accessible view.</p></div><div class="control-row"><label for="compare-metric">Metric</label><select id="compare-metric"></select></div></div><div id="compare-chart" class="chart"></div></div>
      <div class="table-wrap mt"><table id="compare-table"></table></div>
    </section>

    <section class="section" id="section-policy" aria-labelledby="policy-heading" hidden>
      <div class="section-head"><div><div class="eyebrow">08 · V4 observed policy behavior</div><h2 id="policy-heading">Historical policy transition comparison</h2><p class="lede">Real V4.5 policy report only. Correct→wrong, wrong→correct, and the full action transition matrix are loaded from the observed artifact; paths and raw prompts are excluded.</p></div></div>
      <div id="policy-content"></div>
    </section>

    <footer class="footer"><span>VeriRL Workbench · single-file offline report · log text is untrusted data rendered through textContent</span><span>No server · no CDN · no telemetry · no runtime network</span></footer>
  </main>
</div>
<dialog id="shortcuts-dialog" aria-labelledby="shortcuts-title">
  <h3 id="shortcuts-title">Keyboard shortcuts</h3>
  <div class="shortcuts-list">
    <div class="shortcut-row"><span>Previous / next section</span><span><kbd>Alt</kbd> + <kbd>←</kbd> / <kbd>→</kbd></span></div>
    <div class="shortcut-row"><span>Open groups and focus search</span><span><kbd>/</kbd></span></div>
    <div class="shortcut-row"><span>Go to groups</span><span><kbd>G</kbd></span></div>
    <div class="shortcut-row"><span>Inspect a focused group row</span><span><kbd>Enter</kbd> / <kbd>Space</kbd></span></div>
    <div class="shortcut-row"><span>Close dialog or group detail</span><span><kbd>Esc</kbd></span></div>
    <div class="shortcut-row"><span>Open this help</span><span><kbd>?</kbd></span></div>
  </div>
  <div class="control-row mt"><button class="btn primary" id="shortcuts-close" type="button">Close</button></div>
</dialog>
<noscript><div class="panel fatal">This offline workbench requires JavaScript. No network fallback is used.</div></noscript>
"""


def _escape_json_for_script(data: Any) -> str:
    validate_finite_tree(data, context="workbench data")
    payload = json.dumps(
        data,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    return (
        payload.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _hash(text: str) -> str:
    return base64.b64encode(hashlib.sha256(text.encode("utf-8")).digest()).decode("ascii")


def render_workbench_html(data: Mapping[str, Any]) -> str:
    """Return one HTML document with all CSS, JavaScript, and data inline."""
    payload = _escape_json_for_script(data)
    title = html.escape(
        sanitize_label(data.get("title", "VeriRL Diagnostic Workbench")), quote=True
    )
    style_hash = _hash(CSS)
    script_hash = _hash(JS)
    csp = (
        "default-src 'none'; "
        f"style-src 'sha256-{style_hash}'; "
        f"script-src 'sha256-{script_hash}'; "
        "img-src data:; connect-src 'none'; font-src 'none'; media-src 'none'; "
        "object-src 'none'; frame-src 'none'; worker-src 'none'; manifest-src 'none'; "
        "base-uri 'none'; form-action 'none'"
    )
    document = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer">
<meta http-equiv="Content-Security-Policy" content="__CSP__">
<title>__TITLE__</title>
<style>__CSS__</style>
</head>
<body>
__BODY__
<script id="verirl-data" type="application/json">__DATA__</script>
<script>__JS__</script>
</body>
</html>
"""
    replacements = {
        "__CSP__": html.escape(csp, quote=True),
        "__TITLE__": title,
        "__CSS__": CSS,
        "__BODY__": _BODY,
        "__DATA__": payload,
        "__JS__": JS,
    }
    for marker, value in replacements.items():
        document = document.replace(marker, value)
    return document


def export_workbench_html(
    data: Mapping[str, Any],
    output_path: str | Path,
    *,
    json_path: str | Path | None = None,
    protected_inputs: PathEntries | None = None,
) -> Path:
    """Atomically write the single-file HTML and optional backend JSON model."""
    document = render_workbench_html(data)
    ensure_safe_output_paths(protected_inputs, {"--out": output_path, "--json": json_path})
    json_text = None
    if json_path is not None:
        validate_finite_tree(data, context="workbench JSON")
        json_text = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    target = Path(output_path)
    if json_path is not None and json_text is not None:
        atomic_write_text(json_path, json_text)
    atomic_write_text(target, document)
    return target
