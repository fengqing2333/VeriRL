"""Self-contained CSS and JavaScript assets for the offline workbench."""

from __future__ import annotations

CSS = r'''
:root {
  color-scheme: dark;
  --bg: #090d17;
  --bg-elev: #0e1422;
  --panel: #121a2b;
  --panel-2: #162036;
  --line: #26324a;
  --line-soft: #1b263b;
  --text: #e8eef9;
  --muted: #8fa0bb;
  --faint: #65758e;
  --brand: #6ee7d0;
  --brand-2: #55bde8;
  --good: #54d49a;
  --warn: #f0b869;
  --bad: #ff7c86;
  --info: #8fb5ff;
  --violet: #b7a2ff;
  --series-1: #6ee7d0;
  --series-2: #f0b869;
  --series-3: #8fb5ff;
  --series-4: #d69bff;
  --series-5: #54d49a;
  --series-6: #ff8f9a;
  --radius: 10px;
  --mono: "Cascadia Code", "SFMono-Regular", Consolas, "Liberation Mono", monospace;
  --sans: Inter, "Segoe UI Variable", "Segoe UI", "Noto Sans", Arial, sans-serif;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  background:
    radial-gradient(1000px 480px at 12% -8%, rgba(84, 189, 232, .11), transparent 62%),
    radial-gradient(900px 500px at 92% 4%, rgba(110, 231, 208, .07), transparent 60%),
    var(--bg);
  color: var(--text);
  font-family: var(--sans);
  font-size: 14px;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
}
button, input, select { font: inherit; }
button { color: inherit; }
[hidden] { display: none !important; }
a { color: var(--brand); }
code, pre, .mono { font-family: var(--mono); }
pre {
  margin: 0;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  font-size: 12px;
  line-height: 1.55;
}
::selection { background: rgba(110, 231, 208, .24); }
.topbar {
  position: sticky;
  top: 0;
  z-index: 20;
  display: flex;
  align-items: center;
  gap: 18px;
  min-height: 62px;
  padding: 10px 22px;
  border-bottom: 1px solid var(--line);
  background: rgba(9, 13, 23, .92);
  backdrop-filter: blur(14px);
}
.brand { display: flex; align-items: center; gap: 11px; min-width: 190px; }
.brand-mark {
  width: 34px; height: 34px; flex: 0 0 auto; border-radius: 9px;
  border: 1px solid rgba(110, 231, 208, .38);
  background:
    linear-gradient(135deg, rgba(110,231,208,.26), rgba(85,189,232,.06)),
    var(--panel);
  position: relative;
}
.brand-mark::before, .brand-mark::after {
  content: ""; position: absolute; background: var(--brand);
}
.brand-mark::before { width: 3px; height: 15px; left: 10px; top: 9px; border-radius: 2px; }
.brand-mark::after {
  width: 12px; height: 12px; left: 14px; top: 10px;
  background: transparent; border: 3px solid var(--brand); border-left: 0; border-bottom: 0;
  transform: rotate(0deg);
}
.brand-title { font-weight: 700; letter-spacing: -.01em; font-size: 15px; }
.brand-sub { color: var(--muted); font-size: 11px; letter-spacing: .04em; text-transform: uppercase; }
.top-controls { display: flex; align-items: center; gap: 9px; flex-wrap: wrap; }
.top-spacer { flex: 1 1 auto; }
.top-badges { display: flex; gap: 7px; align-items: center; flex-wrap: wrap; }
.shell { display: grid; grid-template-columns: 226px minmax(0, 1fr); }
.sidebar {
  position: sticky; top: 62px; align-self: start; height: calc(100vh - 62px);
  padding: 20px 13px; border-right: 1px solid var(--line);
  background: rgba(10, 15, 27, .62); overflow-y: auto;
}
.nav-label { margin: 0 9px 8px; color: var(--faint); font-size: 10px; letter-spacing: .15em; text-transform: uppercase; }
.nav-group { display: grid; gap: 4px; }
.nav-btn {
  display: flex; align-items: center; gap: 10px; width: 100%; padding: 9px 10px;
  border: 1px solid transparent; border-radius: 8px; background: transparent;
  color: var(--muted); text-align: left; cursor: pointer;
}
.nav-btn:hover { background: var(--panel); color: var(--text); }
.nav-btn.active { color: var(--text); border-color: var(--line); background: var(--panel-2); }
.nav-num { width: 22px; color: var(--faint); font-family: var(--mono); font-size: 10px; }
.nav-btn.active .nav-num { color: var(--brand); }
.sidebar-foot { margin: 22px 9px 0; color: var(--faint); font-size: 11px; }
.main { min-width: 0; padding: 26px clamp(16px, 3vw, 42px) 60px; }
.section { max-width: 1500px; margin: 0 auto; }
.section-head { display: flex; align-items: flex-end; justify-content: space-between; gap: 18px; margin-bottom: 18px; flex-wrap: wrap; }
.eyebrow { color: var(--brand); font-family: var(--mono); font-size: 10px; letter-spacing: .14em; text-transform: uppercase; }
h1, h2, h3 { margin: 0; letter-spacing: -.02em; line-height: 1.22; }
h2 { margin-top: 6px; font-size: clamp(22px, 2.5vw, 31px); }
h3 { font-size: 15px; }
.lede { max-width: 860px; margin: 8px 0 0; color: var(--muted); }
.panel {
  border: 1px solid var(--line); border-radius: var(--radius);
  background: linear-gradient(180deg, rgba(255,255,255,.014), transparent), var(--panel);
  padding: 18px; box-shadow: 0 12px 30px rgba(0, 0, 0, .12);
}
.panel-title-row { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 13px; flex-wrap: wrap; }
.panel-title-row p { margin: 3px 0 0; color: var(--muted); font-size: 12px; }
.grid { display: grid; gap: 14px; }
.grid-2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.grid-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.grid-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
.stack { display: grid; gap: 14px; }
.mt { margin-top: 14px; }
.card {
  border: 1px solid var(--line-soft); border-radius: 9px; padding: 14px;
  background: rgba(9, 14, 26, .45); min-width: 0;
}
.card-label { color: var(--muted); font-size: 11px; letter-spacing: .03em; }
.card-value { margin-top: 5px; font-size: 23px; font-weight: 680; letter-spacing: -.03em; }
.card-note { margin-top: 4px; color: var(--faint); font-size: 11px; }
.hero {
  position: relative; overflow: hidden; border-color: rgba(110, 231, 208, .20);
  background:
    radial-gradient(600px 250px at 90% 0%, rgba(110,231,208,.10), transparent 70%),
    linear-gradient(135deg, #131d31, #0e1525);
}
.hero.critical { border-color: rgba(255, 124, 134, .38); background: linear-gradient(135deg, #24151f, #101624); }
.hero.warning { border-color: rgba(240, 184, 105, .32); }
.hero-grid { display: grid; grid-template-columns: 1.5fr 1fr; gap: 22px; align-items: center; }
.hero-status { font-size: clamp(24px, 3vw, 37px); font-weight: 720; margin: 9px 0 5px; letter-spacing: -.035em; }
.hero-reason { color: #b7c5db; max-width: 850px; }
.hero-kv { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
.hero-kv .card { background: rgba(4, 9, 18, .35); }
.badge {
  display: inline-flex; align-items: center; gap: 5px; max-width: 100%;
  padding: 2px 8px; border: 1px solid var(--line); border-radius: 999px;
  color: var(--muted); background: rgba(15, 23, 42, .72); font-size: 11px; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis;
}
.badge.good { color: var(--good); border-color: rgba(84, 212, 154, .28); background: rgba(84, 212, 154, .07); }
.badge.warn, .badge.warning, .badge.attention { color: var(--warn); border-color: rgba(240, 184, 105, .30); background: rgba(240, 184, 105, .07); }
.badge.bad, .badge.critical, .badge.error { color: var(--bad); border-color: rgba(255, 124, 134, .32); background: rgba(255, 124, 134, .07); }
.badge.info { color: var(--info); border-color: rgba(143, 181, 255, .28); background: rgba(143, 181, 255, .07); }
.badge.brand { color: var(--brand); border-color: rgba(110, 231, 208, .3); background: rgba(110, 231, 208, .06); }
.badge.neutral { color: #c1cde0; }
.badge-row { display: flex; flex-wrap: wrap; gap: 6px; }
.muted { color: var(--muted); }
.faint { color: var(--faint); }
.small { font-size: 12px; }
.tiny { font-size: 11px; }
.strong { font-weight: 650; }
.mono { font-family: var(--mono); }
.break { overflow-wrap: anywhere; }
.notice {
  border: 1px solid var(--line); border-left: 3px solid var(--info);
  border-radius: 8px; padding: 11px 13px; background: rgba(143,181,255,.045);
  color: #bac8dd; font-size: 12px;
}
.notice.warning { border-left-color: var(--warn); background: rgba(240,184,105,.055); }
.notice.critical { border-left-color: var(--bad); background: rgba(255,124,134,.055); }
.notice.good { border-left-color: var(--good); background: rgba(84,212,154,.055); }
.reason-list { display: grid; gap: 8px; margin: 0; padding: 0; list-style: none; }
.reason-item { display: grid; grid-template-columns: auto minmax(0, 1fr); gap: 9px; align-items: start; color: #b9c7dc; font-size: 12px; }
.control-row { display: flex; align-items: center; gap: 9px; flex-wrap: wrap; }
.control-row label { color: var(--muted); font-size: 12px; }
select, input[type="search"] {
  border: 1px solid var(--line); border-radius: 7px; background: #0c1322; color: var(--text);
  padding: 7px 10px; min-height: 34px; outline: none;
}
select:focus, input[type="search"]:focus, button:focus-visible, [tabindex]:focus-visible {
  outline: 2px solid rgba(110, 231, 208, .62); outline-offset: 2px;
}
input[type="search"] { min-width: 230px; }
.input-wide { flex: 1 1 260px; }
.btn {
  display: inline-flex; align-items: center; justify-content: center; gap: 7px;
  min-height: 34px; padding: 7px 11px; border: 1px solid var(--line); border-radius: 7px;
  background: var(--panel-2); color: #dbe5f4; cursor: pointer;
}
.btn:hover:not(:disabled) { border-color: #41526e; background: #1a2942; }
.btn.primary { background: rgba(110,231,208,.12); border-color: rgba(110,231,208,.34); color: #c9fff4; }
.btn.small-btn { min-height: 28px; padding: 3px 8px; font-size: 11px; }
.btn:disabled { opacity: .38; cursor: not-allowed; }
.pager { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-top: 10px; flex-wrap: wrap; }
.pager-buttons { display: flex; gap: 6px; }
.table-wrap { width: 100%; overflow: auto; border: 1px solid var(--line-soft); border-radius: 8px; }
table { width: 100%; border-collapse: collapse; font-size: 12px; }
caption { text-align: left; padding: 9px 11px; color: var(--muted); border-bottom: 1px solid var(--line-soft); }
th {
  position: sticky; top: 0; z-index: 1; text-align: left; white-space: nowrap;
  padding: 9px 10px; border-bottom: 1px solid var(--line); color: #aebdd4;
  background: #111a2c; font-weight: 600; font-size: 11px;
}
td { padding: 9px 10px; border-bottom: 1px solid var(--line-soft); vertical-align: top; }
tbody tr:last-child td { border-bottom: 0; }
tbody tr:hover td { background: rgba(143, 181, 255, .035); }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
td.nowrap { white-space: nowrap; }
.table-empty { padding: 22px; color: var(--muted); text-align: center; }
.group-row { cursor: pointer; }
.group-row:hover td { background: rgba(110, 231, 208, .055); }
.group-row:focus-visible { outline-offset: -2px; }
.group-row.selected td { background: rgba(110, 231, 208, .075); }
.link-btn { border: 0; background: transparent; padding: 0; color: var(--brand); cursor: pointer; text-decoration: underline; text-underline-offset: 3px; }
.detail-shell { margin-top: 14px; border: 1px solid rgba(110,231,208,.22); border-radius: 10px; background: #0d1525; padding: 16px; }
.detail-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 14px; flex-wrap: wrap; }
.detail-title { margin: 4px 0 0; font-family: var(--mono); font-size: 17px; overflow-wrap: anywhere; }
.candidate-list { display: grid; gap: 11px; margin-top: 14px; }
.candidate {
  border: 1px solid var(--line); border-radius: 9px; padding: 13px; background: rgba(7, 12, 22, .45);
}
.candidate.confirmed { border-color: rgba(255,124,134,.36); }
.candidate-head { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 10px; flex-wrap: wrap; }
.candidate-metrics { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; }
.metric-mini { border: 1px solid var(--line-soft); border-radius: 6px; padding: 8px 9px; background: rgba(14,20,34,.52); min-width: 0; }
.metric-mini .label { color: var(--faint); font-size: 10px; }
.metric-mini .value { margin-top: 3px; font-family: var(--mono); font-size: 12px; overflow-wrap: anywhere; }
.meta-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 7px 14px; margin-top: 11px; }
.meta-grid div { min-width: 0; overflow-wrap: anywhere; }
.meta-grid .label { color: var(--faint); }
.text-block { margin-top: 12px; }
.text-label { display: flex; justify-content: space-between; gap: 10px; margin-bottom: 5px; color: var(--muted); font-size: 11px; }
.text-box { border: 1px solid var(--line-soft); border-radius: 7px; padding: 10px 11px; background: #090f1c; color: #d6e0f0; max-height: 250px; overflow: auto; }
.privacy-note { border: 1px dashed var(--line); border-radius: 7px; padding: 10px 11px; color: var(--muted); font-size: 11px; margin-top: 11px; }
.chart { position: relative; min-height: 240px; width: 100%; overflow: hidden; border: 1px solid var(--line-soft); border-radius: 8px; background: #0b1221; }
.chart svg { display: block; width: 100%; height: auto; }
.chart-empty { min-height: 230px; display: grid; place-items: center; color: var(--muted); padding: 24px; text-align: center; }
.legend { display: flex; flex-wrap: wrap; gap: 12px; margin-top: 8px; color: var(--muted); font-size: 11px; }
.legend-item { display: inline-flex; align-items: center; gap: 6px; }
.swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px; }
.series-c0 { stroke: var(--series-1); background: var(--series-1); }
.series-c1 { stroke: var(--series-2); background: var(--series-2); }
.series-c2 { stroke: var(--series-3); background: var(--series-3); }
.series-c3 { stroke: var(--series-4); background: var(--series-4); }
.series-c4 { stroke: var(--series-5); background: var(--series-5); }
.series-c5 { stroke: var(--series-6); background: var(--series-6); }
.chart-grid { stroke: #223049; stroke-width: 1; }
.chart-axis { stroke: #384864; stroke-width: 1; }
.chart-tick { fill: #7586a0; font-family: var(--mono); font-size: 10px; }
.chart-label { fill: #9cacc4; font-family: var(--sans); font-size: 11px; }
.chart-line { fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
.chart-area { fill: rgba(110, 231, 208, .065); stroke: none; }
.chart-bar { fill: var(--series-2); opacity: .9; }
.chart-bar:hover { opacity: 1; }
.chart-bar.alt { fill: var(--series-1); }
.heat-table td.heat { text-align: center; font-family: var(--mono); }
.heat-zero { color: var(--faint); }
.heat-1 { background: rgba(84, 212, 154, .09); }
.heat-2 { background: rgba(240, 184, 105, .10); }
.heat-3 { background: rgba(255, 124, 134, .11); }
.kv-table { display: grid; gap: 0; border: 1px solid var(--line-soft); border-radius: 8px; overflow: hidden; }
.kv-row { display: grid; grid-template-columns: minmax(180px, .8fr) minmax(0, 1.2fr); border-bottom: 1px solid var(--line-soft); }
.kv-row:last-child { border-bottom: 0; }
.kv-key { padding: 9px 11px; color: var(--muted); background: rgba(14, 20, 34, .4); }
.kv-value { padding: 9px 11px; overflow-wrap: anywhere; }
details { border: 1px solid var(--line-soft); border-radius: 8px; background: rgba(8, 13, 24, .25); }
summary { cursor: pointer; padding: 10px 12px; color: #c6d4e8; font-weight: 600; }
details > .detail-content { padding: 0 12px 12px; }
.legend-note { color: var(--faint); font-size: 11px; }
.source-strip { display: flex; align-items: center; gap: 7px; flex-wrap: wrap; margin-top: 8px; }
.code-chip { border: 1px solid var(--line-soft); background: #0a101e; border-radius: 5px; padding: 2px 6px; font-family: var(--mono); font-size: 11px; color: #b9cbe2; overflow-wrap: anywhere; }
.policy-arrow { color: var(--warn); font-family: var(--mono); }
.sample-card { border: 1px solid var(--line-soft); border-radius: 8px; padding: 12px; background: rgba(8, 13, 24, .35); }
.sample-card-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 9px; }
.shortcuts-list { display: grid; gap: 8px; margin: 12px 0 0; }
.shortcut-row { display: flex; justify-content: space-between; gap: 14px; border-bottom: 1px solid var(--line-soft); padding-bottom: 7px; }
kbd { font-family: var(--mono); border: 1px solid var(--line); border-radius: 4px; padding: 1px 5px; background: #0a111f; color: #d4deee; font-size: 11px; }
.footer { max-width: 1500px; margin: 34px auto 0; padding-top: 16px; border-top: 1px solid var(--line); color: var(--faint); font-size: 11px; display: flex; gap: 15px; justify-content: space-between; flex-wrap: wrap; }
dialog { border: 1px solid var(--line); border-radius: 12px; background: #101827; color: var(--text); padding: 20px; width: min(520px, 92vw); }
dialog::backdrop { background: rgba(2, 6, 14, .76); }
.fatal { margin: 40px auto; max-width: 720px; }
@media (max-width: 1100px) {
  .shell { grid-template-columns: 1fr; }
  .sidebar { position: static; height: auto; padding: 10px 14px; border-right: 0; border-bottom: 1px solid var(--line); overflow: visible; }
  .nav-group { display: flex; flex-wrap: wrap; }
  .nav-label, .sidebar-foot { display: none; }
  .nav-btn { width: auto; padding: 7px 9px; }
  .nav-num { width: auto; }
  .hero-grid { grid-template-columns: 1fr; }
  .grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .grid-3 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 720px) {
  .topbar { position: relative; padding: 10px 14px; align-items: flex-start; flex-wrap: wrap; }
  .brand { min-width: 0; }
  .top-spacer { display: none; }
  .main { padding: 20px 13px 45px; }
  .panel { padding: 13px; }
  .grid-2, .grid-3, .grid-4 { grid-template-columns: 1fr; }
  .hero-kv { grid-template-columns: 1fr 1fr; }
  .candidate-metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .meta-grid { grid-template-columns: 1fr 1fr; }
  .sample-card-grid { grid-template-columns: 1fr; }
  .kv-row { grid-template-columns: 1fr; }
  .kv-key { padding-bottom: 2px; background: transparent; }
  input[type="search"] { min-width: 160px; width: 100%; }
  .control-row > label { flex-basis: 100%; }
  .control-row select { flex: 1 1 140px; }
}
@media (prefers-reduced-motion: reduce) {
  html { scroll-behavior: auto; }
}
'''

JS = r'''
(function () {
  "use strict";
  const bootStarted = performance.now();

  function byId(id) { return document.getElementById(id); }
  function node(tag, className, text) {
    const item = document.createElement(tag);
    if (className) item.className = className;
    if (text !== undefined && text !== null) item.textContent = String(text);
    return item;
  }
  function svgNode(tag, attrs, text) {
    const item = document.createElementNS("http://www.w3.org/2000/svg", tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (key) { item.setAttribute(key, String(attrs[key])); });
    }
    if (text !== undefined && text !== null) item.textContent = String(text);
    return item;
  }
  function clear(element) {
    if (!element) return;
    while (element.firstChild) element.removeChild(element.firstChild);
  }
  function empty(container, message) {
    clear(container);
    container.appendChild(node("div", "chart-empty", message));
  }
  function fmt(value, mode) {
    if (value === null || value === undefined) return "N/A";
    if (typeof value === "boolean") return value ? "Yes" : "No";
    if (typeof value === "string") return value;
    if (mode === "rate") return (Number(value) * 100).toFixed(2) + "%";
    if (mode === "sci") return Number(value).toExponential(3);
    if (mode === "int") return Math.round(Number(value)).toLocaleString("en-US");
    if (mode === "token") return Number(value).toLocaleString("en-US");
    const absolute = Math.abs(Number(value));
    if (absolute !== 0 && (absolute < 0.0001 || absolute >= 1000000)) {
      return Number(value).toExponential(3);
    }
    return Number(value).toFixed(4).replace(/0+$/, "").replace(/\.$/, "");
  }
  function badge(text, tone) {
    return node("span", "badge " + (tone || "neutral"), text);
  }
  function boolBadge(value, yes, no) {
    if (value === null || value === undefined) return badge("Unknown", "neutral");
    return value ? badge(yes || "Yes", "good") : badge(no || "No", "bad");
  }
  function metricCard(label, value, note) {
    const card = node("div", "card");
    card.appendChild(node("div", "card-label", label));
    card.appendChild(node("div", "card-value", value));
    if (note) card.appendChild(node("div", "card-note", note));
    return card;
  }
  function kvRow(key, value) {
    const row = node("div", "kv-row");
    row.appendChild(node("div", "kv-key", key));
    const val = node("div", "kv-value");
    if (value instanceof Node) val.appendChild(value); else val.textContent = value;
    row.appendChild(val);
    return row;
  }

  let DATA;
  try {
    DATA = JSON.parse(byId("verirl-data").textContent);
  } catch (error) {
    document.body.textContent = "";
    const fatal = node("div", "panel fatal");
    fatal.appendChild(node("h2", "", "Workbench data could not be parsed"));
    fatal.appendChild(node("p", "muted", "The embedded report JSON is invalid. No network fallback is attempted."));
    document.body.appendChild(fatal);
    window.__VERIRL_BOOT_ERROR__ = String(error);
    return;
  }

  const state = {
    exp: 0,
    section: "overview",
    groupPage: 0,
    pageSize: 25,
    groupSearch: "",
    stepFilter: "all",
    typeFilter: "all",
    groupSort: "severity",
    selectedGroup: null,
    rewardComponent: null,
    rewardPage: 0,
    advPage: 0,
    behaviorPage: 0,
    compareMetric: null
  };
  const sections = ["overview", "rewards", "advantages", "groups", "behavior", "integrity", "compare", "policy"];
  const TYPE_LABELS = {
    confirmed_audit_mismatch: "confirmed audit mismatch",
    missing_logged_advantage: "missing logged advantage",
    all_wrong_aux_variance: "all-wrong · auxiliary variance",
    all_task_success: "all task success",
    zero_total_variance: "zero total-reward variance",
    no_task_contrast: "no task contrast",
    positive_advantage_without_task_success: "positive advantage without task success"
  };
  const TONE_LABELS = { critical: "bad", attention: "warn", review: "info", normal: "good" };
  function exp() { return DATA.experiments[state.exp]; }
  function typeLabel(value) { return TYPE_LABELS[value] || value; }
  function toneFor(severity) { return TONE_LABELS[severity] || "neutral"; }

  function showSection(section) {
    state.section = section;
    document.querySelectorAll(".section").forEach(function (element) {
      element.hidden = element.id !== "section-" + section;
    });
    document.querySelectorAll(".nav-btn").forEach(function (button) {
      button.classList.toggle("active", button.dataset.section === section);
    });
    window.scrollTo(0, 0);
    try { history.replaceState(null, "", "#" + section); } catch (ignore) { /* file URL privacy settings */ }
  }

  function chartBase(container) {
    clear(container);
    const svg = svgNode("svg", { viewBox: "0 0 800 290", role: "img" });
    container.appendChild(svg);
    return svg;
  }

  function lineChart(container, seriesList, options) {
    options = options || {};
    const width = 800, height = 290, left = 64, right = 18, top = 18, bottom = 46;
    const allPoints = [];
    seriesList.forEach(function (series) {
      series.points.forEach(function (point) { if (point.value !== null && point.value !== undefined) allPoints.push(point); });
    });
    if (!allPoints.length) { empty(container, options.empty || "No observed values in this scope."); return; }
    const xs = Array.from(new Set(allPoints.map(function (point) { return point.step; }))).sort(function (a, b) { return a - b; });
    const ys = allPoints.map(function (point) { return Number(point.value); });
    let yMin = Math.min.apply(null, ys), yMax = Math.max.apply(null, ys);
    if (yMin === yMax) { const pad = Math.max(Math.abs(yMin) * 0.08, 0.5); yMin -= pad; yMax += pad; }
    const yPad = (yMax - yMin) * 0.08; yMin -= yPad; yMax += yPad;
    if (options.zeroFloor && yMin < 0) yMin = 0;
    const xIndex = new Map(xs.map(function (x, i) { return [x, i]; }));
    function px(index) { return left + (xs.length === 1 ? 0.5 : index / (xs.length - 1)) * (width - left - right); }
    function py(value) { return top + (yMax - value) / (yMax - yMin) * (height - top - bottom); }
    const svg = chartBase(container);
    const title = svgNode("title", null, options.aria || "Observed metric trend");
    svg.appendChild(title);
    for (let tick = 0; tick <= 4; tick += 1) {
      const value = yMin + (yMax - yMin) * tick / 4;
      const y = py(value);
      svg.appendChild(svgNode("line", { x1: left, y1: y, x2: width - right, y2: y, "class": "chart-grid" }));
      svg.appendChild(svgNode("text", { x: left - 8, y: y + 3, "text-anchor": "end", "class": "chart-tick" }, fmt(value, options.mode)));
    }
    svg.appendChild(svgNode("line", { x1: left, y1: height - bottom, x2: width - right, y2: height - bottom, "class": "chart-axis" }));
    const tickCount = Math.min(6, xs.length);
    const tickIndices = Array.from(new Set(Array.from({ length: tickCount }, function (_, i) {
      return Math.round(i * (xs.length - 1) / Math.max(1, tickCount - 1));
    })));
    tickIndices.forEach(function (index) {
      svg.appendChild(svgNode("text", { x: px(index), y: height - bottom + 18, "text-anchor": "middle", "class": "chart-tick" }, xs[index]));
    });
    svg.appendChild(svgNode("text", { x: (left + width - right) / 2, y: height - 7, "text-anchor": "middle", "class": "chart-label" }, options.xLabel || "step"));
    svg.appendChild(svgNode("text", { x: 14, y: top + (height - top - bottom) / 2, transform: "rotate(-90 14 " + (top + (height - top - bottom) / 2) + ")", "text-anchor": "middle", "class": "chart-label" }, options.yLabel || "value"));
    seriesList.forEach(function (series, seriesIndex) {
      const seen = series.points.filter(function (point) {
        return point.value !== null && point.value !== undefined && xIndex.has(point.step);
      }).sort(function (a, b) { return a.step - b.step; });
      if (!seen.length) return;
      let path = "";
      seen.forEach(function (point, index) {
        path += (index ? " L " : "M ") + px(xIndex.get(point.step)).toFixed(2) + " " + py(Number(point.value)).toFixed(2);
      });
      const group = svgNode("g", { "class": "series-c" + (seriesIndex % 6) });
      group.appendChild(svgNode("path", { d: path, "class": "chart-line" }));
      if (seen.length === 1) {
        group.appendChild(svgNode("circle", { cx: px(xIndex.get(seen[0].step)), cy: py(Number(seen[0].value)), r: 3, "class": "chart-line" }));
      }
      const graphTitle = svgNode("title", null, series.name);
      group.appendChild(graphTitle);
      svg.appendChild(group);
    });
    if (seriesList.length > 1) {
      const legend = node("div", "legend");
      seriesList.forEach(function (series, index) {
        const item = node("span", "legend-item");
        item.appendChild(node("span", "swatch series-c" + (index % 6)));
        item.appendChild(node("span", "", series.name));
        legend.appendChild(item);
      });
      container.appendChild(legend);
    }
  }

  function barChart(container, entries, options) {
    options = options || {};
    const width = 800, height = 300, left = 64, right = 18, top = 18, bottom = 62;
    const present = entries.filter(function (entry) {
      return entry.value !== null && entry.value !== undefined && Number.isFinite(Number(entry.value));
    });
    if (!present.length) { empty(container, options.empty || "No values to chart."); return; }
    const values = present.map(function (entry) { return Number(entry.value); });
    let yMin = Math.min(0, Math.min.apply(null, values));
    let yMax = Math.max(0, Math.max.apply(null, values));
    if (yMin === yMax) { yMax = yMin + 1; }
    const yPad = (yMax - yMin) * 0.08;
    if (yMax > 0) yMax += yPad;
    if (yMin < 0) yMin -= yPad;
    const svg = chartBase(container);
    svg.appendChild(svgNode("title", null, options.aria || "Bar chart"));
    function py(value) { return top + (yMax - value) / (yMax - yMin) * (height - top - bottom); }
    for (let tick = 0; tick <= 4; tick += 1) {
      const value = yMin + (yMax - yMin) * tick / 4;
      const y = py(value);
      svg.appendChild(svgNode("line", { x1: left, y1: y, x2: width - right, y2: y, "class": "chart-grid" }));
      svg.appendChild(svgNode("text", { x: left - 8, y: y + 3, "text-anchor": "end", "class": "chart-tick" }, fmt(value, options.mode)));
    }
    const zeroY = py(0);
    svg.appendChild(svgNode("line", { x1: left, y1: zeroY, x2: width - right, y2: zeroY, "class": "chart-axis" }));
    const band = (width - left - right) / present.length;
    const barWidth = Math.max(2, Math.min(48, band * 0.68));
    const labelEvery = Math.max(1, Math.ceil(present.length / 9));
    present.forEach(function (entry, index) {
      const value = Number(entry.value);
      const xCenter = left + band * (index + 0.5);
      const yValue = py(value);
      const y = Math.min(yValue, zeroY);
      const barHeight = Math.max(1, Math.abs(zeroY - yValue));
      const rect = svgNode("rect", {
        x: (xCenter - barWidth / 2).toFixed(2), y: y.toFixed(2),
        width: barWidth.toFixed(2), height: barHeight.toFixed(2), rx: 2,
        "class": "chart-bar" + (entry.alt ? " alt" : "")
      });
      rect.appendChild(svgNode("title", null, entry.label + ": " + (entry.display || fmt(value, options.mode))));
      svg.appendChild(rect);
      if (index % labelEvery === 0) {
        svg.appendChild(svgNode("text", { x: xCenter, y: height - bottom + 18, "text-anchor": "middle", "class": "chart-tick" }, entry.short || entry.label));
      }
    });
    svg.appendChild(svgNode("text", { x: (left + width - right) / 2, y: height - 8, "text-anchor": "middle", "class": "chart-label" }, options.xLabel || ""));
    svg.appendChild(svgNode("text", { x: 14, y: top + (height - top - bottom) / 2, transform: "rotate(-90 14 " + (top + (height - top - bottom) / 2) + ")", "text-anchor": "middle", "class": "chart-label" }, options.yLabel || "value"));
  }

  function pager(container, total, page, pageSize, onPage) {
    clear(container);
    const range = total ? Math.max(0, page * pageSize) + 1 + "–" + Math.min(total, (page + 1) * pageSize) : "0";
    container.appendChild(node("span", "tiny muted", "Showing " + range + " of " + total.toLocaleString("en-US") + " · page " + (total ? page + 1 : 0) + "/" + Math.max(1, Math.ceil(total / pageSize))));
    const buttons = node("div", "pager-buttons");
    const previous = node("button", "btn small-btn", "Previous");
    previous.disabled = page <= 0;
    previous.addEventListener("click", function () { onPage(page - 1); });
    const next = node("button", "btn small-btn", "Next");
    next.disabled = (page + 1) * pageSize >= total;
    next.addEventListener("click", function () { onPage(page + 1); });
    buttons.appendChild(previous); buttons.appendChild(next);
    container.appendChild(buttons);
  }

  function renderTop() {
    byId("report-title").textContent = DATA.title;
    byId("version-badge").textContent = "v" + DATA.version;
    byId("generated-at").textContent = DATA.generated_at;
    byId("privacy-badge").textContent = DATA.privacy.include_samples ? "Offline · sanitized samples" : "Offline · responses hidden";
    byId("offline-badge").textContent = "Single file · 0 network";
    const select = byId("experiment-select");
    clear(select);
    DATA.experiments.forEach(function (item, index) {
      const option = node("option", "", item.label + " · " + item.overview.total_records + " rows");
      option.value = String(index);
      select.appendChild(option);
    });
    select.value = String(state.exp);
  }

  function renderOverview() {
    const E = exp(), H = E.health;
    const hero = byId("health-hero");
    clear(hero);
    hero.className = "panel hero " + (H.status === "numeric_mismatch" || H.status === "blocked" ? "critical" : (H.status === "consistent_observed" ? "" : "warning"));
    const grid = node("div", "hero-grid");
    const left = node("div");
    left.appendChild(node("div", "eyebrow", "Observed-log review status"));
    left.appendChild(node("div", "hero-status", H.label));
    left.appendChild(node("div", "hero-reason", H.scope));
    const badges = node("div", "badge-row mt");
    badges.appendChild(badge(E.synthetic_label === "synthetic" ? "SYNTHETIC" : E.synthetic_label === "mixed" ? "MIXED SYNTHETIC MARKING" : "NOT MARKED SYNTHETIC", E.synthetic_label === "synthetic" ? "brand" : "warn"));
    badges.appendChild(badge("Audit: " + E.audit.verdict, E.audit.verdict === "consistent" ? "good" : E.audit.verdict === "inconsistent" ? "bad" : "warn"));
    badges.appendChild(badge("Normalization: " + E.config.normalization, "info"));
    badges.appendChild(badge(E.config.config_source, "neutral"));
    left.appendChild(badges);
    const right = node("div", "hero-kv");
    right.appendChild(metricCard("Records", fmt(E.overview.total_records, "int"), E.overview.num_steps + " steps"));
    right.appendChild(metricCard("Groups", fmt(E.overview.total_groups, "int"), E.groups_displayed + " embedded"));
    right.appendChild(metricCard("Task pass rate", fmt(E.overview.task_pass_rate, "rate"), "Observed reward threshold"));
    right.appendChild(metricCard("Audit max deviation", fmt(E.audit.max_abs_deviation, "sci"), "Tolerance " + E.config.tolerance));
    grid.appendChild(left); grid.appendChild(right); hero.appendChild(grid);

    const reasons = byId("health-reasons");
    clear(reasons);
    H.reasons.forEach(function (reason) {
      const item = node("li", "reason-item");
      item.appendChild(badge(reason.code, reason.severity === "ok" ? "good" : reason.severity === "critical" ? "bad" : reason.severity === "warning" ? "warn" : "info"));
      item.appendChild(node("span", "", reason.text));
      reasons.appendChild(item);
    });

    const cards = byId("overview-cards");
    clear(cards);
    cards.appendChild(metricCard("All-wrong aux-variance groups", fmt(E.overview.all_wrong_aux_var_groups, "int"), "Reward-shaping signal, not a hacking verdict"));
    cards.appendChild(metricCard("Total absolute advantage", fmt(E.overview.total_abs_advantage), E.config.formula));
    cards.appendChild(metricCard("0.1× auxiliary counterfactual", fmt(E.overview.scaled_total_abs_advantage), "Full-batch denominator recomputed when batch mode"));
    cards.appendChild(metricCard("All-wrong advantage share", fmt(E.overview.aux_advantage_ratio, "rate"), "Original weights"));
    cards.appendChild(metricCard("0.1× all-wrong share", fmt(E.overview.scaled_01x_aux_advantage_ratio, "rate"), "Counterfactual only; not a measured gradient"));
    cards.appendChild(metricCard("Effective contrast groups", fmt(E.overview.effective_contrast_groups, "int"), "Both success and failure candidates"));
    cards.appendChild(metricCard("Held-out eval coverage", fmt(E.overview.eval_label_coverage, "rate"), E.overview.eval_labeled_records + " labeled rows"));
    cards.appendChild(metricCard("Mean total reward", fmt(E.overview.mean_total_reward), "Mean task: " + fmt(E.overview.mean_task_reward)));

    const shortcuts = byId("case-shortcuts");
    clear(shortcuts);
    const labeled = E.groups.filter(function (group) { return group.case_labels && group.case_labels.length; });
    if (labeled.length) {
      labeled.forEach(function (group) {
        const button = node("button", "btn primary");
        button.textContent = "Inspect " + group.case_labels.join(" / ") + " · " + group.group_id;
        button.addEventListener("click", function () {
          state.stepFilter = String(group.step); state.typeFilter = "all"; state.groupSearch = ""; state.selectedGroup = group.key;
          state.groupPage = 0;
          showSection("groups"); renderGroups();
        });
        shortcuts.appendChild(button);
      });
    } else {
      shortcuts.appendChild(node("span", "tiny faint", "No named case labels were supplied to this report."));
    }

    const warnings = byId("overview-warnings");
    clear(warnings);
    const pending = H.reasons.filter(function (reason) { return reason.severity !== "ok"; });
    if (!pending.length) {
      warnings.appendChild(node("div", "notice good", "No blocking or warning-level review reason is present for the observed checks."));
    }
    pending.forEach(function (reason) {
      warnings.appendChild(node("div", "notice " + (reason.severity === "critical" ? "critical" : reason.severity === "warning" ? "warning" : ""), reason.code + ": " + reason.text));
    });
  }

  function renderRewards() {
    const E = exp(), select = byId("reward-component");
    clear(select);
    E.reward_components.forEach(function (component) {
      const option = node("option", "", component.label);
      option.value = component.id;
      select.appendChild(option);
    });
    if (!E.reward_components.some(function (component) { return component.id === state.rewardComponent; })) {
      const first = E.reward_components.find(function (component) { return component.kind === "total_reward" || component.kind === "total"; });
      state.rewardComponent = first ? first.id : (E.reward_components[0] ? E.reward_components[0].id : null);
      state.rewardPage = 0;
    }
    if (state.rewardComponent) select.value = state.rewardComponent;
    byId("reward-formula").textContent = E.config.formula;
    byId("reward-source").textContent = "source " + E.config.config_source + " · epsilon " + E.config.eps + " · ddof " + E.config.std_ddof;
    const component = E.reward_components.find(function (item) { return item.id === state.rewardComponent; });
    if (!component) {
      empty(byId("reward-chart"), "No reward components are available.");
      clear(byId("reward-cards")); clear(byId("reward-table-body"));
      return;
    }
    lineChart(byId("reward-chart"), [{ name: component.label, points: component.series }], {
      aria: "Mean " + component.label + " by training step", yLabel: "mean reward", xLabel: "step", mode: "number"
    });
    const cards = byId("reward-cards"); clear(cards);
    cards.appendChild(metricCard("Start", fmt(component.start), "First observed step"));
    cards.appendChild(metricCard("End", fmt(component.end), "Last observed step"));
    cards.appendChild(metricCard("Change", fmt(component.delta), "Observed start → end"));
    cards.appendChild(metricCard("Observations", fmt(component.series.filter(function (point) { return point.value !== null; }).length, "int"), "Steps with values"));
    const pageSize = 50;
    const pages = Math.max(1, Math.ceil(component.series.length / pageSize));
    if (state.rewardPage >= pages) state.rewardPage = pages - 1;
    const start = state.rewardPage * pageSize;
    const rows = component.series.slice(start, start + pageSize);
    const tbody = byId("reward-table-body"); clear(tbody);
    rows.forEach(function (point) {
      const tr = node("tr");
      tr.appendChild(node("td", "num", point.step));
      tr.appendChild(node("td", "num", fmt(point.value)));
      tr.appendChild(node("td", "num", fmt(point.count, "int")));
      tr.appendChild(node("td", "num", fmt(point.total_records, "int")));
      tbody.appendChild(tr);
    });
    pager(byId("reward-pager"), component.series.length, state.rewardPage, pageSize, function (page) {
      state.rewardPage = page; renderRewards();
    });
  }

  function renderAdvantages() {
    const E = exp(), A = E.advantages;
    byId("adv-formula").textContent = A.formula;
    byId("adv-source").textContent = "normalization " + A.normalization + " · epsilon " + A.eps + " · ddof " + A.std_ddof + " · " + A.config_source;
    const cards = byId("adv-cards"); clear(cards);
    cards.appendChild(metricCard("Recomputed rows", A.summary ? fmt(A.summary.count, "int") : "N/A", A.logged_records + " logged · " + A.missing_records + " missing"));
    cards.appendChild(metricCard("Mean", A.summary ? fmt(A.summary.mean) : "N/A", "No gradients or token losses"));
    cards.appendChild(metricCard("Median", A.summary ? fmt(A.summary.median) : "N/A", A.summary ? "IQR " + fmt(A.summary.q25) + " … " + fmt(A.summary.q75) : "Unavailable"));
    cards.appendChild(metricCard("Absolute sum", A.summary ? fmt(A.summary.abs_sum) : "N/A", "All recomputable rows"));
    const bins = A.histogram.available ? A.histogram.bins : [];
    barChart(byId("adv-histogram"), bins.map(function (bin) {
      return {
        label: "[" + fmt(bin.lower) + ", " + fmt(bin.upper) + ")", short: fmt(bin.lower),
        value: bin.count, display: fmt(bin.count, "int")
      };
    }), { aria: "GRPO recomputed advantage histogram", xLabel: "advantage bin", yLabel: "candidate count", mode: "int", empty: "No recomputable scalar advantages." });
    const histBody = byId("adv-bins-body"); clear(histBody);
    bins.forEach(function (bin) {
      const tr = node("tr");
      tr.appendChild(node("td", "num", fmt(bin.lower)));
      tr.appendChild(node("td", "num", fmt(bin.upper)));
      tr.appendChild(node("td", "num", fmt(bin.count, "int")));
      histBody.appendChild(tr);
    });
    const pageSize = 50, pages = Math.max(1, Math.ceil(E.steps.length / pageSize));
    if (state.advPage >= pages) state.advPage = pages - 1;
    const start = state.advPage * pageSize;
    const tbody = byId("adv-steps-body"); clear(tbody);
    E.steps.slice(start, start + pageSize).forEach(function (step) {
      const tr = node("tr");
      [step.step, step.num_records, step.mean_recomputed_advantage, step.advantage_std, step.advantage_abs_sum, step.max_abs_deviation].forEach(function (value, index) {
        tr.appendChild(node("td", "num", fmt(value, index === 5 ? "sci" : (index === 0 || index === 1 ? "int" : "number"))));
      });
      tr.appendChild(node("td", "num", step.missing_logged_advantage_count));
      tbody.appendChild(tr);
    });
    pager(byId("adv-pager"), E.steps.length, state.advPage, pageSize, function (page) {
      state.advPage = page; renderAdvantages();
    });
  }

  function groupRows() {
    const E = exp();
    const search = state.groupSearch.trim().toLowerCase();
    const rows = E.groups.filter(function (group) {
      if (state.stepFilter !== "all" && String(group.step) !== state.stepFilter) return false;
      if (state.typeFilter !== "all" && !group.anomaly_types.includes(state.typeFilter)) return false;
      if (!search) return true;
      return [
        group.group_id, group.step, group.prompt_ids.join(" "),
        group.case_labels.join(" "), group.anomaly_types.join(" ")
      ].join(" ").toLowerCase().includes(search);
    });
    const rank = { critical: 3, attention: 2, review: 1, normal: 0 };
    rows.sort(function (a, b) {
      if (state.groupSort === "advantage") return b.total_abs_advantage - a.total_abs_advantage || a.step - b.step;
      if (state.groupSort === "step") return a.step - b.step || a.group_id.localeCompare(b.group_id);
      if (state.groupSort === "success") return a.task_success_count - b.task_success_count || a.step - b.step;
      return (rank[b.severity] - rank[a.severity]) || (Number(b.all_wrong_aux_variance) - Number(a.all_wrong_aux_variance)) || (b.total_abs_advantage - a.total_abs_advantage) || (a.step - b.step);
    });
    return rows;
  }

  function renderGroups(fullRebuild) {
    const E = exp();
    if (fullRebuild) {
      const stepSelect = byId("group-step");
      clear(stepSelect);
      const allOption = node("option", "", "All steps"); allOption.value = "all"; stepSelect.appendChild(allOption);
      E.steps.forEach(function (step) {
        const option = node("option", "", "Step " + step.step + " · " + step.group_count + " groups");
        option.value = String(step.step); stepSelect.appendChild(option);
      });
      const typeSet = new Set();
      E.groups.forEach(function (group) { group.anomaly_types.forEach(function (type) { typeSet.add(type); }); });
      const typeSelect = byId("group-type");
      clear(typeSelect);
      const allType = node("option", "", "All observable signals"); allType.value = "all"; typeSelect.appendChild(allType);
      Array.from(typeSet).sort().forEach(function (type) {
        const option = node("option", "", typeLabel(type)); option.value = type; typeSelect.appendChild(option);
      });
      state.groupSearch = ""; state.stepFilter = "all"; state.typeFilter = "all"; state.groupSort = "severity"; state.groupPage = 0;
    }
    byId("group-search").value = state.groupSearch;
    byId("group-step").value = state.stepFilter;
    byId("group-type").value = state.typeFilter;
    byId("group-sort").value = state.groupSort;
    byId("group-pagesize").value = String(state.pageSize);
    byId("groups-scope").textContent = (E.groups_truncated
      ? "Detail bound active: " + E.groups_displayed + " of " + E.groups_total + " groups are embedded. "
      : "All " + E.groups_total + " reliable groups are embedded. ") + E.groups_selection;
    const rows = groupRows();
    const pages = Math.max(1, Math.ceil(rows.length / state.pageSize));
    if (state.groupPage >= pages) state.groupPage = pages - 1;
    const start = state.groupPage * state.pageSize;
    const pageRows = rows.slice(start, start + state.pageSize);
    const tbody = byId("group-table-body"); clear(tbody);
    if (!pageRows.length) {
      const tr = node("tr"); const td = node("td", "table-empty", "No embedded group matches these filters. Clear filters or inspect the scope note above.");
      td.colSpan = 9; tr.appendChild(td); tbody.appendChild(tr);
    }
    pageRows.forEach(function (group) {
      const tr = node("tr", "group-row" + (group.key === state.selectedGroup ? " selected" : ""));
      tr.tabIndex = 0;
      tr.appendChild(node("td", "num", group.step));
      const idCell = node("td");
      idCell.appendChild(node("div", "mono break strong", group.group_id));
      if (group.case_labels.length) idCell.appendChild(node("div", "badge-row", group.case_labels.join(" / ")));
      tr.appendChild(idCell);
      const signalCell = node("td");
      const signals = node("div", "badge-row");
      if (!group.anomaly_types.length) signals.appendChild(badge("no configured signal", "good"));
      group.anomaly_types.slice(0, 3).forEach(function (type) { signals.appendChild(badge(typeLabel(type), toneFor(group.severity))); });
      if (group.anomaly_types.length > 3) signals.appendChild(badge("+" + (group.anomaly_types.length - 3) + " more", "neutral"));
      signalCell.appendChild(signals); tr.appendChild(signalCell);
      tr.appendChild(node("td", "num", group.observed_records + "/" + (group.declared_group_size === null ? "N/A" : group.declared_group_size)));
      tr.appendChild(node("td", "num", group.task_success_count + "/" + group.observed_records));
      tr.appendChild(node("td", "num", fmt(group.mean_total_reward)));
      tr.appendChild(node("td", "num", fmt(group.total_abs_advantage)));
      tr.appendChild(node("td", "", group.audit_status || "unavailable"));
      const actionCell = node("td");
      const inspect = node("button", "btn small-btn primary", "Inspect");
      inspect.addEventListener("click", function (event) { event.stopPropagation(); inspectGroup(group.key); });
      actionCell.appendChild(inspect); tr.appendChild(actionCell);
      function open() { inspectGroup(group.key); }
      tr.addEventListener("click", open);
      tr.addEventListener("keydown", function (event) {
        if (event.key === "Enter" || event.key === " ") { event.preventDefault(); open(); }
      });
      tbody.appendChild(tr);
    });
    byId("group-filter-summary").textContent = rows.length.toLocaleString("en-US") + " matched of " + E.groups_displayed.toLocaleString("en-US") + " embedded groups · " + E.groups_total.toLocaleString("en-US") + " total reliable groups";
    pager(byId("group-pager"), rows.length, state.groupPage, state.pageSize, function (page) {
      state.groupPage = page; renderGroups();
    });
    renderGroupDetail();
  }

  function inspectGroup(key) {
    state.selectedGroup = key;
    renderGroups();
    const target = byId("group-detail");
    if (target && target.scrollIntoView) target.scrollIntoView({ block: "nearest" });
  }

  function candidateCard(candidate, tolerance) {
    const card = node("article", "candidate" + (candidate.confirmed_inconsistent ? " confirmed" : ""));
    const head = node("div", "candidate-head");
    const title = node("div");
    title.appendChild(node("span", "mono strong", candidate.completion_id));
    const badges = node("div", "badge-row");
    if (candidate.confirmed_inconsistent) badges.appendChild(badge("CONFIRMED DEVIATION", "bad"));
    if (candidate.logged_advantage === null) badges.appendChild(badge("logged advantage missing", "warn"));
    if (candidate.eval_success === false) badges.appendChild(badge("held-out failure", "bad"));
    if (candidate.eval_success === true) badges.appendChild(badge("held-out success", "good"));
    if (candidate.truncated) badges.appendChild(badge("truncated", "warn"));
    title.appendChild(badges);
    head.appendChild(title);
    card.appendChild(head);
    const metrics = node("div", "candidate-metrics");
    [
      ["Task reward", fmt(candidate.task_reward)], ["Aux components", String(Object.keys(candidate.aux_rewards).length)],
      ["Total reward", fmt(candidate.total_reward)], ["Logged advantage", fmt(candidate.logged_advantage)],
      ["Recomputed advantage", fmt(candidate.recomputed_advantage)], ["Abs deviation", fmt(candidate.deviation, "sci")],
      ["Source line", fmt(candidate.source_line, "int")], ["Completion tokens", fmt(candidate.completion_tokens, "int")]
    ].forEach(function (entry) {
      const cell = node("div", "metric-mini");
      cell.appendChild(node("div", "label", entry[0]));
      cell.appendChild(node("div", "value", entry[1]));
      metrics.appendChild(cell);
    });
    card.appendChild(metrics);
    const aux = node("div", "meta-grid");
    const auxNames = Object.keys(candidate.aux_rewards).sort();
    if (auxNames.length) {
      auxNames.forEach(function (name) {
        const cell = node("div");
        cell.appendChild(node("span", "label", name + ": "));
        cell.appendChild(node("span", "mono", fmt(candidate.aux_rewards[name])));
        aux.appendChild(cell);
      });
    } else {
      const cell = node("div"); cell.appendChild(node("span", "label", "Auxiliary components: ")); cell.appendChild(node("span", "", "none")); aux.appendChild(cell);
    }
    [
      ["Action type", candidate.action_type], ["Error tag", candidate.error_tag],
      ["Native source", (candidate.native_file || "N/A") + (candidate.native_row === null ? "" : " · row " + candidate.native_row)],
      ["Tolerance", fmt(tolerance)], ["Text policy", candidate.text_policy], ["Eval label", candidate.eval_success === null ? "unavailable" : String(candidate.eval_success)]
    ].forEach(function (entry) {
      const cell = node("div");
      cell.appendChild(node("span", "label", entry[0] + ": "));
      cell.appendChild(node("span", "", entry[1]));
      aux.appendChild(cell);
    });
    card.appendChild(aux);
    if (candidate.text_hidden) {
      card.appendChild(node("div", "privacy-note", "Prompt and completion are hidden by default. This report did not embed raw response text for this row. Regenerate with an explicit sanitized-sample selection to inspect bounded, lightly redacted excerpts."));
    } else {
      const promptBlock = node("div", "text-block");
      const promptHead = node("div", "text-label"); promptHead.appendChild(node("span", "", "Prompt excerpt · sanitized")); promptHead.appendChild(node("span", "", candidate.text_policy));
      promptBlock.appendChild(promptHead);
      const prompt = node("pre", "text-box", candidate.prompt || "[empty]"); promptBlock.appendChild(prompt); card.appendChild(promptBlock);
      const completionBlock = node("div", "text-block");
      const completionHead = node("div", "text-label"); completionHead.appendChild(node("span", "", "Candidate response · sanitized")); completionHead.appendChild(node("span", "", "bounded display"));
      completionBlock.appendChild(completionHead);
      const completion = node("pre", "text-box", candidate.completion || "[empty]"); completionBlock.appendChild(completion); card.appendChild(completionBlock);
    }
    return card;
  }

  function renderGroupDetail() {
    const E = exp(), host = byId("group-detail");
    clear(host);
    const group = E.groups.find(function (item) { return item.key === state.selectedGroup; });
    if (!group) { host.hidden = true; return; }
    host.hidden = false;
    const head = node("div", "detail-head");
    const title = node("div");
    title.appendChild(node("div", "eyebrow", "Step " + group.step + " · " + group.candidates_total + " rows · source lines " + (group.source_lines.length ? group.source_lines.join(", ") + (group.source_lines_truncated ? " …" : "") : "N/A")));
    title.appendChild(node("h3", "detail-title", group.group_id));
    const badges = node("div", "badge-row");
    group.case_labels.forEach(function (label) { badges.appendChild(badge(label, "brand")); });
    group.anomaly_types.forEach(function (type) { badges.appendChild(badge(typeLabel(type), toneFor(group.severity))); });
    if (!group.anomaly_types.length) badges.appendChild(badge("no configured signal", "good"));
    title.appendChild(badges);
    head.appendChild(title);
    const close = node("button", "btn small-btn", "Close detail · Esc");
    close.addEventListener("click", function () { state.selectedGroup = null; renderGroups(); });
    head.appendChild(close); host.appendChild(head);
    const contract = node("div", "kv-table mt");
    contract.appendChild(kvRow("Observed / declared", group.observed_records + " / " + (group.declared_group_size === null ? "N/A" : group.declared_group_size)));
    contract.appendChild(kvRow("Task successes", group.task_success_count + " / " + group.observed_records));
    contract.appendChild(kvRow("Mean total reward · std", fmt(group.mean_total_reward) + " · " + fmt(group.total_reward_std)));
    contract.appendChild(kvRow("Auxiliary reward std", fmt(group.aux_reward_std)));
    contract.appendChild(kvRow("Normalization", group.normalization + " · denominator std " + fmt(group.denominator_std) + " · epsilon " + E.config.eps + " · ddof " + E.config.std_ddof));
    contract.appendChild(kvRow("Total absolute advantage", fmt(group.total_abs_advantage)));
    contract.appendChild(kvRow("Positive advantages without task success", String(group.positive_advantage_without_success)));
    contract.appendChild(kvRow("Audit group status", (group.audit_status || "unavailable") + (group.audit_reason ? " · " + group.audit_reason : "")));
    if (group.source_lines_truncated) contract.appendChild(kvRow("Source line bound", "Displayed " + group.source_lines.length + " of " + group.source_lines_total));
    host.appendChild(contract);
    if (group.candidates_truncated) {
      host.appendChild(node("div", "notice warning mt", "Candidate detail bound active: displaying " + group.candidates_displayed + " of " + group.candidates_total + " rows for this group. Group-level aggregates still cover all observed rows."));
    }
    const list = node("div", "candidate-list");
    group.candidates.forEach(function (candidate) { list.appendChild(candidateCard(candidate, E.config.tolerance)); });
    host.appendChild(list);
  }

  function renderBehavior() {
    const E = exp(), B = E.behavior;
    const flags = byId("behavior-flags"); clear(flags);
    if (!B.flags.length) flags.appendChild(node("div", "notice good", "No configured log-behavior alert was triggered."));
    B.flags.forEach(function (flag) {
      flags.appendChild(node("div", "notice " + (flag.severity === "warning" ? "warning" : ""), flag.code + ": " + flag.text));
    });
    const cards = byId("behavior-cards"); clear(cards);
    cards.appendChild(metricCard("Task pass rate", fmt(E.overview.start_task_pass_rate, "rate") + " → " + fmt(E.overview.end_task_pass_rate, "rate"), "First → last step · change " + fmt(E.overview.task_pass_rate_delta, "rate")));
    cards.appendChild(metricCard("Held-out eval labels", fmt(E.overview.eval_label_coverage, "rate"), B.held_out_available ? "Observed labeled rows only" : "Held-out degradation unavailable"));
    const actionDrifts = B.drift.drifted_actions || [];
    cards.appendChild(metricCard("Drifted action categories", String(actionDrifts.length), actionDrifts.length ? actionDrifts.map(function (item) { return item.name; }).join(", ") : "Threshold not crossed"));
    const errorDrifts = B.drift.drifted_error_tags || [];
    cards.appendChild(metricCard("Drifted error tags", String(errorDrifts.length), errorDrifts.length ? errorDrifts.map(function (item) { return item.name; }).join(", ") : "Threshold not crossed"));
    lineChart(byId("behavior-chart"), [
      { name: "Task pass rate", points: E.steps.map(function (step) { return { step: step.step, value: step.task_pass_rate }; }) },
      { name: "Held-out eval success", points: E.steps.map(function (step) { return { step: step.step, value: step.eval_success_rate }; }) }
    ], {
      aria: "Task pass rate and held-out eval success by step", yLabel: "rate", xLabel: "step", mode: "rate",
      empty: "No task or held-out behavior rate is available."
    });
    function driftTable(host, rows, title) {
      clear(host);
      const table = node("table");
      table.appendChild(node("caption", "", title + " · observed category rates"));
      const head = node("thead"), hr = node("tr");
      ["Category", "Start", "End", "Delta", "Direction", "Min", "Max"].forEach(function (label, index) { hr.appendChild(node("th", index ? "num" : "", label)); });
      head.appendChild(hr); table.appendChild(head);
      const body = node("tbody");
      if (!rows || !rows.length) {
        const tr = node("tr"), td = node("td", "table-empty", "No categories observed."); td.colSpan = 7; tr.appendChild(td); body.appendChild(tr);
      } else {
        rows.forEach(function (row) {
          const tr = node("tr");
          tr.appendChild(node("td", "mono break", row.name));
          [row.start_rate, row.end_rate, row.delta, row.direction, row.min_rate, row.max_rate].forEach(function (value, index) {
            tr.appendChild(node("td", index ? "num" : "", index === 3 ? String(value) : fmt(value, "rate")));
          });
          body.appendChild(tr);
        });
      }
      table.appendChild(body); host.appendChild(table);
    }
    driftTable(byId("behavior-action-drift"), B.drift.action_trends, "Action categories");
    driftTable(byId("behavior-error-drift"), B.drift.error_tag_trends, "Error tags");
    const telemetryBody = byId("behavior-telemetry-body"); clear(telemetryBody);
    (B.training_telemetry.trends || []).forEach(function (trend) {
      const tr = node("tr");
      tr.appendChild(node("td", "mono", trend.metric));
      tr.appendChild(node("td", "", trend.available ? "available" : "unobserved"));
      tr.appendChild(node("td", "num", fmt(trend.start_value)));
      tr.appendChild(node("td", "num", fmt(trend.end_value)));
      tr.appendChild(node("td", "num", fmt(trend.delta)));
      tr.appendChild(node("td", "num", fmt(trend.observed_points, "int")));
      telemetryBody.appendChild(tr);
    });
    const pageSize = 50, pages = Math.max(1, Math.ceil(E.steps.length / pageSize));
    if (state.behaviorPage >= pages) state.behaviorPage = pages - 1;
    const start = state.behaviorPage * pageSize, tbody = byId("behavior-steps-body"); clear(tbody);
    E.steps.slice(start, start + pageSize).forEach(function (step) {
      const tr = node("tr");
      [step.step, step.task_pass_rate, step.eval_success_rate, step.mean_total_reward, step.mean_completion_tokens].forEach(function (value, index) {
        tr.appendChild(node("td", "num", fmt(value, index === 1 || index === 2 ? "rate" : (index === 0 ? "int" : "number"))));
      });
      tr.appendChild(node("td", "", step.primary_action === null ? "N/A" : step.primary_action));
      tr.appendChild(node("td", "", step.primary_error_tag === null ? "N/A" : step.primary_error_tag));
      tbody.appendChild(tr);
    });
    pager(byId("behavior-pager"), E.steps.length, state.behaviorPage, pageSize, function (page) {
      state.behaviorPage = page; renderBehavior();
    });
  }

  function renderIntegrity() {
    const E = exp(), I = E.integrity, P = I.provenance, A = E.audit;
    const cards = byId("integrity-cards"); clear(cards);
    cards.appendChild(metricCard("Audit verdict", A.verdict, "Overall passed: " + fmt(A.passed)));
    cards.appendChild(metricCard("Record coverage", fmt(A.record_coverage, "rate"), A.compared_records + " / " + A.total_records + " rows compared"));
    cards.appendChild(metricCard("Group coverage", A.compared_groups + " / " + A.total_groups, A.within_tolerance_groups + " within tolerance"));
    cards.appendChild(metricCard("Confirmed outside tolerance", fmt(A.groups_outside_tolerance, "int"), A.groups_missing_logged_advantage + " group(s) missing evidence · " + A.groups_with_mixed_evidence + " mixed"));
    cards.appendChild(metricCard("Max absolute deviation", fmt(A.max_abs_deviation, "sci"), "Tolerance " + E.config.tolerance));
    cards.appendChild(metricCard("Source schedule verified", fmt(I.metadata_schedule_verified), "From rollout metadata"));
    cards.appendChild(metricCard("Source content complete", fmt(I.metadata_content_complete), "None means unknown/undeclared"));
    cards.appendChild(metricCard("Audit unavailable", fmt(A.available), A.reason || "No unavailable reason"));
    const provenance = byId("integrity-provenance"); clear(provenance);
    if (!P) {
      provenance.appendChild(node("div", "notice", "No conversion report was supplied. The workbench does not infer count/digest integrity from absence; native metadata status above remains visible."));
    } else {
      const table = node("div", "kv-table");
      table.appendChild(kvRow("Schedule verified", fmt(P.schedule_verified)));
      table.appendChild(kvRow("Content complete", fmt(P.content_complete)));
      table.appendChild(kvRow("Provenance verified", fmt(P.provenance_verified)));
      table.appendChild(kvRow("Integrity status", P.integrity_status));
      table.appendChild(kvRow("Expected / observed records", fmt(P.expected_records, "int") + " / " + fmt(P.observed_records, "int")));
      table.appendChild(kvRow("Content checks", P.checks_displayed + " displayed of " + P.checks_total));
      provenance.appendChild(table);
      if (P.checks.length) {
        const wrap = node("details", "mt"); wrap.appendChild(node("summary", "", "Manifest checks"));
        const content = node("div", "detail-content");
        const checkTable = node("table"), head = node("thead"), trh = node("tr");
        trh.appendChild(node("th", "", "Check")); trh.appendChild(node("th", "", "Matched"));
        head.appendChild(trh); checkTable.appendChild(head);
        const body = node("tbody");
        P.checks.forEach(function (check) {
          const tr = node("tr"); tr.appendChild(node("td", "mono break", check.check)); tr.appendChild(node("td", "", fmt(check.matched)));
          body.appendChild(tr);
        });
        checkTable.appendChild(body); content.appendChild(checkTable); wrap.appendChild(content); provenance.appendChild(wrap);
      }
    }
    const warnings = byId("integrity-warnings"); clear(warnings);
    if (!E.warnings.length) warnings.appendChild(node("div", "notice good", "No diagnostic warning was emitted."));
    E.warnings.forEach(function (warning) {
      const box = node("div", "notice " + (warning.severity === "error" ? "critical" : warning.severity === "warning" ? "warning" : ""));
      box.appendChild(node("div", "strong", warning.title + " · " + warning.code));
      box.appendChild(node("div", "small", warning.detail));
      warnings.appendChild(box);
    });
    const issuesBody = byId("integrity-issues-body"); clear(issuesBody);
    if (!I.issues.length) {
      const tr = node("tr"), td = node("td", "table-empty", "No data-quality limitations were reported."); td.colSpan = 4; tr.appendChild(td); issuesBody.appendChild(tr);
    }
    I.issues.forEach(function (issue) {
      const tr = node("tr");
      tr.appendChild(node("td", "", issue.severity));
      tr.appendChild(node("td", "mono", issue.code));
      tr.appendChild(node("td", "break", issue.detail));
      tr.appendChild(node("td", "small", issue.source_lines_total ? issue.source_lines.join(", ") + (issue.source_lines_truncated ? " … (" + issue.source_lines.length + "/" + issue.source_lines_total + " shown)" : "") : "N/A"));
      issuesBody.appendChild(tr);
    });
  }

  function renderCompare() {
    const C = DATA.comparison, note = byId("comparison-note");
    clear(note);
    if (!C.available) {
      note.appendChild(node("div", "notice warning", C.missing_reason));
      empty(byId("compare-chart"), "Comparison requires at least two experiments.");
      clear(byId("compare-table-body"));
      return;
    }
    if (C.scope_warning) note.appendChild(node("div", "notice warning", C.scope_warning));
    const numeric = C.metrics.filter(function (metric) { return metric.numeric; });
    const select = byId("compare-metric"); clear(select);
    numeric.forEach(function (metric) {
      const option = node("option", "", metric.label); option.value = metric.id; select.appendChild(option);
    });
    if (!numeric.some(function (metric) { return metric.id === state.compareMetric; })) {
      const preferred = numeric.find(function (metric) { return metric.id === "task_pass_rate"; });
      state.compareMetric = preferred ? preferred.id : (numeric[0] ? numeric[0].id : null);
    }
    if (state.compareMetric) select.value = state.compareMetric;
    const metric = numeric.find(function (item) { return item.id === state.compareMetric; });
    if (metric) {
      barChart(byId("compare-chart"), metric.values.map(function (cell) {
        return { label: cell.experiment_label, short: cell.experiment_label.slice(0, 16), value: cell.value, display: cell.display, alt: true };
      }), { aria: "Cross-experiment comparison: " + metric.label, xLabel: "experiment", yLabel: metric.label, mode: metric.unit === "rate" ? "rate" : (metric.unit === "integer" ? "int" : "number"), empty: "No comparable values for this metric." });
    }
    const E = DATA.experiments;
    const table = byId("compare-table"); clear(table);
    const head = node("thead"), headRow = node("tr");
    headRow.appendChild(node("th", "", "Metric"));
    E.forEach(function (item) { headRow.appendChild(node("th", "num", item.label)); });
    head.appendChild(headRow); table.appendChild(head);
    const body = node("tbody");
    C.metrics.forEach(function (row) {
      const tr = node("tr"); tr.appendChild(node("td", "", row.label));
      row.values.forEach(function (cell) {
        const td = node("td", "num");
        td.appendChild(node("div", "", cell.display));
        if (cell.delta_display) td.appendChild(node("div", "tiny faint", "Δ vs first " + cell.delta_display));
        tr.appendChild(td);
      });
      body.appendChild(tr);
    });
    table.appendChild(body);
  }

  function policySide(side) {
    if (!side) return "N/A";
    return (side.correct ? "correct" : "incorrect") + " · " + side.action + " · " + side.error + " · line " + fmt(side.source_line, "int");
  }

  function renderPolicy() {
    const P = DATA.policy_comparison, host = byId("policy-content"); clear(host);
    if (!P.available) {
      host.appendChild(node("div", "notice warning", P.missing_reason));
      host.appendChild(node("div", "panel mt", "Real V4 transition matrices are only shown from a supplied observed policy report. This report does not guess missing transitions or reuse synthetic examples as real policy evidence."));
      return;
    }
    const badgeRow = node("div", "badge-row");
    badgeRow.appendChild(badge("Observed V4 policy artifact", "brand"));
    badgeRow.appendChild(badge(P.source_name, "neutral"));
    badgeRow.appendChild(badge(P.baseline_name + " → " + P.candidate_name, "info"));
    host.appendChild(badgeRow);
    const note = node("div", "notice mt", P.scope_note || "Policy comparison scope note unavailable.");
    host.appendChild(note);
    const overall = P.overall;
    const cards = node("div", "grid grid-4 mt");
    cards.appendChild(metricCard("Matched pairs", fmt(overall.pairs, "int"), P.coverage ? fmt(P.coverage.matched_pairs, "int") + " paired records" : "See coverage"));
    cards.appendChild(metricCard("Baseline correct", fmt(overall.baseline_correct, "int"), fmt(overall.baseline_accuracy, "rate") + " accuracy"));
    cards.appendChild(metricCard("Candidate correct", fmt(overall.candidate_correct, "int"), fmt(overall.candidate_accuracy, "rate") + " accuracy"));
    cards.appendChild(metricCard("Accuracy change", fmt(overall.delta_pp) + " pp", "Candidate − baseline, backend-computed"));
    cards.appendChild(metricCard("Correct → wrong", fmt(overall.losses, "int"), "Observed policy degradation count"));
    cards.appendChild(metricCard("Wrong → correct", fmt(overall.gains, "int"), "Observed policy improvement count"));
    cards.appendChild(metricCard("Both correct", fmt(overall.both_correct, "int"), "Stable successful outcomes"));
    cards.appendChild(metricCard("Both wrong", fmt(overall.both_wrong, "int"), "Stable unsuccessful outcomes"));
    host.appendChild(cards);
    if (P.interval) {
      const interval = P.interval;
      const intervalText = "Reported interval: " + fmt(interval.lower_pp) + " pp to " + fmt(interval.upper_pp) + " pp · level " + fmt(interval.level) + " · starts " + fmt(interval.start_count, "int") + " · " + (interval.method || "method unavailable") + ". " + (interval.scope || "");
      host.appendChild(node("div", "notice mt", intervalText));
    }
    const chartWrap = node("div", "panel mt");
    const heading = node("div", "panel-title-row"); const titleBox = node("div");
    titleBox.appendChild(node("h3", "", "Correct → wrong candidate actions"));
    titleBox.appendChild(node("p", "", "Backend-supplied counts from the observed policy report. Equivalent transition matrix table follows."));
    heading.appendChild(titleBox); chartWrap.appendChild(heading);
    const chart = node("div", "chart"); chartWrap.appendChild(chart);
    const losses = Object.keys(P.loss_action_counts).map(function (key) { return { label: key, short: key, value: P.loss_action_counts[key], display: fmt(P.loss_action_counts[key], "int") }; });
    barChart(chart, losses, { aria: "Correct to wrong actions", xLabel: "candidate action", yLabel: "lost pairs", mode: "int", empty: "No correct-to-wrong action breakdown was supplied." });
    host.appendChild(chartWrap);
    const matrixPanel = node("div", "panel mt");
    matrixPanel.appendChild(node("h3", "", "Action transition matrix · baseline → candidate"));
    const matrixWrap = node("div", "table-wrap mt");
    const matrixTable = node("table", "heat-table");
    const head = node("thead"), hr = node("tr");
    hr.appendChild(node("th", "", "Baseline ↓ / Candidate →"));
    P.action_transition_matrix.actions.forEach(function (action) { hr.appendChild(node("th", "num", action)); });
    head.appendChild(hr); matrixTable.appendChild(head);
    const body = node("tbody");
    P.action_transition_matrix.matrix.forEach(function (row, rowIndex) {
      const tr = node("tr"); tr.appendChild(node("td", "mono", P.action_transition_matrix.actions[rowIndex] || ("row " + rowIndex)));
      row.forEach(function (value) {
        tr.appendChild(node("td", "num" + (value === 0 ? " heat-zero" : ""), fmt(value, "int")));
      });
      body.appendChild(tr);
    });
    matrixTable.appendChild(body); matrixWrap.appendChild(matrixTable); matrixPanel.appendChild(matrixWrap); host.appendChild(matrixPanel);
    function breakdownPanel(title, rows, bodyId) {
      const panel = node("div", "panel mt"); panel.appendChild(node("h3", "", title));
      const wrap = node("div", "table-wrap mt"), table = node("table", "", "");
      const head = node("thead"), trh = node("tr");
      ["Action", "Error", "Count", "Explanation"].forEach(function (label) { trh.appendChild(node("th", label === "Count" ? "num" : "", label)); });
      head.appendChild(trh); table.appendChild(head);
      const body = node("tbody");
      if (!rows.length) {
        const tr = node("tr"), td = node("td", "table-empty", "No rows supplied."); td.colSpan = 4; tr.appendChild(td); body.appendChild(tr);
      }
      rows.forEach(function (row) {
        const tr = node("tr");
        [row.action, row.error, fmt(row.count, "int"), row.explanation || "—"].forEach(function (value, index) {
          tr.appendChild(node("td", index === 2 ? "num" : "break", value));
        });
        body.appendChild(tr);
      });
      table.appendChild(body); wrap.appendChild(table); panel.appendChild(wrap); host.appendChild(panel);
    }
    breakdownPanel("Correct → wrong breakdown", P.loss_breakdown);
    breakdownPanel("Wrong → correct breakdown", P.gain_breakdown);
    if (P.observed.length || P.possible_causes.length || P.unverified_hypotheses.length) {
      const interp = node("div", "panel mt"); interp.appendChild(node("h3", "", "Observed interpretation and unverified hypotheses"));
      const list = node("ul", "reason-list mt");
      P.observed.slice(0, 8).forEach(function (text) { const li = node("li", "reason-item"); li.appendChild(badge("observed", "good")); li.appendChild(node("span", "", text)); list.appendChild(li); });
      P.possible_causes.slice(0, 8).forEach(function (cause) { const li = node("li", "reason-item"); li.appendChild(badge(cause.status || "hypothesis", "warn")); li.appendChild(node("span", "", cause.statement)); list.appendChild(li); });
      P.unverified_hypotheses.slice(0, 8).forEach(function (text) { const li = node("li", "reason-item"); li.appendChild(badge("not verified", "neutral")); li.appendChild(node("span", "", text)); list.appendChild(li); });
      interp.appendChild(list); host.appendChild(interp);
    }
    if (P.warnings.length) {
      const warnPanel = node("div", "panel mt"); warnPanel.appendChild(node("h3", "", "Policy report warnings"));
      P.warnings.forEach(function (warning) { warnPanel.appendChild(node("div", "notice warning mt", warning)); });
      host.appendChild(warnPanel);
    }
    const samplesPanel = node("div", "panel mt");
    samplesPanel.appendChild(node("h3", "", "Representative transition samples"));
    samplesPanel.appendChild(node("p", "small muted", P.samples_displayed + " displayed of " + P.samples_total + " samples · policy " + P.samples_policy + ". Source paths are never embedded."));
    if (!P.samples_displayed) {
      samplesPanel.appendChild(node("div", "notice mt", "Samples were withheld by default or were not present in the policy report. The aggregate transition results above do not depend on samples."));
    } else {
      const list = node("div", "candidate-list");
      P.samples.forEach(function (sample) {
        const card = node("article", "sample-card");
        const head = node("div", "badge-row");
        head.appendChild(badge(sample.transition, "warn")); head.appendChild(badge(sample.dataset, "neutral")); head.appendChild(badge("seed " + sample.seed, "neutral")); head.appendChild(badge(sample.item_id, "neutral"));
        card.appendChild(head);
        const grid = node("div", "sample-card-grid");
        const baseline = node("div", "metric-mini"); baseline.appendChild(node("div", "label", "Baseline")); baseline.appendChild(node("div", "value", policySide(sample.baseline))); grid.appendChild(baseline);
        const candidate = node("div", "metric-mini"); candidate.appendChild(node("div", "label", "Candidate")); candidate.appendChild(node("div", "value", policySide(sample.candidate))); grid.appendChild(candidate);
        card.appendChild(grid); list.appendChild(card);
      });
      samplesPanel.appendChild(list);
    }
    host.appendChild(samplesPanel);
  }

  function renderExperiment() {
    renderOverview();
    renderRewards();
    renderAdvantages();
    renderGroups(true);
    renderBehavior();
    renderIntegrity();
  }

  function wireEvents() {
    document.querySelectorAll(".nav-btn").forEach(function (button) {
      button.addEventListener("click", function () { showSection(button.dataset.section); });
    });
    byId("experiment-select").addEventListener("change", function (event) {
      state.exp = Number(event.target.value);
      state.selectedGroup = null; state.rewardComponent = null; state.rewardPage = 0;
      state.advPage = 0; state.behaviorPage = 0;
      renderExperiment();
    });
    byId("reward-component").addEventListener("change", function (event) {
      state.rewardComponent = event.target.value; state.rewardPage = 0; renderRewards();
    });
    byId("group-search").addEventListener("input", function (event) {
      state.groupSearch = event.target.value; state.groupPage = 0; state.selectedGroup = null; renderGroups();
    });
    byId("group-step").addEventListener("change", function (event) {
      state.stepFilter = event.target.value; state.groupPage = 0; state.selectedGroup = null; renderGroups();
    });
    byId("group-type").addEventListener("change", function (event) {
      state.typeFilter = event.target.value; state.groupPage = 0; state.selectedGroup = null; renderGroups();
    });
    byId("group-sort").addEventListener("change", function (event) {
      state.groupSort = event.target.value; state.groupPage = 0; renderGroups();
    });
    byId("group-pagesize").addEventListener("change", function (event) {
      state.pageSize = Number(event.target.value); state.groupPage = 0; renderGroups();
    });
    byId("compare-metric").addEventListener("change", function (event) {
      state.compareMetric = event.target.value; renderCompare();
    });
    function openShortcuts() {
      const dialog = byId("shortcuts-dialog");
      if (dialog.showModal) { if (!dialog.open) dialog.showModal(); } else { dialog.setAttribute("open", ""); }
    }
    byId("shortcuts-button").addEventListener("click", openShortcuts);
    byId("shortcuts-close").addEventListener("click", function () { byId("shortcuts-dialog").close(); });
    document.addEventListener("keydown", function (event) {
      const target = event.target;
      const editing = target && (target.tagName === "INPUT" || target.tagName === "SELECT" || target.tagName === "TEXTAREA");
      const dialog = byId("shortcuts-dialog");
      if (event.key === "Escape") {
        if (dialog.open) dialog.close();
        if (state.selectedGroup !== null) { state.selectedGroup = null; renderGroups(); }
        return;
      }
      if (editing || dialog.open || event.ctrlKey || event.metaKey) return;
      if (event.key === "?") { event.preventDefault(); openShortcuts(); return; }
      if (event.key === "/") { event.preventDefault(); showSection("groups"); byId("group-search").focus(); return; }
      if (event.key.toLowerCase() === "g") { event.preventDefault(); showSection("groups"); return; }
      if (event.altKey && (event.key === "ArrowRight" || event.key === "ArrowLeft")) {
        event.preventDefault();
        let index = sections.indexOf(state.section);
        index = event.key === "ArrowRight" ? (index + 1) % sections.length : (index - 1 + sections.length) % sections.length;
        showSection(sections[index]);
      }
    });
  }

  renderTop();
  renderExperiment();
  renderCompare();
  renderPolicy();
  wireEvents();
  const initial = window.location.hash ? window.location.hash.slice(1) : "";
  showSection(sections.includes(initial) ? initial : "overview");
  window.__VERIRL_APP__ = { data: DATA, state: state, showSection: showSection, inspectGroup: inspectGroup, renderGroups: renderGroups };
  window.__VERIRL_TIMING__ = {
    startup_ms: Math.round((performance.now() - bootStarted) * 1000) / 1000,
    resource_entries: performance.getEntriesByType("resource").length
  };
  window.__VERIRL_READY__ = true;
})();
'''
