"""Self-contained offline HTML for the V5.3 bounded streaming report."""

from __future__ import annotations

import html
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from verirl.numerics import atomic_write_text, validate_finite_tree
from verirl.path_safety import PathEntries, ensure_safe_output_paths
from verirl.visualization.html import _escape_json_for_script, _hash
from verirl.visualization.sanitize import sanitize_label

CSS = r"""
:root{--bg:#f4f7fb;--panel:#fff;--ink:#172033;--muted:#607089;--line:#dce4ef;--accent:#176b63;--warn:#ad5d00;--bad:#b42318;--good:#176b3a}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 "Segoe UI",Arial,sans-serif}header{background:#14263b;color:#fff;padding:22px 28px}header h1{margin:0;font-size:25px}header p{margin:5px 0 0;color:#c3d3e6}.wrap{max-width:1380px;margin:0 auto;padding:22px}.cards{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px}.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:15px}.card .label{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.04em}.card .value{font-size:23px;font-weight:700;margin-top:4px;overflow-wrap:anywhere}.panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px;margin-top:16px}.controls{display:flex;gap:10px;flex-wrap:wrap;align-items:end}.controls label{display:grid;gap:4px;font-size:12px;color:var(--muted)}input,select,button{font:inherit;padding:8px 10px;border:1px solid #aab8ca;border-radius:6px;background:#fff;color:var(--ink)}button{cursor:pointer}button:focus,input:focus,select:focus{outline:3px solid #8cc8ff;outline-offset:1px}.table-wrap{overflow:auto;margin-top:12px}table{width:100%;border-collapse:collapse;min-width:850px}th,td{padding:9px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}th{font-size:12px;color:var(--muted);background:#f8fafc}td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}.mono{font-family:Consolas,monospace;overflow-wrap:anywhere}.badge{display:inline-block;padding:2px 7px;border-radius:999px;background:#e9f2f1;color:var(--accent);font-size:12px}.badge.critical{background:#fee9e7;color:var(--bad)}.badge.attention{background:#fff2df;color:var(--warn)}.verse{color:var(--muted);font-size:12px}.pager{display:flex;align-items:center;gap:10px;margin-top:10px}.detail h2{overflow-wrap:anywhere}.candidate{border:1px solid var(--line);border-radius:8px;padding:12px;margin-top:10px}.text-box{white-space:pre-wrap;overflow-wrap:anywhere;background:#f8fafc;padding:9px;border-radius:6px;margin-top:6px;max-height:260px;overflow:auto}.privacy-note{color:var(--muted);background:#f8fafc;padding:9px;border-radius:6px}.source{overflow-wrap:anywhere}.error{color:var(--bad);font-weight:700}@media(max-width:900px){.cards{grid-template-columns:repeat(2,minmax(0,1fr))}.wrap{padding:12px}header{padding:18px 14px}.controls label{width:100%}input,select{width:100%}#search{min-width:220px}}@media(max-width:430px){.cards{grid-template-columns:1fr}}
"""

CSS += r"""
.status-verified{color:var(--good);font-weight:700}.status-unknown{color:var(--warn);font-weight:700}.status-failed{color:var(--bad);font-weight:700}.gate-failed{color:var(--bad);font-weight:700}.gate-passed{color:var(--good);font-weight:700}
#integrity-text,#gate-text{overflow-wrap:anywhere}
"""

JS = r"""
(function(){
  "use strict";
  const boot=performance.now();
  try{
    const data=JSON.parse(document.getElementById("verirl-stream-data").textContent);
    const state={page:0,pageSize:25,selected:null};
    const app={data,state};
    window.__VERIRL_APP__=app;
    const byId=(id)=>document.getElementById(id);
    const el=(tag,cls,text)=>{const node=document.createElement(tag);if(cls)node.className=cls;if(text!==undefined&&text!==null)node.textContent=String(text);return node;};
    const fmt=(value,digits)=>{if(value===null||value===undefined)return "N/A";if(typeof value==="number")return Number.isFinite(value)?value.toFixed(digits===undefined?6:digits):"N/A";return String(value);};
    const pct=(value)=>{if(value===null||value===undefined)return "N/A";return (value*100).toFixed(2)+"%";};
    const safeId=(value)=>{if(!value)return "N/A";return String(value).replace(/[^A-Za-z0-9_]/g,"_");};
    byId("report-title").textContent=data.title;
    byId("version-badge").textContent="VeriRL "+data.version+" · streaming";
    byId("source-note").textContent="One logical run · "+data.source.shard_count+" explicit shard(s) · sorted (step, group_id) · every aggregate covers all "+data.total_records.toLocaleString()+" records.";
    const cards=[
      ["Records",data.total_records.toLocaleString()],
      ["Complete groups",data.total_groups.toLocaleString()],
      ["Steps",data.num_steps.toLocaleString()],
      ["Audit verdict",data.audit.verdict],
      ["Mean total reward",fmt(data.mean_total_reward)],
      ["All-wrong aux-variance groups",String(data.group_stats.all_wrong_aux_var_groups)],
      ["Total |advantage|",fmt(data.total_abs_advantage,4)],
      ["Max advantage deviation",fmt(data.audit.max_abs_deviation,3)],
      ["Groups embedded",data.groups_displayed+" / "+data.total_groups],
      ["Named cases truncated",String(data.case_selection.truncated_distinct_groups)],
      ["Integrity status",data.integrity.status]
    ];
    for(const [label,value] of cards){const card=el("div","card");card.appendChild(el("div","label",label));card.appendChild(el("div","value",value));byId("summary-cards").appendChild(card);}
    const dimensions=data.integrity.dimensions||{};
    byId("integrity-text").textContent="Overall integrity: "+data.integrity.status+". Source completeness and observed-row arithmetic are separate. "+Object.entries(dimensions).map(([name,d])=>{const coverage=JSON.stringify(d.coverage||{});return name+"="+d.status+(d.applicable?"":" (not applicable)")+(d.reason_codes&&d.reason_codes.length?" ["+d.reason_codes.join(", ")+"]":"")+" coverage="+coverage;}).join(" · ");
    const integrityBody=byId("integrity-body");
    for(const [name,d] of Object.entries(dimensions)){
      const tr=el("tr");
      tr.appendChild(el("td","mono",name));
      const status=el("td");const statusBadge=el("span","status-"+d.status,d.status);status.appendChild(statusBadge);tr.appendChild(status);
      tr.appendChild(el("td",null,d.applicable?"yes":"no"));
      tr.appendChild(el("td","mono",(d.reason_codes||[]).join(", ")||"—"));
      tr.appendChild(el("td","mono",Object.entries(d.coverage||{}).map(([key,value])=>key+"="+String(value)).join("; ")));
      integrityBody.appendChild(tr);
    }
    const gate=data.gates||{status:"not_requested",exit_code:0,reasons:[],fail_on:null,strict_integrity:false};
    byId("gate-text").textContent=gate.status==="not_requested" ? "CI gate: not requested. This is the compatibility default; inspect audit verdict and integrity status before deciding to accept the run." : "CI gate: "+gate.status.toUpperCase()+" · exit "+gate.exit_code+" · reasons: "+((gate.reasons||[]).join(", ")||"none")+". The report was persisted before returning the gate exit code.";
    byId("gate-text").className="verse "+(gate.status==="failed"?"gate-failed":gate.status==="passed"?"gate-passed":"");
    const sourceList=byId("source-list");
    for(const row of data.source.shards){sourceList.appendChild(el("div","mono",row.order+". "+row.name+" · "+row.records+" records ·"+row.bytes+" bytes"));}
    const search=byId("search"), severity=byId("severity"), pageSize=byId("page-size"), table=byId("group-body");
    function filtered(){
      const query=search.value.trim().toLowerCase();
      return data.groups.filter((g)=>{
        if(severity.value!=="all"&&g.severity!==severity.value)return false;
        if(!query)return true;
        return [g.group_id,(g.prompt_ids||[]).join(" "),(g.case_labels||[]).join(" "),(g.anomaly_types||[]).join(" "),String(g.step)].join(" ").toLowerCase().includes(query);
      });
    }
    function render(){
      const rows=filtered();state.pageSize=Number(pageSize.value);const pages=Math.max(1,Math.ceil(rows.length/state.pageSize));state.page=Math.min(state.page,pages-1);const start=state.page*state.pageSize;const pageRows=rows.slice(start,start+state.pageSize);
      table.replaceChildren();
      byId("filter-summary").textContent="Showing "+pageRows.length+" of "+rows.length+" matching detail groups; "+data.total_groups.toLocaleString()+" groups were aggregated.";
      for(const g of pageRows){
        const tr=el("tr");
        tr.appendChild(el("td",null,g.step));
        const group=el("td",null);group.appendChild(el("div","mono",g.group_id));if(g.case_labels.length)group.appendChild(el("div","verse",g.case_labels.join(" / ")));tr.appendChild(group);
        const badge=el("span","badge "+g.severity,g.severity);const signal=el("td");signal.appendChild(badge);signal.appendChild(el("div","verse",g.anomaly_types.join(", ")));tr.appendChild(signal);
        tr.appendChild(el("td","num",g.observed_records));
        tr.appendChild(el("td","num",g.task_success_count===null?"N/A":g.task_success_count));
        tr.appendChild(el("td","num",fmt(g.mean_total_reward,5)));
        tr.appendChild(el("td","num",fmt(g.total_abs_advantage,5)));
        const action=el("td");const button=el("button",null,g.case_labels.length?"Inspect "+g.case_labels.join(" / ")+" · "+g.group_id:"Inspect "+g.group_id);button.type="button";button.addEventListener("click",()=>openGroup(g));action.appendChild(button);tr.appendChild(action);table.appendChild(tr);
      }
      byId("page-info").textContent="Page "+(state.page+1)+" / "+pages;
      byId("previous").disabled=state.page===0;byId("next").disabled=state.page>=pages-1;
    }
    function openGroup(g){
      state.selected=g.key;byId("detail-title").textContent="Step "+g.step+" · "+g.group_id;
      byId("detail-summary").textContent="Observed "+g.observed_records+" rows · declared group size "+String(g.declared_group_size)+" · task successes "+String(g.task_success_count)+" · audit "+g.audit_status+" · normalization "+g.normalization+" · separator std "+fmt(g.denominator_std);
      byId("detail-signals").textContent="Signals: "+(g.anomaly_types.join(", ")||"none")+". Source lines: "+g.source_lines.join(", ")+(g.source_lines_truncated?" (bounded; total "+g.source_lines_total+")":"");
      byId("audit-reason").textContent=g.audit_reason||"No audit issue message.";
      const body=byId("candidate-body");body.replaceChildren();
      for(const c of g.candidates){
        const card=el("article","candidate");card.appendChild(el("h3",null,"Candidate "+c.completion_id+" · source "+String(c.source_file||"")+" line "+String(c.source_line)));
        const numbers=el("div","mono","task="+fmt(c.task_reward)+" · total="+fmt(c.total_reward)+" · logged="+fmt(c.logged_advantage)+" · recomputed="+fmt(c.recomputed_advantage)+" · |deviation|="+fmt(c.deviation,3));
        card.appendChild(numbers);card.appendChild(el("div","verse","tokens "+String(c.completion_tokens)+" · action "+String(c.action_type)+" · error "+String(c.error_tag)+" · internal rewards "+JSON.stringify(c.aux_rewards)));
        if(c.text_hidden){card.appendChild(el("div","privacy-note","Prompt and completion text are hidden by default. This report contains no CSS-hidden raw answer text."));}
        else{card.appendChild(el("div","label","Sanitized prompt excerpt — best-effort redaction, review before sharing"));card.appendChild(el("pre","text-box",c.prompt));card.appendChild(el("div","label","Sanitized completion excerpt — best-effort redaction"));card.appendChild(el("pre","text-box",c.completion));}
        body.appendChild(card);
      }
      byId("group-detail").hidden=false;byId("group-detail").scrollIntoView({block:"start"});
    }
    byId("close-detail").addEventListener("click",()=>{byId("group-detail").hidden=true;state.selected=null;});
    search.addEventListener("input",()=>{state.page=0;render();});severity.addEventListener("change",()=>{state.page=0;render();});pageSize.addEventListener("change",()=>{state.page=0;render();});
    byId("previous").addEventListener("click",()=>{state.page=Math.max(0,state.page-1);render();});byId("next").addEventListener("click",()=>{state.page+=1;render();});
    document.addEventListener("keydown",(event)=>{if(event.key==="Escape"){byId("group-detail").hidden=true;state.selected=null;}});
    render();
    window.__VERIRL_TIMING__={startup_ms:Math.max(0.001,performance.now()-boot)};
    window.__VERIRL_READY__=true;
  }catch(error){window.__VERIRL_BOOT_ERROR__=String(error&&error.stack||error);}
})();
"""

BODY = r"""
<header><h1 id="report-title">VeriRL Streaming Diagnostics</h1><p id="source-note"></p><p><span class="badge" id="version-badge"></span></p></header>
<div class="wrap">
  <div id="summary-cards" class="cards"></div>
  <section class="panel"><h2>Groups and anomaly locator</h2><div class="controls"><label>Search groups, prompts, labels, signals<input id="search" type="search" placeholder="group id, prompt, case label, signal"></label><label>Severity<select id="severity"><option value="all">All</option><option value="critical">Critical</option><option value="attention">Attention</option><option value="review">Review</option><option value="normal">Normal</option></select></label><label>Page size<select id="page-size"><option>10</option><option selected>25</option><option>50</option></select></label></div><div id="filter-summary" class="verse"></div><div class="table-wrap"><table><thead><tr><th class="num">Step</th><th>Group</th><th>Observed signals</th><th class="num">Rows</th><th class="num">Task success</th><th class="num">Mean total</th><th class="num">Σ |advantage|</th><th>Inspect</th></tr></thead><tbody id="group-body"></tbody></table></div><div class="pager"><button id="previous" type="button">Previous</button><span id="page-info"></span><button id="next" type="button">Next</button></div></section>
  <section id="group-detail" class="panel detail" hidden><div class="controls"><h2 id="detail-title"></h2><button id="close-detail" type="button">Close detail · Esc</button></div><p id="detail-summary" class="verse"></p><p id="detail-signals" class="verse"></p><p id="audit-reason" class="verse"></p><div id="candidate-body"></div></section>
  <section class="panel"><h2>Integrity and evidence</h2><p id="gate-text" class="verse"></p><p id="integrity-text"></p><div class="table-wrap"><table><thead><tr><th>Dimension</th><th>Status</th><th>Applicable</th><th>Reason codes</th><th>Evidence coverage</th></tr></thead><tbody id="integrity-body"></tbody></table></div><h3>Explicit input shards</h3><div id="source-list"></div><p class="verse">Aggregates cover all rows. This report embeds only explicitly bounded group/candidate detail. Scalar advantages are not gradients, token losses, intent, or reward-hacking proof.</p></section>
</div>
"""


def render_stream_html(data: Mapping[str, Any]) -> str:
    """Return a self-contained offline HTML document for a stream model."""
    validate_finite_tree(data, context="streaming report")
    payload = _escape_json_for_script(data)
    title = html.escape(
        sanitize_label(data.get("title", "VeriRL Streaming Diagnostics")), quote=True
    )
    csp = (
        "default-src 'none'; "
        f"style-src 'sha256-{_hash(CSS)}'; script-src 'sha256-{_hash(JS)}'; "
        "img-src data:; connect-src 'none'; font-src 'none'; media-src 'none'; "
        "object-src 'none'; frame-src 'none'; worker-src 'none'; manifest-src 'none'; "
        "base-uri 'none'; form-action 'none'"
    )
    document = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="referrer" content="no-referrer"><meta http-equiv="Content-Security-Policy" content="__CSP__"><title>__TITLE__</title><style>__CSS__</style></head>
<body>__BODY__<script id="verirl-stream-data" type="application/json">__DATA__</script><script>__JS__</script></body></html>
"""
    for marker, value in {
        "__CSP__": html.escape(csp, quote=True),
        "__TITLE__": title,
        "__CSS__": CSS,
        "__BODY__": BODY,
        "__DATA__": payload,
        "__JS__": JS,
    }.items():
        document = document.replace(marker, value)
    return document


def export_stream_report(
    data: Mapping[str, Any],
    output_path: str | Path,
    *,
    json_path: str | Path | None = None,
    protected_inputs: PathEntries | None = None,
) -> Path:
    """Validate, preflight and atomically write the HTML and optional JSON."""
    try:
        ensure_safe_output_paths(protected_inputs, {"--out": output_path, "--json": json_path})
    except (ValueError, TypeError):
        raise ValueError(
            "unsafe streaming output path: --out or --json conflicts with a protected "
            "input or another output; no files were written."
        ) from None
    document = render_stream_html(data)
    json_text = None
    if json_path is not None:
        validate_finite_tree(data, context="streaming JSON")
        json_text = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    try:
        if json_path is not None and json_text is not None:
            atomic_write_text(json_path, json_text)
        atomic_write_text(output_path, document)
    except OSError:
        raise OSError("Unable to write the streaming report output.") from None
    return Path(output_path)
