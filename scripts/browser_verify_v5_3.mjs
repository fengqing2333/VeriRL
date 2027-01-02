#!/usr/bin/env node
/** Real offline Chrome verification for the V5.3 streaming report. */
import { spawn } from "node:child_process";
import fs from "node:fs";
import fsp from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import process from "node:process";
import { pathToFileURL } from "node:url";

function parseArgs() {
  const args = {};
  for (let i = 2; i < process.argv.length; i += 1) {
    const key = process.argv[i];
    if (!key.startsWith("--")) throw new Error(`Unexpected argument: ${key}`);
    const value = process.argv[i + 1];
    if (value === undefined || value.startsWith("--")) args[key.slice(2)] = true;
    else { args[key.slice(2)] = value; i += 1; }
  }
  return args;
}
const args = parseArgs();
if (!args.html || !args.report) {
  console.error("Usage: node scripts/browser_verify_v5_3.mjs --html report.html --report browser.json [--expected-json model.json] [--screenshots prefix] [--marker literal]");
  process.exit(2);
}
const chrome = args.chrome || "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const htmlPath = path.resolve(args.html);
const reportPath = path.resolve(args.report);
const screenshotPrefix = args.screenshots ? path.resolve(args.screenshots) : null;
await fsp.mkdir(path.dirname(reportPath), { recursive: true });
if (screenshotPrefix) await fsp.mkdir(path.dirname(screenshotPrefix), { recursive: true });
class CDP {
  constructor(ws) { this.ws = ws; this.next = 1; this.pending = new Map(); this.handlers = new Map(); }
  static async connect(url) {
    const ws = new WebSocket(url);
    await new Promise((resolve, reject) => { ws.addEventListener("open", resolve, { once: true }); ws.addEventListener("error", reject, { once: true }); });
    return new CDP(ws);
  }
  send(method, params = {}) {
    const id = this.next;
    this.next += 1;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject, method });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
  on(method, handler) { if (!this.handlers.has(method)) this.handlers.set(method, []); this.handlers.get(method).push(handler); }
  attach() {
    this.ws.addEventListener("message", (event) => {
      const message = JSON.parse(event.data);
      if (message.id) {
        const pending = this.pending.get(message.id);
        if (!pending) return;
        this.pending.delete(message.id);
        if (message.error) pending.reject(new Error(`${pending.method}: ${message.error.message}`));
        else pending.resolve(message.result);
      } else if (message.method) for (const handler of this.handlers.get(message.method) || []) handler(message.params || {});
    });
  }
}
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const profile = await fsp.mkdtemp(path.join(os.tmpdir(), "verirl-stream-chrome-"));
const chromeLog = [];
const child = spawn(chrome, ["--headless", "--disable-gpu", "--no-sandbox", "--no-first-run", "--disable-background-networking", "--disable-component-update", "--disable-sync", "--metrics-recording-only", "--disable-default-apps", "--disable-extensions", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "about:blank"], { stdio: ["ignore", "ignore", "pipe"], windowsHide: true });
child.stderr.on("data", (chunk) => chromeLog.push(String(chunk)));
let cdp;
let results;
try {
  const portFile = path.join(profile, "DevToolsActivePort");
  let port = null;
  for (let attempt = 0; attempt < 100; attempt += 1) {
    try { port = Number((await fsp.readFile(portFile, "utf8")).split(/\r?\n/)[0]); if (Number.isInteger(port)) break; } catch { /* starting */ }
    await sleep(100);
  }
  if (!port) throw new Error("Chrome did not publish a DevTools port.");
  const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  const page = targets.find((target) => target.type === "page");
  if (!page) throw new Error("Chrome did not expose a page target.");
  cdp = await CDP.connect(page.webSocketDebuggerUrl);
  cdp.attach();
  await cdp.send("Page.enable"); await cdp.send("Runtime.enable"); await cdp.send("Network.enable"); await cdp.send("Log.enable");
  await cdp.send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 1000, deviceScaleFactor: 1, mobile: false });
  await cdp.send("Page.addScriptToEvaluateOnNewDocument", { source: `
    window.__browser_errors__=[];
    window.addEventListener("error",function(e){window.__browser_errors__.push("error: "+(e.message||"resource error"));},true);
    window.addEventListener("unhandledrejection",function(e){window.__browser_errors__.push("unhandledrejection: "+String(e.reason));});
    document.addEventListener("securitypolicyviolation",function(e){window.__browser_errors__.push("csp: "+e.effectiveDirective+" "+e.blockedURI);});
  ` });
  const requests = [];
  const consoleErrors = [];
  cdp.on("Network.requestWillBeSent", ({ request }) => requests.push({ url: request.url, method: request.method, type: request.resourceType }));
  cdp.on("Log.entryAdded", ({ entry }) => { if (entry.level === "error") consoleErrors.push(entry.text); });
  cdp.on("Runtime.exceptionThrown", ({ exceptionDetails }) => consoleErrors.push(exceptionDetails.text));
  await cdp.send("Network.emulateNetworkConditions", { offline: true, latency: 0, downloadThroughput: 0, uploadThroughput: 0 });
  await cdp.send("Page.navigate", { url: pathToFileURL(htmlPath).href });
  async function evaluate(expression) {
    const response = await cdp.send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
    if (response.exceptionDetails) throw new Error(response.exceptionDetails.exception?.description || response.exceptionDetails.text);
    return response.result.value;
  }
  let ready = false;
  for (let attempt = 0; attempt < 240; attempt += 1) {
    await sleep(100);
    try { if (await evaluate("Boolean(window.__VERIRL_READY__ || window.__VERIRL_BOOT_ERROR__)")) { ready = true; break; } } catch { /* context transitioning */ }
  }
  if (!ready) throw new Error("Stream report did not signal ready. " + JSON.stringify({ consoleErrors, chromeLog: chromeLog.join("").slice(-800) }));
  await sleep(200);
  async function screenshot(file) {
    if (!screenshotPrefix) return null;
    const shot = await cdp.send("Page.captureScreenshot", { format: "png", fromSurface: true });
    const target = `${screenshotPrefix}_${file}.png`;
    await fsp.writeFile(target, Buffer.from(shot.data, "base64"));
    return target;
  }
  const checks = [];
  function check(name, ok, detail) { checks.push({ check: name, passed: Boolean(ok), detail }); }
  const expected = args["expected-json"] ? JSON.parse(await fsp.readFile(path.resolve(args["expected-json"]), "utf8")) : null;
  const actual = await evaluate("JSON.stringify(window.__VERIRL_APP__.data)");
  check("embedded backend model equals supplied JSON", expected === null || JSON.stringify(expected) === actual, expected === null ? "no expected JSON supplied" : `bytes=${actual.length}`);
  check("stream report ready", await evaluate("window.__VERIRL_READY__ === true"), await evaluate("window.__VERIRL_BOOT_ERROR__ || 'ready'"));
  const browserErrors = await evaluate("window.__browser_errors__ || []");
  check("no runtime/CSP errors", browserErrors.length === 0 && consoleErrors.length === 0, JSON.stringify({ browserErrors, consoleErrors }));
  const resourceEntries = await evaluate("performance.getEntriesByType('resource').length");
  const external = requests.filter((request) => !request.url.startsWith("file:") && !request.url.startsWith("data:") && !request.url.startsWith("blob:"));
  check("no external network requests", external.length === 0, JSON.stringify({ external, requests }));
  check("no resource performance entries", Number(resourceEntries) === 0, `resource_entries=${resourceEntries}`);
  check("offline network emulation active", true, "Network.emulateNetworkConditions offline=true during navigation and interaction.");
  check("single document with inline scripts only", await evaluate("document.querySelectorAll('script[src],link[href],img[src],iframe').length === 0"), "no external script/link/image/iframe elements");
  const desktop = await evaluate(`(() => { const d=window.__VERIRL_APP__.data; return {title:document.title, cards:document.querySelectorAll('#summary-cards .card').length, records:d.total_records, groupsTotal:d.total_groups, displayed:d.groups_displayed, rows:document.querySelectorAll('#group-body tr').length, named:d.groups.filter(g=>g.case_labels.length).map(g=>g.case_labels.join(' / ')), samples:d.privacy.include_samples, timing:window.__VERIRL_TIMING__, nav:performance.getEntriesByType('navigation').map(n=>({domContentLoaded:n.domContentLoadedEventEnd,loadEventEnd:n.loadEventEnd}))}; })()`);
  check("summary cards and backend counts rendered", desktop.cards >= 10 && desktop.records > 0 && desktop.groupsTotal >= 1 && desktop.rows > 0, JSON.stringify(desktop));
  check("page startup timing marked", desktop.timing && desktop.timing.startup_ms > 0, JSON.stringify(desktop.timing));
  const evidence = await evaluate(`(() => { const a=window.__VERIRL_APP__.data; const i=a.integrity; const names=Array.from(document.querySelectorAll('#integrity-body tr')).map(r=>r.children[0]?.textContent||''); return {status:i.status, dimensions:Object.keys(i.dimensions||{}), rows:names, integrityText:document.getElementById('integrity-text').textContent, gate:a.gates, gateText:document.getElementById('gate-text').textContent, gateClass:document.getElementById('gate-text').className}; })()`);
  check("integrity status and every dimension are rendered from backend evidence",
    evidence.rows.length === evidence.dimensions.length
      && evidence.dimensions.every((name) => evidence.rows.includes(name))
      && evidence.integrityText.includes("Overall integrity: " + evidence.status)
      && evidence.integrityText.includes("run_identity=")
      && evidence.integrityText.includes("declared_group_sizes="),
    JSON.stringify({status:evidence.status, rows:evidence.rows, dimensions:evidence.dimensions}));
  const gateOk = evidence.gate.status === "not_requested"
    ? evidence.gateText.includes("not requested")
    : evidence.gateText.includes(evidence.gate.status.toUpperCase())
      && evidence.gateText.includes("exit " + evidence.gate.exit_code)
      && evidence.gateText.includes("persisted");
  check("CI gate result and exit code are visible and match embedded model",
    Boolean(evidence.gate) && gateOk
      && (evidence.gate.status === "not_requested" || evidence.gateText.includes((evidence.gate.reasons || []).join(", ") || "none")),
    JSON.stringify({gate:evidence.gate, visible:evidence.gateText, className:evidence.gateClass}));
  const shots = [];
  const overviewShot = await screenshot("desktop_overview");
  if (overviewShot) shots.push(overviewShot);

  const hasNamed = await evaluate("document.querySelector('#group-body button')?.textContent.startsWith('Inspect ')");
  check("group locator exposes stable inspect controls", hasNamed === true, "Inspect button per group");
  await evaluate(`document.querySelector('#group-body button').click()`);
  await sleep(60);
  const first = await evaluate(`(() => { const a=window.__VERIRL_APP__; const g=a.data.groups.find(x=>x.key===a.state.selected); return {visible:!document.getElementById('group-detail').hidden, title:document.getElementById('detail-title').textContent, candidates:document.querySelectorAll('#candidate-body .candidate').length, expected:g.candidates_displayed, text:document.getElementById('group-detail').textContent, groupId:g.group_id, labels:g.case_labels, anomalies:g.anomaly_types}; })()`);
  check("inspect control opens exact group and candidate rows", first.visible && first.text.includes(first.groupId) && first.candidates === first.expected && first.candidates > 0, JSON.stringify(first));
  const privacy = await evaluate(`window.__VERIRL_APP__.data.privacy.include_samples ? {boxes:document.querySelectorAll('#group-detail .text-box').length, notes:document.querySelectorAll('#group-detail .privacy-note').length, expected:2*Number(document.querySelectorAll('#candidate-body .candidate').length)} : {boxes:document.querySelectorAll('#group-detail .text-box').length, notes:document.querySelectorAll('#group-detail .privacy-note').length, expected:Number(document.querySelectorAll('#candidate-body .candidate').length)}`);
  check("candidate text privacy matches explicit mode", desktop.samples ? (privacy.boxes === privacy.expected && privacy.notes === 0) : (privacy.boxes === 0 && privacy.notes >= privacy.expected), JSON.stringify(privacy));
  if (args.marker) {
    check("literal untrusted marker is present as text in explicit samples", await evaluate(`document.body.textContent.includes(${JSON.stringify(args.marker)})`), args.marker);
    check("untrusted marker did not become HTML or execute", await evaluate("document.querySelectorAll('#candidate-body img, #candidate-body script').length === 0 && typeof window.__pwned === 'undefined'"), "no injected image/script and no __pwned global");
  }
  if (desktop.named.length > 0) {
    const target = desktop.named[0].split(" / ")[0];
    await evaluate(`document.querySelector('#search').value=${JSON.stringify(target)}; document.querySelector('#search').dispatchEvent(new Event('input',{bubbles:true}))`);
    const namedResult = await evaluate(`(() => { const a=window.__VERIRL_APP__; const g=a.data.groups.find(x=>x.case_labels.includes(${JSON.stringify(target)})); const buttons=Array.from(document.querySelectorAll('#group-body button')); return {g:!!g, buttons:buttons.length, label:buttons.map(b=>b.textContent).join(' | ')}; })()`);
    check("named-case search finds its exact retained group", namedResult.g && namedResult.buttons >= 1 && namedResult.label.includes(target), JSON.stringify(namedResult));
  }
  await evaluate(`document.querySelector('#search').value='__no_such_group_v53__'; document.querySelector('#search').dispatchEvent(new Event('input',{bubbles:true}))`);
  check("unmatched search renders an explicit zero result", await evaluate("document.querySelectorAll('#group-body tr').length === 0 && document.getElementById('filter-summary').textContent.includes('Showing 0')"), await evaluate("document.getElementById('filter-summary').textContent"));
  await evaluate(`(() => { document.querySelector('#search').value=''; document.querySelector('#search').dispatchEvent(new Event('input',{bubbles:true})); const s=document.getElementById('severity'); s.value='critical'; s.dispatchEvent(new Event('change',{bubbles:true})); })()`);
  const critical = await evaluate(`({shown:document.querySelectorAll('#group-body tr').length, expected:window.__VERIRL_APP__.data.groups.filter(g=>g.severity==='critical').length})`);
  check("severity filter matches backend-selected groups", critical.shown === Math.min(25, critical.expected), JSON.stringify(critical));
  await evaluate(`(() => { const s=document.getElementById('severity'); s.value='all'; s.dispatchEvent(new Event('change',{bubbles:true})); })()`);
  if (desktop.displayed > 25) {
    await evaluate(`document.getElementById('next').click()`);
    check("pagination advances to the next bounded page", await evaluate("document.getElementById('page-info').textContent.startsWith('Page 2')"), await evaluate("document.getElementById('page-info').textContent"));
  } else {
    check("pagination controls correctly disable unavailable pages", await evaluate("document.getElementById('next').disabled === true && document.getElementById('page-info').textContent.includes('1 / 1')"), "single page");
  }
  const detailShot = await screenshot("desktop_group_detail");
  if (detailShot) shots.push(detailShot);
  await evaluate("document.getElementById('close-detail').click()");
  check("close detail hides panel", await evaluate("document.getElementById('group-detail').hidden === true"), "hidden");

  await cdp.send("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
  await sleep(80);
  const narrow = await evaluate(`({overflow:document.documentElement.scrollWidth-document.documentElement.clientWidth, cards:getComputedStyle(document.getElementById('summary-cards')).gridTemplateColumns.split(' ').length, ready:window.__VERIRL_READY__})`);
  check("narrow viewport has no horizontal document overflow", narrow.overflow <= 0, JSON.stringify(narrow));
  const mobileShot = await screenshot("mobile_overview");
  if (mobileShot) shots.push(mobileShot);
  results = {
    html: htmlPath, title: desktop.title, chrome_version: await cdp.send("Browser.getVersion"),
    offline_emulation: true, checks, passed: checks.every((entry) => entry.passed),
    timing: desktop.timing, navigation: desktop.nav, browser_errors: browserErrors,
    console_errors: consoleErrors, requests, external_requests: external,
    resource_entries: resourceEntries, screenshots: shots,
    privacy_mode: desktop.samples ? "sanitized_samples" : "responses_hidden",
  };
} catch (error) {
  results = { html: htmlPath, passed: false, error: String(error && error.stack || error), chrome_log: chromeLog.join("").slice(-2000) };
} finally {
  if (cdp) { try { await cdp.send("Browser.close", {}); } catch { /* closing */ } }
  try { child.kill(); } catch { /* gone */ }
  await sleep(250);
  try { await fsp.rm(profile, { recursive: true, force: true }); } catch { /* temp profile */ }
}
await fsp.writeFile(reportPath, JSON.stringify(results, null, 2) + "\n", "utf8");
if (results.passed) {
  console.log(`BROWSER_VERIFY_PASS ${results.checks.length} checks · ${results.privacy_mode || ""} · startup=${results.timing?.startup_ms}ms · ${results.screenshots?.length || 0} screenshots`);
  process.exit(0);
}
console.error(JSON.stringify(results, null, 2));
process.exit(1);
