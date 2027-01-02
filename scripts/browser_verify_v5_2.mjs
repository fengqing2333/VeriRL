#!/usr/bin/env node
/**
 * Open a VeriRL single-file report in a real headless Chrome, verify offline
 * rendering, interactions, responsive overflow, CSP/network isolation and
 * optional data equality, and save screenshots. Uses only Node built-ins and
 * the Chrome DevTools Protocol; no page-side or npm network dependency.
 */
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
  console.error("Usage: node scripts/browser_verify_v5_2.mjs --html report.html --report browser.json [--expected-json model.json] [--screenshots prefix] [--chrome path]");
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
    await new Promise((resolve, reject) => {
      ws.addEventListener("open", resolve, { once: true });
      ws.addEventListener("error", reject, { once: true });
    });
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
  on(method, handler) {
    if (!this.handlers.has(method)) this.handlers.set(method, []);
    this.handlers.get(method).push(handler);
  }
  attach() {
    this.ws.addEventListener("message", (event) => {
      const message = JSON.parse(event.data);
      if (message.id) {
        const pending = this.pending.get(message.id);
        if (!pending) return;
        this.pending.delete(message.id);
        if (message.error) pending.reject(new Error(`${pending.method}: ${message.error.message}`));
        else pending.resolve(message.result);
      } else if (message.method) {
        for (const handler of this.handlers.get(message.method) || []) handler(message.params || {});
      }
    });
  }
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const profile = await fsp.mkdtemp(path.join(os.tmpdir(), "verirl-workbench-chrome-"));
const chromeLog = [];
const child = spawn(chrome, [
  "--headless", "--disable-gpu", "--no-sandbox", "--no-first-run",
  "--disable-background-networking", "--disable-component-update", "--disable-sync",
  "--metrics-recording-only", "--disable-default-apps", "--disable-extensions",
  "--remote-debugging-port=0", `--user-data-dir=${profile}`, "about:blank"
], { stdio: ["ignore", "ignore", "pipe"], windowsHide: true });
child.stderr.on("data", (chunk) => chromeLog.push(String(chunk)));

let cdp;
let results;
try {
  const portFile = path.join(profile, "DevToolsActivePort");
  let port = null;
  for (let attempt = 0; attempt < 100; attempt += 1) {
    try {
      const content = await fsp.readFile(portFile, "utf8");
      port = Number(content.split(/\r?\n/)[0]);
      if (Number.isInteger(port)) break;
    } catch { /* browser still starting */ }
    await sleep(100);
  }
  if (!port) throw new Error("Chrome did not publish a DevTools port.");
  const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  const page = targets.find((target) => target.type === "page");
  if (!page) throw new Error("Chrome did not expose a page target.");
  cdp = await CDP.connect(page.webSocketDebuggerUrl);
  cdp.attach();
  await cdp.send("Page.enable");
  await cdp.send("Runtime.enable");
  await cdp.send("Network.enable");
  await cdp.send("Log.enable");
  await cdp.send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 1000, deviceScaleFactor: 1, mobile: false });
  await cdp.send("Page.addScriptToEvaluateOnNewDocument", { source: `
    window.__browser_errors__ = [];
    window.addEventListener("error", function (event) {
      window.__browser_errors__.push("error: " + (event.message || "resource error"));
    }, true);
    window.addEventListener("unhandledrejection", function (event) {
      window.__browser_errors__.push("unhandledrejection: " + String(event.reason));
    });
    document.addEventListener("securitypolicyviolation", function (event) {
      window.__browser_errors__.push("csp: " + event.effectiveDirective + " " + event.blockedURI);
    });
  ` });
  const requests = [];
  const consoleErrors = [];
  cdp.on("Network.requestWillBeSent", ({ request }) => requests.push({ url: request.url, method: request.method, type: request.resourceType }));
  cdp.on("Log.entryAdded", ({ entry }) => {
    if (entry.level === "error") consoleErrors.push(entry.text);
  });
  cdp.on("Runtime.exceptionThrown", ({ exceptionDetails }) => {
    consoleErrors.push(exceptionDetails.text + " " + (exceptionDetails.exception?.description || ""));
  });
  // The page is opened while the browser network stack is offline. Only the
  // local file scheme is expected to load; CSP also forbids every connection.
  await cdp.send("Network.emulateNetworkConditions", { offline: true, latency: 0, downloadThroughput: 0, uploadThroughput: 0 });
  await cdp.send("Page.navigate", { url: pathToFileURL(htmlPath).href });
  let ready = false;
  for (let attempt = 0; attempt < 240; attempt += 1) {
    await sleep(100);
    try {
      const probe = await cdp.send("Runtime.evaluate", { expression: "Boolean(window.__VERIRL_READY__ || window.__VERIRL_BOOT_ERROR__)", returnByValue: true });
      if (probe.result.value) { ready = true; break; }
    } catch { /* navigation/context transition */ }
  }
  if (!ready) {
    let probe = null;
    try {
      probe = await evaluate("({url:location.href,title:document.title,body:document.body?document.body.textContent.slice(0,500):null,boot:window.__VERIRL_BOOT_ERROR__,ready:window.__VERIRL_READY__,errors:window.__browser_errors__})");
    } catch { /* expose Chrome log and console errors below */ }
    throw new Error("Workbench did not signal ready. " + JSON.stringify({ probe, consoleErrors, requests, chromeLog: chromeLog.join("").slice(-800) }));
  }
  await sleep(250);

  async function evaluate(expression) {
    const response = await cdp.send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
    if (response.exceptionDetails) throw new Error(response.exceptionDetails.text + " " + (response.exceptionDetails.exception?.description || ""));
    return response.result.value;
  }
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
  check("workbench ready", await evaluate("window.__VERIRL_READY__ === true"), await evaluate("window.__VERIRL_BOOT_ERROR__ || 'ready'"));
  const browserErrors = await evaluate("window.__browser_errors__ || []");
  check("no runtime/CSP errors", browserErrors.length === 0 && consoleErrors.length === 0, JSON.stringify({ browserErrors, consoleErrors }));
  const resourceEntries = await evaluate("performance.getEntriesByType('resource').length");
  const external = requests.filter((request) => !request.url.startsWith("file:") && !request.url.startsWith("data:") && !request.url.startsWith("blob:"));
  check("no external network requests", external.length === 0, JSON.stringify({ external, requests }));
  check("no resource performance entries", Number(resourceEntries) === 0, `resource_entries=${resourceEntries}`);
  check("offline network emulation active", true, "Chrome Network.emulateNetworkConditions offline=true during file navigation and interaction.");
  check("single document with inline scripts only", await evaluate("document.querySelectorAll('script[src],link[href],img[src],iframe').length === 0"), "no external script/link/image/iframe elements");
  check("title and eight workbench sections", await evaluate("document.title.length > 0 && document.querySelectorAll('.section').length === 8 && document.querySelectorAll('.nav-btn').length === 8"), await evaluate("document.title"));
  const desktop = await evaluate(`(() => { const E = window.__VERIRL_APP__.data.experiments[0]; return {
    title: document.getElementById("report-title").textContent,
    health: document.getElementById("health-hero").textContent,
    cards: document.querySelectorAll("#overview-cards .card").length,
    experiment: E.label, records: E.overview.total_records,
    groupsTotal: E.groups_total, groupsDisplayed: E.groups_displayed,
    samplesEnabled: window.__VERIRL_APP__.data.privacy.include_samples,
    labeled: E.groups.filter(g => g.case_labels && g.case_labels.length).map(g => g.case_labels.join("/")),
    timing: window.__VERIRL_TIMING__,
    nav: performance.getEntriesByType("navigation").map(n => ({domContentLoaded: n.domContentLoadedEventEnd, loadEventEnd: n.loadEventEnd}))
  }; })()`);
  check("overview rendered from backend health and metrics", desktop.cards >= 8 && desktop.health.length > 20 && desktop.groupsTotal >= 1, JSON.stringify(desktop));
  check("page startup timing marked", desktop.timing && desktop.timing.startup_ms > 0, JSON.stringify(desktop.timing));
  const shots = [];
  const overviewShot = await screenshot("desktop_overview");
  if (overviewShot) shots.push(overviewShot);

  // Navigate via the real nav button.
  await evaluate(`document.querySelector('.nav-btn[data-section="rewards"]').click()`);
  await evaluate(`(() => { const s = document.getElementById('reward-component'); s.value = s.options[s.options.length - 1].value; s.dispatchEvent(new Event('change', {bubbles:true})); })()`);
  const reward = await evaluate(`({visible: !document.getElementById('section-rewards').hidden, svg: document.querySelectorAll('#reward-chart svg').length, cards: document.querySelectorAll('#reward-cards .card').length, rows: document.querySelectorAll('#reward-table-body tr').length})`);
  check("reward component chart and table render", reward.visible && reward.svg === 1 && reward.cards === 4 && reward.rows > 0, JSON.stringify(reward));
  await evaluate(`document.querySelector('.nav-btn[data-section="advantages"]').click()`);
  const advantages = await evaluate(`({svg: document.querySelectorAll('#adv-histogram svg').length, bars: document.querySelectorAll('#adv-histogram rect').length, bins: document.querySelectorAll('#adv-bins-body tr').length, cards: document.querySelectorAll('#adv-cards .card').length})`);
  check("GRPO advantage histogram has chart and equivalent bins", advantages.svg === 1 && advantages.cards === 4 && advantages.bars === advantages.bins, JSON.stringify(advantages));

  // M094 / named-case flow, or the first group for a generic benchmark.
  await evaluate(`document.querySelector('.nav-btn[data-section="overview"]').click()`);
  const shortcut = await evaluate(`(() => { const b = document.querySelector('#case-shortcuts button'); if (!b) return null; const label = b.textContent; b.click(); return label; })()`);
  if (shortcut) {
    await sleep(80);
    const named = await evaluate(`(() => { const E=window.__VERIRL_APP__.data.experiments[0]; const g=E.groups.find((x)=>x.case_labels && x.case_labels.length); return {label: document.getElementById('group-detail').querySelector('.detail-title')?.textContent || '', candidates: document.querySelectorAll('#group-detail .candidate').length, expected: g.candidates_displayed, groupId:g.group_id, labels:g.case_labels, visible:!document.getElementById('section-groups').hidden, text:document.getElementById('group-detail').textContent.slice(0,700)}; })()`);
    check("named case shortcut opens exact group and candidate rows", named.visible && named.candidates === named.expected && named.candidates > 0 && named.text.includes(named.groupId), JSON.stringify(named));
    const caseButtons = await evaluate(`Array.from(document.querySelectorAll('#case-shortcuts button')).map((b) => b.textContent)`);
    const checkedCases = [];
    for (let index = 0; index < caseButtons.length; index += 1) {
      await evaluate(`document.querySelector('.nav-btn[data-section="overview"]').click(); document.querySelectorAll('#case-shortcuts button')[${index}].click()`);
      await sleep(50);
      const state = await evaluate(`(() => { const app=window.__VERIRL_APP__; const g=app.data.experiments[0].groups.find((x)=>x.key===app.state.selectedGroup); return {label: document.querySelectorAll('#case-shortcuts button')[${index}].textContent, groupId:g?.group_id, labels:g?.case_labels, rendered:document.querySelectorAll('#group-detail .candidate').length, expected:g?.candidates_displayed, text:document.getElementById('group-detail').textContent, visible:!document.getElementById('section-groups').hidden}; })()`);
      checkedCases.push({index, label: state.label, groupId: state.groupId, ok: state.visible && Boolean(state.groupId) && Array.isArray(state.labels) && state.labels.length > 0 && state.labels.every((label) => state.label.includes(label)) && state.label.startsWith("Inspect ") && state.rendered === state.expected && state.rendered > 0 && state.text.includes(state.groupId)});
    }
    check("all retained named-case shortcuts reach their exact group and candidate rows", checkedCases.length > 0 && checkedCases.every((item) => item.ok), JSON.stringify(checkedCases));
  } else {
    await evaluate(`document.querySelector('.nav-btn[data-section="groups"]').click()`);
    await evaluate(`(() => { const E=window.__VERIRL_APP__.data.experiments[0]; const input=document.getElementById('group-search'); input.value=E.groups[0].group_id; input.dispatchEvent(new Event('input',{bubbles:true})); document.querySelector('#group-table-body .group-row').click(); })()`);
    await sleep(60);
  }
  await evaluate(`document.getElementById('group-detail').scrollIntoView({block:'start'})`);
  const detailShot = await screenshot("desktop_group_detail");
  if (detailShot) shots.push(detailShot);
  const groupData = await evaluate(`(() => { const E=window.__VERIRL_APP__.data.experiments[0]; const g=E.groups.find(x=>x.key===window.__VERIRL_APP__.state.selectedGroup); return {samples:window.__VERIRL_APP__.data.privacy.include_samples, promptShown:document.querySelectorAll('#group-detail .text-box').length, privacyNotes:document.querySelectorAll('#group-detail .privacy-note').length, candidates:document.querySelectorAll('#group-detail .candidate').length, positive:g?g.positive_advantage_without_success:null, candidateData:g?g.candidates.map(c=>({id:c.completion_id, total:c.total_reward, logged:c.logged_advantage, recomputed:c.recomputed_advantage})):[]}; })()`);
  check("candidate rewards/advantages render and text privacy matches mode", groupData.samples ? (groupData.promptShown === 2 * groupData.candidates) : (groupData.privacyNotes >= groupData.candidates && groupData.promptShown === 0), JSON.stringify(groupData));

  // Search, step/type filters, sort, pagination and keyboard.
  await evaluate(`(() => { const s=document.getElementById('group-search'); s.value='definitely-no-such-group-9f7b'; s.dispatchEvent(new Event('input',{bubbles:true})); })()`);
  const noMatch = await evaluate(`({summary:document.getElementById('group-filter-summary').textContent, rows:document.querySelectorAll('#group-table-body .group-row').length, empty:document.getElementById('group-table-body').textContent.includes('No embedded group matches')})`);
  check("group search empty state is explicit", noMatch.rows === 0 && noMatch.empty && noMatch.summary.includes("0 matched"), JSON.stringify(noMatch));
  await evaluate(`(() => { const E=window.__VERIRL_APP__.data.experiments[0]; const g=E.groups.find(x=>x.key===window.__VERIRL_APP__.state.selectedGroup)||E.groups[0]; const s=document.getElementById('group-search'); s.value=g.group_id; s.dispatchEvent(new Event('input',{bubbles:true})); const step=document.getElementById('group-step'); step.value=String(g.step); step.dispatchEvent(new Event('change',{bubbles:true})); const type=document.getElementById('group-type'); type.value='all'; type.dispatchEvent(new Event('change',{bubbles:true})); })()`);
  const filtered = await evaluate(`({rows:document.querySelectorAll('#group-table-body .group-row').length, summary:document.getElementById('group-filter-summary').textContent})`);
  check("group search + step filter narrows to matching group", filtered.rows >= 1, JSON.stringify(filtered));
  await evaluate(`(() => { const s=document.getElementById('group-sort'); s.value='advantage'; s.dispatchEvent(new Event('change',{bubbles:true})); })()`);
  check("group sort control renders without errors", (await evaluate(`document.querySelectorAll('#group-table-body .group-row').length`)) >= 1, "sorted by precomputed absolute advantage");
  const pageBefore = await evaluate(`({page:window.__VERIRL_APP__.state.groupPage, summary:document.getElementById('group-pager').textContent, canNext:!document.querySelector('#group-pager button:last-child').disabled, total:window.__VERIRL_APP__.data.experiments[0].groups_displayed})`);
  if (pageBefore.total > 25) {
    if (!pageBefore.canNext) {
      await evaluate(`(() => {
        const s=document.getElementById('group-search'); s.value=''; s.dispatchEvent(new Event('input',{bubbles:true}));
        const step=document.getElementById('group-step'); step.value='all'; step.dispatchEvent(new Event('change',{bubbles:true}));
        const type=document.getElementById('group-type'); type.value='all'; type.dispatchEvent(new Event('change',{bubbles:true}));
      })()`);
    }
    await evaluate(`document.querySelector('#group-pager button:last-child').click()`);
    const pageAfter = await evaluate(`window.__VERIRL_APP__.state.groupPage`);
    check("group pagination advances", pageAfter === 1, JSON.stringify({pageBefore, pageAfter}));
  } else {
    check("group pagination state is explicit", pageBefore.page === 0, JSON.stringify(pageBefore));
  }
  await evaluate(`(() => { const s=document.getElementById('group-search'); s.value=''; s.dispatchEvent(new Event('input',{bubbles:true})); document.dispatchEvent(new KeyboardEvent('keydown',{key:'/',bubbles:true})); })()`);
  check("slash shortcut opens groups and focuses search", await evaluate(`document.activeElement && document.activeElement.id === 'group-search'`), await evaluate(`document.activeElement ? document.activeElement.id : null`));
  await evaluate(`document.dispatchEvent(new KeyboardEvent('keydown',{key:'?',bubbles:true}))`);
  check("question mark opens shortcut dialog", await evaluate(`document.getElementById('shortcuts-dialog').open === true`), "native dialog");
  await evaluate(`document.dispatchEvent(new KeyboardEvent('keydown',{key:'Escape',bubbles:true}))`);
  check("Escape closes shortcut dialog", await evaluate(`document.getElementById('shortcuts-dialog').open === false`), "closed");

  await evaluate(`document.querySelector('.nav-btn[data-section="behavior"]').click()`);
  const behavior = await evaluate(`({svg:document.querySelectorAll('#behavior-chart svg').length, cards:document.querySelectorAll('#behavior-cards .card').length, steps:document.querySelectorAll('#behavior-steps-body tr').length, flags:document.querySelectorAll('#behavior-flags .notice').length})`);
  check("behavior charts, cards and table render", behavior.svg === 1 && behavior.cards === 4 && behavior.steps > 0 && behavior.flags > 0, JSON.stringify(behavior));
  await evaluate(`document.querySelector('.nav-btn[data-section="integrity"]').click()`);
  const integrity = await evaluate(`({cards:document.querySelectorAll('#integrity-cards .card').length, issues:document.querySelectorAll('#integrity-issues-body tr').length, provenance:document.getElementById('integrity-provenance').textContent.length})`);
  check("integrity cards, provenance and issue table render", integrity.cards === 8 && integrity.issues > 0 && integrity.provenance > 20, JSON.stringify(integrity));
  await evaluate(`document.querySelector('.nav-btn[data-section="compare"]').click()`);
  const comparison = await evaluate(`(() => { const C=window.__VERIRL_APP__.data.comparison; const select=document.getElementById('compare-metric'); if (C.available && select.options.length) { select.selectedIndex=Math.min(1,select.options.length-1); select.dispatchEvent(new Event('change',{bubbles:true})); } return {available:C.available, rows:document.querySelectorAll('#compare-table tbody tr').length, metrics:C.metrics.length, svg:document.querySelectorAll('#compare-chart svg').length, note:document.getElementById('comparison-note').textContent}; })()`);
  check("multi-experiment comparison renders available table/chart or explicit missing reason", comparison.available ? (comparison.rows === comparison.metrics && comparison.svg === 1) : comparison.note.length > 20, JSON.stringify(comparison));
  await evaluate(`document.querySelector('.nav-btn[data-section="policy"]').click()`);
  const policy = await evaluate(`({available:window.__VERIRL_APP__.data.policy_comparison.available, text:document.getElementById('policy-content').textContent, transitions:document.querySelectorAll('#policy-content .heat-table tr').length})`);
  check("V4 policy comparison renders real transitions or missing reason", policy.available ? (policy.text.includes("Correct → wrong") && policy.text.includes("Action transition matrix") && policy.transitions >= 2) : policy.text.includes("No V4 policy report"), policy.available ? `matrix rows=${policy.transitions}` : policy.text.slice(0, 180));

  // Experiment selector (when multi-experiment).
  const expCount = await evaluate(`window.__VERIRL_APP__.data.experiments.length`);
  if (expCount > 1) {
    await evaluate(`(() => { const s=document.getElementById('experiment-select'); s.value='1'; s.dispatchEvent(new Event('change',{bubbles:true})); })()`);
    check("experiment selector switches active backend model", await evaluate(`window.__VERIRL_APP__.state.exp === 1 && document.querySelectorAll('#overview-cards .card').length >= 8`), "switched to experiment index 1");
    await evaluate(`(() => { const s=document.getElementById('experiment-select'); s.value='0'; s.dispatchEvent(new Event('change',{bubbles:true})); })()`);
  }

  // Responsive narrow layout and no horizontal overflow.
  await evaluate(`document.querySelector('.nav-btn[data-section="overview"]').click()`);
  await cdp.send("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
  await sleep(100);
  const mobile = await evaluate(`({innerWidth:window.innerWidth, scrollWidth:document.documentElement.scrollWidth, bodyWidth:document.body.scrollWidth, navButtons:document.querySelectorAll('.nav-btn').length, overviewVisible:!document.getElementById('section-overview').hidden, cards:document.querySelectorAll('#overview-cards .card').length})`);
  check("390px narrow layout has no horizontal document overflow", mobile.scrollWidth <= mobile.innerWidth + 1 && mobile.navButtons === 8 && mobile.overviewVisible, JSON.stringify(mobile));
  const mobileShot = await screenshot("mobile_overview");
  if (mobileShot) shots.push(mobileShot);
  await cdp.send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 1000, deviceScaleFactor: 1, mobile: false });

  const untrusted = await evaluate(`({pwned:typeof window.__pwned !== 'undefined', images:document.querySelectorAll('img').length, injectedScripts:document.querySelectorAll('script').length, scriptsWithSrc:document.querySelectorAll('script[src]').length})`);
  check("untrusted log text did not become HTML or execute script", !untrusted.pwned && untrusted.images === 0 && untrusted.scriptsWithSrc === 0 && untrusted.injectedScripts === 2, JSON.stringify(untrusted));
  if (args["marker"]) {
    let marker = await evaluate(`document.body.textContent.includes(${JSON.stringify(args.marker)})`);
    if (!marker) {
      // Detail panels are closed by the Escape keyboard check above. Reopen
      // the explicitly labeled case before verifying its literal text.
      await evaluate(`document.querySelector('.nav-btn[data-section="overview"]').click(); const b=document.querySelector('#case-shortcuts button'); if (b) b.click();`);
      await sleep(80);
      marker = await evaluate(`document.body.textContent.includes(${JSON.stringify(args.marker)})`);
    }
    check("literal untrusted marker is present as text", marker === true, args.marker);
  }
  results = {
    html: htmlPath, title: desktop.title, chrome_version: await cdp.send("Browser.getVersion"),
    offline_emulation: true, checks, passed: checks.every((entry) => entry.passed),
    timing: desktop.timing, navigation: desktop.nav, browser_errors: browserErrors,
    console_errors: consoleErrors, requests, external_requests: external,
    resource_entries: resourceEntries, screenshots: shots,
    privacy_mode: desktop.samplesEnabled ? "sanitized_samples" : "responses_hidden",
  };
} catch (error) {
  results = { html: htmlPath, passed: false, error: String(error && error.stack || error), chrome_log: chromeLog.join("").slice(-2000) };
} finally {
  if (cdp) { try { await cdp.send("Browser.close", {}); } catch { /* already closing */ } }
  try { child.kill(); } catch { /* already gone */ }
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
