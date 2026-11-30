// Dependency-free browser check using a separately launched local Chrome CDP.
import fs from "node:fs";
import path from "node:path";
import assert from "node:assert/strict";

const evidence = path.resolve(process.argv[2]);
const owned = JSON.parse(fs.readFileSync(path.join(evidence, "owned_processes.json"), "utf8").replace(/^\uFEFF/, ""));
const base = `http://127.0.0.1:${owned.http_port}`;
const debug = `http://127.0.0.1:${owned.debug_port}`;
const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
async function ready(url) {
  for (let i=0; i<40; i++) {
    try { const result=await fetch(url); if (result.ok) return await result.json(); } catch {}
    await delay(250);
  }
  throw new Error(`Local service not ready: ${url}`);
}
await ready(`${base}/api/health`);
await ready(`${debug}/json/version`);
const target = await (await fetch(`${debug}/json/new?about:blank`, { method: "PUT" })).json();
const socket = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((resolve,reject) => { socket.onopen=resolve; socket.onerror=reject; });
let nextId=0;
const pending=new Map(), errors=[];
socket.onmessage = (event) => {
  const message=JSON.parse(event.data);
  if (message.id) {
    const callbacks=pending.get(message.id); if (!callbacks) return;
    pending.delete(message.id);
    if (message.error) callbacks.reject(new Error(JSON.stringify(message.error))); else callbacks.resolve(message.result);
  } else if (message.method === "Runtime.exceptionThrown") errors.push(message.params.exceptionDetails.text);
  else if (message.method === "Runtime.consoleAPICalled" && message.params.type === "error") errors.push(JSON.stringify(message.params.args));
};
function send(method,params={}) {
  return new Promise((resolve,reject) => {
    const id=++nextId;
    const timer=setTimeout(()=>{ pending.delete(id); reject(new Error(`CDP timed out: ${method}`)); },15000);
    pending.set(id,{resolve:(value)=>{clearTimeout(timer);resolve(value);},reject:(error)=>{clearTimeout(timer);reject(error);}});
    socket.send(JSON.stringify({id,method,params}));
  });
}
async function evaluate(expression) {
  if (process.env.UI_CHECK_VERBOSE) console.log("Browser evaluate:", expression.slice(0,100));
  const result=await send("Runtime.evaluate", {expression,returnByValue:true,awaitPromise:true});
  if (result.exceptionDetails) throw new Error(JSON.stringify(result.exceptionDetails));
  return result.result.value;
}
async function until(expression) {
  for (let i=0; i<60; i++) { if (await evaluate(expression)) return; await delay(150); }
  throw new Error(`Browser condition timed out: ${expression}`);
}
async function screenshot(name) {
  const result=await send("Page.captureScreenshot", {format:"png",captureBeyondViewport:false});
  fs.writeFileSync(path.join(evidence,name),Buffer.from(result.data,"base64"));
}
try {
  console.log("Checking desktop overview");
  await send("Page.enable"); await send("Runtime.enable");
  await send("Emulation.setDeviceMetricsOverride",{width:1440,height:1050,deviceScaleFactor:1,mobile:false});
  await send("Page.navigate",{url:base});
  await until("document.querySelectorAll('#three-task-kpis .task-card').length === 3");
  const cards=await evaluate("Array.from(document.querySelectorAll('#three-task-kpis .kpi-value')).map(n=>n.textContent)");
  assert.deepEqual(cards,["66.94%","0.4229","76.33%"]);
  await screenshot("overview_desktop.png");
  console.log("Checking sense/change explorer");

  await evaluate("document.querySelector('[data-tab=tasks]').click()");
  await until("document.querySelector('#sense-distribution-chart svg') && document.querySelectorAll('#temporal-change-table tbody tr').length > 0");
  assert.equal(await evaluate("document.querySelector('#tab-tasks').hidden"),false);
  assert.ok(await evaluate("document.querySelectorAll('#cluster-legend .cluster-key').length > 0"));
  await screenshot("sense_change_desktop.png");
  await evaluate("document.querySelector('#tasks-word-select').value='kvinna'; document.querySelector('#tasks-word-select').dispatchEvent(new Event('change'))");
  await until("document.querySelector('#sense-distribution-chart svg')?.getAttribute('aria-label').startsWith('kvinna')");
  assert.equal(await evaluate("document.querySelectorAll('#temporal-change-table tbody tr').length"),9);
  await evaluate("document.querySelector('#lang-toggle').click()");
  assert.deepEqual(await evaluate("Array.from(document.querySelectorAll('#three-task-kpis .kpi-value')).map(n=>n.textContent)"),cards);

  await evaluate("document.querySelector('[data-tab=ablations]').click()");
  console.log("Checking task-specific ablations");
  await until("document.querySelectorAll('#sense-ablations-table tbody tr').length === 6 && document.querySelectorAll('#ablations-table-host tbody tr').length === 11");
  assert.match(await evaluate("document.querySelector('#sense-ablations-note').textContent"),/75.63%/);
  await screenshot("ablations_desktop.png");
  const exportResponse=await fetch(`${base}/api/export?name=sense_ablations`);
  assert.equal(exportResponse.status,200);
  assert.match(await exportResponse.text(),/one_cluster/);

  await send("Emulation.setDeviceMetricsOverride",{width:390,height:844,deviceScaleFactor:1,mobile:true});
  console.log("Checking mobile layout");
  await evaluate("document.querySelector('#mobile-nav-btn').click(); document.querySelector('[data-tab=tasks]').click()");
  await until("!document.querySelector('#tab-tasks').hidden");
  assert.ok(await evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"));
  await screenshot("sense_change_mobile.png");
  const alert=await evaluate("document.querySelector('#global-alert').textContent");
  assert.equal(alert,"");
  assert.deepEqual(errors,[]);
  const report={desktop:[1440,1050],mobile:[390,844],task_cards:cards,sense_control_rows:6,binary_ablation_rows:11,word_change_tested:"kvinna",download_verified:true,console_errors:errors,horizontal_mobile_overflow:false};
  fs.writeFileSync(path.join(evidence,"browser_results.json"),JSON.stringify(report,null,2));
  console.log(JSON.stringify(report,null,2));
} finally {
  if (socket.readyState === WebSocket.OPEN) await send("Browser.close").catch(()=>{});
  socket.close();
}
