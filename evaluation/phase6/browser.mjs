// Node 22, a disposable Chromium CDP target and a local Streamlit process.
import assert from "node:assert/strict";
import { mkdir, writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import { setTimeout as delay } from "node:timers/promises";

const url = "http://127.0.0.1:8616/";
const target = (await (await fetch("http://127.0.0.1:9316/json/list")).json())
  .find(({ url: page }) => page === url);
assert(target, "Open the local Streamlit tab in the isolated browser");
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((ok, fail) => {
  ws.addEventListener("open", ok, { once: true });
  ws.addEventListener("error", fail, { once: true });
});
let id = 0;
const pending = new Map();
ws.addEventListener("message", ({ data }) => {
  const { id, result, error } = JSON.parse(data);
  if (pending.has(id)) {
    pending.get(id)(error ? Promise.reject(new Error(error.message)) : result);
    pending.delete(id);
  }
});
const send = (method, params = {}) => new Promise((resolve) => {
  pending.set(++id, resolve);
  ws.send(JSON.stringify({ id, method, params }));
});
const js = async (expression) => {
  const r = await send("Runtime.evaluate", { expression, returnByValue: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description);
  return r.result.value;
};
async function until(expression, label) {
  for (let n = 0; n < 150; n++) {
    if (await js(expression)) return;
    await delay(300);
  }
  throw new Error(label + ": " + (await js("document.body.innerText")).slice(-2500));
}
const contains = (text) => "document.body.innerText.includes(" + JSON.stringify(text) + ")";
const click = (text) => js("[...document.querySelectorAll('button')].find(e=>e.innerText.trim()===" + JSON.stringify(text) + ").click()");
const mode = (text) => js("[...document.querySelectorAll('label')].find(e=>e.innerText.trim()===" + JSON.stringify(text) + ").click()");
async function screenshot(name) {
  const { data } = await send("Page.captureScreenshot", { format: "png" });
  await writeFile("docs/screenshots/" + name + ".png", Buffer.from(data, "base64"));
}
async function ask(question, result) {
  await until("document.querySelector('textarea') && !document.querySelector('textarea').disabled", "chat ready");
  await js("document.querySelector('textarea').focus()");
  await send("Input.insertText", { text: question });
  for (const type of ["keyDown", "keyUp"])
    await send("Input.dispatchKeyEvent", { type, key: "Enter", code: "Enter", windowsVirtualKeyCode: 13 });
  await until(contains(result), question);
}
await mkdir("docs/screenshots", { recursive: true });
try {
  await send("Emulation.setDeviceMetricsOverride", {width:1280,height:960,deviceScaleFactor:1,mobile:false});
  await send("Page.navigate", { url });
  await until(contains("Build index"), "initial load");
  await click("Build index");
  await until(contains("Please upload at least one PDF"), "empty upload validation");
  const { root } = await send("DOM.getDocument");
  const { nodeId } = await send("DOM.querySelector", { nodeId: root.nodeId, selector: 'input[type=file]' });
  await send("DOM.setFileInputFiles", {
    nodeId, files: ["Atlas results.pdf", "Vega results.pdf"].map(name => resolve(".phase1/6/sample", name)),
  });
  await until(contains("Vega results.pdf"), "file upload");
  await delay(1200);
  await click("Build index");
  await until(contains("2 active documents"), "real PDF index");
  await ask("What accuracy did Atlas report?", "Atlas reported 92 percent accuracy");
  await js("[...document.querySelectorAll('summary')].find(e=>e.innerText.includes('Supporting passages')).click()");
  await until(contains("Atlas results.pdf · page 2"), "expanded source");
  await screenshot("cited-answer");
  await mode("Compare");
  await ask("What accuracy did Atlas and Vega report?", "Vega reported 85 percent accuracy");
  await screenshot("comparison");
  await mode("Summarize");
  await ask("summary", "Synthetic evaluation results");
  await mode("Ask");
  await ask("difference Accuracy for Atlas vs Vega", "7 percentage points");
  await ask("What revenue did Atlas report?", "Insufficient matching evidence");
  await click("Clear conversation");
  await until("!document.querySelector('[data-testid=stChatMessage]')", "history cleared");
  await send("Emulation.setDeviceMetricsOverride", {width:390,height:844,deviceScaleFactor:1,mobile:true});
  await delay(600);
  const viewport = await js("({screen:innerWidth, page:document.documentElement.scrollWidth})");
  assert(viewport.page <= viewport.screen, "No horizontal page overflow");
  await screenshot("mobile");
  console.log("Browser checks passed. Captured cited answer, comparison and mobile screenshots.");
} finally {
  ws.close();
}
