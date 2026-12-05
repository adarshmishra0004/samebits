// Dev tool: screenshot a dashboard URL with headless Chrome over the DevTools protocol, waiting until a CSS selector
// exists (so DuckDB-WASM has finished). Needs Google Chrome; uses Node's built-in WebSocket (Node >= 22).
//   node scripts/screenshot.mjs "http://127.0.0.1:4173/#/diff" screenshots/item-diff.png ".cols .turn" [width=1440]
import { spawn } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [url, out, selector = "main", width = "1440"] = process.argv.slice(2);
if (!url || !out) { console.error("usage: screenshot.mjs <url> <out.png> [selector] [width]"); process.exit(2); }
const chrome = process.env.CHROME || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const port = 9300 + Math.floor(Math.random() * 500);
const proc = spawn(chrome, ["--headless=new", "--disable-gpu", "--hide-scrollbars", `--remote-debugging-port=${port}`,
  `--user-data-dir=${mkdtempSync(join(tmpdir(), "samebits-shot-"))}`, "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const done = (code) => { try { proc.kill(); } catch { /* already gone */ } process.exit(code); };

let target;
for (let i = 0; i < 100 && !target; i++) {
  try { target = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((t) => t.type === "page"); } catch { /* not up yet */ }
  if (!target) await sleep(150);
}
if (!target) { console.error("Chrome did not start"); done(1); }

const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((r) => (ws.onopen = r));
let id = 0;
const pending = new Map();
ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); } };
const send = (method, params = {}) => new Promise((res) => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
const evalJs = async (expr) => (await send("Runtime.evaluate", { expression: expr, returnByValue: true })).result?.result?.value;

await send("Emulation.setDeviceMetricsOverride", { width: Number(width), height: 900, deviceScaleFactor: 1, mobile: false });
await send("Page.navigate", { url });
let ok = false;
for (let i = 0; i < 240 && !ok; i++) { await sleep(250); ok = await evalJs(`!!document.querySelector(${JSON.stringify(selector)})`); }
if (!ok) console.error(`warning: selector ${selector} never appeared; capturing anyway`);
await sleep(800);
const h = Math.min(4000, await evalJs("Math.ceil(document.documentElement.scrollHeight)"));
await send("Emulation.setDeviceMetricsOverride", { width: Number(width), height: h, deviceScaleFactor: 1, mobile: false });
await sleep(300);
const shot = await send("Page.captureScreenshot", { format: "png" });
writeFileSync(out, Buffer.from(shot.result.data, "base64"));
console.log(`wrote ${out} (${width}x${h})`);
done(0);
