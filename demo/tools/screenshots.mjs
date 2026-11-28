// Takes the README screenshots and animation frames of the demo with a
// headless Chrome, over the DevTools protocol (no dependencies; Node 20 needs
// --experimental-websocket, Node 22+ has WebSocket built in).
//
//   python3 -m http.server -d demo/dist 8931 &
//   node --experimental-websocket demo/tools/screenshots.mjs http://127.0.0.1:8931/ docs/demo
//
// Writes <out>-desktop.png, <out>-light.png, <out>-phone.png and
// <out>-frame-NN.png (the search replay held at successive fractions, which
// demo/tools/make_gif.py turns into a GIF). CHROME overrides the browser path.

import { spawn } from "node:child_process";
import { mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [base = "http://127.0.0.1:8931/", out = "docs/demo"] = process.argv.slice(2);
const chrome = process.env.CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const port = 9300 + Math.floor(Math.random() * 500);
const profile = mkdtempSync(join(tmpdir(), "rankd-shots-"));
const proc = spawn(chrome, [
  "--headless=new",
  `--remote-debugging-port=${port}`,
  `--user-data-dir=${profile}`,
  "--hide-scrollbars",
  "--no-first-run",
  "about:blank",
]);

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function target() {
  for (let i = 0; i < 100; i++) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
      const page = list.find((t) => t.type === "page");
      if (page) return page.webSocketDebuggerUrl;
    } catch {
      /* not up yet */
    }
    await sleep(100);
  }
  throw new Error("Chrome did not start");
}

const ws = new WebSocket(await target());
await new Promise((r) => ws.addEventListener("open", r, { once: true }));
let nextId = 1;
const waiting = new Map();
const errors = [];
ws.addEventListener("message", (e) => {
  const msg = JSON.parse(e.data);
  if (msg.id && waiting.has(msg.id)) {
    waiting.get(msg.id)(msg);
    waiting.delete(msg.id);
  } else if (msg.method === "Runtime.exceptionThrown") {
    errors.push(msg.params.exceptionDetails.text);
  } else if (msg.method === "Runtime.consoleAPICalled" && msg.params.type === "error") {
    errors.push(msg.params.args.map((a) => a.value ?? a.description).join(" "));
  }
});
const send = (method, params = {}) =>
  new Promise((resolve, reject) => {
    const id = nextId++;
    waiting.set(id, (m) => (m.error ? reject(new Error(`${method}: ${m.error.message}`)) : resolve(m.result)));
    ws.send(JSON.stringify({ id, method, params }));
  });
const evaluate = async (expression) =>
  (await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true })).result.value;

await send("Runtime.enable");
await send("Page.enable");

async function shot(file, url, { width, height, scale = 2, mobile = false, full = false }) {
  await send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: scale, mobile });
  await send("Page.navigate", { url });
  // Ready when the first result list is on the page.
  for (let i = 0; i < 300; i++) {
    if (await evaluate("document.querySelectorAll('.result').length > 0")) break;
    await sleep(100);
  }
  await sleep(400);
  const clip = full
    ? { x: 0, y: 0, width, height: await evaluate("document.documentElement.scrollHeight"), scale: 1 }
    : undefined;
  const { data } = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: full, clip });
  writeFileSync(file, Buffer.from(data, "base64"));
  console.log(`wrote ${file}`);
}

const at = (q) => `${base}${base.includes("?") ? "&" : "?"}${q}`;
try {
  await shot(`${out}-desktop.png`, at("at=0.62&theme=dark"), { width: 1440, height: 900 });
  await shot(`${out}-final.png`, at("at=1&theme=dark"), { width: 1440, height: 900 });
  await shot(`${out}-light.png`, at("at=1&theme=light"), { width: 1440, height: 900 });
  await shot(`${out}-phone.png`, at("at=0.62&theme=dark"), { width: 390, height: 844, scale: 3, mobile: true });
  if (process.env.FRAMES) {
    // One page load, then the replay held at successive fractions.
    const n = Number(process.env.FRAMES);
    await shot(`${out}-frame-00.png`, at("at=0&theme=dark"), { width: 1200, height: 760, scale: 1 });
    for (let i = 1; i < n; i++) {
      await evaluate(`rankdSeek(${(i / (n - 1)).toFixed(4)})`);
      await evaluate("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))");
      const { data } = await send("Page.captureScreenshot", { format: "png" });
      const file = `${out}-frame-${String(i).padStart(2, "0")}.png`;
      writeFileSync(file, Buffer.from(data, "base64"));
    }
    console.log(`wrote ${n} frames`);
  }
  if (errors.length) {
    console.error("console errors:\n" + errors.join("\n"));
    process.exitCode = 1;
  } else {
    console.log("no console errors");
  }
} finally {
  ws.close();
  proc.kill();
  await sleep(300);
  rmSync(profile, { recursive: true, force: true });
}
