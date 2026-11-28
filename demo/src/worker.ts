// The engine runs here, off the main thread, so the page keeps drawing at
// 60 fps while the index builds and while requests are timed.

import init, { Demo } from "./pkg/rankd_wasm.js";
import type { FromWorker, ToWorker } from "./protocol";

const scope = self as unknown as DedicatedWorkerGlobalScope;
let demo: Demo | null = null;

function post(msg: FromWorker, transfer: Transferable[] = []): void {
  scope.postMessage(msg, transfer);
}

async function download(url: string): Promise<Uint8Array> {
  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error(`fetching ${url}: HTTP ${res.status}`);
  const total = Number(res.headers.get("content-length")) || undefined;
  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    post({ type: "progress", stage: "download", loaded, total });
  }
  const bytes = new Uint8Array(loaded);
  let at = 0;
  for (const c of chunks) {
    bytes.set(c, at);
    at += c.length;
  }
  return bytes;
}

// The catalogue ships gzipped. A server that sends it with
// `Content-Encoding: gzip` has already inflated it; check the magic bytes.
async function gunzipIfNeeded(bytes: Uint8Array): Promise<Uint8Array> {
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return bytes;
  const stream = new Blob([bytes as BlobPart]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

async function start(catalog: string, m: number, efConstruction: number): Promise<void> {
  const wasm = init({ module_or_path: new URL("./rankd_wasm_bg.wasm", import.meta.url) });
  const packed = await download(catalog);
  await wasm;
  post({ type: "progress", stage: "decode" });
  const t0 = performance.now();
  demo = new Demo(await gunzipIfNeeded(packed));
  const decodeMs = performance.now() - t0;
  const xy = demo.xy();
  const categories = demo.categories();
  post(
    {
      type: "loaded",
      n: demo.len(),
      meta: JSON.parse(demo.meta()),
      xy,
      categories,
      downloadBytes: packed.length,
      decodeMs,
    },
    [xy.buffer, categories.buffer],
  );
  post({ type: "progress", stage: "build" });
  const report = JSON.parse(demo.buildIndex(m, efConstruction));
  warmUp(demo);
  const levels = demo.levels();
  post({ type: "built", report, levels }, [levels.buffer]);
}

// Browsers first run wasm on a baseline compiler and switch hot functions to
// an optimising one after a while; without a warm-up the first requests are
// timed on the slow tier (about 3x slower here). Run every path for a moment.
function warmUp(d: Demo): void {
  const t0 = performance.now();
  for (let i = 0; performance.now() - t0 < 600; i++) {
    const req = {
      topics: [i % 24],
      seeds: [(i * 7919) % d.len()],
      k: 10,
      candidates: 100,
      ef: 64,
      quantized: i % 2 === 1,
      diversity: 0.2,
      trace: i % 4 === 0,
      budget_ms: 0,
    };
    d.recommend(JSON.stringify(req));
  }
}

scope.onmessage = (e: MessageEvent<ToWorker>) => {
  const msg = e.data;
  if (msg.type === "init") {
    start(msg.catalog, msg.m, msg.efConstruction).catch((err: unknown) =>
      post({ type: "error", message: String(err instanceof Error ? err.message : err) }),
    );
    return;
  }
  if (!demo) {
    post({ type: "error", id: msg.id, message: "engine not ready" });
    return;
  }
  try {
    const resp = JSON.parse(demo.recommend(JSON.stringify(msg.req)));
    const trace = demo.trace();
    post({ type: "result", id: msg.id, resp, trace }, [trace.buffer]);
  } catch (err) {
    post({ type: "error", id: msg.id, message: String(err instanceof Error ? err.message : err) });
  }
};
