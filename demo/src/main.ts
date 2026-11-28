// The page: state, controls, results, and the map. The engine itself runs in
// worker.ts; every number shown here comes back from the wasm module.

import { MapView, parseTrace, type Theme } from "./map";
import type { BuildReport, FromWorker, Item, Meta, Request, Response, ToWorker } from "./protocol";

declare const __REPO_URL__: string;

const $ = <T extends HTMLElement = HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`#${id} missing`);
  return el as T;
};

// ---------------------------------------------------------------- theme --

const THEME_KEY = "rankd-demo-theme";

function storedTheme(): "dark" | "light" {
  try {
    return localStorage.getItem(THEME_KEY) === "light" ? "light" : "dark";
  } catch {
    return "dark";
  }
}

function applyTheme(t: "dark" | "light", persist = true): void {
  document.documentElement.dataset.theme = t;
  if (!persist) return;
  try {
    localStorage.setItem(THEME_KEY, t);
  } catch {
    /* private mode: the choice lasts for this page only */
  }
}

// 24 hues, interleaved so that neighbouring topic ids get distant colours.
function topicColours(n: number, dark: boolean): string[] {
  return Array.from({ length: n }, (_, i) => {
    const hue = (((i * 7) % n) * 360) / n + 8;
    return dark ? `hsl(${hue.toFixed(0)} 72% 64%)` : `hsl(${hue.toFixed(0)} 66% 42%)`;
  });
}

function readTheme(nTopics: number): Theme {
  const css = getComputedStyle(document.documentElement);
  const v = (name: string) => css.getPropertyValue(name).trim();
  const dark = document.documentElement.dataset.theme !== "light";
  return {
    bg: v("--bg"),
    fg: v("--fg"),
    muted: v("--muted"),
    accent: v("--accent"),
    hot: v("--hot"),
    topics: topicColours(nTopics, dark),
    pointAlpha: dark ? 0.62 : 0.7,
    dark,
  };
}

// ----------------------------------------------------------- formatting --

function us(x: number): string {
  if (!Number.isFinite(x)) return "-";
  if (x >= 1000) return `${(x / 1000).toFixed(2)} ms`;
  if (x >= 100) return `${x.toFixed(0)} µs`;
  if (x >= 10) return `${x.toFixed(1)} µs`;
  return `${x.toFixed(2)} µs`;
}

function mb(bytes: number): string {
  return `${(bytes / 1e6).toFixed(1)} MB`;
}

function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  props: Partial<HTMLElementTagNameMap[K]> & { class?: string } = {},
  ...children: (Node | string)[]
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  const { class: cls, ...rest } = props;
  if (cls) node.className = cls;
  Object.assign(node, rest);
  node.append(...children);
  return node;
}

// ---------------------------------------------------------------- state --

interface State {
  mode: "interests" | "users";
  topics: Set<number>;
  seeds: number[];
  user: number | null;
  ef: number;
  candidates: number;
  k: number;
  lambda: number;
  quantized: boolean;
  animate: boolean;
}

const state: State = {
  mode: "interests",
  topics: new Set([1, 16]),
  seeds: [],
  user: null,
  ef: 64,
  candidates: 100,
  k: 10,
  lambda: 0.8,
  quantized: false,
  animate: true,
};

let meta: Meta | null = null;
let map: MapView | null = null;
let colours: string[] = [];
let ready = false;

// ------------------------------------------------------------ the worker --

const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
const send = (msg: ToWorker) => worker.postMessage(msg);

// One request in flight at a time; while it runs, only the newest pending
// request is kept, so dragging a slider never queues stale work.
let nextId = 1;
let inFlight: { id: number; animate: boolean } | null = null;
let pending: { req: Request; animate: boolean } | null = null;

function buildRequest(): Request | null {
  const base = {
    k: Math.min(state.k, state.candidates),
    candidates: state.candidates,
    ef: state.ef,
    quantized: state.quantized,
    diversity: Math.round((1 - state.lambda) * 100) / 100,
    trace: true,
    budget_ms: 3,
  };
  if (state.mode === "users") {
    if (state.user === null) return null;
    return { ...base, user: state.user, topics: [], seeds: [] };
  }
  if (state.topics.size === 0 && state.seeds.length === 0) return null;
  return { ...base, topics: [...state.topics], seeds: [...state.seeds] };
}

function request(animate: boolean): void {
  if (!ready) return;
  const req = buildRequest();
  if (!req) {
    map?.clear();
    renderEmpty();
    return;
  }
  const wantAnim = animate && state.animate;
  if (inFlight) {
    pending = { req, animate: wantAnim || (pending?.animate ?? false) };
    return;
  }
  dispatch(req, wantAnim);
}

function dispatch(req: Request, animate: boolean): void {
  const id = nextId++;
  inFlight = { id, animate };
  send({ type: "recommend", id, req });
}

worker.onmessage = (e: MessageEvent<FromWorker>) => {
  const msg = e.data;
  switch (msg.type) {
    case "progress":
      onProgress(msg.stage, msg.loaded, msg.total);
      break;
    case "loaded":
      onLoaded(msg.n, msg.meta, msg.xy, msg.categories, msg.downloadBytes, msg.decodeMs);
      break;
    case "built":
      onBuilt(msg.report, msg.levels);
      break;
    case "result": {
      const animate = inFlight?.animate ?? false;
      inFlight = null;
      onResult(msg.resp, msg.trace, animate);
      if (pending) {
        const p = pending;
        pending = null;
        dispatch(p.req, p.animate);
      }
      break;
    }
    case "error":
      if (msg.id !== undefined) {
        inFlight = null;
        pending = null;
      }
      onError(msg.message);
      break;
  }
};

worker.onerror = (e) => onError(e.message || "the engine worker failed to start");

// ----------------------------------------------------------- lifecycle --

let downloadBytes = 0;
let decodeMs = 0;

function onProgress(stage: string, loaded?: number, total?: number): void {
  const text = $("loading-text");
  const bar = $("loading-bar");
  if (stage === "download") {
    text.textContent = `Downloading the catalogue${loaded ? `: ${mb(loaded)}` : ""}${total ? ` of ${mb(total)}` : ""}`;
    bar.style.width = total && loaded ? `${Math.min(100, (100 * loaded) / total).toFixed(0)}%` : "30%";
  } else if (stage === "decode") {
    text.textContent = "Decoding embeddings and model weights...";
    bar.style.width = "100%";
  } else if (stage === "build") {
    text.textContent = "Building the HNSW index in your browser...";
    bar.style.width = "100%";
  }
}

function onLoaded(n: number, m: Meta, xy: Uint16Array, cats: Uint32Array, bytes: number, ms: number): void {
  meta = m;
  downloadBytes = bytes;
  decodeMs = ms;
  const theme = readTheme(m.topics.length);
  colours = theme.topics;
  map = new MapView($<HTMLCanvasElement>("map"), xy, cats, m.topics.length, theme);
  // `?at=0.6` holds the search replay at 60% (used to take screenshots).
  const at = Number(params.get("at"));
  if (params.has("at") && at >= 0 && at <= 1) {
    map.freezeAt = at;
    const view = map;
    (window as unknown as { rankdSeek: (f: number) => void }).rankdSeek = (f) => view.seek(f);
  }
  setupMap(map);
  renderTopics();
  renderUsers();
  $("n-items").textContent = n.toLocaleString("en-US");
}

function onBuilt(r: BuildReport, levels: Uint8Array): void {
  map?.setLevels(levels);
  renderLayers(r);
  const levelsText = r.nodes_per_level.map((c) => c.toLocaleString("en-US")).join(" / ");
  $("build-info").innerHTML =
    `Index built in this tab: <b>${r.items.toLocaleString("en-US")}</b> × ${r.dim}-d, M=${r.m}, ` +
    `ef_construction=${r.ef_construction}, one thread, in <b>${(r.build_ms / 1000).toFixed(2)} s</b> ` +
    `(SQ8 codes +${r.quantize_ms.toFixed(0)} ms). Layers: ${levelsText} nodes; ` +
    `${r.mean_degree_layer0.toFixed(1)} links per node on layer 0; ${r.unreachable_layer0} unreachable. ` +
    `Graph ${mb(r.graph_bytes)}, vectors ${mb(r.vector_bytes)}, codes ${mb(r.code_bytes)}. ` +
    `Downloaded ${mb(downloadBytes)}, decoded in ${decodeMs.toFixed(0)} ms.`;
  ready = true;
  $("loading").classList.add("done");
  ($("replay") as HTMLButtonElement).disabled = false;
  request(true);
}

function onError(message: string): void {
  console.error(message);
  if (!ready) {
    $("loading-text").textContent = `Could not start the engine: ${message}`;
    $("loading-text").classList.add("error");
  } else {
    $("list-note").textContent = message;
  }
}

// ------------------------------------------------------------- rendering --

const STAGES: { key: keyof Response["timings_us"]; name: string; what: string }[] = [
  { key: "query", name: "Query", what: "user tower or interests" },
  { key: "retrieve", name: "Retrieve", what: "HNSW beam search" },
  { key: "features", name: "Features", what: "join item + user columns" },
  { key: "rank", name: "Rank", what: "DLRM, one batched pass" },
  { key: "rerank", name: "Re-rank", what: "MMR over the top 100" },
];

function renderStages(r: Response | null): void {
  const ol = $("stages");
  ol.replaceChildren();
  const t = r?.timings_us;
  const max = t ? Math.max(...STAGES.map((s) => t[s.key] as number)) : 1;
  STAGES.forEach((s, i) => {
    const v = t ? (t[s.key] as number) : NaN;
    const fill = el("div", { class: "fill" });
    ol.append(
      el(
        "li",
        { class: "stage" },
        el("span", { class: "n" }, String(i + 1)),
        el("span", { class: "label" }, s.name, el("small", {}, s.what)),
        el("span", { class: "us", title: t ? `mean of ${t.reps[i]} runs` : "" }, us(v)),
        el("div", { class: "track" }, fill),
      ),
    );
    requestAnimationFrame(() => (fill.style.width = t ? `${Math.max(1.5, (100 * v) / max)}%` : "0"));
  });
  $("total").innerHTML = t ? `${us(t.total)} <small>end to end</small>` : "-";
}

function renderEmpty(): void {
  renderStages(null);
  $("results").replaceChildren(el("li", { class: "empty" }, "Pick a topic, a seed item or a user to get recommendations."));
  for (const id of ["recall", "exact", "visited"]) $(id).textContent = "-";
}

function topicName(c: number): string {
  return meta?.topics[c] ?? `topic ${c}`;
}

function renderResults(items: Item[]): void {
  const ol = $("results");
  ol.replaceChildren();
  items.forEach((it, i) => {
    const li = el(
      "li",
      { class: "result" },
      el("span", { class: "rank" }, String(i + 1)),
      el(
        "span",
        { class: "title" },
        el("i", {}),
        el("span", {}, topicName(it.category), " ", el("code", {}, `#${it.id}`)),
      ),
      el(
        "span",
        { class: "meta" },
        `cos ${it.retrieval.toFixed(3)} · pop ${it.log_popularity.toFixed(1)} · age ${it.age.toFixed(2)}`,
      ),
      el(
        "span",
        { class: "score", title: "Ranker click probability" },
        `p ${it.score.toFixed(3)}`,
        el("span", { class: "bar" }, el("div", {})),
      ),
    );
    li.style.setProperty("--c", colours[it.category]);
    (li.querySelector(".bar div") as HTMLElement).style.width = `${(100 * it.score).toFixed(0)}%`;
    li.addEventListener("mouseenter", () => map?.setHover(it.id));
    li.addEventListener("mouseleave", () => map?.setHover(-1));
    ol.append(li);
  });
  $("list-note").textContent = `${items.length} items, λ=${state.lambda.toFixed(2)}`;
}

function onResult(r: Response, trace: Uint32Array, animate: boolean): void {
  renderStages(r);
  renderResults(r.items);
  const t = r.timings_us;
  $("recall-k").textContent = String(r.candidates.length);
  $("recall").textContent = r.recall.toFixed(3);
  const ratio = t.exact / t.retrieve;
  $("exact").textContent =
    ratio >= 1.5 ? `${us(t.exact)} (${ratio.toFixed(0)}× slower)` : `${us(t.exact)} (${ratio.toFixed(1)}×)`;
  $("visited").textContent = `${r.evaluated.toLocaleString("en-US")} of ${map?.size.toLocaleString("en-US")} (${r.expansions} hops)`;
  $("ef-out").textContent = r.ef > state.ef ? `${state.ef} → beam ${r.ef}` : String(state.ef);
  map?.show(
    parseTrace(trace),
    r.candidates,
    r.items.map((i) => i.id),
    animate,
  );
}

let layerEls: HTMLElement[] = [];
let shownLayer: number | null = -1;

function renderLayers(r: BuildReport): void {
  const box = $("layers");
  box.replaceChildren();
  layerEls = [];
  for (let l = r.max_level; l >= 0; l--) {
    const e = el(
      "div",
      { class: l === 0 ? "layer base" : "layer" },
      `L${l} `,
      el("b", {}, r.nodes_per_level[l].toLocaleString("en-US")),
    );
    layerEls[l] = e;
    box.append(e);
  }
}

function showLayer(level: number | null): void {
  if (level === shownLayer) return;
  shownLayer = level;
  layerEls.forEach((e, l) => e.classList.toggle("on", l === level));
  $("hud-note").textContent =
    level === null
      ? ""
      : level > 0
        ? `Layer ${level}: greedy descent over the sparse upper layer`
        : "Layer 0: beam search over every item";
}

function renderTopics(): void {
  if (!meta) return;
  const box = $("topics");
  box.replaceChildren();
  meta.topics.forEach((name, i) => {
    const b = el("button", { class: "chip", type: "button" }, el("i", {}), name);
    b.style.setProperty("--c", colours[i]);
    b.setAttribute("aria-pressed", String(state.topics.has(i)));
    b.addEventListener("click", () => {
      if (state.topics.has(i)) state.topics.delete(i);
      else state.topics.add(i);
      b.setAttribute("aria-pressed", String(state.topics.has(i)));
      request(true);
    });
    box.append(b);
  });
}

function renderSeeds(): void {
  const box = $("seeds");
  box.replaceChildren();
  for (const s of state.seeds) {
    const c = map?.categories[s] ?? 0;
    const b = el("button", { class: "chip", type: "button", title: "Remove seed" }, el("i", {}), `#${s} ×`);
    b.style.setProperty("--c", colours[c]);
    b.setAttribute("aria-pressed", "true");
    b.addEventListener("click", () => toggleSeed(s));
    box.append(b);
  }
  map?.setSeeds(state.mode === "interests" ? state.seeds : []);
}

function renderUsers(): void {
  if (!meta) return;
  const box = $("user-list");
  box.replaceChildren();
  for (const u of meta.users) {
    const b = el(
      "button",
      { class: "user", type: "button" },
      `User ${u.trained_id}`,
      el("small", {}, u.top_topics.map(topicName).join(", ")),
    );
    b.setAttribute("aria-pressed", String(state.user === u.row));
    b.addEventListener("click", () => {
      state.user = u.row;
      for (const other of box.children) other.setAttribute("aria-pressed", String(other === b));
      request(true);
    });
    box.append(b);
  }
}

function setMode(mode: State["mode"]): void {
  state.mode = mode;
  $("mode-interests").setAttribute("aria-selected", String(mode === "interests"));
  $("mode-users").setAttribute("aria-selected", String(mode === "users"));
  $("interests").hidden = mode !== "interests";
  $("users").hidden = mode !== "users";
  if (mode === "users" && state.user === null && meta?.users.length) {
    state.user = meta.users[0].row;
    renderUsers();
  }
  renderSeeds();
  request(true);
}

function toggleSeed(id: number): void {
  if (state.mode !== "interests") setMode("interests");
  const at = state.seeds.indexOf(id);
  if (at >= 0) state.seeds.splice(at, 1);
  else state.seeds = [...state.seeds, id].slice(-8);
  renderSeeds();
  request(true);
}

// -------------------------------------------------------------- the map --

function setupMap(m: MapView): void {
  const canvas = $<HTMLCanvasElement>("map");
  const tip = $("tooltip");
  m.onLayer = showLayer;

  const pointers = new Map<number, { x: number; y: number }>();
  let dragged = false;
  let pinch = 0;

  const hoverAt = (x: number, y: number) => {
    const i = m.pick(x, y);
    m.setHover(i);
    if (i < 0) {
      tip.hidden = true;
      return;
    }
    const [sx, sy] = m.screenOf(i);
    tip.hidden = false;
    tip.style.left = `${sx}px`;
    tip.style.top = `${sy}px`;
    const lvl = levelsOf(i);
    tip.textContent = `${topicName(m.categories[i])} · #${i}${lvl ? ` · layers 0-${lvl}` : ""} · click to ${state.seeds.includes(i) ? "remove" : "seed"}`;
  };

  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    dragged = false;
    if (pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      pinch = Math.hypot(a.x - b.x, a.y - b.y);
    }
  });
  canvas.addEventListener("pointermove", (e) => {
    const prev = pointers.get(e.pointerId);
    if (!prev) {
      if (e.pointerType === "mouse") hoverAt(e.clientX, e.clientY);
      return;
    }
    const cur = { x: e.clientX, y: e.clientY };
    pointers.set(e.pointerId, cur);
    if (pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      const d = Math.hypot(a.x - b.x, a.y - b.y);
      if (pinch > 0) m.zoomAt((a.x + b.x) / 2, (a.y + b.y) / 2, d / pinch);
      pinch = d;
      dragged = true;
      return;
    }
    const dx = cur.x - prev.x;
    const dy = cur.y - prev.y;
    if (dragged || Math.abs(dx) + Math.abs(dy) > 3) {
      dragged = true;
      m.panBy(dx, dy);
      tip.hidden = true;
    }
  });
  const end = (e: PointerEvent) => {
    const had = pointers.delete(e.pointerId);
    if (pointers.size < 2) pinch = 0;
    if (had && !dragged && pointers.size === 0 && e.type === "pointerup") {
      const i = m.pick(e.clientX, e.clientY, e.pointerType === "mouse" ? 14 : 22);
      if (i >= 0) toggleSeed(i);
    }
  };
  canvas.addEventListener("pointerup", end);
  canvas.addEventListener("pointercancel", end);
  canvas.addEventListener("pointerleave", () => {
    m.setHover(-1);
    tip.hidden = true;
  });
  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      m.zoomAt(e.clientX, e.clientY, Math.exp(-e.deltaY * 0.0015));
      tip.hidden = true;
    },
    { passive: false },
  );
  canvas.addEventListener("dblclick", () => m.resetView());

  new ResizeObserver(() => m.resize()).observe(canvas);

  // Render loop: draws only when something changed or the replay runs; the
  // fps readout counts frames actually drawn over the last second.
  const fpsEl = $("fps");
  let frames = 0;
  let since = performance.now();
  let drawMs = 0;
  let busy = false;
  m.onFrame = (ms) => (drawMs = Math.max(drawMs, ms));
  const loop = (now: number) => {
    if (m.needsFrame()) {
      busy ||= m.animating;
      m.frame(now);
      frames++;
    }
    if (now - since >= 1000) {
      // Report the rate only over windows where the replay ran; otherwise
      // frames are drawn on demand and a rate means nothing.
      if (busy) {
        fpsEl.textContent = `${Math.round((frames * 1000) / (now - since))} fps · ${drawMs.toFixed(1)} ms draw`;
      }
      frames = 0;
      drawMs = 0;
      busy = false;
      since = now;
    }
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}

let levelsCache: Uint8Array | null = null;
function levelsOf(i: number): number {
  return levelsCache ? levelsCache[i] : 0;
}

// ------------------------------------------------------------ controls --

function bindRange(id: string, out: string, apply: (v: number) => void, fmt: (v: number) => string = String): void {
  const input = $<HTMLInputElement>(id);
  const o = $(out);
  const update = (animate: boolean) => {
    const v = Number(input.value);
    apply(v);
    o.textContent = fmt(v);
    request(animate);
  };
  input.addEventListener("input", () => update(false));
  input.addEventListener("change", () => update(true));
  apply(Number(input.value));
  o.textContent = fmt(Number(input.value));
}

const params = new URLSearchParams(location.search);

function init(): void {
  const forced = params.get("theme");
  if (forced === "light" || forced === "dark") applyTheme(forced, false);
  else applyTheme(storedTheme());
  if (params.has("at")) $("fps").hidden = true;
  const repo = typeof __REPO_URL__ === "string" ? __REPO_URL__ : "";
  if (repo) {
    const a = $<HTMLAnchorElement>("repo");
    a.href = repo;
    a.hidden = false;
  }
  $("theme").addEventListener("click", () => {
    applyTheme(document.documentElement.dataset.theme === "light" ? "dark" : "light");
    if (map && meta) {
      const theme = readTheme(meta.topics.length);
      colours = theme.topics;
      map.setTheme(theme);
      renderTopics();
      renderSeeds();
    }
  });
  $("mode-interests").addEventListener("click", () => setMode("interests"));
  $("mode-users").addEventListener("click", () => setMode("users"));
  $("replay").addEventListener("click", () => map?.replay());
  $("reset-view").addEventListener("click", () => map?.resetView());

  bindRange("ef", "ef-out", (v) => (state.ef = v));
  bindRange("cand", "cand-out", (v) => (state.candidates = v));
  bindRange("k", "k-out", (v) => (state.k = v));
  bindRange("lambda", "lambda-out", (v) => (state.lambda = v), (v) => v.toFixed(2));
  const sq8 = $<HTMLInputElement>("sq8");
  sq8.addEventListener("change", () => {
    state.quantized = sq8.checked;
    request(true);
  });
  const anim = $<HTMLInputElement>("animate");
  anim.addEventListener("change", () => (state.animate = anim.checked));
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    anim.checked = false;
    state.animate = false;
  }

  renderEmpty();
  send({ type: "init", catalog: new URL("catalog.bin.gz", document.baseURI).href, m: 16, efConstruction: 100 });
}

// Keep the levels for tooltips.
worker.addEventListener("message", (e: MessageEvent<FromWorker>) => {
  if (e.data.type === "built") levelsCache = e.data.levels;
});

init();
