// The catalogue map: every item at its precomputed t-SNE position, and the
// HNSW walk of the last request replayed on top, layer by layer.
//
// Drawing: the 30k-point scatter is rendered once per view change into an
// offscreen canvas, grouped by colour (one fillStyle per topic); each frame
// blits it and draws only the overlay (the walk), so a frame costs well
// under a millisecond of canvas work.

export interface Step {
  level: number;
  node: number;
  evaluated: Uint32Array;
}

export interface Walk {
  entry: number;
  steps: Step[];
}

export function parseTrace(t: Uint32Array): Walk {
  const steps: Step[] = [];
  if (t.length < 2) return { entry: 0, steps };
  const entry = t[0];
  const n = t[1];
  let at = 2;
  for (let i = 0; i < n; i++) {
    const level = t[at];
    const node = t[at + 1];
    const count = t[at + 2];
    steps.push({ level, node, evaluated: t.subarray(at + 3, at + 3 + count) });
    at += 3 + count;
  }
  return { entry, steps };
}

export interface Theme {
  bg: string;
  fg: string;
  muted: string;
  accent: string;
  hot: string;
  topics: string[];
  pointAlpha: number;
  dark: boolean;
}

interface View {
  cx: number;
  cy: number;
  zoom: number;
}

interface Timeline {
  walk: Walk;
  times: Float64Array; // when each step plays, ms after start
  start: number;
  duration: number;
}

// Pacing of the replay: upper-layer hops are slow enough to follow; the
// base-layer beam (hundreds of expansions) plays in a fixed time.
const UPPER_STEP_MS = 170;
const LAYER_PAUSE_MS = 220;
const BASE_MS = 1500;
const EDGE_TRAIL = 36;

export class MapView {
  private ctx: CanvasRenderingContext2D;
  private base: HTMLCanvasElement;
  private baseCtx: CanvasRenderingContext2D;
  private baseDirty = true;
  private w = 0;
  private h = 0;
  private dpr = 1;
  private xs: Float32Array;
  private ys: Float32Array;
  private byTopic: Uint32Array[];
  private upperByLevel: Uint32Array[] = [];
  private view: View = { cx: 0.5, cy: 0.5, zoom: 1 };
  private theme: Theme;
  private grid: Uint32Array[] = [];
  private readonly G = 96;

  private timeline: Timeline | null = null;
  private candidates: Uint32Array = new Uint32Array(0);
  private results: number[] = [];
  private seeds: number[] = [];
  private hover = -1;
  private dirty = true;
  private wasPlaying = false;
  /** Holds the replay at this fraction of its length (for screenshots). */
  freezeAt: number | null = null;
  onLayer: (level: number | null) => void = () => {};
  onFrame: (ms: number) => void = () => {};

  constructor(
    private canvas: HTMLCanvasElement,
    xy: Uint16Array,
    readonly categories: Uint32Array,
    nTopics: number,
    theme: Theme,
  ) {
    const ctx = canvas.getContext("2d", { alpha: false });
    if (!ctx) throw new Error("no 2d canvas");
    this.ctx = ctx;
    this.base = document.createElement("canvas");
    const bctx = this.base.getContext("2d", { alpha: false });
    if (!bctx) throw new Error("no 2d canvas");
    this.baseCtx = bctx;
    this.theme = theme;
    const n = categories.length;
    this.xs = new Float32Array(n);
    this.ys = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      this.xs[i] = xy[2 * i] / 65535;
      this.ys[i] = xy[2 * i + 1] / 65535;
    }
    const counts = new Uint32Array(nTopics);
    for (let i = 0; i < n; i++) counts[categories[i]]++;
    this.byTopic = Array.from(counts, (c) => new Uint32Array(c));
    const fill = new Uint32Array(nTopics);
    for (let i = 0; i < n; i++) this.byTopic[categories[i]][fill[categories[i]]++] = i;
    this.buildGrid();
    this.resize();
  }

  get size(): number {
    return this.xs.length;
  }

  private buildGrid(): void {
    const G = this.G;
    const buckets: number[][] = Array.from({ length: G * G }, () => []);
    for (let i = 0; i < this.xs.length; i++) {
      const gx = Math.min(G - 1, Math.floor(this.xs[i] * G));
      const gy = Math.min(G - 1, Math.floor(this.ys[i] * G));
      buckets[gy * G + gx].push(i);
    }
    this.grid = buckets.map((b) => Uint32Array.from(b));
  }

  setLevels(levels: Uint8Array): void {
    const max = levels.reduce((a, b) => Math.max(a, b), 0);
    this.upperByLevel = [];
    for (let l = 0; l <= max; l++) {
      const ids: number[] = [];
      for (let i = 0; i < levels.length; i++) if (levels[i] >= l) ids.push(i);
      this.upperByLevel.push(Uint32Array.from(ids));
    }
  }

  setTheme(theme: Theme): void {
    this.theme = theme;
    this.baseDirty = true;
  }

  resize(): void {
    const rect = this.canvas.getBoundingClientRect();
    this.dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    this.w = Math.max(1, Math.round(rect.width * this.dpr));
    this.h = Math.max(1, Math.round(rect.height * this.dpr));
    this.canvas.width = this.w;
    this.canvas.height = this.h;
    this.base.width = this.w;
    this.base.height = this.h;
    this.baseDirty = true;
  }

  // Data space [0,1]^2 to device pixels: fit the unit square, with margins.
  private scale(): number {
    return Math.min(this.w, this.h) * 0.92 * this.view.zoom;
  }
  private px(i: number): number {
    return this.w / 2 + (this.xs[i] - this.view.cx) * this.scale();
  }
  private py(i: number): number {
    return this.h / 2 + (this.ys[i] - this.view.cy) * this.scale();
  }

  toData(clientX: number, clientY: number): [number, number] {
    const rect = this.canvas.getBoundingClientRect();
    const x = (clientX - rect.left) * this.dpr;
    const y = (clientY - rect.top) * this.dpr;
    const s = this.scale();
    return [(x - this.w / 2) / s + this.view.cx, (y - this.h / 2) / s + this.view.cy];
  }

  /** The item nearest to a client position, within `radiusPx` CSS pixels. */
  pick(clientX: number, clientY: number, radiusPx = 14): number {
    const [dx, dy] = this.toData(clientX, clientY);
    const r = (radiusPx * this.dpr) / this.scale();
    const G = this.G;
    let best = -1;
    let bestD = r * r;
    const x0 = Math.max(0, Math.floor((dx - r) * G));
    const x1 = Math.min(G - 1, Math.floor((dx + r) * G));
    const y0 = Math.max(0, Math.floor((dy - r) * G));
    const y1 = Math.min(G - 1, Math.floor((dy + r) * G));
    for (let gy = y0; gy <= y1; gy++) {
      for (let gx = x0; gx <= x1; gx++) {
        for (const i of this.grid[gy * G + gx]) {
          const d = (this.xs[i] - dx) ** 2 + (this.ys[i] - dy) ** 2;
          if (d < bestD) {
            bestD = d;
            best = i;
          }
        }
      }
    }
    return best;
  }

  screenOf(i: number): [number, number] {
    return [this.px(i) / this.dpr, this.py(i) / this.dpr];
  }

  zoomAt(clientX: number, clientY: number, factor: number): void {
    const [dx, dy] = this.toData(clientX, clientY);
    const zoom = Math.min(40, Math.max(0.8, this.view.zoom * factor));
    const k = this.view.zoom / zoom;
    this.view = { zoom, cx: dx - (dx - this.view.cx) * k, cy: dy - (dy - this.view.cy) * k };
    this.baseDirty = true;
  }

  panBy(dxCss: number, dyCss: number): void {
    const s = this.scale();
    this.view.cx -= (dxCss * this.dpr) / s;
    this.view.cy -= (dyCss * this.dpr) / s;
    this.baseDirty = true;
  }

  resetView(): void {
    this.view = { cx: 0.5, cy: 0.5, zoom: 1 };
    this.baseDirty = true;
  }

  setHover(i: number): void {
    if (i !== this.hover) this.dirty = true;
    this.hover = i;
  }

  setSeeds(seeds: number[]): void {
    this.seeds = seeds;
    this.dirty = true;
  }

  /** Whether the next animation frame has anything new to draw. */
  needsFrame(): boolean {
    return this.dirty || this.baseDirty || this.animating || this.wasPlaying;
  }

  /** Shows a request's walk, replayed (animate) or at its end state. */
  show(walk: Walk, candidates: number[], results: number[], animate: boolean): void {
    this.candidates = Uint32Array.from(candidates);
    this.results = results;
    const times = new Float64Array(walk.steps.length);
    let t = 0;
    const base = walk.steps.filter((s) => s.level === 0).length;
    const perBase = base > 0 ? BASE_MS / base : 0;
    let prevLevel = walk.steps.length ? walk.steps[0].level : 0;
    walk.steps.forEach((s, i) => {
      if (s.level !== prevLevel) {
        t += LAYER_PAUSE_MS;
        prevLevel = s.level;
      }
      times[i] = t;
      t += s.level > 0 ? UPPER_STEP_MS : perBase;
    });
    const duration = t + 350;
    this.timeline = {
      walk,
      times,
      start: animate ? performance.now() : performance.now() - duration,
      duration,
    };
    this.dirty = true;
  }

  /** Holds the replay at fraction `f` of its length. */
  seek(f: number): void {
    this.freezeAt = f;
    this.dirty = true;
  }

  replay(): void {
    if (this.timeline) this.timeline.start = performance.now();
  }

  clear(): void {
    this.timeline = null;
    this.candidates = new Uint32Array(0);
    this.results = [];
    this.dirty = true;
    this.onLayer(null);
  }

  get animating(): boolean {
    if (this.freezeAt !== null) return false;
    return !!this.timeline && performance.now() - this.timeline.start < this.timeline.duration;
  }

  private drawBase(dim: boolean): void {
    const c = this.baseCtx;
    const th = this.theme;
    c.globalAlpha = 1;
    c.fillStyle = th.bg;
    c.fillRect(0, 0, this.w, this.h);
    const size = Math.max(1, Math.round(this.dpr * (this.view.zoom > 4 ? 2.2 : 1.4)));
    const half = size / 2;
    c.globalAlpha = dim ? th.pointAlpha * 0.35 : th.pointAlpha;
    this.byTopic.forEach((ids, topic) => {
      c.fillStyle = th.topics[topic % th.topics.length];
      for (let j = 0; j < ids.length; j++) {
        const i = ids[j];
        const x = this.px(i);
        const y = this.py(i);
        if (x < -2 || y < -2 || x > this.w + 2 || y > this.h + 2) continue;
        c.fillRect(x - half, y - half, size, size);
      }
    });
    c.globalAlpha = 1;
  }

  private dimmed = false;

  /** Draws one frame; call from requestAnimationFrame. */
  frame(now: number): void {
    const t0 = performance.now();
    const tl = this.timeline;
    const elapsed = tl ? (this.freezeAt !== null ? this.freezeAt * tl.duration : now - tl.start) : Infinity;
    // How far the replay has got.
    let upto = 0;
    if (tl) {
      while (upto < tl.times.length && tl.times[upto] <= elapsed) upto++;
    }
    const playing = !!tl && elapsed < tl.duration;
    this.wasPlaying = playing;
    this.dirty = false;
    const current = tl && upto > 0 ? tl.walk.steps[upto - 1] : null;
    const layer = playing && current ? current.level : null;
    const wantDim = layer !== null && layer > 0;
    if (wantDim !== this.dimmed) {
      this.dimmed = wantDim;
      this.baseDirty = true;
    }
    if (this.baseDirty) {
      this.drawBase(this.dimmed);
      this.baseDirty = false;
    }
    const ctx = this.ctx;
    ctx.drawImage(this.base, 0, 0);
    const d = this.dpr;
    const th = this.theme;

    if (tl) {
      const steps = tl.walk.steps;
      // While on an upper layer, show that layer's nodes: the "express lanes".
      if (layer !== null && layer > 0) {
        const ids = this.upperByLevel[layer] ?? new Uint32Array(0);
        ctx.fillStyle = th.fg;
        ctx.globalAlpha = 0.55;
        const s = 2.4 * d;
        for (const i of ids) ctx.fillRect(this.px(i) - s / 2, this.py(i) - s / 2, s, s);
        ctx.globalAlpha = 1;
      }

      // Base layer: every node whose distance was computed, oldest dimmest.
      ctx.fillStyle = th.accent;
      const vs = 2.2 * d;
      let firstBase = -1;
      for (let k = 0; k < upto; k++) {
        const st = steps[k];
        if (st.level !== 0) continue;
        if (firstBase < 0) firstBase = k;
        const age = Math.min(1, (elapsed - tl.times[k]) / 600);
        ctx.globalAlpha = playing ? 0.95 - 0.55 * age : 0.4;
        for (const i of st.evaluated) ctx.fillRect(this.px(i) - vs / 2, this.py(i) - vs / 2, vs, vs);
      }
      ctx.globalAlpha = 1;

      // Recent base-layer expansions: edges to the neighbours they evaluated.
      if (playing && firstBase >= 0) {
        ctx.lineWidth = 1 * d;
        ctx.strokeStyle = th.accent;
        for (let k = Math.max(firstBase, upto - EDGE_TRAIL); k < upto; k++) {
          const st = steps[k];
          ctx.globalAlpha = 0.08 + (0.5 * (k - (upto - EDGE_TRAIL))) / EDGE_TRAIL;
          ctx.beginPath();
          const x0 = this.px(st.node);
          const y0 = this.py(st.node);
          for (const i of st.evaluated) {
            ctx.moveTo(x0, y0);
            ctx.lineTo(this.px(i), this.py(i));
          }
          ctx.stroke();
        }
        ctx.globalAlpha = 1;
      }

      // The greedy descent: the path through the upper layers.
      ctx.lineWidth = 2 * d;
      ctx.strokeStyle = th.hot;
      ctx.fillStyle = th.hot;
      ctx.beginPath();
      let started = false;
      let last = -1;
      for (let k = 0; k < upto; k++) {
        const st = steps[k];
        if (st.level === 0 && last >= 0) break;
        const x = this.px(st.node);
        const y = this.py(st.node);
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else if (st.node !== last) ctx.lineTo(x, y);
        last = st.node;
      }
      ctx.globalAlpha = playing ? 0.95 : 0.55;
      ctx.stroke();
      for (let k = 0; k < upto; k++) {
        const st = steps[k];
        if (st.level === 0) break;
        ctx.beginPath();
        ctx.arc(this.px(st.node), this.py(st.node), (2 + st.level) * d, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.globalAlpha = 1;
      if (steps.length) {
        // Entry point marker.
        const e = tl.walk.entry;
        ring(ctx, this.px(e), this.py(e), 7 * d, th.hot, 1.5 * d);
      }

      // The walk's current position.
      if (playing && current) {
        const pulse = 1 + 0.25 * Math.sin(now / 90);
        ring(ctx, this.px(current.node), this.py(current.node), 9 * d * pulse, th.fg, 2 * d);
      }

      // End state: candidates, then the final list.
      if (!playing || upto === steps.length) {
        const reveal = Math.min(1, Math.max(0, (elapsed - (tl.duration - 350)) / 350));
        const a = playing ? reveal : 1;
        ctx.globalAlpha = 0.9 * a;
        ctx.strokeStyle = th.accent;
        ctx.lineWidth = 1.2 * d;
        for (const i of this.candidates) {
          ctx.beginPath();
          ctx.arc(this.px(i), this.py(i), 3.2 * d, 0, Math.PI * 2);
          ctx.stroke();
        }
        ctx.globalAlpha = a;
        this.results.forEach((i, rank) => {
          const x = this.px(i);
          const y = this.py(i);
          ctx.beginPath();
          ctx.arc(x, y, 6.5 * d, 0, Math.PI * 2);
          ctx.fillStyle = th.hot;
          ctx.fill();
          ctx.lineWidth = 2 * d;
          ctx.strokeStyle = th.bg;
          ctx.stroke();
          ctx.fillStyle = th.bg;
          ctx.font = `700 ${8 * d}px ui-sans-serif, system-ui, sans-serif`;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(String(rank + 1), x, y + 0.5 * d);
        });
        ctx.globalAlpha = 1;
      }
      this.onLayer(layer);
    }

    // Seed items the visitor picked.
    for (const s of this.seeds) {
      const x = this.px(s);
      const y = this.py(s);
      ctx.save();
      ctx.translate(x, y);
      ctx.rotate(Math.PI / 4);
      ctx.fillStyle = th.fg;
      ctx.fillRect(-5 * d, -5 * d, 10 * d, 10 * d);
      ctx.strokeStyle = th.bg;
      ctx.lineWidth = 2 * d;
      ctx.strokeRect(-5 * d, -5 * d, 10 * d, 10 * d);
      ctx.restore();
    }
    if (this.hover >= 0) ring(ctx, this.px(this.hover), this.py(this.hover), 8 * d, th.fg, 1.5 * d);
    this.onFrame(performance.now() - t0);
  }
}

function ring(ctx: CanvasRenderingContext2D, x: number, y: number, r: number, color: string, w: number): void {
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.strokeStyle = color;
  ctx.lineWidth = w;
  ctx.stroke();
}
