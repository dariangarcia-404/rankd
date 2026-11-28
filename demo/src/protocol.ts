// Messages between the page and the engine worker, and the JSON shapes the
// wasm engine (crates/rankd-wasm/src/engine.rs) reads and writes.

export interface Request {
  user?: number;
  topics: number[];
  seeds: number[];
  k: number;
  candidates: number;
  ef: number;
  quantized: boolean;
  diversity: number;
  trace: boolean;
  budget_ms: number;
}

export interface Item {
  id: number;
  category: number;
  score: number;
  retrieval: number;
  log_popularity: number;
  age: number;
}

export interface Timings {
  query: number;
  retrieve: number;
  features: number;
  rank: number;
  rerank: number;
  total: number;
  exact: number;
  reps: number[];
}

export interface Response {
  items: Item[];
  candidates: number[];
  timings_us: Timings;
  recall: number;
  ef: number;
  quantized: boolean;
  evaluated: number;
  expansions: number;
}

export interface BuildReport {
  items: number;
  dim: number;
  m: number;
  ef_construction: number;
  build_ms: number;
  quantize_ms: number;
  max_level: number;
  nodes_per_level: number[];
  mean_degree_layer0: number;
  unreachable_layer0: number;
  vector_bytes: number;
  graph_bytes: number;
  code_bytes: number;
}

export interface SampleUser {
  row: number;
  trained_id: number;
  top_topics: number[];
}

export interface Meta {
  topics: string[];
  users: SampleUser[];
  layout: string;
  metrics?: {
    ranking?: { auc?: number; auc_oracle?: number };
    retrieval?: Record<string, number>;
  };
}

export type ToWorker =
  | { type: "init"; catalog: string; m: number; efConstruction: number }
  | { type: "recommend"; id: number; req: Request };

export type FromWorker =
  | { type: "progress"; stage: "download" | "decode" | "build"; loaded?: number; total?: number }
  | {
      type: "loaded";
      n: number;
      meta: Meta;
      xy: Uint16Array;
      categories: Uint32Array;
      downloadBytes: number;
      decodeMs: number;
    }
  | { type: "built"; report: BuildReport; levels: Uint8Array }
  | { type: "result"; id: number; resp: Response; trace: Uint32Array }
  | { type: "error"; id?: number; message: string };
