# rankd

A two-stage recommender serving engine in Rust. A user id goes in; a user
tower produces a query vector, an HNSW index (written from scratch) retrieves
a few hundred candidates, a DLRM-style ranker scores them in one batched
forward pass, and an MMR step trades a little relevance for diversity before
the top-k is returned. The models are trained in PyTorch on synthetic data
with known structure and exported to safetensors; the Rust side reimplements
their forward passes and is tested for numerical parity against PyTorch.

On an Apple M5 Max, one request (200 candidates, 100k items) takes about
210 µs in-process on one thread, and the HTTP server holds 16,000 requests/s
at a p99 of 0.72 ms measured from the client. Every number in this README
comes from a run of `scripts/bench.sh` or `cargo bench` on that machine; see
[Results](#results).

```text
 train/  (PyTorch, offline)                     crates/  (Rust, online)
 ───────────────────────────                    ────────────────────────────────────────────────────
 interaction log                                POST /recommend {"user_id": 42, "k": 10}
 (synthetic, or MovieLens you download)                │
        │                                              ▼
        ├─ two-tower ─┬─ user tower ─────────►  1. user tower    id + segment -> 64-d unit vector
        │  (sampled   │                                ▼
        │   softmax,  └─ item embeddings ────►  2. retrieve      HNSW top-200 by cosine   (rankd-hnsw)
        │   logQ)                                      ▼
        ├─ feature tables ───────────────────►  3. features      user + item columns, retrieval score
        │                                              ▼
        └─ DLRM ranker ──────────────────────►  4. rank          one batched forward pass over 200 rows
                                                       ▼
   safetensors + manifest.json                  5. re-rank       MMR over the best 100 -> top-k
   + parity fixture                                    ▼
                                                JSON items + per-stage timings
                                                GET /metrics: per-stage latency histograms
```

## Quick start

```sh
# 1. Train (about 20 s on Apple silicon with MPS; CPU works, slower).
python -m venv .venv && . .venv/bin/activate
pip install -e 'train[dev]'
cd train && python -m rankd_train.train --out ../artifacts && cd ..

# 2. Check the Rust forward passes against PyTorch, then serve.
cargo run --release -- parity --artifacts artifacts
cargo run --release -- serve --artifacts artifacts --addr 127.0.0.1:8080

# 3. Ask for recommendations.
curl -s localhost:8080/recommend -d '{"user_id": 42, "k": 5}'
curl -s 'localhost:8080/recommend?user_id=42&k=5&diversity=0'
curl -s localhost:8080/metrics | grep 'stage="total"'
```

A request accepts `user_id` (required), `k` (10), `candidates` (200),
`ef_search` (server default 128; the beam is never narrower than
`candidates`), `diversity` in [0, 1] (0.2), `rerank_pool` (100) and
`exclude` (item ids filtered out inside the graph walk). The response carries
the items with ranker probability and retrieval score, and the time spent in
each stage.

### MovieLens

`train/rankd_train/movielens.py` reads MovieLens rating files that you
download yourself (this repository never downloads data):

```sh
mkdir -p data && cd data
curl -LO https://files.grouplens.org/datasets/movielens/ml-1m.zip && unzip ml-1m.zip && cd ..
cd train && python -m rankd_train.train --movielens ../data/ml-1m --out ../artifacts-ml1m
```

Ratings of 4 or more count as clicks, the last 20% of each user's ratings form
the test split, genres become the item category and content vector, and ML-1M
age buckets become the user segment. MovieLens has no slate positions, so the
ranker learns no position effect from it. The loader is tested on small
hand-written files in both the ML-1M (`::`) and ML-latest (`.csv`) layouts; I
have not run it on a real download in this repository.

## Layout

```text
crates/hnsw/     rankd-hnsw: the ANN index. No dependencies.
  src/distance.rs   vectorisable dot / L2 kernels
  src/build.rs      parallel construction (one mutex per adjacency list)
  src/search.rs     greedy descent, beam search, neighbour selection heuristic
  src/repair.rs     post-build reachability repair
  src/lib.rs        frozen read-only layout, search API, invariant checks
  src/io.rs         versioned binary format, validated on load
  tests/            proptest properties
crates/rankd/    serving engine
  src/model/        pure-Rust Linear / Embedding, DLRM ranker, user tower
  src/pipeline.rs   the five stages, request validation, per-stage timing
  src/server.rs     axum handlers, inline and bounded-pool executors
  src/metrics.rs    lock-free Prometheus histograms
  src/bin/          loadgen, index-bench
  tests/            parity, pipeline and HTTP tests on committed tiny fixtures
train/           data generation, training, export (PyTorch)
scripts/bench.sh reproduces the Results section
```

## Results

Machine: Apple M5 Max (6 "super" + 12 "performance" cores), 128 GB, macOS.
The machine was shared with other jobs during these runs; `scripts/bench.sh`
records the load average (5.5 at the start of the final run). Data: the
default synthetic set, 50,000 users, 100,000 items, 10M impressions; 64-d
retrieval embeddings, 32-d ranker embeddings.

The raw output of the run reported here, and the manifest of the benchmarked
model, are in [`results/`](results/). Reproduce everything below except the
criterion section with:

```sh
GEOMETRY=1 scripts/bench.sh   # writes bench-results/; about 8 minutes
cargo bench                   # criterion micro-benchmarks
```

### Model quality

From the training run that produced the benchmarked artifacts
([`results/manifest.json`](results/manifest.json)). The synthetic generator returns its ground truth, so
retrieval is also scored against true relevance, not only against logged
clicks, which mostly measure what the logging policy chose to show.

| metric (held-out last session per user) | model | baseline |
|---|---:|---:|
| retrieval: overlap of top-100 with true top-100 by relevance | 0.214 | 0.046 (most popular) |
| retrieval: recall@100 of logged clicks | 0.169 | 0.088 (most popular) |
| ranker AUC on test impressions | 0.749 | 0.674 (retrieval score), 0.585 (popularity) |
| ranker AUC using the true click probability (ceiling) | 0.806 | |

### Ranker parity with PyTorch

`rankd parity` recomputes 512 random rows (32 of them with dense inputs
scaled 8x) exported with float32 PyTorch outputs:

| output | max abs error | mean abs error |
|---|---:|---:|
| ranker logit | 4.1e-6 | 1.7e-7 |
| ranker probability | 7.2e-7 | 9.8e-9 |
| user tower embedding | 6.0e-8 | 3.5e-9 |

CI repeats this on a model trained from scratch in the same job and fails
above 1e-4.

### Index: recall vs ef_search vs latency

`index-bench`: 100,000 trained item embeddings, 2,000 queries that are real
user-tower outputs, ground truth by exact search. Recall@k counts results
within the true k-th distance (the ann-benchmarks definition). One thread.

Build with M=16, ef_construction=200: 2.2 s on 18 threads, 15.3 s on one
(7.0x). Vectors 25.6 MB, graph 14.2 MB, every node reachable after repair.

| ef_search | recall@10 | p50 µs | p99 µs | queries/s/thread |
|---:|---:|---:|---:|---:|
| 10 | 0.964 | 4.9 | 11.6 | 192,436 |
| 16 | 0.979 | 6.8 | 13.6 | 143,250 |
| 32 | 0.994 | 11.7 | 21.3 | 83,069 |
| 64 | 0.998 | 21.0 | 34.4 | 46,493 |
| 128 | 0.999 | 39.4 | 64.2 | 24,638 |
| 256 | 0.999 | 84.2 | 129.8 | 11,505 |
| exact scan | 1 | 711 | 1,198 | 1,323 |

The serving path retrieves 200 candidates:

| ef_search | recall@200 | p50 µs | p99 µs |
|---:|---:|---:|---:|
| 200 | 0.995 | 68.5 | 106.9 |
| 400 | 0.997 | 132.9 | 192.3 |
| 600 | 0.997 | 185.9 | 283.9 |
| exact scan | 1 | 757 | 1,194 |

M sweep at ef_search=64: M=8 gives recall@10 0.991 (7.8 MB graph, 1.2 s
build), M=16 0.999 (14.2 MB, 2.5 s), M=32 0.999 (26.9 MB, 3.9 s, and slower
queries). M=16 is the default.

### Embedding geometry decides ANN recall

Earlier versions of the two-tower model gave recall@10 between 0.2 and 0.4
at ef_search=64, with the index itself fine: on the same graph, queries built
from stored item vectors reached 0.995. Two properties of the model caused it:

* In-batch softmax is unchanged if one vector is added to every item
  embedding (each row's logits shift by a constant), so the mean item
  direction is unconstrained and drifts.
* The user tower encodes "globally good items" as one shared direction; in
  one intermediate model, 90% of the user embeddings' energy was in it. Every query then points the same
  way, far outside the item cloud, and the items with the highest inner
  product along that direction are scattered across the item-item graph.

Penalising the batch mean of both towers' embeddings (and giving the training
logits a per-item bias to carry global appeal instead) removes both. The
`GEOMETRY=1` part of the bench script retrains without these changes:

| two-tower variant | true-relevance overlap@100 | ranker AUC | recall@10, ef=64 | recall@10, ef=1024 | recall@200, ef=200 |
|---|---:|---:|---:|---:|---:|
| without centering penalty / item bias | 0.213 | 0.752 | 0.301 | 0.866 | 0.400 |
| default (with both) | 0.214 | 0.749 | 0.998 | n/a | 0.995 |

Model quality is unchanged, while the beam needed for a given recall shrinks
by two orders of magnitude: the default model reaches recall@10 0.964 at
ef_search=10, the other 0.866 at ef_search=1024. Before that, a third of the items had a near-duplicate
(cosine > 0.999) because items with no training clicks collapsed onto one
point per category, which fragmented the graph; the item tower now also reads
a content vector.

### Pipeline, in process

`loadgen inproc`: closed loop, random users, 200 candidates, k=10,
diversity 0.2, 10 s after a 2 s warm-up.

| stage (1 thread, 4,679 req/s) | p50 µs | p99 µs | p99.9 µs |
|---|---:|---:|---:|
| user tower | 1.7 | 2.5 | 8.0 |
| retrieve (HNSW, top-200) | 75.3 | 125.3 | 146.0 |
| features | 2.4 | 6.3 | 10.2 |
| rank (200 rows) | 114.4 | 151.9 | 162.2 |
| re-rank (MMR) | 12.6 | 19.8 | 27.9 |
| **total** | **208.9** | **288.8** | **318.2** |

With 4 threads: 13,276 req/s, p99 392 µs. With 8: 17,358 req/s, p99 612 µs.
Per-request time grows with thread count; likely causes are the threads
sharing caches and memory bandwidth, and work beyond six threads landing on
the slower core cluster.

### HTTP, open loop

`loadgen http`: requests are sent on a fixed schedule from a dedicated
pacing thread, and latency is measured from each request's scheduled send
time, so a stalled server cannot hide the stall by slowing the generator
down. Server and client run on the same machine over loopback (server: 8 I/O
threads; client: 4 runtime threads plus the pacer). 20 s per rate after 3 s
of warm-up.

| executor | target req/s | achieved | e2e p50 µs | e2e p99 µs | e2e p99.9 µs | server p99 µs |
|---|---:|---:|---:|---:|---:|---:|
| inline | 2,000 | 2,000 | 278 | 400 | 440 | 277 |
| inline | 8,000 | 8,000 | 374 | 498 | 564 | 361 |
| inline | 12,000 | 12,000 | 459 | 677 | 793 | 433 |
| inline | **16,000** | **16,000** | **491** | **717** | **897** | 462 |
| pool (8 compute threads, queue 256) | 2,000 | 2,000 | 268 | 355 | 403 | 227 |
| pool | 8,000 | 8,000 | 516 | 743 | 1,154 | 484 |
| pool | 12,000 | 12,000 | 684 | 4,076 | 6,738 | 615 |
| pool | 16,000 | 15,922 (1,563 shed) | 6,935 | 22,250 | 34,308 | 1,503 |

Inline execution wins at every rate above idle: the compute pool adds a
thread handoff per request and splits the cores into two groups that cannot
help each other. What the pool buys is explicit overload behaviour (it sheds
with 503 once its queue is full, and the outcome counter shows it), but a
256-deep queue at about 2,000 requests/s per thread holds well over 10 ms of
work, which is what the p99 at 16,000 req/s shows. The queue should be sized
from the latency budget (budget x per-thread throughput x threads), not left
at a round number. The default executor is inline.

### Diversity

`rankd diversity` over 2,000 users, k=10:

| diversity | mean ranker probability | mean pairwise cosine in list | categories per list |
|---:|---:|---:|---:|
| 0 | 0.792 | 0.677 | 1.67 |
| 0.2 (default) | 0.792 | 0.657 | 1.77 |
| 0.5 | 0.787 | 0.583 | 2.17 |

### Kernels (criterion)

`cargo bench`, run separately from the script above:

| benchmark | time |
|---|---:|
| dot product, 64-d: iterator sum / 16-accumulator kernel | 13.8 ns / 4.9 ns |
| dot product, 768-d: iterator sum / 16-accumulator kernel | 416 ns / 49 ns |
| dense layer 200x128 -> 64: one dot per output / register-tiled | 114 µs / 44 µs |
| ranker forward, batch 1 / 200 / 1000 | 1.3 µs / 104 µs / 515 µs |
| HNSW search, 50k clustered 64-d, k=10, ef=64 / exact scan | 47 µs / 366 µs |
| HNSW build, 10k clustered 64-d, 1 / 8 threads | 701 ms / 207 ms |

## Design decisions

**HNSW.** At 10^5 to 10^7 items with tight latency budgets, a graph index
gives the best recall per microsecond without a training step, and it
supports filtered search (excluded items) without post-filtering. IVF-PQ
would use far less memory and is what I would reach for at 10^8+ items or on
GPU; here the full-precision index for 100k items is 40 MB. Brute force is
the honest baseline: an exact scan of 100k 64-d vectors costs about 0.75 ms on
one core, so HNSW at recall 0.998 is about 35x cheaper.

The implementation follows the paper with three additions, each driven by a
measurement: neighbour lists are refilled with heuristic-rejected candidates
(`keep_pruned`, which keeps near-duplicate data navigable), a post-build pass
links every base-layer node not reachable from the entry point (about 150 of
100k nodes were unreachable without it; property-tested to reach zero), and
construction runs on all cores with one mutex per adjacency list, after which
the graph is frozen into flat arrays and queried without locks.

**Memory layout.** The frozen index is four arrays: vectors (row-major f32),
the base layer at a fixed stride of `1 + 2M` u32 (count then ids, so a
node's list is found by multiplication), and the sparse upper layers with a
per-node offset. The visited set is a generation-stamped array, so starting a
search costs nothing proportional to the index size. Search, ranker and
pipeline buffers live in per-thread scratch structs that grow once and are
reused. Features are stored column-wise. Ranker weights are stored
transposed and split into 16-column tiles so a 4-row x 16-column block of
outputs stays in registers.

**SIMD without `std::simd`.** `std::simd` is not stable, so the kernels are
written for LLVM's vectoriser: 16 independent partial sums (a float
reduction with one accumulator cannot legally be vectorised without
reassociation), and for dense layers a broadcast-multiply-add formulation
with no horizontal reduction at all. `f32::mul_add` is used where the target
has native FMA (always on aarch64) and avoided elsewhere, where it would
compile to a libm call. The disassembled release binary shows `fmla.4s`
in the inner loops, and the criterion numbers above compare each kernel with
the straightforward version.

**Pure-Rust forward pass instead of ONNX Runtime.** The models need
embedding lookup, dense layers, ReLU, pairwise dots and L2 normalisation.
Owning those kernels keeps the binary free of a C++ runtime and FFI, lets the
ranker run on reused buffers with no allocation, and keeps the numerics
auditable: the parity test pins them to PyTorch at about 1e-6. The cost is
that every new op is mine to write and test. With attention, larger MLPs or
GPU inference, I would switch to ONNX Runtime or TensorRT and keep the parity
test as the contract.

**Concurrency.** The `Engine` is immutable after load and shared behind an
`Arc`; there are no locks on the request path. The pipeline is CPU-bound and
takes a few hundred microseconds, so by default it runs inline on the tokio
worker that parsed the request. A bounded compute pool with load shedding is
available; the HTTP table shows what it costs.

**Position bias.** The ranker is trained with slot position as a dense
feature, and serving fixes it at the top slot, so scores are comparable
across candidates and do not inherit the logging policy's position effect.

**What I would do for production.**

* Sharding: partition items across index shards, query them in parallel and
  merge; replicate shards for throughput. User and item embedding tables
  move to a feature store with versioned snapshots.
* Feature store: an online key-value store for user and item features with
  freshness tracking, and point-in-time correct joins for training data, so
  the ranker sees at training time exactly what it will see at serving time.
* Quantised embeddings: f16 or int8 vectors with an exact re-score of the
  final candidates would halve or quarter index memory and bandwidth; product
  quantisation beyond that.
* Index updates: the index is immutable. Rebuild in the background and swap
  an `Arc` atomically for bulk updates; a small brute-force delta index for
  new items between rebuilds.
* Candidate generation from more than one source (ANN, trending, recently
  engaged), merged before ranking.
* Model rollout: versioned artifacts, parity and shadow traffic before a
  model takes live traffic.

## Caveats

* All data is synthetic. The generator has topic structure, popularity skew
  and position bias, but real logs are messier, and the ranker's AUC gap to
  its ceiling here says nothing about real data.
* Benchmarks ran on a laptop that other jobs were also using; repeated runs
  move by 10-30%. Load generator and server shared the machine, and HTTP ran
  over loopback, so network cost is not included.
* Recall@200 plateaus at about 0.997 even with wide beams: the graph is
  reachable from its entry point everywhere, but not strongly connected, so a
  search that starts in the wrong region can miss a few items.
* MPS training is not bit-reproducible, so a retrained model will show
  slightly different quality and index numbers.
* Single process, no authentication, no persistence of anything beyond an
  optional index cache file (`--index-cache`).

## Testing

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release
cd train && ruff check . && ruff format --check . && python -m pytest -q
```

The Rust tests include proptest properties for the index (graph invariants,
sorted unique results with exact distances, exactness of a full-width beam on
connected graphs, reachability after repair, filtered search, serialisation
round trips) and for MMR, parity against committed PyTorch fixtures
(`train/rankd_train/fixtures.py` regenerates them), and pipeline and HTTP
tests on a tiny committed model. There is no `unsafe` code; the workspace
sets `unsafe_code = "forbid"`.

## License

Apache-2.0. See [LICENSE](LICENSE).
