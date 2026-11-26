# rankd

A two-stage recommender serving engine in Rust. A user id goes in; a user
tower produces a query vector, an HNSW index (written from scratch) retrieves
a few hundred candidates, a DLRM-style ranker scores them in one batched
forward pass, and an MMR step trades a little relevance for diversity before
the top-k is returned. The models are trained in PyTorch on synthetic data
with known structure and exported to safetensors; the Rust side reimplements
their forward passes and is tested for numerical parity against PyTorch.

On an Apple M5 Max, one request (200 candidates, 100k items) takes about
215 µs in-process on one thread, and the HTTP server held 16,000
requests/s at a p99 of 0.72 ms measured from the client (last measured
before online inserts were added). Items can be added while it
serves (`POST /items`); at 1,000 inserts/s the in-process p99 grows by about
30 µs. Every number in this README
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

# 4. Add an item at runtime; it is retrievable by the next request.
python3 -c 'import json; print(json.dumps({"items": [{"embedding": [0.1] * 64, "category": 3}]}))' \
  | curl -s localhost:8080/items -d @-
```

A request accepts `user_id` (required), `k` (10), `candidates` (200),
`ef_search` (server default 128; the beam is never narrower than
`candidates`), `diversity` in [0, 1] (0.2), `rerank_pool` (100) and
`exclude` (item ids filtered out inside the graph walk). The response carries
the items with ranker probability and retrieval score, and the time spent in
each stage.

`POST /items` takes `{"items": [{"embedding": [...], "category": 3,
"log_popularity": 0.0, "age": 0.0}]}` (up to 1,000 items; the last two
fields are optional) and returns the new ids. Embeddings are L2-normalised
like the trained ones. New items are searched exactly until a background
thread merges them into the graph (see [Online inserts](#online-inserts));
the ranker scores them with their own features and a cold-start item
embedding, the mean of the trained ones. The server refuses inserts with 503
and `Retry-After` while too many items wait for a merge.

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
  src/repair.rs     post-build repair: in-degree floor, strong connectivity
  src/connectivity.rs per-layer reachability diagnostics
  src/segments.rs   online inserts: frozen graph + exact delta snapshots
  src/lib.rs        frozen read-only layout, search API, extend, invariant checks
  src/io.rs         versioned binary format, validated on load
  tests/            proptest properties
crates/rankd/    serving engine
  src/model/        pure-Rust Linear / Embedding, DLRM ranker, user tower
  src/pipeline.rs   the five stages, request validation, per-stage timing
  src/catalog.rs    live item catalog: lock-free snapshots, inserts, merges
  src/server.rs     axum handlers, inline and bounded-pool executors
  src/metrics.rs    lock-free Prometheus histograms
  src/bin/          loadgen, index-bench, insert-bench
  tests/            parity, pipeline and HTTP tests on committed tiny fixtures
train/           data generation, training, export (PyTorch)
scripts/bench.sh reproduces the Results section
```

## Results

Machine: Apple M5 Max (6 "super" + 12 "performance" cores), 128 GB, macOS.
The machine was shared with other jobs during these runs; `scripts/bench.sh`
records the load average (5.2 at the start of the run reported here, after
waiting out a period above 20 that inflated an earlier run's latencies by
about 40%). Data: the
default synthetic set, 50,000 users, 100,000 items, 10M impressions; 64-d
retrieval embeddings, 32-d ranker embeddings.

The raw output of the run reported here, and the manifest of the benchmarked
model, are in [`results/`](results/). The HTTP and criterion tables were not
re-measured after the index and catalog changes described below (see the
note under [HTTP, open loop](#http-open-loop)). Reproduce everything below
except the criterion section with:

```sh
GEOMETRY=1 scripts/bench.sh   # writes bench-results/; about 12 minutes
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

Build with M=16, ef_construction=200: 1.3 s on 18 threads, 15.3 s on one
(the same run's M sweep took 2.6 s for the same build, so parallel build time
varies by about 2x between runs). Vectors 25.6 MB, graph 14.2 MB, every
layer strongly connected.

| ef_search | recall@10 | p50 µs | p99 µs | queries/s/thread |
|---:|---:|---:|---:|---:|
| 10 | 0.964 | 5.0 | 11.4 | 190,673 |
| 16 | 0.979 | 6.8 | 13.4 | 141,420 |
| 32 | 0.994 | 11.6 | 20.5 | 83,994 |
| 64 | 0.999 | 21.0 | 32.3 | 46,727 |
| 128 | 0.9999 | 39.6 | 64.7 | 24,442 |
| 256 | 1.0000 | 77.6 | 120.5 | 12,429 |
| exact scan | 1 | 713 | 1,142 | 1,339 |

The serving path retrieves 200 candidates. Before the connectivity fix
(next section) recall@200 stopped at 0.997 from ef_search=400 on; now it
keeps rising to 1:

| ef_search | recall@200 before | recall@200 now | p50 µs | p99 µs |
|---:|---:|---:|---:|---:|
| 200 | 0.995 | 0.997 | 68.6 | 106.8 |
| 300 | 0.997 | 0.9995 | 101.8 | 157.5 |
| 400 | 0.997 | 0.9999 | 131.5 | 194.2 |
| 600 | 0.997 | 1.0000 | 183.1 | 276.2 |
| exact scan | 1 | 1 | 749 | 1,227 |

("before" is the previous version of this table, same model and queries;
latency is unchanged within run-to-run noise.)

M sweep at ef_search=64: M=8 gives recall@10 0.991 (7.8 MB graph, 1.3 s
build), M=16 0.999 (14.2 MB, 2.6 s), M=32 0.998 (26.9 MB, 4.0 s, and slower
queries). M=16 is the default.

### Index connectivity

`index-bench --diagnose` builds the index three ways and reports, per
layer, the nodes with no incoming edge, the nodes unreachable from the
entry point, the nodes that cannot reach it, and recall with a beam as wide
as the index (which finds everything reachable from where the search
enters the base layer). On the previous code
([`results/connectivity-before.txt`](results/connectivity-before.txt)):

| build | layer 0: in-degree 0 / unreachable | layer 1: unreachable | full-beam recall@200 | recall@200, ef 600 to 5,000 |
|---|---:|---:|---:|---:|
| previous, no repair | 79 / 148 | 3 | 0.9996 | 0.9996 |
| previous, with repair | 0 / 0 | 4 | 1.0000 | 0.9984 (flat) |
| now, no repair | 0 / 0 | 0 | 1.0000 | 1.0000 |
| now, with repair (default) | 0 / 0 | 0 | 1.0000 | 1.0000 |

No node was ever unable to reach the entry point, so the README's earlier
explanation of the plateau ("reachable but not strongly connected") was
wrong: after the old repair the base layer *was* strongly connected, and a
full-width beam found every true neighbour. The misses at ef_search 600 to
5,000 were 15 items with a mean in-degree of 4.4 (80% at 2 or less, against
25.6 on average), whose few incoming edges came from outside their own
neighbourhood: a search near them never expands those nodes.

They were produced by a race in the parallel build. An insert linked its
layers top-down, so another insert could reach it on layer l while its
lists below l were still empty, descend into it, find it as its only
candidate and keep a single link; such nodes had out-degree 1 and almost no
incoming edges. Inserts now search all layers first and link bottom-up, so
a node becomes reachable on a layer only after its lists below are filled.
With that change alone every layer is strongly connected on this data, the
share of items with in-degree 2 or less rounds to 0.0% (0.1% before), and
the 3 remaining misses at ef_search=600
(of 400,000 results) are ordinary beam-search misses.

The repair is kept as a guarantee for other data and for inserts: it gives
every node at least four incoming edges from its nearest neighbours where
the lists allow, then makes every layer strongly connected (local fixes,
then linking the strongly connected components into a cycle, which always
succeeds). On this index it changes a handful of upper-layer edges (8 in
one build) and none on the base layer. Property tests assert strong
connectivity on every layer, with duplicates and `m` down to 2.

### Online inserts

`insert-bench`: four threads call `recommend` in a closed loop (200
candidates) while one thread inserts items in batches of 10 at a target
rate, 10 s per rate, each rate on a fresh engine. New items are perturbed
copies of random trained items (noise of norm about 0.2 on unit vectors,
same category). Defaults: merge at 1,024 unmerged items on two threads,
refuse inserts at 4,096 unmerged.

| insert target (items/s) | achieved | insert call p50 / p99 µs | refused calls | merges (mean s) | most unmerged | req/s | retrieve p50 / p99 µs | total p50 / p99 µs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | | 0 | 0 | 0 | 12,487 | 108.9 / 183.0 | 316.7 / 421.1 |
| 1,000 | 1,000 | 15.0 / 58.2 | 0 | 9 (0.36) | 1,400 | 11,654 | 130.0 / 209.4 | 340.2 / 450.3 |
| 2,000 | 2,000 | 16.8 / 55.6 | 0 | 18 (0.37) | 1,840 | 10,730 | 149.6 / 231.4 | 372.2 / 479.7 |
| 5,000 | 3,790 | 12.7 / 36.0 | 10,854 | 17 (0.57) | 4,090 | 9,273 | 198.5 / 283.9 | 427.5 / 548.4 |
| as fast as accepted | 3,807 | 10.2 / 30.2 | 13,072 | 17 (0.57) | 4,090 | 9,165 | 199.8 / 283.9 | 429.8 / 553.0 |

An insert call takes about 15 µs (validation, normalisation, a copy of at
most one 16 KB chunk, a pointer swap). The sustained rate is set by the
merge: inserting into a graph of 10^5 nodes costs a few hundred microseconds
per item per thread, plus 0.15 to 0.2 s per merge to copy, freeze and
repair the graph, so with two merge threads about 3,800 items/s get through and
faster bursts are refused once 4,096 items wait. Query cost grows with the
unmerged delta, which every request scans exactly, and with the merge
threads taking cores: at 1,000 inserts/s the end-to-end p99 grows by 29 µs,
at saturation by 132 µs.

Recall@200 of 1,000 user queries against exact search over all items,
after the "as fast as accepted" phase (138,070 items, 38,070 inserted):

| index | recall@200, ef 200 | recall@200, ef 400 | inserted items in the true top 200 found, ef 200 |
|---|---:|---:|---:|
| before any insert (100,000 items) | 0.998 | 0.9999 | |
| 1,150 still unmerged (exact delta) | 0.970 | 0.993 | 0.912 |
| everything merged | 0.969 | 0.993 | 0.907 |
| fresh build of the same 138,070 items | 0.969 | 0.993 | 0.908 |

Merging loses nothing against building from scratch. The drop from 0.998 is
the data: every inserted item is a near-copy of an existing one, so the
true top 200 becomes a dense cluster of near-ties, which a beam of 200
resolves worse; a fresh build has the same problem.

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
| without centering penalty / item bias | 0.213 | 0.752 | 0.311 | 0.878 | 0.411 |
| default (with both) | 0.214 | 0.749 | 0.999 | n/a | 0.997 |

(The index columns were re-measured with the current index on the same two
trained models; the connectivity fix moved them by about 0.01. The first two
columns come from the training runs.)

Model quality is unchanged, while the beam needed for a given recall shrinks
by two orders of magnitude: the default model reaches recall@10 0.964 at
ef_search=10, the other 0.878 at ef_search=1024. Before that, a third of the items had a near-duplicate
(cosine > 0.999) because items with no training clicks collapsed onto one
point per category, which fragmented the graph; the item tower now also reads
a content vector.

### Pipeline, in process

`loadgen inproc`: closed loop, random users, 200 candidates, k=10,
diversity 0.2, 10 s after a 2 s warm-up.

| stage (1 thread, 4,536 req/s) | p50 µs | p99 µs | p99.9 µs |
|---|---:|---:|---:|
| user tower | 1.8 | 2.8 | 8.6 |
| retrieve (HNSW, top-200) | 76.0 | 126.7 | 156.8 |
| features | 2.8 | 7.5 | 11.4 |
| rank (200 rows) | 119.4 | 156.5 | 181.8 |
| re-rank (MMR) | 14.0 | 21.5 | 33.4 |
| **total** | **215.0** | **300.8** | **357.1** |

With 4 threads: 12,810 req/s, p99 412 µs. With 8: 16,833 req/s, p99 633 µs.
The request now loads a catalog snapshot and reads item features through it
(so inserted items work); the features stage went from 2.4 to 2.8 µs at
p50, and the other stages are within run-to-run noise of the previous run.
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

This table is from the previous version and was not re-measured. Both
attempts in this round ran while other jobs loaded the machine: server-side
stage times at 12,000 req/s were about 1.7x the in-process ones (the ranker
stage, whose code did not change, included), and at 16,000 req/s the load
generator stalled with tens of thousands of open connections and had to be
killed. The in-process table above, from the quieter run, is the
comparison to trust for the request path.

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

`cargo bench`, run separately from the script above, on the previous version
(not re-run; the HNSW build changed since, see
[Index connectivity](#index-connectivity)):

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

The implementation follows the paper with additions, each driven by a
measurement: neighbour lists are refilled with heuristic-rejected candidates
(`keep_pruned`, which keeps near-duplicate data navigable); construction
runs on all cores with one mutex per adjacency list, after which the graph is
frozen into flat arrays and queried without locks; inserts link their layers
bottom-up (see [Index connectivity](#index-connectivity) for the race this
fixes); and a post-build repair guarantees that every layer is strongly
connected and that every node has at least four incoming edges from its
neighbourhood where the lists allow it. Strong connectivity is a proved
property of the repair (local fixes first, then the strongly connected
components linked into a cycle) and is property-tested on adversarial data
down to `m = 2`.

**Online inserts: delta plus merge, not a concurrent graph.** Inserting
into the frozen graph in place would need atomics or locks on every
adjacency list the query path reads, growable vector storage with safe
reclamation, and would let readers see half-linked nodes. Instead new items
go into a small append-only delta that every query scans exactly (so a new
item is found from its first request, with recall 1), and a background
thread inserts the delta into a copy of the graph with the normal build
code, repairs it, and swaps it in. Readers load one immutable snapshot per
request through `arc-swap` and never wait; the frozen layout and its search
loop are untouched. The costs are a merge that copies the whole graph
(cheap at 10^5 items, not at 10^8), a query cost proportional to the delta,
and a sustained insert rate bounded by merge throughput; the defaults cap
the delta at 4,096 items and refuse inserts beyond that rather than let
query latency grow.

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

**Concurrency.** The models and trained features are immutable after load
and shared behind an `Arc`. The item catalog (index plus the features of
inserted items) is an immutable snapshot behind an atomically swapped `Arc`
(`arc-swap`): a request loads it without locking and keeps it for its whole
run, and `POST /items` and the background merge publish new snapshots.
There are no locks on the request path. The pipeline is CPU-bound and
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
* Index updates: inserts exist (delta plus background merge), deletes do
  not; they would be a tombstone filter in the graph walk plus removal at
  merge time. Merges copy the whole graph, which is fine at 10^5 items and
  too slow at 10^7, where the graph would be split into segments merged
  LSM-style.
* Candidate generation from more than one source (ANN, trending, recently
  engaged), merged before ranking.
* Model rollout: versioned artifacts, parity and shadow traffic before a
  model takes live traffic.

## Known gaps

* All data is synthetic. The generator has topic structure, popularity skew
  and position bias, but real logs are messier, and the ranker's AUC gap to
  its ceiling here says nothing about real data.
* Benchmarks ran on a laptop that other jobs were also using (see the load
  averages quoted with each table); repeated runs move by 10-30%, and more
  when the load is high. Load generator and server shared the machine, and
  HTTP ran over loopback, so network cost is not included.
* Recall@200 no longer plateaus below 1 on the trained embeddings, but the
  graph only guarantees that every item *can* be reached. Recall at a given
  beam still depends on the data: after inserting 38% more items that are
  near-copies of existing ones, recall@200 at ef_search=200 falls from 0.998
  to 0.969, the same as a fresh build of the grown set, and needs
  ef_search=400 to get back to 0.993.
* The HTTP and criterion tables predate this round's index and catalog
  changes (see [HTTP, open loop](#http-open-loop)).
* Inserts only: no deletes or updates of items. Inserted items live in
  memory; `--index-cache` holds only the trained items, and a restart loses
  the inserts.
* Every request scans the unmerged delta exactly, so retrieval gets slower
  as it fills (capped by `--max-unmerged`, default 4,096). The sustained
  insert rate is bounded by merge throughput, about 3,800 items/s with the
  default two merge threads; faster bursts are refused with 503 once the
  delta is full. Each merge copies the whole graph, which does not scale
  past a few million items.
* Inserted items have no learned ranker embedding: they are scored with the
  mean item embedding plus their own features until the ranker is retrained.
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
every layer strongly connected after repair even with duplicates and `m = 2`,
sorted unique results with exact distances, exactness of a full-width beam,
filtered search, serialisation round trips), for online inserts (repeated
`extend` keeps the graph valid, strongly connected and exact at full width;
search over graph plus delta is correct before and after merges and finds
every inserted vector; filters apply to delta rows; recall near inserted
items matches a fresh build) and for MMR, parity against committed PyTorch fixtures
(`train/rankd_train/fixtures.py` regenerates them), and pipeline and HTTP
tests on a tiny committed model, including inserts, backpressure, merges and
requests running concurrently with inserts and background merges. There is
no `unsafe` code; the workspace sets `unsafe_code = "forbid"`.

## License

Apache-2.0. See [LICENSE](LICENSE).
