# rankd

A two-stage recommender serving engine in Rust. A user id goes in; a user
tower produces a query vector, an HNSW index (written from scratch) retrieves
a few hundred candidates, a DLRM-style ranker scores them in one batched
forward pass, and an MMR step trades a little relevance for diversity before
the top-k is returned. The models are trained in PyTorch on synthetic data
with known structure and exported to safetensors; the Rust side reimplements
their forward passes and is tested for numerical parity against PyTorch.

On an Apple M5 Max, one request (200 candidates, 100k items) takes about
110 µs in-process on one thread, and the HTTP server holds 32,000 requests/s
at a p99 of 0.31 ms measured from the client, and 40,000 at 0.33 ms; it
saturates between 40,000 and 44,000. Items can be added while it serves
(`POST /items`); at 1,000 inserts/s the in-process p99 grows by about 14 µs.
Every number in this README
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
Data: the default synthetic set, 50,000 users, 100,000 items, 10M
impressions; 64-d retrieval embeddings, 32-d ranker embeddings.

All timings below come from one `scripts/bench.sh` run and one `cargo bench`
run on an otherwise idle machine (load average 2.8 before the script and
2.9 before criterion, 2.8 after it; the script's own HTTP phases push it to
10). Earlier versions of this README were measured while a Linux VM and
other jobs were running, which slowed everything by 1.4x to 2x, kernels
included (the criterion dot product took 4.9 ns then, 2.9 ns now); every
timing has been replaced, so compare old and new versions of this file
with that in mind. Recall numbers do not depend on load.

The raw output of the run reported here, and the manifest of the benchmarked
model, are in [`results/`](results/). Reproduce everything below except the
criterion section with:

```sh
GEOMETRY=1 scripts/bench.sh   # writes bench-results/; about 15 minutes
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

Build with M=16, ef_construction=200: 0.55 s on 18 threads, 5.8 s on one
(10.6x). Vectors 25.6 MB, graph 14.2 MB, every layer strongly connected.

| ef_search | recall@10 | p50 µs | p99 µs | queries/s/thread |
|---:|---:|---:|---:|---:|
| 10 | 0.964 | 3.1 | 6.2 | 308,768 |
| 16 | 0.979 | 4.3 | 7.3 | 228,494 |
| 32 | 0.994 | 7.3 | 11.3 | 135,395 |
| 64 | 0.999 | 13.0 | 18.5 | 76,113 |
| 128 | 0.9999 | 23.7 | 30.4 | 41,821 |
| 256 | 1.0000 | 43.1 | 54.0 | 23,002 |
| exact scan | 1 | 341 | 362 | 2,939 |

The serving path retrieves 200 candidates. Before the connectivity fix
(next section) recall@200 stopped at 0.997 from ef_search=400 on; now it
keeps rising to 1:

| ef_search | recall@200 before | recall@200 now | p50 µs | p99 µs |
|---:|---:|---:|---:|---:|
| 200 | 0.995 | 0.997 | 33.2 | 42.5 |
| 300 | 0.997 | 0.9995 | 48.2 | 62.0 |
| 400 | 0.997 | 0.9999 | 60.7 | 76.6 |
| 600 | 0.997 | 1.0000 | 87.2 | 108.5 |
| exact scan | 1 | 1 | 402 | 428 |

("before" is the previous version of this table, same model and queries.)

M sweep at ef_search=64: M=8 gives recall@10 0.991 (7.8 MB graph, 0.45 s
build), M=16 0.999 (14.2 MB, 0.56 s), M=32 0.998 (26.9 MB, 0.86 s, and
slower queries). M=16 is the default.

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
| 0 | 0 | | 0 | 0 | 0 | 35,259 | 36.4 / 44.8 | 113.0 / 125.6 |
| 1,000 | 1,000 | 3.7 / 28.3 | 0 | 9 (0.11) | 1,150 | 32,800 | 42.3 / 54.7 | 121.3 / 139.4 |
| 2,000 | 2,000 | 3.5 / 26.3 | 0 | 19 (0.12) | 1,290 | 31,732 | 44.2 / 58.5 | 125.2 / 145.2 |
| 5,000 | 5,000 | 4.8 / 27.3 | 0 | 47 (0.14) | 1,820 | 29,896 | 49.0 / 66.2 | 133.1 / 155.5 |
| as fast as accepted | 9,436 | 5.1 / 27.5 | 13,066 | 44 (0.22) | 4,090 | 25,451 | 68.1 / 90.8 | 155.9 / 184.3 |

An insert call takes about 4 µs (validation, normalisation, a copy of at
most one 16 KB chunk, a pointer swap). The sustained rate is set by the
merge: inserting into a graph of 10^5 nodes costs on the order of 100 µs per
item per thread, plus a fixed cost per merge to copy, freeze and repair the
graph, so with two merge threads about 9,400 items/s get through and faster
bursts are refused once 4,096 items wait. Query cost grows with the
unmerged delta, which every request scans exactly, and with the merge
threads taking cores: at 1,000 inserts/s the end-to-end p99 grows by 14 µs,
at saturation by 59 µs.

Recall@200 of 1,000 user queries against exact search over all items,
after the "as fast as accepted" phase (194,370 items, 94,370 inserted):

| index | recall@200, ef 200 | recall@200, ef 400 | inserted items in the true top 200 found, ef 200 |
|---|---:|---:|---:|
| before any insert (100,000 items) | 0.998 | 0.9999 | |
| 2,980 still unmerged (exact delta) | 0.950 | 0.987 | 0.911 |
| everything merged | 0.948 | 0.986 | 0.906 |
| fresh build of the same 194,370 items | 0.948 | 0.987 | 0.907 |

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

| stage (1 thread, 9,243 req/s) | p50 µs | p99 µs | p99.9 µs |
|---|---:|---:|---:|
| user tower | 1.1 | 1.4 | 1.5 |
| retrieve (HNSW, top-200) | 34.6 | 43.6 | 57.9 |
| features | 0.7 | 1.1 | 1.3 |
| rank (200 rows) | 63.0 | 69.6 | 86.1 |
| re-rank (MMR) | 8.0 | 8.6 | 14.3 |
| **total** | **107.5** | **125.6** | **135.7** |

With 4 threads: 33,724 req/s, p99 131 µs. With 8: 58,337 req/s, p99 168 µs.
Per-request time grows with thread count; likely causes are the threads
sharing caches and memory bandwidth, and work beyond six threads landing on
the slower core cluster.

### HTTP, open loop

`loadgen http`: requests are sent on a fixed schedule from a dedicated
pacing thread over 64 keep-alive connections (round-robin), and latency is
measured from each request's scheduled send time, so time spent queued
behind a busy connection or a stalled server counts (no coordinated
omission). Each request times out 5 s after its scheduled time. Server and
client run on the same machine over loopback (server: 8 I/O threads; client:
4 runtime threads plus the pacer). 20 s per rate after 3 s of warm-up.

| executor | target req/s | completed in time | e2e p50 µs | e2e p99 µs | e2e p99.9 µs | server p99 µs |
|---|---:|---:|---:|---:|---:|---:|
| inline | 2,000 | all | 289 | 327 | 371 | 185 |
| inline | 8,000 | all | 149 | 171 | 184 | 127 |
| inline | 16,000 | all | 152 | 184 | 232 | 132 |
| inline | **32,000** | **all** | **224** | **314** | **352** | 204 |
| inline | 40,000 * | all | 234 | 328 | 370 | 209 |
| inline | 44,000 * | all, falling behind | 921 | 16,589 | 28,754 | 207 |
| inline | 48,000 | all, falling behind | 809,501 | 1,542,455 | 1,634,730 | 204 |
| inline | 64,000 | 47% (53% timed out) | 3,225,420 | 5,003,805 | 5,003,805 | 205 |
| pool (8 compute threads, queue 256) | 2,000 | all | 293 | 331 | 1,238 | 170 |
| pool | 8,000 | all | 161 | 186 | 217 | 132 |
| pool | 16,000 | all | 164 | 200 | 262 | 139 |
| pool | 32,000 | all | 243 | 325 | 357 | 215 |
| pool | 48,000 | all, falling behind | 166,068 | 419,693 | 430,178 | 222 |
| pool | 64,000 | 58% (42% timed out) | 3,244,294 | 5,003,805 | 5,003,805 | 223 |

\* From a separate run on the same binary a few minutes earlier
([`results/http-inline-40000.txt`](results/http-inline-40000.txt)).

The server sustains about 40,000 req/s with a sub-millisecond p99 and
saturates between 40,000 and 44,000: server-side time stays near 200 µs at
p99 at every rate, while the queue in front of it grows without bound above
that. 2,000 req/s is slower per request than 8,000 because the cores idle
between requests and caches go cold; a single request sent by hand on an
idle machine takes 200 to 450 µs of server time, against about 115 µs in a
steady stream.

The previous version of this table reported 16,000 req/s at an e2e p99 of
717 µs as the maximum, with the pool executor shedding 1,563 requests at
16,000. Two things changed. That run was on a slower, loaded machine (see
[Results](#results)); at 16,000 req/s its server time was 462 µs at p99,
against 132 µs now. And the load generator opened a new connection
whenever all open ones were busy: once the server fell behind, thousands of
connection attempts queued behind the 128-entry listen backlog with SYN
retransmits backing off for seconds, ephemeral ports ran out, and since no
request had a timeout the generator could wait forever. At 16,000 req/s on
a loaded machine that is what happened: tens of thousands of open
connections, the server idle, and the generator stuck. The fixed
connection set turns overload into measured queueing delay and timeouts.
It also caps outstanding requests at 64, so the pool's 256-deep queue never
fills here and it never sheds; inline execution is slightly faster at every
rate. The default executor is inline.

### Diversity

`rankd diversity` over 2,000 users, k=10:

| diversity | mean ranker probability | mean pairwise cosine in list | categories per list |
|---:|---:|---:|---:|
| 0 | 0.792 | 0.677 | 1.67 |
| 0.2 (default) | 0.792 | 0.657 | 1.77 |
| 0.5 | 0.787 | 0.583 | 2.17 |

### Kernels (criterion)

`cargo bench`, run separately from the script above
([`results/criterion.txt`](results/criterion.txt)):

| benchmark | time |
|---|---:|
| dot product, 64-d: iterator sum / 16-accumulator kernel | 8.9 ns / 2.9 ns |
| dot product, 768-d: iterator sum / 16-accumulator kernel | 280 ns / 31 ns |
| dense layer 200x128 -> 64: one dot per output / register-tiled | 67.7 µs / 27.5 µs |
| ranker forward, batch 1 / 200 / 1000 | 0.73 µs / 63 µs / 312 µs |
| HNSW search, 50k clustered 64-d, k=10, ef=64 / exact scan | 20.6 µs / 169 µs |
| HNSW build, 10k clustered 64-d, 1 / 8 threads | 424 ms / 77 ms |

## Design decisions

**HNSW.** At 10^5 to 10^7 items with tight latency budgets, a graph index
gives the best recall per microsecond without a training step, and it
supports filtered search (excluded items) without post-filtering. IVF-PQ
would use far less memory and is what I would reach for at 10^8+ items or on
GPU; here the full-precision index for 100k items is 40 MB. Brute force is
the honest baseline: an exact scan of 100k 64-d vectors costs about 0.34 ms on
one core, so HNSW at recall 0.999 (13 µs) is about 26x cheaper.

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
* Benchmarks ran on a laptop. The reported run was on an idle machine, but
  earlier runs with other jobs and a VM running were 1.4x to 2x slower, so
  treat the absolute timings as best case for this machine. Load generator
  and server shared the machine, and HTTP ran over loopback, so network cost
  is not included.
* Recall@200 no longer plateaus below 1 on the trained embeddings, but the
  graph only guarantees that every item *can* be reached. Recall at a given
  beam still depends on the data: after inserting 94% more items that are
  near-copies of existing ones, recall@200 at ef_search=200 falls from 0.998
  to 0.948, the same as a fresh build of the grown set, and is 0.986 at
  ef_search=400.
* Inserts only: no deletes or updates of items. Inserted items live in
  memory; `--index-cache` holds only the trained items, and a restart loses
  the inserts.
* Every request scans the unmerged delta exactly, so retrieval gets slower
  as it fills (capped by `--max-unmerged`, default 4,096). The sustained
  insert rate is bounded by merge throughput, about 9,400 items/s with the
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
