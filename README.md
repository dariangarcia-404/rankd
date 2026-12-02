<h1 align="center">rankd</h1>

<p align="center">
  <b>A recommendation-serving engine in Rust</b>: HNSW written from scratch, a DLRM ranker that matches
  PyTorch to 4e-6, int8 / PQ / OPQ quantisation and a crash-safe write-ahead log, answering a request
  in about 110 µs on one core and 32,000 requests/s at a 0.31 ms p99 over HTTP.
</p>

<p align="center">
  <img src="docs/demo.gif" width="860" alt="The browser demo: the HNSW search descending through the upper layers of the graph and fanning out on the base layer of a 30,000-item catalogue, with per-stage timings and the final list.">
</p>

<p align="center">
  <a href="#try-it-in-30-seconds">Try it</a> ·
  <a href="https://dariangarcia.dev/rankd/">Live demo</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#results">Results</a> ·
  <a href="#known-gaps">Known gaps</a> ·
  <a href="docs/openapi.yaml">HTTP API</a>
</p>

## At a glance

Every number below is from this README's [Results](#results), measured on
one Apple M5 Max laptop on synthetic data (100,000 items, 64-d embeddings);
the sections there give the method, the raw output and the caveats.

| | measured | where |
|---|---|---|
| **End to end, in process** | 107.5 µs p50, 125.6 µs p99 (1 thread, 200 candidates ranked) | [Pipeline](#pipeline-in-process) |
| **HTTP throughput** | 32,000 req/s at 0.31 ms p99 from the client (40,000 at 0.33 ms); saturates at 40 to 44k | [HTTP](#http-open-loop) |
| **ANN recall vs latency** | recall@10 0.999 at 13.0 µs p50 (ef 64); recall@200 1.0000 at ef 600 | [Index](#index-recall-vs-ef_search-vs-latency) |
| **Index build** | 100,000 × 64-d in 0.55 s on 18 threads (5.8 s on one) | [Index](#index-recall-vs-ef_search-vs-latency) |
| **Memory per item** | 398 B resident (f32 + graph); 209 B with SQ8 codes and vectors on disk, same recall | [Compressed](#compressed-embeddings), [Memory](#memory-without-the-f32-vectors) |
| **Ranker parity with PyTorch** | max abs error 4.1e-6 on logits over 512 rows; CI fails above 1e-4 | [Parity](#ranker-parity-with-pytorch) |
| **What each stage buys** | retrieval: nDCG@10 0.38 → 0.79 over popularity; ranker: +2.7 points | [Ablation](#what-each-stage-buys) |
| **Durability** | `kill -9` under concurrent writes loses no acknowledged insert or delete | [Write-ahead log](#write-ahead-log) |

## Architecture

<p align="center">
  <img src="docs/architecture.svg" width="900" alt="Offline, PyTorch trains a two-tower model and a DLRM ranker and exports safetensors. Online, the Rust server runs user tower, HNSW retrieval, feature join, batched DLRM ranking and MMR re-ranking over a live catalog with a write-ahead log and snapshots. The same engine compiles to WebAssembly for the browser demo.">
</p>

Three crates: [`rankd-hnsw`](crates/hnsw) (the index, no dependencies),
[`rankd`](crates/rankd) (models, pipeline, catalog, durability, HTTP) and
[`rankd-wasm`](crates/rankd-wasm) (the same pipeline for the browser).
Training and export live in [`train/`](train); see [How it works](#how-it-works)
and [Layout](#layout).

## Try it in 30 seconds

**In a browser, no install:** [dariangarcia.dev/rankd](https://dariangarcia.dev/rankd/).
To build it locally (needs rustup, Node.js and `wasm-bindgen-cli`, see
[`demo/README.md`](demo/README.md)):

```sh
demo/build.sh && python3 -m http.server -d demo/dist 8000   # open http://localhost:8000
```

**The server, in Docker** (ships the 300-item model the tests use, so it
starts anywhere; mount trained artifacts for real numbers):

```sh
docker build -t rankd . && docker run --rm -p 8080:8080 rankd
curl -s localhost:8080/recommend -d '{"user_id": 1, "k": 5}'
curl -s localhost:8080/metrics | grep rankd_stage_duration_seconds_count
```

**With Prometheus and a Grafana dashboard:** `docker compose up --build`,
then open <http://localhost:3000> (dashboard "rankd").

**From source, with a trained model:** see [Quick start](#quick-start)
(train in about 20 s, check parity, serve).

## The browser demo

[`demo/`](demo) runs the engine in the browser: [`crates/rankd-wasm`](crates/rankd-wasm)
compiles the real `rankd-hnsw` index and the `rankd` ranker, user tower and
MMR code to wasm32 (SIMD128) and runs it in a Web Worker; the page is
vanilla TypeScript and Canvas2D, about 3.9 MB to download in all.

* Pick topics, click items on the map as seeds, or choose one of eight
  trained users (their query comes from the user tower).
* Each stage's time comes from inside the wasm module, averaged over
  repeated runs because browsers coarsen `performance.now()`; recall is
  measured against an exact scan of the same catalogue.
* The search is replayed on a t-SNE map of the 30,000 items: the greedy
  descent through the upper layers, then the beam on layer 0, then the
  candidates and the final list. The trace comes from
  `Hnsw::search_traced`, which runs the production walk on a recording
  wrapper and is tested to return exactly what `search` returns.
* Live controls: `ef_search`, candidates, k, MMR λ, and walking the graph
  on SQ8 codes.

In headless Chrome on the same laptop, the page builds the 30,000-item
index in the tab in about 1.7 s, and a request with 100 candidates takes
115 to 135 µs end to end (retrieval about 27 µs at recall@100 0.91 with a
beam of 100; ranking 100 rows 78 to 90 µs, slower than native).

<p align="center">
  <img src="docs/demo-desktop.jpg" width="49%" alt="The demo mid-search in the dark theme">
  <img src="docs/demo-light.jpg" width="49%" alt="The demo's final state in the light theme">
</p>
<p align="center">
  <img src="docs/demo-phone.jpg" width="260" alt="The demo at phone width">
</p>

## How it works

A two-stage recommender serving engine in Rust. A user id goes in; a user
tower produces a query vector, an HNSW index (written from scratch) retrieves
a few hundred candidates, a DLRM-style ranker scores them in one batched
forward pass, and an MMR step trades a little relevance for diversity before
the top-k is returned. The models are trained in PyTorch on synthetic data
with known structure and exported to safetensors; the Rust side reimplements
their forward passes and is tested for numerical parity against PyTorch.

On an Apple M5 Max, one request (200 candidates, 100k items) takes about
106 µs in-process on one thread, and the HTTP server holds 32,000 requests/s
at a p99 of 0.32 ms measured from the client, and 40,000 at 0.34 to 0.48 ms;
it saturates between 40,000 and 44,000 (means of 5 trials). Items can be added
while it serves (`POST /items`); at 1,000 inserts/s the in-process p99 grows
by about 16 µs.
Items can be deleted (`DELETE /items/{id}`): tombstones filtered inside the
graph walk, removed from the graph at the next merge. The catalog is
snapshotted to a versioned, checksummed file, changes since the snapshot go
to a write-ahead log, and both are replayed on start-up, so a `kill -9`
loses no acknowledged write. The write and admin routes need a bearer
token, from a file that can name several clients with their own scopes,
and the server can speak TLS. The graph walk can run on int8 or
product-quantised codes with an exact re-score, the f32 vectors can then
stay in a file instead of in memory, and the codes are learned again at
merge time when the inserted data drifts away from them. Every number in this README
comes from a run of `scripts/bench.sh` or `cargo bench` on that machine
(except the browser demo's, which the page measures itself); see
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

# 4. Writes need a bearer token, read from a file (or RANKD_AUTH_TOKEN),
#    never from the command line. Add an item at runtime; it is retrievable
#    by the next request. Delete one.
head -c 32 /dev/urandom | base64 > token && chmod 600 token
cargo run --release -- serve --artifacts artifacts --auth-token-file token
python3 -c 'import json; print(json.dumps({"items": [{"embedding": [0.1] * 64, "category": 3}]}))' \
  | curl -s -H "Authorization: Bearer $(cat token)" localhost:8080/items -d @-
curl -s -H "Authorization: Bearer $(cat token)" -X DELETE localhost:8080/items/17

# 5. Keep the catalog (inserts, deletes, the built graph) across restarts and
#    crashes (snapshot plus write-ahead log), walk the graph on int8 codes,
#    and keep the f32 vectors in a file next to the snapshot.
cargo run --release -- serve --artifacts artifacts --auth-token-file token \
  --snapshot catalog.snap --quantization sq8 --vectors on-disk

# 6. HTTPS (rustls), and named clients with scopes (see below).
cargo run --release -- serve --artifacts artifacts --auth-token-file tokens.json \
  --tls-cert cert.pem --tls-key key.pem
curl -s --cacert cert.pem -H "Authorization: Bearer ingest:$INGEST_TOKEN" \
  -X DELETE https://localhost:8080/items/17
```

A request accepts `user_id` (required), `k` (10), `candidates` (200),
`ef_search` (server default 128; the beam is never narrower than
`candidates`), `diversity` in [0, 1] (0.2), `rerank_pool` (the MMR pool:
`max(100, k)` when unset; an explicit value below `k` is a 400) and
`exclude` (item ids filtered out inside the graph walk). `GET /recommend`
takes the same fields except `exclude` as query parameters. The response
carries the items with ranker probability and retrieval score, and the time
spent in each stage.

`POST /items` takes `{"items": [{"embedding": [...], "category": 3,
"log_popularity": 0.0, "age": 0.0}]}` (up to 1,000 items; the last two
fields are optional) and returns the new ids. Embeddings are L2-normalised
like the trained ones, whatever their scale: the norm is recomputed in f64
when the f32 sum of squares would overflow (values above about 1.8e19) or
underflow (subnormal values), so `[2e19; 64]` and `[1e-45; 64]` index the
same as `[1.0; 64]`. A row that is all zeros or holds a non-finite value is
refused with 400. New items are searched exactly until a background
thread merges them into the graph (see [Online inserts](#online-inserts));
the ranker scores them with their own features and a cold-start item
embedding, the mean of the trained ones. The server refuses inserts with 503
and `Retry-After` while too many items wait for a merge; a batch larger than
`--max-unmerged` could never fit and gets 400 instead. `--merge-threshold`
must be at most `--max-unmerged` (otherwise inserts would be refused before
a merge ever started), and the server refuses to start if it is not. A
background merge that fails (say, the vector directory is not writable) is
retried after 1 s, doubling to 60 s, and logged once per attempt;
`/health` reports `merge_failures_in_a_row` and `merge_retry_s`, and
`/metrics` `rankd_index_merge_failures_in_a_row`. Ids are assigned in
order and never reused.

`DELETE /items/{id}` removes an item (trained or inserted) from every
request from the next one on, and answers 404 for unknown or already deleted
ids; see [Deletes](#deletes).

With `--snapshot PATH` the server loads the catalog from `PATH` if it exists
(skipping the index build) and writes it at start-up, every
`--snapshot-interval-s` (60) if it changed, on `POST /snapshot`, and on
shutdown (SIGINT or SIGTERM); see [Snapshots](#snapshots). Every insert and
delete is also appended to a write-ahead log (`PATH.wal`, or `--wal`), which
is replayed on top of the snapshot at start-up and cut back after each
snapshot; `--wal-fsync always|interval|none` (default `always`, with
`--wal-fsync-interval-ms`, 10) sets when a record reaches stable storage,
and `--no-wal` turns it off; see [Write-ahead log](#write-ahead-log).
`--quantization sq8|pq|opq` (with `--pq-subspaces`) makes the graph walk read
compressed codes; see [Compressed embeddings](#compressed-embeddings);
merges learn the codes again when inserts drift (`--retrain-ratio`, 2;
`--retrain-min-items`, 1,000; see [Codebook drift](#codebook-drift)).
With a quantised walk, `--vectors on-disk` keeps only the graph and the
codes in memory and the f32 vectors in a file in `--vector-dir` (default:
the snapshot's directory, else the system temporary directory), read back
for the exact re-score; see
[Serving with the vectors on disk](#serving-with-the-vectors-on-disk).
Without `--quantization` the flag is refused at start-up.

`POST /items` and `DELETE /items/{id}` (scope `write`) and `POST /snapshot`
(scope `admin`) need `Authorization: Bearer <credential>`. The tokens are
read from the file named by `--auth-token-file` or `RANKD_AUTH_TOKEN_FILE`,
or from `RANKD_AUTH_TOKEN`; there is deliberately no flag that takes a
token itself, because other local users can read a command line with `ps`.
`--auth-reads` requires a credential with scope `read` on `/recommend`,
`/health` and `/metrics` too. Without a token the write and admin routes
answer 403 (`--insecure-open-writes` opens them, for local experiments). A
missing, malformed or wrong credential gets the same `401` with
`WWW-Authenticate: Bearer` and the body `{"error":"unauthorized"}`; a valid
one without the route's scope gets `403 {"error":"forbidden"}`. Credentials
are compared in constant time.

A token file holds either one token (at least 16 printable bytes; the
client is called `default` and has every scope, presented as
`Bearer <token>`), or named clients, presented as `Bearer <name>:<token>`:

```json
{"tokens": [
  {"name": "ingest", "token": "...", "scopes": ["write"]},
  {"name": "dash",   "token": "...", "scopes": ["read"]},
  {"name": "ops",    "token": "...", "scopes": ["read", "write", "admin"]}
]}
```

Scopes do not imply each other. Inserts, deletes and snapshot requests are
logged with the client's name.

A token file can be rotated without a restart: change it and send
`SIGHUP`, or wait for the next poll (`--auth-token-poll-ms`, 5,000; it
compares modification time, size and inode). New and changed credentials
work at once, and every credential the file no longer holds keeps working
for `--auth-token-grace-s` (300) from the reload that removed it, however
many rotations follow. A grace period too long to represent (up to
`u64::MAX` seconds is accepted) never ends. A reload takes the file only
when it is complete: a JSON file must parse, a single-token file must end with a newline, and the
file must not change while it is read; otherwise it is read again for
about a second and then ignored (the current credentials stay) and logged.
Writing a new file and renaming it over the old one is still the clean
way. A token from `RANKD_AUTH_TOKEN` cannot be rotated.

After `--auth-max-failures` (10) wrong credentials within a minute, the
client is locked out of the routes that need a token for 1 s, doubling
with each further failure up to `--auth-lockout-max-s` (300), and gets
`429` with `Retry-After`; while locked out its credential is not checked
at all, and a valid one clears its count. "The client" is the configured
client a credential names (`ops:...` counts against `ops` from every
address), and the peer address for credentials that name none (a bare
token, or an unknown name).

`--tls-cert cert.pem --tls-key key.pem` serves HTTPS (rustls with the ring
provider, TLS 1.2 and 1.3, HTTP/1.1 via ALPN; no OpenSSL). Each handshake
runs on its own task with a 10 s timeout and at most 1,024 in progress, so
a client that connects and stays silent does not stop others. Without
TLS, a server that has tokens and listens on a non-loopback address logs a
warning.

The certificate and key can be renewed without a restart: replace them and
send `SIGHUP`, or wait for the next poll (`--tls-poll-ms`, 5,000; it
compares each file's modification time, size and inode). A new pair is
taken only if both files parse, the key matches the certificate's public
key, and neither changes while they are read; otherwise both are read again
every 100 ms, ten times (a renewal tool may have written the certificate
but not yet the key), and then the reload fails, is logged at error level
and counted (`rankd_tls_cert_reload_failures_total`), and the current
certificate keeps serving; a successful one logs `TLS certificate
reloaded` and counts `rankd_tls_cert_reloads_total`. New handshakes get the
new certificate; open connections keep theirs. A reload that installs a new
certificate also empties the session cache, so clients cannot resume a
session from before it (resumption skips the certificate) and their next
connection checks the new one. Rename each new file into place, the key
first or both together, rather than rewriting them in place.

`rankd health` (the image's health check) speaks plain HTTP by default.
For a TLS server, give it `--tls` and either `--ca-cert <pem>` (the CA that
signed the certificate, or a self-signed certificate itself; the name
checked is the IP of `--addr` unless `--tls-server-name` says otherwise) or
`--insecure-skip-verify`, which accepts any certificate, is meant only for
a health check inside the container, and is refused for any address that is
not loopback:

```sh
rankd health --addr 127.0.0.1:8443 --tls --ca-cert /certs/ca.pem \
  --tls-server-name rankd.example.com
rankd health --addr 127.0.0.1:8443 --tls --insecure-skip-verify
```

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
  src/quant.rs      SQ8, PQ and OPQ codebooks, asymmetric code distances, drift measure
  src/ondisk.rs     vector files: offloading an index's f32 vectors, CodeIndex
  src/compact.rs    removal of deleted nodes, re-linking their neighbourhoods
  src/segments.rs   inserts and deletes: frozen graph + exact delta + tombstones
  src/lib.rs        frozen read-only layout, labels, search API, extend, invariants
  src/trace.rs      traced search (the production walk, recorded) for the demo
  src/io.rs         versioned binary format, validated on load
  tests/            proptest properties
crates/rankd/    serving engine
  src/model/        pure-Rust Linear / Embedding, DLRM ranker, user tower
  src/pipeline.rs   the five stages, request validation, per-stage timing
  src/catalog.rs    live item catalog: lock-free snapshots, inserts, deletes, merges
  src/snapshot.rs   durable catalog snapshots: format, CRC-32, atomic replace
  src/wal.rs        write-ahead log: framing, header checksums, torn-tail detection,
                    version 1 migration, fsync policies
  src/auth.rs       bearer tokens: named clients and scopes, constant-time check,
                    rotation with per-credential grace, failed-attempt limiter
  src/tls.rs        rustls config, reloadable certificate, per-connection handshakes
  src/server.rs     axum handlers, inline and bounded-pool executors
  src/metrics.rs    lock-free Prometheus histograms
  src/bin/          loadgen, index-bench, insert-bench, wal-bench, ablation
  tests/            parity, pipeline, HTTP, snapshot and write-ahead log tests
                    on committed tiny fixtures; kill -9 tests on the binary
crates/rankd-wasm/  the pipeline for wasm32 (wasm-bindgen): decodes the packed catalogue,
                 builds the index in the browser, times each stage, returns the walk
demo/            the browser demo: page, TypeScript, build.sh, packed catalogue (data/),
                 tools to pack it and to take the screenshots
deploy/          Prometheus scrape config, Grafana provisioning and dashboard
docs/            OpenAPI spec, architecture diagram, demo screenshots
train/           data generation, training, export (PyTorch), ground truth export
scripts/         bench.sh, bench-storage.sh and bench-trials.sh reproduce the Results
                 section; trials.py aggregates repeated runs
```

## Results

Machine: Apple M5 Max (6 "super" + 12 "performance" cores), 128 GB, macOS.
Data: the default synthetic set, 50,000 users, 100,000 items, 10M
impressions; 64-d retrieval embeddings, 32-d ranker embeddings.

Unless a section says otherwise (many now report 5 trials; see the end
of this preamble), timings below come from one `scripts/bench.sh` run and one `cargo bench`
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
scripts/bench-storage.sh      # quantisation, deletes, snapshots, ablation, WAL, drift; about 13 minutes
scripts/bench-trials.sh       # 5 trials of nearly everything else; several hours
cargo bench                   # criterion micro-benchmarks
```

The sections [Compressed embeddings](#compressed-embeddings) to
[What each stage buys](#what-each-stage-buys) come from one later run of
`scripts/bench-storage.sh` (commit `40936c6`), which starts each part only
when the 1-minute load average is below 3 and no local LLM server is using
CPU, and records `uptime` around it (load 1.5 to 4.4 during the parts; raw
output in `results/`, one file per part). That run's f32 index latencies
are up to 10% above the table above (same recall); three alternating runs of the
index benchmark built before and after these changes
([`results/f32-regression.txt`](results/f32-regression.txt)) show no
measurable change in the f32 search path (12.9 to 14.0 µs p50 at
ef_search=64 for both).

[Write-ahead log](#write-ahead-log), [Codebook drift](#codebook-drift) and
the compaction fix in [Deletes](#deletes) come from a third run of the same
script at commit `fd6895b` (`ONLY="wal drift deletes snapshots"`; parts
started at load 2.3 to 2.9). On that day the same f32 index search took
26.8 µs p50 at ef_search=64 instead of 12.9 to 14.0, so its latencies
are only comparable within a table; recall is unaffected.

[Memory without the f32 vectors](#memory-without-the-f32-vectors),
[OPQ](#opq) and [Repeated trials](#repeated-trials) come from
`scripts/bench-trials.sh` (5 seeds per part, means with 95% intervals;
every part discarded and re-run if other processes got busy while it
ran). Their f32 baseline matched the main index table (13.0 ± 0.2 µs p50
at ef_search=64).

A second trials run, on commit `bf43f32` (the binaries of the commit in
[`results/trials/machine-serving.txt`](results/trials/machine-serving.txt)),
measured [Serving with the vectors on disk](#serving-with-the-vectors-on-disk),
the cold reads, and repeated the tables that had been single runs: the
1,000,000-vector synthetic set, [Online inserts](#online-inserts),
[Snapshots](#snapshots), [Write-ahead log](#write-ahead-log),
[Pipeline, in process](#pipeline-in-process) and
[HTTP, open loop](#http-open-loop), 5 trials each, means with 95%
intervals, with the same busy-machine rule (a local LLM server kept the
machine busy for hours first; 20 of 60 part runs were discarded and
repeated, and are kept as `*.discarded-N.txt`).
The criterion kernels, the M sweep, the connectivity diagnosis, the
ablation, the diversity sweep and the geometry comparison are still
single runs, as are the HTTP rates past saturation (48,000 and 64,000
req/s).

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
| 0 | 0 | | 0 | 0 | 0 | 35,618 ± 257 | 36.4 / 45.5 | 111.7 / 125.0 |
| 1,000 | 1,000 | 4.0 / 29.3 | 0 | 9 (0.11) | 1,140 | 32,918 ± 446 | 42.6 / 55.7 | 120.8 / 140.8 |
| 2,000 | 2,000 | 3.9 / 28.4 | 0 | 19 (0.12) | 1,290 | 31,664 ± 450 | 44.9 / 60.3 | 125.4 / 146.7 |
| 5,000 | 5,000 | 5.8 / 29.6 | 0 | 47 (0.14) | 1,846 | 29,518 ± 228 | 50.4 / 69.3 | 134.7 / 158.4 |
| as fast as accepted | 9,311 ± 195 | 6.1 / 17.8 | 13,096 | 43.6 (0.23) | 4,090 | 25,161 ± 258 | 69.4 / 90.8 | 157.9 / 184.9 |

(5 trials, `insert-bench --seed`, which varies the graph build, the
inserted items and the readers' users; p50 intervals ± 0.3 to ± 1.8 µs,
p99 ± 1.7 to ± 7 µs;
[`results/trials/inserts-summary.txt`](results/trials/inserts-summary.txt).
The earlier single run is in [`results/inserts.txt`](results/inserts.txt);
every row agrees with it within a few percent.)

An insert call takes about 4 µs (validation, normalisation, a copy of at
most one 16 KB chunk, a pointer swap). The sustained rate is set by the
merge: inserting into a graph of 10^5 nodes costs on the order of 100 µs per
item per thread, plus a fixed cost per merge to copy, freeze and repair the
graph, so with two merge threads about 9,400 items/s get through and faster
bursts are refused once 4,096 items wait. Query cost grows with the
unmerged delta, which every request scans exactly, and with the merge
threads taking cores: at 1,000 inserts/s the end-to-end p99 grows by 16 µs,
at saturation by 60 µs.

Recall@200 of 1,000 user queries against exact search over all items,
after the "as fast as accepted" phase (about 193,000 items, 93,000
inserted):

| index | recall@200, ef 200 | recall@200, ef 400 | inserted items in the true top 200 found, ef 200 |
|---|---:|---:|---:|
| before any insert (100,000 items) | 0.9978 ± 0.0002 | 0.9998 ± 0.0001 | |
| about 3,000 still unmerged (exact delta) | 0.952 ± 0.001 | 0.988 ± 0.001 | 0.912 ± 0.003 |
| everything merged | 0.950 ± 0.002 | 0.987 ± 0.001 | 0.909 ± 0.003 |
| fresh build of the same items | 0.950 ± 0.002 | 0.987 ± 0.001 | 0.909 ± 0.003 |

Merging loses nothing against building from scratch (equal to four
decimals in the means). The drop from 0.998 is
the data: every inserted item is a near-copy of an existing one, so the
true top 200 becomes a dense cluster of near-ties, which a beam of 200
resolves worse; a fresh build has the same problem.

### Compressed embeddings

`index-bench --quantization f32,sq8,pq32,pq16`: the same graph (M=16, built
on f32), walked on each format, beam re-scored in f32; ground truth and
queries as in the index section. SQ8 is one byte per dimension; PQ32 and
PQ16 are 32 and 16 bytes per vector (2 and 4 dimensions per subspace, 256
centroids each, k-means on a 32,768-vector sample).

Memory per item (100,000 items, 64-d): f32 vectors 256 B, graph 142 B.

| format | code B/item | walk reads per item (graph + vectors or codes) | resident per item | codebook train + encode |
|---|---:|---:|---:|---:|
| f32 | 0 | 398 B | 398 B | |
| SQ8 | 64 | 206 B | 462 B | < 0.01 s |
| PQ32 | 32 | 174 B | 430 B | 1.5 s |
| PQ16 | 16 | 158 B | 414 B | 1.2 s |

Recall and single-thread latency, 100,000 trained items
([`results/quantization.txt`](results/quantization.txt)):

| ef_search | f32 recall@10 / p50 / p99 µs | SQ8 | PQ32 | PQ16 |
|---:|---:|---:|---:|---:|
| 10 | 0.964 / 3.3 / 6.5 | 0.942 / 3.0 / 5.6 | 0.596 / 8.0 / 13.4 | 0.264 / 7.5 / 11.2 |
| 32 | 0.994 / 7.8 / 12.4 | 0.994 / 7.0 / 11.3 | 0.902 / 12.8 / 17.6 | 0.489 / 12.8 / 18.5 |
| 64 | 0.9988 / 14.0 / 20.5 | 0.9986 / 12.8 / 18.8 | 0.974 / 19.2 / 26.0 | 0.641 / 19.4 / 26.6 |
| 128 | 0.9999 / 26.2 / 41.3 | 0.9999 / 24.1 / 34.8 | 0.9965 / 31.6 / 41.6 | 0.782 / 32.4 / 42.2 |
| 256 | 1.0000 / 47.0 / 65.0 | 1.0000 / 45.0 / 67.9 | 1.0000 / 54.8 / 73.3 | 0.888 / 56.7 / 80.0 |

| ef_search | f32 recall@200 / p50 µs | SQ8 | PQ32 | PQ16 |
|---:|---:|---:|---:|---:|
| 200 | 0.9974 / 35.3 | 0.9876 / 36.4 | 0.805 / 45.0 | 0.549 / 46.6 |
| 300 | 0.9995 / 50.0 | 0.9995 / 53.1 | 0.933 / 63.0 | 0.670 / 65.5 |
| 400 | 0.9999 / 65.7 | 0.9999 / 69.1 | 0.976 / 81.4 | 0.748 / 84.1 |
| 600 | 1.0000 / 95.6 | 1.0000 / 100.0 | 0.996 / 116.0 | 0.842 / 121.1 |

The same on 1,000,000 synthetic clustered unit vectors (`--synthetic
1000000`; 256 MB of f32 vectors, 142 MB of graph, so the walk no longer
fits in cache; a harder set, where recall@200 at ef=200 is 0.86 even in
f32); 5 trials (the seed varies the graph build and the PQ initialisation;
the data is the same), means, recall intervals ± 0.0001 to ± 0.006 and
p50 intervals ± 0.2 to ± 3.3 µs
([`results/trials/synthetic-summary.txt`](results/trials/synthetic-summary.txt);
the earlier single run is in
[`results/quantization-synthetic.txt`](results/quantization-synthetic.txt)):

| ef_search | f32 recall@10 / p50 µs | SQ8 | PQ32 | PQ16 |
|---:|---:|---:|---:|---:|
| 32 | 0.989 / 27.8 | 0.989 / 24.1 | 0.985 / 32.9 | 0.845 / 23.9 |
| 64 | 0.9991 / 43.9 | 0.9991 / 38.0 | 0.9991 / 47.2 | 0.985 / 34.2 |
| 128 | 1.0000 / 83.1 | 1.0000 / 72.9 | 1.0000 / 85.0 | 0.9999 / 60.7 |
| k=200, ef=200 | 0.8620 / 138.8 | 0.8619 / 118.2 | 0.8398 / 137.9 | 0.7272 / 96.1 |
| k=200, ef=800 | 0.9727 / 582.9 | 0.9727 / 489.5 | 0.9719 / 553.0 | 0.9425 / 386.8 |

End to end (`loadgen inproc`, one thread, 200 candidates, ef_search 200;
[`results/inproc-quantization.txt`](results/inproc-quantization.txt)):
retrieval p50 36.6 µs with f32, 36.7 µs with SQ8, 46.9 µs with PQ32; total
p50 111.2, 110.2 and 120.6 µs.

What this says:

* **SQ8 costs no recall once the beam is at least 32 wide** (the re-score
  fixes the order inside the beam; only at ef=10 does it lose 2 points of
  recall@10, and at k=ef=200, where there is nothing to re-rank, 1 point of
  recall@200). It halves the bytes the walk reads, which is worth 4 to 10%
  of search time for k=10 on 100,000 items and 9 to 14% at every setting
  on 1,000,000 (12 to 16% in the repeated trials, intervals well apart).
For k=200 on 100,000 items it is 3 to 6% *slower*: the
  vectors fit in cache, and re-scoring a beam of 200 or more in f32 costs
  more than the cheaper walk saves. It changes nothing measurable in the
  full pipeline at 100,000 items, where the ranker dominates.
* **PQ is a loss here.** Each query first builds `m x 256` lookup tables
  (most likely the bulk of its 4.7 µs extra over f32 at ef=10), and its
  distances are too coarse for graph
  navigation: the walk takes wrong turns that the re-score cannot undo,
  so it needs a wider beam for the same recall. PQ32 at 100,000 items is
  slower than f32 at every recall level. PQ16 on 1,000,000 vectors is the
  one case where codes win on raw latency at a given beam (36.5 µs at
  ef=64 against 45.6), but at equal recall it is still behind f32
  (recall@10 1.0 at 63.6 µs against 0.9993 at 45.6 µs).
* **None of it saves memory in the default serving mode**, because there
  the f32 vectors stay resident for the re-score: resident bytes per item
  go up by the code size. `--vectors on-disk` moves them to a file (26 MB
  less than SQ8 in memory, the same lists, a slower re-score); see
  [Serving with the vectors on disk](#serving-with-the-vectors-on-disk).

The serving default stays f32; `--quantization sq8` is a safe choice with a
beam of 32 or more.

### Memory without the f32 vectors

`index-bench --memory-modes` (run by `scripts/bench-trials.sh`): the index
above, with its codes, is saved to disk with a separate vector file, and
each storage mode is then loaded and queried in a fresh process, so that
the resident set size (`ps`, after loading) belongs to that mode alone.
The code modes load through `CodeIndex::read_from`, which skips the
vectors in the file without allocating them. Mean and 95% interval over 5
seeds (see [Repeated trials](#repeated-trials)); one thread; 100,000
items; raw output in [`results/trials/`](results/trials/) (`memory-*`).

| mode | resident (RSS) | recall@10 ef=64 | p50 / p99 µs | recall@200 ef=300 | p50 / p99 µs | vector-file reads per query (k=10 / k=200) |
|---|---:|---:|---:|---:|---:|---:|
| f32 (today's default) | 40.0 MB | 0.9974 ± 0.0007 | 12.1 / 16.9 | 0.9994 ± 0.0001 | 48.2 / 59.8 | 0 |
| SQ8 walk, f32 resident (today's `--quantization sq8`) | 46.5 MB | 0.9973 ± 0.0007 | 12.4 / 17.1 | 0.9994 ± 0.0001 | 49.8 / 61.2 | 0 |
| SQ8 walk, whole beam re-scored from the file | 20.9 MB | 0.9973 ± 0.0007 | 29.8 / 37.3 | 0.9994 ± 0.0001 | 133.5 / 166.7 | 64 / 300 |
| SQ8 walk, best 2k re-scored from the file | 20.9 MB | 0.9973 ± 0.0007 | 17.4 / 22.6 | 0.9994 ± 0.0001 | 133.4 / 168.3 | 20 / 300 |
| SQ8 codes only, no re-score | 20.8 MB | 0.9716 ± 0.0007 | 11.7 / 16.3 | 0.9886 ± 0.0001 | 46.6 / 57.7 | 0 |
| PQ32 walk, whole beam re-scored from the file | 14.5 MB | 0.9743 ± 0.0020 | 36.9 / 45.1 | 0.9304 ± 0.0028 | 144.6 / 176.4 | 64 / 300 |
| PQ16 codes only | 16.0 MB | 0.2437 ± 0.0134 | 18.4 / 26.8 | 0.5361 ± 0.0055 | 59.7 / 73.5 | 0 |

(Latency intervals are within ±0.3 to ±1.5 µs at p50 and ±0.4 to ±8 µs
at p99; RSS varied by less than 0.05 MB. The other beam widths are in
[`results/trials/memory-summary.txt`](results/trials/memory-summary.txt).)

What this says:

* **Dropping the f32 copy halves resident memory at no recall cost**:
  20.9 MB instead of 40.0 (209 instead of 400 bytes per item: 142 of
  graph, 64 of codes), against 46.5 MB for today's SQ8 mode. The RSS
  matches the arrays' sizes to within 0.5 MB, except for the PQ32 mode,
  whose RSS (14.5 MB) is below the 17.3 MB its arrays take; I have not
  found out why.
* **What it costs is one `pread` per re-scored candidate**, about 0.45 µs
  each here, so for k=10 re-scoring only the best 20 by code distance
  (`2k`) is the setting to use: the same recall as re-scoring the whole
  beam (in every trial, to four decimals) at 17.4 against 12.1 µs p50 for
  f32, +44%. For the serving path's k=200 every candidate in the beam
  has to be re-scored to keep recall, and the reads make it 2.8 times
  slower than f32 (133 against 48 µs at ef=300).
* **These are warm-cache numbers.** The 25.6 MB vector file sits in the
  operating system's page cache after the first queries, and that memory
  is not counted in the process's RSS (but is still RAM, given back
  under pressure). Reads that bypass the cache cost about 70 µs each
  here (next table).
* **Codes alone are not enough**: SQ8 without a re-score plateaus at
  recall@10 0.974 and recall@200 0.989, and PQ16 codes get *worse* with a
  wider beam (more candidates for the coarse distances to misorder).
  PQ32 saves another 6 MB but needs a wider beam for the same recall, as
  in the section above.

**Cold reads.** macOS has no unprivileged way to drop the page cache,
but a file descriptor with `F_NOCACHE` set reads past it; `index-bench`'s
`-cold` modes re-score from a copy of the vector file written and read
that way, so every row comes from the SSD (the internal drive of this
laptop; probably partly from its controller's cache). 5 seeds, same
process layout as above
([`results/trials/cold-summary.txt`](results/trials/cold-summary.txt)):

| SQ8 walk, re-scored from the file | recall@10 ef=64 | warm p50 / p99 µs | cold p50 / p99 µs | recall@200 ef=200 | warm p50 µs | cold p50 / p99 µs |
|---|---:|---:|---:|---:|---:|---:|
| best 2k (20 reads at k=10; 200 at k=200) | 0.9973 ± 0.0007 | 19.1 / 25.5 | 1,467 ± 28 / 2,697 | 0.9876 ± 0.0002 | 94.1 | 13,761 ± 979 / 17,358 |
| whole beam (64 / 200 reads) | 0.9973 ± 0.0007 | 29.5 / 37.1 | 4,398 ± 300 / 5,725 | 0.9876 ± 0.0002 | 88.4 | 13,680 ± 1,089 / 17,106 |

A cold read costs 69 to 73 µs (about 150 times a warm one), and the reads
are synchronous and sequential, so a k=200 query that re-scores its 200
candidates takes 14 ms. With the vector file out of the page cache this
design is unusable for the serving path's k=200; it needs the file's hot
part to stay cached, or batched asynchronous reads (see
[Design decisions](#design-decisions)).

### Serving with the vectors on disk

`rankd serve --quantization sq8 --vectors on-disk` (see
[Design decisions](#design-decisions)) against the same server with f32
vectors and with SQ8 codes beside the f32 vectors, 5 seeds of the index
build (`--build-seed`), 8 I/O threads, measured by
`scripts/bench-trials.sh` (part `serve`; raw output and summary in
[`results/trials/`](results/trials/), `serve-*`). The vector file was
warm (in the page cache) throughout.

Memory first. macOS's allocator keeps large freed blocks resident in a
cache, and start-up frees large blocks in every mode (the embeddings
read for the build, the build's buffers, and in this mode the vectors
themselves), so a default start hides what a mode keeps: all three show
86 to 96 MB of `phys_footprint` (111 to 121 MB RSS) after start-up. The
table therefore reads memory from a server started with
`MallocLargeCache=0`, which returns those blocks, after the HTTP load
below (the numbers right after start-up were within a few MB but varied
by ± 8 MB between runs; after the load they vary by under 1 MB):

| mode | phys_footprint | RSS | retrieval recall@200 (beam 200) | vector-file reads per request |
|---|---:|---:|---:|---:|
| f32 | 75.8 ± 0.6 MB | 110.7 ± 0.5 MB | 0.9978 ± 0.0002 | 0 |
| SQ8 walk, f32 in memory (`--quantization sq8`) | 82.6 ± 0.7 MB | 117.2 ± 0.6 MB | 0.9877 ± 0.0001 | 0 |
| SQ8 walk, f32 on disk (`--vectors on-disk`) | 56.6 ± 0.7 MB | 94.9 ± 0.7 MB | 0.9877 ± 0.0001 | 200 |

The on-disk mode holds 26.0 MB less than SQ8 in memory (the vectors are
25.6 MB) and 19.2 MB less than f32, and returns the same lists as SQ8 in
memory (the tests check every user's list; recall is identical). The
rest of the process (models, user features, runtime, buffers) is about
36 MB; the item index itself goes from 46 MB to 20 MB. SQ8's recall@200
is a point below f32's because the serving beam equals k (200): nothing
beyond the 200 candidates is re-scored, as in
[Compressed embeddings](#compressed-embeddings).

In process, one to eight threads calling the pipeline (`loadgen inproc`,
200 candidates, diversity 0.2):

| threads | f32: req/s, total p50 / p99 µs | SQ8, f32 in memory | SQ8, f32 on disk | on disk: retrieve p50 µs |
|---:|---:|---:|---:|---:|
| 1 | 9,038, 109.6 / 131.5 | 8,922, 111.0 / 132.8 | 5,798, 170.8 / 200.3 | 97.3 (37.2 in memory) |
| 4 | 33,644, 118.3 / 133.9 | 32,492, 122.5 / 138.7 | 9,614, 435.6 / 480.9 | 360.8 |
| 8 | 57,377, 136.7 / 176.1 | 56,354, 140.1 / 178.5 | 5,386, 1,497 / 1,778 | 1,417 |

(Intervals: ± 0.2 to ± 1.5 µs at p50, ± 3 to ± 8 µs at p99, under 2% on
throughput.) On one thread the 200 reads add 60 µs to retrieval (0.3 µs
each) and MMR costs nothing extra, since it uses the rows the re-score
read. But **the reads do not scale across threads on macOS**: 4 threads
get 1.7 times one thread's throughput and 8 threads less than 4. A
separate test (outside the trials, and on a machine that was not idle, so
only its shape counts) with plain positioned reads of random 256-byte rows
of a cached 25 MB file gave about 1.5 million reads/s on one thread and
0.8 to 1.5 million in total on 4 or 8, whether the threads shared one
descriptor, opened the file each, or read 8 different files; so the
limit is in the kernel's read path, not in this code, and the measured
throughput above (1.9 million reads/s on 4 threads, 1.1 million on 8)
is that ceiling: at 200 reads per request it caps the on-disk mode at
about 5,000 to 10,000 requests/s on this machine. On Linux there is
only a CI data point (`end-to-end` job: the small CI model on a shared
GitHub runner, where even in-memory serving stops scaling at 2 threads):
1 to 2 threads took the on-disk mode from about 1,900 to 2,700 requests/s
(×1.4) and f32 in memory from 2,600 to 3,600 (×1.4), with 200 file reads
per request at about 0.75 µs each. That does not show the macOS drop, but
2 cores cannot show the drop at 8 threads either; a larger Linux machine
remains unmeasured.

Over HTTP, open loop (`loadgen http`, 64 connections, 20 s per rate):

| target req/s | f32 e2e p50 / p99 µs | SQ8 in memory | SQ8 on disk |
|---:|---:|---:|---:|
| 2,000 | 287 / 342 | 286 / 341 | 304 / 345 |
| 4,000 | 150 / 185 | 151 / 185 | 256 / 288 |
| 8,000 | 153 / 186 | 153 / 184 | saturated: 3,005 ok/s, the rest timed out (5 s) |
| 16,000 | 154 / 198 | 154 / 199 | saturated: 632 ok/s |

(p50 intervals ± 0.3 to ± 3 µs, p99 ± 8 to ± 19 µs.) Below its ceiling
the on-disk server adds about 100 µs per request at 4,000 req/s and
almost nothing at 2,000; at 8,000 req/s, eight I/O threads reading at
once push the server time to 1.8 ms per request (p99), and the queue
grows without bound. For this catalog (100,000 items, 26 MB of vectors)
keeping the vectors in memory is the better trade on this machine; the
on-disk mode is for catalogs whose vectors do not fit, at a request rate
that the read path can carry.

### OPQ

`index-bench --quantization pq16,opq16,pq32,opq32`, 5 seeds (the seed
also changes the graph and the k-means initialisation), same graph walked
on each code, beam re-scored in f32
([`results/trials/opq-summary.txt`](results/trials/opq-summary.txt)):

| ef_search | PQ16 recall@10 | OPQ16 | PQ32 | OPQ32 |
|---:|---:|---:|---:|---:|
| 32 | 0.493 ± 0.019 | 0.745 ± 0.036 | 0.889 ± 0.004 | 0.891 ± 0.013 |
| 64 | 0.651 ± 0.017 | 0.886 ± 0.024 | 0.974 ± 0.002 | 0.974 ± 0.006 |
| 128 | 0.794 ± 0.020 | 0.964 ± 0.010 | 0.9971 ± 0.0006 | 0.9963 ± 0.0016 |
| 256 | 0.898 ± 0.017 | 0.993 ± 0.003 | 0.9998 ± 0.0003 | 0.9999 ± 0.0002 |
| recall@200, ef=400 | 0.743 ± 0.006 | 0.930 ± 0.003 | 0.973 ± 0.002 | 0.974 ± 0.002 |
| p50 µs at ef=64 | 19.1 ± 0.6 | 17.2 ± 0.2 | 19.7 ± 0.4 | 20.1 ± 0.2 |

**OPQ helps where PQ was worst, and nowhere else.** At 16 bytes (4
dimensions per subspace) the rotation lifts recall@10 at ef=64 from 0.65
to 0.89 and recall@200 at ef=400 from 0.74 to 0.93, and the walk is no
slower (17.2 against 19.1 µs p50; probably because better distances let
the beam search stop sooner, which pays for the 64 x 64 rotation of the
query). At 32 bytes (2 dimensions per
subspace) every difference is inside the intervals. Neither beats SQ8,
which reaches 0.997 at ef=64 in 12 µs for 64 bytes; OPQ16 at 16 bytes is
the most compact code here with usable recall, but needs a beam of 128 to
256 for it. Training and encoding take 5.2 s for OPQ16 and 8.1 s for OPQ32 on
18 cores, against 0.9 and 1.4 s for PQ (8 rounds of PQ training plus the
rotation updates), which a drift retrain at merge time would also pay.

### Deletes

`index-bench --delete-fractions`: a share of the 100,000 items is deleted
(pseudo-randomly, fixed per id), and the index is queried three ways:
tombstones only (deleted nodes still walked, never returned), after the
merge that compacts them out, and a fresh build of the survivors. Ground
truth is exact search over the survivors; one thread; compaction and the
fresh build use 18 threads
([`results/deletes.txt`](results/deletes.txt); commit `40936c6`, before
the compaction fix below, which changes only the compacted rows' recall).

| deleted | index | recall@10, ef 64 | p50 / p99 µs | recall@200, ef 200 | p50 / p99 µs | build time |
|---:|---|---:|---:|---:|---:|---:|
| 1% | tombstones | 0.9988 | 12.5 / 18.1 | 0.9976 | 34.9 / 49.0 | |
| 1% | compacted | 0.9984 | 12.4 / 20.3 | 0.9973 | 34.7 / 47.6 | 0.05 s |
| 1% | fresh build | 0.9980 | 12.6 / 19.2 | 0.9978 | 34.9 / 47.6 | 0.59 s |
| 10% | tombstones | 0.9989 | 13.5 / 19.7 | 0.9978 | 37.6 / 52.8 | |
| 10% | compacted | 0.9928 | 12.5 / 20.2 | 0.9974 | 35.1 / 53.2 | 0.08 s |
| 10% | fresh build | 0.9986 | 12.5 / 18.8 | 0.9980 | 34.5 / 46.5 | 0.48 s |
| 30% | tombstones | 0.9992 | 16.5 / 24.0 | 0.9981 | 46.2 / 63.5 | |
| 30% | compacted | 0.9984 | 12.1 / 17.8 | 0.9976 | 34.0 / 47.2 | 0.08 s |
| 30% | fresh build | 0.9985 | 12.5 / 19.2 | 0.9977 | 34.3 / 45.6 | 0.36 s |
| 50% | tombstones | 0.9998 | 21.9 / 30.7 | 0.9987 | 62.4 / 83.8 | |
| 50% | compacted | 0.9993 | 12.7 / 18.1 | 0.9981 | 34.3 / 46.2 | 0.06 s |
| 50% | fresh build | 0.9988 | 13.0 / 22.7 | 0.9985 | 35.4 / 48.3 | 0.23 s |

Every compacted graph was strongly connected on every layer. Tombstones
keep recall (the dead nodes are still walked, so a beam effectively covers
more of the graph) but cost latency in proportion to the share deleted:
+8% at 10%, +32% at 30%, +68% at 50% against the fresh build. Compaction restores fresh-build
latency in 0.05 to 0.08 s, 4 to 12 times faster than rebuilding. With the
default `--merge-threshold` of 1,024, a merge starts long before tombstones
cost anything measurable.

**The 10% anomaly was a compaction bug.** In that run, compacted recall@10
at ef=64 was 0.9928 at 10% deleted against 0.9986 for a fresh build. A
finer sweep showed it was not a one-off: 0.9955 at 5% and 0.9960 at 15%,
back to the fresh build's level at 30% and 50%. Compaction re-chose the whole neighbour list of every node that
linked to a removed node, from its surviving neighbours plus the removed
neighbours' neighbours, and that re-selection dropped 7 to 13% of the
links those nodes had to *live* neighbours (links the build had placed,
many of them reverse edges added when later nodes were inserted). The
number of nodes touched peaks near 10% deleted (82,713 of 89,979
survivors; 22,883 at 1%). The missed neighbours were not short of
in-edges (mean in-degree 27.7, against 26.6 for found ones), so it is
the walk's routes that suffered, not reachability, and only for narrow
beams: recall@200 at ef=200 never moved. Keeping every live link and filling only the
slots of removed neighbours (heuristic seeded with the kept links, then by
distance) fixes it. I have not established
why 30% and 50% were unaffected by the old rule, although it dropped a
similar share of links there. Recall from one run with both rules on the
same graph ([`results/deletes-relink-diagnosis.txt`](results/deletes-relink-diagnosis.txt))
and from the fixed build alone
([`results/deletes-relink.txt`](results/deletes-relink.txt); that run's
latencies were about twice those above, the machine being slower that day
even at load below 3, so only its recall is comparable):

| deleted | compacted recall@10 ef=64, old rule | new rule | fixed build, separate run | fresh build | compacted recall@200 ef=200, old / new |
|---:|---:|---:|---:|---:|---:|
| 1% | 0.9984 | 0.9988 | 0.9988 | 0.9980 | 0.9973 / 0.9977 |
| 5% | 0.9955 | 0.9992 | | 0.9990 | 0.9977 / 0.9981 |
| 10% | 0.9928 | 0.9988 | 0.9988 | 0.9986 | 0.9974 / 0.9980 |
| 15% | 0.9960 | 0.9975 | | 0.9989 | 0.9974 / 0.9978 |
| 30% | 0.9984 | 0.9979 | 0.9979 | 0.9985 | 0.9976 / 0.9979 |
| 50% | 0.9993 | 0.9996 | 0.9996 | 0.9988 | 0.9981 / 0.9982 |

At 15% the new rule is still 0.0014 below a fresh build, and at 30%
0.0005 below the old rule (10 of 20,000 neighbours). Over 5 seeds
([Repeated trials](#repeated-trials)) compacted recall is within the
fresh build's 95% interval at every share, so those gaps were
run-to-run variation.

### Snapshots

`scripts/bench-trials.sh` (part `snapshots`) starts the server with
`--snapshot` on an empty path, inserts 5,000 items, deletes 1,000, saves
(`POST /snapshot`), changes one more batch, stops it with SIGTERM, and
starts it again from the file; 5 trials, means (every interval is under
± 2 ms; [`results/trials/snapshots-summary.txt`](results/trials/snapshots-summary.txt),
the earlier single run in [`results/snapshots.txt`](results/snapshots.txt)):

| | f32 walk | SQ8 walk | SQ8, vectors on disk |
|---|---:|---:|---:|
| first start: build the index from the artifacts | 0.55 s | 0.56 s | 0.56 s |
| snapshot of the 100,000 trained items | 39.8 MB, 0.09 s | 46.2 MB, 0.09 s | 46.2 MB, 0.05 s |
| `POST /snapshot`, 104,000 live items, 1,000 unmerged, 1,000 deleted | 41.7 MB, 0.092 s | 48.3 MB, 0.096 s | 48.3 MB, 0.056 s |
| snapshot on SIGTERM (105,000 items) | 41.9 MB, 0.092 s | 48.6 MB, 0.096 s | 48.6 MB, 0.057 s |
| restart from the snapshot (`load_s`, including CRC and validation) | 0.060 s | 0.063 s | 0.070 s |

A restart from a snapshot is 9 times faster than building the index, and
keeps everything inserted and deleted up to the last snapshot. With the
vectors on disk, a snapshot is 40% faster (the rows are copied from the
file in 1 MB reads instead of encoded float by float from memory) and the
same bytes; a restart costs 7 ms more, for writing the vector file.

### Write-ahead log

`wal-bench`: a fresh engine on the 100,000 trained items, with its snapshot
and log on the internal SSD, and 1, 4 or 16 threads calling `insert_items`
in a closed loop for 5 s with 1 or 10 items per call, under each fsync
policy and without a log. Merges are switched off (threshold and delta limit
infinite) so that neither merge work nor backpressure is measured; the
delta therefore grows to a few hundred thousand items during a run, which
makes the no-log insert itself slower than in the serving configuration
(its cost grows with the delta's chunk table). In-process, so no HTTP cost.
5 trials, means
([`results/trials/wal-summary.txt`](results/trials/wal-summary.txt), with
every combination of 1, 4 and 16 writers; the earlier single run is in
[`results/wal.txt`](results/wal.txt)):

| policy | writers | items/call | calls/s | items/s | p50 µs | p99 µs | flushes in 5 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| no log | 1 | 1 | 22,832 ± 223 | 22,832 | 42.9 | 94.5 | |
| no log | 16 | 1 | 21,653 ± 116 | 21,653 | 47.2 | 96.1 | |
| no log | 1 | 10 | 5,170 ± 19 | 51,700 | 120.7 | 574 | |
| `none` | 1 | 1 | 22,374 ± 153 | 22,374 | 43.7 | 95.0 | 0 |
| `none` | 1 | 10 | 5,128 ± 20 | 51,284 | 123.2 | 569 | 0 |
| `interval` (10 ms) | 1 | 1 | 20,169 ± 82 | 20,169 | 40.2 | 85.6 | 274 |
| `interval` (10 ms) | 1 | 10 | 4,786 ± 25 | 47,856 | 110.8 | 3,001 | 274 |
| `always` | 1 | 1 | 301 ± 8 | 301 | 3,154 | 5,536 | 1,508 |
| `always` | 4 | 1 | 752 ± 18 | 752 | 5,978 | 9,653 | 1,531 |
| `always` | 16 | 1 | 1,356 ± 23 | 1,356 | 11,189 | 35,442 | 1,499 |
| `always` | 1 | 10 | 293 ± 9 | 2,927 | 3,192 | 5,512 | 1,466 |
| `always` | 16 | 10 | 993 ± 27 | 9,925 | 15,770 | 32,424 | 1,483 |

What this says:

* **A flush costs about 3.3 ms here, and it is the whole price of
  `always`.** One writer gets 301 acknowledged calls/s, one per
  `F_FULLFSYNC` (1,508 flushes in 5 s). Group commit works but only so
  far: 16 writers share each flush between them (1,356 calls/s from about
  300 flushes/s, 4.5 calls per flush), so throughput grows 4.5x while each
  call waits 3.5x longer. Batching is the real lever: 10 items per call
  carry 10x the items at the same call rate (2,927 items/s with one
  writer, 9,925 with 16).
* **Without a flush per write the log costs little.** Appending (one
  `write` of about 300 bytes per item, encoded under the writer lock)
  costs 2% of single-insert throughput under `none` (22,374 against
  22,832 calls/s, intervals apart; 44 against 43 µs p50), and 1% for
  10-item calls. `interval` costs 12% (single inserts) and 7% (10-item
  calls): its background flushes stall writes that land during one (p99
  of 10-item calls 3.0 ms, about one flush; p99.9 3.5 to 5 ms). The single
  run had put `none` at 10 to 27% below no log; the repeated trials do not
  reproduce that, so it was that run's noise. p99.9 with 16 single-item
  writers is about 1.1 to 1.3 ms with or without a log, so it comes from
  the growing delta and thread scheduling, not the log.
* `always` caps a single writer at about 300 acknowledged inserts per
  second, below the 1,000/s the online-insert section measures; a client
  that needs more has to batch, or choose `interval` and accept losing up
  to 10 ms of acknowledged writes on a power loss (a killed process loses
  nothing under any policy). Real SSDs on Linux with `fdatasync` and no
  `F_FULLFSYNC` flush much faster; this is a laptop's internal drive.

### Codebook drift

`index-bench --drift 10000`: 10,000 items are inserted into the 100,000-item
graph built with a quantised walk (SQ8, PQ32, PQ16), with the build-time
codebook, as a merge does. Each new item mixes a random trained item with a
random direction in the 8 dimensions where the trained embeddings vary
least (std 0.062 to 0.071 against a median of 0.097), in proportion `mix`:
0 is in-distribution (a perturbed copy), 1 lies entirely in those
dimensions. Queries: the 2,000 user queries, and 2,000 queries near new
items; recall against exact search over all 110,000 items, one thread
([`results/drift.txt`](results/drift.txt); load 2.8 before):

| mix | codec | drift ratio | new-item q. recall@10 ef=64: build-time / retrained / f32 walk | recall@200 ef=200: build-time / retrained / f32 | user q. recall@10 ef=64: build-time / retrained / f32 | retrain s (2 threads) |
|---:|---|---:|---:|---:|---:|---:|
| 0 | SQ8 | 1.00 | 0.9995 / 0.9995 / 0.9995 | 0.979 / 0.979 / 0.999 | 0.997 / 0.997 / 0.997 | 0.01 |
| 0 | PQ32 | 1.00 | 0.985 / 0.988 / 0.9995 | 0.824 / 0.825 / 0.999 | 0.970 / 0.972 / 0.997 | 5.4 |
| 0.25 | SQ8 | 7.69 | 0.998 / 0.998 / 0.998 | 0.978 / 0.978 / 0.997 | 0.945 / 0.946 / 0.946 | 0.00 |
| 0.25 | PQ32 | 2.28 | 0.976 / 0.986 / 0.998 | 0.824 / 0.825 / 0.997 | 0.927 / 0.934 / 0.946 | 5.4 |
| 0.25 | PQ16 | 1.58 | 0.757 / 0.773 / 0.998 | 0.582 / 0.581 / 0.997 | 0.584 / 0.614 / 0.946 | 3.5 |
| 0.5 | SQ8 | 853 | 0.780 / 0.995 / 0.995 | 0.725 / 0.968 / 0.985 | 0.649 / 0.790 / 0.787 | 0.00 |
| 0.5 | PQ32 | 24.1 | 0.288 / 0.992 / 0.995 | 0.576 / 0.822 / 0.985 | 0.452 / 0.790 / 0.788 | 5.6 |
| 0.5 | PQ16 | 5.35 | 0.122 / 0.962 / 0.995 | 0.386 / 0.595 / 0.985 | 0.253 / 0.642 / 0.788 | 4.1 |
| 1 | SQ8 | 3,833 | 0.786 / 0.9985 / 0.999 | 0.611 / 0.991 / 1.000 | 0.327 / 0.572 / 0.569 | 0.01 |
| 1 | PQ32 | 69.3 | 0.732 / 0.992 / 0.999 | 0.552 / 0.889 / 1.000 | 0.109 / 0.556 / 0.570 | 5.4 |
| 1 | PQ16 | 11.9 | 0.673 / 0.954 / 0.999 | 0.533 / 0.826 / 1.000 | 0.044 / 0.579 / 0.570 | 3.8 |

(The f32 column is the same graph walked on f32 vectors; PQ16 at mix 0 is
in the raw file.) What this says:

* **Drift that leaves the codebook's range breaks the walk, and
  retraining restores it.** At mix 0.5, the build-time codes give
  recall@10 of 0.78 (SQ8), 0.29 (PQ32) and 0.12 (PQ16) near the new items;
  after retraining, 0.995, 0.992 and 0.962, against 0.995 on f32 vectors.
  SQ8 clamps every value outside the trained per-dimension range, so the
  new items collapse onto the range's edge in exactly the dimensions that
  tell them apart; PQ maps them to centroids learned from other data.
* **The error ratio separates the cases.** In-distribution inserts give
  1.00 to 1.01 for every codec; every case where retraining recovers more
  than 0.02 of recall has a ratio of 5 or more. The default threshold of 2
  also catches PQ32 at mix 0.25 (ratio 2.28, +0.010 recall@10 near the new
  items) and leaves PQ16 at mix 0.25 (1.58, where retraining would buy
  0.016). SQ8 at mix 0.25 has a ratio of 7.7 but loses nothing:
  its baseline error is so small that a little clamping multiplies it,
  and retraining SQ8 costs 10 ms, so retraining there is harmless.
* **Retraining costs 0.01 s for SQ8 and 3.5 to 5.6 s for PQ** on the two
  merge threads (k-means on a 32,768-vector sample), which delays that
  merge's install by as much; queries keep using the previous graph
  meanwhile.
* The user-query column drops with drift even on f32 (0.997 to 0.57 at mix
  1): items in the quiet dimensions enter many users' exact top 10 but sit
  in a region of the graph the walk from the users' side rarely reaches.
  That is graph navigability, not the codebook, and retraining cannot fix it.

### Repeated trials

The quantisation, delete and drift tables above come from one run each.
`scripts/bench-trials.sh` repeats them (and the memory and OPQ parts)
with 5 seeds; a seed changes the graph build (level assignment), the PQ
k-means initialisation, which ids are deleted and which items drift, so
the spread includes the data-dependent part, not only timer noise.
`scripts/trials.py` reports the mean and a 95% confidence interval for
the mean (Student's t, 4 degrees of freedom), written `mean ± half-width`.
Each part waited for a 1-minute load average below 3 and no local LLM
server using CPU, and sampled the other processes' CPU use every 5 s while
it ran; a part during which that reached 250% of a core (in practice
system indexing daemons at 110 to 240%), or an LLM server used any CPU,
was discarded and run again (one of 25 was; it is kept as
`opq-s1.discarded-1.txt`). A first attempt that only checked the load
average before each part measured f32 search at 2.3 times its idle
latency, because a local LLM server started right after the check; that
run was thrown away and is why the sampler exists; a second, with a
limit of 150%, was stopped when the indexing daemons alone kept
discarding the drift part. All parts ran on the
binary of commit `d707b62` (the commit in `machine.txt` adds only test and
script changes); raw output and summaries are in
[`results/trials/`](results/trials/).

The f32 baseline, for comparison with the single-run tables (which were
measured on other days): recall@10 at ef=64 0.9975 ± 0.0007 at
13.0 ± 0.2 µs p50, recall@200 at ef=200 0.9975 ± 0.0003 at 34.0 ± 0.5 µs.

**Quantisation** (k=10 at ef=64; k=200 at ef=200 and 400):

| codec | recall@10 | p50 µs | recall@200 ef=200 | recall@200 ef=400 | p50 µs ef=400 |
|---|---:|---:|---:|---:|---:|
| f32 | 0.9975 ± 0.0007 | 13.0 ± 0.2 | 0.9975 ± 0.0003 | 0.9998 ± 0.0001 | 62.0 ± 1.5 |
| SQ8 | 0.9974 ± 0.0008 | 12.2 ± 0.3 | 0.9876 ± 0.0002 | 0.9998 ± 0.0001 | 64.0 ± 1.6 |
| PQ32 | 0.974 ± 0.002 | 19.1 ± 0.5 | 0.804 ± 0.002 | 0.973 ± 0.002 | 77.4 ± 2.6 |
| PQ16 | 0.651 ± 0.017 | 19.3 ± 1.1 | 0.545 ± 0.006 | 0.743 ± 0.006 | 80.8 ± 1.8 |

The single-run conclusions hold: SQ8 matches f32 recall from ef=32 on
and is 6% faster for k=10 (12.2 ± 0.3 against 13.0 ± 0.2 µs, intervals
apart), and for k=200 it is no faster (64.0 ± 1.6 against 62.0 ± 1.5 at
ef=400, intervals overlapping); PQ loses at every setting. PQ16's recall
varies most between seeds (± 0.017), i.e. with the k-means
initialisation.

**Deletes** (recall@10 at ef=64, p50 µs; recall@200 at ef=200 in the
raw summary, where every row lies between 0.9975 and 0.9985):

| deleted | tombstones | compacted | fresh build | tombstone p50 vs fresh |
|---:|---:|---:|---:|---:|
| 1% | 0.9975 ± 0.0007 | 0.9975 ± 0.0008 | 0.9974 ± 0.0006 | 12.4 vs 12.5 µs |
| 5% | 0.9978 ± 0.0010 | 0.9977 ± 0.0011 | 0.9971 ± 0.0015 | 13.0 vs 12.5 |
| 10% | 0.9980 ± 0.0009 | 0.9976 ± 0.0008 | 0.9982 ± 0.0011 | 13.6 vs 12.6 (+8%) |
| 15% | 0.9982 ± 0.0006 | 0.9972 ± 0.0012 | 0.9974 ± 0.0022 | 14.3 vs 12.6 (+14%) |
| 30% | 0.9991 ± 0.0005 | 0.9970 ± 0.0016 | 0.9982 ± 0.0013 | 16.6 vs 12.6 (+32%) |
| 50% | 0.9998 ± 0.0002 | 0.9980 ± 0.0007 | 0.9991 ± 0.0009 | 21.3 vs 12.4 (+72%) |

With the compaction fix, compacted recall is within the fresh build's
interval at every share, so the 0.0014 gap at 15% and the 0.0005 at 30%
that the single run showed were run-to-run variation, as suspected.
Compaction restores fresh-build latency (12.3 to 12.9 µs p50 at every
share) in 0.05 to 0.08 s, against 0.24 to 0.56 s to rebuild. The
tombstone latency costs reproduce the single run (+8%, +32%, +72% at 10,
30 and 50%, against +8%, +32%, +68%).

**Codebook drift** (recall@10 at ef=64 for queries near the new items;
build-time codebook / retrained / f32 walk):

| mix | codec | drift ratio | new-item recall@10 | user-query recall@10 |
|---:|---|---:|---:|---:|
| 0 | SQ8 | 1.00 ± 0.00 | 0.998 / 0.998 / 0.998 | 0.996 / 0.996 / 0.997 |
| 0 | PQ32 | 1.01 ± 0.01 | 0.987 / 0.985 / 0.998 | 0.969 / 0.968 / 0.997 |
| 0.25 | SQ8 | 8.0 ± 0.3 | 0.999 / 0.999 / 0.999 | 0.952 / 0.952 / 0.953 |
| 0.25 | PQ32 | 2.20 ± 0.04 | 0.980 / 0.987 / 0.999 | 0.932 / 0.935 / 0.953 |
| 0.25 | PQ16 | 1.56 ± 0.02 | 0.751 / 0.764 / 0.999 | 0.615 / 0.604 / 0.953 |
| 0.5 | SQ8 | 850 ± 2 | 0.774 / 0.992 / 0.993 | 0.652 / 0.782 / 0.783 |
| 0.5 | PQ32 | 23.6 ± 0.5 | 0.304 / 0.989 / 0.992 | 0.464 / 0.775 / 0.783 |
| 0.5 | PQ16 | 5.34 ± 0.05 | 0.125 / 0.957 / 0.993 | 0.265 / 0.628 / 0.783 |
| 1 | SQ8 | 3,827 ± 10 | 0.787 / 0.998 / 0.998 | 0.41 / 0.69 / 0.69 (± 0.18) |
| 1 | PQ32 | 69 ± 2 | 0.722 / 0.992 / 0.999 | 0.22 / 0.69 / 0.69 (± 0.17) |
| 1 | PQ16 | 11.8 ± 0.1 | 0.693 / 0.959 / 0.999 | 0.09 / 0.70 / 0.69 (± 0.18) |

New-item intervals are ± 0.001 to ± 0.012 (± 0.02 for PQ16 at mix 1),
user-query intervals ± 0.001 to ± 0.03 except at mix 1. Every conclusion
of the single run holds: retraining restores the walk once the error
ratio is 5 or more, and in-distribution inserts give a ratio of 1.00 to
1.01. Two things the single run could not show: the gain from retraining
PQ32 at mix 0.25 (+0.006 new-item recall, ratio 2.2) is outside the
intervals and so real, while PQ16's (+0.013 at ratio 1.56) is also real,
so a threshold of 2 does leave a measurable gain on the table there; and
user-query recall at mix 1 depends heavily on which items drift (0.69 ±
0.18 even on f32), so the single run's 0.57 was one draw from a wide
distribution. A PQ retrain takes 4.0 ± 0.1 s (PQ32) and 2.7 ± 0.2 s
(PQ16) on two threads.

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
diversity 0.2, 10 s after a 2 s warm-up. 5 trials (`--build-seed` varies
the graph build), means and 95% intervals
([`results/trials/inproc-summary.txt`](results/trials/inproc-summary.txt);
the earlier single run is in [`results/inproc.txt`](results/inproc.txt)):

| stage (1 thread, 9,360 ± 118 req/s) | p50 µs | p99 µs | p99.9 µs |
|---|---:|---:|---:|
| user tower | 1.1 | 1.4 | 1.5 |
| retrieve (HNSW, top-200) | 34.4 ± 0.4 | 44.5 ± 0.7 | 58.9 ± 0.9 |
| features | 0.7 | 1.2 | 1.5 |
| rank (200 rows) | 61.7 ± 1.8 | 69.4 ± 0.7 | 86.0 ± 0.7 |
| re-rank (MMR) | 8.5 ± 0.2 | 9.5 ± 0.1 | 17.1 ± 3.7 |
| **total** | **106.4 ± 1.6** | **126.4 ± 1.3** | **137.2 ± 0.8** |

With 4 threads: 35,353 ± 289 req/s, p99 125.8 ± 2.1 µs. With 8: 59,933
± 516 req/s, p99 171.7 ± 1.5 µs. Per-request time grows with thread
count; likely causes are the threads sharing caches and memory bandwidth,
and work beyond six threads landing on the slower core cluster.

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
| inline | 2,000 | all | 287.5 ± 0.8 | 326.7 ± 2.7 | 365 ± 6 | 182 ± 7 |
| inline | 8,000 | all | 153.1 ± 0.1 | 179.6 ± 2.4 | 241 ± 75 | 132 ± 2 |
| inline | 16,000 | all | 153.2 ± 0.1 | 191.2 ± 14.6 | 260 ± 51 | 134 ± 7 |
| inline | **32,000** | **all** | **222.1 ± 2.0** | **316.8 ± 2.1** | **361 ± 9** | 206 ± 1 |
| inline | 40,000 | all | 246.8 ± 8.4 | 373.5 ± 75.8 | 656 ± 483 | 212 ± 3 |
| inline | 44,000 | all, falling behind | 1,071 to 303,825 | 7,365 to 620,757 | | 208 ± 2 |
| inline | 48,000 † | all, falling behind | 809,501 | 1,542,455 | 1,634,730 | 204 |
| inline | 64,000 † | 47% (53% timed out) | 3,225,420 | 5,003,805 | 5,003,805 | 205 |
| pool (8 compute threads, queue 256) | 8,000 | all | 162.9 ± 0.2 | 190.1 ± 5.5 | 260 ± 84 | 136 ± 4 |
| pool | 32,000 | all | 243.2 ± 1.6 | 328.0 ± 1.4 | 360 ± 3 | 217 ± 1 |
| pool | 2,000 † | all | 293 | 331 | 1,238 | 170 |
| pool | 16,000 † | all | 164 | 200 | 262 | 139 |
| pool | 48,000 † | all, falling behind | 166,068 | 419,693 | 430,178 | 222 |
| pool | 64,000 † | 58% (42% timed out) | 3,244,294 | 5,003,805 | 5,003,805 | 223 |

5 trials per rate, means and 95% intervals
([`results/trials/http-summary.txt`](results/trials/http-summary.txt));
at 44,000 req/s the trials are not one distribution (four between 1.1 and
1.5 ms p50, one at 304 ms: the server is at its edge and a run either
keeps up or does not), so the table gives the range. † Single runs from
[`results/`](results/) (`http-*.txt`), not repeated: the overload rates
measure an unbounded queue, and the pool rows add nothing the inline rows
do not show.

The server sustains 32,000 req/s at a p99 of 0.32 ms and 40,000 at 0.34
to 0.48 ms (the five trials), and saturates between 40,000 and 44,000: server-side time stays near 200 µs at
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

### What each stage buys

`ablation`: 2,000 users (spread evenly over the user table), k=10, scored
against the generator's true click probability given examination. Training
writes the ground truth (`truth.safetensors`) next to the artifacts;
`python -m rankd_train.truth --artifacts artifacts` regenerates it for older
artifacts and checks that the regenerated features match theirs. See the
`ablation` binary's docs for the metrics.
"in true top-100" is the share of the list among the user's 100 most
relevant of 100,000 items. Latency is single-thread wall clock per list,
each variant timed over all users after a warm-up
([`results/ablation.txt`](results/ablation.txt)).

| variant | true p | nDCG@10 | in true top-100 | categories | intra-list cosine | p50 / p99 µs |
|---|---:|---:|---:|---:|---:|---:|
| popularity (not personalised) | 0.350 | 0.377 | 0.082 | 7.00 | 0.682 | |
| retrieval only (HNSW top-10 by cosine) | 0.690 | 0.786 | 0.385 | 1.74 | 0.772 | 23.6 / 32.8 |
| retrieval 200 + ranker | **0.717** | **0.813** | **0.430** | 1.66 | 0.673 | 100.8 / 121.5 |
| + MMR, diversity 0.2 (default) | 0.715 | 0.810 | 0.425 | 1.78 | 0.652 | 106.7 / 126.2 |
| + MMR, diversity 0.5 | 0.704 | 0.796 | 0.392 | 2.17 | 0.582 | 106.4 / 126.1 |
| ranker over all 100,000 items, no retrieval | 0.700 | 0.793 | 0.402 | 1.66 | 0.638 | 31,673 / 32,382 |
| best possible list | 0.878 | 1 | 1 | | | |

* **Retrieval does most of the work**: from 0.38 to 0.79 nDCG over
  popularity in 24 µs.
* **The ranker adds 2.7 points of nDCG and 4.5 points of top-100 overlap**
  for 77 µs. It sees what the two-tower model does not: item popularity
  and age, which are part of true relevance.
* **MMR at the default 0.2 costs 0.25 points of nDCG** for 7% more
  categories per list and a lower intra-list similarity; at 0.5, 1.6 points
  for 31% more categories. Whether that is worth it is a product question
  this synthetic data cannot answer: the generator has no reward for
  diversity.
* **Ranking everything is worse than ranking 200 retrieved items**, and
  300 times slower. The ranker is trained on logged impressions, which the
  logging policy drew mostly from popular and on-topic items; on the full
  catalog it meets items unlike anything it was trained on and promotes
  some of them. The retrieval stage is a guard against that, not only a
  cost saving.

Where the best possible list sits (0.878 true p) shows how much is left:
the two-tower model and the ranker are both far from the ceiling.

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
(`keep_pruned`, which keeps near-duplicate data navigable); the heuristic
links only one exact copy of a node before its other directions (with ties
accepted, as in hnswlib, every copy passed, so a vector stored more than M
times became a clique with no edges out that a search could not leave);
construction runs on all cores with one mutex per adjacency list, after
which the graph is frozen into flat arrays and queried without locks; inserts
link their layers bottom-up (see [Index connectivity](#index-connectivity)
for the race this fixes); and a post-build repair guarantees that every layer is strongly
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

**Compressed embeddings: walk on codes, re-score the beam in f32.** With
`--quantization`, every node also has a code: SQ8 (one byte per dimension,
per-dimension affine scale learned from the build data) or PQ (`m` bytes,
one per subspace, 256 k-means centroids each). Only the graph walk reads
codes. Distances are asymmetric: the query stays f32 and is folded once per
query into per-dimension weights (SQ8) or `m x 256` lookup tables (PQ), so
the SQ8 kernel is a widening multiply-add over bytes and PQ is `m` table
lookups. The `ef` nodes left in the beam are re-scored with the f32 vectors,
so every returned distance is exact and the beam width is the re-rank
depth. Construction, repair and merges use f32, so the graph is identical
with or without codes and the codec can be switched at load time without a
rebuild. By default the serving engine keeps the f32 copy in memory, so
there quantisation is a bandwidth and cache-footprint optimisation of the
walk, not a memory saving (measured in
[Compressed embeddings](#compressed-embeddings)); `--vectors on-disk`
moves it to a file (next paragraph).

**Vectors on disk: one file per graph, read for the re-score.**
`Hnsw::offload_vectors` frees a quantised index's f32 vectors and keeps a
[`VectorFile`](crates/hnsw/src/ondisk.rs) instead: the walk runs on the
codes as before and every node left in the beam is re-scored with its row
read by `pread` (one 256-byte read per candidate; `mmap` would need
`unsafe`), so the results are exactly those of the resident index. The
serving engine writes the file into `--vector-dir` and unlinks it as soon
as it is created, so it lives as long as the graph that reads it (requests
still holding an older graph keep its file open); its space shows in
`df`, not `ls`. Only a kill landing between the file's creation and its
unlinking leaves one behind, and start-up removes those (the name carries
the creating process id; files of running processes are kept). Everything else that needed the
vectors now has a path without the resident copy:

* MMR uses the rows the re-score just read (kept in the search scratch),
  and reads only rows the retrieval did not (none, in practice); delta
  rows are in memory anyway.
* A merge reads the whole file into memory, compacts, inserts, checks the
  codebook's drift and retrains it on that resident copy, writes the
  merged graph's vectors to a new file and frees them again. So the f32
  vectors are resident *during a merge* (plus the merged copy being
  built), not between merges: the peak is that of the in-memory mode.
* Snapshots stream the rows from the file into the snapshot, byte for byte
  the snapshot the in-memory mode writes; either mode starts from either's
  snapshot.
* Start-up builds the index (or decodes the snapshot) in memory and then
  offloads it, so the start-up peak is also that of the in-memory mode.

What is not available on disk: an index without codes (`--vectors on-disk`
without `--quantization` is refused at start-up, since a walk on f32 rows
read one by one would be hopeless), and the index crate's `extend`,
`compact` and `retrain_quantization` on an offloaded index (they return an
error or panic with a message telling the caller to load the vectors
first; `Segments::merge` does that itself). The delta's rows (at most
`--max-unmerged`, 1 MB at the default) stay in memory.

The index crate also has a read-only form, [`CodeIndex`](crates/hnsw/src/ondisk.rs),
loaded straight from an index file (the vectors section is skipped, never
allocated), that can re-score only the best `r * k` candidates, or none;
see [Memory without the f32 vectors](#memory-without-the-f32-vectors).

**OPQ.** Plain PQ cuts each vector into contiguous slices, whatever the
directions the data varies in. OPQ (Ge et al., 2013, the non-parametric
variant) learns an orthogonal rotation first, alternating eight times
between training PQ on the rotated sample and setting the rotation to the
orthogonal Procrustes solution that best maps the vectors onto their
reconstructions (the polar factor of `sum y x^T`, by Newton-Schulz
iteration in f64). A rotation preserves inner products and distances, so
a query is rotated once (a 64 x 64 matrix-vector product) and scored with
ordinary PQ tables; codes are the same size.

**Deletes: tombstones, then compaction at merge time.** A delete sets a bit
in a persistent, chunk-shared bit set (copy one 8 KB chunk and the chunk
table) published with the next catalog snapshot, so it costs a request
nothing to see it. Tombstoned nodes stay in the graph and are still
expanded, like any filtered node, so the graph stays navigable around
them; they are only kept out of the result set. The merge then removes
them: survivors are renumbered densely and keep their level and label (the
item id; graph nodes carry labels so that removing a node never changes
an item's id), each list that pointed at a removed node is re-chosen with
the construction heuristic from its surviving neighbours plus the removed
node's neighbours (the local repair of FreshDiskANN), a removed entry point
is replaced by the highest surviving node, and the connectivity repair runs
over the result. Merges start when enough deletes or inserts are pending,
and a merge computed from an older graph cannot be installed (it would
resurrect or lose items), which `rebase` checks.

**Snapshots: whole-catalog, atomic replace.** A snapshot is the graph
(vectors, codes, labels), the delta, the deleted ids and the inserted
items' features, streamed through a CRC-32 into a temporary file in the
target directory, `fsync`ed, renamed over the target, and the directory
`fsync`ed, so a crash at any point leaves the old or the new file. Loading
checks the end marker, length and checksum before parsing, then validates
the structure (graph invariants, id ranges, feature ranges) and refuses a
snapshot taken with different artifacts (the manifest's CRC is stored). A
corrupt snapshot stops start-up rather than silently falling back to the
artifacts and dropping the inserts. The writer reads an immutable catalog
version, so serving is not paused.

**Write-ahead log: one record per change, numbered by the catalog.** Each
insert batch or delete gets the next sequence number and is appended to the
log under the catalog's writer lock, before the new catalog version is
published, so the log's order is the order changes were applied in and a
change is never visible without its record (unless the write itself fails,
in which case the change is refused). A record is `length, sequence number,
payload CRC-32, header CRC-32, payload`, written with one `write` call (the
header checksum covers the 16 bytes before it); the payload carries the
normalised vectors and features and the ids the insert got, so replay can
check that it reproduces the same ids. Every snapshot stores the sequence
number of the last change it contains; start-up loads the snapshot, applies
the log's records from the next number on (merging whenever the delta fills
up, since backpressure does not apply), and refuses to start if numbers are
missing in between, for example because an older snapshot was put back. A
successful snapshot then cuts the log: back to its header if nothing was
logged meanwhile, otherwise by copying the later records to a new file that
replaces it atomically. A crash between the snapshot's rename and the cut
is harmless, because replay skips records the snapshot already holds.

Torn writes are told apart from corruption by the header checksum and by
position. A record whose header checksums but whose payload runs past the
end of the file, or fails its payload checksum with only zero bytes after
it, or whose header is incomplete or fails its checksum with only zero
bytes after it, is the incomplete last append, and is dropped and cut off
before anything else is written. A header checksum failure with data after
the header (every payload starts with a non-zero kind byte, so a complete
record never looks torn this way), a payload checksum failure with data
after it, a sequence gap or an undecodable record stops start-up, since
skipping it would silently lose the changes after it. In particular a
length field damaged to point past the end of the file is now reported as
corruption at that record's offset; the first log format (version 1, one
checksum over header and payload) could not tell that from a torn append.
Version 1 logs are still read, with the old rules, and rewritten
atomically in the current format before anything is appended; a log with a
newer version stops start-up and is left untouched. With `--wal-fsync always`, the
writer flushes before answering, outside the writer lock, so concurrent
writers share one flush (group commit). On macOS a flush is
`fcntl(F_FULLFSYNC)`, which also empties the drive's cache and costs about
3 ms; that, not the write, sets the price (see
[Write-ahead log](#write-ahead-log)). If a flush fails, the log refuses all
further writes until restart: after a failed `fsync` the kernel may have
dropped the dirty pages, so a retry that succeeds proves nothing.

**Auth: named credentials with scopes, checked in a route layer.** The
read, write and admin routes are three axum routers, each with a
middleware that asks one [`Auth`](crates/rankd/src/auth.rs) value whether
the request may proceed, so a new route cannot be added without picking a
class. Each accepted credential is stored as the exact bytes expected after
`Bearer ` (`name:token` for a named client), so checking a request is a
constant-time comparison against every accepted credential (all of them
always run; the time depends only on the configured credentials), and
every 401 has the same body, so neither timing nor responses tell a client
how close it was. A match yields the client's name, which the middleware
passes to the handlers for their logs, and its scopes. Snapshot failures
do not echo the I/O error to the client.

The accepted credentials live behind an `arc-swap` pointer: the file's
current clients, and every credential a reload removed, each with the
instant its own grace period ends (expired ones are dropped at the next
reload), so a rotation never pauses requests, needs no lock, and any
number of rotations keeps every recent credential until its deadline.
Re-reading happens on a blocking task woken by `SIGHUP` or the poll timer
(the signal handler is installed before the server listens). It takes a
file only if it is complete: a JSON object cut short does not parse (and
is recognised as cut short, not as invalid), a single token is only taken
with its trailing newline, and the file's modification time, size and
inode must be the same before and after the read; otherwise it reads again
every 100 ms, ten times, before giving up on that version.

Failed attempts are counted per key in a mutex-guarded map (at most 10,000
keys, the quietest dropped first) whose size is mirrored in an atomic, so
as long as nobody fails, requests never take the lock. The key is the
configured client that the credential names, otherwise the peer address.
Keying by name bounds the guesses at one client's token across all
addresses (10 per lockout cycle in total, not per address), and keeps the
other clients behind a shared proxy or NAT working when one of them, or an
attacker there, fails; the price is that anyone who knows a client's name
can keep that client locked out (see [Known gaps](#known-gaps)). A locked-out
key is refused before its credential is compared, which is what makes the
lockout slow down guessing rather than only report it.

**Codebook drift: measured by quantisation error, retrained at merge.**
The index remembers the label below which nodes were in the data its SQ8
ranges or PQ centroids were learned from. After each merge, the mean
squared quantisation error `|v - decode(code(v))|^2` of the nodes added
since is compared with that of the nodes it was learned from (each over
at most 8,192 evenly spaced nodes, from the stored codes, so the check
costs a decode per sampled node); once the ratio exceeds `--retrain-ratio`
(2) with at least `--retrain-min-items` (1,000) new nodes, the merge learns
the codebook again from every vector in the merged graph, re-encodes them
all, and installs the result with the merge. Retraining happens on the
merge thread, off the request path. The error ratio is a proxy: it says
the codes describe the new items worse, not by how much recall dropped;
the [measurement](#codebook-drift) below relates the two.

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
* Memory: merges that never load the whole vector file (insert with code
  distances and re-score neighbour candidates from the file, or merge
  segments), and batched re-score reads (`io_uring`, or a thread pool with
  one file descriptor each), since one synchronous `pread` per candidate
  neither hides SSD latency nor, on macOS, scales across threads (see
  [Serving with the vectors on disk](#serving-with-the-vectors-on-disk)).
* Index updates: merges copy the whole graph, which is fine at 10^5 items
  and too slow at 10^7, where the graph would be split into segments merged
  LSM-style, each with its own snapshot, so the write-ahead log could be
  cut per segment.
* Auth: tokens from a secret store instead of a file, mutual TLS or signed
  short-lived tokens instead of long-lived bearer secrets, and a general
  request rate limit per client.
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
* No updates: changing an item is a delete plus an insert under a new id.
  Deleted items keep their ranker features (12 bytes each) and a bit in the
  tombstone set for good; their vectors and graph rows go at the next merge.
* Snapshots rewrite the whole catalog (about 0.5 KB per item with SQ8
  codes). The crash-safety argument for them (temp file, `fsync`, rename,
  directory `fsync`) is tested by failing writes and leftover temp files.
* The write-ahead log is tested by `kill -9` of the real server (no
  acknowledged insert or delete lost, with concurrent writers and periodic
  snapshots cutting the log meanwhile), by every truncation offset of a log
  file and by corruption, but not by pulling power. A killed process loses
  nothing under any fsync policy, since its records are already in the page
  cache; only a power loss or kernel crash tells `always` from `interval`
  or `none`, and that was not tested. Under `interval`, up to one interval
  of acknowledged changes can be lost that way, under `none` whatever the
  OS has not written back.
* A change is visible to readers as soon as it is logged, before the flush
  that makes it durable (the writer is answered only after the flush). If
  the flush then fails, the request gets a 500 but the change stays
  visible until a restart, which may lose it; the log refuses further
  writes meanwhile.
* Every record header now has its own checksum, so a damaged length,
  sequence number or payload checksum is reported as corruption (tested
  for every bit of every record header, and for a length pointing past the
  end of a real log in each record). What is still ambiguous: damage to
  the *last* record's payload, with nothing after it, is indistinguishable
  from a torn append and is dropped, not reported; and a header whose
  damage happens to leave a valid CRC-32 (about 1 in 4 billion) would go
  unnoticed. Logs written by version 1 keep the old weakness until the
  first start-up of this version rewrites them.
* The log is replayed in full at start-up, and between snapshots it grows
  by about 270 bytes per inserted item and 25 per delete; with the default
  60 s snapshot interval and the measured insert rates it stays small, but
  nothing bounds it if snapshots keep failing.
* Auth is bearer tokens from a file, now with named clients and scopes,
  rotation that keeps every removed credential for its own grace period,
  and optional TLS. What that does not cover: per-name lockouts mean that
  anyone who knows a client's name (names are not secret) can keep that
  client locked out, up to `--auth-lockout-max-s` at a time, by sending
  wrong tokens under its name; unnamed guesses are still keyed by address,
  so clients without a name behind one proxy share a lockout, and an
  attacker with many addresses gets 10 guesses per address per cycle at the
  single-token form. A credential removed from the file works for the
  whole grace period (revoking one at once needs `--auth-token-grace-s 0`,
  which applies to every rotation). A file rewritten in place is taken only
  once it parses, a single token only with its final newline, and neither
  while it changes; a writer that stalls mid-file for longer than the
  retries (about 1 s) gets that version ignored and logged until the file
  changes again. A file overwritten in place without truncation, if the
  new text is shorter, keeps the old text's tail and is refused as invalid
  (trailing data, or a second line) until it is fixed. These rules detect
  an incomplete write by its shape; they are not a protocol, and renaming
  a complete file into place remains the reliable way. TLS has
  no client-certificate authentication, no OCSP stapling, no metric for
  the certificate's expiry (renewal is up to an external tool; the server
  only re-reads the files), and one certificate for every name (no SNI
  selection). A certificate reload checks that the files parse and the key
  matches; it does not check the chain or expiry, so an expired or
  wrongly-issued certificate is installed and only clients notice. Nothing
  limits request rates in general, only failed credentials. A token from `RANKD_AUTH_TOKEN` cannot be rotated and is
  visible to the same user through the process environment.
* `--vectors on-disk` keeps the f32 vectors out of memory between merges,
  but a merge reads the whole file back into memory (and builds the
  merged copy beside it), and start-up builds or decodes the index in
  memory before offloading it, so the peak memory is that of the
  in-memory mode; only the steady state is lower. Its reads are one
  synchronous `pread` per candidate: from the page cache they cost 0.3 µs
  on one thread but, on macOS, do not scale past 1 to 2 million per
  second per process (the on-disk server saturates near 5,000 to 10,000
  requests/s at 200 candidates, against 32,000 to 40,000 in memory), and
  past the page cache they cost about 70 µs each (14 ms for a k=200
  query). Linux has only a 2-core CI data point (it scales like the
  in-memory mode there), and a vector file larger than RAM was not measured.
  macOS's allocator keeps freed start-up buffers resident unless
  `MallocLargeCache=0` is set, which hides the saving in a default
  start's RSS. Codebooks are retrained only at
  merges, and only when the quantisation-error ratio crosses a fixed
  threshold, which was chosen from one synthetic drift pattern (items pulled
  toward the least-varying dimensions); other kinds of drift may degrade
  recall at a lower ratio or not at all at a higher one. A PQ retrain takes
  seconds on the two merge threads and delays that merge's install.
* PQ is not competitive on this data for graph navigation. OPQ (a learned
  rotation) fixes most of PQ16's loss (recall@10 0.65 to 0.89 at ef=64)
  and changes nothing measurable for PQ32, and neither reaches SQ8;
  residual coding was not tried. The quantisation, memory, OPQ, drift and
  delete numbers now have 5 trials with 95% intervals, but 5 seeds of one
  synthetic dataset on one laptop: the intervals say how much a rerun on
  this setup moves, not how the results transfer. The 1,000,000-vector
  synthetic, inserts, snapshot, WAL, HTTP and pipeline tables now have 5
  trials too (the HTTP overload rates and four pool rows excepted); the
  index table at the top, the M sweep, the connectivity diagnosis, the
  ablation, the diversity sweep, the geometry comparison and the
  criterion kernels are still single runs.
* The ablation scores against the generator's ground truth, which has no
  notion of diversity or novelty, so it can only show what MMR costs, not
  what it buys.
* Every request scans the unmerged delta exactly, so retrieval gets slower
  as it fills (capped by `--max-unmerged`, default 4,096). The sustained
  insert rate is bounded by merge throughput, about 9,400 items/s with the
  default two merge threads; faster bursts are refused with 503 once the
  delta is full. Each merge copies the whole graph, which does not scale
  past a few million items.
* Inserted items have no learned ranker embedding: they are scored with the
  mean item embedding plus their own features until the ranker is retrained.
* The browser demo is not the benchmark: its catalogue is 30,000 items
  from a model trained for the demo (2 epochs, the default config), shipped
  with the item embeddings and the ranker's item table as int8 (decoded to
  f32 on load), so its ranker is close to but not bit-identical with the
  PyTorch export; it builds its index with `ef_construction` 100 on one
  thread; and its timings are averages over repeated runs inside one
  browser tab, which vary with the browser and the machine's load (in a
  backgrounded tab they were 2 to 3 times higher). Queries built from
  picked topics are a heuristic (the mean user-tower output of the users
  most drawn to each topic, pulled toward the topic's items), not a
  trained model of a new user. Its 2-D map is a t-SNE projection, so hops
  that are short in 64-d can look long.
* The Docker image and compose stack are tested in CI
  (`scripts/docker-smoke.sh`: non-root user, health check, auth, an insert
  kept across a SIGTERM restart, Prometheus scraping, the Grafana
  dashboard loading), but not the dashboard's panel queries one by one, and
  the release workflow has not had a tagged run. The smoke test runs the
  image over plain HTTP; `rankd health --tls` is tested against the binary,
  not inside the image.
* MPS training is not bit-reproducible, so a retrained model will show
  slightly different quality and index numbers.
* Single process.

## Testing

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release
cd train && ruff check . && ruff format --check . && python -m pytest -q
scripts/docker-smoke.sh   # the image and the compose stack (needs Docker)
```

The Rust tests include proptest properties for the index (graph invariants,
every layer strongly connected after repair even with duplicates and `m = 2`,
sorted unique results with exact distances, exactness of a full-width beam,
filtered search, serialisation round trips), for online inserts (repeated
`extend` keeps the graph valid, strongly connected and exact at full width;
search over graph plus delta is correct before and after merges and finds
every inserted vector; filters apply to delta rows; recall near inserted
items matches a fresh build), for deletes (random sequences of inserts,
deletes and deferred merges checked against a model of the live set:
deleted ids never come back, a full-width beam is exact over the live set
before and after compaction, merged graphs are valid and strongly connected
on every layer; a stale merge cannot be installed), for quantised search
(exact re-scored distances, filters, exactness of a full beam, round trips,
OPQ included; the OPQ rotation is the polar factor of a known matrix and
lowers PQ's error on correlated data), for the code-only index (re-scoring
the whole beam from the vector file gives exactly the resident index's
results, after compaction too; loading skips the vectors; mismatched or
truncated vector files and unquantised indexes are refused; an index with
its vectors offloaded to a file answers, serialises and merges exactly
like the resident one, hands its re-scored rows to the caller, and refuses
extension, compaction and retraining), for serving with the vectors on
disk (every user's list identical to the in-memory SQ8 engine through
inserts, deletes, merges and PQ; drift retraining; snapshots byte for
byte identical to the in-memory mode's and loadable by either mode; no
vector file left in the directory; `kill -9` with merges running and a
restart; the flag refused without quantisation),
for snapshots (every truncation of a sample file and random byte
corruption are rejected; a write failing half-way and a temp file left by a
crash leave the previous snapshot loadable), for the write-ahead log
(replay restores exactly the changes made after the snapshot under each
fsync policy; records a snapshot covers are skipped, records after it kept
when the log is cut; a real log file cut at every byte offset replays
exactly its complete records and accepts appends afterwards; a corrupt
record before the end, a damaged bit in any record header (the last
record's included), a length pointing past the end of the file, a log from
other artifacts, a log of a newer version and a log that starts after the
snapshot ends stop start-up; version 1 logs, whole or torn, are replayed
and rewritten in the current format), `kill -9` tests that start the
`rankd` binary (and kill it on drop, so a failing test leaves no server
behind), write over HTTP (sequentially, and from four threads while
periodic snapshots cut the log), kill it with SIGKILL three times and check
every acknowledged insert and delete after each restart, auth tests
(missing, malformed and wrong tokens get identical 401s and change nothing,
reads can be protected, a server without a token refuses writes with 403,
the token is not in `ps` output; on the real binary, a token file rotated
by `SIGHUP` and by polling, the old token accepted during the grace period
and refused after it, a broken file ignored; repeated wrong tokens locking
one address out with 429 while others and open reads are unaffected, the
backoff doubling to its cap, the window and a correct token resetting it;
JSON token files with named clients, each reaching exactly its scopes,
bad files refused, lockouts keyed by the named client from every address
and by address otherwise, three rotations within one grace period keeping
every token until its own deadline, files cut at many offsets or left
half-written refused while one completed during the retries is taken, and
on the real binary the client's name in the write log), TLS (a
self-signed certificate generated by rcgen at test time; trusted,
untrusted and plain-HTTP clients, a silent client that never shakes hands,
mismatched keys, and the binary with `--tls-cert`/`--tls-key`; certificate
reload in process, where a mismatched pair, a truncated certificate and a
key file holding a certificate are refused and counted while the old
certificate keeps serving, then the new pair is taken, a client trusting
only it connects, one trusting only the old one fails even with cached
session tickets, and a connection opened before the swap keeps working;
on the binary, `SIGHUP` refusing half a rotation and then taking the
whole one; and `rankd health --tls` succeeding with `--ca-cert` and with
`--insecure-skip-verify` on loopback, failing with an untrusted
certificate, a wrong server name, plain HTTP or no trust given, and
refusing `--insecure-skip-verify` off loopback), codebook drift (drifted inserts raise the
error ratio and are retrained at the next merge, in-distribution ones are
not, the codebook's age survives a snapshot; retraining restores recall
on a synthetic set where the build-time codes lose it), compaction keeping
every live link, and for MMR, parity against committed PyTorch fixtures
(`train/rankd_train/fixtures.py` regenerates them), and pipeline and HTTP
tests on a tiny committed model, including inserts, backpressure, merges and
requests running concurrently with inserts and background merges; embeddings
of huge and subnormal values normalised like `[1.0; d]` (and bit-identical
results for ordinary ones), batches above `--max-unmerged` refused with 400,
the merge threshold validated at start-up, `k` above 100 with the default
`rerank_pool`, a merge failing on an unwritable vector directory retried
with backoff and recovering, and a token rotation with the largest
`--auth-token-grace-s` on the real binary. There is
no `unsafe` code; the workspace sets `unsafe_code = "forbid"`.

## License

Apache-2.0. See [LICENSE](LICENSE).
