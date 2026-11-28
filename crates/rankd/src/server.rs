//! HTTP front end: `POST|GET /recommend`, `POST /items`, `DELETE /items/{id}`,
//! `POST /snapshot`, `GET /health`,
//! `GET /metrics`.
//!
//! `POST /items` adds items to the catalog (see [`crate::catalog`]); they are
//! retrievable by the next request. It is cheap (an append and a pointer
//! swap) and runs inline whatever the executor; merging new items into the
//! graph happens on a background thread.
//!
//! Two ways to run the CPU-bound pipeline (selected by [`Executor`]):
//!
//! * **Inline** on the tokio worker that parsed the request. No thread hop,
//!   lowest latency at moderate load. There is no queue the service can see:
//!   under overload, work piles up in tokio's run queues and socket buffers,
//!   so latency grows without bound instead of requests being rejected.
//! * **Pool**: a fixed set of compute threads fed by a bounded queue. The
//!   async workers only do I/O. When the queue is full the request is
//!   rejected with `503` at once, so overload turns into fast, explicit
//!   rejections rather than unbounded queueing. Costs one cross-thread
//!   handoff per request.
//!
//! The README reports measured latency for both.
//!
//! Write routes (`POST /items`, `DELETE /items/{id}`, `POST /snapshot`) and,
//! optionally, read routes are guarded by a bearer token; see
//! [`crate::auth`].

use std::cell::RefCell;
use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::thread::JoinHandle;
use std::time::Instant;

use axum::Router;
use axum::body::Bytes;
use axum::extract::{Path, Query, State};
use axum::http::{StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use crossbeam_channel::{Sender, TrySendError};
use serde::Deserialize;
use serde_json::json;
use tokio::sync::oneshot;

use crate::auth::{Auth, FailureLimiter, Route, Verdict};
use crate::catalog::{DeleteError, InsertError, NewItem};
use crate::metrics::{Metrics, Outcome};
use crate::pipeline::{self, Engine, EngineError, Request, Scratch};

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

type Job = Box<dyn FnOnce(&Engine, &mut Scratch) + Send>;

/// Fixed compute threads behind a bounded MPMC queue.
#[derive(Debug)]
pub struct ComputePool {
    tx: Option<Sender<Job>>,
    threads: Vec<JoinHandle<()>>,
    queued: Arc<AtomicUsize>,
}

impl ComputePool {
    #[must_use]
    pub fn new(engine: Arc<Engine>, threads: usize, queue_capacity: usize) -> Self {
        let (tx, rx) = crossbeam_channel::bounded::<Job>(queue_capacity.max(1));
        let queued = Arc::new(AtomicUsize::new(0));
        let threads = (0..threads.max(1))
            .map(|i| {
                let rx = rx.clone();
                let engine = Arc::clone(&engine);
                let queued = Arc::clone(&queued);
                std::thread::Builder::new()
                    .name(format!("rankd-compute-{i}"))
                    .spawn(move || {
                        let mut scratch = Scratch::default();
                        while let Ok(job) = rx.recv() {
                            queued.fetch_sub(1, Ordering::Relaxed);
                            job(&engine, &mut scratch);
                        }
                    })
                    .expect("spawning compute thread")
            })
            .collect();
        Self {
            tx: Some(tx),
            threads,
            queued,
        }
    }

    /// Enqueues `job`, or returns `false` if the queue is full.
    fn try_submit(&self, job: Job) -> bool {
        let Some(tx) = &self.tx else { return false };
        self.queued.fetch_add(1, Ordering::Relaxed);
        match tx.try_send(job) {
            Ok(()) => true,
            Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => {
                self.queued.fetch_sub(1, Ordering::Relaxed);
                false
            }
        }
    }

    #[must_use]
    pub fn queued(&self) -> usize {
        self.queued.load(Ordering::Relaxed)
    }
}

impl Drop for ComputePool {
    fn drop(&mut self) {
        drop(self.tx.take()); // closes the queue; workers exit after draining
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

#[derive(Debug)]
pub enum Executor {
    Inline,
    Pool(ComputePool),
}

#[derive(Debug)]
pub struct AppState {
    pub engine: Arc<Engine>,
    pub metrics: Metrics,
    executor: Executor,
    in_flight: AtomicUsize,
    auth: Auth,
    /// Requests refused with 401 or 403.
    auth_failures: AtomicU64,
    limiter: FailureLimiter,
    /// The served TLS certificate, for its reload counters.
    tls: Option<Arc<crate::tls::CertResolver>>,
}

impl AppState {
    /// State with no authentication ([`Auth::Open`]); see
    /// [`with_auth`](Self::with_auth).
    #[must_use]
    pub fn new(engine: Arc<Engine>, executor: Executor) -> Self {
        Self {
            engine,
            metrics: Metrics::default(),
            executor,
            in_flight: AtomicUsize::new(0),
            auth: Auth::Open,
            auth_failures: AtomicU64::new(0),
            limiter: FailureLimiter::default(),
            tls: None,
        }
    }

    /// This state reporting `resolver`'s certificate reloads in `/metrics`.
    #[must_use]
    pub fn with_tls(self, resolver: Arc<crate::tls::CertResolver>) -> Self {
        Self {
            tls: Some(resolver),
            ..self
        }
    }

    /// This state with `limiter` counting failed attempts.
    #[must_use]
    pub fn with_limiter(self, limiter: FailureLimiter) -> Self {
        Self { limiter, ..self }
    }

    #[must_use]
    pub fn auth(&self) -> &Auth {
        &self.auth
    }

    /// This state with `auth` guarding the routes.
    #[must_use]
    pub fn with_auth(self, auth: Auth) -> Self {
        Self { auth, ..self }
    }

    #[must_use]
    pub fn in_flight(&self) -> usize {
        self.in_flight.load(Ordering::Relaxed)
    }
}

/// Counts a request as in flight until dropped.
struct InFlight<'a>(&'a AtomicUsize);

impl<'a> InFlight<'a> {
    fn new(counter: &'a AtomicUsize) -> Self {
        counter.fetch_add(1, Ordering::Relaxed);
        Self(counter)
    }
}

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

pub fn router(state: Arc<AppState>) -> Router {
    let reads = Router::new()
        .route("/recommend", get(recommend_get).post(recommend_post))
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route_layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            authorize_read,
        ));
    let writes = Router::new()
        .route("/items", post(insert_items))
        .route("/items/{id}", delete(delete_item))
        .route_layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            authorize_write,
        ));
    let admin = Router::new()
        .route("/snapshot", post(save_snapshot))
        .route_layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            authorize_admin,
        ));
    reads.merge(writes).merge(admin).with_state(state)
}

async fn authorize_read(
    State(state): State<Arc<AppState>>,
    req: axum::extract::Request,
    next: Next,
) -> Response {
    authorize(&state, Route::Read, req, next).await
}

async fn authorize_write(
    State(state): State<Arc<AppState>>,
    req: axum::extract::Request,
    next: Next,
) -> Response {
    authorize(&state, Route::Write, req, next).await
}

async fn authorize_admin(
    State(state): State<Arc<AppState>>,
    req: axum::extract::Request,
    next: Next,
) -> Response {
    authorize(&state, Route::Admin, req, next).await
}

/// Who made a request that passed authentication (`anonymous` when the
/// route needs no credential); the write handlers log it.
#[derive(Debug, Clone)]
pub struct ClientName(pub Arc<str>);

fn client_name(c: Option<&axum::Extension<ClientName>>) -> &str {
    c.map_or("anonymous", |c| &c.0.0)
}

/// Runs the route if `state.auth` lets this request through. Refusals carry
/// no detail: the same body whether the header was missing, malformed or
/// held the wrong token. A client address with too many recent failures
/// gets 429 without its token being looked at.
async fn authorize(
    state: &AppState,
    route: Route,
    mut req: axum::extract::Request,
    next: Next,
) -> Response {
    let needs_token = state.auth.needs_token(route);
    let addr = req
        .extensions()
        .get::<axum::extract::ConnectInfo<std::net::SocketAddr>>()
        .map(|c| c.0.ip());
    let header = req
        .headers()
        .get(header::AUTHORIZATION)
        .map(axum::http::HeaderValue::as_bytes);
    // Failures count against the client the credential names, if it names
    // a configured one, otherwise against the peer address.
    let key = state.auth.client_key(header, addr);
    let now = std::time::Instant::now();
    if needs_token && let Err(wait) = state.limiter.check(&key, now) {
        let mut resp = error_response(StatusCode::TOO_MANY_REQUESTS, "too many failed attempts");
        let secs = wait.as_secs() + u64::from(wait.subsec_nanos() > 0);
        if let Ok(v) = header::HeaderValue::from_str(&secs.max(1).to_string()) {
            resp.headers_mut().insert(header::RETRY_AFTER, v);
        }
        return resp;
    }
    match state.auth.check_at(route, header, now) {
        Verdict::Allow { client } => {
            if needs_token {
                state.limiter.record_success(&key);
            }
            if let Some(name) = client {
                req.extensions_mut().insert(ClientName(name));
            }
            next.run(req).await
        }
        Verdict::Unauthorized => {
            state.auth_failures.fetch_add(1, Ordering::Relaxed);
            if let Some(d) = state.limiter.record_failure(&key, now) {
                tracing::warn!(
                    client = ?key,
                    lockout_s = d.as_secs_f64(),
                    "too many failed auth attempts; client locked out"
                );
            }
            let mut resp = error_response(StatusCode::UNAUTHORIZED, "unauthorized");
            resp.headers_mut().insert(
                header::WWW_AUTHENTICATE,
                header::HeaderValue::from_static("Bearer"),
            );
            resp
        }
        Verdict::Forbidden { client } => {
            state.auth_failures.fetch_add(1, Ordering::Relaxed);
            if let Some(name) = client {
                // A valid credential, so not a guess.
                state.limiter.record_success(&key);
                tracing::warn!(client = %name, route = ?route, "client lacks the scope for this route");
            }
            error_response(StatusCode::FORBIDDEN, "forbidden")
        }
    }
}

fn json_response(status: StatusCode, body: Vec<u8>) -> Response {
    (status, [(header::CONTENT_TYPE, "application/json")], body).into_response()
}

fn error_response(status: StatusCode, message: &str) -> Response {
    let body = serde_json::to_vec(&json!({ "error": message })).unwrap_or_default();
    json_response(status, body)
}

/// Runs the pipeline on the configured executor. `None` means the request
/// was shed because the compute queue was full.
async fn run(state: &AppState, req: Request) -> Option<Result<pipeline::Response, EngineError>> {
    match &state.executor {
        Executor::Inline => {
            Some(SCRATCH.with(|s| state.engine.recommend(&req, &mut s.borrow_mut())))
        }
        Executor::Pool(pool) => {
            let (tx, rx) = oneshot::channel();
            let job: Job = Box::new(move |engine, scratch| {
                let _ = tx.send(engine.recommend(&req, scratch));
            });
            if !pool.try_submit(job) {
                return None;
            }
            rx.await.ok()
        }
    }
}

async fn handle(state: &AppState, parsed: Result<Request, String>) -> Response {
    let start = Instant::now();
    let _in_flight = InFlight::new(&state.in_flight);
    let (outcome, response) = match parsed {
        Err(msg) => (
            Outcome::BadRequest,
            error_response(StatusCode::BAD_REQUEST, &msg),
        ),
        Ok(req) => match run(state, req).await {
            None => (
                Outcome::Overloaded,
                error_response(StatusCode::SERVICE_UNAVAILABLE, "overloaded"),
            ),
            Some(Ok(resp)) => {
                state.metrics.record_stages(&resp.timings, resp.candidates);
                match serde_json::to_vec(&resp) {
                    Ok(body) => (Outcome::Ok, json_response(StatusCode::OK, body)),
                    Err(e) => (
                        Outcome::Error,
                        error_response(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
                    ),
                }
            }
            Some(Err(e @ EngineError::UnknownUser(_))) => (
                Outcome::NotFound,
                error_response(StatusCode::NOT_FOUND, &e.to_string()),
            ),
            Some(Err(e @ EngineError::InvalidRequest(_))) => (
                Outcome::BadRequest,
                error_response(StatusCode::BAD_REQUEST, &e.to_string()),
            ),
            Some(Err(e)) => {
                tracing::error!(error = %e, "recommend failed");
                (
                    Outcome::Error,
                    error_response(StatusCode::INTERNAL_SERVER_ERROR, "internal error"),
                )
            }
        },
    };
    state.metrics.record_outcome(outcome);
    state
        .metrics
        .request
        .observe_ns(u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX));
    response
}

async fn recommend_post(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let parsed =
        serde_json::from_slice::<Request>(&body).map_err(|e| format!("invalid JSON body: {e}"));
    handle(&state, parsed).await
}

/// Query-string form for quick manual use: `/recommend?user_id=7&k=5`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RecommendQuery {
    user_id: u32,
    k: Option<usize>,
    candidates: Option<usize>,
    ef_search: Option<usize>,
    diversity: Option<f32>,
    rerank_pool: Option<usize>,
}

async fn recommend_get(
    State(state): State<Arc<AppState>>,
    query: Result<Query<RecommendQuery>, axum::extract::rejection::QueryRejection>,
) -> Response {
    let parsed = query.map_err(|e| e.body_text()).map(|Query(q)| {
        let mut req = Request::for_user(q.user_id);
        req.k = q.k.unwrap_or(req.k);
        req.candidates = q.candidates.unwrap_or(req.candidates);
        req.ef_search = q.ef_search;
        req.diversity = q.diversity.unwrap_or(req.diversity);
        req.rerank_pool = q.rerank_pool;
        req
    });
    handle(&state, parsed).await
}

/// `POST /items` body.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct InsertBody {
    items: Vec<NewItem>,
}

async fn insert_items(
    State(state): State<Arc<AppState>>,
    client: Option<axum::Extension<ClientName>>,
    body: Bytes,
) -> Response {
    let client = client_name(client.as_ref());
    let parsed = match serde_json::from_slice::<InsertBody>(&body) {
        Ok(b) => b,
        Err(e) => {
            return error_response(StatusCode::BAD_REQUEST, &format!("invalid JSON body: {e}"));
        }
    };
    match state.engine.insert_items(&parsed.items) {
        Ok(ids) => {
            tracing::info!(
                client,
                first = ids.start,
                count = ids.len(),
                "items inserted"
            );
            let items = state.engine.items();
            let body = json!({
                "ids": ids.collect::<Vec<u32>>(),
                "items": items.len(),
                "unmerged": items.index().delta_len(),
            });
            json_response(
                StatusCode::OK,
                serde_json::to_vec(&body).unwrap_or_default(),
            )
        }
        Err(e @ InsertError::Backpressure { .. }) => {
            tracing::debug!(client, "insert refused: backpressure");
            let mut resp = error_response(StatusCode::SERVICE_UNAVAILABLE, &e.to_string());
            resp.headers_mut()
                .insert(header::RETRY_AFTER, header::HeaderValue::from_static("1"));
            resp
        }
        Err(e @ InsertError::Durability(_)) => {
            tracing::error!(client, error = %e, "insert not durable");
            error_response(StatusCode::INTERNAL_SERVER_ERROR, "internal error")
        }
        Err(e) => error_response(StatusCode::BAD_REQUEST, &e.to_string()),
    }
}

/// `DELETE /items/{id}`: the item is not returned from the next request on;
/// a later merge removes it from the graph.
async fn delete_item(
    State(state): State<Arc<AppState>>,
    client: Option<axum::Extension<ClientName>>,
    Path(id): Path<u32>,
) -> Response {
    let client = client_name(client.as_ref());
    match state.engine.delete_item(id) {
        Ok(()) => {
            tracing::info!(client, id, "item deleted");
            let items = state.engine.items();
            let body = json!({
                "deleted": id,
                "items": items.len(),
                "pending_deletes": items.index().pending_deletes(),
            });
            json_response(
                StatusCode::OK,
                serde_json::to_vec(&body).unwrap_or_default(),
            )
        }
        Err(e @ (DeleteError::Unknown(_) | DeleteError::AlreadyDeleted(_))) => {
            error_response(StatusCode::NOT_FOUND, &e.to_string())
        }
        Err(e @ DeleteError::Durability(_)) => {
            tracing::error!(client, error = %e, "delete not durable");
            error_response(StatusCode::INTERNAL_SERVER_ERROR, "internal error")
        }
    }
}

/// `POST /snapshot`: writes the catalog to the configured snapshot file now.
async fn save_snapshot(
    State(state): State<Arc<AppState>>,
    client: Option<axum::Extension<ClientName>>,
) -> Response {
    let client = client_name(client.as_ref()).to_owned();
    tracing::info!(client, "snapshot requested");
    let engine = Arc::clone(&state.engine);
    let start = Instant::now();
    let result = tokio::task::spawn_blocking(move || engine.save_snapshot(false)).await;
    match result {
        Ok(Ok(saved)) => {
            let body = match saved {
                Some(s) => json!({
                    "bytes": s.bytes,
                    "items": s.items,
                    "unmerged": s.unmerged,
                    "seconds": start.elapsed().as_secs_f64(),
                }),
                None => json!({"unchanged": true}),
            };
            json_response(
                StatusCode::OK,
                serde_json::to_vec(&body).unwrap_or_default(),
            )
        }
        Ok(Err(e @ EngineError::NoSnapshotPath)) => {
            error_response(StatusCode::NOT_FOUND, &e.to_string())
        }
        Ok(Err(e)) => {
            tracing::error!(error = %e, "snapshot failed");
            error_response(StatusCode::INTERNAL_SERVER_ERROR, "snapshot failed")
        }
        Err(e) => {
            tracing::error!(error = %e, "snapshot task failed");
            error_response(StatusCode::INTERNAL_SERVER_ERROR, "snapshot failed")
        }
    }
}

async fn health(State(state): State<Arc<AppState>>) -> Response {
    let e = &state.engine;
    let items = e.items();
    let graph = items.index().base();
    let body = json!({
        "status": "ok",
        "users": e.n_users(),
        "items": items.len(),
        "inserted_items": items.inserted(),
        "deleted_items": items.index().deleted_count(),
        "index": {
            "m": graph.m(),
            "ef_construction": graph.ef_construction(),
            "default_ef_search": e.config().default_ef_search,
            "graph_items": graph.len(),
            "quantization": format!("{:?}", graph.quantization()),
            "unmerged_items": items.index().delta_len(),
            "pending_deletes": items.index().pending_deletes(),
            "merging": e.catalog().merging(),
            // After a failed merge: failures since the last success, and the
            // wait before the next attempt (0: none failing).
            "merge_failures_in_a_row": e.catalog().stats.merge_failures_in_a_row.load(Ordering::Relaxed),
            "merge_retry_s": e.catalog().stats.merge_retry_ms.load(Ordering::Relaxed) as f64 / 1e3,
            "vectors": match graph.vector_file() {
                None => json!({"storage": "memory"}),
                Some(f) => json!({
                    "storage": "on-disk",
                    "file_bytes": f.data_bytes(),
                    "reads": f.reads.load(Ordering::Relaxed),
                    "read_errors": f.read_errors.load(Ordering::Relaxed),
                }),
            },
        },
        "wal": e.wal().map(|w| json!({
            "fsync": format!("{:?}", w.policy()),
            "bytes": w.file_len(),
            "last_seq": w.last_seq(),
        })),
        "executor": match &state.executor {
            Executor::Inline => "inline",
            Executor::Pool(_) => "pool",
        },
    });
    json_response(
        StatusCode::OK,
        serde_json::to_vec(&body).unwrap_or_default(),
    )
}

async fn metrics(State(state): State<Arc<AppState>>) -> Response {
    let mut out = state.metrics.render(state.in_flight());
    let catalog = state.engine.catalog();
    let items = catalog.load();
    let stats = &catalog.stats;
    let load = |c: &std::sync::atomic::AtomicU64| c.load(Ordering::Relaxed);
    for (name, kind, help, value) in [
        (
            "rankd_items",
            "gauge",
            "Items in the catalog.",
            items.len() as u64,
        ),
        (
            "rankd_items_unmerged",
            "gauge",
            "Inserted items not yet merged into the graph (scanned exactly per request).",
            items.index().delta_len() as u64,
        ),
        (
            "rankd_items_inserted_total",
            "counter",
            "Items inserted at runtime.",
            load(&stats.inserted),
        ),
        (
            "rankd_item_inserts_rejected_total",
            "counter",
            "Insert calls refused because too many items were unmerged.",
            load(&stats.rejected),
        ),
        (
            "rankd_items_deleted_total",
            "counter",
            "Items deleted at runtime.",
            load(&stats.deleted),
        ),
        (
            "rankd_items_pending_delete",
            "gauge",
            "Deleted items still in the graph or delta (filtered per request until merged).",
            items.index().pending_deletes() as u64,
        ),
        (
            "rankd_items_compacted_total",
            "counter",
            "Deleted items removed from the graph by merges.",
            load(&stats.compacted),
        ),
        (
            "rankd_index_merges_total",
            "counter",
            "Delta merges installed.",
            load(&stats.merges),
        ),
        (
            "rankd_index_merge_failures_total",
            "counter",
            "Delta merges that failed.",
            load(&stats.merge_failures),
        ),
        (
            "rankd_index_merge_failures_in_a_row",
            "gauge",
            "Background merges that failed since the last one that succeeded (each retry waits twice as long, up to 60 s).",
            load(&stats.merge_failures_in_a_row),
        ),
    ] {
        let _ = writeln!(
            out,
            "# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {value}"
        );
    }
    let mut extra = vec![
        (
            "rankd_auth_failures_total",
            "counter",
            "Requests refused with 401 or 403.",
            state.auth_failures.load(Ordering::Relaxed),
        ),
        (
            "rankd_auth_throttled_total",
            "counter",
            "Requests refused with 429 because their client name or address had too many failed attempts.",
            state.limiter.throttled.load(Ordering::Relaxed),
        ),
        (
            "rankd_auth_lockouts_total",
            "counter",
            "Lockouts started after repeated failed attempts.",
            state.limiter.lockouts.load(Ordering::Relaxed),
        ),
        (
            "rankd_codebook_retrains_total",
            "counter",
            "Merges that learned the quantisation codebook again because of drift.",
            load(&stats.retrains),
        ),
        (
            "rankd_wal_replayed_total",
            "counter",
            "Changes applied from the write-ahead log at start-up.",
            load(&stats.replayed),
        ),
    ];
    if let Some(f) = items.index().base().vector_file() {
        // Counted per vector file; a merge starts a new one.
        extra.extend([
            (
                "rankd_vector_file_reads",
                "gauge",
                "Rows read from the current graph's vector file (re-scores and MMR).",
                f.reads.load(Ordering::Relaxed),
            ),
            (
                "rankd_vector_file_read_errors",
                "gauge",
                "Failed reads from the current graph's vector file.",
                f.read_errors.load(Ordering::Relaxed),
            ),
        ]);
    }
    if let Auth::Token { tokens, .. } = &state.auth {
        extra.extend([
            (
                "rankd_auth_token_rotations_total",
                "counter",
                "Times the token file was re-read and held new or changed credentials.",
                tokens.rotations.load(Ordering::Relaxed),
            ),
            (
                "rankd_auth_token_reload_failures_total",
                "counter",
                "Re-reads of the token file that found no valid token (the current one was kept).",
                tokens.reload_failures.load(Ordering::Relaxed),
            ),
        ]);
    }
    if let Some(tls) = &state.tls {
        extra.extend([
            (
                "rankd_tls_cert_reloads_total",
                "counter",
                "Times the TLS certificate and key were re-read and a different certificate installed.",
                tls.reloads.load(Ordering::Relaxed),
            ),
            (
                "rankd_tls_cert_reload_failures_total",
                "counter",
                "Re-reads of the TLS certificate and key that found no valid pair (the current one was kept).",
                tls.reload_failures.load(Ordering::Relaxed),
            ),
        ]);
    }
    if let Some(wal) = state.engine.wal() {
        let w = &wal.stats;
        extra.extend([
            (
                "rankd_wal_records_total",
                "counter",
                "Records appended to the write-ahead log.",
                load(&w.records),
            ),
            (
                "rankd_wal_bytes_total",
                "counter",
                "Bytes appended to the write-ahead log.",
                load(&w.bytes),
            ),
            (
                "rankd_wal_fsyncs_total",
                "counter",
                "Flushes of the write-ahead log to stable storage.",
                load(&w.fsyncs),
            ),
            (
                "rankd_wal_truncations_total",
                "counter",
                "Times the write-ahead log was cut back after a snapshot.",
                load(&w.truncations),
            ),
            (
                "rankd_wal_file_bytes",
                "gauge",
                "Current size of the write-ahead log.",
                load(&w.file_bytes),
            ),
            (
                "rankd_wal_unsynced_records",
                "gauge",
                "Records acknowledged to readers but not yet flushed to stable storage.",
                wal.unsynced_records(),
            ),
        ]);
        let _ = writeln!(
            out,
            "# HELP rankd_wal_fsync_seconds_total Time spent flushing the write-ahead log.\n\
             # TYPE rankd_wal_fsync_seconds_total counter\n\
             rankd_wal_fsync_seconds_total {}",
            load(&w.fsync_ns_total) as f64 / 1e9
        );
    }
    for (name, kind, help, value) in extra {
        let _ = writeln!(
            out,
            "# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {value}"
        );
    }
    // Index size: the merged graph (base) and the exactly scanned delta.
    let memory = items.index().base().memory();
    let delta_vector_bytes = items.index().delta_len() * items.index().dim() * size_of::<f32>();
    let _ = writeln!(
        out,
        "# HELP rankd_index_bytes Resident bytes of the index by part.\n\
         # TYPE rankd_index_bytes gauge\n\
         rankd_index_bytes{{part=\"graph\"}} {}\n\
         rankd_index_bytes{{part=\"vectors\"}} {}\n\
         rankd_index_bytes{{part=\"codes\"}} {}\n\
         rankd_index_bytes{{part=\"codebook\"}} {}\n\
         rankd_index_bytes{{part=\"delta_vectors\"}} {}",
        memory.graph_bytes,
        memory.vector_bytes,
        memory.code_bytes,
        memory.codebook_bytes,
        delta_vector_bytes,
    );
    let _ = writeln!(
        out,
        "# HELP rankd_codebook_drift_ratio Quantisation error of items added since the codebook \
         was learned, relative to the items it was learned from (last merge).\n\
         # TYPE rankd_codebook_drift_ratio gauge\n\
         rankd_codebook_drift_ratio {}",
        load(&stats.drift_ratio_milli) as f64 / 1e3
    );
    let _ = writeln!(
        out,
        "# HELP rankd_index_last_merge_seconds Duration of the last merge.\n\
         # TYPE rankd_index_last_merge_seconds gauge\n\
         rankd_index_last_merge_seconds {}",
        load(&stats.last_merge_ns) as f64 / 1e9
    );
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4")],
        out,
    )
        .into_response()
}

/// Serves until `shutdown` resolves, then drains in-flight connections.
///
/// Sets `TCP_NODELAY` on accepted sockets: responses are small and written
/// in one go, and Nagle's algorithm would otherwise hold them back waiting
/// for the client's delayed ACK.
pub async fn serve(
    listener: tokio::net::TcpListener,
    state: Arc<AppState>,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    use axum::serve::ListenerExt;
    let listener = listener.tap_io(|tcp| {
        if let Err(e) = tcp.set_nodelay(true) {
            tracing::warn!(error = %e, "failed to set TCP_NODELAY");
        }
    });
    // The peer address keys the failed-attempt limiter.
    axum::serve(
        listener,
        router(state).into_make_service_with_connect_info::<std::net::SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown)
    .await
}

/// [`serve`] over TLS: every connection's handshake runs on its own task
/// (see [`crate::tls::TlsListener`]), then the same routes are served.
pub async fn serve_tls(
    listener: tokio::net::TcpListener,
    config: Arc<rustls::ServerConfig>,
    state: Arc<AppState>,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    use axum::serve::ListenerExt;
    // `tap_io` makes axum's connect-info extraction (the peer address
    // keys the failed-attempt limiter) apply to this listener type.
    let listener = crate::tls::TlsListener::new(listener, config)?.tap_io(|_| {});
    axum::serve(
        listener,
        router(state).into_make_service_with_connect_info::<std::net::SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown)
    .await
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::EngineConfig;

    #[test]
    fn pool_sheds_when_queue_is_full() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny");
        let engine = Arc::new(Engine::load(&dir, EngineConfig::default()).unwrap());
        let pool = ComputePool::new(engine, 1, 1);

        // Occupy the only compute thread until released.
        let (release_tx, release_rx) = mpsc::channel::<()>();
        assert!(pool.try_submit(Box::new(move |_, _| {
            let _ = release_rx.recv();
        })));
        let deadline = Instant::now() + Duration::from_secs(5);
        while pool.queued() > 0 {
            assert!(Instant::now() < deadline, "worker never picked up the job");
            std::thread::yield_now();
        }

        // One job fits in the queue; the next is rejected.
        let (done_tx, done_rx) = mpsc::channel();
        assert!(pool.try_submit(Box::new(move |_, _| done_tx.send(()).unwrap())));
        assert!(!pool.try_submit(Box::new(|_, _| {})));
        assert_eq!(pool.queued(), 1);

        release_tx.send(()).unwrap();
        done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    }
}
