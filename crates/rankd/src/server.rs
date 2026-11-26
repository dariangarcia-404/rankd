//! HTTP front end: `POST|GET /recommend`, `GET /health`, `GET /metrics`.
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

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::JoinHandle;
use std::time::Instant;

use axum::Router;
use axum::body::Bytes;
use axum::extract::{Query, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use crossbeam_channel::{Sender, TrySendError};
use serde::Deserialize;
use serde_json::json;
use tokio::sync::oneshot;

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
}

impl AppState {
    #[must_use]
    pub fn new(engine: Arc<Engine>, executor: Executor) -> Self {
        Self {
            engine,
            metrics: Metrics::default(),
            executor,
            in_flight: AtomicUsize::new(0),
        }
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
    Router::new()
        .route("/recommend", get(recommend_get).post(recommend_post))
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .with_state(state)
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
        req
    });
    handle(&state, parsed).await
}

async fn health(State(state): State<Arc<AppState>>) -> Response {
    let e = &state.engine;
    let body = json!({
        "status": "ok",
        "users": e.n_users(),
        "items": e.n_items(),
        "index": {
            "m": e.index().m(),
            "ef_construction": e.index().ef_construction(),
            "default_ef_search": e.config().default_ef_search,
        },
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
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4")],
        state.metrics.render(state.in_flight()),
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
    axum::serve(listener, router(state))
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
