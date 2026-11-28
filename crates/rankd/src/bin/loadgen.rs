//! Load generator and latency benchmark.
//!
//! * `inproc`: closed loop, N threads calling the engine directly. Measures
//!   the pipeline itself, per stage, with no HTTP or JSON.
//! * `http`: open loop against a running server at a fixed request rate.
//!   Latency is measured from each request's *scheduled* send time, not from
//!   when it was actually sent, so a stalled server cannot hide its stall by
//!   slowing the generator down (coordinated omission). Per-stage latencies
//!   come from the timings the server returns with each response.
//!
//!   Requests go over a fixed set of keep-alive connections (`--connections`,
//!   assigned round-robin, as wrk2 does), and each has a timeout. An earlier
//!   version opened a new connection whenever every open one was busy; once
//!   the server fell behind, that turned into thousands of connection
//!   attempts queued behind the server's listen backlog (128 on macOS) with
//!   SYN retransmits backing off for seconds, ephemeral ports running out,
//!   and, with no timeout, a generator waiting forever on requests that never
//!   got a connection. Overload now shows up as queueing delay in the
//!   measured latency, and as timeouts, instead.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use hdrhistogram::Histogram;
use http_body_util::{BodyExt, Full};
use hyper::body::Bytes;
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::TokioExecutor;
use rankd::{Engine, EngineConfig, Request, Response, Scratch, StageTimings, VectorStorage};
use rankd_hnsw::{HnswParams, Metric, Quantization};
use std::sync::Mutex;

#[derive(Parser)]
#[command(about = "Throughput and latency benchmark for rankd")]
struct Cli {
    #[command(subcommand)]
    mode: Mode,
}

#[derive(Subcommand)]
enum Mode {
    /// Drive the engine in-process from N threads (closed loop).
    Inproc(InprocArgs),
    /// Drive a running server over HTTP at a fixed rate (open loop).
    Http(HttpArgs),
}

#[derive(Args, Clone)]
struct RequestArgs {
    #[arg(long, default_value_t = 10)]
    k: usize,
    #[arg(long, default_value_t = 200)]
    candidates: usize,
    /// HNSW beam width (default: the engine's).
    #[arg(long)]
    ef_search: Option<usize>,
    #[arg(long, default_value_t = 0.2)]
    diversity: f32,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// `key=value` fields added to every `TRIAL` line (for
    /// `scripts/trials.py`), e.g. `--tag vectors=on-disk`.
    #[arg(long)]
    tag: Vec<String>,
}

/// One machine-readable result line, `TRIAL key=value ...`, with the
/// request's tags.
fn trial(tags: &[String], fields: &[(&str, String)]) {
    let mut parts: Vec<String> = fields.iter().map(|(k, v)| format!("{k}={v}")).collect();
    parts.extend(tags.iter().cloned());
    println!("TRIAL {}", parts.join(" "));
}

#[derive(Args)]
struct InprocArgs {
    #[arg(long, default_value = "artifacts")]
    artifacts: PathBuf,
    /// Comma-separated thread counts to run, one after another.
    #[arg(long, value_delimiter = ',', default_value = "1")]
    threads: Vec<usize>,
    #[arg(long, default_value_t = 10.0)]
    duration: f64,
    #[arg(long, default_value_t = 2.0)]
    warmup: f64,
    #[arg(long, default_value_t = 16)]
    m: usize,
    #[arg(long, default_value_t = 200)]
    ef_construction: usize,
    #[arg(long, default_value_t = 128)]
    default_ef_search: usize,
    /// Graph-walk vectors: none (f32), sq8, pq<bytes> such as pq16, or
    /// opq<bytes>.
    #[arg(long, default_value = "none")]
    quantization: String,
    /// Keep the graph's f32 vectors in a temporary file in this directory
    /// (`--vectors on-disk` of `rankd serve`; needs a quantisation).
    #[arg(long)]
    vector_dir: Option<PathBuf>,
    /// Varies the graph build (level assignment, PQ initialisation); 0 is
    /// the library default, as for `rankd serve --build-seed`.
    #[arg(long, default_value_t = 0)]
    build_seed: u64,
    /// Before the load, measure retrieval recall@candidates (beam as in
    /// serving) for this many users against exact search.
    #[arg(long, default_value_t = 0)]
    recall_users: usize,
    #[command(flatten)]
    req: RequestArgs,
}

fn parse_quantization(s: &str) -> Result<Quantization> {
    Ok(match s {
        "none" | "f32" => Quantization::None,
        "sq8" => Quantization::Sq8,
        _ if s.starts_with("opq") => Quantization::Opq {
            subspaces: s
                .strip_prefix("opq")
                .and_then(|n| n.parse().ok())
                .with_context(|| format!("unknown quantization {s:?}"))?,
        },
        _ => Quantization::Pq {
            subspaces: s
                .strip_prefix("pq")
                .and_then(|n| n.parse().ok())
                .with_context(|| format!("unknown quantization {s:?}"))?,
        },
    })
}

#[derive(Args)]
struct HttpArgs {
    #[arg(long, default_value = "http://127.0.0.1:8080")]
    url: String,
    /// Target request rate.
    #[arg(long, default_value_t = 1000.0)]
    qps: f64,
    #[arg(long, default_value_t = 20.0)]
    duration: f64,
    #[arg(long, default_value_t = 3.0)]
    warmup: f64,
    /// Client runtime threads.
    #[arg(long, default_value_t = 4)]
    client_threads: usize,
    /// Keep-alive connections; requests are spread over them round-robin
    /// and queue on the client when a connection is busy.
    #[arg(long, default_value_t = 64)]
    connections: usize,
    /// Per-request timeout, measured from the scheduled send time.
    #[arg(long, default_value_t = 5.0)]
    timeout: f64,
    /// Number of distinct users to draw from (ids 0..users).
    #[arg(long)]
    users: Option<u32>,
    #[command(flatten)]
    req: RequestArgs,
}

/// xorshift64*: cheap, seeded user-id stream.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: u32) -> u32 {
        (self.next() % u64::from(n)) as u32
    }
}

const STAGES: [&str; 6] = [
    "user_tower",
    "retrieve",
    "features",
    "rank",
    "rerank",
    "total",
];

fn hist() -> Histogram<u64> {
    Histogram::new_with_bounds(1, 120_000_000_000, 3).expect("valid histogram bounds")
}

#[derive(Clone)]
struct StageHists {
    stages: Vec<Histogram<u64>>,
}

impl StageHists {
    fn new() -> Self {
        Self {
            stages: STAGES.iter().map(|_| hist()).collect(),
        }
    }
    fn record(&mut self, t: &StageTimings) {
        for (h, (_, ns)) in self.stages.iter_mut().zip(t.stages()) {
            h.saturating_record(ns.max(1));
        }
    }
    fn merge(&mut self, other: &Self) {
        for (a, b) in self.stages.iter_mut().zip(&other.stages) {
            a.add(b).expect("same bounds");
        }
    }
}

fn us(ns: u64) -> f64 {
    ns as f64 / 1e3
}

fn print_header() {
    println!(
        "| {:<14} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} |",
        "stage", "p50 (µs)", "p95 (µs)", "p99 (µs)", "p99.9 (µs)", "mean (µs)"
    );
    println!(
        "|{:-<16}|{:->11}|{:->11}|{:->11}|{:->12}|{:->11}|",
        "", ":", ":", ":", ":", ":"
    );
}

fn print_row(name: &str, h: &Histogram<u64>) {
    println!(
        "| {:<14} | {:>9.1} | {:>9.1} | {:>9.1} | {:>10.1} | {:>9.1} |",
        name,
        us(h.value_at_quantile(0.50)),
        us(h.value_at_quantile(0.95)),
        us(h.value_at_quantile(0.99)),
        us(h.value_at_quantile(0.999)),
        h.mean() / 1e3
    );
}

fn build_request(args: &RequestArgs, user: u32) -> Request {
    let mut r = Request::for_user(user);
    r.k = args.k;
    r.candidates = args.candidates;
    r.ef_search = args.ef_search;
    r.diversity = args.diversity;
    r
}

fn inproc(args: &InprocArgs) -> Result<()> {
    let config = EngineConfig {
        hnsw: HnswParams {
            m: args.m,
            ef_construction: args.ef_construction,
            metric: Metric::InnerProduct,
            quantization: parse_quantization(&args.quantization)?,
            seed: rankd::build_seed(args.build_seed),
            ..HnswParams::default()
        },
        default_ef_search: args.default_ef_search,
        index_cache: None,
        vectors: match &args.vector_dir {
            Some(dir) => VectorStorage::OnDisk { dir: dir.clone() },
            None => VectorStorage::Memory,
        },
        ..EngineConfig::default()
    };
    let engine = Arc::new(Engine::load(&args.artifacts, config).context("loading engine")?);
    let n_users = u32::try_from(engine.n_users())?;
    let vectors = if args.vector_dir.is_some() {
        "on-disk"
    } else {
        "memory"
    };
    let tags = &args.req.tag;
    if args.recall_users > 0 {
        let r = retrieval_recall(&engine, args)?;
        println!(
            "retrieval recall@{} over {} users (ef {}): {r:.4}",
            args.req.candidates,
            args.recall_users,
            args.req.ef_search.unwrap_or(args.default_ef_search)
        );
        trial(
            tags,
            &[
                ("section", "inproc-recall".into()),
                ("quantization", args.quantization.clone()),
                ("vectors", vectors.into()),
                ("k", args.req.candidates.to_string()),
                ("recall", format!("{r:.5}")),
            ],
        );
    }
    let reads = || {
        engine
            .items()
            .index()
            .base()
            .vector_file()
            .map_or(0, |f| f.reads.load(Ordering::Relaxed))
    };
    println!(
        "in-process, closed loop: {} users, {} items, quantization={}, candidates={}, k={}, ef_search={}, diversity={}",
        n_users,
        engine.n_items(),
        args.quantization,
        args.req.candidates,
        args.req.k,
        args.req.ef_search.unwrap_or(args.default_ef_search),
        args.req.diversity
    );
    for &threads in &args.threads {
        let run = |secs: f64, record: bool| -> Result<(StageHists, u64, Duration)> {
            let stop = Arc::new(AtomicBool::new(false));
            let start = Instant::now();
            let handles: Vec<_> = (0..threads)
                .map(|t| {
                    let engine = Arc::clone(&engine);
                    let stop = Arc::clone(&stop);
                    let req_args = args.req.clone();
                    std::thread::spawn(move || -> Result<(StageHists, u64)> {
                        let mut rng = Rng(req_args.seed ^ (t as u64 + 1).wrapping_mul(0x9E37_79B9));
                        let mut scratch = Scratch::default();
                        let mut hists = StageHists::new();
                        let mut n = 0u64;
                        while !stop.load(Ordering::Relaxed) {
                            let req = build_request(&req_args, rng.below(n_users));
                            let resp = engine.recommend(&req, &mut scratch)?;
                            if record {
                                hists.record(&resp.timings);
                            }
                            n += 1;
                        }
                        Ok((hists, n))
                    })
                })
                .collect();
            std::thread::sleep(Duration::from_secs_f64(secs));
            stop.store(true, Ordering::Relaxed);
            let mut merged = StageHists::new();
            let mut total = 0;
            for h in handles {
                let (hists, n) = h.join().map_err(|_| anyhow::anyhow!("worker panicked"))??;
                merged.merge(&hists);
                total += n;
            }
            Ok((merged, total, start.elapsed()))
        };
        run(args.warmup, false)?;
        let reads_before = reads();
        let (hists, n, elapsed) = run(args.duration, true)?;
        let per_request = (reads() - reads_before) as f64 / n.max(1) as f64;
        println!();
        println!(
            "threads={threads}: {n} requests in {:.1} s = {:.0} req/s; {per_request:.1} vector-file reads per request",
            elapsed.as_secs_f64(),
            n as f64 / elapsed.as_secs_f64()
        );
        print_header();
        for (name, h) in STAGES.iter().zip(&hists.stages) {
            print_row(name, h);
            trial(
                tags,
                &[
                    ("section", "inproc".into()),
                    ("quantization", args.quantization.clone()),
                    ("vectors", vectors.into()),
                    ("threads", threads.to_string()),
                    ("stage", (*name).into()),
                    ("p50_us", format!("{:.2}", us(h.value_at_quantile(0.5)))),
                    ("p99_us", format!("{:.2}", us(h.value_at_quantile(0.99)))),
                    ("p999_us", format!("{:.2}", us(h.value_at_quantile(0.999)))),
                    ("mean_us", format!("{:.2}", h.mean() / 1e3)),
                    ("rps", format!("{:.0}", n as f64 / elapsed.as_secs_f64())),
                    ("reads_per_req", format!("{per_request:.1}")),
                ],
            );
        }
    }
    Ok(())
}

/// Recall@candidates of the serving retrieval (the catalog's index, beam
/// as the pipeline uses it) for evenly spread users, against exact search
/// over the same vectors (ann-benchmarks definition).
fn retrieval_recall(engine: &Engine, args: &InprocArgs) -> Result<f64> {
    let catalog = engine.items();
    let index = catalog.index();
    let all = index.base().with_vectors_loaded()?;
    let k = args.req.candidates;
    let ef = args.req.ef_search.unwrap_or(args.default_ef_search);
    let n_users = engine.n_users();
    let users = args.recall_users.min(n_users).max(1);
    let mut scratch = rankd_hnsw::SearchScratch::default();
    let mut hits = Vec::new();
    let mut total = 0.0;
    for i in 0..users {
        let q = engine.user_embedding((i * n_users / users) as u32)?;
        let exact = all.exact_search(&q, k);
        index.search_with(&q, k, ef, &|_| true, &mut scratch, &mut hits);
        total += rankd_hnsw::recall_at_k(&hits, &exact);
    }
    Ok(total / users as f64)
}

struct HttpResults {
    e2e: Histogram<u64>,
    stages: StageHists,
    ok: u64,
    errors: u64,
    shed: u64,
    timeouts: u64,
    reconnects: u64,
}

/// One scheduled request.
struct Job {
    body: Vec<u8>,
    intended: Instant,
    record: bool,
}

type Sender = hyper::client::conn::http1::SendRequest<Full<Bytes>>;

async fn connect(addr: &str) -> Result<Sender> {
    let stream = tokio::net::TcpStream::connect(addr).await?;
    stream.set_nodelay(true)?;
    let (sender, conn) =
        hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(stream)).await?;
    tokio::spawn(async move {
        let _ = conn.await;
    });
    Ok(sender)
}

/// Sends `job` on `sender`, returning the status and body.
async fn send(sender: &mut Sender, uri: &hyper::Uri, host: &str, job: Job) -> Result<(u16, Bytes)> {
    sender.ready().await?;
    let req = hyper::Request::post(uri.path())
        .header(hyper::header::HOST, host)
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(job.body)))?;
    let resp = sender.send_request(req).await?;
    let status = resp.status().as_u16();
    Ok((status, resp.into_body().collect().await?.to_bytes()))
}

/// Serves one connection's share of the schedule, in order.
async fn connection_worker(
    addr: String,
    uri: hyper::Uri,
    timeout: Duration,
    mut jobs: tokio::sync::mpsc::UnboundedReceiver<Job>,
    results: Arc<Mutex<HttpResults>>,
) {
    let mut sender: Option<Sender> = None;
    while let Some(job) = jobs.recv().await {
        let (intended, record) = (job.intended, job.record);
        let deadline = tokio::time::Instant::from_std(intended + timeout);
        let attempt = async {
            if sender.as_ref().is_none_or(Sender::is_closed) {
                sender = Some(connect(&addr).await?);
                results.lock().expect("results lock").reconnects += 1;
            }
            let s = sender.as_mut().expect("connected");
            send(s, &uri, &addr, job).await
        };
        let outcome = tokio::time::timeout_at(deadline, attempt).await;
        let latency = intended.elapsed();
        if matches!(outcome, Err(_) | Ok(Err(_))) {
            // The connection may be mid-request; start a fresh one.
            sender = None;
        }
        if !record {
            continue;
        }
        let mut r = results.lock().expect("results lock");
        match outcome {
            Err(_) => r.timeouts += 1,
            Ok(Ok((status, body))) if (200..300).contains(&status) => {
                match serde_json::from_slice::<Response>(&body) {
                    Ok(parsed) => {
                        r.ok += 1;
                        r.e2e.saturating_record(
                            u64::try_from(latency.as_nanos()).unwrap_or(u64::MAX),
                        );
                        r.stages.record(&parsed.timings);
                    }
                    Err(_) => r.errors += 1,
                }
            }
            Ok(Ok((503, _))) => r.shed += 1,
            Ok(_) => r.errors += 1,
        }
    }
}

async fn http(args: &HttpArgs) -> Result<()> {
    let mut connector = HttpConnector::new();
    connector.set_nodelay(true);
    let client: Client<_, Full<Bytes>> = Client::builder(TokioExecutor::new())
        .pool_idle_timeout(Duration::from_secs(30))
        .build(connector);
    let url: hyper::Uri = format!("{}/recommend", args.url.trim_end_matches('/')).parse()?;
    let health: hyper::Uri = format!("{}/health", args.url.trim_end_matches('/')).parse()?;

    let resp = client
        .get(health)
        .await
        .context("server not reachable; start it with `rankd serve`")?;
    let body = resp.into_body().collect().await?.to_bytes();
    let info: serde_json::Value = serde_json::from_slice(&body)?;
    let n_users = args
        .users
        .unwrap_or_else(|| info["users"].as_u64().unwrap_or(1) as u32)
        .max(1);
    println!(
        "HTTP open loop: target {} req/s for {} s (after {} s warmup), {} users, executor={}",
        args.qps, args.duration, args.warmup, n_users, info["executor"]
    );

    let results = Arc::new(Mutex::new(HttpResults {
        e2e: hist(),
        stages: StageHists::new(),
        ok: 0,
        errors: 0,
        shed: 0,
        timeouts: 0,
        reconnects: 0,
    }));
    let interval = Duration::from_secs_f64(1.0 / args.qps);
    let total = ((args.warmup + args.duration) * args.qps) as u64;
    let warmup_n = (args.warmup * args.qps) as u64;
    let mut rng = Rng(args.req.seed);
    // Requests are paced from a dedicated OS thread: tokio's timer has 1 ms
    // granularity, which at these rates would add up to a millisecond of
    // generator lateness to every measurement. The pacer sleeps until shortly
    // before each send time and spins the rest of the way.
    let bodies: Vec<Vec<u8>> = (0..total)
        .map(|_| serde_json::to_vec(&build_request(&args.req, rng.below(n_users))))
        .collect::<Result<_, _>>()?;
    let authority = url
        .authority()
        .context("URL needs host:port")?
        .as_str()
        .to_owned();
    let timeout = Duration::from_secs_f64(args.timeout);
    let mut txs = Vec::with_capacity(args.connections.max(1));
    let mut workers = Vec::with_capacity(args.connections.max(1));
    for _ in 0..args.connections.max(1) {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        txs.push(tx);
        workers.push(tokio::spawn(connection_worker(
            authority.clone(),
            url.clone(),
            timeout,
            rx,
            Arc::clone(&results),
        )));
    }
    let pacer = std::thread::spawn(move || {
        let start = Instant::now();
        for (i, body) in bodies.into_iter().enumerate() {
            let intended = start + interval.mul_f64(i as f64);
            loop {
                let now = Instant::now();
                if now >= intended {
                    break;
                }
                let left = intended - now;
                if left > Duration::from_micros(200) {
                    std::thread::sleep(left - Duration::from_micros(150));
                } else {
                    std::hint::spin_loop();
                }
            }
            let job = Job {
                body,
                intended,
                record: i as u64 >= warmup_n,
            };
            // A closed channel means its worker panicked; that shows up below.
            let _ = txs[i % txs.len()].send(job);
        }
        start.elapsed()
    });
    let send_done = tokio::task::spawn_blocking(move || pacer.join())
        .await?
        .map_err(|_| anyhow::anyhow!("pacer thread panicked"))?;
    // Every queued request ends within `timeout` of its scheduled time.
    for w in workers {
        w.await?;
    }
    let measured = args.duration;
    let r = results.lock().expect("results lock");
    let behind = send_done.as_secs_f64() - (args.warmup + args.duration);
    println!(
        "completed {} ok, {} errors, {} shed (503), {} timed out ({} s); achieved {:.0} ok/s; \
         generator finished sending {:.3} s late; {} connections ({} opened)",
        r.ok,
        r.errors,
        r.shed,
        r.timeouts,
        args.timeout,
        r.ok as f64 / measured,
        behind.max(0.0),
        args.connections,
        r.reconnects
    );
    if r.ok == 0 {
        bail!("no successful requests");
    }
    let q = |h: &Histogram<u64>, p: f64| format!("{:.1}", us(h.value_at_quantile(p)));
    let server_total = &r.stages.stages[STAGES.len() - 1];
    trial(
        &args.req.tag,
        &[
            ("section", "http".into()),
            ("qps", format!("{}", args.qps)),
            (
                "executor",
                info["executor"].as_str().unwrap_or("?").to_owned(),
            ),
            ("p50_us", q(&r.e2e, 0.5)),
            ("p99_us", q(&r.e2e, 0.99)),
            ("p999_us", q(&r.e2e, 0.999)),
            ("server_p99_us", q(server_total, 0.99)),
            ("ok_s", format!("{:.0}", r.ok as f64 / measured)),
            ("timeouts", r.timeouts.to_string()),
            ("late_s", format!("{:.3}", behind.max(0.0))),
        ],
    );
    print_header();
    print_row("end-to-end", &r.e2e);
    for (name, h) in STAGES.iter().zip(&r.stages.stages) {
        print_row(&format!("server {name}"), h);
    }
    Ok(())
}

fn main() -> Result<()> {
    match Cli::parse().mode {
        Mode::Inproc(args) => inproc(&args),
        Mode::Http(args) => tokio::runtime::Builder::new_multi_thread()
            .worker_threads(args.client_threads)
            .enable_all()
            .build()?
            .block_on(http(&args)),
    }
}
