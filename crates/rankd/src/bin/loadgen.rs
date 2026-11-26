//! Load generator and latency benchmark.
//!
//! * `inproc`: closed loop, N threads calling the engine directly. Measures
//!   the pipeline itself, per stage, with no HTTP or JSON.
//! * `http`: open loop against a running server at a fixed request rate.
//!   Latency is measured from each request's *scheduled* send time, not from
//!   when it was actually sent, so a stalled server cannot hide its stall by
//!   slowing the generator down (coordinated omission). Per-stage latencies
//!   come from the timings the server returns with each response.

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
use rankd::{Engine, EngineConfig, Request, Response, Scratch, StageTimings};
use rankd_hnsw::{HnswParams, Metric};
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
    #[command(flatten)]
    req: RequestArgs,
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
            ..HnswParams::default()
        },
        default_ef_search: args.default_ef_search,
        index_cache: None,
        ..EngineConfig::default()
    };
    let engine = Arc::new(Engine::load(&args.artifacts, config).context("loading engine")?);
    let n_users = u32::try_from(engine.n_users())?;
    println!(
        "in-process, closed loop: {} users, {} items, candidates={}, k={}, ef_search={}, diversity={}",
        n_users,
        engine.n_items(),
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
        let (hists, n, elapsed) = run(args.duration, true)?;
        println!();
        println!(
            "threads={threads}: {n} requests in {:.1} s = {:.0} req/s",
            elapsed.as_secs_f64(),
            n as f64 / elapsed.as_secs_f64()
        );
        print_header();
        for (name, h) in STAGES.iter().zip(&hists.stages) {
            print_row(name, h);
        }
    }
    Ok(())
}

struct HttpResults {
    e2e: Histogram<u64>,
    stages: StageHists,
    ok: u64,
    errors: u64,
    shed: u64,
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
    }));
    let interval = Duration::from_secs_f64(1.0 / args.qps);
    let total = ((args.warmup + args.duration) * args.qps) as u64;
    let warmup_n = (args.warmup * args.qps) as u64;
    let mut rng = Rng(args.req.seed);
    // Requests are paced from a dedicated OS thread: tokio's timer has 1 ms
    // granularity, which at these rates would add up to a millisecond of
    // generator lateness to every measurement. The pacer sleeps until shortly
    // before each send time and spins the rest of the way.
    let handle = tokio::runtime::Handle::current();
    let bodies: Vec<Vec<u8>> = (0..total)
        .map(|_| serde_json::to_vec(&build_request(&args.req, rng.below(n_users))))
        .collect::<Result<_, _>>()?;
    let pacer_results = Arc::clone(&results);
    let pacer = std::thread::spawn(move || {
        let start = Instant::now();
        let mut tasks = Vec::with_capacity(bodies.len());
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
            let client = client.clone();
            let url = url.clone();
            let results = Arc::clone(&pacer_results);
            let record = i as u64 >= warmup_n;
            tasks.push(handle.spawn(async move {
                let req = hyper::Request::post(url)
                    .header("content-type", "application/json")
                    .body(Full::new(Bytes::from(body)))
                    .expect("valid request");
                let outcome = match client.request(req).await {
                    Ok(resp) => {
                        let status = resp.status();
                        match resp.into_body().collect().await {
                            Ok(b) => Ok((status, b.to_bytes())),
                            Err(e) => Err(e.to_string()),
                        }
                    }
                    Err(e) => Err(e.to_string()),
                };
                let latency = intended.elapsed();
                if !record {
                    return;
                }
                let mut r = results.lock().expect("results lock");
                match outcome {
                    Ok((status, body)) if status.is_success() => {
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
                    Ok((status, _)) if status.as_u16() == 503 => r.shed += 1,
                    _ => r.errors += 1,
                }
            }));
        }
        (tasks, start.elapsed())
    });
    let (tasks, send_done) = tokio::task::spawn_blocking(move || pacer.join())
        .await?
        .map_err(|_| anyhow::anyhow!("pacer thread panicked"))?;

    for t in tasks {
        t.await?;
    }
    let measured = args.duration;
    let r = results.lock().expect("results lock");
    let behind = send_done.as_secs_f64() - (args.warmup + args.duration);
    println!(
        "completed {} ok, {} errors, {} shed (503); achieved {:.0} ok/s; generator finished sending {:.3} s late",
        r.ok,
        r.errors,
        r.shed,
        r.ok as f64 / measured,
        behind.max(0.0)
    );
    if r.ok == 0 {
        bail!("no successful requests");
    }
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
