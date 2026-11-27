//! `rankd`: serve recommendations, check model parity, inspect results.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use rankd::auth::{Auth, Token};
use rankd::catalog::MergeConfig;
use rankd::server::{AppState, ComputePool, Executor};
use rankd::wal::FsyncPolicy;
use rankd::{Engine, EngineConfig, Request, Scratch, WalConfig};
use rankd_hnsw::{HnswParams, Metric, Quantization, dot};

#[derive(Parser)]
#[command(version, about = "Two-stage recommender serving engine")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run the HTTP server.
    Serve(ServeArgs),
    /// Compare the Rust forward passes with the PyTorch parity fixture.
    Parity {
        #[arg(long, default_value = "artifacts")]
        artifacts: PathBuf,
        /// Fail if any ranker logit differs from PyTorch by more than this.
        #[arg(long, default_value_t = 1e-4)]
        tolerance: f64,
    },
    /// Print recommendations for one user.
    Recommend {
        #[command(flatten)]
        engine: EngineArgs,
        #[arg(long)]
        user: u32,
        #[arg(long, default_value_t = 10)]
        k: usize,
        #[arg(long, default_value_t = 0.2)]
        diversity: f32,
    },
    /// Measure how the diversity setting trades relevance for dissimilarity.
    Diversity {
        #[command(flatten)]
        engine: EngineArgs,
        #[arg(long, default_value_t = 2000)]
        users: u32,
        #[arg(long, default_value_t = 10)]
        k: usize,
    },
}

#[derive(Args, Clone)]
struct EngineArgs {
    /// Directory written by `python -m rankd_train.train`.
    #[arg(long, default_value = "artifacts")]
    artifacts: PathBuf,
    /// HNSW out-degree (base layer uses 2m).
    #[arg(long, default_value_t = 16)]
    m: usize,
    #[arg(long, default_value_t = 200)]
    ef_construction: usize,
    /// Default HNSW beam width for requests that do not set one.
    #[arg(long, default_value_t = 128)]
    ef_search: usize,
    /// Vectors the graph walk searches: f32, int8 scalar codes, or product
    /// codes. The final beam is always re-scored with the f32 vectors.
    #[arg(long, value_enum, default_value = "none")]
    quantization: QuantKind,
    /// PQ code bytes per item (must divide the embedding dimension).
    #[arg(long, default_value_t = 16)]
    pq_subspaces: usize,
    /// Catalog snapshot file: loaded at start if present (instead of
    /// building the index), written atomically by `serve` (see
    /// `--snapshot-interval-s`) and by `POST /snapshot`.
    #[arg(long)]
    snapshot: Option<PathBuf>,
    /// Load the index from this file if present, otherwise build and save it.
    #[arg(long)]
    index_cache: Option<PathBuf>,
    /// Threads for index construction (0 = all cores).
    #[arg(long, default_value_t = 0)]
    build_threads: usize,
    /// Merge inserted items into the graph once this many are pending.
    #[arg(long, default_value_t = MergeConfig::default().threshold)]
    merge_threshold: usize,
    /// Refuse inserts (503) while this many items are pending a merge.
    #[arg(long, default_value_t = MergeConfig::default().max_delta)]
    max_unmerged: usize,
    /// Threads a background merge uses.
    #[arg(long, default_value_t = MergeConfig::default().threads)]
    merge_threads: usize,
    /// With --quantization: retrain the SQ8 ranges or PQ codebooks at a
    /// merge once items inserted since they were learned quantise this many
    /// times worse than the items they were learned from (0: never).
    #[arg(long, default_value_t = MergeConfig::default().retrain_ratio)]
    retrain_ratio: f32,
    /// ... and at least this many items were inserted since.
    #[arg(long, default_value_t = MergeConfig::default().retrain_min_items)]
    retrain_min_items: usize,
}

#[derive(Args, Clone)]
struct WalArgs {
    /// Write-ahead log of inserts and deletes (`serve` with `--snapshot`
    /// only). Default: the snapshot path with `.wal` appended.
    #[arg(long)]
    wal: Option<PathBuf>,
    /// Run without a write-ahead log: changes since the last snapshot are
    /// lost if the process dies.
    #[arg(long, conflicts_with = "wal")]
    no_wal: bool,
    /// When log records reach stable storage: before each write is
    /// acknowledged, every `--wal-fsync-interval-ms`, or when the OS decides.
    #[arg(long, value_enum, default_value = "always")]
    wal_fsync: FsyncKind,
    #[arg(long, default_value_t = 10)]
    wal_fsync_interval_ms: u64,
}

#[derive(Clone, Copy, ValueEnum)]
enum FsyncKind {
    Always,
    Interval,
    None,
}

impl WalArgs {
    fn config(&self, snapshot: Option<&Path>) -> Result<Option<WalConfig>> {
        if self.no_wal {
            return Ok(None);
        }
        let Some(snapshot) = snapshot else {
            anyhow::ensure!(
                self.wal.is_none(),
                "--wal needs --snapshot (the log is cut back after each snapshot)"
            );
            return Ok(None);
        };
        let path = self.wal.clone().unwrap_or_else(|| {
            let mut p = snapshot.as_os_str().to_owned();
            p.push(".wal");
            PathBuf::from(p)
        });
        let fsync = match self.wal_fsync {
            FsyncKind::Always => FsyncPolicy::Always,
            FsyncKind::Interval => FsyncPolicy::Interval(std::time::Duration::from_millis(
                self.wal_fsync_interval_ms.max(1),
            )),
            FsyncKind::None => FsyncPolicy::Never,
        };
        Ok(Some(WalConfig { path, fsync }))
    }
}

impl EngineArgs {
    fn load(&self) -> Result<Engine> {
        self.load_with_wal(None)
    }

    fn load_with_wal(&self, wal: Option<WalConfig>) -> Result<Engine> {
        let config = EngineConfig {
            hnsw: HnswParams {
                m: self.m,
                ef_construction: self.ef_construction,
                metric: Metric::InnerProduct,
                threads: self.build_threads,
                quantization: match self.quantization {
                    QuantKind::None => Quantization::None,
                    QuantKind::Sq8 => Quantization::Sq8,
                    QuantKind::Pq => Quantization::Pq {
                        subspaces: self.pq_subspaces,
                    },
                },
                ..HnswParams::default()
            },
            default_ef_search: self.ef_search,
            index_cache: self.index_cache.clone(),
            snapshot: self.snapshot.clone(),
            merge: MergeConfig {
                threshold: self.merge_threshold,
                max_delta: self.max_unmerged,
                threads: self.merge_threads,
                retrain_ratio: self.retrain_ratio,
                retrain_min_items: self.retrain_min_items,
            },
            wal,
        };
        let start = Instant::now();
        let engine = Engine::load(&self.artifacts, config)
            .with_context(|| format!("loading artifacts from {}", self.artifacts.display()))?;
        let stats = engine.items().index().base().stats();
        tracing::info!(
            users = engine.n_users(),
            items = engine.n_items(),
            index_build_s = engine.index_build_time().map(|d| d.as_secs_f64()),
            load_s = start.elapsed().as_secs_f64(),
            index_levels = stats.max_level + 1,
            index_mb = (stats.vector_bytes + stats.graph_bytes + stats.code_bytes) as f64 / 1e6,
            quantization = ?engine.items().index().base().quantization(),
            ranker_mb = engine.ranker().parameter_bytes() as f64 / 1e6,
            "engine ready"
        );
        if let Some(r) = engine.wal_replay() {
            tracing::info!(
                records = r.records,
                applied = r.applied,
                torn_bytes = r.torn_bytes,
                merges = r.merges,
                migrated_from_version = r.migrated_from,
                "write-ahead log replayed"
            );
        }
        Ok(engine)
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum QuantKind {
    None,
    Sq8,
    Pq,
}

#[derive(Clone, Copy, ValueEnum)]
enum ExecutorKind {
    Inline,
    Pool,
}

#[derive(Args)]
struct ServeArgs {
    #[command(flatten)]
    engine: EngineArgs,
    #[arg(long, default_value = "127.0.0.1:8080")]
    addr: SocketAddr,
    /// Where the pipeline runs: on the tokio workers, or on a compute pool.
    #[arg(long, value_enum, default_value = "inline")]
    executor: ExecutorKind,
    /// Tokio worker threads (0 = one per core).
    #[arg(long, default_value_t = 0)]
    io_threads: usize,
    /// Compute threads for `--executor pool` (0 = one per core).
    #[arg(long, default_value_t = 0)]
    compute_threads: usize,
    /// Requests that may wait for a compute thread before new ones get 503.
    #[arg(long, default_value_t = 256)]
    queue: usize,
    /// With `--snapshot`: save the catalog this often if it changed (0: only
    /// at start-up, shutdown and on `POST /snapshot`).
    #[arg(long, default_value_t = 60)]
    snapshot_interval_s: u64,
    #[command(flatten)]
    wal: WalArgs,
    /// File holding the bearer token for the write routes (or set
    /// `RANKD_AUTH_TOKEN_FILE`, or the token itself in `RANKD_AUTH_TOKEN`).
    /// Without a token the write routes answer 403.
    #[arg(long)]
    auth_token_file: Option<PathBuf>,
    /// Require the token on the read routes too.
    #[arg(long)]
    auth_reads: bool,
    /// Serve the write routes without authentication (for local testing).
    #[arg(long, conflicts_with_all = ["auth_token_file", "auth_reads"])]
    insecure_open_writes: bool,
}

/// The route policy from the flags and environment. The token never comes
/// from a command-line value, which other local users can read with `ps`.
fn auth_from(args: &ServeArgs) -> Result<Auth> {
    let env_token = std::env::var("RANKD_AUTH_TOKEN").ok();
    let file = args
        .auth_token_file
        .clone()
        .or_else(|| std::env::var_os("RANKD_AUTH_TOKEN_FILE").map(PathBuf::from));
    let token = match (env_token, file) {
        (Some(_), Some(_)) => {
            anyhow::bail!("set the auth token through RANKD_AUTH_TOKEN or a token file, not both")
        }
        (Some(t), None) => Some(Token::new(&t).context("RANKD_AUTH_TOKEN")?),
        (None, Some(path)) => Some(Token::from_file(&path)?),
        (None, None) => None,
    };
    Ok(match token {
        _ if args.insecure_open_writes => {
            anyhow::ensure!(
                token.is_none(),
                "--insecure-open-writes conflicts with a configured auth token"
            );
            tracing::warn!("write routes are open to anyone who can reach the port");
            Auth::Open
        }
        Some(token) => Auth::Token {
            token,
            reads: args.auth_reads,
        },
        None => {
            anyhow::ensure!(!args.auth_reads, "--auth-reads needs a token");
            tracing::warn!(
                "no auth token configured: POST /items, DELETE /items and POST /snapshot answer 403"
            );
            Auth::ReadOnly
        }
    })
}

fn save_snapshot(engine: &Engine, only_if_changed: bool, reason: &str) {
    let start = Instant::now();
    match engine.save_snapshot(only_if_changed) {
        Ok(Some(s)) => tracing::info!(
            reason,
            bytes = s.bytes,
            items = s.items,
            unmerged = s.unmerged,
            seconds = start.elapsed().as_secs_f64(),
            "snapshot saved"
        ),
        Ok(None) => {}
        Err(e) => tracing::error!(reason, error = %e, "snapshot failed"),
    }
}

fn cores() -> usize {
    std::thread::available_parallelism().map_or(1, usize::from)
}

fn serve(args: &ServeArgs) -> Result<()> {
    let auth = auth_from(args)?;
    let wal = args.wal.config(args.engine.snapshot.as_deref())?;
    let engine = Arc::new(args.engine.load_with_wal(wal)?);
    let snapshots = args.engine.snapshot.is_some();
    // Periodic snapshots on a plain thread, stopped through the channel.
    let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
    let snapshotter = snapshots.then(|| {
        save_snapshot(&engine, true, "start-up");
        let engine = Arc::clone(&engine);
        let interval = std::time::Duration::from_secs(args.snapshot_interval_s);
        std::thread::spawn(move || {
            if interval.is_zero() {
                let _ = stop_rx.recv();
                return;
            }
            while let Err(std::sync::mpsc::RecvTimeoutError::Timeout) =
                stop_rx.recv_timeout(interval)
            {
                save_snapshot(&engine, true, "periodic");
            }
        })
    });
    let executor = match args.executor {
        ExecutorKind::Inline => Executor::Inline,
        ExecutorKind::Pool => {
            let threads = if args.compute_threads == 0 {
                cores()
            } else {
                args.compute_threads
            };
            Executor::Pool(ComputePool::new(Arc::clone(&engine), threads, args.queue))
        }
    };
    let state = Arc::new(AppState::new(Arc::clone(&engine), executor).with_auth(auth));
    let io_threads = if args.io_threads == 0 {
        cores()
    } else {
        args.io_threads
    };
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(io_threads)
        .enable_all()
        .build()?;
    rt.block_on(async {
        let listener = tokio::net::TcpListener::bind(args.addr).await?;
        tracing::info!(addr = %listener.local_addr()?, io_threads, "listening");
        // SIGINT or SIGTERM: stop accepting, drain, then (after the
        // runtime stops) write the final snapshot.
        let shutdown = async {
            #[cfg(unix)]
            {
                use tokio::signal::unix::{SignalKind, signal};
                match signal(SignalKind::terminate()) {
                    Ok(mut term) => {
                        tokio::select! {
                            _ = tokio::signal::ctrl_c() => {}
                            _ = term.recv() => {}
                        }
                    }
                    Err(_) => {
                        let _ = tokio::signal::ctrl_c().await;
                    }
                }
            }
            #[cfg(not(unix))]
            let _ = tokio::signal::ctrl_c().await;
            tracing::info!("shutting down");
        };
        rankd::server::serve(listener, state, shutdown).await?;
        Ok::<_, anyhow::Error>(())
    })?;
    drop(stop_tx);
    if let Some(t) = snapshotter {
        let _ = t.join();
        save_snapshot(&engine, true, "shutdown");
    }
    Ok(())
}

fn parity(artifacts: &Path, tolerance: f64) -> Result<()> {
    let r = rankd::parity::check(artifacts)?;
    println!("rows compared: {}", r.ranker.n);
    println!(
        "{:<22} {:>12} {:>12} {:>12}",
        "output", "max |err|", "mean |err|", "max rel"
    );
    for (name, s) in [
        ("ranker logit", r.ranker),
        ("ranker probability", r.ranker_prob),
        ("user tower embedding", r.user_tower),
    ] {
        println!(
            "{name:<22} {:>12.3e} {:>12.3e} {:>12.3e}",
            s.max_abs, s.mean_abs, s.max_rel
        );
    }
    let worst = r.ranker.max_abs.max(r.user_tower.max_abs);
    anyhow::ensure!(
        worst <= tolerance,
        "parity error {worst:.3e} exceeds tolerance {tolerance:.1e}"
    );
    Ok(())
}

fn recommend(engine: &EngineArgs, user: u32, k: usize, diversity: f32) -> Result<()> {
    let engine = engine.load()?;
    let mut req = Request::for_user(user);
    req.k = k;
    req.diversity = diversity;
    let resp = engine.recommend(&req, &mut Scratch::default())?;
    println!("{}", serde_json::to_string_pretty(&resp)?);
    Ok(())
}

fn diversity(engine: &EngineArgs, users: u32, k: usize) -> Result<()> {
    let engine = engine.load()?;
    let users = users.min(engine.n_users() as u32);
    let mut scratch = Scratch::default();
    println!(
        "{:>9} {:>16} {:>18} {:>16}",
        "diversity", "mean ranker p", "intra-list cosine", "categories/list"
    );
    for d in [0.0f32, 0.1, 0.2, 0.3, 0.5] {
        let (mut p, mut sim, mut cats) = (0.0f64, 0.0f64, 0.0f64);
        for u in 0..users {
            let mut req = Request::for_user(u);
            req.k = k;
            req.diversity = d;
            let resp = engine.recommend(&req, &mut scratch)?;
            let items: Vec<u32> = resp.items.iter().map(|r| r.item_id).collect();
            p += resp.items.iter().map(|r| f64::from(r.score)).sum::<f64>() / items.len() as f64;
            let mut pairs = 0.0f64;
            let mut total = 0.0;
            for (a, &i) in items.iter().enumerate() {
                for &j in &items[a + 1..] {
                    let index = engine.items();
                    let index = index.index();
                    total += f64::from(dot(index.vector(i), index.vector(j)));
                    pairs += 1.0;
                }
            }
            sim += total / pairs.max(1.0);
            let mut c: Vec<u32> = items
                .iter()
                .map(|&i| engine.features().item_category[i as usize])
                .collect();
            c.sort_unstable();
            c.dedup();
            cats += c.len() as f64;
        }
        let n = f64::from(users);
        println!(
            "{d:>9.1} {:>16.4} {:>18.4} {:>16.2}",
            p / n,
            sim / n,
            cats / n
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .init();
    match Cli::parse().cmd {
        Cmd::Serve(args) => serve(&args),
        Cmd::Parity {
            artifacts,
            tolerance,
        } => parity(&artifacts, tolerance),
        Cmd::Recommend {
            engine,
            user,
            k,
            diversity: d,
        } => recommend(&engine, user, k, d),
        Cmd::Diversity { engine, users, k } => diversity(&engine, users, k),
    }
}
