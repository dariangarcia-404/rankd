//! `rankd`: serve recommendations, check model parity, inspect results.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use rankd::auth::{Auth, FailureLimiter, LimiterConfig, Reload, Scope, Token, TokenFile, TokenSet};
use rankd::catalog::MergeConfig;
use rankd::server::{AppState, ComputePool, Executor};
use rankd::tls::{CertReload, CertResolver, HealthTrust};
use rankd::wal::FsyncPolicy;
use rankd::{Engine, EngineConfig, Request, Scratch, VectorStorage, WalConfig};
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
    Serve(Box<ServeArgs>),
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
    /// Exit 0 if a running server answers `GET /health` with 200, else 1.
    /// For container health checks (the runtime image has no shell or
    /// curl). Plain HTTP unless `--tls`. Sends the bearer token from
    /// `RANKD_AUTH_TOKEN_FILE` (for a JSON file of named clients, the first
    /// client with the `read` scope) or `RANKD_AUTH_TOKEN` if set, for
    /// servers started with `--auth-reads`.
    Health(HealthArgs),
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

#[derive(Args)]
struct HealthArgs {
    #[arg(long, default_value = "127.0.0.1:8080")]
    addr: SocketAddr,
    #[arg(long, default_value_t = 2_000)]
    timeout_ms: u64,
    /// Speak HTTPS (to a server started with `--tls-cert`); needs
    /// `--ca-cert` or `--insecure-skip-verify`.
    #[arg(long)]
    tls: bool,
    /// With `--tls`: trust the certificates in this PEM file (the CA that
    /// signed the server's certificate, or a self-signed certificate
    /// itself).
    #[arg(long, requires = "tls")]
    ca_cert: Option<PathBuf>,
    /// With `--tls`: accept any server certificate (the handshake is still
    /// encrypted and signed, but nothing proves who answered). For health
    /// checks on the loopback address only: refused for any other address.
    #[arg(long, requires = "tls", conflicts_with = "ca_cert")]
    insecure_skip_verify: bool,
    /// With `--ca-cert`: the name the certificate must be valid for (a DNS
    /// name or IP address). Default: the IP address of `--addr`.
    #[arg(long, requires = "ca_cert")]
    tls_server_name: Option<String>,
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
    /// Where the graph's f32 vectors live: in memory, or in a file (needs
    /// --quantization; the walk runs on the codes and the beam is re-scored
    /// with rows read from the file, so only graph and codes stay in RAM).
    #[arg(long, value_enum, default_value = "memory")]
    vectors: VectorsKind,
    /// With `--vectors on-disk`: directory for the vector file (a
    /// temporary file, unlinked once open). Default: the snapshot's
    /// directory, else the system temporary directory.
    #[arg(long)]
    vector_dir: Option<PathBuf>,
    /// Varies the index build (level assignment, PQ initialisation), for
    /// repeated benchmark trials; 0 is the library default.
    #[arg(long, default_value_t = 0, hide = true)]
    build_seed: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum VectorsKind {
    Memory,
    OnDisk,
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

    fn vector_storage(&self) -> Result<VectorStorage> {
        match self.vectors {
            VectorsKind::Memory => {
                anyhow::ensure!(
                    self.vector_dir.is_none(),
                    "--vector-dir needs --vectors on-disk"
                );
                Ok(VectorStorage::Memory)
            }
            VectorsKind::OnDisk => {
                anyhow::ensure!(
                    !matches!(self.quantization, QuantKind::None),
                    "--vectors on-disk needs --quantization sq8, pq or opq: the graph walk runs \
                     on the codes and only the beam is re-scored from the file"
                );
                let dir = match (&self.vector_dir, &self.snapshot) {
                    (Some(d), _) => d.clone(),
                    (None, Some(snap)) => match snap.parent() {
                        Some(p) if !p.as_os_str().is_empty() => p.to_owned(),
                        _ => PathBuf::from("."),
                    },
                    (None, None) => std::env::temp_dir(),
                };
                #[cfg(unix)]
                remove_stale_vector_files(&dir);
                Ok(VectorStorage::OnDisk { dir })
            }
        }
    }

    fn merge_config(&self) -> Result<MergeConfig> {
        let merge = MergeConfig {
            threshold: self.merge_threshold,
            max_delta: self.max_unmerged,
            threads: self.merge_threads,
            retrain_ratio: self.retrain_ratio,
            retrain_min_items: self.retrain_min_items,
            ..MergeConfig::default()
        };
        merge.validate().map_err(|e| {
            anyhow::anyhow!(
                "{e} (--merge-threshold {}, --max-unmerged {}; the threshold must be in \
                 1..=--max-unmerged)",
                self.merge_threshold,
                self.max_unmerged
            )
        })?;
        Ok(merge)
    }

    fn load_with_wal(&self, wal: Option<WalConfig>) -> Result<Engine> {
        let merge = self.merge_config()?;
        let vectors = self.vector_storage()?;
        let config = EngineConfig {
            hnsw: HnswParams {
                m: self.m,
                ef_construction: self.ef_construction,
                metric: Metric::InnerProduct,
                threads: self.build_threads,
                seed: rankd::build_seed(self.build_seed),
                quantization: match self.quantization {
                    QuantKind::None => Quantization::None,
                    QuantKind::Sq8 => Quantization::Sq8,
                    QuantKind::Pq => Quantization::Pq {
                        subspaces: self.pq_subspaces,
                    },
                    QuantKind::Opq => Quantization::Opq {
                        subspaces: self.pq_subspaces,
                    },
                },
                ..HnswParams::default()
            },
            default_ef_search: self.ef_search,
            index_cache: self.index_cache.clone(),
            snapshot: self.snapshot.clone(),
            merge,
            wal,
            vectors,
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
            vector_file_mb = stats.offloaded_vector_bytes as f64 / 1e6,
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
    /// PQ after a learned rotation (OPQ).
    Opq,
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
    /// After SIGTERM or SIGINT, how long open connections may take to
    /// finish before they are dropped and the final snapshot is written.
    /// Keep it below the orchestrator's kill timeout (Docker: 10 s by
    /// default; the compose file sets 30 s).
    #[arg(long, default_value_t = 20)]
    shutdown_timeout_s: u64,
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
    /// File holding the bearer token for the write and admin routes (or
    /// set `RANKD_AUTH_TOKEN_FILE`, or the token itself in
    /// `RANKD_AUTH_TOKEN`): one token, or a JSON object of named clients
    /// with scopes (see the README). Without a token those routes answer 403.
    #[arg(long)]
    auth_token_file: Option<PathBuf>,
    /// Require the token on the read routes too.
    #[arg(long)]
    auth_reads: bool,
    /// Serve the write routes without authentication (for local testing).
    #[arg(long, conflicts_with_all = ["auth_token_file", "auth_reads"])]
    insecure_open_writes: bool,
    /// After the token file changes (re-read on SIGHUP, or when its
    /// modification time, size or inode changes), every credential it no
    /// longer holds stays valid this long, so clients can switch over. 0: at
    /// once.
    #[arg(long, default_value_t = 300)]
    auth_token_grace_s: u64,
    /// How often to check the token file for changes (milliseconds; 0: only
    /// on SIGHUP).
    #[arg(long, default_value_t = 5000)]
    auth_token_poll_ms: u64,
    /// Failed token attempts within a minute, per client name (credentials
    /// of the form `name:token` naming a configured client) or else per
    /// address, before that key is locked out of the routes that need a
    /// token (429, for 1 s doubling with each further failure, up to
    /// `--auth-lockout-max-s`). 0: no limit.
    #[arg(long, default_value_t = 10)]
    auth_max_failures: u32,
    #[arg(long, default_value_t = 300)]
    auth_lockout_max_s: u64,
    /// Serve HTTPS with this PEM certificate chain (leaf first); needs
    /// `--tls-key`. Re-read with the key on SIGHUP and when either file
    /// changes; new connections get the new pair, a pair that does not load
    /// is logged and the current one kept.
    #[arg(long, requires = "tls_key")]
    tls_cert: Option<PathBuf>,
    /// PEM private key for `--tls-cert`.
    #[arg(long, requires = "tls_cert")]
    tls_key: Option<PathBuf>,
    /// How often to check the certificate and key files for changes
    /// (milliseconds; 0: only on SIGHUP).
    #[arg(long, default_value_t = 5000)]
    tls_poll_ms: u64,
}

/// The route policy from the flags and environment. The token never comes
/// from a command-line value, which other local users can read with `ps`.
fn auth_from(args: &ServeArgs) -> Result<Auth> {
    let env_token = std::env::var("RANKD_AUTH_TOKEN").ok();
    let file = args
        .auth_token_file
        .clone()
        .or_else(|| std::env::var_os("RANKD_AUTH_TOKEN_FILE").map(PathBuf::from));
    let grace = std::time::Duration::from_secs(args.auth_token_grace_s);
    let tokens = match (env_token, file) {
        (Some(_), Some(_)) => {
            anyhow::bail!("set the auth token through RANKD_AUTH_TOKEN or a token file, not both")
        }
        (Some(t), None) => Some(TokenSet::fixed(Token::new(&t).context("RANKD_AUTH_TOKEN")?)),
        (None, Some(path)) => Some(TokenSet::from_file(&path, grace)?),
        (None, None) => None,
    };
    Ok(match tokens {
        _ if args.insecure_open_writes => {
            anyhow::ensure!(
                tokens.is_none(),
                "--insecure-open-writes conflicts with a configured auth token"
            );
            tracing::warn!("write routes are open to anyone who can reach the port");
            Auth::Open
        }
        Some(tokens) => {
            tracing::info!(
                clients = tokens.accepted(Instant::now()),
                reads = args.auth_reads,
                "auth tokens loaded"
            );
            Auth::Token {
                tokens: Arc::new(tokens),
                reads: args.auth_reads,
            }
        }
        None => {
            anyhow::ensure!(!args.auth_reads, "--auth-reads needs a token");
            tracing::warn!(
                "no auth token configured: POST /items, DELETE /items and POST /snapshot answer 403"
            );
            Auth::ReadOnly
        }
    })
}

fn log_reload(result: anyhow::Result<Reload>, trigger: &str) {
    match result {
        Ok(Reload::Rotated { clients, retired }) => tracing::info!(
            trigger,
            clients,
            retired_in_grace = retired,
            "auth token rotated"
        ),
        Ok(Reload::Unchanged) => tracing::info!(trigger, "auth token file re-read; unchanged"),
        Ok(Reload::NotReloadable) => tracing::warn!(
            trigger,
            "the auth token comes from RANKD_AUTH_TOKEN and cannot be reloaded; use a token file"
        ),
        Err(e) => tracing::error!(
            trigger,
            error = format!("{e:#}"),
            "auth token reload failed; keeping the current token"
        ),
    }
}

#[cfg(unix)]
type Hangup = Option<tokio::signal::unix::Signal>;
#[cfg(not(unix))]
type Hangup = ();

fn log_cert_reload(result: anyhow::Result<CertReload>, trigger: &str) {
    match result {
        Ok(CertReload::Replaced) => tracing::info!(trigger, "TLS certificate reloaded"),
        Ok(CertReload::Unchanged) => {
            tracing::info!(trigger, "TLS certificate re-read; unchanged");
        }
        Err(e) => tracing::error!(
            trigger,
            error = format!("{e:#}"),
            "TLS certificate reload failed; keeping the current certificate"
        ),
    }
}

/// Runs `on_hangup` on SIGHUP and `on_tick` every `poll` (never if zero),
/// each off the async workers: a reload may wait for a half-written file to
/// be completed.
#[cfg_attr(not(unix), allow(unused_variables, unused_mut))]
async fn watch<H, T>(poll: std::time::Duration, mut hup: Hangup, on_hangup: H, on_tick: T)
where
    H: Fn() + Clone + Send + 'static,
    T: Fn() + Clone + Send + 'static,
{
    loop {
        #[cfg(unix)]
        let hangup = async {
            match hup.as_mut() {
                Some(h) => h.recv().await,
                None => std::future::pending().await,
            }
        };
        #[cfg(not(unix))]
        let hangup = std::future::pending::<Option<()>>();
        let tick = async {
            if poll.is_zero() {
                std::future::pending::<()>().await;
            }
            tokio::time::sleep(poll).await;
        };
        let job = tokio::select! {
            _ = hangup => tokio::task::spawn_blocking(on_hangup.clone()),
            () = tick => tokio::task::spawn_blocking(on_tick.clone()),
        };
        // A panic in a reload would otherwise vanish with the task.
        if let Err(e) = job.await {
            tracing::error!(error = %e, "reload task failed");
        }
    }
}

/// A SIGHUP stream (each watcher gets its own; every one is notified).
fn hangup() -> Hangup {
    #[cfg(unix)]
    return tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup()).ok();
    #[cfg(not(unix))]
    ()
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
    let cert = match (&args.tls_cert, &args.tls_key) {
        (Some(cert), Some(key)) => Some(Arc::new(CertResolver::from_files(cert, key)?)),
        _ => None,
    };
    let tls = cert
        .as_ref()
        .map(|c| rankd::tls::config_with(Arc::clone(c)))
        .transpose()?;
    if tls.is_none() && matches!(auth, Auth::Token { .. }) && !args.addr.ip().is_loopback() {
        tracing::warn!(
            addr = %args.addr,
            "bearer tokens will cross the network in clear; use --tls-cert/--tls-key \
             or terminate TLS in front"
        );
    }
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
    let limiter = FailureLimiter::new(LimiterConfig {
        max_failures: args.auth_max_failures,
        max_lockout: std::time::Duration::from_secs(args.auth_lockout_max_s.max(1)),
        ..LimiterConfig::default()
    });
    let token_watch = match &auth {
        Auth::Token { tokens, .. } if tokens.source().is_some() => Some(Arc::clone(tokens)),
        _ => None,
    };
    let mut state = AppState::new(Arc::clone(&engine), executor)
        .with_auth(auth)
        .with_limiter(limiter);
    if let Some(c) = &cert {
        state = state.with_tls(Arc::clone(c));
    }
    let state = Arc::new(state);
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
        // SIGHUP handlers are registered before the listener exists, so a
        // SIGHUP sent once the server listens never takes the default
        // action (exit).
        if let Some(tokens) = token_watch {
            let t = Arc::clone(&tokens);
            tokio::spawn(watch(
                std::time::Duration::from_millis(args.auth_token_poll_ms),
                hangup(),
                move || log_reload(t.reload(Instant::now()), "SIGHUP"),
                move || {
                    if let Some(r) = tokens.reload_if_changed(Instant::now()).transpose() {
                        log_reload(r, "file changed");
                    }
                },
            ));
        }
        if let Some(cert) = &cert {
            let (c, cert) = (Arc::clone(cert), Arc::clone(cert));
            tokio::spawn(watch(
                std::time::Duration::from_millis(args.tls_poll_ms),
                hangup(),
                move || log_cert_reload(c.reload(), "SIGHUP"),
                move || {
                    if let Some(r) = cert.reload_if_changed().transpose() {
                        log_cert_reload(r, "file changed");
                    }
                },
            ));
        }
        let listener = tokio::net::TcpListener::bind(args.addr).await?;
        tracing::info!(
            addr = %listener.local_addr()?,
            io_threads,
            tls = tls.is_some(),
            "listening"
        );
        // SIGINT or SIGTERM: stop accepting, drain (for at most
        // --shutdown-timeout-s), then (after the runtime stops) write the
        // final snapshot.
        let (signalled_tx, mut signalled) = tokio::sync::watch::channel(false);
        let shutdown = async move {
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
            tracing::info!("shutting down: draining connections");
            let _ = signalled_tx.send(true);
        };
        let drain_limit = std::time::Duration::from_secs(args.shutdown_timeout_s);
        let deadline = async move {
            let _ = signalled.wait_for(|&s| s).await;
            tokio::time::sleep(drain_limit).await;
        };
        let served = async {
            match tls {
                Some(config) => rankd::server::serve_tls(listener, config, state, shutdown).await,
                None => rankd::server::serve(listener, state, shutdown).await,
            }
        };
        tokio::select! {
            r = served => r?,
            () = deadline => tracing::warn!(
                timeout_s = args.shutdown_timeout_s,
                "connections still open after the drain timeout; closing them"
            ),
        }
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
            let catalog = engine.items();
            let dim = catalog.index().dim();
            let mut rows = vec![0.0f32; items.len() * dim];
            let mut bytes = Vec::new();
            for (&i, row) in items.iter().zip(rows.chunks_exact_mut(dim)) {
                catalog.index().read_vector(i, &mut bytes, row)?;
            }
            for a in 0..items.len() {
                for b in a + 1..items.len() {
                    let row = |x: usize| &rows[x * dim..(x + 1) * dim];
                    total += f64::from(dot(row(a), row(b)));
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
        Cmd::Health(args) => match health_check(&args) {
            Ok(()) => Ok(()),
            Err(e) => {
                eprintln!("unhealthy: {e:#}");
                std::process::exit(1);
            }
        },
    }
}

fn health_check(args: &HealthArgs) -> Result<()> {
    use std::io::{Read, Write};
    let addr = args.addr;
    let timeout = std::time::Duration::from_millis(args.timeout_ms);
    let tls = if args.tls {
        let trust = match (&args.ca_cert, args.insecure_skip_verify) {
            (Some(pem), _) => HealthTrust::from_pem(pem)?,
            (None, true) => {
                anyhow::ensure!(
                    addr.ip().is_loopback(),
                    "--insecure-skip-verify is for health checks on the loopback address only \
                     (got {addr}); use --ca-cert"
                );
                HealthTrust::AnyCertificate
            }
            (None, false) => anyhow::bail!("--tls needs --ca-cert or --insecure-skip-verify"),
        };
        let name = match &args.tls_server_name {
            Some(n) => rustls::pki_types::ServerName::try_from(n.clone())
                .with_context(|| format!("--tls-server-name {n:?}"))?,
            None => rustls::pki_types::ServerName::IpAddress(addr.ip().into()),
        };
        let conn = rustls::ClientConnection::new(trust.client_config()?, name)
            .context("starting the TLS handshake")?;
        Some(conn)
    } else {
        None
    };
    let tcp = std::net::TcpStream::connect_timeout(&addr, timeout)?;
    tcp.set_read_timeout(Some(timeout))?;
    tcp.set_write_timeout(Some(timeout))?;
    let mut stream: Box<dyn ReadWrite> = match tls {
        Some(conn) => Box::new(rustls::StreamOwned::new(conn, tcp)),
        None => Box::new(tcp),
    };
    // The same file the server reads: a single token, or JSON naming
    // clients, of which the first with the `read` scope is presented.
    let token = match std::env::var_os("RANKD_AUTH_TOKEN_FILE") {
        Some(path) => {
            let text = std::fs::read_to_string(&path)
                .with_context(|| format!("reading {}", Path::new(&path).display()))?;
            let file = TokenFile::parse(&text).context("RANKD_AUTH_TOKEN_FILE")?;
            let client = file
                .clients
                .iter()
                .find(|c| c.scopes.contains(Scope::Read))
                .context("the token file names no client with the read scope")?;
            Some(String::from_utf8(client.credential().to_vec()).context("token is not UTF-8")?)
        }
        None => std::env::var("RANKD_AUTH_TOKEN").ok(),
    };
    let auth = token.map_or_else(String::new, |t| format!("Authorization: Bearer {t}\r\n"));
    // Over TLS the handshake happens on this first write (and fails here
    // if the certificate is not trusted).
    write!(
        stream,
        "GET /health HTTP/1.1\r\nHost: {addr}\r\n{auth}Connection: close\r\n\r\n"
    )?;
    stream.flush()?;
    // The status line; a TLS record may arrive in pieces.
    let mut head = [0u8; 16];
    let mut n = 0;
    while n < 12 {
        match stream.read(&mut head[n..])? {
            0 => break,
            k => n += k,
        }
    }
    let status = std::str::from_utf8(&head[..n]).unwrap_or("");
    anyhow::ensure!(
        status.starts_with("HTTP/1.1 200"),
        "GET /health: {}",
        status.lines().next().unwrap_or("no response")
    );
    Ok(())
}

trait ReadWrite: std::io::Read + std::io::Write {}
impl<T: std::io::Read + std::io::Write> ReadWrite for T {}

/// Removes vector files a killed rankd left in `dir`. Each file is unlinked
/// right after it is created, so only a kill -9 between those two calls
/// leaves one behind; its name carries the creating process id, and files
/// of processes that are still running are kept.
#[cfg(unix)]
fn remove_stale_vector_files(dir: &Path) {
    use rustix::io::Errno;
    use rustix::process::{Pid, test_kill_process};
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(pid) = name
            .to_str()
            .and_then(|n| n.strip_prefix(".rankd-vectors-"))
            .and_then(|rest| rest.split('-').next())
            .and_then(|p| p.parse::<i32>().ok())
        else {
            continue;
        };
        // ESRCH: no such process. EPERM means it exists (another user's).
        let gone = Pid::from_raw(pid).is_some_and(|p| test_kill_process(p) == Err(Errno::SRCH));
        if gone && std::fs::remove_file(entry.path()).is_ok() {
            tracing::warn!(file = %entry.path().display(), "removed a vector file left by a killed process");
        }
    }
}
