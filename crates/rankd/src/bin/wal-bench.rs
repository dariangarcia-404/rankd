//! Insert latency and throughput under each write-ahead log fsync policy.
//!
//! For every policy (no log, `none`, `interval`, `always`), batch size and
//! writer count, a fresh engine is loaded with its snapshot and log in
//! `--dir`, and `--writers` threads call `insert_items` in a closed loop for
//! `--duration` seconds. Merges are disabled (threshold and delta limit set
//! to infinity) so that neither merge work nor backpressure is measured,
//! only the insert path and the log. Reports calls/s, items/s, per-call
//! latency percentiles, and how many flushes the log issued (fewer flushes
//! than calls under `always` is group commit at work).

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::Parser;
use hdrhistogram::Histogram;
use rankd::catalog::MergeConfig;
use rankd::wal::FsyncPolicy;
use rankd::{Engine, EngineConfig, NewItem, WalConfig};

#[derive(Parser)]
#[command(about = "Insert latency and throughput per write-ahead log fsync policy")]
struct Cli {
    #[arg(long, default_value = "artifacts")]
    artifacts: PathBuf,
    /// Directory for the snapshot and log (on the disk you want measured).
    #[arg(long, default_value = "target/wal-bench")]
    dir: PathBuf,
    /// Policies: off (no log), none, interval, always.
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "off,none,interval,always"
    )]
    policies: Vec<String>,
    #[arg(long, default_value_t = 10)]
    interval_ms: u64,
    #[arg(long, value_delimiter = ',', default_value = "1,4,16")]
    writers: Vec<usize>,
    /// Items per insert call.
    #[arg(long, value_delimiter = ',', default_value = "1,10")]
    batch: Vec<usize>,
    /// Seconds per configuration.
    #[arg(long, default_value_t = 5.0)]
    duration: f64,
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    }
}

fn items(rng: &mut Rng, n: usize, dim: usize, categories: usize) -> Vec<NewItem> {
    (0..n)
        .map(|_| NewItem {
            embedding: (0..dim).map(|_| rng.unit()).collect(),
            category: (rng.next() % categories as u64) as u32,
            log_popularity: 0.0,
            age: 0.0,
        })
        .collect()
}

fn policy(name: &str, interval_ms: u64) -> Result<Option<FsyncPolicy>> {
    Ok(match name {
        "off" => None,
        "none" => Some(FsyncPolicy::Never),
        "interval" => Some(FsyncPolicy::Interval(Duration::from_millis(interval_ms))),
        "always" => Some(FsyncPolicy::Always),
        other => anyhow::bail!("unknown policy {other}"),
    })
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    std::fs::create_dir_all(&cli.dir)?;
    println!(
        "{:<9} {:>7} {:>5} {:>10} {:>11} {:>9} {:>9} {:>10} {:>9} {:>10}",
        "policy",
        "writers",
        "batch",
        "calls/s",
        "items/s",
        "p50 µs",
        "p99 µs",
        "p99.9 µs",
        "fsyncs",
        "log MB"
    );
    for name in &cli.policies {
        let fsync = policy(name, cli.interval_ms)?;
        for &batch in &cli.batch {
            for &writers in &cli.writers {
                let snap = cli.dir.join("bench.snap");
                let wal_path = cli.dir.join("bench.wal");
                let _ = std::fs::remove_file(&snap);
                let _ = std::fs::remove_file(&wal_path);
                let config = EngineConfig {
                    snapshot: Some(snap),
                    wal: fsync.map(|fsync| WalConfig {
                        path: wal_path.clone(),
                        fsync,
                    }),
                    merge: MergeConfig {
                        threshold: usize::MAX,
                        max_delta: usize::MAX,
                        ..MergeConfig::default()
                    },
                    ..EngineConfig::default()
                };
                let engine =
                    Arc::new(Engine::load(&cli.artifacts, config).context("loading the engine")?);
                let dim = engine.user_embedding(0)?.len();
                let categories = engine.manifest().n_categories;
                let stop = Arc::new(AtomicBool::new(false));
                let start = Instant::now();
                let handles: Vec<_> = (0..writers)
                    .map(|w| {
                        let (engine, stop) = (Arc::clone(&engine), Arc::clone(&stop));
                        std::thread::spawn(move || -> Result<(Histogram<u64>, u64)> {
                            let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ ((w as u64 + 1) * 7919));
                            let mut h = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3)?;
                            let mut calls = 0;
                            // Pre-generated, so the loop measures the insert.
                            let pool: Vec<Vec<NewItem>> = (0..64)
                                .map(|_| items(&mut rng, batch, dim, categories))
                                .collect();
                            while !stop.load(Ordering::Relaxed) {
                                let t = Instant::now();
                                engine
                                    .insert_items(&pool[calls as usize % pool.len()])
                                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                                h.record(t.elapsed().as_nanos() as u64)?;
                                calls += 1;
                            }
                            Ok((h, calls))
                        })
                    })
                    .collect();
                std::thread::sleep(Duration::from_secs_f64(cli.duration));
                stop.store(true, Ordering::Relaxed);
                let mut hist = Histogram::<u64>::new_with_bounds(1, 60_000_000_000, 3)?;
                let mut calls = 0;
                for h in handles {
                    let (h, c) = h.join().expect("writer panicked")?;
                    hist.add(h)?;
                    calls += c;
                }
                let secs = start.elapsed().as_secs_f64();
                let (fsyncs, mb) = engine.wal().map_or((0, 0.0), |w| {
                    (
                        w.stats.fsyncs.load(Ordering::Relaxed),
                        w.stats.bytes.load(Ordering::Relaxed) as f64 / 1e6,
                    )
                });
                let us = |q: f64| hist.value_at_quantile(q) as f64 / 1e3;
                let fields = [
                    ("section", "wal".to_owned()),
                    ("policy", name.clone()),
                    ("writers", writers.to_string()),
                    ("batch", batch.to_string()),
                    ("calls_s", format!("{:.0}", calls as f64 / secs)),
                    (
                        "items_s",
                        format!("{:.0}", (calls as usize * batch) as f64 / secs),
                    ),
                    ("p50_us", format!("{:.1}", us(0.5))),
                    ("p99_us", format!("{:.1}", us(0.99))),
                    ("p999_us", format!("{:.1}", us(0.999))),
                    ("fsyncs", fsyncs.to_string()),
                ];
                let parts: Vec<String> = fields.iter().map(|(k, v)| format!("{k}={v}")).collect();
                println!("TRIAL {}", parts.join(" "));
                println!(
                    "{:<9} {:>7} {:>5} {:>10.0} {:>11.0} {:>9.1} {:>9.1} {:>10.1} {:>9} {:>10.1}",
                    name,
                    writers,
                    batch,
                    calls as f64 / secs,
                    (calls as usize * batch) as f64 / secs,
                    us(0.5),
                    us(0.99),
                    us(0.999),
                    fsyncs,
                    mb
                );
            }
        }
    }
    let _ = std::fs::remove_dir_all(&cli.dir);
    Ok(())
}
