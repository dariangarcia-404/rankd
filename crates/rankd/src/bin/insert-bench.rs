//! Online inserts: insert throughput, and what inserts and background merges
//! do to query latency and recall.
//!
//! Each phase loads a fresh engine, runs closed-loop `recommend` calls on
//! `--readers` threads, and meanwhile inserts new items at a target rate
//! (or as fast as the catalog accepts them) from one writer thread. New
//! items are perturbed copies of trained items (same category), so they land
//! inside the existing item distribution. After the last phase, recall@k of
//! user queries is measured against exact search over all items, trained
//! and inserted.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::Parser;
use hdrhistogram::Histogram;
use rankd::catalog::MergeConfig;
use rankd::{Engine, EngineConfig, InsertError, NewItem, Request, Scratch};
use rankd_hnsw::{Hnsw, Metric, Neighbor, exact_search, recall_at_k};

#[derive(Parser)]
#[command(about = "Insert throughput and its effect on query latency and recall")]
struct Cli {
    #[arg(long, default_value = "artifacts")]
    artifacts: PathBuf,
    /// Threads issuing recommend calls (closed loop).
    #[arg(long, default_value_t = 4)]
    readers: usize,
    /// Seconds per phase, after `warmup` seconds without inserts.
    #[arg(long, default_value_t = 10.0)]
    duration: f64,
    #[arg(long, default_value_t = 2.0)]
    warmup: f64,
    /// Target insert rates in items/s, one phase each; `max` inserts as fast
    /// as the catalog accepts.
    #[arg(long, value_delimiter = ',', default_value = "0,1000,5000,max")]
    rates: Vec<String>,
    /// Items per insert call.
    #[arg(long, default_value_t = 10)]
    batch: usize,
    #[arg(long, default_value_t = MergeConfig::default().threshold)]
    merge_threshold: usize,
    #[arg(long, default_value_t = MergeConfig::default().max_delta)]
    max_unmerged: usize,
    #[arg(long, default_value_t = MergeConfig::default().threads)]
    merge_threads: usize,
    /// Users whose queries the recall check uses.
    #[arg(long, default_value_t = 1000)]
    recall_queries: usize,
    /// Candidates retrieved per request, and k of the recall check.
    #[arg(long, default_value_t = 200)]
    candidates: usize,
    /// Trial seed: varies the graph build, the inserted items and the
    /// readers' users (0: the defaults).
    #[arg(long, default_value_t = 0)]
    seed: u64,
}

/// One machine-readable result line for `scripts/trials.py`.
fn trial(fields: &[(&str, String)]) {
    let parts: Vec<String> = fields.iter().map(|(k, v)| format!("{k}={v}")).collect();
    println!("TRIAL {}", parts.join(" "));
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    /// Roughly normal (sum of 4 uniforms), unit variance.
    fn normal(&mut self) -> f32 {
        let s: f64 = (0..4)
            .map(|_| (self.next() >> 11) as f64 / (1u64 << 53) as f64)
            .sum();
        ((s - 2.0) * 3f64.sqrt()) as f32
    }
}

fn hist() -> Histogram<u64> {
    Histogram::new_with_bounds(1, 120_000_000_000, 3).expect("valid bounds")
}

fn us(ns: u64) -> f64 {
    ns as f64 / 1e3
}

/// A new item near a random trained item.
fn new_item(engine: &Engine, rng: &mut Rng, trained: usize) -> NewItem {
    let src = rng.below(trained) as u32;
    let items = engine.items();
    let v = items.index().vector(src);
    let scale = 0.2 / (v.len() as f32).sqrt();
    NewItem {
        embedding: v.iter().map(|x| x + scale * rng.normal()).collect(),
        category: items.features(engine.features(), src).category,
        log_popularity: 0.0,
        age: 0.0,
    }
}

struct Phase {
    label: String,
    requests: u64,
    elapsed: Duration,
    retrieve: Histogram<u64>,
    total: Histogram<u64>,
    inserted: u64,
    insert_calls: Histogram<u64>,
    rejected: u64,
    merges: u64,
    merge_s_mean: f64,
    unmerged_end: usize,
    max_unmerged_seen: usize,
}

fn load_engine(cli: &Cli) -> Result<Arc<Engine>> {
    let mut config = EngineConfig {
        merge: MergeConfig {
            threshold: cli.merge_threshold,
            max_delta: cli.max_unmerged,
            threads: cli.merge_threads,
            ..MergeConfig::default()
        },
        ..EngineConfig::default()
    };
    config.hnsw.seed = rankd::build_seed(cli.seed);
    Ok(Arc::new(
        Engine::load(&cli.artifacts, config).context("loading engine")?,
    ))
}

fn run_phase(cli: &Cli, engine: &Arc<Engine>, rate: Option<f64>) -> Result<Phase> {
    let n_users = engine.n_users();
    let trained = engine.items().trained();
    let readers = |secs: f64, record: bool| {
        let stop = Arc::new(AtomicBool::new(false));
        let handles: Vec<_> = (0..cli.readers)
            .map(|t| {
                let (engine, stop) = (Arc::clone(engine), Arc::clone(&stop));
                let (candidates, seed) = (cli.candidates, cli.seed);
                std::thread::spawn(move || -> Result<(Histogram<u64>, Histogram<u64>, u64)> {
                    let mut rng =
                        Rng(0x5EED ^ (t as u64 + 1).wrapping_mul(0x9E37_79B9) ^ seed << 32);
                    let mut s = Scratch::default();
                    let (mut retrieve, mut total, mut n) = (hist(), hist(), 0u64);
                    while !stop.load(Ordering::Relaxed) {
                        let mut req = Request::for_user(rng.below(n_users) as u32);
                        req.candidates = candidates;
                        let resp = engine.recommend(&req, &mut s)?;
                        if record {
                            retrieve.saturating_record(resp.timings.retrieve_ns.max(1));
                            total.saturating_record(resp.timings.total_ns.max(1));
                        }
                        n += 1;
                    }
                    Ok((retrieve, total, n))
                })
            })
            .collect();
        (stop, handles, Instant::now(), secs)
    };

    // Warm-up without inserts.
    let (stop, handles, _, secs) = readers(cli.warmup, false);
    std::thread::sleep(Duration::from_secs_f64(secs));
    stop.store(true, Ordering::Relaxed);
    for h in handles {
        h.join().map_err(|_| anyhow::anyhow!("reader panicked"))??;
    }

    let (stop, handles, start, secs) = readers(cli.duration, true);
    let deadline = start + Duration::from_secs_f64(secs);
    let mut rng = Rng(0xC0FFEE ^ cli.seed.wrapping_mul(0xD1B5_4A32_D192_ED03));
    let (mut inserted, mut rejected, mut calls, mut max_unmerged) = (0u64, 0u64, hist(), 0usize);
    if let Some(rate) = rate.filter(|&r| r > 0.0) {
        let mut batch = Vec::with_capacity(cli.batch);
        let mut k = 0u64;
        while Instant::now() < deadline {
            if rate.is_finite() {
                let due = start + Duration::from_secs_f64((k * cli.batch as u64) as f64 / rate);
                if due >= deadline {
                    break;
                }
                if let Some(wait) = due.checked_duration_since(Instant::now()) {
                    std::thread::sleep(wait);
                }
            }
            if batch.is_empty() {
                batch.extend((0..cli.batch).map(|_| new_item(engine, &mut rng, trained)));
            }
            let t = Instant::now();
            match engine.insert_items(&batch) {
                Ok(_) => {
                    calls.saturating_record(u64::try_from(t.elapsed().as_nanos())?.max(1));
                    inserted += batch.len() as u64;
                    batch.clear();
                    k += 1;
                }
                Err(InsertError::Backpressure { .. }) => {
                    rejected += 1;
                    std::thread::sleep(Duration::from_micros(500));
                }
                Err(e) => return Err(e.into()),
            }
            max_unmerged = max_unmerged.max(engine.items().index().delta_len());
        }
    }
    let now = Instant::now();
    if now < deadline {
        std::thread::sleep(deadline - now);
    }
    stop.store(true, Ordering::Relaxed);
    let (mut retrieve, mut total, mut requests) = (hist(), hist(), 0u64);
    for h in handles {
        let (r, t, n) = h.join().map_err(|_| anyhow::anyhow!("reader panicked"))??;
        retrieve.add(&r)?;
        total.add(&t)?;
        requests += n;
    }
    let elapsed = start.elapsed();
    let unmerged_end = engine.items().index().delta_len();
    let stats = &engine.catalog().stats;
    let merges = stats.merges.load(Ordering::Relaxed);
    let merge_ns = stats.merge_ns_total.load(Ordering::Relaxed);
    Ok(Phase {
        label: rate.map_or("0".into(), |r| {
            if r.is_finite() {
                format!("{r:.0}")
            } else {
                "max".into()
            }
        }),
        requests,
        elapsed,
        retrieve,
        total,
        inserted,
        insert_calls: calls,
        rejected,
        merges,
        merge_s_mean: if merges == 0 {
            0.0
        } else {
            merge_ns as f64 / merges as f64 / 1e9
        },
        unmerged_end,
        max_unmerged_seen: max_unmerged,
    })
}

/// recall@k of user queries over all items, inserted ones included, and
/// recall restricted to the inserted items among the true top k.
fn recall(engine: &Engine, cli: &Cli, ef: usize) -> (f64, f64, usize) {
    let items = engine.items();
    recall_with(&|q, k| items.index().search(q, k, ef), engine, cli)
}

fn recall_on(graph: &Hnsw, engine: &Engine, cli: &Cli, ef: usize) -> (f64, f64, usize) {
    recall_with(&|q, k| graph.search(q, k, ef), engine, cli)
}

fn recall_with(
    search: &dyn Fn(&[f32], usize) -> Vec<Neighbor>,
    engine: &Engine,
    cli: &Cli,
) -> (f64, f64, usize) {
    let items = engine.items();
    let index = items.index();
    let dim = index.dim();
    let all: Vec<f32> = (0..index.len() as u32)
        .flat_map(|i| index.vector(i).to_vec())
        .collect();
    let trained = items.trained() as u32;
    let n_users = engine.n_users();
    let nq = cli.recall_queries.min(n_users);
    let k = cli.candidates;
    let queries: Vec<Vec<f32>> = (0..nq)
        .map(|q| {
            engine
                .user_embedding((q * n_users / nq) as u32)
                .expect("user")
        })
        .collect();
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let truth: Vec<Vec<Neighbor>> = std::thread::scope(|s| {
        let chunk = queries.len().div_ceil(threads).max(1);
        let hs: Vec<_> = queries
            .chunks(chunk)
            .map(|qs| {
                let all = &all;
                s.spawn(move || {
                    qs.iter()
                        .map(|q| exact_search(all, dim, Metric::InnerProduct, q, k))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        hs.into_iter()
            .flat_map(|h| h.join().expect("worker"))
            .collect()
    });
    let (mut total, mut new_found, mut new_true) = (0.0, 0usize, 0usize);
    for (q, exact) in queries.iter().zip(&truth) {
        let approx = search(q, k);
        total += recall_at_k(&approx, exact);
        for e in exact.iter().filter(|e| e.id >= trained) {
            new_true += 1;
            new_found += usize::from(approx.iter().any(|a| a.id == e.id));
        }
    }
    (
        total / nq as f64,
        new_found as f64 / new_true.max(1) as f64,
        new_true,
    )
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    println!(
        "{} readers (closed loop, {} candidates), inserts in batches of {} from one thread, \
         merge at {} unmerged items on {} thread(s), inserts refused at {}",
        cli.readers,
        cli.candidates,
        cli.batch,
        cli.merge_threshold,
        cli.merge_threads,
        cli.max_unmerged
    );
    let mut phases = Vec::new();
    let mut first_engine = None;
    let mut last_engine = None;
    for r in &cli.rates {
        let rate = if r == "max" {
            Some(f64::INFINITY)
        } else {
            Some(r.parse::<f64>().with_context(|| format!("bad rate {r}"))?)
        };
        let engine = load_engine(&cli)?;
        let phase = run_phase(&cli, &engine, rate)?;
        println!(
            "rate {}: {} inserted, {} requests, {} merges",
            phase.label, phase.inserted, phase.requests, phase.merges
        );
        phases.push(phase);
        if first_engine.is_none() {
            first_engine = Some(Arc::clone(&engine));
        }
        last_engine = Some(engine);
    }

    println!(
        "\n| insert target (items/s) | achieved | insert call p50 / p99 (µs) | refused calls | merges (mean s) | max unmerged | req/s | retrieve p50 / p99 (µs) | total p50 / p99 (µs) |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for p in &phases {
        let secs = p.elapsed.as_secs_f64();
        let call = if p.inserted == 0 {
            "n/a".to_owned()
        } else {
            format!(
                "{:.1} / {:.1}",
                us(p.insert_calls.value_at_quantile(0.5)),
                us(p.insert_calls.value_at_quantile(0.99))
            )
        };
        let q = |h: &Histogram<u64>, p: f64| format!("{:.2}", us(h.value_at_quantile(p)));
        let mut f = vec![
            ("section", "inserts".to_owned()),
            ("rate", p.label.clone()),
            ("items_s", format!("{:.0}", p.inserted as f64 / secs)),
            ("rejected", p.rejected.to_string()),
            ("merges", p.merges.to_string()),
            ("merge_s", format!("{:.3}", p.merge_s_mean)),
            (
                "max_unmerged",
                p.max_unmerged_seen.max(p.unmerged_end).to_string(),
            ),
            ("rps", format!("{:.0}", p.requests as f64 / secs)),
            ("retrieve_p50_us", q(&p.retrieve, 0.5)),
            ("retrieve_p99_us", q(&p.retrieve, 0.99)),
            ("total_p50_us", q(&p.total, 0.5)),
            ("total_p99_us", q(&p.total, 0.99)),
        ];
        if p.inserted > 0 {
            f.push(("call_p50_us", q(&p.insert_calls, 0.5)));
            f.push(("call_p99_us", q(&p.insert_calls, 0.99)));
        }
        trial(&f);
        println!(
            "| {} | {:.0} | {} | {} | {} ({:.2}) | {} | {:.0} | {:.1} / {:.1} | {:.1} / {:.1} |",
            p.label,
            p.inserted as f64 / secs,
            call,
            p.rejected,
            p.merges,
            p.merge_s_mean,
            p.max_unmerged_seen.max(p.unmerged_end),
            p.requests as f64 / secs,
            us(p.retrieve.value_at_quantile(0.5)),
            us(p.retrieve.value_at_quantile(0.99)),
            us(p.total.value_at_quantile(0.5)),
            us(p.total.value_at_quantile(0.99)),
        );
    }

    if let Some(engine) = first_engine {
        println!(
            "\nrecall after the first phase ({} items):",
            engine.n_items()
        );
        for ef in [cli.candidates, 2 * cli.candidates] {
            let (r, _, _) = recall(&engine, &cli, ef);
            println!("  ef={ef}: recall@{} {r:.4}", cli.candidates);
            trial(&[
                ("section", "inserts-recall".into()),
                ("index", "before".into()),
                ("ef", ef.to_string()),
                ("recall", format!("{r:.5}")),
            ]);
        }
    }
    if let Some(engine) = last_engine {
        let items = engine.items();
        println!(
            "recall after the last phase: {} items ({} inserted, {} unmerged)",
            items.len(),
            items.inserted(),
            items.index().delta_len()
        );
        drop(items);
        for ef in [cli.candidates, 2 * cli.candidates] {
            let (r, rn, n) = recall(&engine, &cli, ef);
            println!(
                "  with unmerged delta, ef={ef}: recall@{} {r:.4}; inserted items in the true top {}: {n}, found {rn:.4}",
                cli.candidates, cli.candidates
            );
            trial(&[
                ("section", "inserts-recall".into()),
                ("index", "delta".into()),
                ("ef", ef.to_string()),
                ("recall", format!("{r:.5}")),
                ("new_recall", format!("{rn:.5}")),
            ]);
        }
        while engine.catalog().merging() {
            std::thread::sleep(Duration::from_millis(10));
        }
        engine.catalog().merge_now()?;
        for ef in [cli.candidates, 2 * cli.candidates] {
            let (r, rn, n) = recall(&engine, &cli, ef);
            println!(
                "  all merged,          ef={ef}: recall@{} {r:.4}; inserted items in the true top {}: {n}, found {rn:.4}",
                cli.candidates, cli.candidates
            );
            trial(&[
                ("section", "inserts-recall".into()),
                ("index", "merged".into()),
                ("ef", ef.to_string()),
                ("recall", format!("{r:.5}")),
                ("new_recall", format!("{rn:.5}")),
            ]);
        }
        // The same items indexed from scratch, for comparison.
        let fresh = {
            let items = engine.items();
            let index = items.index();
            let all: Vec<f32> = (0..index.len() as u32)
                .flat_map(|i| index.vector(i).to_vec())
                .collect();
            Hnsw::build(all, index.dim(), &engine.config().hnsw)?
        };
        for ef in [cli.candidates, 2 * cli.candidates] {
            let (r, rn, n) = recall_on(&fresh, &engine, &cli, ef);
            println!(
                "  fresh build,         ef={ef}: recall@{} {r:.4}; inserted items in the true top {}: {n}, found {rn:.4}",
                cli.candidates, cli.candidates
            );
            trial(&[
                ("section", "inserts-recall".into()),
                ("index", "fresh".into()),
                ("ef", ef.to_string()),
                ("recall", format!("{r:.5}")),
                ("new_recall", format!("{rn:.5}")),
            ]);
        }
    }
    Ok(())
}
