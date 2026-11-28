//! Recall / latency / build-cost benchmark for the HNSW index on the trained
//! item embeddings, queried with real user-tower outputs.
//!
//! Ground truth is exact brute-force search. Recall@k follows ann-benchmarks:
//! the fraction of returned items within the true k-th distance.
//!
//! `--quantization f32,sq8,pq16` repeats the recall/latency tables with the
//! graph walk on compressed codes (same graph, codes added afterwards), and
//! `--synthetic N` replaces the trained embeddings by N clustered random
//! unit vectors, to see what happens when the vectors no longer fit in cache.
//! `--drift N` inserts N items from outside the build distribution into each
//! quantised graph and compares recall before and after the codebook is
//! learned again.
//! `--memory-modes sq8-resident,sq8-disk,sq8-codes,...` saves the index, a
//! vector file and the queries to `--memory-dir`, then measures each mode
//! in a fresh child process (resident set size from `ps`, recall, latency),
//! so that one mode's allocations do not count against the next.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::Parser;
use rankd::artifacts::{Manifest, TensorFile};
use rankd::features::FeatureStore;
use rankd::model::UserTower;
use rankd_hnsw::{
    Hnsw, HnswParams, LayerConnectivity, Metric, Neighbor, Quantization, SearchScratch, Segments,
    exact_search, normalize, recall_at_k,
};

#[derive(Parser)]
#[command(about = "HNSW recall vs latency on the trained item embeddings")]
struct Cli {
    #[arg(long, default_value = "artifacts")]
    artifacts: PathBuf,
    /// Number of query users (sampled evenly from the user table).
    #[arg(long, default_value_t = 2000)]
    queries: usize,
    #[arg(long, default_value_t = 16)]
    m: usize,
    #[arg(long, default_value_t = 200)]
    ef_construction: usize,
    /// Beam widths for the k=10 table.
    #[arg(long, value_delimiter = ',', default_value = "10,16,32,64,128,256")]
    ef: Vec<usize>,
    /// Candidate count for the serving table (the pipeline's default N).
    #[arg(long, default_value_t = 200)]
    candidates: usize,
    /// Beam widths for the serving table (values below `candidates` are raised to it).
    #[arg(long, value_delimiter = ',', default_value = "200,300,400,600")]
    serving_ef: Vec<usize>,
    /// Also sweep these M values (build time, memory, recall at ef=64).
    #[arg(long, value_delimiter = ',')]
    m_sweep: Vec<usize>,
    /// Fill neighbour lists with heuristic-rejected candidates (see rankd_hnsw docs).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    keep_pruned: bool,
    /// Run the post-build connectivity repair.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    repair: bool,
    /// In-degree the repair guarantees with reverse edges (0: connectivity only).
    #[arg(long, default_value_t = HnswParams::default().min_in_degree)]
    min_in_degree: usize,
    /// Also time a single-threaded build for comparison.
    #[arg(long)]
    serial_build: bool,
    /// Print per-layer connectivity with and without repair, and recall with
    /// a beam as wide as the index, then exit.
    #[arg(long)]
    diagnose: bool,
    /// Graph-walk vector formats to compare on the same graph: f32, sq8,
    /// pq<bytes> (e.g. pq16) or opq<bytes> (PQ after a learned rotation).
    #[arg(long, value_delimiter = ',', default_value = "f32")]
    quantization: Vec<String>,
    /// Delete this share of the items (chosen pseudo-randomly) and compare
    /// tombstoned search, search after compaction, and a fresh build of the
    /// survivors; repeated per value.
    #[arg(long, value_delimiter = ',')]
    delete_fractions: Vec<f64>,
    /// Use this many synthetic clustered unit vectors (64-d) instead of the
    /// trained embeddings; queries are perturbed cluster centres.
    #[arg(long)]
    synthetic: Option<usize>,
    /// Insert this many items drawn away from the build data into each
    /// quantised graph (one run per `--drift-mix` value) and measure recall
    /// with the build-time codebook, after retraining it, and on f32.
    #[arg(long)]
    drift: Option<usize>,
    /// How far the inserted items move from the trained ones: 0 is
    /// in-distribution (perturbed copies), 1 is entirely along the
    /// dimensions where the trained embeddings vary least.
    #[arg(long, value_delimiter = ',', default_value = "0,0.25,0.5,1")]
    drift_mix: Vec<f32>,
    /// Compare memory and speed of these storage modes, each in a child
    /// process: `f32`, `<codec>-resident` (codes plus resident f32 for the
    /// re-score), `<codec>-disk` (codes in memory, the whole beam re-scored
    /// from a vector file), `<codec>-disk<r>` (only the best `r * k` by code
    /// distance re-scored), `<codec>-codes` (code distances, no f32), for
    /// codec `sq8` or `pq<bytes>`. `<codec>-disk-cold` and
    /// `<codec>-disk<r>-cold` read the vector file past the page cache
    /// (macOS only: `F_NOCACHE` on a copy written through `F_NOCACHE`).
    #[arg(long, value_delimiter = ',')]
    memory_modes: Vec<String>,
    /// Where `--memory-modes` keeps its files (index, vectors, queries).
    #[arg(long, default_value = "bench-results/memory")]
    memory_dir: PathBuf,
    /// Internal: run one memory mode on the files in `--memory-dir`.
    #[arg(long, hide = true)]
    memory_child: Option<String>,
    /// Trial seed: varies the graph build (level assignment), the PQ
    /// k-means initialisation, the deleted ids and the drifted items, so
    /// that repeated runs measure run-to-run spread. 0 keeps the fixed
    /// choices of earlier versions.
    #[arg(long, default_value_t = 0)]
    seed: u64,
}

/// One machine-readable result line, `TRIAL key=value ...`, for
/// `scripts/trials.py` to aggregate over seeds.
fn trial(fields: &[(&str, String)]) {
    let parts: Vec<String> = fields.iter().map(|(k, v)| format!("{k}={v}")).collect();
    println!("TRIAL {}", parts.join(" "));
}

fn row_fields(r: &Row) -> [(&'static str, String); 4] {
    [
        ("recall", format!("{:.6}", r.recall)),
        ("p50_us", format!("{:.2}", r.p50_us)),
        ("p99_us", format!("{:.2}", r.p99_us)),
        ("mean_us", format!("{:.2}", r.mean_us)),
    ]
}

/// The build seed for trial `seed` (0: the library default).
fn build_seed(seed: u64) -> u64 {
    rankd::build_seed(seed)
}

fn parse_quantization(s: &str) -> Result<Quantization> {
    Ok(match s {
        "f32" | "none" => Quantization::None,
        "sq8" => Quantization::Sq8,
        _ => {
            let (opq, rest) = match s.strip_prefix("opq") {
                Some(rest) => (true, Some(rest)),
                None => (false, s.strip_prefix("pq")),
            };
            let n = rest
                .and_then(|n| n.parse().ok())
                .with_context(|| format!("unknown quantization {s:?}"))?;
            if opq {
                Quantization::Opq { subspaces: n }
            } else {
                Quantization::Pq { subspaces: n }
            }
        }
    })
}

/// SplitMix64, for reproducible synthetic data.
struct Rng(u64);

impl Rng {
    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Approximately standard normal (sum of four uniforms).
    fn normal(&mut self) -> f32 {
        ((0..4).map(|_| self.next_f32()).sum::<f32>() - 2.0) * 3.0f32.sqrt()
    }
}

/// `n` unit vectors around `n / 100` random centres, and `queries` vectors
/// near random centres. The spread is set so that clusters overlap.
fn synthetic(n: usize, queries: usize) -> Data {
    let dim = 64;
    let mut rng = Rng(0xDA7A);
    let n_centres = (n / 100).max(1);
    let mut centres: Vec<f32> = (0..n_centres * dim).map(|_| rng.normal()).collect();
    for c in centres.chunks_exact_mut(dim) {
        normalize(c);
    }
    let mut sample = |count: usize, spread: f32| {
        let mut out = vec![0.0f32; count * dim];
        for v in out.chunks_exact_mut(dim) {
            let c = (rng.next_f32() * n_centres as f32) as usize % n_centres;
            for (x, &m) in v.iter_mut().zip(&centres[c * dim..(c + 1) * dim]) {
                *x = m + spread * rng.normal() / (dim as f32).sqrt();
            }
            normalize(v);
        }
        out
    };
    let items = sample(n, 0.6);
    let queries = sample(queries, 0.8);
    Data {
        dim,
        items,
        queries,
    }
}

struct Data {
    dim: usize,
    items: Vec<f32>,
    queries: Vec<f32>,
}

fn load(cli: &Cli) -> Result<Data> {
    let dir = &cli.artifacts;
    let manifest = Manifest::load(dir).with_context(|| format!("loading {}", dir.display()))?;
    let dim = manifest.item_embeddings.dim;
    let items = TensorFile::load(dir, &manifest.item_embeddings.file)?
        .take_f32("item_embeddings", &[manifest.n_items, dim])?;
    let tower = UserTower::load(dir, &manifest)?;
    let features = FeatureStore::load(dir, &manifest)?;
    let n_users = features.n_users();
    let nq = cli.queries.min(n_users);
    let mut queries = vec![0.0; nq * dim];
    for (q, out) in queries.chunks_exact_mut(dim).enumerate() {
        let user = (q * n_users / nq) as u32;
        tower.embed(user, features.user_segment[user as usize], out);
    }
    Ok(Data {
        dim,
        items,
        queries,
    })
}

fn build(data: &Data, cli: &Cli, m: usize, threads: usize) -> Result<(Hnsw, Duration)> {
    let params = HnswParams {
        m,
        ef_construction: cli.ef_construction,
        metric: Metric::InnerProduct,
        threads,
        keep_pruned: cli.keep_pruned,
        repair: cli.repair,
        min_in_degree: cli.min_in_degree,
        seed: build_seed(cli.seed),
        ..HnswParams::default()
    };
    let start = Instant::now();
    let index = Hnsw::build(data.items.clone(), data.dim, &params)?;
    Ok((index, start.elapsed()))
}

/// Exact top-`k` for every query, computed on all cores.
fn ground_truth(data: &Data, k: usize) -> Vec<Vec<Neighbor>> {
    let queries: Vec<&[f32]> = data.queries.chunks_exact(data.dim).collect();
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let chunk = queries.len().div_ceil(threads).max(1);
    std::thread::scope(|s| {
        let handles: Vec<_> = queries
            .chunks(chunk)
            .map(|qs| {
                s.spawn(move || {
                    qs.iter()
                        .map(|q| exact_search(&data.items, data.dim, Metric::InnerProduct, q, k))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("worker"))
            .collect()
    })
}

struct Row {
    recall: f64,
    p50_us: f64,
    p99_us: f64,
    mean_us: f64,
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    let idx = ((sorted.len() as f64 - 1.0) * q).round() as usize;
    sorted[idx]
}

/// Single-threaded: per-query latency and mean recall@k.
fn measure(index: &Hnsw, data: &Data, truth: &[Vec<Neighbor>], k: usize, ef: usize) -> Row {
    measure_with(data, truth, k, |q, scratch, out| {
        index.search_with(q, k, ef, &|_| true, scratch, out);
    })
}

/// Latency and recall@k of `search` over the queries, one thread.
fn measure_with(
    data: &Data,
    truth: &[Vec<Neighbor>],
    k: usize,
    mut search: impl FnMut(&[f32], &mut SearchScratch, &mut Vec<Neighbor>),
) -> Row {
    let mut scratch = SearchScratch::new();
    let mut out = Vec::with_capacity(k);
    // Warm caches and scratch buffers.
    for q in data.queries.chunks_exact(data.dim).take(200) {
        search(q, &mut scratch, &mut out);
    }
    let mut lat = Vec::with_capacity(truth.len());
    let mut recall = 0.0;
    for (q, exact) in data.queries.chunks_exact(data.dim).zip(truth) {
        let start = Instant::now();
        search(q, &mut scratch, &mut out);
        lat.push(start.elapsed().as_secs_f64() * 1e6);
        recall += recall_at_k(&out, &exact[..k]);
    }
    let mean_us = lat.iter().sum::<f64>() / lat.len() as f64;
    lat.sort_by(f64::total_cmp);
    Row {
        recall: recall / truth.len() as f64,
        p50_us: percentile(&lat, 0.5),
        p99_us: percentile(&lat, 0.99),
        mean_us,
    }
}

fn brute_force_latency(data: &Data, k: usize) -> Row {
    let mut lat: Vec<f64> = data
        .queries
        .chunks_exact(data.dim)
        .take(500)
        .map(|q| {
            let start = Instant::now();
            let r = exact_search(&data.items, data.dim, Metric::InnerProduct, q, k);
            std::hint::black_box(r);
            start.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    let mean_us = lat.iter().sum::<f64>() / lat.len() as f64;
    lat.sort_by(f64::total_cmp);
    Row {
        recall: 1.0,
        p50_us: percentile(&lat, 0.5),
        p99_us: percentile(&lat, 0.99),
        mean_us,
    }
}

fn print_table(title: &str, k: usize, rows: &[(String, Row)]) {
    println!("\n{title}");
    println!(
        "| {:<12} | {:>9} | {:>9} | {:>9} | {:>9} | {:>12} |",
        "ef_search",
        format!("recall@{k}"),
        "p50 (µs)",
        "p99 (µs)",
        "mean (µs)",
        "QPS/thread"
    );
    println!(
        "|{:-<14}|{:->11}|{:->11}|{:->11}|{:->11}|{:->14}|",
        "", ":", ":", ":", ":", ":"
    );
    for (label, r) in rows {
        println!(
            "| {:<12} | {:>9.4} | {:>9.1} | {:>9.1} | {:>9.1} | {:>12.0} |",
            label,
            r.recall,
            r.p50_us,
            r.p99_us,
            r.mean_us,
            1e6 / r.mean_us
        );
    }
}

fn print_connectivity(title: &str, layers: &[LayerConnectivity]) {
    println!("\n{title}");
    println!(
        "| {:>5} | {:>7} | {:>14} | {:>22} | {:>18} | {:>17} |",
        "layer",
        "nodes",
        "in-degree 0",
        "unreachable from entry",
        "cannot reach entry",
        "outside entry SCC"
    );
    println!(
        "|{:->7}|{:->9}|{:->16}|{:->24}|{:->20}|{:->19}|",
        ":", ":", ":", ":", ":", ":"
    );
    for c in layers {
        println!(
            "| {:>5} | {:>7} | {:>14} | {:>22} | {:>18} | {:>17} |",
            c.level,
            c.nodes,
            c.zero_in_degree,
            c.unreachable_from_entry,
            c.cannot_reach_entry,
            c.outside_entry_scc
        );
    }
}

/// Recall@k with a beam as wide as the index: whatever is missed is not
/// reachable from where the base-layer search started.
fn full_beam_recall(index: &Hnsw, data: &Data, truth: &[Vec<Neighbor>], k: usize) {
    let n = index.len();
    let mut scratch = SearchScratch::new();
    let mut out = Vec::new();
    let (mut total, mut imperfect, mut worst) = (0.0, 0usize, 1.0f64);
    for (q, exact) in data.queries.chunks_exact(data.dim).zip(truth) {
        index.search_with(q, k, n, &|_| true, &mut scratch, &mut out);
        let r = recall_at_k(&out, &exact[..k]);
        total += r;
        imperfect += usize::from(r < 1.0);
        worst = worst.min(r);
    }
    println!(
        "full beam (ef = {n}), recall@{k}: mean {:.4}, {imperfect} of {} queries below 1, worst {worst:.3}",
        total / truth.len() as f64,
        truth.len()
    );
}

/// Which items a beam of `ef` misses, and how they are linked into the graph.
fn missed_items(index: &Hnsw, data: &Data, truth: &[Vec<Neighbor>], k: usize, ef: usize) {
    let n = index.len();
    let mut in_deg = vec![0u32; n];
    for i in 0..n as u32 {
        for &nb in index.neighbors(i, 0).unwrap() {
            in_deg[nb as usize] += 1;
        }
    }
    let links_back = |v: u32| {
        let out = index.neighbors(v, 0).unwrap();
        out.iter()
            .filter(|&&w| index.neighbors(w, 0).unwrap().contains(&v))
            .count()
    };
    let mut scratch = SearchScratch::new();
    let mut out = Vec::new();
    let mut missed = Vec::new();
    for (q, exact) in data.queries.chunks_exact(data.dim).zip(truth) {
        index.search_with(q, k, ef, &|_| true, &mut scratch, &mut out);
        let kth = exact[k - 1].distance;
        for e in &exact[..k] {
            if e.distance < kth - 1e-5 && !out.iter().any(|o| o.id == e.id) {
                missed.push(e.id);
            }
        }
    }
    let total = missed.len();
    missed.sort_unstable();
    missed.dedup();
    let summary = |ids: &mut dyn Iterator<Item = u32>| {
        let (mut c, mut deg, mut low, mut back) = (0usize, 0u64, 0usize, 0usize);
        for v in ids {
            c += 1;
            deg += u64::from(in_deg[v as usize]);
            low += usize::from(in_deg[v as usize] <= 2);
            back += links_back(v);
        }
        format!(
            "{c} items: mean in-degree {:.1}, in-degree <= 2: {:.1}%, out-neighbours linking back: {:.1} of {:.1}",
            deg as f64 / c as f64,
            100.0 * low as f64 / c as f64,
            back as f64 / c as f64,
            index.stats().mean_degree_layer0
        )
    };
    println!(
        "ef = {ef}: {total} misses over {} distinct items",
        missed.len()
    );
    println!("  missed   {}", summary(&mut missed.iter().copied()));
    println!("  all      {}", summary(&mut (0..n as u32)));
}

fn diagnose(cli: &Cli, data: &Data) -> Result<()> {
    let norms: Vec<f32> = data
        .items
        .chunks_exact(data.dim)
        .map(|v| v.iter().map(|x| x * x).sum::<f32>().sqrt())
        .collect();
    let (lo, hi) = norms.iter().fold((f32::INFINITY, 0.0f32), |(lo, hi), &x| {
        (lo.min(x), hi.max(x))
    });
    println!("item vector norms in [{lo:.4}, {hi:.4}]");
    let k = cli.candidates;
    let truth = ground_truth(data, k);
    for (repair, min_in_degree) in [(false, 0), (true, 0), (true, cli.min_in_degree)] {
        let mut c = Cli::parse();
        c.repair = repair;
        c.min_in_degree = min_in_degree;
        let (index, t) = build(data, &c, cli.m, 0)?;
        print_connectivity(
            &format!(
                "M={} repair={repair} min_in_degree={min_in_degree} (build {:.2} s):",
                cli.m,
                t.as_secs_f64()
            ),
            &index.connectivity(),
        );
        full_beam_recall(&index, data, &truth, k);
        for ef in [600, 1000, 2000, 5000] {
            let r = measure(&index, data, &truth, k, ef);
            println!("ef = {ef}, recall@{k}: {:.4}", r.recall);
        }
        missed_items(&index, data, &truth, k, 600);
    }
    Ok(())
}

/// Tombstones vs compaction vs a fresh build, per deleted share.
fn delete_bench(index: &Hnsw, data: &Data, cli: &Cli) -> Result<()> {
    let n = index.len();
    let dim = data.dim;
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let params = HnswParams {
        m: cli.m,
        ef_construction: cli.ef_construction,
        metric: Metric::InnerProduct,
        threads,
        keep_pruned: cli.keep_pruned,
        repair: cli.repair,
        min_in_degree: cli.min_in_degree,
        seed: build_seed(cli.seed),
        ..HnswParams::default()
    };
    let k = cli.candidates;
    println!(
        "\nDeletes (recall against exact search over the surviving items; one thread; \
         compaction and fresh build on {threads} threads):"
    );
    println!(
        "| deleted | index | recall@10 ef=64 | p50 / p99 µs | recall@{k} ef={k} | p50 / p99 µs | time (s) |"
    );
    println!("|---:|---|---:|---:|---:|---:|---:|");
    for &fraction in &cli.delete_fractions {
        // A fixed pseudo-random choice per id, so runs are comparable.
        let dead = |id: u32| {
            let mut z = (u64::from(id) ^ cli.seed.wrapping_mul(0xD1B5_4A32_D192_ED03))
                .wrapping_add(0x9E37_79B9_7F4A_7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64 <= fraction
        };
        let live: Vec<u32> = (0..n as u32).filter(|&id| !dead(id)).collect();
        let live_data = Data {
            dim,
            items: live
                .iter()
                .flat_map(|&id| index.vector(id).iter().copied())
                .collect(),
            queries: data.queries.clone(),
        };
        let truth = ground_truth(&live_data, k.max(10));

        let start = Instant::now();
        let mut seg = Segments::new(Arc::new(index.clone()));
        for id in (0..n as u32).filter(|&id| dead(id)) {
            seg = seg.delete(id)?;
        }
        let tombstone_s = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let merged = seg.merge(&params)?;
        let compact_s = start.elapsed().as_secs_f64();
        let compacted = seg.rebase(merged);
        let start = Instant::now();
        let fresh = Hnsw::build(live_data.items.clone(), dim, &params)?;
        let fresh_s = start.elapsed().as_secs_f64();

        let seg_rows = |s: &Segments| {
            let a = measure_with(data, &truth, 10, |q, sc, out| {
                s.search_with(q, 10, 64, &|_| true, sc, out);
            });
            let b = measure_with(data, &truth, k, |q, sc, out| {
                s.search_with(q, k, k, &|_| true, sc, out);
            });
            (a, b)
        };
        let fresh_rows = (
            measure(&fresh, &live_data, &truth, 10, 64),
            measure(&fresh, &live_data, &truth, k, k),
        );
        for (label, (a, b), t) in [
            ("tombstones", seg_rows(&seg), tombstone_s),
            ("compacted", seg_rows(&compacted), compact_s),
            ("fresh build", fresh_rows, fresh_s),
        ] {
            for (kk, ef, r) in [(10, 64, &a), (k, k, &b)] {
                let mut f = vec![
                    ("section", "deletes".to_owned()),
                    ("fraction", fraction.to_string()),
                    ("index", label.replace(' ', "_")),
                    ("k", kk.to_string()),
                    ("ef", ef.to_string()),
                ];
                f.extend(row_fields(r));
                f.push(("time_s", format!("{t:.3}")));
                trial(&f);
            }
            println!(
                "| {:.0}% ({}) | {label} | {:.4} | {:.1} / {:.1} | {:.4} | {:.1} / {:.1} | {t:.2} |",
                fraction * 100.0,
                n - live.len(),
                a.recall,
                a.p50_us,
                a.p99_us,
                b.recall,
                b.p50_us,
                b.p99_us,
            );
        }
        let s = compacted.base().stats();
        println!(
            "|  | compacted graph: {} nodes, vectors {:.1} MB, graph {:.1} MB, all layers strongly connected: {} | | | | | |",
            s.len,
            s.vector_bytes as f64 / 1e6,
            s.graph_bytes as f64 / 1e6,
            compacted
                .base()
                .connectivity()
                .iter()
                .all(|l| l.strongly_connected())
        );
    }
    Ok(())
}

/// Drifted inserts: each new item mixes a random trained item with a random
/// direction in the 8 dimensions where the trained items vary least, so for
/// `mix > 0` its values fall outside the SQ8 ranges and away from the PQ
/// centroids learned at build time.
fn drift_bench(index: &Hnsw, data: &Data, cli: &Cli, quantizations: &[Quantization]) -> Result<()> {
    let count = cli.drift.unwrap_or(0);
    let dim = data.dim;
    let n = index.len();
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let merge_threads = rankd::catalog::MergeConfig::default().threads;
    let params = HnswParams {
        m: cli.m,
        ef_construction: cli.ef_construction,
        metric: Metric::InnerProduct,
        threads,
        keep_pruned: cli.keep_pruned,
        repair: cli.repair,
        min_in_degree: cli.min_in_degree,
        seed: build_seed(cli.seed),
        ..HnswParams::default()
    };
    // Per-dimension spread of the trained items.
    let mut var = vec![0.0f64; dim];
    let mut mean = vec![0.0f64; dim];
    for v in data.items.chunks_exact(dim) {
        for (m, &x) in mean.iter_mut().zip(v) {
            *m += f64::from(x) / n as f64;
        }
    }
    for v in data.items.chunks_exact(dim) {
        for ((s, &m), &x) in var.iter_mut().zip(&mean).zip(v) {
            *s += (f64::from(x) - m).powi(2) / n as f64;
        }
    }
    let mut order: Vec<usize> = (0..dim).collect();
    order.sort_by(|&a, &b| var[a].total_cmp(&var[b]));
    let quiet = &order[..8.min(dim)];
    println!(
        "\nDrift: {count} inserted items; quiet dimensions {quiet:?} (std {:.3} to {:.3}; \
         median std {:.3}); merges and retraining on {merge_threads} threads (the serving \
         default); recall against exact search over all items, one thread.",
        var[quiet[0]].sqrt(),
        var[quiet[quiet.len() - 1]].sqrt(),
        var[order[dim / 2]].sqrt(),
    );
    println!(
        "| mix | codec | drift ratio | codebook | user q. recall@10 ef=64 | new-item q. recall@10 ef=32 | ef=64 | recall@{k} ef={k} | retrain (s) |",
        k = cli.candidates
    );
    println!("|---:|---|---:|---|---:|---:|---:|---:|---:|");
    for &mix in &cli.drift_mix {
        let mut rng =
            Rng(0xD81F7 ^ u64::from(mix.to_bits()) ^ cli.seed.wrapping_mul(0xA24B_AED4_963E_E407));
        let mut new = vec![0.0f32; count * dim];
        for v in new.chunks_exact_mut(dim) {
            let j = (rng.next_f32() * n as f32) as usize % n;
            let base = &data.items[j * dim..(j + 1) * dim];
            let mut dir = vec![0.0f32; dim];
            for &d in quiet {
                dir[d] = rng.normal();
            }
            normalize(&mut dir);
            for (d, x) in v.iter_mut().enumerate() {
                *x = (1.0 - mix) * base[d]
                    + mix * dir[d]
                    + 0.05 * rng.normal() / (dim as f32).sqrt();
            }
            normalize(v);
        }
        let mut all = data.items.clone();
        all.extend_from_slice(&new);
        // Queries near new items, and the usual user queries.
        let nq = data.queries.len() / dim;
        let mut new_queries = vec![0.0f32; nq * dim];
        for (i, q) in new_queries.chunks_exact_mut(dim).enumerate() {
            let src = &new[(i * count / nq) * dim..][..dim];
            for (x, &s) in q.iter_mut().zip(src) {
                *x = s + 0.1 * rng.normal() / (dim as f32).sqrt();
            }
            normalize(q);
        }
        let users = Data {
            dim,
            items: all.clone(),
            queries: data.queries.clone(),
        };
        let fresh = Data {
            dim,
            items: all,
            queries: new_queries,
        };
        let k = cli.candidates;
        let user_truth = ground_truth(&users, 10);
        let new_truth = ground_truth(&fresh, k.max(10));
        for &q in quantizations.iter().filter(|&&q| q != Quantization::None) {
            let base = index
                .clone()
                .with_quantization_seed(q, build_seed(cli.seed))?;
            let grown = base.extend(&new, &params)?;
            let drift = grown
                .quantization_drift()
                .expect("quantised index has a drift measure");
            let start = Instant::now();
            let retrained = grown.clone().retrain_quantization(merge_threads)?;
            let retrain_s = start.elapsed().as_secs_f64();
            let f32_walk = grown.clone().with_quantization(Quantization::None)?;
            for (label, idx, t) in [
                ("build-time", &grown, None),
                ("retrained", &retrained, Some(retrain_s)),
                ("(f32 walk)", &f32_walk, None),
            ] {
                let user = measure(idx, &users, &user_truth, 10, 64).recall;
                let new32 = measure(idx, &fresh, &new_truth, 10, 32).recall;
                let new64 = measure(idx, &fresh, &new_truth, 10, 64).recall;
                let newk = measure(idx, &fresh, &new_truth, k, k).recall;
                println!(
                    "| {mix} | {q:?} | {} | {label} | {user:.4} | {new32:.4} | {new64:.4} | {newk:.4} | {} |",
                    if t.is_some() || label == "(f32 walk)" {
                        String::new()
                    } else {
                        format!("{:.2}", drift.ratio())
                    },
                    t.map_or(String::new(), |t| format!("{t:.2}")),
                );
                let mut f = vec![
                    ("section", "drift".to_owned()),
                    ("mix", mix.to_string()),
                    ("codec", format!("{q:?}").replace(' ', "")),
                    ("codebook", label.replace(['(', ')'], "").replace(' ', "_")),
                    ("user_recall10_ef64", format!("{user:.6}")),
                    ("new_recall10_ef32", format!("{new32:.6}")),
                    ("new_recall10_ef64", format!("{new64:.6}")),
                    ("new_recall_k_efk", format!("{newk:.6}")),
                ];
                if label == "build-time" {
                    f.push(("drift_ratio", format!("{:.4}", drift.ratio())));
                }
                if let Some(t) = t {
                    f.push(("retrain_s", format!("{t:.3}")));
                }
                trial(&f);
            }
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if let Some(mode) = &cli.memory_child {
        return memory::child(&cli, mode);
    }
    let data = match cli.synthetic {
        Some(n) => synthetic(n, cli.queries),
        None => load(&cli)?,
    };
    let quantizations = cli
        .quantization
        .iter()
        .map(|s| parse_quantization(s))
        .collect::<Result<Vec<_>>>()?;
    if cli.diagnose {
        return diagnose(&cli, &data);
    }
    let n = data.items.len() / data.dim;
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    println!(
        "{} items x {} dims, {} queries ({}), metric = cosine",
        n,
        data.dim,
        data.queries.len() / data.dim,
        if cli.synthetic.is_some() {
            "synthetic clustered unit vectors"
        } else {
            "user-tower outputs"
        }
    );

    let (index, build_time) = build(&data, &cli, cli.m, 0)?;
    let stats = index.stats();
    println!(
        "build: M={} ef_construction={} keep_pruned={} repair={} min_in_degree={} on {} threads: {:.2} s; layers {}; mean base-layer degree {:.1}; \
         unreachable from entry {}; vectors {:.1} MB + graph {:.1} MB",
        cli.m,
        cli.ef_construction,
        cli.keep_pruned,
        cli.repair,
        cli.min_in_degree,
        threads,
        build_time.as_secs_f64(),
        stats.max_level + 1,
        stats.mean_degree_layer0,
        stats.unreachable_layer0,
        stats.vector_bytes as f64 / 1e6,
        stats.graph_bytes as f64 / 1e6,
    );
    if cli.serial_build {
        let (_, t) = build(&data, &cli, cli.m, 1)?;
        println!(
            "build on 1 thread: {:.2} s ({:.1}x slower)",
            t.as_secs_f64(),
            t.as_secs_f64() / build_time.as_secs_f64()
        );
    }

    let kmax = cli.candidates.max(10);
    let truth = ground_truth(&data, kmax);
    if !cli.memory_modes.is_empty() {
        return memory::parent(&cli, &data, index, &truth);
    }

    for &q in &quantizations {
        let start = Instant::now();
        let index = index
            .clone()
            .with_quantization_seed(q, build_seed(cli.seed))?;
        let encode = start.elapsed();
        let s = index.stats();
        let per_item = |bytes: usize| bytes as f64 / n as f64;
        println!(
            "\n=== walk on {q:?}: codes {:.1} MB ({:.0} B/item), codebook {:.1} KB, trained+encoded in {:.2} s; \
             walk working set {:.0} B/item (graph {:.0} + {}), resident {:.0} B/item (f32 {:.0} + graph + codes)",
            s.code_bytes as f64 / 1e6,
            per_item(s.code_bytes),
            s.codebook_bytes as f64 / 1e3,
            encode.as_secs_f64(),
            per_item(
                s.graph_bytes
                    + if q == Quantization::None {
                        s.vector_bytes
                    } else {
                        s.code_bytes
                    }
            ),
            per_item(s.graph_bytes),
            if q == Quantization::None {
                "f32 vectors"
            } else {
                "codes"
            },
            per_item(s.vector_bytes + s.graph_bytes + s.code_bytes),
            per_item(s.vector_bytes),
        );

        let codec = format!("{q:?}").replace(' ', "");
        let emit = |k: usize, ef: usize, r: &Row| {
            let mut f = vec![
                ("section", "quantization".to_owned()),
                ("codec", codec.clone()),
                ("k", k.to_string()),
                ("ef", ef.to_string()),
            ];
            f.extend(row_fields(r));
            trial(&f);
        };
        let mut rows = Vec::new();
        for &ef in &cli.ef {
            let r = measure(&index, &data, &truth, 10, ef);
            emit(10, ef, &r);
            rows.push((ef.to_string(), r));
        }
        if q == Quantization::None {
            rows.push(("exact (scan)".into(), brute_force_latency(&data, 10)));
        }
        print_table(&format!("k = 10, single thread, {q:?}:"), 10, &rows);

        let k = cli.candidates;
        let mut rows = Vec::new();
        for &ef in &cli.serving_ef {
            let ef = ef.max(k);
            let r = measure(&index, &data, &truth, k, ef);
            emit(k, ef, &r);
            rows.push((ef.to_string(), r));
        }
        if q == Quantization::None {
            rows.push(("exact (scan)".into(), brute_force_latency(&data, k)));
        }
        print_table(
            &format!("k = {k} (serving candidate set), single thread, {q:?}:"),
            k,
            &rows,
        );
    }

    if !cli.delete_fractions.is_empty() {
        delete_bench(&index, &data, &cli)?;
    }
    if cli.drift.is_some() {
        drift_bench(&index, &data, &cli, &quantizations)?;
    }

    if !cli.m_sweep.is_empty() {
        println!(
            "\nM sweep (ef_construction={}, k=10, ef_search=64):",
            cli.ef_construction
        );
        println!(
            "| {:>3} | {:>13} | {:>13} | {:>11} | {:>9} | {:>9} |",
            "M", "build (s)", "graph (MB)", "unreachable", "recall@10", "p50 (µs)"
        );
        println!(
            "|{:->5}|{:->15}|{:->15}|{:->13}|{:->11}|{:->11}|",
            ":", ":", ":", ":", ":", ":"
        );
        for &m in &cli.m_sweep {
            let (idx, t) = build(&data, &cli, m, 0)?;
            let s = idx.stats();
            let r = measure(&idx, &data, &truth, 10, 64);
            println!(
                "| {:>3} | {:>13.2} | {:>13.1} | {:>11} | {:>9.4} | {:>9.1} |",
                m,
                t.as_secs_f64(),
                s.graph_bytes as f64 / 1e6,
                s.unreachable_layer0,
                r.recall,
                r.p50_us
            );
        }
    }
    Ok(())
}

/// Reading a vector file past the operating system's page cache, without
/// root: on macOS, `F_NOCACHE` on the file descriptor (set on the copy's
/// writer too, so its pages are not left cached by the write). Elsewhere
/// the cold modes are refused.
mod uncached {
    use std::path::Path;

    use anyhow::Result;
    use rankd_hnsw::VectorFile;

    #[cfg(target_vendor = "apple")]
    pub fn write_copy(from: &Path, to: &Path) -> Result<()> {
        use std::io::Write;
        let bytes = std::fs::read(from)?;
        let _ = std::fs::remove_file(to);
        let mut f = std::fs::File::create(to)?;
        rustix::fs::fcntl_nocache(&f, true)?;
        f.write_all(&bytes)?;
        f.sync_all()?;
        Ok(())
    }

    #[cfg(target_vendor = "apple")]
    pub fn open(path: &Path) -> Result<VectorFile> {
        let f = std::fs::File::open(path)?;
        rustix::fs::fcntl_nocache(&f, true)?;
        Ok(VectorFile::from_file(f)?)
    }

    #[cfg(not(target_vendor = "apple"))]
    pub fn write_copy(_: &Path, _: &Path) -> Result<()> {
        anyhow::bail!("the -cold memory modes need macOS (F_NOCACHE); not implemented here")
    }

    #[cfg(not(target_vendor = "apple"))]
    pub fn open(_: &Path) -> Result<VectorFile> {
        anyhow::bail!("the -cold memory modes need macOS (F_NOCACHE); not implemented here")
    }
}

/// `--memory-modes`: each storage mode measured in its own process.
mod memory {
    use std::io::{BufReader, BufWriter, Read, Write};
    use std::path::Path;
    use std::process::Command;
    use std::sync::atomic::Ordering;
    use std::time::Instant;

    use anyhow::{Context, Result, bail};
    use rankd_hnsw::{
        CodeIndex, CodeSearchScratch, Hnsw, Neighbor, Quantization, Rerank, VectorFile, recall_at_k,
    };

    use super::{Cli, Data, Row, parse_quantization, percentile};

    fn codec_name(q: Quantization) -> String {
        match q {
            Quantization::None => "f32".into(),
            Quantization::Sq8 => "sq8".into(),
            Quantization::Pq { subspaces } => format!("pq{subspaces}"),
            Quantization::Opq { subspaces } => format!("opq{subspaces}"),
        }
    }

    /// Resident set size of this process in bytes, from `ps`.
    fn rss_bytes() -> Result<u64> {
        let out = Command::new("ps")
            .args(["-o", "rss=", "-p", &std::process::id().to_string()])
            .output()
            .context("running ps")?;
        let kb: u64 = String::from_utf8_lossy(&out.stdout)
            .trim()
            .parse()
            .context("parsing ps output")?;
        Ok(kb * 1024)
    }

    pub fn parent(cli: &Cli, data: &Data, index: Hnsw, truth: &[Vec<Neighbor>]) -> Result<()> {
        let dir = &cli.memory_dir;
        std::fs::create_dir_all(dir)?;
        let mut codecs: Vec<Quantization> = Vec::new();
        for mode in &cli.memory_modes {
            let codec = parse_quantization(mode.split('-').next().unwrap_or(""))?;
            if codec != Quantization::None && !codecs.contains(&codec) {
                codecs.push(codec);
            }
        }
        let start = Instant::now();
        index.write_vector_file(&dir.join("vectors.bin"))?;
        if cli.memory_modes.iter().any(|m| m.ends_with("-cold")) {
            super::uncached::write_copy(&dir.join("vectors.bin"), &dir.join("vectors-cold.bin"))?;
        }
        let write = |idx: &Hnsw, name: &str| -> Result<()> {
            let mut w = BufWriter::new(std::fs::File::create(dir.join(name))?);
            idx.write_to(&mut w)?;
            w.flush()?;
            Ok(())
        };
        write(&index, "index-f32.bin")?;
        for &q in &codecs {
            let idx = index
                .clone()
                .with_quantization_seed(q, super::build_seed(cli.seed))?;
            write(&idx, &format!("index-{}.bin", codec_name(q)))?;
        }
        // Queries and exact neighbours (ids and distances).
        let mut w = BufWriter::new(std::fs::File::create(dir.join("queries.bin"))?);
        let nq = truth.len();
        let k = truth[0].len();
        for x in [nq, data.dim, k] {
            w.write_all(&(x as u64).to_le_bytes())?;
        }
        for x in &data.queries {
            w.write_all(&x.to_le_bytes())?;
        }
        for row in truth {
            for n in row {
                w.write_all(&n.id.to_le_bytes())?;
                w.write_all(&n.distance.to_le_bytes())?;
            }
        }
        w.flush()?;
        drop(w);
        println!(
            "memory bench files written to {} in {:.1} s",
            dir.display(),
            start.elapsed().as_secs_f64()
        );
        let exe = std::env::current_exe()?;
        let ef = cli
            .ef
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let sef = cli
            .serving_ef
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",");
        for mode in &cli.memory_modes {
            let status = Command::new(&exe)
                .arg("--memory-child")
                .arg(mode)
                .arg("--memory-dir")
                .arg(dir)
                .args(["--ef", &ef, "--serving-ef", &sef])
                .args(["--candidates", &cli.candidates.to_string()])
                .status()?;
            if !status.success() {
                bail!("memory mode {mode} failed");
            }
        }
        Ok(())
    }

    struct Queries {
        dim: usize,
        queries: Vec<f32>,
        truth: Vec<Vec<Neighbor>>,
    }

    fn read_queries(path: &Path) -> Result<Queries> {
        let mut bytes = Vec::new();
        BufReader::new(std::fs::File::open(path)?).read_to_end(&mut bytes)?;
        let u64_at = |i: usize| u64::from_le_bytes(bytes[i * 8..i * 8 + 8].try_into().unwrap());
        let (nq, dim, k) = (u64_at(0) as usize, u64_at(1) as usize, u64_at(2) as usize);
        let mut words = bytes[24..].as_chunks::<4>().0.iter();
        let queries: Vec<f32> = words
            .by_ref()
            .take(nq * dim)
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let truth = (0..nq)
            .map(|_| {
                (0..k)
                    .map(|_| Neighbor {
                        id: u32::from_le_bytes(*words.next().unwrap()),
                        distance: f32::from_le_bytes(*words.next().unwrap()),
                    })
                    .collect()
            })
            .collect();
        Ok(Queries {
            dim,
            queries,
            truth,
        })
    }

    enum Loaded {
        Resident(Hnsw),
        Codes(CodeIndex),
    }

    pub fn child(cli: &Cli, mode: &str) -> Result<()> {
        let dir = &cli.memory_dir;
        let (codec_s, store) = mode.split_once('-').unwrap_or((mode, "resident"));
        let codec = parse_quantization(codec_s)?;
        let q = read_queries(&dir.join("queries.bin"))?;
        let rss_before = rss_bytes()?;
        let start = Instant::now();
        let file = if codec == Quantization::None {
            "index-f32.bin".to_owned()
        } else {
            format!("index-{}.bin", codec_name(codec))
        };
        let mut reader = BufReader::new(std::fs::File::open(dir.join(file))?);
        let k_serving = cli.candidates;
        // Code modes never allocate the f32 vectors: the loader skips them.
        // Re-score depth for `disk<r>`, as a multiple of k (0: whole beam).
        let (loaded, depth_mult) = match store {
            "resident" => (Loaded::Resident(Hnsw::read_from(&mut reader)?), 0),
            "codes" => (
                Loaded::Codes(CodeIndex::read_from(&mut reader, Rerank::None)?),
                0,
            ),
            s if s.starts_with("disk") => {
                let (s, cold) = match s.strip_suffix("-cold") {
                    Some(s) => (s, true),
                    None => (s, false),
                };
                let mult: usize = if s == "disk" { 0 } else { s[4..].parse()? };
                let vectors = if cold {
                    super::uncached::open(&dir.join("vectors-cold.bin"))?
                } else {
                    VectorFile::open(&dir.join("vectors.bin"))?
                };
                let rerank = Rerank::File {
                    vectors,
                    depth: usize::MAX,
                };
                (
                    Loaded::Codes(CodeIndex::read_from(&mut reader, rerank)?),
                    mult,
                )
            }
            _ => bail!("unknown storage {store:?}"),
        };
        drop(reader);
        let n = match &loaded {
            Loaded::Resident(h) => h.len(),
            Loaded::Codes(c) => c.len(),
        };
        let load_s = start.elapsed().as_secs_f64();
        let rss_loaded = rss_bytes()?;
        // Exact distances of returned ids, for recall when the search
        // returns code distances (read outside the timed region).
        let eval = VectorFile::open(&dir.join("vectors.bin"))?;
        if let Loaded::Resident(h) = &loaded {
            anyhow::ensure!(
                (0..n as u32).all(|i| h.label(i) == i),
                "the memory bench needs a freshly built index"
            );
        }
        let mut tables = Vec::new();
        for (k, efs) in [(10usize, &cli.ef), (k_serving, &cli.serving_ef)] {
            let mut rows = Vec::new();
            for &ef in efs {
                let ef = ef.max(k);
                let depth = if depth_mult == 0 {
                    ef
                } else {
                    (depth_mult * k).min(ef)
                };
                let r = measure(&loaded, &q, &eval, k, ef, depth)?;
                rows.push((ef, depth, r));
            }
            tables.push((k, rows));
        }
        let rss_after = rss_bytes()?;
        // After the RSS readings: `stats` walks the graph and allocates.
        let accounted = match &loaded {
            Loaded::Resident(h) => {
                let s = h.stats();
                s.vector_bytes + s.graph_bytes + s.code_bytes + s.codebook_bytes
            }
            Loaded::Codes(c) => c.resident_bytes().total(),
        };
        println!(
            "\n=== {mode}: {n} items; load {load_s:.2} s; accounted {:.1} MB ({:.0} B/item); \
             RSS {:.1} MB before load, {:.1} MB after (+{:.1} MB, {:.0} B/item)",
            accounted as f64 / 1e6,
            accounted as f64 / n as f64,
            rss_before as f64 / 1e6,
            rss_loaded as f64 / 1e6,
            (rss_loaded as f64 - rss_before as f64) / 1e6,
            (rss_loaded as f64 - rss_before as f64) / n as f64,
        );
        for (k, rows) in tables {
            println!(
                "| {:>4} | {:>5} | {:>11} | {:>8} | {:>8} | {:>14} |",
                "ef",
                "depth",
                format!("recall@{k}"),
                "p50 µs",
                "p99 µs",
                "reads/query"
            );
            println!(
                "|{:->6}|{:->7}|{:->13}|{:->10}|{:->10}|{:->16}|",
                ":", ":", ":", ":", ":", ":"
            );
            for (ef, depth, (r, reads)) in rows {
                let mut f = vec![
                    ("section", "memory".to_owned()),
                    ("mode", mode.to_owned()),
                    ("k", k.to_string()),
                    ("ef", ef.to_string()),
                    ("depth", depth.to_string()),
                ];
                f.extend(super::row_fields(&r));
                f.push(("reads", format!("{reads:.1}")));
                f.push((
                    "rss_mb",
                    format!("{:.2}", (rss_loaded as f64 - rss_before as f64) / 1e6),
                ));
                f.push(("accounted_mb", format!("{:.2}", accounted as f64 / 1e6)));
                super::trial(&f);
                println!(
                    "| {:>4} | {:>5} | {:>11.4} | {:>8.1} | {:>8.1} | {:>14.1} |",
                    ef, depth, r.recall, r.p50_us, r.p99_us, reads
                );
            }
        }
        println!(
            "RSS after the queries: {:.1} MB (+{:.1} MB over before load)",
            rss_after as f64 / 1e6,
            (rss_after as f64 - rss_before as f64) / 1e6
        );
        Ok(())
    }

    fn qrow(q: &Queries, i: usize) -> &[f32] {
        &q.queries[i * q.dim..(i + 1) * q.dim]
    }

    /// Single-threaded latency and recall@k; also the vector-file rows read
    /// per query.
    fn measure(
        loaded: &Loaded,
        q: &Queries,
        eval: &VectorFile,
        k: usize,
        ef: usize,
        depth: usize,
    ) -> Result<(Row, f64)> {
        let mut scratch = rankd_hnsw::SearchScratch::new();
        let mut cscratch = CodeSearchScratch::default();
        let mut out = Vec::with_capacity(ef);
        let mut search = |query: &[f32], out: &mut Vec<Neighbor>| -> Result<()> {
            match loaded {
                Loaded::Resident(h) => {
                    h.search_with(query, k, ef, &|_| true, &mut scratch, out);
                    Ok(())
                }
                Loaded::Codes(c) => {
                    Ok(c.search_with_depth(query, k, ef, depth, &mut cscratch, out)?)
                }
            }
        };
        let nq = q.truth.len();
        for i in 0..nq.min(200) {
            search(qrow(q, i), &mut out)?;
        }

        let reads_before = file_reads(loaded);
        let mut lat = Vec::with_capacity(nq);
        let mut results = Vec::with_capacity(nq);
        for i in 0..nq {
            let start = Instant::now();
            search(qrow(q, i), &mut out)?;
            lat.push(start.elapsed().as_secs_f64() * 1e6);
            results.push(out.clone());
        }
        let reads = (file_reads(loaded) - reads_before) as f64 / nq as f64;
        // Recall on exact distances of the returned ids.
        let mut row = vec![0.0f32; q.dim];
        let mut bytes = Vec::new();
        let mut recall = 0.0;
        for (i, res) in results.iter_mut().enumerate() {
            for nb in res.iter_mut() {
                eval.read_row(nb.id as usize, &mut bytes, &mut row)?;
                nb.distance = 1.0 - rankd_hnsw::dot(qrow(q, i), &row);
            }
            recall += recall_at_k(res, &q.truth[i][..k]);
        }
        let mean_us = lat.iter().sum::<f64>() / lat.len() as f64;
        lat.sort_by(f64::total_cmp);
        Ok((
            Row {
                recall: recall / nq as f64,
                p50_us: percentile(&lat, 0.5),
                p99_us: percentile(&lat, 0.99),
                mean_us,
            },
            reads,
        ))
    }

    fn file_reads(loaded: &Loaded) -> u64 {
        match loaded {
            Loaded::Codes(c) => match c.rerank() {
                Rerank::File { vectors, .. } => vectors.reads.load(Ordering::Relaxed),
                Rerank::None => 0,
            },
            Loaded::Resident(_) => 0,
        }
    }
}
