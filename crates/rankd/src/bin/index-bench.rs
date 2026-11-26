//! Recall / latency / build-cost benchmark for the HNSW index on the trained
//! item embeddings, queried with real user-tower outputs.
//!
//! Ground truth is exact brute-force search. Recall@k follows ann-benchmarks:
//! the fraction of returned items within the true k-th distance.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::Parser;
use rankd::artifacts::{Manifest, TensorFile};
use rankd::features::FeatureStore;
use rankd::model::UserTower;
use rankd_hnsw::{
    Hnsw, HnswParams, LayerConnectivity, Metric, Neighbor, SearchScratch, exact_search, recall_at_k,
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
    let mut scratch = SearchScratch::new();
    let mut out = Vec::with_capacity(k);
    // Warm caches and scratch buffers.
    for q in data.queries.chunks_exact(data.dim).take(200) {
        index.search_with(q, k, ef, &|_| true, &mut scratch, &mut out);
    }
    let mut lat = Vec::with_capacity(truth.len());
    let mut recall = 0.0;
    for (q, exact) in data.queries.chunks_exact(data.dim).zip(truth) {
        let start = Instant::now();
        index.search_with(q, k, ef, &|_| true, &mut scratch, &mut out);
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

fn main() -> Result<()> {
    let cli = Cli::parse();
    let data = load(&cli)?;
    if cli.diagnose {
        return diagnose(&cli, &data);
    }
    let n = data.items.len() / data.dim;
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    println!(
        "{} items x {} dims, {} queries (user-tower outputs), metric = cosine",
        n,
        data.dim,
        data.queries.len() / data.dim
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

    let mut rows = Vec::new();
    for &ef in &cli.ef {
        rows.push((ef.to_string(), measure(&index, &data, &truth, 10, ef)));
    }
    rows.push(("exact (scan)".into(), brute_force_latency(&data, 10)));
    print_table("k = 10, single thread:", 10, &rows);

    let k = cli.candidates;
    let mut rows = Vec::new();
    for &ef in &cli.serving_ef {
        let ef = ef.max(k);
        rows.push((ef.to_string(), measure(&index, &data, &truth, k, ef)));
    }
    rows.push(("exact (scan)".into(), brute_force_latency(&data, k)));
    print_table(
        &format!("k = {k} (serving candidate set), single thread:"),
        k,
        &rows,
    );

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
