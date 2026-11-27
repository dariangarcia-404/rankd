//! What each pipeline stage buys, scored against the synthetic generator's
//! ground truth.
//!
//! The generator knows every user's true click probability for every item
//! (`truth.safetensors`, written by `python -m rankd_train.truth`), so a list
//! can be scored by the relevance of what it contains rather than by logged
//! clicks, which mostly reflect what the logging policy happened to show.
//! For each evaluated user and each variant, the top-k list is scored by:
//!
//! * **true p**: mean true click probability (given examination) of the k
//!   items;
//! * **nDCG@k**: DCG with the true probability as gain, divided by the DCG
//!   of the best possible k items in the whole catalog;
//! * **in true top-100**: share of the k items among the user's 100 most
//!   relevant items;
//! * **categories** per list, and **intra-list cosine** (mean pairwise
//!   cosine of the item embeddings), for diversity;
//! * single-thread wall-clock latency of producing the list.
//!
//! Variants: global popularity; retrieval only (HNSW top-k by two-tower
//! cosine); retrieval of 200 then the ranker; then MMR at two diversity
//! settings; and the ranker over the whole catalog with no retrieval stage,
//! which shows what candidate generation loses.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use clap::Parser;
use rankd::model::{RankerBatch, RankerScratch};
use rankd::{Engine, EngineConfig, Request, Scratch};
use rankd_hnsw::{Neighbor, SearchScratch, dot};
use safetensors::SafeTensors;

#[derive(Parser)]
#[command(about = "Ablation of the pipeline stages against synthetic ground truth")]
struct Cli {
    #[arg(long, default_value = "artifacts")]
    artifacts: PathBuf,
    /// Ground truth; defaults to `<artifacts>/truth.safetensors`.
    #[arg(long)]
    truth: Option<PathBuf>,
    /// Users evaluated, spread evenly over the user table.
    #[arg(long, default_value_t = 2000)]
    users: usize,
    #[arg(long, default_value_t = 10)]
    k: usize,
    /// Candidates retrieved for the ranked variants.
    #[arg(long, default_value_t = 200)]
    candidates: usize,
    /// Skip the (slow) ranker-over-everything variant.
    #[arg(long)]
    no_full_rank: bool,
}

/// Ground-truth factors of the synthetic generator.
struct Truth {
    dim: usize,
    user_vec: Vec<f32>,
    item_vec: Vec<f32>,
    item_bias: Vec<f32>,
    user_activity: Vec<f32>,
    affinity: f32,
    activity: f32,
    offset: f32,
}

impl Truth {
    fn load(path: &std::path::Path, n_users: usize, n_items: usize) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| {
            format!(
                "reading {} (write it with `python -m rankd_train.truth --artifacts <dir>`)",
                path.display()
            )
        })?;
        let (_, meta) = SafeTensors::read_metadata(&bytes)?;
        let meta = meta.metadata().clone().unwrap_or_default();
        let coef = |name: &str| -> Result<f32> {
            meta.get(name)
                .with_context(|| format!("truth metadata lacks {name}"))?
                .parse::<f32>()
                .with_context(|| format!("truth metadata {name}"))
        };
        let st = SafeTensors::deserialize(&bytes)?;
        let get = |name: &str, shape: &[usize]| -> Result<Vec<f32>> {
            let t = st
                .tensor(name)
                .with_context(|| format!("truth lacks {name}"))?;
            ensure!(
                t.dtype() == safetensors::Dtype::F32 && t.shape() == shape,
                "{name}: expected f32 {shape:?}, got {:?} {:?}",
                t.dtype(),
                t.shape()
            );
            Ok(t.data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect())
        };
        let dim = st.tensor("user_vec")?.shape().get(1).copied().unwrap_or(0);
        Ok(Self {
            dim,
            user_vec: get("user_vec", &[n_users, dim])?,
            item_vec: get("item_vec", &[n_items, dim])?,
            item_bias: get("item_bias", &[n_items])?,
            user_activity: get("user_activity", &[n_users])?,
            affinity: coef("affinity")?,
            activity: coef("activity")?,
            offset: coef("offset")?,
        })
    }

    /// True click probability (given examination) of every item for `user`.
    fn probabilities(&self, user: u32, out: &mut Vec<f32>) {
        let u = &self.user_vec[user as usize * self.dim..(user as usize + 1) * self.dim];
        let constant = self.activity * self.user_activity[user as usize] + self.offset;
        out.clear();
        out.extend(
            self.item_vec
                .chunks_exact(self.dim)
                .zip(&self.item_bias)
                .map(|(v, &b)| {
                    let logit = self.affinity * dot(u, v) + b + constant;
                    1.0 / (1.0 + (-logit).exp())
                }),
        );
    }
}

/// Sums of the per-user metrics of one variant.
#[derive(Default)]
struct Totals {
    p: f64,
    ndcg: f64,
    top100: f64,
    categories: f64,
    ils: f64,
    lat_us: Vec<f64>,
}

fn dcg(gains: impl Iterator<Item = f32>) -> f64 {
    gains
        .enumerate()
        .map(|(j, g)| f64::from(g) / (j as f64 + 2.0).log2())
        .sum()
}

/// The `k` largest values of `p`, descending.
fn top_values(p: &[f32], k: usize) -> Vec<f32> {
    let mut v = p.to_vec();
    let k = k.min(v.len());
    v.select_nth_unstable_by(k.saturating_sub(1), |a, b| b.total_cmp(a));
    v.truncate(k);
    v.sort_unstable_by(|a, b| b.total_cmp(a));
    v
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    sorted[((sorted.len() as f64 - 1.0) * q).round() as usize]
}

/// Ranker logits for `user` over `items`, in chunks.
fn rank_items(engine: &Engine, user: u32, query: &[f32], items: &[u32], out: &mut Vec<f32>) {
    let f = engine.features();
    let catalog = engine.items();
    let mut scratch = RankerScratch::default();
    let mut logits = Vec::new();
    out.clear();
    for chunk in items.chunks(4096) {
        let mut dense = Vec::with_capacity(chunk.len() * 5);
        for &i in chunk {
            dense.extend_from_slice(&[
                f.user_log_activity[user as usize],
                f.item_log_popularity[i as usize],
                f.item_age[i as usize],
                dot(query, catalog.index().vector(i)),
                0.0,
            ]);
        }
        let n = chunk.len();
        let batch = RankerBatch {
            dense: &dense,
            user_id: &vec![user; n],
            item_id: chunk,
            user_segment: &vec![f.user_segment[user as usize]; n],
            item_category: &chunk
                .iter()
                .map(|&i| f.item_category[i as usize])
                .collect::<Vec<_>>(),
        };
        engine
            .ranker()
            .forward(&batch, &mut scratch, &mut logits)
            .expect("valid batch");
        out.extend_from_slice(&logits);
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let engine = Engine::load(&cli.artifacts, EngineConfig::default())
        .with_context(|| format!("loading {}", cli.artifacts.display()))?;
    let n_users = engine.n_users();
    let n_items = engine.n_items();
    let truth_path = cli
        .truth
        .clone()
        .unwrap_or_else(|| cli.artifacts.join("truth.safetensors"));
    let truth = Truth::load(&truth_path, n_users, n_items)?;
    let k = cli.k;
    let f = engine.features();

    let mut popular: Vec<u32> = (0..n_items as u32).collect();
    popular.sort_by(|&a, &b| {
        f.item_log_popularity[b as usize]
            .total_cmp(&f.item_log_popularity[a as usize])
            .then(a.cmp(&b))
    });
    popular.truncate(k);

    let mut names = vec![
        "popularity (no personalisation)".to_owned(),
        format!("retrieval only (HNSW top-{k} by cosine)"),
        format!("retrieval {} + ranker", cli.candidates),
        format!("retrieval {} + ranker + MMR 0.2 (default)", cli.candidates),
        format!("retrieval {} + ranker + MMR 0.5", cli.candidates),
    ];
    if !cli.no_full_rank {
        names.push(format!("ranker over all {n_items} items (no retrieval)"));
    }
    let mut totals: Vec<Totals> = names.iter().map(|_| Totals::default()).collect();
    let mut ideal_p = 0.0f64;

    let users: Vec<u32> = {
        let n = cli.users.min(n_users);
        (0..n).map(|j| (j * n_users / n) as u32).collect()
    };
    let catalog = engine.items();
    let started = Instant::now();

    // Produce every variant's lists, one variant at a time over all users so
    // that each is timed with warm caches (after a warm-up pass) rather
    // than after another variant has evicted them.
    let mut scratch = Scratch::default();
    let mut search = SearchScratch::new();
    let mut hits: Vec<Neighbor> = Vec::new();
    let mut logits = Vec::new();
    let all_items: Vec<u32> = (0..n_items as u32).collect();
    let mut produce = |variant: usize, user: u32| -> Result<Vec<u32>> {
        Ok(match variant {
            0 => popular.clone(),
            1 => {
                let q = engine.user_embedding(user)?;
                catalog.index().search_with(
                    &q,
                    k,
                    engine.config().default_ef_search,
                    &|_| true,
                    &mut search,
                    &mut hits,
                );
                hits.iter().map(|h| h.id).collect()
            }
            2..=4 => {
                let mut req = Request::for_user(user);
                req.k = k;
                req.candidates = cli.candidates;
                req.diversity = [0.0, 0.2, 0.5][variant - 2];
                let resp = engine.recommend(&req, &mut scratch)?;
                resp.items.iter().map(|r| r.item_id).collect()
            }
            _ => {
                let q = engine.user_embedding(user)?;
                rank_items(&engine, user, &q, &all_items, &mut logits);
                rankd::mmr::top_k_indices(&logits, k)
                    .iter()
                    .map(|&i| i as u32)
                    .collect()
            }
        })
    };
    let mut lists: Vec<Vec<Vec<u32>>> = Vec::new();
    for (variant, tot) in totals.iter_mut().enumerate() {
        let warm = if variant == 5 { 3 } else { 100 };
        for &user in users.iter().take(warm) {
            produce(variant, user)?;
        }
        let mut per_user = Vec::with_capacity(users.len());
        for &user in &users {
            let t = Instant::now();
            let list = produce(variant, user)?;
            tot.lat_us.push(t.elapsed().as_secs_f64() * 1e6);
            per_user.push(list);
        }
        lists.push(per_user);
    }

    let mut probs = Vec::new();
    for (j, &user) in users.iter().enumerate() {
        truth.probabilities(user, &mut probs);
        let best = top_values(&probs, 100);
        let ideal = dcg(best.iter().copied().take(k));
        ideal_p += best.iter().take(k).map(|&p| f64::from(p)).sum::<f64>() / k as f64;
        let top100_threshold = best[best.len() - 1];
        for (per_user, tot) in lists.iter().zip(&mut totals) {
            let list = &per_user[j];
            let gains = list.iter().map(|&i| probs[i as usize]);
            tot.p += gains.clone().map(f64::from).sum::<f64>() / list.len() as f64;
            tot.ndcg += dcg(gains) / ideal;
            tot.top100 += list
                .iter()
                .filter(|&&i| probs[i as usize] >= top100_threshold)
                .count() as f64
                / list.len() as f64;
            let mut cats: Vec<u32> = list.iter().map(|&i| f.item_category[i as usize]).collect();
            cats.sort_unstable();
            cats.dedup();
            tot.categories += cats.len() as f64;
            let (mut sim, mut pairs) = (0.0f64, 0usize);
            for (a, &x) in list.iter().enumerate() {
                for &y in &list[a + 1..] {
                    sim += f64::from(dot(catalog.index().vector(x), catalog.index().vector(y)));
                    pairs += 1;
                }
            }
            tot.ils += sim / pairs.max(1) as f64;
        }
    }

    let users = users.len();
    let n = users as f64;
    println!(
        "{users} users, k = {k}, ground truth from {}; {:.1} s",
        truth_path.display(),
        started.elapsed().as_secs_f64()
    );
    println!(
        "best possible list (top-{k} by true relevance): mean true p {:.4}",
        ideal_p / n
    );
    println!(
        "\n| variant | true p | nDCG@{k} | in true top-100 | categories | intra-list cosine | p50 µs | p99 µs |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");
    for (name, tot) in names.iter().zip(&mut totals) {
        tot.lat_us.sort_by(f64::total_cmp);
        println!(
            "| {name} | {:.4} | {:.4} | {:.3} | {:.2} | {:.3} | {:.1} | {:.1} |",
            tot.p / n,
            tot.ndcg / n,
            tot.top100 / n,
            tot.categories / n,
            tot.ils / n,
            percentile(&tot.lat_us, 0.5),
            percentile(&tot.lat_us, 0.99),
        );
    }
    Ok(())
}
