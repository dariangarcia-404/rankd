//! The demo engine: the serving pipeline of `rankd::pipeline` (query, HNSW
//! retrieval, feature join, batched DLRM ranking, MMR), on one thread and
//! without the live catalog, built from the packed catalogue in
//! `demo/data/` instead of an artifacts directory.
//!
//! Every stage calls the same library code as the server: `rankd_hnsw::Hnsw`
//! for retrieval (and `search_traced` for the animation), `rankd::model` for
//! the user tower and ranker, `rankd::mmr` for re-ranking. What differs is
//! the input: a visitor can describe themselves by topics and seed items,
//! and the ranker then sees a "visitor" user row (the mean of the trained
//! users), the way the server scores items it was not trained on.

use rankd::artifacts::{Manifest, TensorFile};
use rankd::mmr::{mmr, top_k_indices};
use rankd::model::{Ranker, RankerBatch, RankerScratch, UserTower};
use rankd_hnsw::{
    Hnsw, HnswParams, Metric, Neighbor, Quantization, SearchScratch, exact_search, recall_at_k,
};
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};

use crate::clock::now_ms;

/// Weight of a topic's mean item embedding added to its users' mean
/// tower output, and of a seed item's own embedding added to its topic's.
/// Both keep a picked interest near its items while the query stays in the
/// user tower's range (cosine to the best items about 0.3 to 0.5, against
/// 0.2 to 0.3 for real users; an item embedding alone would give about 0.9,
/// far outside what the ranker saw in training).
const TOPIC_ITEM_PULL: f32 = 0.5;
const SEED_ITEM_PULL: f32 = 1.0;

/// Pool the MMR step re-ranks, as the server's default `rerank_pool`.
const RERANK_POOL: usize = 100;

#[derive(Debug)]
pub struct DemoError(pub String);

impl std::fmt::Display for DemoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for DemoError {}

fn err(e: impl std::fmt::Display) -> DemoError {
    DemoError(e.to_string())
}

/// What a visitor asks for.
#[derive(Debug, Clone, Deserialize)]
pub struct Request {
    /// A sample user's row (1..); the query then comes from the user tower.
    #[serde(default)]
    pub user: Option<u32>,
    /// Topic ids and seed item ids whose embeddings are averaged into the
    /// query when no user is given. Seed items are excluded from results.
    #[serde(default)]
    pub topics: Vec<u32>,
    #[serde(default)]
    pub seeds: Vec<u32>,
    pub k: usize,
    pub candidates: usize,
    pub ef: usize,
    #[serde(default)]
    pub quantized: bool,
    pub diversity: f32,
    /// Record the graph walk (see [`Engine::trace`]).
    #[serde(default)]
    pub trace: bool,
    /// Wall-clock budget per stage for the timing loop, in ms.
    #[serde(default = "default_budget")]
    pub budget_ms: f64,
}

fn default_budget() -> f64 {
    3.0
}

#[derive(Debug, Clone, Serialize)]
pub struct Item {
    pub id: u32,
    pub category: u32,
    /// Ranker click probability.
    pub score: f32,
    /// Cosine similarity to the query.
    pub retrieval: f32,
    pub log_popularity: f32,
    pub age: f32,
}

/// Mean time per stage in µs, and the repetitions it was averaged over.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Timings {
    pub query: f64,
    pub retrieve: f64,
    pub features: f64,
    pub rank: f64,
    pub rerank: f64,
    pub total: f64,
    /// Exact scan of the whole catalogue for the same candidates.
    pub exact: f64,
    pub reps: [u32; 6],
}

#[derive(Debug, Clone, Serialize)]
pub struct Response {
    pub items: Vec<Item>,
    /// Retrieved candidate ids, best first.
    pub candidates: Vec<u32>,
    pub timings_us: Timings,
    /// Recall of the retrieved candidates against an exact scan
    /// (ann-benchmarks definition: hits within the true k-th distance).
    pub recall: f64,
    /// Effective beam: `max(ef, candidates)`, as in the server.
    pub ef: usize,
    pub quantized: bool,
    /// Nodes whose distance the walk computed, and adjacency lists read
    /// (only when traced).
    pub evaluated: usize,
    pub expansions: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct BuildReport {
    pub items: usize,
    pub dim: usize,
    pub m: usize,
    pub ef_construction: usize,
    pub build_ms: f64,
    pub quantize_ms: f64,
    pub max_level: usize,
    pub nodes_per_level: Vec<usize>,
    pub mean_degree_layer0: f64,
    pub unreachable_layer0: usize,
    pub vector_bytes: usize,
    pub graph_bytes: usize,
    pub code_bytes: usize,
}

/// Everything decoded from the catalogue, plus the indexes once built.
#[derive(Debug)]
pub struct Engine {
    pub n: usize,
    pub dim: usize,
    pub vectors: Vec<f32>,
    pub xy: Vec<u16>,
    pub category: Vec<u32>,
    pub log_popularity: Vec<f32>,
    pub age: Vec<f32>,
    user_segment: Vec<u32>,
    user_activity: Vec<f32>,
    ranker: Ranker,
    tower: UserTower,
    /// Per-topic query vectors (see `from_bundle`).
    topics: Vec<f32>,
    /// Per-topic mean user-tower output.
    user_centroids: Vec<f32>,
    n_topics: usize,
    pub demo_json: String,
    index: Option<Hnsw>,
    index_sq8: Option<Hnsw>,
    s: Scratch,
    trace: Vec<u32>,
}

#[derive(Debug, Default)]
struct Scratch {
    query: Vec<f32>,
    search: SearchScratch,
    hits: Vec<Neighbor>,
    dense: Vec<f32>,
    item_ids: Vec<u32>,
    user_ids: Vec<u32>,
    segments: Vec<u32>,
    categories: Vec<u32>,
    ranker: RankerScratch,
    logits: Vec<f32>,
    relevance: Vec<f32>,
    picked: Vec<usize>,
}

fn tensor<'a>(
    st: &'a SafeTensors<'_>,
    name: &str,
    dtype: Dtype,
) -> Result<TensorView<'a>, DemoError> {
    let t = st.tensor(name).map_err(|e| err(format!("{name}: {e}")))?;
    if t.dtype() != dtype {
        return Err(err(format!(
            "{name}: dtype {:?}, expected {dtype:?}",
            t.dtype()
        )));
    }
    Ok(t)
}

fn f32s(st: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>, DemoError> {
    let t = tensor(st, name, Dtype::F32)?;
    Ok(t.data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| f32::from_le_bytes(*w))
        .collect())
}

fn i8s(st: &SafeTensors<'_>, name: &str) -> Result<(Vec<i8>, Vec<usize>), DemoError> {
    let t = tensor(st, name, Dtype::I8)?;
    Ok((
        t.data().iter().map(|&b| b as i8).collect(),
        t.shape().to_vec(),
    ))
}

/// Re-packs `prefix.*` tensors as an f32 safetensors file, for the model
/// loaders (which check every name, dtype and shape against the manifest).
fn sub_file(
    st: &SafeTensors<'_>,
    prefix: &str,
    extra: Vec<(String, Vec<usize>, Vec<f32>)>,
) -> Result<TensorFile, DemoError> {
    let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    for (name, view) in st.tensors() {
        if let Some(rest) = name.strip_prefix(prefix)
            && view.dtype() == Dtype::F32
        {
            owned.push((rest.to_owned(), view.shape().to_vec(), view.data().to_vec()));
        }
    }
    for (name, shape, data) in extra {
        owned.push((
            name,
            shape,
            data.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ));
    }
    let views = owned
        .iter()
        .map(|(n, shape, data)| {
            Ok((
                n.clone(),
                TensorView::new(Dtype::F32, shape.clone(), data).map_err(err)?,
            ))
        })
        .collect::<Result<Vec<_>, DemoError>>()?;
    let bytes = safetensors::serialize(views, None).map_err(err)?;
    TensorFile::parse(prefix, &bytes).map_err(err)
}

/// Runs `f` repeatedly until `budget_ms` has passed (at least once) and
/// returns the mean time per call in µs and the number of calls. Browsers
/// coarsen `performance.now()` to between 5 µs and 1 ms, so single stages
/// of a few µs can only be measured as an average over many calls.
fn time_us(budget_ms: f64, mut f: impl FnMut()) -> (f64, u32) {
    let start = now_ms();
    let mut reps = 0u32;
    let mut batch = 1u32;
    loop {
        for _ in 0..batch {
            f();
        }
        reps += batch;
        let elapsed = now_ms() - start;
        if elapsed >= budget_ms || reps >= 1 << 20 {
            return (elapsed * 1000.0 / f64::from(reps), reps);
        }
        batch = batch.saturating_mul(2);
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl Engine {
    /// Decodes a catalogue written by `demo/tools/make_catalog.py`. `limit`
    /// keeps only the first items (for tests).
    pub fn from_bundle(bytes: &[u8], limit: Option<usize>) -> Result<Self, DemoError> {
        let (_, meta) = SafeTensors::read_metadata(bytes).map_err(err)?;
        let info = meta.metadata().clone().unwrap_or_default();
        let mut manifest: Manifest = serde_json::from_str(
            info.get("manifest")
                .ok_or_else(|| err("catalogue has no manifest"))?,
        )
        .map_err(err)?;
        let demo_json = info.get("demo").cloned().unwrap_or_else(|| "{}".into());
        let st = SafeTensors::deserialize(bytes).map_err(err)?;

        let dim = manifest.item_embeddings.dim;
        let (emb_q, shape) = i8s(&st, "items.embedding_q")?;
        let scale = f32s(&st, "items.embedding_scale")?;
        if shape.len() != 2 || shape[1] != dim || scale.len() != dim {
            return Err(err(format!(
                "embedding shape {shape:?}, expected [n, {dim}]"
            )));
        }
        let n = limit.map_or(shape[0], |l| l.min(shape[0]));
        let mut vectors: Vec<f32> = emb_q[..n * dim]
            .iter()
            .enumerate()
            .map(|(i, &q)| f32::from(q) * scale[i % dim])
            .collect();
        for row in vectors.chunks_exact_mut(dim) {
            rankd_hnsw::normalize(row);
        }
        let xy_view = tensor(&st, "items.xy", Dtype::U16)?;
        let xy: Vec<u16> = xy_view.data().as_chunks::<2>().0[..n * 2]
            .iter()
            .map(|w| u16::from_le_bytes(*w))
            .collect();
        let category: Vec<u32> = tensor(&st, "items.category", Dtype::U8)?.data()[..n]
            .iter()
            .map(|&c| u32::from(c))
            .collect();
        let mut log_popularity = f32s(&st, "items.log_popularity")?;
        let mut age = f32s(&st, "items.age")?;
        log_popularity.truncate(n);
        age.truncate(n);
        let user_segment: Vec<u32> = tensor(&st, "users.segment", Dtype::I32)?
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| i32::from_le_bytes(*w) as u32)
            .collect();
        let user_activity = f32s(&st, "users.log_activity")?;

        // The ranker's item table, int8 with one scale per row.
        let (item_q, item_shape) = i8s(&st, "ranker.item_id.weight_q")?;
        let item_scale = f32s(&st, "ranker.item_id.scale")?;
        let d = manifest.ranker.emb_dim;
        let item_table: Vec<f32> = item_q[..n * d]
            .iter()
            .enumerate()
            .map(|(i, &q)| f32::from(q) * item_scale[i / d])
            .collect();
        if item_shape.get(1) != Some(&d) {
            return Err(err("ranker item table shape"));
        }
        manifest.n_items = n;
        let ranker = Ranker::from_tensors(
            sub_file(
                &st,
                "ranker.",
                vec![("item_id.weight".into(), vec![n, d], item_table)],
            )?,
            &manifest,
        )
        .map_err(err)?;
        let tower = UserTower::from_tensors(sub_file(&st, "user_tower.", Vec::new())?, &manifest)
            .map_err(err)?;

        // Queries from picked topics live in the user tower's space: per
        // topic, the mean tower output of the users most drawn to it
        // (computed offline), pulled toward the topic's items.
        let n_topics = manifest.n_categories;
        let user_centroids = f32s(&st, "topics.user_centroid")?;
        if user_centroids.len() != n_topics * dim {
            return Err(err("topics.user_centroid shape"));
        }
        let mut item_centroids = vec![0.0f32; n_topics * dim];
        for (row, &c) in vectors.chunks_exact(dim).zip(&category) {
            for (t, v) in item_centroids[c as usize * dim..(c as usize + 1) * dim]
                .iter_mut()
                .zip(row)
            {
                *t += v;
            }
        }
        let mut topics = user_centroids.clone();
        for (q, c) in topics
            .chunks_exact_mut(dim)
            .zip(item_centroids.chunks_exact_mut(dim))
        {
            if c.iter().any(|&v| v != 0.0) {
                rankd_hnsw::normalize(c);
            }
            for (a, b) in q.iter_mut().zip(c.iter()) {
                *a += TOPIC_ITEM_PULL * b;
            }
            rankd_hnsw::normalize(q);
        }

        Ok(Self {
            n,
            dim,
            vectors,
            xy,
            category,
            log_popularity,
            age,
            user_segment,
            user_activity,
            ranker,
            tower,
            topics,
            user_centroids,
            n_topics,
            demo_json,
            index: None,
            index_sq8: None,
            s: Scratch::default(),
            trace: Vec::new(),
        })
    }

    /// Builds the f32 index (one thread, deterministic) and an SQ8 copy that
    /// shares its graph.
    pub fn build_index(
        &mut self,
        m: usize,
        ef_construction: usize,
    ) -> Result<BuildReport, DemoError> {
        let params = HnswParams {
            m,
            ef_construction,
            metric: Metric::InnerProduct,
            threads: 1,
            ..HnswParams::default()
        };
        let t0 = now_ms();
        let index = Hnsw::build(self.vectors.clone(), self.dim, &params).map_err(err)?;
        let t1 = now_ms();
        let sq8 = index
            .clone()
            .with_quantization(Quantization::Sq8)
            .map_err(err)?;
        let t2 = now_ms();
        let stats = index.stats();
        let report = BuildReport {
            items: self.n,
            dim: self.dim,
            m,
            ef_construction,
            build_ms: t1 - t0,
            quantize_ms: t2 - t1,
            max_level: stats.max_level,
            nodes_per_level: stats.nodes_per_level,
            mean_degree_layer0: stats.mean_degree_layer0,
            unreachable_layer0: stats.unreachable_layer0,
            vector_bytes: stats.vector_bytes,
            graph_bytes: stats.graph_bytes,
            code_bytes: sq8.stats().code_bytes,
        };
        self.index = Some(index);
        self.index_sq8 = Some(sq8);
        Ok(report)
    }

    /// Highest layer of every node (empty before the index is built).
    #[must_use]
    pub fn levels(&self) -> Vec<u8> {
        self.index.as_ref().map_or_else(Vec::new, |ix| {
            (0..self.n as u32)
                .map(|i| ix.node_level(i).unwrap_or(0) as u8)
                .collect()
        })
    }

    /// The last traced walk, packed for JS as `[entry, steps, then per step:
    /// level, node, n, n evaluated ids]`.
    #[must_use]
    pub fn trace(&self) -> &[u32] {
        &self.trace
    }

    pub fn recommend(&mut self, req: &Request) -> Result<Response, DemoError> {
        let index = match (&self.index, &self.index_sq8, req.quantized) {
            (Some(ix), _, false) | (_, Some(ix), true) => ix,
            _ => return Err(err("index not built")),
        };
        if req.k == 0 || req.k > req.candidates || req.candidates > 1000 {
            return Err(err("need 0 < k <= candidates <= 1000"));
        }
        if !(0.0..=1.0).contains(&req.diversity) {
            return Err(err("diversity must be in [0, 1]"));
        }
        let user = req.user.unwrap_or(0);
        if user as usize >= self.user_segment.len() {
            return Err(err("unknown user"));
        }
        if req.user.is_none() && req.topics.is_empty() && req.seeds.is_empty() {
            return Err(err("pick a topic, an item or a user"));
        }
        if req.topics.iter().any(|&t| t as usize >= self.n_topics)
            || req.seeds.iter().any(|&i| i as usize >= self.n)
        {
            return Err(err("topic or item out of range"));
        }
        let budget = req.budget_ms.clamp(0.0, 50.0);
        let (dim, vectors) = (self.dim, &self.vectors);
        let s = &mut self.s;
        let mut t = Timings::default();

        // 1. Query: the user tower, or the mean of the picked interests.
        let segment = self.user_segment[user as usize];
        let tower = &self.tower;
        let topics = &self.topics;
        let users = &self.user_centroids;
        let category = &self.category;
        let mut query = std::mem::take(&mut s.query);
        query.resize(dim, 0.0);
        let make_query = |q: &mut [f32]| {
            if req.user.is_some() {
                tower.embed(user, segment, q);
                return;
            }
            q.fill(0.0);
            let row = |i: usize| i * dim..(i + 1) * dim;
            for &c in &req.topics {
                for (a, b) in q.iter_mut().zip(&topics[row(c as usize)]) {
                    *a += b;
                }
            }
            for &i in &req.seeds {
                let u = &users[row(category[i as usize] as usize)];
                let e = &vectors[row(i as usize)];
                let norm = u
                    .iter()
                    .zip(e)
                    .map(|(a, b)| (a + SEED_ITEM_PULL * b).powi(2))
                    .sum::<f32>()
                    .sqrt()
                    .max(1e-12);
                for ((a, x), y) in q.iter_mut().zip(u).zip(e) {
                    *a += (x + SEED_ITEM_PULL * y) / norm;
                }
            }
            rankd_hnsw::normalize(q);
        };
        (t.query, t.reps[0]) = time_us(budget, || make_query(&mut query));

        // 2. Retrieval, seeds filtered inside the walk (the server's `exclude`).
        let mut exclude = req.seeds.clone();
        exclude.sort_unstable();
        let filter = |id: u32| exclude.binary_search(&id).is_err();
        let ef = req.ef.max(req.candidates);
        (t.retrieve, t.reps[1]) = time_us(budget, || {
            index.search_with(
                &query,
                req.candidates,
                ef,
                &filter,
                &mut s.search,
                &mut s.hits,
            );
        });

        // Exact scan for the same request, for recall and for comparison.
        let mut exact = Vec::new();
        (t.exact, t.reps[5]) = time_us(budget, || {
            exact = exact_search(
                vectors,
                dim,
                Metric::InnerProduct,
                &query,
                req.candidates + exclude.len(),
            );
        });
        exact.retain(|h| filter(h.id));
        exact.truncate(req.candidates);
        let recall = recall_at_k(&s.hits, &exact);

        // 3. Feature join; position fixed at the top slot, as in the server.
        let n = s.hits.len();
        let activity = self.user_activity[user as usize];
        let (cat, pop, age) = (&self.category, &self.log_popularity, &self.age);
        (t.features, t.reps[2]) = time_us(budget, || {
            s.dense.clear();
            s.item_ids.clear();
            s.categories.clear();
            for h in &s.hits {
                let i = h.id as usize;
                s.item_ids.push(h.id);
                s.categories.push(cat[i]);
                s.dense
                    .extend_from_slice(&[activity, pop[i], age[i], 1.0 - h.distance, 0.0]);
            }
            s.user_ids.clear();
            s.user_ids.resize(n, user);
            s.segments.clear();
            s.segments.resize(n, segment);
        });

        // 4. Ranking: one batched forward pass.
        let batch = RankerBatch {
            dense: &s.dense,
            user_id: &s.user_ids,
            item_id: &s.item_ids,
            user_segment: &s.segments,
            item_category: &s.categories,
        };
        let mut rank_result = Ok(());
        (t.rank, t.reps[3]) = time_us(budget, || {
            rank_result = self.ranker.forward(&batch, &mut s.ranker, &mut s.logits);
        });
        rank_result.map_err(err)?;

        // 5. MMR over the best RERANK_POOL, relevance min-max scaled.
        let lambda = 1.0 - req.diversity;
        let mut pool = Vec::new();
        (t.rerank, t.reps[4]) = time_us(budget, || {
            pool = top_k_indices(&s.logits, RERANK_POOL.max(req.k));
            s.relevance.clear();
            s.relevance
                .extend(pool.iter().map(|&p| sigmoid(s.logits[p])));
            let (lo, hi) = s
                .relevance
                .iter()
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &r| {
                    (lo.min(r), hi.max(r))
                });
            let scaled: Vec<f32> = if hi > lo {
                s.relevance.iter().map(|r| (r - lo) / (hi - lo)).collect()
            } else {
                vec![1.0; s.relevance.len()]
            };
            let ids = &s.item_ids;
            mmr(
                &scaled,
                |p| {
                    let i = ids[pool[p]] as usize;
                    &vectors[i * dim..(i + 1) * dim]
                },
                req.k,
                lambda,
                &mut s.picked,
            );
        });
        t.total = t.query + t.retrieve + t.features + t.rank + t.rerank;

        let items = s
            .picked
            .iter()
            .map(|&p| {
                let c = pool[p];
                let id = s.item_ids[c];
                Item {
                    id,
                    category: self.category[id as usize],
                    score: s.relevance[p],
                    retrieval: 1.0 - s.hits[c].distance,
                    log_popularity: self.log_popularity[id as usize],
                    age: self.age[id as usize],
                }
            })
            .collect();

        let (mut evaluated, mut expansions) = (0, 0);
        self.trace.clear();
        if req.trace {
            let (_, steps) = index.search_traced(&query, req.candidates, ef);
            self.trace.push(index.entry_point());
            self.trace.push(steps.len() as u32);
            for st in &steps {
                self.trace.push(st.level as u32);
                self.trace.push(st.node);
                self.trace.push(st.evaluated.len() as u32);
                self.trace.extend_from_slice(&st.evaluated);
                evaluated += st.evaluated.len();
            }
            expansions = steps.len();
        }
        let candidates = s.hits.iter().map(|h| h.id).collect();
        s.query = query;
        Ok(Response {
            items,
            candidates,
            timings_us: t,
            recall,
            ef,
            quantized: req.quantized,
            evaluated,
            expansions,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn catalogue() -> Vec<u8> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../demo/data/catalog.safetensors"
        );
        std::fs::read(path).expect("demo/data/catalog.safetensors (see demo/README.md)")
    }

    fn request() -> Request {
        Request {
            user: None,
            topics: vec![3],
            seeds: vec![5, 17],
            k: 10,
            candidates: 100,
            ef: 128,
            quantized: false,
            diversity: 0.2,
            trace: true,
            budget_ms: 0.0,
        }
    }

    #[test]
    fn pipeline_on_the_shipped_catalogue() {
        let mut e = Engine::from_bundle(&catalogue(), Some(4_000)).unwrap();
        assert_eq!(e.n, 4_000);
        let report = e.build_index(16, 100).unwrap();
        assert_eq!(report.unreachable_layer0, 0);

        let r = e.recommend(&request()).unwrap();
        assert_eq!(r.items.len(), 10);
        assert_eq!(r.candidates.len(), 100);
        assert!(r.recall > 0.9, "recall {}", r.recall);
        // Seeds are excluded; results are unique and come from the candidates.
        for it in &r.items {
            assert!(![5, 17].contains(&it.id));
            assert!(r.candidates.contains(&it.id));
        }
        let mut ids: Vec<u32> = r.items.iter().map(|i| i.id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), 10);
        // The trace starts at the entry point and ends on the base layer.
        let tr = e.trace();
        assert_eq!(tr[0], tr[3]);
        assert!(r.expansions > 0 && r.evaluated >= 100);

        // Without diversity, the list is the ranker's top-k by probability.
        let plain = e
            .recommend(&Request {
                diversity: 0.0,
                ..request()
            })
            .unwrap();
        assert!(plain.items.windows(2).all(|w| w[0].score >= w[1].score));

        // SQ8 walks the same graph; recall stays high with a re-score.
        let q = e
            .recommend(&Request {
                quantized: true,
                ..request()
            })
            .unwrap();
        assert!(q.recall > 0.9, "sq8 recall {}", q.recall);

        // Sample users go through the user tower.
        let u = e.recommend(&Request {
            user: Some(1),
            topics: vec![],
            seeds: vec![],
            ..request()
        });
        assert_eq!(u.unwrap().items.len(), 10);
    }

    #[test]
    fn bad_requests_are_refused() {
        let mut e = Engine::from_bundle(&catalogue(), Some(500)).unwrap();
        assert!(e.recommend(&request()).is_err(), "index not built");
        e.build_index(8, 32).unwrap();
        for bad in [
            Request {
                topics: vec![],
                seeds: vec![],
                ..request()
            },
            Request { k: 0, ..request() },
            Request {
                k: 200,
                ..request()
            },
            Request {
                diversity: 1.5,
                ..request()
            },
            Request {
                topics: vec![99],
                ..request()
            },
            Request {
                seeds: vec![500],
                ..request()
            },
            Request {
                user: Some(99),
                ..request()
            },
        ] {
            assert!(e.recommend(&bad).is_err(), "{bad:?}");
        }
    }
}
