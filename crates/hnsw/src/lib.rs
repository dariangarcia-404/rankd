//! Hierarchical Navigable Small World graphs (Malkov & Yashunin, 2016) for
//! approximate nearest-neighbour search, written from scratch with no
//! dependencies.
//!
//! ```
//! use rankd_hnsw::{Hnsw, HnswParams, Metric};
//!
//! let dim = 8;
//! let data: Vec<f32> = (0..1000 * dim).map(|i| ((i * 31) % 97) as f32 / 97.0).collect();
//! let params = HnswParams { metric: Metric::L2, ..HnswParams::default() };
//! let index = Hnsw::build(data, dim, &params).unwrap();
//! let hits = index.search(index.vector(42), 5, 64);
//! assert_eq!(hits[0].id, 42);
//! ```
//!
//! # Memory layout
//!
//! The index is built with a mutable, lock-per-list graph and then *frozen*
//! into four flat arrays:
//!
//! * `vectors`: `len * dim` f32, row-major;
//! * `layer0`: fixed stride `1 + 2m` u32 per node, `[count, n_0, .., n_{2m-1}]`,
//!   so a node's base-layer list is found by multiplication, with no pointer
//!   chase;
//! * `upper` / `upper_offsets`: the sparse upper layers (about `1/m` of nodes),
//!   stride `1 + m`, located through a per-node offset.
//!
//! Queries read these arrays without locks, so one index is shared across
//! threads behind an `Arc` with no synchronisation cost.
//!
//! # Labels
//!
//! Nodes are numbered densely, `0..len()`. Each node also carries a *label*,
//! the id callers see: searches return labels, filters receive them and
//! [`Hnsw::vector`] takes one. A freshly built index labels node `i` with
//! `i`; [`Hnsw::compact`] removes nodes and renumbers the rest but keeps their
//! labels, and [`Hnsw::extend_labeled`] appends nodes with caller-chosen
//! labels. Labels are strictly increasing in node order.

mod brute;
mod build;
mod compact;
mod connectivity;
pub mod distance;
mod io;
mod ondisk;
mod quant;
mod repair;
mod rng;
mod search;
mod segments;
mod trace;

use std::cell::RefCell;
use std::fmt;

pub use brute::{exact_search, recall_at_k};
pub use connectivity::LayerConnectivity;
pub use distance::{Metric, dot, l2_squared, normalize};
pub use io::LoadError;
pub use ondisk::{CodeIndex, CodeIndexBytes, CodeSearchScratch, Rerank, VectorFile};
pub use quant::{Quantization, QuantizationDrift};
pub use search::SearchScratch;
pub use segments::{Chunked, DeleteError, Merged, Segments};
pub use trace::TraceStep;

use build::BuildGraph;
use distance::{Distance, InnerProductDistance, L2Distance};
use quant::{Codebook, PQ_CENTROIDS, PqDistance, Quantized, Sq8Ip, Sq8L2};
use search::{Cand, Exact, Layers, QueryDistance, Vectors, greedy, search_layer};

const KEEP_PRUNED_DEFAULT: bool = true;
const MIN_IN_DEGREE_DEFAULT: usize = 4;

/// Construction parameters.
#[derive(Clone, Debug)]
pub struct HnswParams {
    /// Out-degree on the upper layers; the base layer allows `2 * m`.
    pub m: usize,
    /// Beam width while inserting. Higher builds a better graph, slower.
    pub ef_construction: usize,
    pub metric: Metric,
    /// Seed for level assignment.
    pub seed: u64,
    /// Build threads; 0 means all available cores. 1 gives a deterministic build.
    pub threads: usize,
    /// Fill neighbour lists back up to capacity with candidates the diversity
    /// heuristic rejected. Costs some search speed per hop; needed for data
    /// with many near-duplicates (see `search::select_neighbors`).
    pub keep_pruned: bool,
    /// After building, repair connectivity on every layer (see the `repair`
    /// module): raise every node's in-degree to `min_in_degree` with edges
    /// from its own neighbours, then make each layer strongly connected.
    /// Cheap: it touches well under 1% of nodes on the trained embeddings.
    pub repair: bool,
    /// Lower bound on incoming edges per node enforced by the repair (capped
    /// at half the list capacity of each layer). 0 skips that pass and only
    /// restores strong connectivity.
    pub min_in_degree: usize,
    /// Compressed copy of the vectors that the graph walk searches; the
    /// final beam is re-scored with the f32 vectors (see the `quant`
    /// module). Construction always uses the f32 vectors.
    pub quantization: Quantization,
}

impl Default for HnswParams {
    fn default() -> Self {
        Self {
            m: 16,
            ef_construction: 200,
            metric: Metric::InnerProduct,
            seed: 0x5EED,
            threads: 0,
            keep_pruned: KEEP_PRUNED_DEFAULT,
            repair: true,
            min_in_degree: MIN_IN_DEGREE_DEFAULT,
            quantization: Quantization::None,
        }
    }
}

/// One search result.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Neighbor {
    pub id: u32,
    pub distance: f32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BuildError {
    ZeroDimension,
    LengthNotMultipleOfDim {
        len: usize,
        dim: usize,
    },
    TooManyVectors(usize),
    InvalidParam(&'static str),
    NonFinite {
        index: usize,
    },
    /// Reading or writing an offloaded vector file failed.
    Io(String),
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension => write!(f, "dimension must be positive"),
            Self::LengthNotMultipleOfDim { len, dim } => {
                write!(f, "data length {len} is not a multiple of dimension {dim}")
            }
            Self::TooManyVectors(n) => write!(f, "{n} vectors exceed the u32 id space"),
            Self::InvalidParam(msg) => write!(f, "invalid parameter: {msg}"),
            Self::NonFinite { index } => write!(f, "vector {index} contains a non-finite value"),
            Self::Io(e) => write!(f, "vector file: {e}"),
        }
    }
}

impl std::error::Error for BuildError {}

/// Summary of the graph's shape and memory use.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphStats {
    pub len: usize,
    pub dim: usize,
    pub max_level: usize,
    /// `nodes_per_level[l]` = number of nodes present on layer `l`.
    pub nodes_per_level: Vec<usize>,
    pub mean_degree_layer0: f64,
    /// Base-layer nodes not reachable from the entry point by following
    /// base-layer edges. Plain HNSW does not guarantee this is zero (pruning a
    /// full neighbour list can remove a node's last incoming edge); with
    /// [`HnswParams::repair`] it is zero after build, and every layer is
    /// strongly connected (see [`Hnsw::connectivity`]).
    pub unreachable_layer0: usize,
    /// f32 vectors held in memory (0 when they are offloaded).
    pub vector_bytes: usize,
    /// f32 vectors held in a file instead (see [`Hnsw::offload_vectors`]).
    pub offloaded_vector_bytes: usize,
    pub graph_bytes: usize,
    /// Compressed codes searched by the graph walk (0 without quantisation).
    pub code_bytes: usize,
    /// The quantiser's learned parameters (scales or PQ centroids).
    pub codebook_bytes: usize,
}

/// Resident bytes of an index (see [`Hnsw::memory`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryUsage {
    /// f32 vectors in memory (0 when offloaded).
    pub vector_bytes: usize,
    pub graph_bytes: usize,
    pub code_bytes: usize,
    pub codebook_bytes: usize,
}

/// A frozen HNSW index. Immutable and `Sync`; build a new one to change it.
#[derive(Clone)]
pub struct Hnsw {
    dim: usize,
    len: usize,
    metric: Metric,
    m: usize,
    ef_construction: usize,
    vectors: Box<[f32]>,
    layer0: Box<[u32]>,
    levels: Box<[u8]>,
    upper_offsets: Box<[u32]>,
    upper: Box<[u32]>,
    entry_point: u32,
    max_level: usize,
    quant: Option<Quantized>,
    /// Label of each node; `None` means node `i` is labelled `i`.
    labels: Option<Box<[u32]>>,
    /// Node of each label (`u32::MAX` if absent), derived from `labels`
    /// when they are dense enough (see `set_labels`).
    nodes: Option<Box<[u32]>>,
    /// Where the f32 vectors are when `vectors` is empty because they were
    /// moved out of memory (see [`Hnsw::offload_vectors`]).
    offload: Option<std::sync::Arc<VectorFile>>,
}

impl fmt::Debug for Hnsw {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Hnsw")
            .field("len", &self.len)
            .field("dim", &self.dim)
            .field("metric", &self.metric)
            .field("m", &self.m)
            .field("ef_construction", &self.ef_construction)
            .field("max_level", &self.max_level)
            .field("quantization", &self.quantization())
            .field("offloaded", &self.is_offloaded())
            .finish_non_exhaustive()
    }
}

impl Layers for Hnsw {
    type Links<'a> = &'a [u32];

    #[inline(always)]
    fn links(&self, node: u32, level: usize) -> &[u32] {
        let (data, base) = if level == 0 {
            (&*self.layer0, node as usize * (1 + 2 * self.m))
        } else {
            let base = self.upper_offsets[node as usize] as usize + (level - 1) * (1 + self.m);
            (&*self.upper, base)
        };
        let count = data[base] as usize;
        &data[base + 1..base + 1 + count]
    }
}

thread_local! {
    pub(crate) static SCRATCH: RefCell<SearchScratch> = RefCell::new(SearchScratch::new());
}

/// Greedy descent through the upper layers from `entry`, then a beam of
/// `ef` on the base layer; leaves the beam in `scratch.results`.
#[inline(always)]
fn walk_graph<G: Layers, Q: QueryDistance, F: Fn(u32) -> bool>(
    graph: &G,
    entry: u32,
    max_level: usize,
    dist: &Q,
    ef: usize,
    filter: &F,
    scratch: &mut SearchScratch,
) {
    let mut cur = Cand {
        dist: dist.dist(entry),
        id: entry,
    };
    for level in (1..=max_level).rev() {
        cur = greedy(graph, dist, cur, level);
    }
    search_layer(graph, dist, cur, ef, 0, scratch, filter);
}

/// [`walk_graph`] with distances computed on the codes of `q`; leaves the
/// beam, scored by code distance, in `scratch.results`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn walk_codes<G: Layers, F: Fn(u32) -> bool>(
    graph: &G,
    entry: u32,
    max_level: usize,
    q: &Quantized,
    metric: Metric,
    query: &[f32],
    ef: usize,
    filter: &F,
    scratch: &mut SearchScratch,
) {
    let mut buf = std::mem::take(&mut scratch.query_buf);
    let offset = q.codebook.prepare(metric, query, &mut buf);
    let codes = &*q.codes;
    match (&*q.codebook, metric) {
        (Codebook::Sq8 { .. }, Metric::InnerProduct) => {
            let weights = &buf[..];
            let dist = Sq8Ip {
                codes,
                weights,
                offset,
            };
            walk_graph(graph, entry, max_level, &dist, ef, filter, scratch);
        }
        (Codebook::Sq8 { .. }, Metric::L2) => {
            let (query, weights) = buf.split_at(query.len());
            let dist = Sq8L2 {
                codes,
                query,
                weights,
            };
            walk_graph(graph, entry, max_level, &dist, ef, filter, scratch);
        }
        (Codebook::Pq { .. }, _) => {
            let tables = buf.as_chunks::<PQ_CENTROIDS>().0;
            let dist = PqDistance {
                codes,
                tables,
                offset,
            };
            walk_graph(graph, entry, max_level, &dist, ef, filter, scratch);
        }
    }
    scratch.query_buf = buf;
}

impl Hnsw {
    /// Builds an index over `data`, `data.len() / dim` row-major vectors.
    /// For [`Metric::InnerProduct`], normalise the vectors first if you want
    /// cosine similarity.
    pub fn build(data: Vec<f32>, dim: usize, params: &HnswParams) -> Result<Self, BuildError> {
        if dim == 0 {
            return Err(BuildError::ZeroDimension);
        }
        check_params(params)?;
        let len = check_vectors(&data, dim, 0)?;
        let codebook = Codebook::train(
            params.quantization,
            &data,
            dim,
            params.seed,
            build_threads(params.threads),
        )?;
        let levels = build::assign_levels(len, params.m, params.seed);
        let mut index = Self::construct(data, dim, levels, params, None);
        if let Some(cb) = codebook {
            index.quant = Some(Quantized {
                codes: cb.encode_all(&index.vectors, dim).into_boxed_slice(),
                codebook: std::sync::Arc::new(cb),
                trained_below: index.next_label(),
            });
        }
        Ok(index)
    }

    /// This index with its graph walk switched to `quantization`: a codebook
    /// is learned from the stored vectors (on all cores) and every vector
    /// encoded; the graph is unchanged. [`Quantization::None`] drops the
    /// codes.
    pub fn with_quantization(self, quantization: Quantization) -> Result<Self, BuildError> {
        self.with_quantization_seed(quantization, HnswParams::default().seed)
    }

    /// [`with_quantization`](Self::with_quantization) with the PQ k-means
    /// initialisation drawn from `seed` (SQ8 has no randomness).
    pub fn with_quantization_seed(
        mut self,
        quantization: Quantization,
        seed: u64,
    ) -> Result<Self, BuildError> {
        if quantization == self.quantization() {
            return Ok(self);
        }
        if self.is_offloaded() {
            return Err(BuildError::InvalidParam(
                "the vectors are offloaded; load them before changing the codec",
            ));
        }
        let cb = Codebook::train(
            quantization,
            &self.vectors,
            self.dim,
            seed,
            build_threads(0),
        )?;
        self.quant = cb.map(|cb| Quantized {
            codes: cb.encode_all(&self.vectors, self.dim).into_boxed_slice(),
            codebook: std::sync::Arc::new(cb),
            trained_below: self.next_label(),
        });
        Ok(self)
    }

    /// How well the codebook fits the vectors added (by
    /// [`extend`](Self::extend) and merges) since it was learned: the mean
    /// squared quantisation error of those vectors against that of the
    /// vectors it was learned from, each over at most 8,192 evenly spaced
    /// nodes. `None` without quantisation.
    #[must_use]
    pub fn quantization_drift(&self) -> Option<QuantizationDrift> {
        const SAMPLE: usize = 8_192;
        let q = self.quant.as_ref()?;
        let len = q.codebook.code_len();
        // Labels increase with the node index, so the new nodes are a suffix.
        let split = match &self.labels {
            None => (q.trained_below as usize).min(self.len),
            Some(l) => l.partition_point(|&x| x < q.trained_below),
        };
        let (mut row, mut bytes) = (vec![0.0f32; self.dim], Vec::new());
        let mut mean = |nodes: std::ops::Range<usize>| -> f32 {
            let n = nodes.len();
            if n == 0 {
                return 0.0;
            }
            let stride = n.div_ceil(SAMPLE);
            let (mut sum, mut count) = (0.0f64, 0usize);
            for i in nodes.step_by(stride) {
                let v = match &self.offload {
                    None => &self.vectors[i * self.dim..(i + 1) * self.dim],
                    Some(file) => {
                        // A failed read leaves the node out of the sample.
                        if file.read_row(i, &mut bytes, &mut row).is_err() {
                            continue;
                        }
                        &row[..]
                    }
                };
                sum += f64::from(q.codebook.error(v, &q.codes[i * len..(i + 1) * len]));
                count += 1;
            }
            (sum / count.max(1) as f64) as f32
        };
        Some(QuantizationDrift {
            trained_error: mean(0..split),
            new_error: mean(split..self.len),
            new_items: self.len - split,
        })
    }

    /// This index with its codebook learned again from all of its vectors
    /// (same codec, on `threads` threads, 0 = all cores) and every vector
    /// re-encoded. The graph is unchanged. Without quantisation, `self`.
    pub fn retrain_quantization(mut self, threads: usize) -> Result<Self, BuildError> {
        if self.is_offloaded() {
            return Err(BuildError::InvalidParam(
                "the vectors are offloaded; load them before retraining",
            ));
        }
        let kind = self.quantization();
        let Some(cb) = Codebook::train(
            kind,
            &self.vectors,
            self.dim,
            HnswParams::default().seed,
            build_threads(threads),
        )?
        else {
            return Ok(self);
        };
        self.quant = Some(Quantized {
            codes: cb.encode_all(&self.vectors, self.dim).into_boxed_slice(),
            codebook: std::sync::Arc::new(cb),
            trained_below: self.next_label(),
        });
        Ok(self)
    }

    /// How the graph walk's vectors are stored.
    #[must_use]
    pub fn quantization(&self) -> Quantization {
        self.quant
            .as_ref()
            .map_or(Quantization::None, |q| q.codebook.kind())
    }

    /// A new index holding this index's vectors followed by `data`
    /// (row-major), labelled [`next_label()`](Self::next_label) onwards.
    /// See [`extend_labeled`](Self::extend_labeled).
    pub fn extend(&self, data: &[f32], params: &HnswParams) -> Result<Self, BuildError> {
        let first = self.next_label();
        let rows = check_vectors(data, self.dim, first as usize)?;
        let labels: Vec<u32> = (first..first + rows as u32).collect();
        self.extend_labeled(data, &labels, params)
    }

    /// A new index holding this index's vectors followed by `data`
    /// (row-major), whose rows get `labels` (strictly increasing, all above
    /// this index's labels). Existing nodes keep their labels, levels and
    /// links; the new nodes are inserted as during a build (on
    /// `params.threads` threads), and the connectivity repair then runs over
    /// the whole graph. `self` is not modified, so it can keep serving
    /// queries meanwhile.
    ///
    /// `params.m` and `params.metric` must match this index; this index's
    /// `ef_construction` is used. The new vectors are encoded with this
    /// index's codebook, if it has one (`params.quantization` is ignored).
    pub fn extend_labeled(
        &self,
        data: &[f32],
        labels: &[u32],
        params: &HnswParams,
    ) -> Result<Self, BuildError> {
        check_params(params)?;
        if self.is_offloaded() {
            return Err(BuildError::InvalidParam(
                "the vectors are offloaded; load them before extending",
            ));
        }
        if params.m != self.m || params.metric != self.metric {
            return Err(BuildError::InvalidParam(
                "m and metric must match the index being extended",
            ));
        }
        let added = check_vectors(data, self.dim, self.len)?;
        if labels.len() != added {
            return Err(BuildError::InvalidParam("one label per row is required"));
        }
        if labels.windows(2).any(|w| w[0] >= w[1])
            || labels.first().is_some_and(|&l| l < self.next_label())
            || labels.last() == Some(&u32::MAX)
        {
            return Err(BuildError::InvalidParam(
                "labels must increase and exceed the index's labels",
            ));
        }
        let mut vectors = Vec::with_capacity(self.vectors.len() + data.len());
        vectors.extend_from_slice(&self.vectors);
        vectors.extend_from_slice(data);
        let mut levels = self.levels.to_vec();
        // Draws for the new nodes depend on how many came before them, so
        // successive extensions do not repeat each other's level sequence.
        let seed = params.seed ^ (self.len as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        levels.extend(build::assign_levels(added, self.m, seed));
        let params = HnswParams {
            ef_construction: self.ef_construction,
            ..params.clone()
        };
        let mut index = Self::construct(vectors, self.dim, levels, &params, Some(self));
        if let Some(q) = &self.quant {
            let mut codes = Vec::with_capacity(index.len * q.codebook.code_len());
            codes.extend_from_slice(&q.codes);
            codes.extend(q.codebook.encode_all(data, self.dim));
            index.quant = Some(Quantized {
                codebook: std::sync::Arc::clone(&q.codebook),
                codes: codes.into_boxed_slice(),
                trained_below: q.trained_below,
            });
        }
        let contiguous = self.labels.is_none()
            && labels
                .iter()
                .enumerate()
                .all(|(i, &l)| l as usize == self.len + i);
        if !contiguous {
            let mut all = Vec::with_capacity(index.len);
            all.extend((0..self.len as u32).map(|i| self.label(i)));
            all.extend_from_slice(labels);
            index.set_labels(Some(all.into_boxed_slice()));
        }
        Ok(index)
    }

    /// Installs `labels` (strictly increasing, one per node) and derives the
    /// reverse map: a dense array when the labels are dense enough (at most
    /// twice as many slots as nodes, the usual case of a few deletes),
    /// otherwise lookups binary-search the labels.
    pub(crate) fn set_labels(&mut self, labels: Option<Box<[u32]>>) {
        self.nodes = labels.as_ref().and_then(|l| {
            let size = l.last().map_or(0, |&m| m as usize + 1);
            (size <= 2 * l.len() + 1024).then(|| {
                let mut nodes = vec![u32::MAX; size];
                for (i, &label) in l.iter().enumerate() {
                    nodes[label as usize] = i as u32;
                }
                nodes.into_boxed_slice()
            })
        });
        self.labels = labels;
    }

    /// The label of node `node` (see [Labels](crate#labels)).
    #[inline(always)]
    #[must_use]
    pub fn label(&self, node: u32) -> u32 {
        match &self.labels {
            None => node,
            Some(l) => l[node as usize],
        }
    }

    /// The node labelled `label`, if any.
    #[inline]
    #[must_use]
    pub fn node(&self, label: u32) -> Option<u32> {
        match (&self.nodes, &self.labels) {
            (Some(n), _) => n.get(label as usize).copied().filter(|&i| i != u32::MAX),
            (None, Some(l)) => l.binary_search(&label).ok().map(|i| i as u32),
            (None, None) => ((label as usize) < self.len).then_some(label),
        }
    }

    /// Whether a node carries `label`.
    #[must_use]
    pub fn contains(&self, label: u32) -> bool {
        self.node(label).is_some()
    }

    /// One more than the largest label (0 if empty): the first label
    /// [`extend`](Self::extend) assigns.
    #[must_use]
    pub fn next_label(&self) -> u32 {
        match &self.labels {
            None => self.len as u32,
            Some(l) => l.last().map_or(0, |&m| m + 1),
        }
    }

    /// Inserts every node not already in `base`, freezes, and repairs.
    fn construct(
        data: Vec<f32>,
        dim: usize,
        levels: Vec<u8>,
        params: &HnswParams,
        base: Option<&Self>,
    ) -> Self {
        let len = data.len() / dim;
        let threads = build_threads(params.threads);
        let vectors = Vectors { data: &data, dim };
        let graph = match base {
            None => BuildGraph::new(
                vectors,
                levels,
                params.m,
                params.ef_construction,
                params.keep_pruned,
            ),
            Some(b) => BuildGraph::from_frozen(b, vectors, levels, params.keep_pruned),
        };
        let start = base.map_or(0, Self::len);
        match params.metric {
            Metric::InnerProduct => graph.insert_from::<InnerProductDistance>(start, threads),
            Metric::L2 => graph.insert_from::<L2Distance>(start, threads),
        }
        let frozen = Frozen::from_graph(&graph);
        drop(graph);
        let mut index = Self {
            dim,
            len,
            metric: params.metric,
            m: params.m,
            ef_construction: params.ef_construction,
            vectors: data.into_boxed_slice(),
            layer0: frozen.layer0,
            levels: frozen.levels,
            upper_offsets: frozen.upper_offsets,
            upper: frozen.upper,
            entry_point: frozen.entry_point,
            max_level: frozen.max_level,
            quant: None,
            labels: None,
            nodes: None,
            offload: None,
        };
        if params.repair {
            match params.metric {
                Metric::InnerProduct => index.repair::<InnerProductDistance>(params.min_in_degree),
                Metric::L2 => index.repair::<L2Distance>(params.min_in_degree),
            };
        }
        index
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[must_use]
    pub fn metric(&self) -> Metric {
        self.metric
    }

    #[must_use]
    pub fn m(&self) -> usize {
        self.m
    }

    #[must_use]
    pub fn ef_construction(&self) -> usize {
        self.ef_construction
    }

    /// The stored vector labelled `id`.
    ///
    /// # Panics
    /// Panics if no node carries the label, or if the vectors are offloaded
    /// (see [`read_vector`](Self::read_vector)).
    #[must_use]
    pub fn vector(&self, id: u32) -> &[f32] {
        assert!(
            !self.is_offloaded(),
            "the vectors are in a file; use read_vector"
        );
        let node = self.node(id).expect("no vector with this label");
        self.view().get(node)
    }

    /// All stored vectors, row-major, in node order (empty if they are
    /// offloaded).
    #[must_use]
    pub fn vectors(&self) -> &[f32] {
        &self.vectors
    }

    fn view(&self) -> Vectors<'_> {
        Vectors {
            data: &self.vectors,
            dim: self.dim,
        }
    }

    /// The `k` approximate nearest neighbours of `query`, closest first, using
    /// a beam of `max(ef, k)` on the base layer. Uses a thread-local scratch.
    ///
    /// # Panics
    /// Panics if `query.len() != self.dim()`.
    #[must_use]
    pub fn search(&self, query: &[f32], k: usize, ef: usize) -> Vec<Neighbor> {
        self.search_filtered(query, k, ef, |_| true)
    }

    /// Like [`search`](Self::search), but only returns ids for which `filter`
    /// is true. Rejected nodes are still traversed. If the filter rejects most
    /// of the index, recall drops unless `ef` is raised accordingly.
    #[must_use]
    pub fn search_filtered<F: Fn(u32) -> bool>(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
        filter: F,
    ) -> Vec<Neighbor> {
        let mut out = Vec::with_capacity(k);
        SCRATCH.with(|s| {
            self.search_with(query, k, ef, &filter, &mut s.borrow_mut(), &mut out);
        });
        out
    }

    /// Allocation-free search: results are written to `out` (cleared first),
    /// using caller-owned scratch buffers.
    ///
    /// # Panics
    /// Panics if `query.len() != self.dim()`.
    pub fn search_with<F: Fn(u32) -> bool>(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
        filter: &F,
        scratch: &mut SearchScratch,
        out: &mut Vec<Neighbor>,
    ) {
        assert_eq!(query.len(), self.dim, "query dimension mismatch");
        out.clear();
        scratch.clear_rescored();
        if self.len == 0 || k == 0 {
            return;
        }
        match self.metric {
            Metric::InnerProduct => {
                self.search_impl::<InnerProductDistance, F>(query, k, ef, filter, scratch, out);
            }
            Metric::L2 => self.search_impl::<L2Distance, F>(query, k, ef, filter, scratch, out),
        }
        if !scratch.rescored_ids.is_empty() {
            if let Some(labels) = &self.labels {
                for id in &mut scratch.rescored_ids {
                    *id = labels[*id as usize];
                }
            }
            let SearchScratch {
                rescored_ids,
                rescored_sorted,
                ..
            } = scratch;
            rescored_sorted.extend(rescored_ids.iter().enumerate().map(|(p, &l)| (l, p as u32)));
            rescored_sorted.sort_unstable();
        }
    }

    fn search_impl<D: Distance, F: Fn(u32) -> bool>(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
        filter: &F,
        scratch: &mut SearchScratch,
        out: &mut Vec<Neighbor>,
    ) {
        match &self.labels {
            None => self.search_nodes::<D, F>(query, k, ef, filter, scratch, out),
            Some(labels) => {
                let by_label = |node: u32| filter(labels[node as usize]);
                self.search_nodes::<D, _>(query, k, ef, &by_label, scratch, out);
                for n in out.iter_mut() {
                    n.id = labels[n.id as usize];
                }
            }
        }
    }

    /// [`search_impl`](Self::search_impl) on node numbers: `filter` receives
    /// and `out` holds nodes, not labels.
    fn search_nodes<D: Distance, F: Fn(u32) -> bool>(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
        filter: &F,
        scratch: &mut SearchScratch,
        out: &mut Vec<Neighbor>,
    ) {
        self.search_nodes_on::<_, D, F>(self, query, k, ef, filter, scratch, out);
    }

    /// [`search_nodes`](Self::search_nodes) reading adjacency lists through
    /// `graph`, which is `self` except in a traced search (see the `trace`
    /// module), where it records each list the walk reads.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn search_nodes_on<G: Layers, D: Distance, F: Fn(u32) -> bool>(
        &self,
        graph: &G,
        query: &[f32],
        k: usize,
        ef: usize,
        filter: &F,
        scratch: &mut SearchScratch,
        out: &mut Vec<Neighbor>,
    ) {
        let ef = ef.max(k);
        let vectors = self.view();
        match &self.quant {
            None => {
                walk_graph(
                    graph,
                    self.entry_point,
                    self.max_level,
                    &Exact::<D>::new(vectors, query),
                    ef,
                    filter,
                    scratch,
                );
                out.extend(scratch.results.drain().map(|c| Neighbor {
                    id: c.id,
                    distance: c.dist,
                }));
            }
            Some(q) => {
                // Walk on the codes, then re-score the whole beam exactly.
                walk_codes(
                    graph,
                    self.entry_point,
                    self.max_level,
                    q,
                    self.metric,
                    query,
                    ef,
                    filter,
                    scratch,
                );
                match &self.offload {
                    None => out.extend(scratch.results.drain().map(|c| Neighbor {
                        id: c.id,
                        distance: D::eval(query, vectors.get(c.id)),
                    })),
                    Some(file) => {
                        let SearchScratch {
                            results,
                            row,
                            row_bytes,
                            rescored_ids,
                            rescored_rows,
                            ..
                        } = scratch;
                        row.resize(self.dim, 0.0);
                        out.extend(results.drain().map(|c| Neighbor {
                            id: c.id,
                            // A failed read (counted by the file) keeps
                            // the code distance.
                            distance: match file.read_row(c.id as usize, row_bytes, row) {
                                Ok(()) => {
                                    // Kept for callers that need the rows
                                    // (see `SearchScratch::rescored_row`).
                                    rescored_ids.push(c.id);
                                    rescored_rows.extend_from_slice(row);
                                    D::eval(query, row)
                                }
                                Err(_) => c.dist,
                            },
                        }));
                    }
                }
            }
        }
        // Draining a max-heap yields arbitrary order; sort the (small) result set.
        out.sort_unstable_by(|a, b| a.distance.total_cmp(&b.distance).then(a.id.cmp(&b.id)));
        out.truncate(k);
    }

    /// Exact top-k by linear scan over the stored vectors (ids are labels).
    #[must_use]
    ///
    /// # Panics
    /// Panics if the vectors are offloaded and cannot be read.
    pub fn exact_search(&self, query: &[f32], k: usize) -> Vec<Neighbor> {
        let loaded;
        let vectors = match &self.offload {
            None => &self.vectors[..],
            Some(file) => {
                loaded = file.read_all().expect("reading the vector file");
                &loaded[..]
            }
        };
        let mut hits = exact_search(vectors, self.dim, self.metric, query, k);
        for h in &mut hits {
            h.id = self.label(h.id);
        }
        hits
    }

    /// The neighbours of node `id` on `level` (node numbers, not labels),
    /// or `None` if the node is not on it.
    #[must_use]
    pub fn neighbors(&self, id: u32, level: usize) -> Option<&[u32]> {
        let node_level = *self.levels.get(id as usize)? as usize;
        (level <= node_level).then(|| self.links(id, level))
    }

    /// Bytes held by the index, without the graph walk [`stats`](Self::stats)
    /// does (cheap enough to call on every metrics scrape).
    #[must_use]
    pub fn memory(&self) -> MemoryUsage {
        MemoryUsage {
            vector_bytes: std::mem::size_of_val(&*self.vectors),
            graph_bytes: std::mem::size_of_val(&*self.layer0)
                + std::mem::size_of_val(&*self.upper)
                + std::mem::size_of_val(&*self.upper_offsets)
                + std::mem::size_of_val(&*self.levels),
            code_bytes: self.quant.as_ref().map_or(0, |q| q.codes.len()),
            codebook_bytes: self.quant.as_ref().map_or(0, |q| q.codebook.bytes()),
        }
    }

    #[must_use]
    pub fn stats(&self) -> GraphStats {
        let memory = self.memory();
        let mut nodes_per_level = vec![0usize; self.max_level + 1];
        for &l in &*self.levels {
            for count in &mut nodes_per_level[..=l as usize] {
                *count += 1;
            }
        }
        let edges0: usize = (0..self.len as u32).map(|i| self.links(i, 0).len()).sum();
        let unreachable_layer0 = if self.len == 0 {
            0
        } else {
            self.reach(0).forward.iter().filter(|&&r| !r).count()
        };
        GraphStats {
            len: self.len,
            dim: self.dim,
            max_level: self.max_level,
            nodes_per_level,
            mean_degree_layer0: if self.len == 0 {
                0.0
            } else {
                edges0 as f64 / self.len as f64
            },
            unreachable_layer0,
            vector_bytes: memory.vector_bytes,
            offloaded_vector_bytes: self.offload.as_ref().map_or(0, |f| f.data_bytes() as usize),
            graph_bytes: memory.graph_bytes,
            code_bytes: memory.code_bytes,
            codebook_bytes: memory.codebook_bytes,
        }
    }

    /// Checks every structural invariant of the graph. Used by tests and after
    /// deserialising, so a corrupt file is rejected up front instead of
    /// panicking later on the query path.
    pub fn check_invariants(&self) -> Result<(), String> {
        if let Some(f) = &self.offload
            && (f.rows() != self.len || f.dim() != self.dim)
        {
            return Err("the vector file does not match the index".into());
        }
        self.check_invariants_impl(self.offload.is_none())
    }

    /// [`check_invariants`](Self::check_invariants); with `vectors` false,
    /// the vector array is expected to be empty (an index loaded only to
    /// become a [`CodeIndex`]).
    pub(crate) fn check_invariants_impl(&self, vectors: bool) -> Result<(), String> {
        let n = self.len;
        let vector_len = if vectors { n * self.dim } else { 0 };
        if self.vectors.len() != vector_len
            || self.levels.len() != n
            || self.upper_offsets.len() != n
            || self.layer0.len() != n * (1 + 2 * self.m)
        {
            return Err("array lengths are inconsistent".into());
        }
        if let Some(q) = &self.quant
            && q.codes.len() != n * q.codebook.code_len()
        {
            return Err("code array has wrong length".into());
        }
        if let Some(labels) = &self.labels {
            if labels.len() != n {
                return Err("label array has wrong length".into());
            }
            if labels.windows(2).any(|w| w[0] >= w[1]) || labels.last() == Some(&u32::MAX) {
                return Err("labels are not strictly increasing".into());
            }
        }
        if n == 0 {
            return Ok(());
        }
        if self.entry_point as usize >= n {
            return Err("entry point out of range".into());
        }
        let top = self.levels.iter().copied().max().unwrap_or(0) as usize;
        if top != self.max_level || self.levels[self.entry_point as usize] as usize != top {
            return Err("entry point is not on the top layer".into());
        }
        let mut expected_upper = 0usize;
        for (i, &l) in self.levels.iter().enumerate() {
            if l > 0 {
                if self.upper_offsets[i] as usize != expected_upper {
                    return Err(format!("node {i}: bad upper offset"));
                }
                expected_upper += l as usize * (1 + self.m);
            }
        }
        if expected_upper != self.upper.len() {
            return Err("upper layer array has wrong length".into());
        }
        let mut seen = Vec::new();
        for i in 0..n as u32 {
            let node_level = self.levels[i as usize] as usize;
            for level in 0..=node_level {
                let cap = if level == 0 { 2 * self.m } else { self.m };
                let base = if level == 0 {
                    i as usize * (1 + cap)
                } else {
                    self.upper_offsets[i as usize] as usize + (level - 1) * (1 + cap)
                };
                let data = if level == 0 {
                    &self.layer0
                } else {
                    &self.upper
                };
                if data[base] as usize > cap {
                    return Err(format!("node {i} level {level}: degree exceeds {cap}"));
                }
                let links = self.links(i, level);
                seen.clear();
                seen.extend_from_slice(links);
                seen.sort_unstable();
                seen.dedup();
                if seen.len() != links.len() {
                    return Err(format!("node {i} level {level}: duplicate neighbour"));
                }
                for &nb in links {
                    if nb == i {
                        return Err(format!("node {i} level {level}: self loop"));
                    }
                    if nb as usize >= n {
                        return Err(format!(
                            "node {i} level {level}: neighbour {nb} out of range"
                        ));
                    }
                    if (self.levels[nb as usize] as usize) < level {
                        return Err(format!(
                            "node {i} level {level}: neighbour {nb} not on layer"
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

fn build_threads(threads: usize) -> usize {
    match threads {
        0 => std::thread::available_parallelism().map_or(1, usize::from),
        t => t,
    }
}

fn check_params(params: &HnswParams) -> Result<(), BuildError> {
    if params.m < 2 {
        return Err(BuildError::InvalidParam("m must be at least 2"));
    }
    if params.ef_construction == 0 {
        return Err(BuildError::InvalidParam("ef_construction must be positive"));
    }
    Ok(())
}

/// Validates `data` as rows of `dim` finite values that, after `existing`
/// vectors, still fit the u32 id space. Returns the number of rows.
fn check_vectors(data: &[f32], dim: usize, existing: usize) -> Result<usize, BuildError> {
    if !data.len().is_multiple_of(dim) {
        return Err(BuildError::LengthNotMultipleOfDim {
            len: data.len(),
            dim,
        });
    }
    let len = data.len() / dim;
    if u32::try_from(existing + len).is_err() {
        return Err(BuildError::TooManyVectors(existing + len));
    }
    if let Some(pos) = data.iter().position(|x| !x.is_finite()) {
        return Err(BuildError::NonFinite {
            index: existing + pos / dim,
        });
    }
    Ok(len)
}

/// The flat arrays produced from a finished [`BuildGraph`].
struct Frozen {
    layer0: Box<[u32]>,
    levels: Box<[u8]>,
    upper_offsets: Box<[u32]>,
    upper: Box<[u32]>,
    entry_point: u32,
    max_level: usize,
}

impl Frozen {
    fn from_graph(graph: &BuildGraph<'_>) -> Self {
        let n = graph.levels.len();
        let (m, m0) = (graph.m, graph.m0);
        let mut layer0 = vec![0u32; n * (1 + m0)];
        let mut upper_offsets = vec![0u32; n];
        let mut upper = Vec::new();
        for (i, lists) in graph.links.iter().enumerate() {
            let row = &mut layer0[i * (1 + m0)..(i + 1) * (1 + m0)];
            let l0 = graph.links(i as u32, 0);
            row[0] = l0.len() as u32;
            row[1..=l0.len()].copy_from_slice(&l0);
            drop(l0);
            if lists.len() > 1 {
                upper_offsets[i] =
                    u32::try_from(upper.len()).expect("upper layers exceed u32 offsets");
                for level in 1..lists.len() {
                    let links = graph.links(i as u32, level);
                    upper.push(links.len() as u32);
                    upper.extend_from_slice(&links);
                    upper.resize(upper.len() + (m - links.len()), 0);
                }
            }
        }
        let entry = graph.entry();
        Self {
            layer0: layer0.into_boxed_slice(),
            levels: graph.levels.clone().into_boxed_slice(),
            upper_offsets: upper_offsets.into_boxed_slice(),
            upper: upper.into_boxed_slice(),
            entry_point: entry.map_or(0, |e| e.node),
            max_level: entry.map_or(0, |e| e.level),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(n: usize, dim: usize) -> Vec<f32> {
        // Deterministic, well-spread points.
        let mut r = rng::SplitMix64::new(3);
        (0..n * dim).map(|_| r.next_f64() as f32).collect()
    }

    #[test]
    fn empty_index_returns_nothing() {
        let idx = Hnsw::build(Vec::new(), 4, &HnswParams::default()).unwrap();
        assert!(idx.is_empty());
        assert!(idx.search(&[0.0; 4], 10, 10).is_empty());
        idx.check_invariants().unwrap();
    }

    #[test]
    fn single_vector() {
        let idx = Hnsw::build(vec![1.0, 0.0], 2, &HnswParams::default()).unwrap();
        let hits = idx.search(&[1.0, 0.0], 3, 10);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, 0);
        assert!(hits[0].distance.abs() < 1e-6);
    }

    #[test]
    fn rejects_bad_input() {
        let p = HnswParams::default();
        assert_eq!(
            Hnsw::build(vec![1.0; 3], 0, &p).unwrap_err(),
            BuildError::ZeroDimension
        );
        assert!(matches!(
            Hnsw::build(vec![1.0; 5], 2, &p),
            Err(BuildError::LengthNotMultipleOfDim { len: 5, dim: 2 })
        ));
        assert_eq!(
            Hnsw::build(vec![1.0, f32::NAN, 0.0, 0.0], 2, &p).unwrap_err(),
            BuildError::NonFinite { index: 0 }
        );
        let bad_m = HnswParams { m: 1, ..p };
        assert!(matches!(
            Hnsw::build(vec![1.0; 4], 2, &bad_m),
            Err(BuildError::InvalidParam(_))
        ));
    }

    #[test]
    fn k_larger_than_len_returns_everything() {
        let dim = 3;
        let data = grid(20, dim);
        let p = HnswParams {
            metric: Metric::L2,
            threads: 1,
            ..HnswParams::default()
        };
        let idx = Hnsw::build(data, dim, &p).unwrap();
        let hits = idx.search(idx.vector(0), 100, 100);
        assert_eq!(hits.len(), 20);
        assert!(hits.windows(2).all(|w| w[0].distance <= w[1].distance));
    }

    #[test]
    fn high_recall_on_random_data() {
        let dim = 16;
        let n = 5_000;
        let data = grid(n, dim);
        let p = HnswParams {
            metric: Metric::L2,
            m: 12,
            ef_construction: 100,
            ..HnswParams::default()
        };
        let idx = Hnsw::build(data, dim, &p).unwrap();
        idx.check_invariants().unwrap();
        let queries = grid(200, dim);
        let mut total = 0.0;
        for q in queries.chunks_exact(dim) {
            let approx = idx.search(q, 10, 100);
            let exact = idx.exact_search(q, 10);
            total += recall_at_k(&approx, &exact);
        }
        let recall = total / 200.0;
        assert!(recall > 0.95, "recall {recall}");
    }

    #[test]
    fn single_thread_build_is_deterministic() {
        let dim = 8;
        let data = grid(3_000, dim);
        let p = HnswParams {
            threads: 1,
            ..HnswParams::default()
        };
        let a = Hnsw::build(data.clone(), dim, &p).unwrap();
        let b = Hnsw::build(data, dim, &p).unwrap();
        assert_eq!(a.layer0, b.layer0);
        assert_eq!(a.upper, b.upper);
        assert_eq!(a.entry_point, b.entry_point);
    }

    #[test]
    fn parallel_build_is_valid_and_accurate() {
        let dim = 16;
        let n = 8_000;
        let mut data = grid(n, dim);
        for v in data.chunks_exact_mut(dim) {
            normalize(v);
        }
        let p = HnswParams {
            threads: 8,
            ..HnswParams::default()
        };
        let idx = Hnsw::build(data, dim, &p).unwrap();
        idx.check_invariants().unwrap();
        let mut total = 0.0;
        for id in (0..n as u32).step_by(40) {
            let q = idx.vector(id).to_vec();
            total += recall_at_k(&idx.search(&q, 10, 64), &idx.exact_search(&q, 10));
        }
        let recall = total / (n / 40) as f64;
        assert!(recall > 0.95, "recall {recall}");
    }

    #[test]
    fn quantized_walk_keeps_recall_with_a_wider_beam() {
        let dim = 32;
        let n = 4_000;
        let mut data = grid(n, dim);
        for v in data.chunks_exact_mut(dim) {
            for x in v.iter_mut() {
                *x -= 0.5;
            }
            normalize(v);
        }
        let base = Hnsw::build(data, dim, &HnswParams::default()).unwrap();
        let queries: Vec<Vec<f32>> = (0..n as u32)
            .step_by(40)
            .map(|id| base.vector(id).iter().map(|x| x + 0.01).collect())
            .collect();
        let recall = |idx: &Hnsw, ef: usize| {
            queries
                .iter()
                .map(|q| recall_at_k(&idx.search(q, 10, ef), &idx.exact_search(q, 10)))
                .sum::<f64>()
                / queries.len() as f64
        };
        let exact = recall(&base, 64);
        for (q, floor) in [
            (Quantization::Sq8, exact - 0.01),
            (Quantization::Pq { subspaces: 16 }, 0.9),
        ] {
            let idx = base.clone().with_quantization(q).unwrap();
            idx.check_invariants().unwrap();
            let r = recall(&idx, 64);
            assert!(r >= floor, "{q:?}: recall {r} vs f32 {exact}");
            assert_eq!(idx.stats().code_bytes, n * q.code_len(dim));
        }
        // Dropping the codes restores the f32 walk exactly.
        let back = base
            .clone()
            .with_quantization(Quantization::Sq8)
            .unwrap()
            .with_quantization(Quantization::None)
            .unwrap();
        assert_eq!(back.stats().code_bytes, 0);
        assert_eq!(
            back.search(&queries[0], 10, 64),
            base.search(&queries[0], 10, 64)
        );
    }

    #[test]
    fn extend_encodes_new_vectors_with_the_existing_codebook() {
        let dim = 8;
        let data = grid(1_500, dim);
        let p = HnswParams {
            metric: Metric::L2,
            threads: 1,
            quantization: Quantization::Sq8,
            ..HnswParams::default()
        };
        let idx = Hnsw::build(data[..1_000 * dim].to_vec(), dim, &p).unwrap();
        let grown = idx.extend(&data[1_000 * dim..], &p).unwrap();
        grown.check_invariants().unwrap();
        assert_eq!(grown.quantization(), Quantization::Sq8);
        assert_eq!(grown.stats().codebook_bytes, idx.stats().codebook_bytes);
        let hit = grown.search(grown.vector(1_200), 1, 64);
        assert_eq!(hit[0].distance, 0.0);
    }

    #[test]
    fn sparse_labels_are_looked_up_without_a_dense_map() {
        let dim = 4;
        let data = grid(200, dim);
        let p = HnswParams {
            metric: Metric::L2,
            threads: 1,
            ..HnswParams::default()
        };
        let idx = Hnsw::build(data[..100 * dim].to_vec(), dim, &p).unwrap();
        let labels: Vec<u32> = (0..100).map(|i| 1_000_000_000 + 7 * i).collect();
        let grown = idx.extend_labeled(&data[100 * dim..], &labels, &p).unwrap();
        grown.check_invariants().unwrap();
        assert!(grown.nodes.is_none(), "dense map for sparse labels");
        assert_eq!(grown.node(1_000_000_007), Some(101));
        assert_eq!(grown.node(1_000_000_008), None);
        assert_eq!(grown.next_label(), 1_000_000_694);
        let v = grown.vector(1_000_000_693).to_vec();
        assert_eq!(grown.search(&v, 1, 32)[0].id, 1_000_000_693);
        // Labels must keep increasing.
        assert!(grown.extend_labeled(&data[..dim], &[5], &p).is_err());
    }

    #[test]
    fn filter_excludes_ids_and_still_fills_k() {
        let dim = 8;
        let data = grid(2_000, dim);
        let p = HnswParams {
            metric: Metric::L2,
            threads: 1,
            ..HnswParams::default()
        };
        let idx = Hnsw::build(data, dim, &p).unwrap();
        let q = idx.vector(7).to_vec();
        let hits = idx.search_filtered(&q, 10, 64, |id| id % 2 == 1);
        assert_eq!(hits.len(), 10);
        assert!(hits.iter().all(|h| h.id % 2 == 1));
        let none = idx.search_filtered(&q, 10, 64, |_| false);
        assert!(none.is_empty());
    }

    #[test]
    fn stats_are_consistent() {
        let dim = 4;
        let data = grid(4_000, dim);
        let p = HnswParams {
            m: 8,
            metric: Metric::L2,
            ..HnswParams::default()
        };
        let idx = Hnsw::build(data, dim, &p).unwrap();
        let s = idx.stats();
        assert_eq!(s.nodes_per_level[0], 4_000);
        assert!(s.nodes_per_level.windows(2).all(|w| w[0] >= w[1]));
        // Expected share of nodes above layer 0 is 1/m.
        let share = s.nodes_per_level[1] as f64 / 4_000.0;
        assert!((share - 1.0 / 8.0).abs() < 0.03, "{share}");
        // The heuristic prunes hard in low dimensions; the cap is 2m.
        assert!(
            s.mean_degree_layer0 > 2.0 && s.mean_degree_layer0 <= 16.0,
            "{s:?}"
        );
        assert_eq!(s.vector_bytes, 4_000 * dim * 4);
    }
}
