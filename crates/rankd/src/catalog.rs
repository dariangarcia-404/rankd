//! The live item catalog: the item index plus the features of items inserted
//! at runtime, published to readers as one immutable snapshot.
//!
//! Requests read the current [`Catalog`] through an atomically swapped `Arc`
//! (`arc-swap`): a load is a few atomic operations and never waits for a
//! writer, so recommendation latency does not depend on insert traffic
//! except through the size of the delta it scans. Writers (`POST /items`
//! and the background merge) serialise on one mutex among themselves and
//! publish a new snapshot; a request keeps the snapshot it loaded until it
//! finishes, so an item id it retrieved always has its vector and features.
//!
//! Inserted items go into the index's exact-search delta
//! ([`rankd_hnsw::Segments`]). Once the delta holds `merge_threshold` items a
//! background thread inserts them into a copy of the frozen graph and swaps
//! the result in; inserts continue meanwhile. If merges fall behind and the
//! delta reaches `max_delta`, inserts are refused until the merge lands,
//! which bounds the scan cost every request pays.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use arc_swap::{ArcSwap, Guard};
use rankd_hnsw::{BuildError, Chunked, Hnsw, HnswParams, Quantization, Segments, normalize};
use serde::{Deserialize, Serialize};

use crate::features::FeatureStore;

/// Items per chunk of the inserted-feature columns.
const FEATURE_CHUNK: usize = 1024;

/// Most items one insert call may add.
pub const MAX_INSERT_BATCH: usize = 1_000;

/// An item to insert: its retrieval embedding and the ranker's item features.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct NewItem {
    /// Item-tower embedding; L2-normalised on insert, like the trained ones.
    pub embedding: Vec<f32>,
    pub category: u32,
    /// log(1 + observed interactions); 0 for a new item.
    #[serde(default)]
    pub log_popularity: f32,
    /// Age feature in [0, 1]; 0 is newest.
    #[serde(default)]
    pub age: f32,
}

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum InsertError {
    #[error("invalid item {index}: {message}")]
    Invalid { index: usize, message: String },
    #[error("{0}")]
    BadBatch(String),
    #[error("{delta} items are waiting to be merged into the index (limit {limit}); retry later")]
    Backpressure { delta: usize, limit: usize },
}

/// Ranker features of the items inserted at runtime (ids from `trained`).
#[derive(Debug, Clone)]
pub(crate) struct InsertedFeatures {
    pub category: Chunked<u32>,
    pub log_popularity: Chunked<f32>,
    pub age: Chunked<f32>,
}

impl InsertedFeatures {
    pub fn new() -> Self {
        Self {
            category: Chunked::new(FEATURE_CHUNK),
            log_popularity: Chunked::new(FEATURE_CHUNK),
            age: Chunked::new(FEATURE_CHUNK),
        }
    }

    pub fn len(&self) -> usize {
        self.category.len()
    }
}

/// One consistent view of the item set.
#[derive(Debug, Clone)]
pub struct Catalog {
    pub(crate) index: Segments,
    /// Items that came with the artifacts; inserted items follow.
    pub(crate) trained: usize,
    pub(crate) inserted: InsertedFeatures,
}

/// Item features as the ranker needs them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ItemFeatures {
    pub category: u32,
    pub log_popularity: f32,
    pub age: f32,
}

impl Catalog {
    /// A catalog holding only the trained items, indexed by `index`.
    #[must_use]
    pub fn new(index: Hnsw) -> Self {
        Self {
            trained: index.len(),
            index: Segments::new(Arc::new(index)),
            inserted: InsertedFeatures::new(),
        }
    }

    /// This catalog with its graph walk switched to `quantization` (see
    /// [`Hnsw::with_quantization`]); the graph is copied if it is shared.
    pub fn with_quantization(self, quantization: Quantization) -> Result<Self, BuildError> {
        let base = self.index.base();
        if base.quantization() == quantization {
            return Ok(self);
        }
        let graph = Arc::unwrap_or_clone(Arc::clone(base)).with_quantization(quantization)?;
        let index = Segments::new(Arc::new(graph)).appended(&self.index.delta().to_vec())?;
        Ok(Self { index, ..self })
    }

    #[must_use]
    pub fn index(&self) -> &Segments {
        &self.index
    }

    /// All items, trained and inserted.
    #[must_use]
    pub fn len(&self) -> usize {
        self.index.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn trained(&self) -> usize {
        self.trained
    }

    #[must_use]
    pub fn inserted(&self) -> usize {
        self.len() - self.trained
    }

    /// Features of `id`, from the artifacts or from the insert.
    ///
    /// # Panics
    /// Panics if `id >= len()`.
    #[inline]
    #[must_use]
    pub fn features(&self, trained: &FeatureStore, id: u32) -> ItemFeatures {
        let i = id as usize;
        if i < self.trained {
            ItemFeatures {
                category: trained.item_category[i],
                log_popularity: trained.item_log_popularity[i],
                age: trained.item_age[i],
            }
        } else {
            let j = i - self.trained;
            ItemFeatures {
                category: self.inserted.category.get(j),
                log_popularity: self.inserted.log_popularity.get(j),
                age: self.inserted.age.get(j),
            }
        }
    }
}

/// Merge policy for the delta.
///
/// Every request scans the whole delta, so `max_delta` is a latency bound:
/// 4,096 64-d vectors add a few tens of microseconds to retrieval. The
/// sustained insert rate is set by merge throughput (inserting into a graph
/// of 10^5 nodes costs on the order of 100 µs per item per thread), so
/// `threads` trades serving cores for insert capacity. `insert-bench`
/// measures both.
#[derive(Debug, Clone)]
pub struct MergeConfig {
    /// Start a background merge once the delta holds this many items.
    pub threshold: usize,
    /// Refuse inserts while the delta holds this many.
    pub max_delta: usize,
    /// Threads the merge inserts with (taken from the serving cores).
    pub threads: usize,
}

impl Default for MergeConfig {
    fn default() -> Self {
        Self {
            threshold: 1_024,
            max_delta: 4_096,
            threads: 2,
        }
    }
}

/// Counters for `/metrics` and `/health`.
#[derive(Debug, Default)]
pub struct CatalogStats {
    pub inserted: AtomicU64,
    pub merges: AtomicU64,
    pub merge_failures: AtomicU64,
    pub last_merge_ns: AtomicU64,
    pub merge_ns_total: AtomicU64,
    pub rejected: AtomicU64,
}

/// The published catalog and its writers.
#[derive(Debug)]
pub struct LiveCatalog {
    current: ArcSwap<Catalog>,
    /// Serialises writers (inserts and merge installs); readers never take it.
    writer: Mutex<()>,
    merging: AtomicBool,
    /// Bumped on every published change; the snapshot writer compares it
    /// with the generation it last saved.
    generation: AtomicU64,
    params: HnswParams,
    merge: MergeConfig,
    n_categories: usize,
    pub stats: CatalogStats,
}

impl LiveCatalog {
    /// Merges use `params` (threads from `merge`), with `m`, metric and
    /// `ef_construction` taken from `index`.
    #[must_use]
    pub fn new(index: Hnsw, params: HnswParams, merge: MergeConfig, n_categories: usize) -> Self {
        Self::with_catalog(Catalog::new(index), params, merge, n_categories)
    }

    /// Like [`new`](Self::new), starting from an existing catalog (e.g. one
    /// loaded from a snapshot).
    #[must_use]
    pub fn with_catalog(
        catalog: Catalog,
        params: HnswParams,
        merge: MergeConfig,
        n_categories: usize,
    ) -> Self {
        // An index loaded from a file may differ from the configured shape;
        // merges must extend it with its own.
        let base = catalog.index.base();
        let params = HnswParams {
            m: base.m(),
            metric: base.metric(),
            ..params
        };
        Self {
            current: ArcSwap::from_pointee(catalog),
            writer: Mutex::new(()),
            merging: AtomicBool::new(false),
            generation: AtomicU64::new(0),
            params,
            merge,
            n_categories,
            stats: CatalogStats::default(),
        }
    }

    /// The current snapshot. Lock-free; hold it for the whole request.
    #[must_use]
    pub fn load(&self) -> Guard<Arc<Catalog>> {
        self.current.load()
    }

    #[must_use]
    pub fn merge_config(&self) -> &MergeConfig {
        &self.merge
    }

    /// A counter bumped by every insert and merge.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// The current snapshot and its generation, read consistently.
    #[must_use]
    pub fn load_with_generation(&self) -> (Arc<Catalog>, u64) {
        let _w = self.writer.lock().unwrap_or_else(PoisonError::into_inner);
        (self.current.load_full(), self.generation())
    }

    /// Publishes `catalog`; the caller holds the writer lock.
    fn publish(&self, catalog: Catalog) {
        self.current.store(Arc::new(catalog));
        self.generation.fetch_add(1, Ordering::AcqRel);
    }

    /// Whether a background merge is running.
    #[must_use]
    pub fn merging(&self) -> bool {
        self.merging.load(Ordering::Acquire)
    }

    /// Validates and appends `items`, returning their ids. May start a
    /// background merge.
    pub fn insert(self: &Arc<Self>, items: &[NewItem]) -> Result<Range<u32>, InsertError> {
        if items.is_empty() || items.len() > MAX_INSERT_BATCH {
            return Err(InsertError::BadBatch(format!(
                "send between 1 and {MAX_INSERT_BATCH} items"
            )));
        }
        let dim = self.load().index.dim();
        let mut rows = Vec::with_capacity(items.len() * dim);
        for (index, item) in items.iter().enumerate() {
            let bad = |message: String| Err(InsertError::Invalid { index, message });
            if item.embedding.len() != dim {
                return bad(format!(
                    "embedding has {} values, the index has {dim}",
                    item.embedding.len()
                ));
            }
            if !item.embedding.iter().all(|x| x.is_finite()) {
                return bad("embedding has a non-finite value".into());
            }
            if item.category as usize >= self.n_categories {
                return bad(format!("category must be below {}", self.n_categories));
            }
            if !item.log_popularity.is_finite() || !item.age.is_finite() {
                return bad("features must be finite".into());
            }
            let start = rows.len();
            rows.extend_from_slice(&item.embedding);
            let v = &mut rows[start..];
            if v.iter().all(|&x| x == 0.0) {
                return bad("embedding is all zeros".into());
            }
            normalize(v);
        }

        let ids = {
            let _w = self.writer.lock().unwrap_or_else(PoisonError::into_inner);
            let cur = self.current.load_full();
            let delta = cur.index.delta_len();
            if delta + items.len() > self.merge.max_delta {
                self.stats.rejected.fetch_add(1, Ordering::Relaxed);
                return Err(InsertError::Backpressure {
                    delta,
                    limit: self.merge.max_delta,
                });
            }
            let index = cur
                .index
                .appended(&rows)
                .map_err(|e| InsertError::BadBatch(e.to_string()))?;
            let column = |f: fn(&NewItem) -> f32| items.iter().map(f).collect::<Vec<f32>>();
            let inserted = InsertedFeatures {
                category: cur
                    .inserted
                    .category
                    .appended(&items.iter().map(|i| i.category).collect::<Vec<_>>()),
                log_popularity: cur
                    .inserted
                    .log_popularity
                    .appended(&column(|i| i.log_popularity)),
                age: cur.inserted.age.appended(&column(|i| i.age)),
            };
            let first = cur.len() as u32;
            self.publish(Catalog {
                index,
                trained: cur.trained,
                inserted,
            });
            first..first + items.len() as u32
        };
        self.stats
            .inserted
            .fetch_add(items.len() as u64, Ordering::Relaxed);
        self.maybe_merge_in_background();
        Ok(ids)
    }

    fn maybe_merge_in_background(self: &Arc<Self>) {
        if self.load().index.delta_len() < self.merge.threshold {
            return;
        }
        if self.merging.swap(true, Ordering::AcqRel) {
            return; // one merge at a time; the next starts when it ends
        }
        let this = Arc::clone(self);
        let spawned = std::thread::Builder::new()
            .name("rankd-merge".into())
            .spawn(move || {
                if let Err(e) = this.merge_now() {
                    tracing::error!(error = %e, "index merge failed");
                }
                this.merging.store(false, Ordering::Release);
                // Inserts that arrived during the merge may already be over
                // the threshold again.
                this.maybe_merge_in_background();
            });
        if let Err(e) = spawned {
            tracing::error!(error = %e, "could not start index merge");
            self.merging.store(false, Ordering::Release);
        }
    }

    /// Merges the current delta into the graph and installs the result,
    /// on the calling thread. Returns the number of items merged.
    pub fn merge_now(&self) -> Result<usize, BuildError> {
        let snapshot = self.current.load_full();
        let pending = snapshot.index.delta_len();
        if pending == 0 {
            return Ok(0);
        }
        let start = Instant::now();
        let params = HnswParams {
            threads: self.merge.threads,
            ..self.params.clone()
        };
        let merged = match snapshot.index.merge(&params) {
            Ok(m) => Arc::new(m),
            Err(e) => {
                self.stats.merge_failures.fetch_add(1, Ordering::Relaxed);
                return Err(e);
            }
        };
        {
            let _w = self.writer.lock().unwrap_or_else(PoisonError::into_inner);
            let latest = self.current.load_full();
            self.publish(Catalog {
                index: latest.index.rebase(merged),
                trained: latest.trained,
                inserted: latest.inserted.clone(),
            });
        }
        self.stats.merges.fetch_add(1, Ordering::Relaxed);
        let ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.stats.last_merge_ns.store(ns, Ordering::Relaxed);
        self.stats.merge_ns_total.fetch_add(ns, Ordering::Relaxed);
        Ok(pending)
    }
}
