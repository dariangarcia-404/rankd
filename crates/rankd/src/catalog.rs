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
//!
//! Deleted items become tombstones in the snapshot, filtered inside the
//! graph walk; once `merge_threshold` of them are pending (or with the next
//! insert-triggered merge), the merge removes them from the graph and
//! re-links their neighbourhoods ([`rankd_hnsw::Hnsw::compact`]). Item ids
//! are never reused.
//!
//! With a write-ahead log attached ([`LiveCatalog::attach_wal`]), every
//! insert batch and delete is numbered (the catalog's `seq`) and appended to
//! the log under the writer lock before it is published, so the log's order
//! is the order the changes were applied in; see [`crate::wal`].

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use arc_swap::{ArcSwap, Guard};
use rankd_hnsw::{BuildError, Chunked, Hnsw, HnswParams, Quantization, Segments, normalize};
use serde::{Deserialize, Serialize};

use crate::features::FeatureStore;
use crate::wal::{self, Wal, WalOp};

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
    /// The write-ahead log could not record or flush the change.
    #[error("write-ahead log: {0}")]
    Durability(String),
}

/// Why a delete was refused.
#[derive(Debug, Clone, thiserror::Error, PartialEq, Eq)]
pub enum DeleteError {
    #[error("no item with id {0}")]
    Unknown(u32),
    #[error("item {0} was already deleted")]
    AlreadyDeleted(u32),
    /// The write-ahead log could not record or flush the change.
    #[error("write-ahead log: {0}")]
    Durability(String),
}

impl From<rankd_hnsw::DeleteError> for DeleteError {
    fn from(e: rankd_hnsw::DeleteError) -> Self {
        match e {
            rankd_hnsw::DeleteError::Unknown(id) => Self::Unknown(id),
            rankd_hnsw::DeleteError::AlreadyDeleted(id) => Self::AlreadyDeleted(id),
        }
    }
}

/// What [`LiveCatalog::merge_now`] did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MergeReport {
    /// Delta items inserted into the graph.
    pub inserted: usize,
    /// Deleted items removed from the graph and the delta.
    pub removed: usize,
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
    /// Sequence number of the last insert or delete applied (0: none since
    /// the artifacts); see [`crate::wal`].
    pub(crate) seq: u64,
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
            seq: 0,
        }
    }

    /// This catalog with its graph walk switched to `quantization` (see
    /// [`Hnsw::with_quantization`]); the graph is copied if it is shared.
    pub fn with_quantization(self, quantization: Quantization) -> Result<Self, BuildError> {
        if self.index.base().quantization() == quantization {
            return Ok(self);
        }
        self.map_graph(|g| g.with_quantization(quantization))
    }

    /// This catalog with the graph's f32 vectors moved to a temporary file
    /// in `dir` (see [`Hnsw::offload_to_dir`]); the graph must be quantised.
    /// The delta's vectors stay in memory.
    pub fn with_vectors_offloaded(self, dir: &std::path::Path) -> Result<Self, BuildError> {
        if self.index.base().is_offloaded() {
            return Ok(self);
        }
        self.map_graph(|g| g.offload_to_dir(dir))
    }

    /// This catalog with its graph replaced by `f(graph)` (the graph is
    /// copied if it is shared).
    fn map_graph(
        self,
        f: impl FnOnce(Hnsw) -> Result<Hnsw, BuildError>,
    ) -> Result<Self, BuildError> {
        let Self {
            index,
            trained,
            inserted,
            seq,
        } = self;
        let deleted: Vec<u32> = index.deleted_ids().collect();
        let (delta_first, delta) = (index.delta_first(), index.delta().to_vec());
        let base = Arc::clone(index.base());
        // The last reference, unless someone else holds the graph: then it
        // is copied.
        drop(index);
        let graph = f(Arc::unwrap_or_clone(base))?;
        let index = Segments::from_parts(Arc::new(graph), delta_first, &delta, &deleted)
            .expect("parts of a valid collection");
        Ok(Self {
            index,
            trained,
            inserted,
            seq,
        })
    }

    #[must_use]
    pub fn index(&self) -> &Segments {
        &self.index
    }

    /// Live items, trained and inserted (deleted ones excluded).
    #[must_use]
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// The id the next inserted item gets; ids are never reused.
    #[must_use]
    pub fn next_id(&self) -> u32 {
        self.index.next_id()
    }

    /// Whether `id` is a live item.
    #[must_use]
    pub fn contains(&self, id: u32) -> bool {
        self.index.is_live(id)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn trained(&self) -> usize {
        self.trained
    }

    /// Sequence number of the last insert or delete this version contains.
    #[must_use]
    pub fn seq(&self) -> u64 {
        self.seq
    }

    /// This catalog with `rows` (normalised, row-major) and their features
    /// appended, ids from `next_id()`, as change number `seq`.
    fn with_inserted(
        &self,
        rows: &[f32],
        category: &[u32],
        log_popularity: &[f32],
        age: &[f32],
        seq: u64,
    ) -> Result<Self, BuildError> {
        Ok(Self {
            index: self.index.appended(rows)?,
            trained: self.trained,
            inserted: InsertedFeatures {
                category: self.inserted.category.appended(category),
                log_popularity: self.inserted.log_popularity.appended(log_popularity),
                age: self.inserted.age.appended(age),
            },
            seq,
        })
    }

    /// Items inserted at runtime so far (including deleted ones).
    #[must_use]
    pub fn inserted(&self) -> usize {
        self.next_id() as usize - self.trained
    }

    /// Features of `id`, from the artifacts or from the insert. Kept for
    /// deleted items too (12 bytes each).
    ///
    /// # Panics
    /// Panics if `id >= next_id()`.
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

/// Merge policy for the delta and for deleted items.
///
/// Every request scans the whole delta, so `max_delta` is a latency bound:
/// 4,096 64-d vectors add a few tens of microseconds to retrieval. The
/// sustained insert rate is set by merge throughput (inserting into a graph
/// of 10^5 nodes costs on the order of 100 µs per item per thread), so
/// `threads` trades serving cores for insert capacity. `insert-bench`
/// measures both.
#[derive(Debug, Clone)]
pub struct MergeConfig {
    /// Start a background merge once the delta holds this many items, or
    /// this many deleted items wait to be removed from the graph.
    pub threshold: usize,
    /// Refuse inserts while the delta holds this many.
    pub max_delta: usize,
    /// Threads the merge inserts with (taken from the serving cores).
    pub threads: usize,
    /// With a quantised graph walk: a merge learns the SQ8 ranges or PQ
    /// codebooks again (from every vector in the merged graph) once the
    /// items added since they were learned have a mean quantisation error
    /// this many times that of the items they were learned from
    /// ([`rankd_hnsw::QuantizationDrift::ratio`]). 0 disables retraining.
    pub retrain_ratio: f32,
    /// ... and at least this many items were added since.
    pub retrain_min_items: usize,
    /// After a failed background merge the next attempt waits this long,
    /// doubling with each further failure up to `retry_max`; a merge that
    /// succeeds resets it. Without it a persistent failure (say, an
    /// unwritable vector directory) would retry in a tight loop.
    pub retry_min: Duration,
    pub retry_max: Duration,
}

impl MergeConfig {
    /// Checks settings that would otherwise fail only at run time: a
    /// `threshold` of 0, or one above `max_delta`, which would refuse every
    /// insert once the delta filled without ever starting a merge.
    /// Library users may still set `threshold` to `usize::MAX` to merge by
    /// hand ([`LiveCatalog::merge_now`]); the server validates its flags
    /// with this.
    pub fn validate(&self) -> Result<(), String> {
        if self.threshold == 0 {
            return Err("the merge threshold must be at least 1".into());
        }
        if self.max_delta == 0 {
            return Err("the limit on unmerged items must be at least 1".into());
        }
        if self.threshold > self.max_delta {
            return Err(format!(
                "the merge threshold ({}) is above the limit on unmerged items ({}): \
                 inserts would be refused before a merge ever started",
                self.threshold, self.max_delta
            ));
        }
        if self.retry_min.is_zero() || self.retry_min > self.retry_max {
            return Err("the merge retry delay must be positive and at most its maximum".into());
        }
        Ok(())
    }
}

impl Default for MergeConfig {
    fn default() -> Self {
        Self {
            threshold: 1_024,
            max_delta: 4_096,
            threads: 2,
            retrain_ratio: 2.0,
            retrain_min_items: 1_000,
            retry_min: Duration::from_secs(1),
            retry_max: Duration::from_secs(60),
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
    pub deleted: AtomicU64,
    /// Deleted items removed from the graph by merges.
    pub compacted: AtomicU64,
    /// Changes applied from the write-ahead log at start-up.
    pub replayed: AtomicU64,
    /// Merges that learned the quantisation codebook again.
    pub retrains: AtomicU64,
    /// Codebook drift ratio of the last merged graph, times 1,000 (0
    /// without quantisation).
    pub drift_ratio_milli: AtomicU64,
    /// Background merges that failed since the last one that succeeded.
    pub merge_failures_in_a_row: AtomicU64,
    /// How long the background merger waits before its next attempt after
    /// a failure, in milliseconds (0: no failure pending).
    pub merge_retry_ms: AtomicU64,
}

/// The published catalog and its writers.
#[derive(Debug)]
pub struct LiveCatalog {
    current: ArcSwap<Catalog>,
    /// Serialises writers (inserts, deletes and merge installs); readers
    /// never take it.
    writer: Mutex<()>,
    /// Serialises merges: a merge must be installed on the graph it was
    /// computed from.
    merge_lock: Mutex<()>,
    /// A background merge thread is running (merging, or waiting to retry
    /// a failed merge); at most one is.
    merge_thread: AtomicBool,
    /// A merge is computing right now.
    merging: AtomicBool,
    /// Bumped on every published change; the snapshot writer compares it
    /// with the generation it last saved.
    generation: AtomicU64,
    params: HnswParams,
    merge: MergeConfig,
    n_categories: usize,
    wal: OnceLock<Arc<Wal>>,
    /// With the graph's f32 vectors kept in a file: the directory each
    /// merged graph's vector file is written to.
    vector_dir: Option<std::path::PathBuf>,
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
            merge_lock: Mutex::new(()),
            merge_thread: AtomicBool::new(false),
            merging: AtomicBool::new(false),
            generation: AtomicU64::new(0),
            params,
            merge,
            n_categories,
            wal: OnceLock::new(),
            vector_dir: None,
            stats: CatalogStats::default(),
        }
    }

    /// This catalog with every merged graph's f32 vectors moved to a new
    /// temporary file in `dir` before it is installed (see
    /// [`Catalog::with_vectors_offloaded`]); a merge reads the current
    /// graph's vectors into memory for its duration.
    #[must_use]
    pub fn offloading_vectors_to(self, dir: std::path::PathBuf) -> Self {
        Self {
            vector_dir: Some(dir),
            ..self
        }
    }

    /// Where merged graphs' vector files go, if the vectors are offloaded.
    #[must_use]
    pub fn vector_dir(&self) -> Option<&std::path::Path> {
        self.vector_dir.as_deref()
    }

    /// The write-ahead log, if one is attached.
    #[must_use]
    pub fn wal(&self) -> Option<&Arc<Wal>> {
        self.wal.get()
    }

    /// Logs every later insert and delete to `wal`. Replay its records
    /// first ([`replay`](Self::replay)): the log must continue from the
    /// catalog's current sequence number.
    ///
    /// # Panics
    /// Panics if a log is already attached.
    pub fn attach_wal(&self, wal: Arc<Wal>) {
        let _w = self.writer.lock().unwrap_or_else(PoisonError::into_inner);
        wal.set_last_seq(self.current.load().seq);
        assert!(
            self.wal.set(wal).is_ok(),
            "a write-ahead log is already attached"
        );
    }

    /// Applies change `seq` read back from a write-ahead log. Records the
    /// catalog already contains (`seq` at most its own) are skipped and
    /// `Ok(false)` returned. Backpressure does not apply; merge when
    /// [`needs_merge`](Self::needs_merge) says so. Errors mean the log does
    /// not fit this catalog.
    pub fn replay(&self, seq: u64, op: &WalOp) -> Result<bool, String> {
        let _w = self.writer.lock().unwrap_or_else(PoisonError::into_inner);
        let cur = self.current.load_full();
        if seq <= cur.seq {
            return Ok(false);
        }
        if seq != cur.seq + 1 {
            return Err(format!(
                "the catalog holds changes up to {}, the log continues at {seq}",
                cur.seq
            ));
        }
        let next = match op {
            WalOp::Insert {
                first_id,
                rows,
                category,
                log_popularity,
                age,
            } => {
                if *first_id != cur.next_id() {
                    return Err(format!(
                        "change {seq} inserts ids from {first_id}, the catalog's next id is {}",
                        cur.next_id()
                    ));
                }
                if let Some(c) = category.iter().find(|&&c| c as usize >= self.n_categories) {
                    return Err(format!("change {seq}: category {c} out of range"));
                }
                if !rows
                    .iter()
                    .chain(log_popularity)
                    .chain(age)
                    .all(|x| x.is_finite())
                {
                    return Err(format!("change {seq}: non-finite value"));
                }
                cur.with_inserted(rows, category, log_popularity, age, seq)
                    .map_err(|e| format!("change {seq}: {e}"))?
            }
            WalOp::Delete { id } => Catalog {
                index: cur
                    .index
                    .delete(*id)
                    .map_err(|e| format!("change {seq}: {e}"))?,
                trained: cur.trained,
                inserted: cur.inserted.clone(),
                seq,
            },
        };
        self.publish(next);
        self.stats.replayed.fetch_add(1, Ordering::Relaxed);
        Ok(true)
    }

    /// Whether the delta is full enough that a merge should run before more
    /// changes are replayed.
    #[must_use]
    pub fn needs_merge(&self) -> bool {
        let index = &self.load().index;
        index.delta_len() >= self.merge.max_delta || index.pending_deletes() >= self.merge.max_delta
    }

    /// Starts a background merge if one is due (after replay).
    pub fn merge_if_due(self: &Arc<Self>) {
        self.maybe_merge_in_background();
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

    /// Whether a merge is computing (in the background or in
    /// [`merge_now`](Self::merge_now)). False while the background merger
    /// waits to retry a failed merge; see
    /// [`CatalogStats::merge_retry_ms`].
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
        // Backpressure is retryable; a batch that would not fit even into
        // an empty delta never will, so it is a client error instead.
        if items.len() > self.merge.max_delta {
            return Err(InsertError::BadBatch(format!(
                "a batch may hold at most {} items, the limit on unmerged items \
                 (--max-unmerged); split it",
                self.merge.max_delta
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
            // Finite values (checked above) always normalise unless they
            // are all zeros; the norm is computed without overflow or
            // underflow, so huge and subnormal values are fine. The check
            // after it guards the invariant every index row relies on.
            if !normalize(v) {
                return bad("embedding has zero norm (all values are 0)".into());
            }
            if !v.iter().all(|x| x.is_finite()) || v.iter().all(|&x| x == 0.0) {
                return bad("embedding cannot be normalised to unit length".into());
            }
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
            let column = |f: fn(&NewItem) -> f32| items.iter().map(f).collect::<Vec<f32>>();
            let category: Vec<u32> = items.iter().map(|i| i.category).collect();
            let (log_popularity, age) = (column(|i| i.log_popularity), column(|i| i.age));
            let seq = cur.seq + 1;
            let next = cur
                .with_inserted(&rows, &category, &log_popularity, &age, seq)
                .map_err(|e| InsertError::BadBatch(e.to_string()))?;
            let first = cur.next_id();
            if let Some(wal) = self.wal.get() {
                let record =
                    wal::encode_insert(seq, first, dim, &rows, &category, &log_popularity, &age);
                wal.append(seq, &record)
                    .map_err(|e| InsertError::Durability(e.to_string()))?;
            }
            self.publish(next);
            (first..first + items.len() as u32, seq)
        };
        let (ids, seq) = ids;
        self.stats
            .inserted
            .fetch_add(items.len() as u64, Ordering::Relaxed);
        // Flushed outside the writer lock, so concurrent writers share one
        // flush. The change is visible from here on even if the flush fails
        // (and the log then refuses further writes).
        if let Some(wal) = self.wal.get() {
            wal.commit(seq)
                .map_err(|e| InsertError::Durability(e.to_string()))?;
        }
        self.maybe_merge_in_background();
        Ok(ids)
    }

    /// Deletes item `id`: it is never returned again, from the next request
    /// on. It stays in the graph as a tombstone (still walked, never
    /// returned) until a merge removes it. May start a background merge.
    pub fn delete(self: &Arc<Self>, id: u32) -> Result<(), DeleteError> {
        let seq = {
            let _w = self.writer.lock().unwrap_or_else(PoisonError::into_inner);
            let cur = self.current.load_full();
            let index = cur.index.delete(id)?;
            let seq = cur.seq + 1;
            if let Some(wal) = self.wal.get() {
                wal.append(seq, &wal::encode_delete(seq, id))
                    .map_err(|e| DeleteError::Durability(e.to_string()))?;
            }
            self.publish(Catalog {
                index,
                trained: cur.trained,
                inserted: cur.inserted.clone(),
                seq,
            });
            seq
        };
        self.stats.deleted.fetch_add(1, Ordering::Relaxed);
        if let Some(wal) = self.wal.get() {
            wal.commit(seq)
                .map_err(|e| DeleteError::Durability(e.to_string()))?;
        }
        self.maybe_merge_in_background();
        Ok(())
    }

    /// Whether the delta or the deleted items have reached the threshold.
    fn merge_due(&self) -> bool {
        let index = &self.load().index;
        index.delta_len() >= self.merge.threshold || index.pending_deletes() >= self.merge.threshold
    }

    fn maybe_merge_in_background(self: &Arc<Self>) {
        if !self.merge_due() {
            return;
        }
        if self.merge_thread.swap(true, Ordering::AcqRel) {
            // One merge thread at a time; it re-checks when a merge ends,
            // and after a failure it retries on its own schedule.
            return;
        }
        let this = Arc::clone(self);
        let spawned = std::thread::Builder::new()
            .name("rankd-merge".into())
            .spawn(move || this.merge_loop());
        if let Err(e) = spawned {
            tracing::error!(error = %e, "could not start index merge");
            self.merge_thread.store(false, Ordering::Release);
        }
    }

    /// The background merger: merges while one is due (inserts that arrive
    /// during a merge may already be over the threshold again), waiting
    /// with exponential backoff after each failure.
    fn merge_loop(self: Arc<Self>) {
        let mut delay = self.merge.retry_min;
        loop {
            match self.merge_now() {
                // Nothing to merge (only with a threshold of 0, which
                // `MergeConfig::validate` refuses): do not spin.
                Ok(report) if report == MergeReport::default() => break,
                Ok(_) => delay = self.merge.retry_min,
                Err(e) => {
                    let failures = self
                        .stats
                        .merge_failures_in_a_row
                        .fetch_add(1, Ordering::Relaxed)
                        + 1;
                    let ms = u64::try_from(delay.as_millis()).unwrap_or(u64::MAX);
                    self.stats.merge_retry_ms.store(ms, Ordering::Relaxed);
                    tracing::error!(
                        error = %e,
                        failures_in_a_row = failures,
                        retry_in_s = delay.as_secs_f64(),
                        "index merge failed"
                    );
                    std::thread::sleep(delay);
                    delay = delay.saturating_mul(2).min(self.merge.retry_max);
                }
            }
            if !self.merge_due() {
                break;
            }
        }
        self.merge_thread.store(false, Ordering::Release);
        // A change that arrived between the last check and clearing the
        // flag found the thread still running and did not start one.
        self.maybe_merge_in_background();
    }

    /// Merges the current delta into the graph and removes deleted items
    /// from it, then installs the result, on the calling thread.
    pub fn merge_now(&self) -> Result<MergeReport, BuildError> {
        let _m = self
            .merge_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let snapshot = self.current.load_full();
        let index = &snapshot.index;
        if index.delta_len() == 0 && index.pending_deletes() == 0 {
            return Ok(MergeReport::default());
        }
        self.merging.store(true, Ordering::Release);
        let result = self.merge_snapshot(&snapshot);
        self.merging.store(false, Ordering::Release);
        if result.is_ok() {
            if self
                .stats
                .merge_failures_in_a_row
                .swap(0, Ordering::Relaxed)
                > 0
            {
                tracing::info!("index merge succeeded again");
            }
            self.stats.merge_retry_ms.store(0, Ordering::Relaxed);
        }
        result
    }

    /// The body of [`merge_now`](Self::merge_now); the caller holds the
    /// merge lock.
    fn merge_snapshot(&self, snapshot: &Catalog) -> Result<MergeReport, BuildError> {
        let index = &snapshot.index;
        let report = MergeReport {
            inserted: (index.delta_first()..index.next_id())
                .filter(|&id| !index.is_deleted(id))
                .count(),
            removed: index.pending_deletes(),
        };
        let start = Instant::now();
        let params = HnswParams {
            threads: self.merge.threads,
            ..self.params.clone()
        };
        let mut merged = match snapshot.index.merge(&params) {
            Ok(m) => m,
            Err(e) => {
                self.stats.merge_failures.fetch_add(1, Ordering::Relaxed);
                return Err(e);
            }
        };
        if let Some(drift) = merged.index.quantization_drift() {
            let ratio = drift.ratio();
            if self.merge.retrain_ratio > 0.0
                && drift.new_items >= self.merge.retrain_min_items
                && ratio > self.merge.retrain_ratio
            {
                let t = Instant::now();
                merged.index = match merged.index.retrain_quantization(self.merge.threads) {
                    Ok(index) => index,
                    Err(e) => {
                        self.stats.merge_failures.fetch_add(1, Ordering::Relaxed);
                        return Err(e);
                    }
                };
                self.stats.retrains.fetch_add(1, Ordering::Relaxed);
                tracing::info!(
                    drift_ratio = ratio,
                    new_items = drift.new_items,
                    seconds = t.elapsed().as_secs_f64(),
                    "quantisation codebook retrained"
                );
            }
            let now = merged.index.quantization_drift().map_or(0.0, |d| d.ratio());
            self.stats
                .drift_ratio_milli
                .store((f64::from(now) * 1e3) as u64, Ordering::Relaxed);
        }
        if let Some(dir) = &self.vector_dir {
            // The merge ran on a resident copy; free it again. The previous
            // graph's file goes when the last request holding it ends.
            merged.index = match merged.index.offload_to_dir(dir) {
                Ok(index) => index,
                Err(e) => {
                    self.stats.merge_failures.fetch_add(1, Ordering::Relaxed);
                    return Err(e);
                }
            };
        }
        {
            let _w = self.writer.lock().unwrap_or_else(PoisonError::into_inner);
            let latest = self.current.load_full();
            self.publish(Catalog {
                index: latest.index.rebase(merged),
                trained: latest.trained,
                inserted: latest.inserted.clone(),
                seq: latest.seq,
            });
        }
        self.stats.merges.fetch_add(1, Ordering::Relaxed);
        self.stats
            .compacted
            .fetch_add(report.removed as u64, Ordering::Relaxed);
        let ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.stats.last_merge_ns.store(ns, Ordering::Relaxed);
        self.stats.merge_ns_total.fetch_add(ns, Ordering::Relaxed);
        Ok(report)
    }
}
