//! The request pipeline:
//!
//! 1. **user tower**: user id + segment -> unit-norm query vector;
//! 2. **retrieve**: HNSW top-N over item embeddings (cosine);
//! 3. **features**: join user and item features into the ranker's input;
//! 4. **rank**: one batched DLRM forward pass over all N candidates;
//! 5. **rerank**: MMR over the best-scored pool -> top-K.

use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use arc_swap::Guard;
use rankd_hnsw::{Hnsw, HnswParams, Metric, Neighbor, SearchScratch};
use serde::{Deserialize, Serialize};

use crate::artifacts::{ArtifactError, Manifest, TensorFile};
use crate::catalog::{Catalog, DeleteError, InsertError, LiveCatalog, MergeConfig, NewItem};
use crate::features::FeatureStore;
use crate::mmr::{mmr, top_k_indices};
use crate::model::{RankError, Ranker, RankerBatch, RankerScratch, UserTower};
use crate::snapshot::{self, Crc32, SavedSnapshot, SnapshotError};
use crate::wal::{FsyncPolicy, Wal, WalError};

/// Limits on request parameters; requests outside them are rejected rather
/// than allowed to consume unbounded CPU.
pub const MAX_K: usize = 500;
pub const MAX_CANDIDATES: usize = 5_000;
pub const MAX_EF_SEARCH: usize = 10_000;
pub const MAX_EXCLUDE: usize = 10_000;

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub hnsw: HnswParams,
    /// Beam width used when a request does not set `ef_search`.
    pub default_ef_search: usize,
    /// If set, load the index from this file when it exists, else build it
    /// and write it here. Items inserted at runtime are not written back.
    pub index_cache: Option<PathBuf>,
    /// When items inserted at runtime are merged into the graph.
    pub merge: MergeConfig,
    /// Catalog snapshot (graph, delta, inserted items' features). If the
    /// file exists the catalog is loaded from it instead of built from the
    /// artifacts; [`Engine::save_snapshot`] writes it. Takes precedence over
    /// `index_cache`.
    pub snapshot: Option<PathBuf>,
    /// Write-ahead log of inserts and deletes, replayed on top of the
    /// snapshot at load and cut back after every snapshot.
    pub wal: Option<WalConfig>,
    /// Where the graph's f32 vectors live while serving.
    pub vectors: VectorStorage,
}

/// Where the item index keeps its f32 vectors.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum VectorStorage {
    /// In memory, beside the graph (and the codes, with quantisation).
    #[default]
    Memory,
    /// In a temporary file in `dir`, unlinked as soon as it is open (see
    /// [`rankd_hnsw::VectorFile::create_temporary`]); only the graph and
    /// the codes stay in memory. Needs quantisation: the graph walk runs on
    /// the codes and the whole beam is re-scored with rows read from the
    /// file, so results are the same as with the vectors in memory. MMR
    /// reads the re-rank pool's rows from the file; merges read every
    /// vector into memory for their duration and write a new file;
    /// snapshots stream the rows from the file.
    OnDisk { dir: PathBuf },
}

/// Where the write-ahead log lives and when it is flushed.
#[derive(Debug, Clone)]
pub struct WalConfig {
    pub path: PathBuf,
    pub fsync: FsyncPolicy,
}

/// What replaying the write-ahead log at load did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReplayReport {
    /// Records in the log.
    pub records: usize,
    /// Records applied (the rest were already in the snapshot).
    pub applied: usize,
    /// Bytes of a torn final record that were dropped.
    pub torn_bytes: usize,
    /// Merges run during replay to bound the delta.
    pub merges: usize,
    /// The log was in this older format and was rewritten in the current
    /// one before replay.
    pub migrated_from: Option<u32>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            hnsw: HnswParams {
                metric: Metric::InnerProduct,
                ..HnswParams::default()
            },
            default_ef_search: 128,
            index_cache: None,
            merge: MergeConfig::default(),
            snapshot: None,
            wal: None,
            vectors: VectorStorage::Memory,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error(transparent)]
    Artifact(#[from] ArtifactError),
    #[error("building index: {0}")]
    Index(#[from] rankd_hnsw::BuildError),
    #[error("index cache {path}: {message}")]
    IndexCache { path: PathBuf, message: String },
    #[error("snapshot {path}: {source}")]
    Snapshot {
        path: PathBuf,
        source: SnapshotError,
    },
    #[error("no snapshot path is configured")]
    NoSnapshotPath,
    #[error("write-ahead log {path}: {message}")]
    Wal { path: PathBuf, message: String },
    #[error("unknown user {0}")]
    UnknownUser(u32),
    #[error("invalid request: {0}")]
    InvalidRequest(String),
    #[error("ranker: {0}")]
    Rank(#[from] RankError),
    #[error("invalid configuration: {0}")]
    Config(String),
    #[error("reading the vector file: {0}")]
    VectorFile(std::io::Error),
}

fn default_k() -> usize {
    10
}
fn default_candidates() -> usize {
    200
}
fn default_diversity() -> f32 {
    0.2
}
/// The MMR pool when a request does not set one: `max(this, k)`.
pub const DEFAULT_RERANK_POOL: usize = 100;

/// A recommendation request. Only `user_id` is required.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub user_id: u32,
    /// Number of items to return.
    #[serde(default = "default_k")]
    pub k: usize,
    /// Number of candidates retrieved from the index and scored by the ranker.
    #[serde(default = "default_candidates")]
    pub candidates: usize,
    /// HNSW beam width; defaults to the engine's configured value.
    #[serde(default)]
    pub ef_search: Option<usize>,
    /// 0 = rank purely by predicted relevance; larger values trade relevance
    /// for less similar results (MMR with lambda = 1 - diversity).
    #[serde(default = "default_diversity")]
    pub diversity: f32,
    /// MMR runs over this many of the best-scored candidates; at least `k`.
    /// Unset: `max(DEFAULT_RERANK_POOL, k)` (see [`Request::rerank_pool`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rerank_pool: Option<usize>,
    /// Item ids that must not be returned (e.g. already consumed).
    #[serde(default)]
    pub exclude: Vec<u32>,
}

impl Request {
    #[must_use]
    pub fn for_user(user_id: u32) -> Self {
        Self {
            user_id,
            k: default_k(),
            candidates: default_candidates(),
            ef_search: None,
            diversity: default_diversity(),
            rerank_pool: None,
            exclude: Vec::new(),
        }
    }

    /// The MMR pool this request re-ranks: `rerank_pool` if set, else
    /// `max(DEFAULT_RERANK_POOL, k)`, so every valid `k` works by default.
    #[must_use]
    pub fn rerank_pool(&self) -> usize {
        self.rerank_pool
            .unwrap_or_else(|| DEFAULT_RERANK_POOL.max(self.k))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Recommendation {
    pub item_id: u32,
    /// Ranker click probability.
    pub score: f32,
    /// Two-tower cosine similarity between user and item.
    pub retrieval_score: f32,
}

/// Wall-clock time per pipeline stage, in nanoseconds.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct StageTimings {
    pub user_tower_ns: u64,
    pub retrieve_ns: u64,
    pub features_ns: u64,
    pub rank_ns: u64,
    pub rerank_ns: u64,
    pub total_ns: u64,
}

impl StageTimings {
    /// Stage names and durations, in pipeline order (total last).
    #[must_use]
    pub fn stages(&self) -> [(&'static str, u64); 6] {
        [
            ("user_tower", self.user_tower_ns),
            ("retrieve", self.retrieve_ns),
            ("features", self.features_ns),
            ("rank", self.rank_ns),
            ("rerank", self.rerank_ns),
            ("total", self.total_ns),
        ]
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Response {
    pub user_id: u32,
    pub items: Vec<Recommendation>,
    /// Candidates retrieved and scored.
    pub candidates: usize,
    pub timings: StageTimings,
}

/// Per-thread reusable buffers for [`Engine::recommend`].
#[derive(Debug, Default)]
pub struct Scratch {
    user_vec: Vec<f32>,
    search: SearchScratch,
    hits: Vec<Neighbor>,
    exclude: Vec<u32>,
    dense: Vec<f32>,
    user_ids: Vec<u32>,
    item_ids: Vec<u32>,
    /// Ranker embedding rows: the item id, or the cold-start row for items
    /// inserted after training.
    ranker_item_ids: Vec<u32>,
    segments: Vec<u32>,
    categories: Vec<u32>,
    logits: Vec<f32>,
    ranker: RankerScratch,
    relevance: Vec<f32>,
    picked: Vec<usize>,
    /// The re-rank pool's vectors, when they have to be read from a file.
    pool_vectors: Vec<f32>,
    row_bytes: Vec<u8>,
}

/// Everything needed to serve requests; share it with `Arc<Engine>`. The
/// models and trained features are immutable; the item catalog grows through
/// [`Engine::insert_items`] and is read without locks (see [`crate::catalog`]).
#[derive(Debug)]
pub struct Engine {
    manifest: Manifest,
    user_tower: UserTower,
    ranker: Ranker,
    features: FeatureStore,
    catalog: Arc<LiveCatalog>,
    config: EngineConfig,
    index_build_time: Option<Duration>,
    /// CRC-32 of `manifest.json`, recorded in snapshots.
    manifest_crc: u32,
    /// Serialises snapshot writes; holds the catalog generation last saved.
    saved_generation: Mutex<Option<u64>>,
    replay: Option<ReplayReport>,
}

/// Opens the log, applies the records `catalog` lacks (merging whenever the
/// delta fills up), and attaches the log for later changes.
fn replay_wal(
    catalog: &Arc<LiveCatalog>,
    config: &WalConfig,
    manifest_crc: u32,
    dim: usize,
) -> Result<ReplayReport, EngineError> {
    let err = |message: String| EngineError::Wal {
        path: config.path.clone(),
        message,
    };
    let opened = Wal::open(&config.path, manifest_crc, dim, config.fsync)
        .map_err(|e: WalError| err(e.to_string()))?;
    let mut report = ReplayReport {
        records: opened.records.len(),
        torn_bytes: opened.torn_bytes,
        migrated_from: opened.migrated_from,
        ..ReplayReport::default()
    };
    let snapshot_seq = catalog.load().seq();
    if let Some(&(first, _)) = opened.records.first() {
        let have = snapshot_seq;
        if first > have + 1 {
            return Err(err(format!(
                "the log starts at change {first} but the catalog holds changes up to {have}; \
                 changes {} to {} are missing (was the snapshot replaced or deleted?)",
                have + 1,
                first - 1
            )));
        }
    }
    for (seq, op) in &opened.records {
        if catalog.replay(*seq, op).map_err(err)? {
            report.applied += 1;
        }
        if catalog.needs_merge() {
            catalog.merge_now()?;
            report.merges += 1;
        }
    }
    let wal = opened.wal;
    // A log whose every record the snapshot already holds (a cut after the
    // last snapshot did not happen) is cut now, so that the next append's
    // number follows the file's last one. Never when records were applied:
    // those exist only in the log.
    if report.applied == 0
        && wal.last_seq() <= snapshot_seq
        && wal.file_len() > crate::wal::HEADER_LEN as u64
    {
        wal.truncate_through(snapshot_seq)
            .map_err(|e: WalError| err(e.to_string()))?;
    }
    catalog.attach_wal(wal);
    catalog.merge_if_due();
    Ok(report)
}

fn nanos(d: Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl Engine {
    /// Loads all artifacts from `dir` and builds (or loads) the item index.
    pub fn load(dir: &Path, config: EngineConfig) -> Result<Self, EngineError> {
        let manifest = Manifest::load(dir)?;
        let manifest_path = dir.join("manifest.json");
        let manifest_crc = Crc32::checksum(&std::fs::read(&manifest_path).map_err(|source| {
            ArtifactError::Io {
                path: manifest_path.clone(),
                source,
            }
        })?);
        if let VectorStorage::OnDisk { dir } = &config.vectors {
            if config.hnsw.quantization == rankd_hnsw::Quantization::None {
                return Err(EngineError::Config(
                    "keeping the vectors on disk needs a quantised graph walk \
                     (sq8, pq or opq): the walk runs on the codes"
                        .into(),
                ));
            }
            if !dir.is_dir() {
                return Err(EngineError::Config(format!(
                    "the vector directory {} does not exist",
                    dir.display()
                )));
            }
        }
        let user_tower = UserTower::load(dir, &manifest)?;
        let ranker = Ranker::load(dir, &manifest)?;
        let features = FeatureStore::load(dir, &manifest)?;
        let (n, dim) = (manifest.n_items, manifest.item_embeddings.dim);

        let (catalog, index_build_time, saved) =
            if let Some(path) = config.snapshot.as_ref().filter(|p| p.exists()) {
                let snap_err = |source: SnapshotError| EngineError::Snapshot {
                    path: path.clone(),
                    source,
                };
                let catalog =
                    snapshot::load(path, manifest_crc, manifest.n_categories).map_err(snap_err)?;
                if catalog.trained() != n || catalog.index().dim() != dim {
                    return Err(snap_err(SnapshotError::Corrupt(format!(
                        "{} trained items of dimension {}, artifacts have {n} x {dim}",
                        catalog.trained(),
                        catalog.index().dim()
                    ))));
                }
                let catalog = catalog.with_quantization(config.hnsw.quantization)?;
                (catalog, None, Some(0))
            } else {
                // A cached graph is reused whatever its quantisation; the
                // codes are re-derived if the configured one differs (the
                // graph does not depend on it).
                let cached = match &config.index_cache {
                    Some(path) if path.exists() => Some(
                        load_index(path, n, dim)?.with_quantization(config.hnsw.quantization)?,
                    ),
                    _ => None,
                };
                let (index, index_build_time) = match cached {
                    Some(index) => (index, None),
                    None => {
                        let mut f = TensorFile::load(dir, &manifest.item_embeddings.file)?;
                        let emb = f.take_f32("item_embeddings", &[n, dim])?;
                        let start = Instant::now();
                        let index = Hnsw::build(emb, dim, &config.hnsw)?;
                        let elapsed = start.elapsed();
                        if let Some(path) = &config.index_cache {
                            save_index(&index, path)?;
                        }
                        (index, Some(elapsed))
                    }
                };
                // Nothing saved yet: the first save writes even if
                // unchanged, so the next start skips the build.
                (Catalog::new(index), index_build_time, None)
            };
        let (catalog, vector_dir) = match &config.vectors {
            VectorStorage::Memory => (catalog, None),
            VectorStorage::OnDisk { dir } => {
                (catalog.with_vectors_offloaded(dir)?, Some(dir.clone()))
            }
        };
        let mut live = LiveCatalog::with_catalog(
            catalog,
            config.hnsw.clone(),
            config.merge.clone(),
            manifest.n_categories,
        );
        if let Some(dir) = vector_dir {
            live = live.offloading_vectors_to(dir);
        }
        let catalog = Arc::new(live);
        let replay = match &config.wal {
            Some(w) => Some(replay_wal(&catalog, w, manifest_crc, dim)?),
            None => None,
        };
        // Replayed changes are not in the snapshot yet.
        let saved = saved.filter(|_| replay.is_none_or(|r| r.applied == 0));
        Ok(Self {
            manifest,
            user_tower,
            ranker,
            features,
            catalog,
            config,
            index_build_time,
            manifest_crc,
            saved_generation: Mutex::new(saved),
            replay,
        })
    }

    /// Writes the current catalog to the configured snapshot path (see
    /// [`crate::snapshot`]), unless `only_if_changed` and nothing changed
    /// since the last save. Serving continues meanwhile: the snapshot is an
    /// immutable catalog version, and concurrent saves queue on a mutex.
    /// Returns `None` if nothing was written.
    pub fn save_snapshot(
        &self,
        only_if_changed: bool,
    ) -> Result<Option<SavedSnapshot>, EngineError> {
        let path = self
            .config
            .snapshot
            .as_ref()
            .ok_or(EngineError::NoSnapshotPath)?;
        let mut saved = self
            .saved_generation
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let (catalog, generation) = self.catalog.load_with_generation();
        if only_if_changed && *saved == Some(generation) {
            return Ok(None);
        }
        let info = snapshot::save(&catalog, self.manifest_crc, path).map_err(|source| {
            EngineError::Snapshot {
                path: path.clone(),
                source,
            }
        })?;
        *saved = Some(generation);
        // The snapshot is durable: the log need only keep what came after.
        if let Some(wal) = self.catalog.wal() {
            wal.truncate_through(catalog.seq())
                .map_err(|e| EngineError::Wal {
                    path: wal.path().to_owned(),
                    message: e.to_string(),
                })?;
        }
        Ok(Some(info))
    }

    /// What replaying the write-ahead log at load did, if one is configured.
    #[must_use]
    pub fn wal_replay(&self) -> Option<ReplayReport> {
        self.replay
    }

    /// The write-ahead log, if one is configured.
    #[must_use]
    pub fn wal(&self) -> Option<&Arc<Wal>> {
        self.catalog.wal()
    }

    #[must_use]
    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// The live item catalog (index plus inserted items' features).
    #[must_use]
    pub fn catalog(&self) -> &Arc<LiveCatalog> {
        &self.catalog
    }

    /// The current catalog snapshot.
    #[must_use]
    pub fn items(&self) -> Guard<Arc<Catalog>> {
        self.catalog.load()
    }

    /// Adds items to the catalog; they are retrievable by the next request.
    /// Returns their ids.
    pub fn insert_items(&self, items: &[NewItem]) -> Result<Range<u32>, InsertError> {
        self.catalog.insert(items)
    }

    /// Deletes an item; it is not returned from the next request on.
    pub fn delete_item(&self, id: u32) -> Result<(), DeleteError> {
        self.catalog.delete(id)
    }

    #[must_use]
    pub fn ranker(&self) -> &Ranker {
        &self.ranker
    }

    #[must_use]
    pub fn user_tower(&self) -> &UserTower {
        &self.user_tower
    }

    /// Features of the trained users and items (inserted items' features
    /// are in the catalog).
    #[must_use]
    pub fn features(&self) -> &FeatureStore {
        &self.features
    }

    #[must_use]
    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// CRC-32 of the artifacts' `manifest.json`; snapshots record it.
    #[must_use]
    pub fn manifest_crc(&self) -> u32 {
        self.manifest_crc
    }

    /// Time spent building the index at load, or `None` if it came from a
    /// cache or snapshot.
    #[must_use]
    pub fn index_build_time(&self) -> Option<Duration> {
        self.index_build_time
    }

    #[must_use]
    pub fn n_users(&self) -> usize {
        self.features.n_users()
    }

    /// Items in the catalog, including inserted ones.
    #[must_use]
    pub fn n_items(&self) -> usize {
        self.catalog.load().len()
    }

    /// The user tower's query vector for `user`.
    pub fn user_embedding(&self, user: u32) -> Result<Vec<f32>, EngineError> {
        let segment = *self
            .features
            .user_segment
            .get(user as usize)
            .ok_or(EngineError::UnknownUser(user))?;
        let mut v = vec![0.0; self.user_tower.dim()];
        self.user_tower.embed(user, segment, &mut v);
        Ok(v)
    }

    fn validate(&self, req: &Request) -> Result<(), EngineError> {
        let bad = |msg: String| Err(EngineError::InvalidRequest(msg));
        if req.user_id as usize >= self.n_users() {
            return Err(EngineError::UnknownUser(req.user_id));
        }
        if req.k == 0 || req.k > MAX_K {
            return bad(format!("k must be in 1..={MAX_K}"));
        }
        if req.candidates < req.k || req.candidates > MAX_CANDIDATES {
            return bad(format!("candidates must be in k..={MAX_CANDIDATES}"));
        }
        if req
            .ef_search
            .is_some_and(|ef| ef == 0 || ef > MAX_EF_SEARCH)
        {
            return bad(format!("ef_search must be in 1..={MAX_EF_SEARCH}"));
        }
        if !(0.0..=1.0).contains(&req.diversity) {
            return bad("diversity must be in [0, 1]".into());
        }
        if req.rerank_pool.is_some_and(|pool| pool < req.k) {
            return bad("rerank_pool must be at least k".into());
        }
        if req.exclude.len() > MAX_EXCLUDE {
            return bad(format!("at most {MAX_EXCLUDE} excluded items"));
        }
        Ok(())
    }

    /// Runs the full pipeline for one request.
    pub fn recommend(&self, req: &Request, s: &mut Scratch) -> Result<Response, EngineError> {
        self.validate(req)?;
        let t0 = Instant::now();
        let user = req.user_id;
        let f = &self.features;
        // One snapshot for the whole request: every id it retrieves has a
        // vector and features in it, whatever is inserted meanwhile.
        let items = self.catalog.load();

        // 1. User tower.
        let segment = f.user_segment[user as usize];
        s.user_vec.resize(self.user_tower.dim(), 0.0);
        self.user_tower.embed(user, segment, &mut s.user_vec);
        let t1 = Instant::now();

        // 2. Retrieval. Excluded ids are filtered inside the graph walk, so
        //    they do not use up candidate slots.
        s.exclude.clone_from(&req.exclude);
        s.exclude.sort_unstable();
        let ef = req.ef_search.unwrap_or(self.config.default_ef_search);
        let exclude = &s.exclude;
        let filter = |id: u32| exclude.binary_search(&id).is_err();
        items.index().search_with(
            &s.user_vec,
            req.candidates,
            ef,
            &filter,
            &mut s.search,
            &mut s.hits,
        );
        let t2 = Instant::now();

        // 3. Feature join. Position is fixed at the top slot at serving time,
        //    so scores are comparable and free of the logged position bias.
        let n = s.hits.len();
        let n_dense = self.ranker.n_dense();
        s.dense.clear();
        s.dense.reserve(n * n_dense);
        s.item_ids.clear();
        s.ranker_item_ids.clear();
        s.categories.clear();
        let activity = f.user_log_activity[user as usize];
        let cold_start = self.ranker.cold_start_item();
        for hit in &s.hits {
            let item = items.features(f, hit.id);
            s.item_ids.push(hit.id);
            s.ranker_item_ids
                .push(if (hit.id as usize) < items.trained() {
                    hit.id
                } else {
                    cold_start
                });
            s.categories.push(item.category);
            s.dense.extend_from_slice(&[
                activity,
                item.log_popularity,
                item.age,
                1.0 - hit.distance, // cosine similarity
                0.0,
            ]);
        }
        s.user_ids.clear();
        s.user_ids.resize(n, user);
        s.segments.clear();
        s.segments.resize(n, segment);
        let t3 = Instant::now();

        // 4. Ranking: one batched forward pass.
        let batch = RankerBatch {
            dense: &s.dense,
            user_id: &s.user_ids,
            item_id: &s.ranker_item_ids,
            user_segment: &s.segments,
            item_category: &s.categories,
        };
        self.ranker.forward(&batch, &mut s.ranker, &mut s.logits)?;
        let t4 = Instant::now();

        // 5. Re-rank: MMR over the best `rerank_pool` candidates, with
        //    relevance min-max scaled to [0, 1] within the pool so that
        //    `diversity` means the same thing whatever the score range.
        let pool = top_k_indices(&s.logits, req.rerank_pool());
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
        let index = items.index();
        let item_ids = &s.item_ids;
        let lambda = 1.0 - req.diversity;
        if index.base().is_offloaded() && lambda < 1.0 {
            // The pool's rows come from the vector file (the delta's from
            // memory); read each once.
            let dim = index.dim();
            s.pool_vectors.resize(pool.len() * dim, 0.0);
            for (p, row) in pool.iter().zip(s.pool_vectors.chunks_exact_mut(dim)) {
                // Usually read already by the retrieval's re-score.
                match s.search.rescored_row(item_ids[*p]) {
                    Some(v) => row.copy_from_slice(v),
                    None => {
                        index
                            .read_vector(item_ids[*p], &mut s.row_bytes, row)
                            .map_err(EngineError::VectorFile)?;
                    }
                }
            }
            let rows = &s.pool_vectors;
            mmr(
                &scaled,
                |p| &rows[p * dim..(p + 1) * dim],
                req.k,
                lambda,
                &mut s.picked,
            );
        } else {
            mmr(
                &scaled,
                |p| index.vector(item_ids[pool[p]]),
                req.k,
                lambda,
                &mut s.picked,
            );
        }
        let items = s
            .picked
            .iter()
            .map(|&p| {
                let c = pool[p];
                Recommendation {
                    item_id: s.item_ids[c],
                    score: s.relevance[p],
                    retrieval_score: 1.0 - s.hits[c].distance,
                }
            })
            .collect();
        let t5 = Instant::now();

        Ok(Response {
            user_id: user,
            items,
            candidates: n,
            timings: StageTimings {
                user_tower_ns: nanos(t1 - t0),
                retrieve_ns: nanos(t2 - t1),
                features_ns: nanos(t3 - t2),
                rank_ns: nanos(t4 - t3),
                rerank_ns: nanos(t5 - t4),
                total_ns: nanos(t5 - t0),
            },
        })
    }
}

fn load_index(path: &Path, n: usize, dim: usize) -> Result<Hnsw, EngineError> {
    let err = |message: String| EngineError::IndexCache {
        path: path.to_owned(),
        message,
    };
    let file = File::open(path).map_err(|e| err(e.to_string()))?;
    let index = Hnsw::read_from(&mut BufReader::new(file)).map_err(|e| err(e.to_string()))?;
    if index.len() != n || index.dim() != dim {
        return Err(err(format!(
            "index has {} x {} vectors, artifacts have {n} x {dim}",
            index.len(),
            index.dim()
        )));
    }
    Ok(index)
}

fn save_index(index: &Hnsw, path: &Path) -> Result<(), EngineError> {
    let err = |e: std::io::Error| EngineError::IndexCache {
        path: path.to_owned(),
        message: e.to_string(),
    };
    let file = File::create(path).map_err(err)?;
    let mut w = BufWriter::new(file);
    index.write_to(&mut w).map_err(err)?;
    std::io::Write::flush(&mut w).map_err(err)
}
