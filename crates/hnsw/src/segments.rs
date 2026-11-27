//! Online inserts and deletes: a frozen graph, an append-only delta, and
//! tombstones.
//!
//! [`Segments`] is an immutable snapshot of a changing collection. Ids are
//! assigned in insertion order and never reused. The frozen [`Hnsw`] holds
//! the items up to [`delta_first`](Segments::delta_first) that have not
//! been removed by compaction (its labels are the ids), and the delta holds
//! the vectors appended since, with ids `delta_first..next_id`. A query
//! searches the graph and scans the delta exactly, and merges the two result
//! lists. Appending returns a new snapshot that shares all full chunks of
//! the delta with the old one, so readers holding the old snapshot are never
//! disturbed and never wait.
//!
//! Deleting an item sets its bit in a tombstone set (also shared in
//! chunks). Tombstoned items are filtered inside the graph walk, like any
//! filter: they are still expanded, so the graph stays navigable around
//! them, but never enter the result set.
//!
//! [`Segments::merge`] builds a new frozen graph off the query path: the
//! tombstoned nodes are removed and their neighbourhoods re-linked
//! ([`Hnsw::compact`]), then the live delta rows are inserted
//! ([`Hnsw::extend_labeled`]). [`Segments::rebase`] swaps it in under
//! whatever has been appended or deleted in the meantime. How snapshots are
//! published to concurrent readers is left to the caller (the serving crate
//! uses an atomically swapped `Arc`).

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fmt;
use std::sync::Arc;

use crate::distance::{Distance, InnerProductDistance, L2Distance};
use crate::search::Cand;
use crate::{BuildError, Hnsw, HnswParams, Metric, Neighbor, SCRATCH, SearchScratch};

/// A persistent append-only sequence stored in fixed-size shared chunks.
/// [`appended`](Self::appended) copies at most one partial chunk plus the
/// chunk table; every full chunk is shared between the old and new value.
#[derive(Clone)]
pub struct Chunked<T> {
    chunk_len: usize,
    full: Vec<Arc<[T]>>,
    tail: Arc<[T]>,
}

impl<T: Copy> fmt::Debug for Chunked<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Chunked")
            .field("len", &self.len())
            .field("chunk_len", &self.chunk_len)
            .finish()
    }
}

impl<T: Copy> Chunked<T> {
    /// An empty sequence stored in chunks of `chunk_len` elements.
    ///
    /// # Panics
    /// Panics if `chunk_len` is 0.
    #[must_use]
    pub fn new(chunk_len: usize) -> Self {
        assert!(chunk_len > 0, "chunk length must be positive");
        Self {
            chunk_len,
            full: Vec::new(),
            tail: Arc::from(Vec::new()),
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.full.len() * self.chunk_len + self.tail.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The sequence with `items` appended; `self` is unchanged.
    #[must_use]
    pub fn appended(&self, items: &[T]) -> Self {
        let mut full = self.full.clone();
        let mut pending: Vec<T> = Vec::with_capacity(self.chunk_len);
        pending.extend_from_slice(&self.tail);
        for &x in items {
            pending.push(x);
            if pending.len() == self.chunk_len {
                full.push(Arc::from(std::mem::replace(
                    &mut pending,
                    Vec::with_capacity(self.chunk_len),
                )));
            }
        }
        Self {
            chunk_len: self.chunk_len,
            full,
            tail: Arc::from(pending),
        }
    }

    /// `len` elements starting at `start`, which must lie in one chunk.
    ///
    /// # Panics
    /// Panics if the range is out of bounds or crosses a chunk boundary.
    #[must_use]
    pub fn slice(&self, start: usize, len: usize) -> &[T] {
        let (chunk, offset) = (start / self.chunk_len, start % self.chunk_len);
        let data = if chunk < self.full.len() {
            &self.full[chunk]
        } else {
            &self.tail
        };
        &data[offset..offset + len]
    }

    /// The element at `i`.
    ///
    /// # Panics
    /// Panics if `i >= len()`.
    #[must_use]
    pub fn get(&self, i: usize) -> T {
        self.slice(i, 1)[0]
    }

    /// The chunks in order (the last may be partial or empty).
    pub fn chunks(&self) -> impl Iterator<Item = &[T]> {
        self.full
            .iter()
            .map(|c| &**c)
            .chain(std::iter::once(&*self.tail))
    }

    /// All elements, copied into one vector.
    #[must_use]
    pub fn to_vec(&self) -> Vec<T> {
        let mut out = Vec::with_capacity(self.len());
        for c in self.chunks() {
            out.extend_from_slice(c);
        }
        out
    }
}

/// Rows per delta chunk. An append copies at most one partial chunk
/// (`ROWS_PER_CHUNK * dim` floats, 16 KB at 64 dimensions).
const ROWS_PER_CHUNK: usize = 64;

/// Ids per tombstone chunk (1,024 words of 64 bits, 8 KB): a delete copies
/// one chunk and the chunk table.
const TOMBSTONE_CHUNK_BITS: usize = 1 << 16;

/// A persistent bit set over ids, stored in shared chunks.
#[derive(Clone, Default)]
struct Tombstones {
    chunks: Vec<Arc<[u64]>>,
    count: usize,
}

impl Tombstones {
    #[inline]
    fn contains(&self, id: u32) -> bool {
        let id = id as usize;
        self.chunks
            .get(id / TOMBSTONE_CHUNK_BITS)
            .is_some_and(|c| c[(id % TOMBSTONE_CHUNK_BITS) / 64] >> (id % 64) & 1 == 1)
    }

    /// The set with `id` added (which must not be in it).
    fn with(&self, id: u32) -> Self {
        let id = id as usize;
        let chunk = id / TOMBSTONE_CHUNK_BITS;
        let mut chunks = self.chunks.clone();
        while chunks.len() <= chunk {
            chunks.push(Arc::from(vec![0u64; TOMBSTONE_CHUNK_BITS / 64]));
        }
        let mut words = chunks[chunk].to_vec();
        words[(id % TOMBSTONE_CHUNK_BITS) / 64] |= 1 << (id % 64);
        chunks[chunk] = Arc::from(words);
        Self {
            chunks,
            count: self.count + 1,
        }
    }

    fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        self.chunks.iter().enumerate().flat_map(|(c, words)| {
            words.iter().enumerate().flat_map(move |(w, &bits)| {
                (0..64)
                    .filter(move |b| bits >> b & 1 == 1)
                    .map(move |b| (c * TOMBSTONE_CHUNK_BITS + w * 64 + b) as u32)
            })
        })
    }
}

/// Why [`Segments::delete`] refused an id.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeleteError {
    /// The id was never assigned.
    Unknown(u32),
    /// The id was deleted before.
    AlreadyDeleted(u32),
}

impl fmt::Display for DeleteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unknown(id) => write!(f, "no item with id {id}"),
            Self::AlreadyDeleted(id) => write!(f, "item {id} was already deleted"),
        }
    }
}

impl std::error::Error for DeleteError {}

/// A graph produced by [`Segments::merge`], to install with
/// [`Segments::rebase`].
#[derive(Debug)]
pub struct Merged {
    pub index: Hnsw,
    /// Ids below this were in the merged snapshot (merged or removed).
    pub next_id: u32,
    /// Tombstoned items the merge removed.
    pub removed: usize,
    /// Graph generation the merge started from; see [`Segments::rebase`].
    base_generation: u64,
}

/// A frozen graph, an exactly searched delta and tombstones. Cheap to clone
/// (reference counts and two chunk tables).
#[derive(Clone)]
pub struct Segments {
    base: Arc<Hnsw>,
    delta: Chunked<f32>,
    /// Id of the first delta row.
    delta_first: u32,
    /// Every id ever deleted.
    deleted: Tombstones,
    /// Deleted ids still present in the graph or the delta.
    pending: usize,
    /// Number of graphs installed by `rebase` so far, so that a merge
    /// computed from an older graph cannot be installed.
    generation: u64,
}

impl fmt::Debug for Segments {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Segments")
            .field("base", &self.base)
            .field("delta_first", &self.delta_first)
            .field("delta_len", &self.delta_len())
            .field("deleted", &self.deleted.count)
            .field("pending_deletes", &self.pending)
            .finish()
    }
}

impl Segments {
    /// A collection holding `base`; the next id is `base.next_label()`.
    #[must_use]
    pub fn new(base: Arc<Hnsw>) -> Self {
        let dim = base.dim();
        Self {
            delta_first: base.next_label(),
            base,
            delta: Chunked::new(ROWS_PER_CHUNK * dim),
            deleted: Tombstones::default(),
            pending: 0,
            generation: 0,
        }
    }

    /// Reassembles a collection from its parts (as listed by
    /// [`delta_first`](Self::delta_first), [`delta`](Self::delta) and
    /// [`deleted_ids`](Self::deleted_ids)), validating them.
    pub fn from_parts(
        base: Arc<Hnsw>,
        delta_first: u32,
        delta: &[f32],
        deleted: &[u32],
    ) -> Result<Self, String> {
        if delta_first < base.next_label() {
            return Err(format!(
                "delta starts at id {delta_first}, below the graph's labels (up to {})",
                base.next_label()
            ));
        }
        let mut s = Self {
            delta_first,
            ..Self::new(base)
        };
        s = s.appended(delta).map_err(|e| e.to_string())?;
        for &id in deleted {
            if id >= s.next_id() {
                return Err(format!("deleted id {id} was never assigned"));
            }
            if s.deleted.contains(id) {
                return Err(format!("id {id} deleted twice"));
            }
            s.pending += usize::from(s.present(id));
            s.deleted = s.deleted.with(id);
        }
        // Ids below the delta that the graph lacks were removed by a merge,
        // which only removes deleted items.
        if let Some(id) = (0..delta_first).find(|&id| !s.present(id) && !s.deleted.contains(id)) {
            return Err(format!("id {id} is neither stored nor deleted"));
        }
        Ok(s)
    }

    /// The frozen graph (its labels are item ids).
    #[must_use]
    pub fn base(&self) -> &Arc<Hnsw> {
        &self.base
    }

    #[must_use]
    pub fn dim(&self) -> usize {
        self.base.dim()
    }

    #[must_use]
    pub fn metric(&self) -> Metric {
        self.base.metric()
    }

    /// Live items: present in the graph or the delta and not deleted.
    #[must_use]
    pub fn len(&self) -> usize {
        self.base.len() + self.delta_len() - self.pending
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Nodes in the frozen graph (including tombstoned ones not yet removed).
    #[must_use]
    pub fn base_len(&self) -> usize {
        self.base.len()
    }

    /// Id of the first delta row; every id below it is in the graph or was
    /// removed by a merge.
    #[must_use]
    pub fn delta_first(&self) -> u32 {
        self.delta_first
    }

    /// The id the next appended vector gets.
    #[must_use]
    pub fn next_id(&self) -> u32 {
        self.delta_first + self.delta_len() as u32
    }

    /// The vectors appended since the graph was last frozen, row-major.
    #[must_use]
    pub fn delta(&self) -> &Chunked<f32> {
        &self.delta
    }

    /// Vectors appended since the graph was last frozen (including
    /// tombstoned ones).
    #[must_use]
    pub fn delta_len(&self) -> usize {
        self.delta.len() / self.dim()
    }

    /// Ids deleted so far, ascending.
    pub fn deleted_ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.deleted.iter()
    }

    /// Number of ids deleted so far.
    #[must_use]
    pub fn deleted_count(&self) -> usize {
        self.deleted.count
    }

    /// Deleted items still in the graph or the delta, which the next merge
    /// removes.
    #[must_use]
    pub fn pending_deletes(&self) -> usize {
        self.pending
    }

    /// Whether `id` has a stored vector (deleted or not).
    fn present(&self, id: u32) -> bool {
        if id >= self.delta_first {
            id < self.next_id()
        } else {
            self.base.contains(id)
        }
    }

    /// Whether `id` is a live item.
    #[must_use]
    pub fn is_live(&self, id: u32) -> bool {
        self.present(id) && !self.deleted.contains(id)
    }

    /// Whether `id` has been deleted.
    #[must_use]
    pub fn is_deleted(&self, id: u32) -> bool {
        self.deleted.contains(id)
    }

    /// The vector stored for `id`, if it is still stored (live, or deleted
    /// but not yet removed by a merge).
    ///
    /// # Panics
    /// Panics for an id in the graph if its vectors are offloaded (see
    /// [`read_vector`](Self::read_vector)).
    #[must_use]
    pub fn get_vector(&self, id: u32) -> Option<&[f32]> {
        if id >= self.delta_first {
            let row = (id - self.delta_first) as usize;
            let dim = self.dim();
            (row < self.delta_len()).then(|| self.delta.slice(row * dim, dim))
        } else {
            self.base.node(id).map(|_| self.base.vector(id))
        }
    }

    /// Copies the vector stored for `id` into `out` (`dim` long), reading
    /// it from the graph's vector file if the vectors are offloaded;
    /// `bytes` is the read buffer. `Ok(false)` if no vector is stored for
    /// `id` (see [`get_vector`](Self::get_vector)).
    pub fn read_vector(
        &self,
        id: u32,
        bytes: &mut Vec<u8>,
        out: &mut [f32],
    ) -> std::io::Result<bool> {
        if id >= self.delta_first {
            let row = (id - self.delta_first) as usize;
            let dim = self.dim();
            if row >= self.delta_len() {
                return Ok(false);
            }
            out.copy_from_slice(self.delta.slice(row * dim, dim));
            Ok(true)
        } else {
            self.base.read_vector(id, bytes, out)
        }
    }

    /// The vector stored for `id`.
    ///
    /// # Panics
    /// Panics if `id` has no stored vector (see [`get_vector`](Self::get_vector)).
    #[must_use]
    pub fn vector(&self, id: u32) -> &[f32] {
        self.get_vector(id).expect("no vector stored for this id")
    }

    /// A snapshot with the rows of `data` appended; they get ids
    /// `next_id()..next_id() + data.len() / dim()`. `self` is unchanged.
    pub fn appended(&self, data: &[f32]) -> Result<Self, BuildError> {
        crate::check_vectors(data, self.dim(), self.next_id() as usize)?;
        Ok(Self {
            delta: self.delta.appended(data),
            ..self.clone()
        })
    }

    /// A snapshot with `id` deleted. `self` is unchanged.
    pub fn delete(&self, id: u32) -> Result<Self, DeleteError> {
        if self.deleted.contains(id) {
            return Err(DeleteError::AlreadyDeleted(id));
        }
        if !self.present(id) {
            return Err(DeleteError::Unknown(id));
        }
        Ok(Self {
            deleted: self.deleted.with(id),
            pending: self.pending + 1,
            ..self.clone()
        })
    }

    /// A frozen graph over this snapshot's live items: the tombstoned nodes
    /// removed from a copy of the graph (and the graph repaired), then the
    /// live delta rows inserted. Slow; run it off the query path and install
    /// the result with [`rebase`](Self::rebase).
    ///
    /// If the graph's vectors are offloaded ([`Hnsw::offload_vectors`]),
    /// they are read into memory for the merge and the result holds them;
    /// offload it again before installing it if that is wanted.
    pub fn merge(&self, params: &HnswParams) -> Result<Merged, BuildError> {
        let loaded;
        let base: &Hnsw = if self.base.is_offloaded() {
            loaded = self
                .base
                .with_vectors_loaded()
                .map_err(|e| BuildError::Io(e.to_string()))?;
            &loaded
        } else {
            &self.base
        };
        // Compaction only if a graph node is tombstoned; deleted delta rows
        // are simply not inserted.
        let compacted = (self.pending > self.pending_in_delta())
            .then(|| base.compact(|id| self.deleted.contains(id), params));
        let dim = self.dim();
        let mut rows = Vec::with_capacity(self.delta.len());
        let mut labels = Vec::with_capacity(self.delta_len());
        for (i, v) in self.delta.to_vec().chunks_exact(dim).enumerate() {
            let id = self.delta_first + i as u32;
            if !self.deleted.contains(id) {
                rows.extend_from_slice(v);
                labels.push(id);
            }
        }
        let index = match (labels.is_empty(), compacted) {
            (true, Some(c)) => c,
            (true, None) => base.clone(),
            (false, c) => c
                .as_ref()
                .unwrap_or(base)
                .extend_labeled(&rows, &labels, params)?,
        };
        Ok(Merged {
            index,
            next_id: self.next_id(),
            removed: self.pending,
            base_generation: self.generation,
        })
    }

    fn pending_in_delta(&self) -> usize {
        (self.delta_first..self.next_id())
            .filter(|&id| self.deleted.contains(id))
            .count()
    }

    /// This snapshot with `merged` as its graph, keeping in the delta only
    /// the rows `merged` did not cover. `merged` must come from
    /// [`merge`](Self::merge) on an earlier (or this) snapshot of the same
    /// collection.
    ///
    /// # Panics
    /// Panics if `merged` does not fit this snapshot: it was computed from
    /// another graph than this snapshot's (a merge was installed since), it
    /// covers ids beyond this snapshot, or has another dimension.
    #[must_use]
    pub fn rebase(&self, merged: Merged) -> Self {
        let Merged {
            index,
            next_id,
            removed,
            base_generation,
        } = merged;
        assert!(
            base_generation == self.generation
                && index.dim() == self.dim()
                && self.delta_first <= next_id
                && next_id <= self.next_id()
                && removed <= self.pending,
            "merged index does not extend this snapshot's graph"
        );
        let dim = self.dim();
        let skip = (next_id - self.delta_first) as usize * dim;
        let rest = &self.delta.to_vec()[skip..];
        Self {
            base: Arc::new(index),
            delta: Chunked::new(ROWS_PER_CHUNK * dim).appended(rest),
            delta_first: next_id,
            deleted: self.deleted.clone(),
            pending: self.pending - removed,
            generation: self.generation + 1,
        }
    }

    /// The `k` approximate nearest live neighbours of `query` over the graph
    /// and the delta, closest first. Uses a thread-local scratch.
    ///
    /// # Panics
    /// Panics if `query.len() != self.dim()`.
    #[must_use]
    pub fn search(&self, query: &[f32], k: usize, ef: usize) -> Vec<Neighbor> {
        let mut out = Vec::with_capacity(k);
        SCRATCH.with(|s| {
            self.search_with(query, k, ef, &|_| true, &mut s.borrow_mut(), &mut out);
        });
        out
    }

    /// Like [`Hnsw::search_with`], over the graph and the delta, skipping
    /// deleted items. Results from the delta are exact.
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
        // Deleted ids that a merge already removed can never be found, so
        // the tombstone test is only needed while some are still stored.
        if self.pending == 0 {
            self.search_live(query, k, ef, filter, scratch, out);
        } else {
            let live = |id: u32| !self.deleted.contains(id) && filter(id);
            self.search_live(query, k, ef, &live, scratch, out);
        }
    }

    fn search_live<F: Fn(u32) -> bool>(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
        filter: &F,
        scratch: &mut SearchScratch,
        out: &mut Vec<Neighbor>,
    ) {
        self.base.search_with(query, k, ef, filter, scratch, out);
        if self.delta.is_empty() || k == 0 {
            return;
        }
        match self.metric() {
            Metric::InnerProduct => {
                self.merge_delta::<InnerProductDistance, F>(query, k, filter, scratch, out);
            }
            Metric::L2 => self.merge_delta::<L2Distance, F>(query, k, filter, scratch, out),
        }
    }

    /// Scans the delta and merges it into `out` (sorted, at most `k`).
    fn merge_delta<D: Distance, F: Fn(u32) -> bool>(
        &self,
        query: &[f32],
        k: usize,
        filter: &F,
        scratch: &mut SearchScratch,
        out: &mut Vec<Neighbor>,
    ) {
        let heap: &mut BinaryHeap<Cand> = &mut scratch.results;
        heap.clear();
        heap.extend(out.iter().map(|n| Cand {
            dist: n.distance,
            id: n.id,
        }));
        let dim = self.dim();
        let mut id = self.delta_first;
        for chunk in self.delta.chunks() {
            for v in chunk.chunks_exact(dim) {
                let c = Cand {
                    dist: D::eval(query, v),
                    id,
                };
                id += 1;
                let better = heap.len() < k
                    || heap
                        .peek()
                        .is_some_and(|worst| c.cmp(worst) == Ordering::Less);
                if better && filter(c.id) {
                    heap.push(c);
                    if heap.len() > k {
                        heap.pop();
                    }
                }
            }
        }
        out.clear();
        out.extend(heap.drain().map(|c| Neighbor {
            id: c.id,
            distance: c.dist,
        }));
        out.sort_unstable_by(|a, b| a.distance.total_cmp(&b.distance).then(a.id.cmp(&b.id)));
    }
}
