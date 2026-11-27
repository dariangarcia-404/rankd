//! Online inserts: a frozen graph plus an append-only delta.
//!
//! [`Segments`] is an immutable snapshot of a growing collection: a frozen
//! [`Hnsw`] over ids `0..base_len()` and a delta of the vectors appended
//! since, with the following ids. A query searches the graph and scans the
//! delta exactly, and merges the two result lists. Appending returns a new
//! snapshot that shares all full chunks of the delta with the old one, so
//! readers holding the old snapshot are never disturbed and never wait.
//!
//! The delta is kept small by merging it into the graph off the query path:
//! [`Segments::merge`] builds a new frozen graph with the delta inserted
//! ([`Hnsw::extend`]), and [`Segments::rebase`] swaps it in under whatever
//! has been appended in the meantime. How snapshots are published to
//! concurrent readers is left to the caller (the serving crate uses an
//! atomically swapped `Arc`).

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

/// A frozen graph plus an exactly searched delta. Cheap to clone (two
/// reference counts and the chunk table).
#[derive(Clone, Debug)]
pub struct Segments {
    base: Arc<Hnsw>,
    delta: Chunked<f32>,
}

impl Segments {
    #[must_use]
    pub fn new(base: Arc<Hnsw>) -> Self {
        let dim = base.dim();
        Self {
            base,
            delta: Chunked::new(ROWS_PER_CHUNK * dim),
        }
    }

    /// The frozen graph over ids `0..base_len()`.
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

    /// Total number of vectors (graph plus delta).
    #[must_use]
    pub fn len(&self) -> usize {
        self.base.len() + self.delta_len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn base_len(&self) -> usize {
        self.base.len()
    }

    /// The vectors appended since the graph was last frozen, row-major.
    #[must_use]
    pub fn delta(&self) -> &Chunked<f32> {
        &self.delta
    }

    /// Vectors appended since the graph was last frozen.
    #[must_use]
    pub fn delta_len(&self) -> usize {
        self.delta.len() / self.dim()
    }

    /// The vector stored for `id`.
    ///
    /// # Panics
    /// Panics if `id >= len()`.
    #[must_use]
    pub fn vector(&self, id: u32) -> &[f32] {
        let id = id as usize;
        let base = self.base.len();
        if id < base {
            self.base.vector(id as u32)
        } else {
            let dim = self.dim();
            self.delta.slice((id - base) * dim, dim)
        }
    }

    /// A snapshot with the rows of `data` appended; they get ids
    /// `len()..len() + data.len() / dim()`. `self` is unchanged.
    pub fn appended(&self, data: &[f32]) -> Result<Self, BuildError> {
        crate::check_vectors(data, self.dim(), self.len())?;
        Ok(Self {
            base: Arc::clone(&self.base),
            delta: self.delta.appended(data),
        })
    }

    /// A frozen graph over all of this snapshot's vectors: the delta inserted
    /// into a copy of the base graph. Slow (it inserts and repairs); run it
    /// off the query path and install the result with [`rebase`](Self::rebase).
    pub fn merge(&self, params: &HnswParams) -> Result<Hnsw, BuildError> {
        self.base.extend(&self.delta.to_vec(), params)
    }

    /// This snapshot with `merged` as its graph, keeping in the delta only
    /// the vectors `merged` does not hold. `merged` must have been produced
    /// by [`merge`](Self::merge) on an earlier (or this) snapshot of the same
    /// collection, so that it holds a prefix of this snapshot's vectors.
    ///
    /// # Panics
    /// Panics if `merged` holds fewer vectors than this snapshot's graph,
    /// more than the snapshot, or vectors of another dimension.
    #[must_use]
    pub fn rebase(&self, merged: Arc<Hnsw>) -> Self {
        let (from, to) = (self.base_len(), merged.len());
        assert!(
            merged.dim() == self.dim() && from <= to && to <= self.len(),
            "merged index does not extend this snapshot's graph"
        );
        let dim = self.dim();
        let rest = &self.delta.to_vec()[(to - from) * dim..];
        Self {
            base: merged,
            delta: Chunked::new(ROWS_PER_CHUNK * dim).appended(rest),
        }
    }

    /// The `k` approximate nearest neighbours of `query` over the graph and
    /// the delta, closest first. Uses a thread-local scratch.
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

    /// Like [`Hnsw::search_with`], over the graph and the delta. Results
    /// from the delta are exact.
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
        let mut id = self.base_len() as u32;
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
