//! Index construction.
//!
//! Construction uses a mutable graph with one mutex per adjacency list so that
//! inserts can run on many threads (the scheme hnswlib uses). When all inserts
//! are done the graph is frozen into flat arrays (see [`crate::Hnsw`]); the
//! query path never takes a lock.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::Hnsw;
use crate::distance::Distance;
use crate::rng::SplitMix64;
use crate::search::{
    Cand, Exact, Layers, SearchScratch, Vectors, greedy, search_layer, select_neighbors,
};

/// Hard cap on the number of layers. With m >= 2 the chance of a node drawing
/// a level this high is below 2^-31.
pub(crate) const MAX_LEVEL: usize = 31;

pub(crate) struct BuildGraph<'v> {
    pub vectors: Vectors<'v>,
    pub levels: Vec<u8>,
    /// `links[node][level]`.
    pub links: Vec<Box<[Mutex<Vec<u32>>]>>,
    pub m: usize,
    pub m0: usize,
    pub ef_construction: usize,
    pub keep_pruned: bool,
    entry: Mutex<Option<Entry>>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Entry {
    pub node: u32,
    pub level: usize,
}

pub(crate) struct LinksGuard<'a>(MutexGuard<'a, Vec<u32>>);

impl std::ops::Deref for LinksGuard<'_> {
    type Target = [u32];
    fn deref(&self) -> &[u32] {
        &self.0
    }
}

impl Layers for BuildGraph<'_> {
    type Links<'a>
        = LinksGuard<'a>
    where
        Self: 'a;

    #[inline]
    fn links(&self, node: u32, level: usize) -> LinksGuard<'_> {
        LinksGuard(lock(&self.links[node as usize][level]))
    }
}

/// A panic while holding a list lock can only come from a bug in this module;
/// the list itself is always left in a valid state, so poisoning is ignored.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Draws a level for every node up front from a seeded generator, so the
/// layer structure is the same regardless of thread count.
pub(crate) fn assign_levels(n: usize, m: usize, seed: u64) -> Vec<u8> {
    let ml = 1.0 / (m as f64).ln();
    let mut rng = SplitMix64::new(seed);
    (0..n)
        .map(|_| {
            let u = 1.0 - rng.next_f64(); // (0, 1]
            let level = (-u.ln() * ml).floor() as usize;
            level.min(MAX_LEVEL) as u8
        })
        .collect()
}

#[derive(Default)]
struct InsertScratch {
    search: SearchScratch,
    sorted: Vec<Cand>,
    /// Neighbours chosen on each layer, linked once all layers are searched.
    selected: Vec<Vec<u32>>,
    prune_cands: Vec<Cand>,
    pruned: Vec<u32>,
}

impl<'v> BuildGraph<'v> {
    pub fn new(
        vectors: Vectors<'v>,
        levels: Vec<u8>,
        m: usize,
        ef_construction: usize,
        keep_pruned: bool,
    ) -> Self {
        let links = levels
            .iter()
            .map(|&l| {
                (0..=l as usize)
                    .map(|level| {
                        let cap = if level == 0 { 2 * m } else { m };
                        Mutex::new(Vec::with_capacity(cap))
                    })
                    .collect()
            })
            .collect();
        Self {
            vectors,
            levels,
            links,
            m,
            m0: 2 * m,
            ef_construction,
            keep_pruned,
            entry: Mutex::new(None),
        }
    }

    pub fn entry(&self) -> Option<Entry> {
        *lock(&self.entry)
    }

    /// Copies a frozen index's links into a fresh build graph whose first
    /// `index.len()` nodes are that index's, so more nodes can be inserted.
    /// `vectors` and `levels` cover the old nodes followed by the new ones.
    pub fn from_frozen(
        index: &Hnsw,
        vectors: Vectors<'v>,
        levels: Vec<u8>,
        keep_pruned: bool,
    ) -> Self {
        let mut graph = Self::new(
            vectors,
            levels,
            index.m(),
            index.ef_construction(),
            keep_pruned,
        );
        for (i, lists) in graph.links.iter_mut().take(index.len()).enumerate() {
            for (level, list) in lists.iter_mut().enumerate() {
                let list = list.get_mut().unwrap_or_else(PoisonError::into_inner);
                list.extend_from_slice(index.links(i as u32, level));
            }
        }
        if !index.is_empty() {
            *graph
                .entry
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner) = Some(Entry {
                node: index.entry_point,
                level: index.max_level,
            });
        }
        graph
    }

    /// Inserts nodes `start..`, on `threads` OS threads; nodes `..start` must
    /// already be in the graph. With one thread the result is fully
    /// deterministic.
    pub fn insert_from<D: Distance>(&self, start: usize, threads: usize) {
        let n = self.levels.len();
        if start >= n {
            return;
        }
        let mut scratch = InsertScratch::default();
        let mut first = start;
        if self.entry().is_none() {
            self.insert::<D>(first as u32, &mut scratch);
            first += 1;
        }
        if threads <= 1 || n - first < 1024 {
            for q in first..n {
                self.insert::<D>(q as u32, &mut scratch);
            }
            return;
        }
        let next = AtomicUsize::new(first);
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    let mut scratch = InsertScratch::default();
                    loop {
                        let q = next.fetch_add(1, Ordering::Relaxed);
                        if q >= n {
                            break;
                        }
                        self.insert::<D>(q as u32, &mut scratch);
                    }
                });
            }
        });
    }

    fn insert<D: Distance>(&self, q: u32, scratch: &mut InsertScratch) {
        let level = self.levels[q as usize] as usize;
        let query = self.vectors.get(q);
        let exact = Exact::<D>::new(self.vectors, query);

        // A node that raises the top level keeps the entry lock for its whole
        // insert, so no other insert can start from a half-linked entry point.
        let mut entry_guard = lock(&self.entry);
        let Some(entry) = *entry_guard else {
            *entry_guard = Some(Entry { node: q, level });
            return;
        };
        let raises_top = level > entry.level;
        let held = if raises_top {
            Some(entry_guard)
        } else {
            drop(entry_guard);
            None
        };

        let mut cur = Cand {
            dist: D::eval(query, self.vectors.get(entry.node)),
            id: entry.node,
        };
        for l in (level + 1..=entry.level).rev() {
            cur = greedy(self, &exact, cur, l);
        }

        let no_filter = |_: u32| true;
        if scratch.selected.len() <= level {
            scratch.selected.resize_with(level + 1, Vec::new);
        }
        for l in (0..=level.min(entry.level)).rev() {
            search_layer(
                self,
                &exact,
                cur,
                self.ef_construction,
                l,
                &mut scratch.search,
                &no_filter,
            );
            scratch.sorted.clear();
            scratch.sorted.extend(scratch.search.results.drain());
            scratch.sorted.sort_unstable();
            if let Some(&closest) = scratch.sorted.first() {
                cur = closest;
            }
            select_neighbors::<D>(
                self.vectors,
                &scratch.sorted,
                self.m,
                self.keep_pruned,
                &mut scratch.selected[l],
            );
        }

        // Link bottom-up. Another insert can reach `q` on layer `l` as soon as
        // `q` is linked there, and then continues on the layers below from
        // `q`; linked top-down, those lists would still be empty, and that
        // insert would find `q` as its only candidate and keep a single link.
        for l in 0..=level.min(entry.level) {
            lock(&self.links[q as usize][l]).clone_from(&scratch.selected[l]);
            let cap = if l == 0 { self.m0 } else { self.m };
            for &nb in &scratch.selected[l] {
                self.link_back::<D>(nb, q, l, cap, &mut scratch.prune_cands, &mut scratch.pruned);
            }
        }

        if let Some(mut guard) = held {
            *guard = Some(Entry { node: q, level });
        }
    }

    /// Adds `q` to `node`'s list on `level`, re-pruning with the heuristic if
    /// the list is full.
    fn link_back<D: Distance>(
        &self,
        node: u32,
        q: u32,
        level: usize,
        cap: usize,
        cands: &mut Vec<Cand>,
        pruned: &mut Vec<u32>,
    ) {
        let mut links = lock(&self.links[node as usize][level]);
        if links.len() < cap {
            links.push(q);
            return;
        }
        let base = self.vectors.get(node);
        cands.clear();
        cands.extend(links.iter().chain(std::iter::once(&q)).map(|&id| Cand {
            dist: D::eval(base, self.vectors.get(id)),
            id,
        }));
        cands.sort_unstable();
        select_neighbors::<D>(self.vectors, cands, cap, self.keep_pruned, pruned);
        links.clone_from(pruned);
    }
}
