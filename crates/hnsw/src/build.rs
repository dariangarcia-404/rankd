//! Index construction.
//!
//! Construction uses a mutable graph with one mutex per adjacency list so that
//! inserts can run on many threads (the scheme hnswlib uses). When all inserts
//! are done the graph is frozen into flat arrays (see [`crate::Hnsw`]); the
//! query path never takes a lock.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::distance::Distance;
use crate::rng::SplitMix64;
use crate::search::{Cand, Layers, SearchScratch, Vectors, greedy, search_layer, select_neighbors};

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
    selected: Vec<u32>,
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

    /// Inserts all nodes, on `threads` OS threads. With one thread the result
    /// is fully deterministic.
    pub fn insert_all<D: Distance>(&self, threads: usize) {
        let n = self.levels.len();
        if n == 0 {
            return;
        }
        let mut scratch = InsertScratch::default();
        self.insert::<D>(0, &mut scratch);
        if threads <= 1 || n < 1024 {
            for q in 1..n {
                self.insert::<D>(q as u32, &mut scratch);
            }
            return;
        }
        let next = AtomicUsize::new(1);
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
            cur = greedy::<D, _>(self, self.vectors, query, cur, l);
        }

        let no_filter = |_: u32| true;
        for l in (0..=level.min(entry.level)).rev() {
            search_layer::<D, _, _>(
                self,
                self.vectors,
                query,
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
                &mut scratch.selected,
            );

            lock(&self.links[q as usize][l]).clone_from(&scratch.selected);
            let cap = if l == 0 { self.m0 } else { self.m };
            for &nb in &scratch.selected {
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
