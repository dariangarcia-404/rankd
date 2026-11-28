//! The graph-walk primitives shared by construction and querying.

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::marker::PhantomData;
use std::ops::Deref;

use crate::distance::Distance;

/// A node id paired with its distance to the current query.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cand {
    pub dist: f32,
    pub id: u32,
}

impl PartialEq for Cand {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Cand {}
impl PartialOrd for Cand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Cand {
    /// Total order: distance (IEEE total order), ties broken by id so results
    /// are deterministic.
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then(self.id.cmp(&other.id))
    }
}

/// Read access to adjacency lists. Implemented by the frozen index (plain
/// slices) and by the construction-time graph (mutex guards).
pub(crate) trait Layers {
    type Links<'a>: Deref<Target = [u32]>
    where
        Self: 'a;
    fn links(&self, node: u32, level: usize) -> Self::Links<'_>;
}

/// Row-major vector storage with a fixed stride.
#[derive(Clone, Copy)]
pub(crate) struct Vectors<'a> {
    pub data: &'a [f32],
    pub dim: usize,
}

impl<'a> Vectors<'a> {
    #[inline(always)]
    pub fn get(&self, id: u32) -> &'a [f32] {
        let start = id as usize * self.dim;
        &self.data[start..start + self.dim]
    }
}

/// Distance from the current query to a node, by id. The graph walk is
/// generic over it so that the same loop runs on full-precision vectors
/// ([`Exact`]) and on compressed codes (`crate::quant`).
pub(crate) trait QueryDistance {
    /// Number of nodes (the visited set is sized to it).
    fn len(&self) -> usize;
    fn dist(&self, id: u32) -> f32;
}

/// Exact distance on the stored f32 vectors.
pub(crate) struct Exact<'a, D> {
    vectors: Vectors<'a>,
    query: &'a [f32],
    _metric: PhantomData<D>,
}

impl<'a, D: Distance> Exact<'a, D> {
    #[inline(always)]
    pub fn new(vectors: Vectors<'a>, query: &'a [f32]) -> Self {
        Self {
            vectors,
            query,
            _metric: PhantomData,
        }
    }
}

impl<D: Distance> QueryDistance for Exact<'_, D> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.vectors.data.len() / self.vectors.dim
    }

    #[inline(always)]
    fn dist(&self, id: u32) -> f32 {
        D::eval(self.query, self.vectors.get(id))
    }
}

/// Generation-stamped visited set: clearing is O(1) except once every 2^32
/// searches, so a search costs nothing proportional to the index size.
#[derive(Debug, Default)]
pub(crate) struct Visited {
    marks: Vec<u32>,
    epoch: u32,
}

impl Visited {
    pub fn reset(&mut self, n: usize) {
        if self.marks.len() < n {
            self.marks.resize(n, 0);
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.marks.fill(0);
            self.epoch = 1;
        }
    }

    /// Marks `id` visited and returns whether it was already visited.
    #[inline(always)]
    pub fn check_and_mark(&mut self, id: u32) -> bool {
        let slot = &mut self.marks[id as usize];
        let seen = *slot == self.epoch;
        *slot = self.epoch;
        seen
    }
}

/// Reusable per-thread buffers for a search. Holding one across queries avoids
/// all allocation on the query path once the buffers have grown.
#[derive(Debug, Default)]
pub struct SearchScratch {
    pub(crate) visited: Visited,
    pub(crate) candidates: BinaryHeap<Reverse<Cand>>,
    pub(crate) results: BinaryHeap<Cand>,
    fresh: Vec<u32>,
    /// The query folded into weights or lookup tables for a quantised walk.
    pub(crate) query_buf: Vec<f32>,
    /// A row read from an offloaded vector file, and its bytes.
    pub(crate) row: Vec<f32>,
    pub(crate) row_bytes: Vec<u8>,
    /// The rows the last search of an offloaded index read for its
    /// re-score: ids (labels), rows, and (id, position) sorted by id.
    pub(crate) rescored_ids: Vec<u32>,
    pub(crate) rescored_rows: Vec<f32>,
    pub(crate) rescored_sorted: Vec<(u32, u32)>,
}

impl SearchScratch {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The vector of `id` if the last search read it from an offloaded
    /// index's vector file to re-score it (so a caller that needs the
    /// candidates' vectors need not read them again).
    #[must_use]
    pub fn rescored_row(&self, id: u32) -> Option<&[f32]> {
        let i = self
            .rescored_sorted
            .binary_search_by_key(&id, |&(l, _)| l)
            .ok()?;
        let dim = self.rescored_rows.len() / self.rescored_ids.len().max(1);
        let p = self.rescored_sorted[i].1 as usize;
        Some(&self.rescored_rows[p * dim..(p + 1) * dim])
    }

    pub(crate) fn clear_rescored(&mut self) {
        self.rescored_ids.clear();
        self.rescored_rows.clear();
        self.rescored_sorted.clear();
    }
}

/// Greedy descent on one layer: move to the closest neighbour until no
/// neighbour improves. Used on the sparse upper layers (ef = 1).
#[inline]
pub(crate) fn greedy<G: Layers, Q: QueryDistance>(
    graph: &G,
    query: &Q,
    mut cur: Cand,
    level: usize,
) -> Cand {
    loop {
        let mut improved = false;
        let links = graph.links(cur.id, level);
        for &nb in links.iter() {
            let d = query.dist(nb);
            if d < cur.dist {
                cur = Cand { dist: d, id: nb };
                improved = true;
            }
        }
        drop(links);
        if !improved {
            return cur;
        }
    }
}

/// Best-first search on one layer (Malkov & Yashunin, Algorithm 2).
///
/// On return `scratch.results` holds up to `ef` nodes accepted by `filter`,
/// as a max-heap keyed on distance. Nodes rejected by `filter` are still
/// expanded, so filtering does not disconnect the graph; it only keeps them
/// out of the result set.
#[allow(clippy::too_many_arguments)]
pub(crate) fn search_layer<G: Layers, Q: QueryDistance, F: Fn(u32) -> bool>(
    graph: &G,
    query: &Q,
    entry: Cand,
    ef: usize,
    level: usize,
    scratch: &mut SearchScratch,
    filter: &F,
) {
    let SearchScratch {
        visited,
        candidates,
        results,
        fresh,
        ..
    } = scratch;
    candidates.clear();
    results.clear();
    visited.reset(query.len());

    visited.check_and_mark(entry.id);
    candidates.push(Reverse(entry));
    let mut bound = f32::INFINITY;
    if filter(entry.id) {
        results.push(entry);
        bound = entry.dist;
    }

    while let Some(Reverse(c)) = candidates.pop() {
        if c.dist > bound && results.len() >= ef {
            break;
        }
        // Two passes: first collect the unvisited neighbours (and release the
        // adjacency list, which during construction is a held lock), then
        // compute their distances. The second loop has no dependent branches
        // between iterations, so the core can overlap the vector loads.
        fresh.clear();
        {
            let links = graph.links(c.id, level);
            fresh.extend(
                links
                    .iter()
                    .copied()
                    .filter(|&nb| !visited.check_and_mark(nb)),
            );
        }
        for &nb in fresh.iter() {
            let d = query.dist(nb);
            if results.len() < ef || d < bound {
                let cand = Cand { dist: d, id: nb };
                candidates.push(Reverse(cand));
                if filter(nb) {
                    results.push(cand);
                    if results.len() > ef {
                        results.pop();
                    }
                    if let Some(worst) = results.peek() {
                        bound = worst.dist;
                    }
                }
            }
        }
    }
}

/// The heuristic's test for candidate `c` (at `c.dist` from the base point)
/// against the neighbours `kept` so far: no kept neighbour is closer to it
/// than the base point is. A tie passes, except between exact copies.
///
/// The exception is what keeps duplicates navigable. A copy of the base
/// point is exactly as far from every kept neighbour as the base point is,
/// so it always ties; without the exception every copy passes, the copies
/// sort first and fill the list, and a vector occurring more than `m` times
/// becomes a clique with no edges out of it (a search that walks into it
/// cannot leave). With it, the heuristic links one copy and the others only
/// fill slots left over (`keep_pruned`), after the links in other
/// directions. Identical rows give bitwise identical distances under either
/// metric, so the tie is exact.
#[inline]
pub(crate) fn adds_direction<D: Distance>(vectors: Vectors<'_>, c: &Cand, kept: &[u32]) -> bool {
    let cv = vectors.get(c.id);
    kept.iter().all(|&s| {
        let sv = vectors.get(s);
        let d = D::eval(cv, sv);
        d > c.dist || (d == c.dist && cv != sv)
    })
}

/// Neighbour selection heuristic (Malkov & Yashunin, Algorithm 4). `sorted`
/// must be in ascending distance to the base point. A candidate is kept only
/// if it is closer to the base point than to every neighbour already kept
/// (see [`adds_direction`]); this favours links in diverse directions and
/// keeps clustered data navigable.
///
/// With `keep_pruned`, slots left over after the heuristic are filled with
/// the closest rejected candidates (the paper's `keepPrunedConnections`).
/// Without it, near-duplicate points are pathological: a duplicate is always
/// "closer to an existing neighbour", so lists shrink to one or two links and
/// the graph fragments.
pub(crate) fn select_neighbors<D: Distance>(
    vectors: Vectors<'_>,
    sorted: &[Cand],
    m: usize,
    keep_pruned: bool,
    out: &mut Vec<u32>,
) {
    out.clear();
    let mut pruned = 0usize;
    for c in sorted {
        if out.len() >= m {
            break;
        }
        if adds_direction::<D>(vectors, c, out) {
            out.push(c.id);
        } else {
            pruned += 1;
        }
    }
    if keep_pruned && pruned > 0 && out.len() < m {
        // `out` is small (<= m), so a linear membership test is cheapest.
        for c in sorted {
            if out.len() >= m {
                break;
            }
            if !out.contains(&c.id) {
                out.push(c.id);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::L2Distance;

    /// Twelve copies of 0.0 and one point on each side: the heuristic links
    /// one copy, then both sides, and fills the rest with copies.
    #[test]
    fn copies_of_the_base_point_do_not_crowd_out_other_directions() {
        let mut data = vec![0.0f32; 13];
        data.extend([0.5, -0.7]);
        let vectors = Vectors {
            data: &data,
            dim: 1,
        };
        let base = vectors.get(0);
        let mut sorted: Vec<Cand> = (1..data.len() as u32)
            .map(|id| Cand {
                dist: L2Distance::eval(base, vectors.get(id)),
                id,
            })
            .collect();
        sorted.sort_unstable();
        let mut out = Vec::new();
        select_neighbors::<L2Distance>(vectors, &sorted, 6, true, &mut out);
        assert_eq!(out, [1, 13, 14, 2, 3, 4]);
        select_neighbors::<L2Distance>(vectors, &sorted, 6, false, &mut out);
        assert_eq!(out, [1, 13, 14]);
    }
}
