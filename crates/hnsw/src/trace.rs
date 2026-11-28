//! Traced search: the same graph walk as [`Hnsw::search`], with a record of
//! every adjacency list it reads, for visualising how a query moves through
//! the layers (the browser demo in `demo/` animates it).
//!
//! The walk is generic over its graph ([`Layers`]), so the traced search runs
//! the production loop unchanged on a wrapper that logs each `links` call.
//! Nothing is added to the untraced path: it is a separate instantiation.

use std::cell::RefCell;

use crate::distance::{InnerProductDistance, L2Distance};
use crate::search::Layers;
use crate::{Hnsw, Metric, Neighbor, SearchScratch};

/// One expansion in a traced search: the walk read `node`'s neighbour list
/// on `level` and computed the distance to each node in `evaluated`.
///
/// Node numbers, not labels (they coincide in a freshly built index).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceStep {
    pub level: usize,
    pub node: u32,
    pub evaluated: Vec<u32>,
}

/// Reads through to the index and logs `(node, level)` for each list read.
struct Recording<'a> {
    index: &'a Hnsw,
    log: RefCell<Vec<(u32, usize)>>,
}

impl Layers for Recording<'_> {
    type Links<'b>
        = &'b [u32]
    where
        Self: 'b;

    #[inline(always)]
    fn links(&self, node: u32, level: usize) -> &[u32] {
        self.log.borrow_mut().push((node, level));
        self.index.links(node, level)
    }
}

impl Hnsw {
    /// Like [`search`](Self::search), and also returns the walk: one
    /// [`TraceStep`] per adjacency list read, in order. The upper layers
    /// are a greedy descent (each step moves to the best neighbour found);
    /// the base layer is the beam search of width `max(ef, k)`. On a
    /// quantised index the walk compares codes and the beam is re-scored
    /// exactly, as in an untraced search, so the results are identical.
    ///
    /// Which neighbours a step evaluated follows from the walk's rules: on
    /// an upper layer, all of them; on the base layer, those not seen
    /// earlier in that layer's search.
    ///
    /// # Panics
    /// Panics if `query.len() != self.dim()`.
    #[must_use]
    pub fn search_traced(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
    ) -> (Vec<Neighbor>, Vec<TraceStep>) {
        assert_eq!(query.len(), self.dim, "query dimension mismatch");
        let mut out = Vec::new();
        if self.len == 0 || k == 0 {
            return (out, Vec::new());
        }
        let graph = Recording {
            index: self,
            log: RefCell::new(Vec::new()),
        };
        let mut scratch = SearchScratch::new();
        let all = |_: u32| true;
        match self.metric {
            Metric::InnerProduct => self.search_nodes_on::<_, InnerProductDistance, _>(
                &graph,
                query,
                k,
                ef,
                &all,
                &mut scratch,
                &mut out,
            ),
            Metric::L2 => self.search_nodes_on::<_, L2Distance, _>(
                &graph,
                query,
                k,
                ef,
                &all,
                &mut scratch,
                &mut out,
            ),
        }
        for n in &mut out {
            n.id = self.label(n.id);
        }
        (out, self.steps(&graph.log.into_inner()))
    }

    /// Turns the list reads into steps (see [`search_traced`](Self::search_traced)).
    fn steps(&self, reads: &[(u32, usize)]) -> Vec<TraceStep> {
        let mut seen = vec![false; self.len];
        let mut steps = Vec::with_capacity(reads.len());
        let mut base_started = false;
        for &(node, level) in reads {
            let links = self.links(node, level);
            let evaluated = if level > 0 {
                links.to_vec()
            } else {
                if !base_started {
                    // The base-layer search starts at the node the descent
                    // ended on, which it marks seen before expanding.
                    base_started = true;
                    seen[node as usize] = true;
                }
                links
                    .iter()
                    .copied()
                    .filter(|&nb| !std::mem::replace(&mut seen[nb as usize], true))
                    .collect()
            };
            steps.push(TraceStep {
                level,
                node,
                evaluated,
            });
        }
        steps
    }

    /// The node searches start from.
    #[must_use]
    pub fn entry_point(&self) -> u32 {
        self.entry_point
    }

    /// The highest layer of node `node` (node number), or `None` if out of
    /// range.
    #[must_use]
    pub fn node_level(&self, node: u32) -> Option<usize> {
        self.levels.get(node as usize).map(|&l| l as usize)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;
    use crate::search::{Exact, QueryDistance};
    use crate::{HnswParams, Quantization, walk_graph};

    fn clustered(n: usize, dim: usize, seed: u64) -> Vec<f32> {
        let mut rng = crate::rng::SplitMix64::new(seed);
        let mut unit = || (rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
        let centres: Vec<f32> = (0..8 * dim).map(|_| unit()).collect();
        let mut data = Vec::with_capacity(n * dim);
        for i in 0..n {
            let c = &centres[(i % 8) * dim..(i % 8 + 1) * dim];
            let mut v: Vec<f32> = c.iter().map(|&x| x + 0.3 * unit()).collect();
            crate::normalize(&mut v);
            data.extend(v);
        }
        data
    }

    fn index(quantization: Quantization) -> (Hnsw, Vec<f32>) {
        let dim = 16;
        let data = clustered(3_000, dim, 7);
        let params = HnswParams {
            threads: 1,
            ..HnswParams::default()
        };
        let index = Hnsw::build(data.clone(), dim, &params)
            .unwrap()
            .with_quantization(quantization)
            .unwrap();
        (index, data)
    }

    #[test]
    fn traced_results_match_untraced() {
        for q in [Quantization::None, Quantization::Sq8] {
            let (index, data) = index(q);
            for i in (0..3_000).step_by(97) {
                let query = &data[i * 16..(i + 1) * 16];
                for (k, ef) in [(1, 1), (10, 16), (50, 64)] {
                    let (hits, steps) = index.search_traced(query, k, ef);
                    assert_eq!(hits, index.search(query, k, ef), "{q:?} k={k} ef={ef}");
                    assert!(!steps.is_empty());
                    // Levels never go up, and the base layer comes last.
                    assert!(steps.windows(2).all(|w| w[0].level >= w[1].level));
                    assert_eq!(steps.last().unwrap().level, 0);
                    assert_eq!(steps[0].node, index.entry_point());
                    // Every result was evaluated on the base layer (or is the
                    // node the base-layer search started from).
                    let base_start = steps.iter().find(|s| s.level == 0).unwrap().node;
                    for h in &hits {
                        assert!(
                            h.id == base_start
                                || steps
                                    .iter()
                                    .any(|s| s.level == 0 && s.evaluated.contains(&h.id))
                        );
                    }
                }
            }
        }
    }

    /// Counts distance evaluations made by the real walk.
    struct Counting<'a, Q> {
        inner: Q,
        calls: &'a Cell<usize>,
    }

    impl<Q: QueryDistance> QueryDistance for Counting<'_, Q> {
        fn len(&self) -> usize {
            self.inner.len()
        }
        fn dist(&self, id: u32) -> f32 {
            self.calls.set(self.calls.get() + 1);
            self.inner.dist(id)
        }
    }

    #[test]
    fn evaluated_neighbours_are_exactly_the_distances_computed() {
        let (index, data) = index(Quantization::None);
        for i in (0..3_000).step_by(131) {
            let query = &data[i * 16..(i + 1) * 16];
            let (_, steps) = index.search_traced(query, 10, 32);
            let calls = Cell::new(0);
            let dist = Counting {
                inner: Exact::<InnerProductDistance>::new(index.view(), query),
                calls: &calls,
            };
            let mut scratch = SearchScratch::new();
            walk_graph(
                &index,
                index.entry_point,
                index.max_level,
                &dist,
                32,
                &|_| true,
                &mut scratch,
            );
            // One distance for the entry point, then one per evaluated node.
            let traced: usize = steps.iter().map(|s| s.evaluated.len()).sum();
            assert_eq!(calls.get(), 1 + traced);
        }
    }
}
