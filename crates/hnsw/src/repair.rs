//! Post-build reachability repair.
//!
//! HNSW does not guarantee that every node can be reached: when a full
//! neighbour list is re-pruned, a node can lose its last incoming edge on the
//! base layer, and no query will ever return it. On the trained item
//! embeddings this affects about 0.15% of items. The repair pass finds every
//! base-layer node not reachable from the entry point and links it from its
//! nearest reachable node, replacing that node's farthest neighbour if its
//! list is full (but never a neighbour whose only incoming edge it holds).

use crate::distance::Distance;
use crate::search::{Layers, SearchScratch};
use crate::{Hnsw, Neighbor};

/// Rounds of (find unreachable, link them). Each round can only grow the
/// reachable set; a few rounds settle in practice.
const MAX_ROUNDS: usize = 8;

impl Hnsw {
    /// Base-layer reachability from the entry point.
    pub(crate) fn reachable_from_entry(&self) -> Vec<bool> {
        let mut seen = vec![false; self.len];
        if self.len == 0 {
            return seen;
        }
        let mut stack = vec![self.entry_point];
        seen[self.entry_point as usize] = true;
        while let Some(v) = stack.pop() {
            for &w in self.links(v, 0) {
                if !std::mem::replace(&mut seen[w as usize], true) {
                    stack.push(w);
                }
            }
        }
        seen
    }

    /// Returns the number of edges added or rewired.
    pub(crate) fn repair_reachability<D: Distance>(&mut self) -> usize {
        let mut changed = 0;
        let mut scratch = SearchScratch::new();
        let mut found = Vec::new();
        for _ in 0..MAX_ROUNDS {
            let reachable = self.reachable_from_entry();
            let orphans: Vec<u32> = (0..self.len as u32)
                .filter(|&i| !reachable[i as usize])
                .collect();
            if orphans.is_empty() {
                break;
            }
            // Count only edges from reachable nodes: an edge from an orphan
            // does not keep anything reachable.
            let mut in_degree = vec![0u32; self.len];
            for i in (0..self.len as u32).filter(|&i| reachable[i as usize]) {
                for &nb in self.links(i, 0) {
                    in_degree[nb as usize] += 1;
                }
            }
            for &orphan in &orphans {
                let query = self.vector(orphan).to_vec();
                let ef = self.ef_construction.max(32);
                let only_reachable = |id: u32| reachable[id as usize];
                self.search_impl::<D, _>(&query, 16, ef, &only_reachable, &mut scratch, &mut found);
                if self.attach::<D>(orphan, &found, &mut in_degree) {
                    changed += 1;
                    continue;
                }
                // The graph search can start inside the orphan's own
                // component and find no reachable node at all; fall back to
                // an exact scan over the reachable nodes.
                let mut exact: Vec<Neighbor> = (0..self.len as u32)
                    .filter(|&i| reachable[i as usize])
                    .map(|id| Neighbor {
                        id,
                        distance: D::eval(&query, self.vector(id)),
                    })
                    .collect();
                exact.sort_unstable_by(|a, b| a.distance.total_cmp(&b.distance));
                if self.attach::<D>(orphan, &exact, &mut in_degree) {
                    changed += 1;
                }
            }
        }
        changed
    }

    /// Links `orphan` from one of `near` (closest first), preferring a node
    /// with a free slot and evicting only if none has one.
    fn attach<D: Distance>(
        &mut self,
        orphan: u32,
        near: &[Neighbor],
        in_degree: &mut [u32],
    ) -> bool {
        let cap = 2 * self.m;
        let free = near
            .iter()
            .find(|h| self.links(h.id, 0).len() < cap)
            .map(|h| h.id);
        let order: Vec<u32> = free.into_iter().chain(near.iter().map(|h| h.id)).collect();
        order
            .into_iter()
            .any(|from| self.link_on_base_layer::<D>(from, orphan, in_degree))
    }

    /// Adds the edge `from -> to` on the base layer. If `from`'s list is
    /// full, its farthest neighbour `w` that has another incoming edge is
    /// replaced. Failing that, `w` is spliced through `to` (`from -> to -> w`)
    /// when `to` has a free slot, so `w` stays reachable.
    fn link_on_base_layer<D: Distance>(
        &mut self,
        from: u32,
        to: u32,
        in_degree: &mut [u32],
    ) -> bool {
        let cap = 2 * self.m;
        let stride = 1 + cap;
        let base = from as usize * stride;
        let count = self.layer0[base] as usize;
        let links = &self.layer0[base + 1..base + 1 + count];
        if from == to || links.contains(&to) {
            return false;
        }
        if count < cap {
            self.layer0[base + 1 + count] = to;
            self.layer0[base] += 1;
            in_degree[to as usize] += 1;
            return true;
        }
        let from_vec = self.vector(from);
        let farthest = |allowed: &dyn Fn(u32) -> bool| {
            links
                .iter()
                .enumerate()
                .filter(|&(_, &nb)| allowed(nb))
                .map(|(i, &nb)| (i, D::eval(from_vec, self.vector(nb))))
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(i, _)| i)
        };
        if let Some(i) = farthest(&|nb| in_degree[nb as usize] > 1) {
            in_degree[links[i] as usize] -= 1;
            self.layer0[base + 1 + i] = to;
            in_degree[to as usize] += 1;
            return true;
        }
        let to_base = to as usize * stride;
        let to_count = self.layer0[to_base] as usize;
        if to_count >= cap {
            return false;
        }
        let to_links = &self.layer0[to_base + 1..to_base + 1 + to_count];
        let Some(i) = farthest(&|nb| nb != to) else {
            return false;
        };
        let w = links[i];
        if !to_links.contains(&w) {
            self.layer0[to_base + 1 + to_count] = w;
            self.layer0[to_base] += 1;
        } else {
            in_degree[w as usize] -= 1;
        }
        self.layer0[base + 1 + i] = to;
        in_degree[to as usize] += 1;
        true
    }
}
