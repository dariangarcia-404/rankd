//! Post-build connectivity repair.
//!
//! HNSW gives no connectivity guarantee. When a full neighbour list is
//! re-pruned during construction, the node dropped from it loses an incoming
//! edge, and some nodes end with few or none. Two failure modes follow, both
//! measured on the trained item embeddings (`index-bench --diagnose`):
//!
//! * **Unreachable nodes.** About 0.14% of base-layer nodes, and a few on
//!   layer 1, cannot be reached from the entry point at all.
//! * **Weakly linked nodes.** Linking each unreachable node from one
//!   reachable node makes every node reachable (a beam as wide as the index
//!   then finds every true neighbour), but a node whose only incoming edge
//!   comes from outside its own neighbourhood is still found only if the
//!   search happens to expand that one node. Such nodes were all of the
//!   misses that kept recall@200 at about 0.998 no matter how wide the beam
//!   (ef 600 to 5,000 gave the same recall).
//!
//! The repair therefore runs two passes on every layer:
//!
//! 1. **Reverse edges.** Every node with fewer than `min_in_degree` incoming
//!    edges is added to the lists of its nearest neighbours on the layer,
//!    closest first, which are the nodes a search near it will expand. A full list
//!    makes room by dropping its farthest neighbour among those that keep
//!    more than `min_in_degree` incoming edges, so the pass never pushes
//!    another node below the bound.
//! 2. **Strong connectivity.** Every node not reachable from the entry point
//!    is linked from its nearest reachable node, and every node that cannot
//!    reach the entry point gets an edge to its nearest node that can.
//!    Evictions only drop edges into nodes that keep another incoming edge;
//!    failing that, the evicted neighbour is spliced through the new target
//!    so it stays reachable. Rounds repeat until the layer is strongly
//!    connected (one or two in practice). If a few rounds of these local
//!    edits do not get there (it happens with tiny lists, `m = 2`), the
//!    strongly connected components are linked into a cycle, which provably
//!    leaves the layer strongly connected (see `link_components`); the
//!    property tests check the end state on adversarial data with many
//!    duplicates.

use crate::Hnsw;
use crate::connectivity::Reach;
use crate::distance::Distance;
use crate::search::{Cand, Exact, Layers, SearchScratch, greedy, search_layer};

/// Rounds of local strong-connectivity repair before falling back to linking
/// the strongly connected components into a cycle. Each round fixes every
/// node it finds; later rounds only clean up after evictions.
const MAX_ROUNDS: usize = 4;

/// How many of the nearest candidates are checked for a free slot before an
/// eviction from the nearest one is preferred.
const FREE_SLOT_WINDOW: usize = 16;

/// Edges added or rewired by [`Hnsw::repair`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RepairCounts {
    pub reverse: usize,
    pub forward: usize,
    pub backward: usize,
}

impl Hnsw {
    fn cap(&self, level: usize) -> usize {
        if level == 0 { 2 * self.m } else { self.m }
    }

    /// Start of `node`'s list on `level` within [`Self::list_data_mut`].
    fn list_base(&self, node: u32, level: usize) -> usize {
        if level == 0 {
            node as usize * (1 + 2 * self.m)
        } else {
            self.upper_offsets[node as usize] as usize + (level - 1) * (1 + self.m)
        }
    }

    fn list_data_mut(&mut self, level: usize) -> &mut [u32] {
        if level == 0 {
            &mut self.layer0
        } else {
            &mut self.upper
        }
    }

    fn push_link(&mut self, from: u32, level: usize, to: u32) {
        let base = self.list_base(from, level);
        let data = self.list_data_mut(level);
        let count = data[base] as usize;
        data[base + 1 + count] = to;
        data[base] += 1;
    }

    fn set_link(&mut self, from: u32, level: usize, slot: usize, to: u32) {
        let base = self.list_base(from, level);
        self.list_data_mut(level)[base + 1 + slot] = to;
    }

    /// Runs both passes on every layer.
    pub(crate) fn repair<D: Distance>(&mut self, min_in_degree: usize) -> RepairCounts {
        let mut counts = RepairCounts::default();
        if self.len == 0 {
            return counts;
        }
        let mut scratch = SearchScratch::new();
        for level in 0..=self.max_level {
            counts.reverse += self.raise_in_degree::<D>(level, min_in_degree, &mut scratch);
            let (f, b) = self.connect_layer::<D>(level, &mut scratch);
            counts.forward += f;
            counts.backward += b;
        }
        counts
    }

    /// Pass 1: gives every node on `level` at least `min_in_degree` incoming
    /// edges from its nearest neighbours on the layer, where it can.
    fn raise_in_degree<D: Distance>(
        &mut self,
        level: usize,
        min_in_degree: usize,
        scratch: &mut SearchScratch,
    ) -> usize {
        // Leave half of every list to the construction heuristic.
        let target = min_in_degree.min(self.cap(level) / 2) as u32;
        if target == 0 {
            return 0;
        }
        let mut in_degree = vec![0u32; self.len];
        for i in (0..self.len as u32).filter(|&i| self.on_layer(i, level)) {
            for &nb in self.links(i, level) {
                in_degree[nb as usize] += 1;
            }
        }
        let low: Vec<u32> = (0..self.len as u32)
            .filter(|&i| self.on_layer(i, level) && in_degree[i as usize] < target)
            .collect();
        let mut changed = 0;
        let mut near = Vec::new();
        for v in low {
            for exact in [false, true] {
                self.nearest_on_layer::<D>(v, level, &|_| true, exact, scratch, &mut near);
                for c in &near {
                    if in_degree[v as usize] >= target {
                        break;
                    }
                    if self.add_edge::<D>(c.id, v, level, target, &mut in_degree) {
                        changed += 1;
                    }
                }
                // A linear scan only helps if the search was confined to a
                // small part of the layer.
                if in_degree[v as usize] >= target || near.len() >= self.repair_ef() {
                    break;
                }
            }
        }
        changed
    }

    fn repair_ef(&self) -> usize {
        self.ef_construction.max(32)
    }

    /// Pass 2: makes `level` strongly connected. Returns the edges added for
    /// (unreachable nodes, nodes that could not reach the entry point).
    fn connect_layer<D: Distance>(
        &mut self,
        level: usize,
        scratch: &mut SearchScratch,
    ) -> (usize, usize) {
        let (mut forward_edges, mut backward_edges) = (0, 0);
        let mut near = Vec::new();
        for _ in 0..MAX_ROUNDS {
            let r = self.reach(level);
            let on = |i: u32| r.on_layer[i as usize];
            let orphans: Vec<u32> = (0..self.len as u32)
                .filter(|&i| on(i) && !r.forward[i as usize])
                .collect();
            let sinks: Vec<u32> = (0..self.len as u32)
                .filter(|&i| on(i) && !r.backward[i as usize])
                .collect();
            if orphans.is_empty() && sinks.is_empty() {
                break;
            }
            // Only edges from reachable nodes keep anything reachable.
            let mut in_degree = vec![0u32; self.len];
            for i in (0..self.len as u32).filter(|&i| on(i) && r.forward[i as usize]) {
                for &nb in self.links(i, level) {
                    in_degree[nb as usize] += 1;
                }
            }

            for &v in &orphans {
                for exact in [false, true] {
                    let reachable = |id: u32| r.forward[id as usize];
                    self.nearest_on_layer::<D>(v, level, &reachable, exact, scratch, &mut near);
                    if self.attach_from::<D>(&near, v, level, &mut in_degree) {
                        forward_edges += 1;
                        break;
                    }
                }
            }

            // A node that gains a path to the entry point gives one to every
            // node that reaches it, so mark those as the pass goes and add
            // one edge per sink component, not one per node.
            let mut backward = r.backward.clone();
            let mut stack = Vec::new();
            for &v in &sinks {
                if backward[v as usize] {
                    continue;
                }
                for exact in [false, true] {
                    let reaches_entry = |id: u32| r.backward[id as usize];
                    self.nearest_on_layer::<D>(v, level, &reaches_entry, exact, scratch, &mut near);
                    let linked = near
                        .iter()
                        .any(|c| self.add_edge::<D>(v, c.id, level, 1, &mut in_degree));
                    if linked {
                        backward_edges += 1;
                        backward[v as usize] = true;
                        stack.push(v);
                        while let Some(x) = stack.pop() {
                            let preds =
                                &r.rev[r.rev_start[x as usize]..r.rev_start[x as usize + 1]];
                            for &p in preds {
                                if !std::mem::replace(&mut backward[p as usize], true) {
                                    stack.push(p);
                                }
                            }
                        }
                        break;
                    }
                }
            }
        }
        // Local edits can chase each other when lists are tiny (m = 2 gives
        // upper-layer lists of two). The fallback always succeeds.
        let r = self.reach(level);
        let connected = (0..self.len).all(|i| !r.on_layer[i] || (r.forward[i] && r.backward[i]));
        if !connected {
            backward_edges += self.link_components::<D>(level, &r);
        }
        (forward_edges, backward_edges)
    }

    /// Makes `level` strongly connected by linking its strongly connected
    /// components into a cycle, one edge per component.
    ///
    /// In each component `C_i` pick a node `a_i` and a slot in its list: a
    /// free one, else one holding an edge that leaves `C_i`, else (a sink
    /// component with full lists) its farthest edge `a_i -> w_i`, and set
    /// `w_i = a_i` in the first two cases. Then add `a_i -> w_{i+1}`
    /// (cyclically). Within `C_i`, every node still reaches `a_i` (a shortest
    /// path to `a_i` never uses an edge out of `a_i`) and `w_i` still reaches
    /// every node (a shortest path from `w_i` never uses an edge into `w_i`),
    /// and the new edges chain `a_i -> w_{i+1} -> .. -> a_{i+1} -> ..` through
    /// every component and back, so the layer is strongly connected. Dropped
    /// edges between components are not needed once the cycle exists.
    fn link_components<D: Distance>(&mut self, level: usize, r: &Reach) -> usize {
        let comp = self.components(level, r);
        let n_comp = comp
            .iter()
            .filter(|&&c| c != u32::MAX)
            .max()
            .map_or(0, |&c| c as usize + 1);
        if n_comp <= 1 {
            return 0;
        }
        let cap = self.cap(level);
        // (a_i, slot to overwrite or None to push, w_i) per component.
        let mut picks: Vec<Option<(u32, Option<usize>, u32)>> = vec![None; n_comp];
        let rank = |(slot, leaves): (Option<usize>, bool)| match (slot, leaves) {
            (None, _) => 0,
            (Some(_), true) => 1,
            (Some(_), false) => 2,
        };
        for v in (0..self.len as u32).filter(|&v| r.on_layer[v as usize]) {
            let c = comp[v as usize] as usize;
            let links = self.links(v, level);
            let base = self.view().get(v);
            let choice = if links.len() < cap {
                (None, true)
            } else if let Some(i) = links.iter().position(|&w| comp[w as usize] as usize != c) {
                (Some(i), true)
            } else {
                let far = links
                    .iter()
                    .enumerate()
                    .max_by(|a, b| {
                        D::eval(base, self.view().get(*a.1))
                            .total_cmp(&D::eval(base, self.view().get(*b.1)))
                    })
                    .map(|(i, _)| i);
                (far, false)
            };
            let better = picks[c].is_none_or(|(a, slot, _)| {
                let leaves =
                    slot.is_none_or(|i| comp[self.links(a, level)[i] as usize] != comp[a as usize]);
                rank(choice) < rank((slot, leaves))
            });
            if better {
                let w = match choice {
                    (Some(i), false) => links[i],
                    _ => v,
                };
                picks[c] = Some((v, choice.0, w));
            }
        }
        let picks: Vec<(u32, Option<usize>, u32)> = picks.into_iter().flatten().collect();
        for (i, &(a, slot, _)) in picks.iter().enumerate() {
            let target = picks[(i + 1) % picks.len()].2;
            if self.links(a, level).contains(&target) {
                continue; // the cycle edge exists already; nothing to drop
            }
            match slot {
                None => self.push_link(a, level, target),
                Some(s) => self.set_link(a, level, s, target),
            }
        }
        picks.len()
    }

    /// Strongly connected components of `level` (Kosaraju, iterative):
    /// `comp[v]` is the component of `v`, or `u32::MAX` for nodes not on it.
    fn components(&self, level: usize, r: &Reach) -> Vec<u32> {
        let n = self.len;
        let mut visited = vec![false; n];
        let mut order = Vec::with_capacity(n);
        let mut stack: Vec<(u32, usize)> = Vec::new();
        for s in (0..n as u32).filter(|&s| r.on_layer[s as usize]) {
            if std::mem::replace(&mut visited[s as usize], true) {
                continue;
            }
            stack.push((s, 0));
            while let Some(top) = stack.last_mut() {
                let (v, i) = *top;
                let links = self.links(v, level);
                if i < links.len() {
                    top.1 += 1;
                    let w = links[i];
                    if !std::mem::replace(&mut visited[w as usize], true) {
                        stack.push((w, 0));
                    }
                } else {
                    order.push(v);
                    stack.pop();
                }
            }
        }
        let mut comp = vec![u32::MAX; n];
        let mut next = 0u32;
        let mut todo = Vec::new();
        for &s in order.iter().rev() {
            if comp[s as usize] != u32::MAX {
                continue;
            }
            comp[s as usize] = next;
            todo.push(s);
            while let Some(v) = todo.pop() {
                for &p in &r.rev[r.rev_start[v as usize]..r.rev_start[v as usize + 1]] {
                    if comp[p as usize] == u32::MAX {
                        comp[p as usize] = next;
                        todo.push(p);
                    }
                }
            }
            next += 1;
        }
        comp
    }

    /// Nodes on `level` accepted by `accept` (and other than `v`), closest to
    /// `v` first: from a graph search, or with `exact` from a linear scan
    /// (needed when the search starts in a part of the graph that holds no
    /// accepted node).
    fn nearest_on_layer<D: Distance>(
        &self,
        v: u32,
        level: usize,
        accept: &dyn Fn(u32) -> bool,
        exact: bool,
        scratch: &mut SearchScratch,
        out: &mut Vec<Cand>,
    ) {
        let vectors = self.view();
        let query = vectors.get(v);
        let ef = self.repair_ef();
        let filter = |id: u32| id != v && accept(id);
        out.clear();
        if exact {
            out.extend(
                (0..self.len as u32)
                    .filter(|&i| self.on_layer(i, level) && filter(i))
                    .map(|id| Cand {
                        dist: D::eval(query, vectors.get(id)),
                        id,
                    }),
            );
            out.sort_unstable();
            out.truncate(ef);
            return;
        }
        let mut cur = Cand {
            dist: D::eval(query, vectors.get(self.entry_point)),
            id: self.entry_point,
        };
        let exact = Exact::<D>::new(vectors, query);
        for l in (level + 1..=self.max_level).rev() {
            cur = greedy(self, &exact, cur, l);
        }
        search_layer(self, &exact, cur, ef, level, scratch, &filter);
        out.extend(scratch.results.drain());
        out.sort_unstable();
    }

    /// Links `to` from one of `near` (closest first), preferring a node with
    /// a free slot and evicting only if none has one.
    fn attach_from<D: Distance>(
        &mut self,
        near: &[Cand],
        to: u32,
        level: usize,
        in_degree: &mut [u32],
    ) -> bool {
        // A free slot is only worth taking close by: an edge from far away
        // is the kind a search near `to` never expands.
        let cap = self.cap(level);
        let free = near
            .iter()
            .take(FREE_SLOT_WINDOW)
            .find(|c| self.links(c.id, level).len() < cap)
            .map(|c| c.id);
        free.into_iter()
            .chain(near.iter().map(|c| c.id))
            .any(|from| self.add_edge::<D>(from, to, level, 1, in_degree))
    }

    /// Adds the edge `from -> to` on `level`. If `from`'s list is full, its
    /// farthest neighbour `w` with more than `protect` incoming edges is
    /// replaced. Failing that, the farthest neighbour is spliced through
    /// `to` (`from -> to -> w`) when `to` has a free slot, so `w` keeps its
    /// incoming edge.
    ///
    /// When `to` is an exact copy of `from` and `from` already links to
    /// copies of itself, only one of those copies makes room. Otherwise the
    /// farthest neighbours, which are its only links to other vectors, would
    /// be traded one by one for copies, and a cluster of duplicates would end
    /// up with no edges out of it.
    fn add_edge<D: Distance>(
        &mut self,
        from: u32,
        to: u32,
        level: usize,
        protect: u32,
        in_degree: &mut [u32],
    ) -> bool {
        let cap = self.cap(level);
        let links = self.links(from, level);
        if from == to || links.contains(&to) {
            return false;
        }
        if links.len() < cap {
            self.push_link(from, level, to);
            in_degree[to as usize] += 1;
            return true;
        }
        let from_vec = self.view().get(from);
        let is_copy = |w: u32| self.view().get(w) == from_vec;
        let copies_only = is_copy(to) && links.iter().any(|&w| is_copy(w));
        let farthest = |allowed: &dyn Fn(u32) -> bool| {
            links
                .iter()
                .enumerate()
                .filter(|&(_, &w)| allowed(w) && (!copies_only || is_copy(w)))
                .map(|(i, &w)| (i, w, D::eval(from_vec, self.view().get(w))))
                .max_by(|a, b| a.2.total_cmp(&b.2))
                .map(|(i, w, _)| (i, w))
        };
        if let Some((slot, w)) = farthest(&|w| in_degree[w as usize] > protect) {
            in_degree[w as usize] -= 1;
            in_degree[to as usize] += 1;
            self.set_link(from, level, slot, to);
            return true;
        }
        let to_links = self.links(to, level);
        if to_links.len() >= cap {
            return false;
        }
        let Some((slot, w)) = farthest(&|_| true) else {
            return false;
        };
        let to_has_w = to_links.contains(&w);
        if to_has_w {
            in_degree[w as usize] -= 1;
        } else {
            self.push_link(to, level, w);
        }
        self.set_link(from, level, slot, to);
        in_degree[to as usize] += 1;
        true
    }
}
