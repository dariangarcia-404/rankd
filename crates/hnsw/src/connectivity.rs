//! Per-layer connectivity diagnostics.
//!
//! A search reaches a node only if there is a directed path to it from where
//! the search enters the layer. On the base layer that start point is not the
//! global entry point but wherever the greedy descent through the upper
//! layers stopped, so it is not enough for every node to be reachable *from*
//! the entry point: every node must also be able to reach it back. Then the
//! layer is strongly connected, and a beam wide enough to hold the whole
//! layer finds every node from any start.

use crate::Hnsw;
use crate::search::Layers;

/// Connectivity of one layer, relative to the index's entry point (which is
/// present on every layer).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerConnectivity {
    pub level: usize,
    /// Nodes present on this layer.
    pub nodes: usize,
    /// Nodes with no incoming edge on this layer (the entry point excluded).
    /// No search on this layer can ever visit them.
    pub zero_in_degree: usize,
    /// Nodes not reachable from the entry point along this layer's edges.
    pub unreachable_from_entry: usize,
    /// Nodes from which the entry point cannot be reached. A search that
    /// enters the layer at one of them is confined to what it can reach.
    pub cannot_reach_entry: usize,
    /// Nodes outside the entry point's strongly connected component (either
    /// of the two previous conditions). Zero means the layer is strongly
    /// connected.
    pub outside_entry_scc: usize,
}

impl LayerConnectivity {
    #[must_use]
    pub fn strongly_connected(&self) -> bool {
        self.outside_entry_scc == 0
    }
}

/// Forward and reverse reachability of one layer from the entry point.
pub(crate) struct Reach {
    /// `on_layer[i]`: node `i` is present on the layer.
    pub on_layer: Vec<bool>,
    /// Reachable from the entry point.
    pub forward: Vec<bool>,
    /// Can reach the entry point.
    pub backward: Vec<bool>,
    pub in_degree: Vec<u32>,
    /// Reverse adjacency in CSR form: the nodes linking to `v` are
    /// `rev[rev_start[v]..rev_start[v + 1]]`.
    pub rev_start: Vec<usize>,
    pub rev: Vec<u32>,
}

impl Hnsw {
    pub(crate) fn on_layer(&self, id: u32, level: usize) -> bool {
        self.levels[id as usize] as usize >= level
    }

    /// Reachability on `level`, computed with two depth-first walks (one over
    /// the edges, one over the reversed edges).
    pub(crate) fn reach(&self, level: usize) -> Reach {
        let n = self.len;
        let on_layer: Vec<bool> = (0..n as u32).map(|i| self.on_layer(i, level)).collect();
        let mut forward = vec![false; n];
        let mut backward = vec![false; n];
        let mut in_degree = vec![0u32; n];
        if n == 0 {
            return Reach {
                on_layer,
                forward,
                backward,
                in_degree,
                rev_start: vec![0],
                rev: Vec::new(),
            };
        }
        // Reverse adjacency in CSR form.
        let mut start = vec![0usize; n + 1];
        for i in (0..n as u32).filter(|&i| on_layer[i as usize]) {
            for &nb in self.links(i, level) {
                in_degree[nb as usize] += 1;
                start[nb as usize + 1] += 1;
            }
        }
        for i in 0..n {
            start[i + 1] += start[i];
        }
        let mut fill = start.clone();
        let mut rev = vec![0u32; start[n]];
        for i in (0..n as u32).filter(|&i| on_layer[i as usize]) {
            for &nb in self.links(i, level) {
                rev[fill[nb as usize]] = i;
                fill[nb as usize] += 1;
            }
        }

        let ep = self.entry_point;
        let mut stack = vec![ep];
        forward[ep as usize] = true;
        while let Some(v) = stack.pop() {
            for &w in self.links(v, level) {
                if !std::mem::replace(&mut forward[w as usize], true) {
                    stack.push(w);
                }
            }
        }
        stack.push(ep);
        backward[ep as usize] = true;
        while let Some(v) = stack.pop() {
            for &w in &rev[start[v as usize]..start[v as usize + 1]] {
                if !std::mem::replace(&mut backward[w as usize], true) {
                    stack.push(w);
                }
            }
        }
        Reach {
            on_layer,
            forward,
            backward,
            in_degree,
            rev_start: start,
            rev,
        }
    }

    /// Connectivity of every layer, base layer first.
    #[must_use]
    pub fn connectivity(&self) -> Vec<LayerConnectivity> {
        if self.len == 0 {
            return Vec::new();
        }
        (0..=self.max_level)
            .map(|level| {
                let r = self.reach(level);
                let mut c = LayerConnectivity {
                    level,
                    nodes: 0,
                    zero_in_degree: 0,
                    unreachable_from_entry: 0,
                    cannot_reach_entry: 0,
                    outside_entry_scc: 0,
                };
                for i in (0..self.len).filter(|&i| r.on_layer[i]) {
                    c.nodes += 1;
                    let is_entry = i == self.entry_point as usize;
                    c.zero_in_degree += usize::from(r.in_degree[i] == 0 && !is_entry);
                    c.unreachable_from_entry += usize::from(!r.forward[i]);
                    c.cannot_reach_entry += usize::from(!r.backward[i]);
                    c.outside_entry_scc += usize::from(!(r.forward[i] && r.backward[i]));
                }
                c
            })
            .collect()
    }
}
