//! Physical removal of deleted nodes.
//!
//! Deletes are tombstones first ([`crate::Segments::delete`]): the node stays
//! in the graph, is still traversed (so the graph stays navigable around
//! it), and is filtered out of results. [`Hnsw::compact`] then removes the
//! tombstoned nodes for good, at merge time:
//!
//! 1. Every surviving node keeps its level and label and is renumbered
//!    densely; vectors, codes and labels of removed nodes are dropped.
//! 2. A surviving node that linked to a removed node on some layer keeps all
//!    its links to surviving nodes, and the freed slots are filled from the
//!    surviving neighbours of each removed neighbour (the paths that went
//!    through the removed node), chosen with the construction heuristic
//!    against the links it kept, then by distance. This is the local repair
//!    of FreshDiskANN (Singh et al., 2021), on every layer, except that the
//!    kept links are not re-pruned: re-choosing the whole list dropped about
//!    a tenth of the live links of the nodes it touched (links the build
//!    placed, many of them reverse edges) and cost up to 0.6 points of
//!    recall@10 at ef=64 (see `results/deletes-relink-diagnosis.txt`).
//! 3. If the entry point was removed, the surviving node with the highest
//!    level becomes the entry point.
//! 4. The connectivity repair (`crate::repair`) runs over the result, so
//!    every layer is strongly connected again whatever was removed.

use crate::distance::{Distance, InnerProductDistance, L2Distance};
use crate::quant::Quantized;
use crate::search::{Cand, Layers, Vectors};
use crate::{Hnsw, HnswParams, Metric, build_threads};

impl Hnsw {
    /// A copy of this index without the nodes whose label satisfies `dead`,
    /// with the neighbourhoods of the removed nodes re-linked and every
    /// layer's connectivity repaired (see the module docs). Uses
    /// `params.threads`, `params.keep_pruned`, `params.repair` and
    /// `params.min_in_degree`. Returns a plain clone if nothing is removed.
    ///
    /// # Panics
    /// Panics if the vectors are offloaded (compact
    /// [`with_vectors_loaded`](Self::with_vectors_loaded) instead).
    #[must_use]
    pub fn compact<F: Fn(u32) -> bool>(&self, dead: F, params: &HnswParams) -> Self {
        assert!(
            !self.is_offloaded(),
            "the vectors are offloaded; load them before compacting"
        );
        let is_dead: Vec<bool> = (0..self.len as u32).map(|i| dead(self.label(i))).collect();
        if !is_dead.contains(&true) {
            return self.clone();
        }
        match self.metric {
            Metric::InnerProduct => self.compact_impl::<InnerProductDistance>(&is_dead, params),
            Metric::L2 => self.compact_impl::<L2Distance>(&is_dead, params),
        }
    }

    fn compact_impl<D: Distance>(&self, is_dead: &[bool], params: &HnswParams) -> Self {
        let n = self.len;
        let mut remap = vec![u32::MAX; n];
        let mut live = 0u32;
        for (i, &d) in is_dead.iter().enumerate() {
            if !d {
                remap[i] = live;
                live += 1;
            }
        }
        let live = live as usize;
        let survivors: Vec<u32> = (0..n as u32).filter(|&i| !is_dead[i as usize]).collect();

        // New lists (old node numbers), computed in parallel over contiguous
        // ranges of survivors. lists[j][level] for survivor j.
        let threads = build_threads(params.threads).clamp(1, live.max(1));
        let per = live.div_ceil(threads).max(1);
        let lists: Vec<Vec<Vec<u32>>> = std::thread::scope(|s| {
            let handles: Vec<_> = survivors
                .chunks(per)
                .map(|chunk| {
                    s.spawn(move || {
                        let mut scratch = Relink::default();
                        chunk
                            .iter()
                            .map(|&i| {
                                (0..=self.levels[i as usize] as usize)
                                    .map(|level| {
                                        self.relink::<D>(i, level, is_dead, params, &mut scratch)
                                    })
                                    .collect()
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("compaction worker panicked"))
                .collect()
        });

        // Freeze into the flat layout, renumbered.
        let m = self.m;
        let m0 = 2 * m;
        let mut layer0 = vec![0u32; live * (1 + m0)];
        let mut upper_offsets = vec![0u32; live];
        let mut upper = Vec::new();
        let mut levels = Vec::with_capacity(live);
        for (j, (&old, node_lists)) in survivors.iter().zip(&lists).enumerate() {
            levels.push(self.levels[old as usize]);
            let row = &mut layer0[j * (1 + m0)..(j + 1) * (1 + m0)];
            row[0] = node_lists[0].len() as u32;
            for (slot, &nb) in row[1..].iter_mut().zip(&node_lists[0]) {
                *slot = remap[nb as usize];
            }
            if node_lists.len() > 1 {
                upper_offsets[j] =
                    u32::try_from(upper.len()).expect("upper layers exceed u32 offsets");
                for list in &node_lists[1..] {
                    upper.push(list.len() as u32);
                    upper.extend(list.iter().map(|&nb| remap[nb as usize]));
                    upper.resize(upper.len() + (m - list.len()), 0);
                }
            }
        }
        let (entry_point, max_level) = if live == 0 {
            (0, 0)
        } else if !is_dead[self.entry_point as usize] {
            (remap[self.entry_point as usize], self.max_level)
        } else {
            // Highest surviving level; the first such node.
            let top = levels.iter().copied().max().unwrap_or(0);
            let j = levels.iter().position(|&l| l == top).unwrap_or(0);
            (j as u32, top as usize)
        };

        let dim = self.dim;
        let mut vectors = Vec::with_capacity(live * dim);
        for &i in &survivors {
            vectors.extend_from_slice(self.view().get(i));
        }
        let quant = self.quant.as_ref().map(|q| {
            let len = q.codebook.code_len();
            let mut codes = Vec::with_capacity(live * len);
            for &i in &survivors {
                codes.extend_from_slice(&q.codes[i as usize * len..(i as usize + 1) * len]);
            }
            Quantized {
                codebook: std::sync::Arc::clone(&q.codebook),
                codes: codes.into_boxed_slice(),
                trained_below: q.trained_below,
            }
        });
        let labels: Vec<u32> = survivors.iter().map(|&i| self.label(i)).collect();

        let mut index = Self {
            dim,
            len: live,
            metric: self.metric,
            m,
            ef_construction: self.ef_construction,
            vectors: vectors.into_boxed_slice(),
            layer0: layer0.into_boxed_slice(),
            levels: levels.into_boxed_slice(),
            upper_offsets: upper_offsets.into_boxed_slice(),
            upper: upper.into_boxed_slice(),
            entry_point,
            max_level,
            quant,
            labels: None,
            nodes: None,
            offload: None,
        };
        index.set_labels(Some(labels.into_boxed_slice()));
        if params.repair {
            index.repair::<D>(params.min_in_degree);
        }
        index
    }

    /// The new list of surviving node `i` on `level` (old node numbers).
    fn relink<D: Distance>(
        &self,
        i: u32,
        level: usize,
        is_dead: &[bool],
        params: &HnswParams,
        s: &mut Relink,
    ) -> Vec<u32> {
        let links = self.links(i, level);
        if links.iter().all(|&nb| !is_dead[nb as usize]) {
            return links.to_vec();
        }
        // Kept links first; candidates are the removed neighbours' live
        // neighbours that are not linked already.
        let mut out: Vec<u32> = links
            .iter()
            .copied()
            .filter(|&nb| !is_dead[nb as usize])
            .collect();
        s.ids.clear();
        for &nb in links.iter().filter(|&&nb| is_dead[nb as usize]) {
            // A removed neighbour is on this layer (it was linked on it), so
            // its own list on the layer exists.
            s.ids.extend(
                self.links(nb, level)
                    .iter()
                    .copied()
                    .filter(|&x| x != i && !is_dead[x as usize] && !out.contains(&x)),
            );
        }
        s.ids.sort_unstable();
        s.ids.dedup();
        let vectors: Vectors<'_> = self.view();
        let base = vectors.get(i);
        s.cands.clear();
        s.cands.extend(s.ids.iter().map(|&id| Cand {
            dist: D::eval(base, vectors.get(id)),
            id,
        }));
        s.cands.sort_unstable();
        let cap = if level == 0 { 2 * self.m } else { self.m };
        // The construction heuristic, seeded with the kept links: a
        // candidate is taken if no link already chosen is closer to it than
        // the node is; with `keep_pruned`, rejected candidates fill what is
        // left by distance.
        let mut pruned = false;
        for c in &s.cands {
            if out.len() >= cap {
                break;
            }
            let cv = vectors.get(c.id);
            if out.iter().all(|&x| D::eval(cv, vectors.get(x)) >= c.dist) {
                out.push(c.id);
            } else {
                pruned = true;
            }
        }
        if params.keep_pruned && pruned {
            for c in &s.cands {
                if out.len() >= cap {
                    break;
                }
                if !out.contains(&c.id) {
                    out.push(c.id);
                }
            }
        }
        out
    }
}

#[derive(Default)]
struct Relink {
    ids: Vec<u32>,
    cands: Vec<Cand>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::normalize;
    use crate::recall_at_k;
    use crate::rng::SplitMix64;

    fn clustered(n: usize, dim: usize, seed: u64) -> Vec<f32> {
        let mut r = SplitMix64::new(seed);
        let centres: Vec<f32> = (0..20 * dim).map(|_| r.next_f64() as f32 - 0.5).collect();
        let mut data = Vec::with_capacity(n * dim);
        for _ in 0..n {
            let c = (r.next_u64() % 20) as usize;
            let start = data.len();
            data.extend(
                centres[c * dim..(c + 1) * dim]
                    .iter()
                    .map(|&x| x + 0.15 * (r.next_f64() as f32 - 0.5)),
            );
            normalize(&mut data[start..]);
        }
        data
    }

    /// Deleting a third of the index, compaction keeps recall of the
    /// survivors close to a fresh build over the survivors alone.
    #[test]
    fn compaction_recall_matches_a_fresh_build() {
        let dim = 16;
        let n = 6_000;
        let data = clustered(n, dim, 1);
        let p = HnswParams {
            m: 8,
            threads: 4,
            ..HnswParams::default()
        };
        let idx = Hnsw::build(data.clone(), dim, &p).unwrap();
        let dead = |id: u32| id.is_multiple_of(3) || (1_000..1_500).contains(&id);
        let compacted = idx.compact(dead, &p);
        compacted.check_invariants().unwrap();
        assert!(
            compacted
                .connectivity()
                .iter()
                .all(|c| c.strongly_connected())
        );
        let survivors: Vec<u32> = (0..n as u32).filter(|&i| !dead(i)).collect();
        assert_eq!(compacted.len(), survivors.len());
        let live: Vec<f32> = survivors
            .iter()
            .flat_map(|&i| data[i as usize * dim..(i as usize + 1) * dim].to_vec())
            .collect();
        let fresh = Hnsw::build(live, dim, &p).unwrap();

        let queries = clustered(300, dim, 2);
        let (mut rc, mut rf) = (0.0, 0.0);
        for q in queries.chunks_exact(dim) {
            let truth = compacted.exact_search(q, 10);
            let got = compacted.search(q, 10, 32);
            assert!(got.iter().all(|h| !dead(h.id)));
            rc += recall_at_k(&got, &truth);
            // The fresh build numbers survivors densely: map back.
            let mut f = fresh.search(q, 10, 32);
            for h in &mut f {
                h.id = survivors[h.id as usize];
            }
            rf += recall_at_k(&f, &truth);
        }
        let (rc, rf) = (rc / 300.0, rf / 300.0);
        assert!(rc >= rf - 0.02, "compacted {rc} vs fresh {rf}");
    }

    /// A relinked node keeps every link to a surviving node, on every
    /// layer; only the slots of removed neighbours are refilled. (This is
    /// what fixed compacted recall@10 at 10% deleted on the trained
    /// embeddings: 0.9928 before, 0.9988 after, fresh build 0.9986.)
    #[test]
    fn compaction_keeps_live_links() {
        let dim = 16;
        let data = clustered(4_000, dim, 5);
        let p = HnswParams {
            m: 8,
            threads: 4,
            ..HnswParams::default()
        };
        let idx = Hnsw::build(data, dim, &p).unwrap();
        let dead = |id: u32| id % 10 == 3;
        // Without the connectivity repair, which may swap links afterwards.
        let compacted = idx.compact(
            dead,
            &HnswParams {
                repair: false,
                ..p.clone()
            },
        );
        let mut refilled = 0;
        for old in (0..idx.len() as u32).filter(|&i| !dead(idx.label(i))) {
            let new = compacted.node(idx.label(old)).unwrap();
            for level in 0..=idx.levels[old as usize] as usize {
                let before: Vec<u32> = idx
                    .links(old, level)
                    .iter()
                    .map(|&x| idx.label(x))
                    .collect();
                let after: Vec<u32> = compacted
                    .links(new, level)
                    .iter()
                    .map(|&x| compacted.label(x))
                    .collect();
                for l in before.iter().filter(|&&l| !dead(l)) {
                    assert!(after.contains(l), "node {old} level {level} lost link {l}");
                }
                refilled +=
                    usize::from(before.iter().any(|&l| dead(l)) && after.len() >= before.len());
            }
        }
        assert!(refilled > 0, "freed slots were refilled somewhere");
    }

    #[test]
    fn compacting_everything_or_nothing() {
        let dim = 4;
        let data = clustered(300, dim, 3);
        let p = HnswParams {
            threads: 1,
            ..HnswParams::default()
        };
        let idx = Hnsw::build(data, dim, &p).unwrap();
        let same = idx.compact(|_| false, &p);
        assert_eq!(same.len(), 300);
        let empty = idx.compact(|_| true, &p);
        assert!(empty.is_empty());
        empty.check_invariants().unwrap();
        assert!(empty.search(&[1.0, 0.0, 0.0, 0.0], 5, 10).is_empty());
        // Only the entry point removed.
        let ep = idx.label(idx.entry_point);
        let one = idx.compact(|id| id == ep, &p);
        one.check_invariants().unwrap();
        assert_eq!(one.len(), 299);
        assert!(!one.contains(ep));
        assert!(one.connectivity().iter().all(|c| c.strongly_connected()));
    }
}
