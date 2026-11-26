//! Exact search, the ground truth for recall measurements.

use std::collections::BinaryHeap;

use crate::Neighbor;
use crate::distance::Metric;
use crate::search::Cand;

/// Exact top-`k` of `query` against `data` (`data.len() / dim` row-major
/// vectors), closest first. One pass with a bounded max-heap: O(n * dim)
/// distance work plus O(n log k) worst case, typically far less because most
/// candidates fail the comparison with the current k-th best.
///
/// # Panics
/// Panics if `query.len() != dim` or `data.len()` is not a multiple of `dim`.
#[must_use]
pub fn exact_search(
    data: &[f32],
    dim: usize,
    metric: Metric,
    query: &[f32],
    k: usize,
) -> Vec<Neighbor> {
    assert_eq!(query.len(), dim, "query dimension mismatch");
    assert!(
        data.len().is_multiple_of(dim),
        "data length is not a multiple of dim"
    );
    if k == 0 {
        return Vec::new();
    }
    let mut heap: BinaryHeap<Cand> = BinaryHeap::with_capacity(k + 1);
    for (i, v) in data.chunks_exact(dim).enumerate() {
        let c = Cand {
            dist: metric.distance(query, v),
            id: i as u32,
        };
        if heap.len() < k {
            heap.push(c);
        } else if heap.peek().is_some_and(|worst| c < *worst) {
            heap.pop();
            heap.push(c);
        }
    }
    let mut out: Vec<Neighbor> = heap
        .into_iter()
        .map(|c| Neighbor {
            id: c.id,
            distance: c.dist,
        })
        .collect();
    out.sort_unstable_by(|a, b| a.distance.total_cmp(&b.distance).then(a.id.cmp(&b.id)));
    out
}

/// Recall@k as defined by ann-benchmarks: the fraction of returned results
/// whose distance is within the exact k-th distance (plus a small tolerance).
/// Unlike id-set intersection, this does not penalise returning a different
/// member of a set of exactly tied neighbours.
#[must_use]
pub fn recall_at_k(approx: &[Neighbor], exact: &[Neighbor]) -> f64 {
    let Some(kth) = exact.last() else {
        return 1.0;
    };
    let threshold = kth.distance + 1e-6 * kth.distance.abs().max(1.0);
    let hits = approx
        .iter()
        .take(exact.len())
        .filter(|n| n.distance <= threshold)
        .count();
    hits as f64 / exact.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_search_orders_by_distance() {
        let data = [0.0, 0.0, 3.0, 0.0, 1.0, 0.0, 2.0, 0.0];
        let hits = exact_search(&data, 2, Metric::L2, &[0.9, 0.0], 3);
        let ids: Vec<u32> = hits.iter().map(|h| h.id).collect();
        assert_eq!(ids, vec![2, 0, 3]);
    }

    #[test]
    fn recall_counts_ties_as_hits() {
        let exact = [
            Neighbor {
                id: 0,
                distance: 1.0,
            },
            Neighbor {
                id: 1,
                distance: 2.0,
            },
        ];
        let tied = [
            Neighbor {
                id: 0,
                distance: 1.0,
            },
            Neighbor {
                id: 9,
                distance: 2.0,
            },
        ];
        assert!((recall_at_k(&tied, &exact) - 1.0).abs() < 1e-12);
        let miss = [
            Neighbor {
                id: 0,
                distance: 1.0,
            },
            Neighbor {
                id: 9,
                distance: 2.5,
            },
        ];
        assert!((recall_at_k(&miss, &exact) - 0.5).abs() < 1e-12);
        assert!((recall_at_k(&[], &exact)).abs() < 1e-12);
    }
}
