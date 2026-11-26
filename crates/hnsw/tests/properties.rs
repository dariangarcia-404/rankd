//! Property tests for the HNSW index.

use proptest::prelude::*;
use rankd_hnsw::{Hnsw, HnswParams, Metric, exact_search, recall_at_k};

/// A random dataset: (dim, row-major data). Values come from a small alphabet
/// part of the time so duplicates and exact ties are common.
fn dataset(max_n: usize, max_dim: usize) -> impl Strategy<Value = (usize, Vec<f32>)> {
    (1..=max_dim, 1..=max_n).prop_flat_map(|(dim, n)| {
        let value = prop_oneof![
            3 => -10.0f32..10.0,
            1 => (-2i8..=2).prop_map(f32::from),
        ];
        (Just(dim), proptest::collection::vec(value, n * dim))
    })
}

fn params(m: usize, ef_construction: usize, metric: Metric, threads: usize) -> HnswParams {
    HnswParams {
        m,
        ef_construction,
        metric,
        seed: 17,
        threads,
        keep_pruned: true,
        repair: true,
    }
}

/// Whether every node on the base layer can reach every other.
fn strongly_connected(idx: &Hnsw) -> bool {
    let n = idx.len();
    let mut reverse = vec![Vec::new(); n];
    for i in 0..n as u32 {
        for &nb in idx.neighbors(i, 0).unwrap() {
            reverse[nb as usize].push(i);
        }
    }
    let reaches_all = |next: &dyn Fn(u32) -> Vec<u32>| {
        let mut seen = vec![false; n];
        let mut stack = vec![0u32];
        seen[0] = true;
        while let Some(v) = stack.pop() {
            for w in next(v) {
                if !std::mem::replace(&mut seen[w as usize], true) {
                    stack.push(w);
                }
            }
        }
        seen.iter().all(|&s| s)
    };
    reaches_all(&|v| idx.neighbors(v, 0).unwrap().to_vec())
        && reaches_all(&|v| reverse[v as usize].clone())
}

fn metric() -> impl Strategy<Value = Metric> {
    prop_oneof![Just(Metric::L2), Just(Metric::InnerProduct)]
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 128, ..ProptestConfig::default() })]

    #[test]
    fn graph_invariants_hold(
        (dim, data) in dataset(300, 12),
        m in 2usize..12,
        ef_c in 1usize..64,
        metric in metric(),
    ) {
        let idx = Hnsw::build(data, dim, &params(m, ef_c, metric, 1)).unwrap();
        prop_assert_eq!(idx.check_invariants(), Ok(()));
    }

    /// The post-build repair links every base-layer node into the part of
    /// the graph reachable from the entry point, even with many duplicates.
    /// (Inner product is only a sensible graph distance on unit vectors, so
    /// the data is normalised for that metric, as the docs require.)
    #[test]
    fn every_node_is_reachable_after_repair(
        (dim, mut data) in dataset(300, 8),
        m in 2usize..10,
        ef_c in 1usize..40,
        metric in metric(),
    ) {
        if metric == Metric::InnerProduct {
            for v in data.chunks_exact_mut(dim) {
                rankd_hnsw::normalize(v);
            }
        }
        let idx = Hnsw::build(data, dim, &params(m, ef_c, metric, 1)).unwrap();
        prop_assert_eq!(idx.stats().unreachable_layer0, 0);
        prop_assert_eq!(idx.check_invariants(), Ok(()));
    }

    #[test]
    fn results_are_sorted_unique_and_exact_distances(
        (dim, data) in dataset(300, 12),
        query_seed in any::<u64>(),
        k in 0usize..40,
        ef in 0usize..80,
        metric in metric(),
    ) {
        let n = data.len() / dim;
        let idx = Hnsw::build(data, dim, &params(8, 32, metric, 1)).unwrap();
        let q: Vec<f32> = (0..dim).map(|i| ((query_seed >> (i % 60)) & 0xff) as f32 / 25.0 - 5.0).collect();
        let hits = idx.search(&q, k, ef);
        prop_assert!(hits.len() <= k.min(n));
        for w in hits.windows(2) {
            prop_assert!(w[0].distance <= w[1].distance);
        }
        let mut ids: Vec<u32> = hits.iter().map(|h| h.id).collect();
        ids.sort_unstable();
        ids.dedup();
        prop_assert_eq!(ids.len(), hits.len());
        for h in &hits {
            prop_assert!((h.id as usize) < n);
            let d = metric.distance(&q, idx.vector(h.id));
            prop_assert!((d - h.distance).abs() <= 1e-4 * d.abs().max(1.0));
        }
    }

    /// With a beam as wide as the dataset, the base-layer search visits every
    /// node reachable from where it starts, so on a strongly connected base
    /// layer it is exact. HNSW does not guarantee strong connectivity: pruning
    /// a full neighbour list can drop a node's last incoming edge (proptest
    /// finds such cases), so the property is conditioned on it.
    #[test]
    fn full_beam_search_is_exact_on_connected_graphs(
        (dim, data) in dataset(150, 8),
        k in 1usize..20,
        pick in any::<prop::sample::Index>(),
    ) {
        let n = data.len() / dim;
        let idx = Hnsw::build(data.clone(), dim, &params(6, 40, Metric::L2, 1)).unwrap();
        prop_assume!(strongly_connected(&idx));
        let q = idx.vector(pick.index(n) as u32).to_vec();
        let approx = idx.search(&q, k, n);
        let exact = exact_search(&data, dim, Metric::L2, &q, k);
        prop_assert_eq!(approx.len(), exact.len());
        prop_assert!((recall_at_k(&approx, &exact) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn stored_vectors_find_themselves(
        (dim, data) in dataset(200, 8),
        pick in any::<prop::sample::Index>(),
    ) {
        let n = data.len() / dim;
        let idx = Hnsw::build(data, dim, &params(8, 64, Metric::L2, 1)).unwrap();
        prop_assume!(strongly_connected(&idx));
        let id = pick.index(n) as u32;
        let hits = idx.search(idx.vector(id), 1, 64);
        // An exact duplicate may be returned instead; its distance is still 0.
        prop_assert_eq!(hits[0].distance, 0.0);
    }

    #[test]
    fn filtered_results_satisfy_the_filter(
        (dim, data) in dataset(200, 8),
        modulus in 2u32..5,
        k in 1usize..20,
    ) {
        let n = data.len() / dim;
        let idx = Hnsw::build(data, dim, &params(8, 32, Metric::L2, 1)).unwrap();
        prop_assume!(strongly_connected(&idx));
        let q = idx.vector(0).to_vec();
        let hits = idx.search_filtered(&q, k, n, |id| id % modulus == 0);
        prop_assert!(hits.iter().all(|h| h.id % modulus == 0));
        let allowed = (0..n as u32).filter(|id| id % modulus == 0).count();
        prop_assert_eq!(hits.len(), k.min(allowed));
    }

    #[test]
    fn serialisation_round_trips(
        (dim, data) in dataset(120, 6),
        metric in metric(),
    ) {
        let idx = Hnsw::build(data, dim, &params(4, 16, metric, 1)).unwrap();
        let mut buf = Vec::new();
        idx.write_to(&mut buf).unwrap();
        let back = Hnsw::read_from(&mut buf.as_slice()).unwrap();
        let q = idx.vector(0).to_vec();
        prop_assert_eq!(idx.search(&q, 10, 20), back.search(&q, 10, 20));
        prop_assert_eq!(idx.stats(), back.stats());
    }
}

/// Parallel construction is nondeterministic in edge choice, but must produce
/// a valid graph with the same layer assignment and comparable recall.
#[test]
fn parallel_and_serial_builds_agree_on_quality() {
    let dim = 24;
    let n = 6_000;
    let mut state = 0x1234_5678_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    let data: Vec<f32> = (0..n * dim).map(|_| next()).collect();
    let serial = Hnsw::build(data.clone(), dim, &params(12, 100, Metric::L2, 1)).unwrap();
    let parallel = Hnsw::build(data.clone(), dim, &params(12, 100, Metric::L2, 6)).unwrap();
    parallel.check_invariants().unwrap();
    assert_eq!(
        serial.stats().nodes_per_level,
        parallel.stats().nodes_per_level
    );

    let recall = |idx: &Hnsw| {
        let mut total = 0.0;
        for id in (0..n as u32).step_by(30) {
            let q = idx.vector(id).to_vec();
            total += recall_at_k(
                &idx.search(&q, 10, 50),
                &exact_search(&data, dim, Metric::L2, &q, 10),
            );
        }
        total / (n / 30) as f64
    };
    let (rs, rp) = (recall(&serial), recall(&parallel));
    assert!(rs > 0.9 && rp > 0.9, "serial {rs}, parallel {rp}");
    assert!((rs - rp).abs() < 0.03, "serial {rs}, parallel {rp}");
}
