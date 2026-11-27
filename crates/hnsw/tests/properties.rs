//! Property tests for the HNSW index.

use proptest::prelude::*;
use rankd_hnsw::{Hnsw, HnswParams, Metric, Quantization, exact_search, recall_at_k};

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
        min_in_degree: 4,
        quantization: Quantization::None,
    }
}

/// SQ8, or PQ or OPQ with one or two dimensions per subspace.
fn quantization(dim: usize) -> impl Strategy<Value = Quantization> {
    let pq = if dim.is_multiple_of(2) { dim / 2 } else { dim };
    prop_oneof![
        Just(Quantization::Sq8),
        Just(Quantization::Pq { subspaces: pq }),
        Just(Quantization::Pq { subspaces: dim }),
        Just(Quantization::Opq { subspaces: pq }),
    ]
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

    /// After the repair every layer is strongly connected: every node is
    /// reachable from the entry point and can reach it back, so a search
    /// entering a layer anywhere can reach every node on it. Holds even with
    /// many exact duplicates and tiny `m`. (Inner product is only a sensible
    /// graph distance on unit vectors, so the data is normalised for that
    /// metric, as the docs require.)
    #[test]
    fn every_layer_is_strongly_connected_after_repair(
        (dim, mut data) in dataset(300, 8),
        m in 2usize..10,
        ef_c in 1usize..40,
        min_in_degree in 0usize..6,
        metric in metric(),
    ) {
        if metric == Metric::InnerProduct {
            for v in data.chunks_exact_mut(dim) {
                rankd_hnsw::normalize(v);
            }
        }
        let p = HnswParams { min_in_degree, ..params(m, ef_c, metric, 1) };
        let idx = Hnsw::build(data, dim, &p).unwrap();
        prop_assert_eq!(idx.stats().unreachable_layer0, 0);
        for layer in idx.connectivity() {
            prop_assert!(layer.strongly_connected(), "{:?}", layer);
            prop_assert_eq!(layer.zero_in_degree, 0, "{:?}", layer);
        }
        prop_assert!(strongly_connected(&idx));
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
    /// node reachable from where it starts. Plain HNSW does not guarantee
    /// that this is every node (pruning a full neighbour list can drop a
    /// node's last incoming edge; proptest finds such cases without the
    /// repair), but after the repair the base layer is strongly connected, so
    /// a full-width search is exact on every graph.
    #[test]
    fn full_beam_search_is_exact_on_connected_graphs(
        (dim, data) in dataset(150, 8),
        k in 1usize..20,
        pick in any::<prop::sample::Index>(),
    ) {
        let n = data.len() / dim;
        let idx = Hnsw::build(data.clone(), dim, &params(6, 40, Metric::L2, 1)).unwrap();
        prop_assert!(strongly_connected(&idx));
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
        prop_assert!(strongly_connected(&idx));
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
        prop_assert!(strongly_connected(&idx));
        let q = idx.vector(0).to_vec();
        let hits = idx.search_filtered(&q, k, n, |id| id % modulus == 0);
        prop_assert!(hits.iter().all(|h| h.id % modulus == 0));
        let allowed = (0..n as u32).filter(|id| id % modulus == 0).count();
        prop_assert_eq!(hits.len(), k.min(allowed));
    }

    /// A quantised walk re-scores its beam with the f32 vectors, so results
    /// carry exact distances, respect the filter, and a beam as wide as the
    /// index is exact, whatever the code error.
    #[test]
    fn quantized_search_rescores_exactly(
        ((dim, data), q) in dataset(150, 8).prop_flat_map(|(dim, data)| {
            (Just((dim, data)), quantization(dim))
        }),
        metric in metric(),
        k in 1usize..20,
        modulus in 1u32..4,
        pick in any::<prop::sample::Index>(),
    ) {
        let n = data.len() / dim;
        let p = HnswParams { quantization: q, ..params(6, 40, metric, 1) };
        let idx = Hnsw::build(data.clone(), dim, &p).unwrap();
        prop_assert_eq!(idx.quantization(), q);
        prop_assert_eq!(idx.check_invariants(), Ok(()));
        let query = idx.vector(pick.index(n) as u32).to_vec();
        let hits = idx.search_filtered(&query, k, 16, |id| id % modulus == 0);
        for w in hits.windows(2) {
            prop_assert!(w[0].distance <= w[1].distance);
        }
        for h in &hits {
            prop_assert!(h.id % modulus == 0);
            prop_assert_eq!(h.distance, metric.distance(&query, idx.vector(h.id)));
        }
        if metric == Metric::L2 {
            prop_assert!(strongly_connected(&idx));
            let approx = idx.search(&query, k, n);
            let exact = exact_search(&data, dim, metric, &query, k);
            prop_assert!((recall_at_k(&approx, &exact) - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn serialisation_round_trips(
        ((dim, data), q) in dataset(120, 6).prop_flat_map(|(dim, data)| {
            (Just((dim, data)), prop_oneof![Just(Quantization::None), quantization(dim)])
        }),
        metric in metric(),
    ) {
        let p = HnswParams { quantization: q, ..params(4, 16, metric, 1) };
        let idx = Hnsw::build(data, dim, &p).unwrap();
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

/// Clustered unit vectors with a share of exact duplicates, the shape that
/// produced unreachable and weakly linked nodes on the trained embeddings.
fn clustered_with_duplicates(n: usize, dim: usize, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    let centres: Vec<f32> = (0..16 * dim).map(|_| next()).collect();
    let mut data: Vec<f32> = Vec::with_capacity(n * dim);
    for i in 0..n {
        if i % 10 == 9 {
            let j = (i * 7919) % i;
            data.extend_from_within(j * dim..(j + 1) * dim);
            continue;
        }
        let c = &centres[(i % 16) * dim..(i % 16 + 1) * dim];
        let mut v: Vec<f32> = c.iter().map(|x| x + 0.3 * next()).collect();
        rankd_hnsw::normalize(&mut v);
        data.extend_from_slice(&v);
    }
    data
}

/// The parallel build plus repair leaves every layer strongly connected, and
/// a full-width search from any query is exact.
#[test]
fn parallel_build_is_strongly_connected_on_every_layer() {
    let (n, dim) = (20_000, 16);
    let data = clustered_with_duplicates(n, dim, 7);
    let p = HnswParams {
        m: 8,
        ef_construction: 64,
        threads: 8,
        ..HnswParams::default()
    };
    let idx = Hnsw::build(data.clone(), dim, &p).unwrap();
    idx.check_invariants().unwrap();
    for layer in idx.connectivity() {
        assert!(layer.strongly_connected(), "{layer:?}");
        assert_eq!(layer.zero_in_degree, 0, "{layer:?}");
    }
    for id in (0..n as u32).step_by(997) {
        let q = idx.vector(id).to_vec();
        let approx = idx.search(&q, 50, n);
        let exact = exact_search(&data, dim, Metric::InnerProduct, &q, 50);
        assert!((recall_at_k(&approx, &exact) - 1.0).abs() < 1e-12);
    }
}
