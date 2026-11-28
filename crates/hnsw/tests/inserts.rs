//! Online inserts: `Hnsw::extend` and the graph-plus-delta `Segments`.

use std::sync::Arc;

use proptest::prelude::*;
use rankd_hnsw::{Hnsw, HnswParams, Metric, Neighbor, Segments, exact_search, recall_at_k};

/// (dim, base rows, inserted batches), all row-major. Values come from a small
/// alphabet part of the time so duplicates and ties are common.
fn base_and_batches(
    max_base: usize,
    max_batch: usize,
    max_dim: usize,
) -> impl Strategy<Value = (usize, Vec<f32>, Vec<Vec<f32>>)> {
    (
        1..=max_dim,
        0..=max_base,
        prop::collection::vec(1..=max_batch, 1..4),
    )
        .prop_flat_map(|(dim, n, batches)| {
            let value = || {
                prop_oneof![
                    3 => -10.0f32..10.0,
                    1 => (-2i8..=2).prop_map(f32::from),
                ]
            };
            let base = prop::collection::vec(value(), n * dim);
            let rest: Vec<_> = batches
                .into_iter()
                .map(|b| prop::collection::vec(value(), b * dim))
                .collect();
            (Just(dim), base, rest)
        })
}

fn params(metric: Metric) -> HnswParams {
    HnswParams {
        m: 6,
        ef_construction: 32,
        metric,
        seed: 3,
        threads: 1,
        ..HnswParams::default()
    }
}

fn metric() -> impl Strategy<Value = Metric> {
    prop_oneof![Just(Metric::L2), Just(Metric::InnerProduct)]
}

fn normalise_rows(data: &mut [f32], dim: usize) {
    for v in data.chunks_exact_mut(dim) {
        rankd_hnsw::normalize(v);
    }
}

fn check_results(
    hits: &[Neighbor],
    all: &[f32],
    dim: usize,
    metric: Metric,
    q: &[f32],
    k: usize,
) -> Result<(), TestCaseError> {
    let n = all.len() / dim;
    prop_assert!(hits.len() <= k.min(n));
    for w in hits.windows(2) {
        prop_assert!(w[0].distance <= w[1].distance);
    }
    let mut ids: Vec<u32> = hits.iter().map(|h| h.id).collect();
    ids.sort_unstable();
    ids.dedup();
    prop_assert_eq!(ids.len(), hits.len());
    for h in hits {
        prop_assert!((h.id as usize) < n);
        let v = &all[h.id as usize * dim..(h.id as usize + 1) * dim];
        let d = metric.distance(q, v);
        prop_assert!((d - h.distance).abs() <= 1e-4 * d.abs().max(1.0));
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 96, ..ProptestConfig::default() })]

    /// Extending a frozen index (repeatedly) yields a valid graph that is
    /// strongly connected on every layer, keeps every existing vector at its
    /// id, and answers a full-width search exactly.
    #[test]
    fn extended_index_is_valid_connected_and_exact(
        (dim, mut base, mut batches) in base_and_batches(150, 60, 6),
        metric in metric(),
        k in 1usize..20,
        pick in any::<prop::sample::Index>(),
    ) {
        if metric == Metric::InnerProduct {
            normalise_rows(&mut base, dim);
            for b in &mut batches {
                normalise_rows(b, dim);
            }
        }
        let p = params(metric);
        let mut idx = Hnsw::build(base.clone(), dim, &p).unwrap();
        let mut all = base;
        for b in &batches {
            idx = idx.extend(b, &p).unwrap();
            all.extend_from_slice(b);
        }
        prop_assert_eq!(idx.check_invariants(), Ok(()));
        prop_assert_eq!(idx.vectors(), &all[..]);
        for layer in idx.connectivity() {
            prop_assert!(layer.strongly_connected(), "{:?}", layer);
        }
        let n = all.len() / dim;
        let q = idx.vector(pick.index(n) as u32).to_vec();
        let approx = idx.search(&q, k, n);
        let exact = exact_search(&all, dim, metric, &q, k);
        prop_assert_eq!(approx.len(), exact.len());
        prop_assert!((recall_at_k(&approx, &exact) - 1.0).abs() < 1e-12);
    }

    /// Search over graph plus delta returns sorted, unique ids with exact
    /// distances, is exact with a full-width beam, and finds every inserted
    /// vector (distance 0) before and after the delta is merged.
    #[test]
    fn search_after_inserts_is_correct(
        (dim, mut base, mut batches) in base_and_batches(150, 60, 6),
        metric in metric(),
        k in 0usize..25,
        ef in 0usize..60,
        query_seed in any::<u64>(),
    ) {
        if metric == Metric::InnerProduct {
            normalise_rows(&mut base, dim);
            for b in &mut batches {
                normalise_rows(b, dim);
            }
        }
        let p = params(metric);
        let mut seg = Segments::new(Arc::new(Hnsw::build(base.clone(), dim, &p).unwrap()));
        let mut all = base;
        let q: Vec<f32> = (0..dim)
            .map(|i| ((query_seed >> (i % 60)) & 0xff) as f32 / 25.0 - 5.0)
            .collect();
        // Merge after the first batch only, so later batches stay in a delta
        // on top of a merged graph.
        for (i, b) in batches.iter().enumerate() {
            seg = seg.appended(b).unwrap();
            all.extend_from_slice(b);
            if i == 0 {
                let merged = seg.merge(&p).unwrap();
                seg = seg.rebase(merged);
            }
            prop_assert_eq!(seg.len(), all.len() / dim);
            let n = seg.len();
            for id in 0..n as u32 {
                prop_assert_eq!(seg.vector(id), &all[id as usize * dim..(id as usize + 1) * dim]);
            }
            check_results(&seg.search(&q, k, ef), &all, dim, metric, &q, k)?;
            let full = seg.search(&q, k.max(1), n);
            let exact = exact_search(&all, dim, metric, &q, k.max(1));
            prop_assert!((recall_at_k(&full, &exact) - 1.0).abs() < 1e-12);
            // Every inserted vector is found at distance 0 (or an exact
            // duplicate is, at the same distance).
            for id in (n - b.len() / dim)..n {
                let v = seg.vector(id as u32).to_vec();
                let hit = seg.search(&v, 1, 32);
                let own = metric.distance(&v, &v);
                prop_assert!(
                    (hit[0].distance - own).abs() <= 1e-5,
                    "inserted {} not found: {:?}", id, hit
                );
            }
        }
    }

    /// The filter applies to delta rows as it does to graph nodes.
    #[test]
    fn filter_applies_to_inserted_items(
        (dim, base, batches) in base_and_batches(100, 60, 6),
        modulus in 2u32..5,
        k in 1usize..20,
    ) {
        let p = params(Metric::L2);
        let mut seg = Segments::new(Arc::new(Hnsw::build(base, dim, &p).unwrap()));
        for b in &batches {
            seg = seg.appended(b).unwrap();
        }
        let n = seg.len();
        let q = seg.vector(n as u32 - 1).to_vec();
        let mut out = Vec::new();
        let mut scratch = rankd_hnsw::SearchScratch::new();
        seg.search_with(&q, k, n, &|id| id % modulus == 0, &mut scratch, &mut out);
        prop_assert!(out.iter().all(|h| h.id % modulus == 0));
        let allowed = (0..n as u32).filter(|id| id % modulus == 0).count();
        prop_assert_eq!(out.len(), k.min(allowed));
    }
}

#[test]
fn appended_rejects_bad_rows() {
    let p = params(Metric::L2);
    let seg = Segments::new(Arc::new(
        Hnsw::build(vec![0.0, 1.0, 1.0, 0.0], 2, &p).unwrap(),
    ));
    assert!(seg.appended(&[1.0, 2.0, 3.0]).is_err());
    assert!(seg.appended(&[1.0, f32::NAN]).is_err());
    assert_eq!(seg.appended(&[]).unwrap().len(), 2);
    let bad = HnswParams { m: 7, ..p };
    assert!(seg.base().extend(&[1.0, 1.0], &bad).is_err());
}

/// Unit vectors scattered around `centres` random centres.
fn clustered(n: usize, dim: usize, centres: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    let mut rnd = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    let c: Vec<f32> = (0..centres * dim).map(|_| rnd()).collect();
    let mut out = Vec::with_capacity(n * dim);
    for i in 0..n {
        let centre = &c[(i % centres) * dim..(i % centres + 1) * dim];
        let mut v: Vec<f32> = centre.iter().map(|x| x + 0.5 * rnd()).collect();
        rankd_hnsw::normalize(&mut v);
        out.extend_from_slice(&v);
    }
    out
}

/// Recall on inserted items: grow an index from 4,000 to 10,000 vectors in
/// batches, merging each, and compare recall@10 for queries next to the
/// inserted vectors with a from-scratch build of the same data.
#[test]
fn recall_on_inserted_items_matches_a_fresh_build() {
    let dim = 32;
    let all = clustered(10_000, dim, 24, 11);
    let p = HnswParams {
        m: 12,
        ef_construction: 100,
        threads: 4,
        ..HnswParams::default()
    };
    let base_n = 4_000;
    let mut seg = Segments::new(Arc::new(
        Hnsw::build(all[..base_n * dim].to_vec(), dim, &p).unwrap(),
    ));
    for batch in all[base_n * dim..].chunks(1_500 * dim) {
        seg = seg.appended(batch).unwrap();
        // Search before the merge: inserted vectors are in the exact delta.
        let first_new = seg.base_len() as u32;
        let hit = seg.search(seg.vector(first_new), 1, 16);
        assert_eq!(
            hit[0].distance,
            seg.metric()
                .distance(seg.vector(first_new), seg.vector(first_new))
        );
        let merged = seg.merge(&p).unwrap();
        seg = seg.rebase(merged);
        assert_eq!(seg.delta_len(), 0);
    }
    let grown = Arc::clone(seg.base());
    grown.check_invariants().unwrap();
    assert!(grown.connectivity().iter().all(|l| l.strongly_connected()));
    let fresh = Hnsw::build(all.clone(), dim, &p).unwrap();

    // Queries: perturbed copies of inserted vectors.
    let queries = clustered(400, dim, 24, 99);
    let recall = |idx: &Hnsw| {
        let mut total = 0.0;
        for (i, noise) in queries.chunks_exact(dim).enumerate() {
            let id = base_n + (i * 13) % (10_000 - base_n);
            let mut q: Vec<f32> = all[id * dim..(id + 1) * dim]
                .iter()
                .zip(noise)
                .map(|(a, b)| a + 0.2 * b)
                .collect();
            rankd_hnsw::normalize(&mut q);
            let exact = exact_search(&all, dim, Metric::InnerProduct, &q, 10);
            total += recall_at_k(&idx.search(&q, 10, 64), &exact);
        }
        total / 400.0
    };
    let (rg, rf) = (recall(&grown), recall(&fresh));
    assert!(rg > 0.95, "grown {rg}, fresh {rf}");
    assert!((rg - rf).abs() < 0.02, "grown {rg}, fresh {rf}");
}

/// 1-D rows for the regression below (shrunk from a CI failure).
#[rustfmt::skip]
const DUPLICATE_CLUSTERS_BASE: [f32; 118] = [
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.5336144, 2.0, 4.2344594, 4.1514397, -4.43068, -2.159728,
    -1.1412957, -3.1809459, -6.4699407, -2.0423188, 5.2388134, 2.5060358, -6.056427, -3.6594307,
    1.0, 0.0, -5.367248, -1.9647702, 9.305687, 2.0, 5.509187, -3.415369, 3.3510385, -5.9310026,
    -7.548666, -1.0475537, -9.044983, -4.463755, 5.553551, -1.6026566, -6.2027116, 9.192773,
    2.3307877, 9.928962, -4.4482794, 9.262103, -9.156198, 7.3116555, 0.0, -6.8525095, 5.204711,
    2.0, -2.8259795, -8.252818, -2.4575198, -6.2803617, -5.9812775, 8.50991, -9.280815,
    -1.1098576, 4.3505664, -9.800124, -9.227179, -8.135003, 0.07680301, -3.8063135, 2.0,
    -2.0898447, 0.057224948, 0.0031402647, -7.4494095, -2.1666815, -2.4682624, 2.0, 9.045768,
    -0.19231038, -5.5316944, 2.0, 7.7470126, -1.9148844, 4.4473853, 9.179311, 1.4660898,
    4.0681667, -6.0046053, -2.7828777, 2.2876277, 2.0, 0.0, 2.0, 7.865584, 2.0, 2.2724388,
    -9.771268, 0.89153117, -8.950598, 0.8274375, 0.0, 4.7229166, 6.346013, 4.5842905, 4.7079473,
    2.0302422, 8.789952, -4.986708, 7.375836, 6.5755525, -1.8058136, -7.3485637, 8.284323,
    2.6639907, -6.7387137, -3.993743, 9.211, 6.664432, -1.4422542, 3.6907005, 2.4020393, 2.0,
    0.387661, 1.2664988, -9.672734,
];

#[rustfmt::skip]
const DUPLICATE_CLUSTERS_BATCH: [f32; 56] = [
    0.24254943, -2.6297154, -7.274871, -1.3447872, -8.032166, 3.115061, 1.1998498, 5.411541,
    2.0, -4.364236, 0.953958, 9.010215, 6.345514, 1.7068701, 0.0, 0.0, -8.741433, -5.6632304,
    5.5166464, -7.405691, -1.3537772, -3.2038665, -4.6990747, -8.174803, -8.323365, -1.7681711,
    9.854363, 2.3376927, 6.068408, 1.0, 9.725709, 4.643922, 2.0, -0.14951907, 1.0, -5.01329,
    1.8455653, -2.0, 3.004445, 2.8937037, 1.0, -2.2598875, -6.1470723, 0.0, 2.6782067, 4.646491,
    7.4800334, -8.97227, 1.6371751, -9.1679535, -3.2826977, -1.6723902, -1.0, -1.0, -4.688708,
    -0.9110985,
];

/// Regression (found by `search_after_inserts_is_correct`): 1-D data where
/// 0.0 and 2.0 each occur a dozen times. The neighbour heuristic used to
/// accept every exact copy of the node being linked (a copy is never closer
/// to a kept neighbour than to the node itself), so each copy's list filled
/// with copies and the cluster became a clique with no edges out. Inserting
/// this batch into the frozen graph, the searches for -1.0 and -0.911 ran
/// from the entry point at 1.0 into those cliques, never reached the
/// negative values, and linked the new nodes among the positives; a search
/// for -0.911 then returned a node at distance 0.58. (The fresh build of the
/// same rows had the same closed cliques and only escaped by its different
/// level draws.) Once the heuristic was fixed, the connectivity repair still
/// closed two copies of 0.0: raising the new copies' in-degree, it evicted
/// the farthest links of a full list, which were its only links to other
/// values.
#[test]
fn extend_through_duplicate_clusters_finds_every_inserted_vector() {
    let base = DUPLICATE_CLUSTERS_BASE.to_vec();
    let batch = DUPLICATE_CLUSTERS_BATCH;
    let p = params(Metric::L2);
    let seg = Segments::new(Arc::new(Hnsw::build(base.clone(), 1, &p).unwrap()));
    let seg = seg.appended(&batch).unwrap();
    let merged = seg.merge(&p).unwrap();
    let merged = Arc::clone(seg.rebase(merged).base());
    merged.check_invariants().unwrap();
    let all: Vec<f32> = base.iter().chain(&batch).copied().collect();
    let fresh = Hnsw::build(all.clone(), 1, &p).unwrap();
    for idx in [&*merged, &fresh] {
        for id in base.len()..all.len() {
            let v = idx.vector(id as u32).to_vec();
            let hit = idx.search(&v, 1, 32);
            assert_eq!(
                hit[0].distance, 0.0,
                "inserted {id} ({}) not found: {hit:?}",
                v[0]
            );
        }
        // No duplicate cluster is closed: every node links to a vector
        // other than its own value.
        for id in 0..all.len() as u32 {
            let links = idx.neighbors(id, 0).unwrap();
            assert!(
                links.iter().any(|&n| all[n as usize] != all[id as usize]),
                "node {id} ({}) links only to copies: {links:?}",
                all[id as usize]
            );
        }
    }
}
