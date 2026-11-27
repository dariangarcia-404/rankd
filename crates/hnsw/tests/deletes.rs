//! Deletes: tombstones filtered inside the graph walk, and compaction at
//! merge time, checked against a model of the live set.

use std::collections::BTreeMap;
use std::sync::Arc;

use proptest::prelude::*;
use rankd_hnsw::{
    DeleteError, Hnsw, HnswParams, Merged, Metric, Quantization, Segments, recall_at_k,
};

#[derive(Debug, Clone)]
enum Op {
    /// Append this many rows (taken from the vector pool).
    Insert(usize),
    /// Delete the live item at this position among the live ids.
    Delete(prop::sample::Index),
    /// Delete an id that was never assigned, or one already deleted.
    BadDelete(prop::sample::Index),
    /// Merge now and install the result immediately.
    Merge,
    /// Merge now, install the result after the following operations.
    MergeLater,
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        3 => (1usize..12).prop_map(Op::Insert),
        5 => any::<prop::sample::Index>().prop_map(Op::Delete),
        1 => any::<prop::sample::Index>().prop_map(Op::BadDelete),
        2 => Just(Op::Merge),
        1 => Just(Op::MergeLater),
    ]
}

/// (dim, pool of vectors, initial count, operations). Values come from a
/// small alphabet part of the time, so duplicates and ties are common.
fn scenario() -> impl Strategy<Value = (usize, Vec<f32>, usize, Vec<Op>)> {
    (1usize..=6, 0usize..80, prop::collection::vec(op(), 1..16)).prop_flat_map(
        |(dim, initial, ops)| {
            let value = prop_oneof![
                3 => -10.0f32..10.0,
                1 => (-2i8..=2).prop_map(f32::from),
            ];
            let pool = prop::collection::vec(value, (initial + 12 * 16) * dim);
            (Just(dim), pool, Just(initial), Just(ops))
        },
    )
}

fn params(quantization: Quantization) -> HnswParams {
    HnswParams {
        m: 4,
        ef_construction: 24,
        metric: Metric::L2,
        seed: 9,
        threads: 1,
        quantization,
        ..HnswParams::default()
    }
}

/// Live items of the model, by id.
type Model = BTreeMap<u32, Vec<f32>>;

fn exact(model: &Model, q: &[f32], k: usize) -> Vec<rankd_hnsw::Neighbor> {
    let mut all: Vec<_> = model
        .iter()
        .map(|(&id, v)| rankd_hnsw::Neighbor {
            id,
            distance: Metric::L2.distance(q, v),
        })
        .collect();
    all.sort_by(|a, b| a.distance.total_cmp(&b.distance).then(a.id.cmp(&b.id)));
    all.truncate(k);
    all
}

/// Every check that must hold between any two operations.
fn check(seg: &Segments, model: &Model, deleted: &[u32], dim: usize) -> Result<(), TestCaseError> {
    prop_assert_eq!(seg.len(), model.len());
    prop_assert_eq!(seg.deleted_count(), deleted.len());
    for (&id, v) in model {
        prop_assert!(seg.is_live(id));
        prop_assert_eq!(seg.vector(id), &v[..]);
    }
    for &id in deleted {
        prop_assert!(!seg.is_live(id));
        prop_assert!(seg.is_deleted(id));
    }
    let width = seg.base_len() + seg.delta_len() + 1;
    let queries: Vec<Vec<f32>> = model
        .values()
        .take(3)
        .cloned()
        .chain(std::iter::once(vec![0.5; dim]))
        .collect();
    for q in &queries {
        for k in [1, 5, 40] {
            // Narrow beam: deleted items never come back.
            let narrow = seg.search(q, k, 4);
            prop_assert!(narrow.iter().all(|h| model.contains_key(&h.id)));
            // Full-width beam: exact over the live set, because the graph
            // is strongly connected and tombstoned nodes are still walked.
            let full = seg.search(q, k, width);
            let truth = exact(model, q, k);
            prop_assert_eq!(full.len(), truth.len());
            prop_assert!(full.iter().all(|h| model.contains_key(&h.id)));
            prop_assert!((recall_at_k(&full, &truth) - 1.0).abs() < 1e-12);
        }
    }
    Ok(())
}

fn check_merged_graph(seg: &Segments, deleted: &[u32]) -> Result<(), TestCaseError> {
    let base = seg.base();
    prop_assert_eq!(base.check_invariants(), Ok(()));
    prop_assert!(deleted.iter().all(|&id| !base.contains(id)));
    if !base.is_empty() {
        for layer in base.connectivity() {
            prop_assert!(layer.strongly_connected(), "{:?}", layer);
        }
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

    #[test]
    fn deletes_and_merges_match_the_model(
        (dim, pool, initial, ops) in scenario(),
        quantization in prop_oneof![Just(Quantization::None), Just(Quantization::Sq8)],
    ) {
        let p = params(quantization);
        let row = |i: usize| pool[i * dim..(i + 1) * dim].to_vec();
        let mut used = initial;
        let base = Hnsw::build(pool[..initial * dim].to_vec(), dim, &p).unwrap();
        let mut seg = Segments::new(Arc::new(base));
        let mut model: Model = (0..initial).map(|i| (i as u32, row(i))).collect();
        let mut deleted: Vec<u32> = Vec::new();
        let mut pending: Option<Merged> = None;
        check(&seg, &model, &deleted, dim)?;

        for op in ops {
            match op {
                Op::Insert(n) => {
                    let first = seg.next_id();
                    seg = seg.appended(&pool[used * dim..(used + n) * dim]).unwrap();
                    for j in 0..n {
                        model.insert(first + j as u32, row(used + j));
                    }
                    used += n;
                }
                Op::Delete(at) => {
                    if model.is_empty() {
                        continue;
                    }
                    let id = *model.keys().nth(at.index(model.len())).unwrap();
                    seg = seg.delete(id).unwrap();
                    model.remove(&id);
                    deleted.push(id);
                }
                Op::BadDelete(at) => {
                    if !deleted.is_empty() && at.index(2) == 0 {
                        let id = deleted[at.index(deleted.len())];
                        prop_assert_eq!(seg.delete(id).unwrap_err(), DeleteError::AlreadyDeleted(id));
                    } else {
                        let id = seg.next_id() + at.index(5) as u32;
                        prop_assert_eq!(seg.delete(id).unwrap_err(), DeleteError::Unknown(id));
                    }
                }
                Op::Merge => {
                    // One merge at a time, as in the serving catalog.
                    if let Some(m) = pending.take() {
                        seg = seg.rebase(m);
                    }
                    let merged = seg.merge(&p).unwrap();
                    seg = seg.rebase(merged);
                    prop_assert_eq!(seg.delta_len(), 0);
                    prop_assert_eq!(seg.pending_deletes(), 0);
                    prop_assert_eq!(seg.base_len(), model.len());
                    check_merged_graph(&seg, &deleted)?;
                }
                Op::MergeLater => {
                    if let Some(m) = pending.take() {
                        seg = seg.rebase(m);
                    }
                    pending = Some(seg.merge(&p).unwrap());
                }
            }
            check(&seg, &model, &deleted, dim)?;
        }
        if let Some(m) = pending.take() {
            seg = seg.rebase(m);
            check(&seg, &model, &deleted, dim)?;
            prop_assert_eq!(seg.base().check_invariants(), Ok(()));
        }
        // A final merge leaves exactly the live items, all in the graph.
        seg = seg.rebase(seg.merge(&p).unwrap());
        prop_assert_eq!(seg.base_len(), model.len());
        check_merged_graph(&seg, &deleted)?;
        check(&seg, &model, &deleted, dim)?;
    }

    /// `from_parts` rebuilds an equal collection from what a snapshot stores.
    #[test]
    fn from_parts_round_trips(
        (dim, pool, initial, ops) in scenario(),
    ) {
        let p = params(Quantization::None);
        let mut used = initial;
        let mut seg = Segments::new(Arc::new(Hnsw::build(pool[..initial * dim].to_vec(), dim, &p).unwrap()));
        for op in ops {
            match op {
                Op::Insert(n) => {
                    seg = seg.appended(&pool[used * dim..(used + n) * dim]).unwrap();
                    used += n;
                }
                Op::Delete(at) => {
                    let live: Vec<u32> = (0..seg.next_id()).filter(|&id| seg.is_live(id)).collect();
                    if !live.is_empty() {
                        seg = seg.delete(live[at.index(live.len())]).unwrap();
                    }
                }
                Op::Merge | Op::MergeLater => seg = seg.rebase(seg.merge(&p).unwrap()),
                Op::BadDelete(_) => {}
            }
        }
        let deleted: Vec<u32> = seg.deleted_ids().collect();
        let back = Segments::from_parts(
            Arc::clone(seg.base()),
            seg.delta_first(),
            &seg.delta().to_vec(),
            &deleted,
        ).unwrap();
        prop_assert_eq!(back.len(), seg.len());
        prop_assert_eq!(back.next_id(), seg.next_id());
        prop_assert_eq!(back.pending_deletes(), seg.pending_deletes());
        let q = vec![0.25; dim];
        prop_assert_eq!(back.search(&q, 10, 64), seg.search(&q, 10, 64));
    }
}

#[test]
fn from_parts_rejects_inconsistent_parts() {
    let p = params(Quantization::None);
    let base = Arc::new(Hnsw::build(vec![0.0, 1.0, 2.0, 3.0], 1, &p).unwrap());
    assert!(Segments::from_parts(Arc::clone(&base), 2, &[], &[]).is_err());
    assert!(Segments::from_parts(Arc::clone(&base), 4, &[5.0], &[5]).is_err());
    assert!(Segments::from_parts(Arc::clone(&base), 4, &[5.0], &[1, 1]).is_err());
    // Ids 4 and 5 are neither stored nor deleted.
    assert!(Segments::from_parts(Arc::clone(&base), 6, &[5.0], &[1, 6]).is_err());
    let ok = Segments::from_parts(base, 6, &[5.0], &[1, 4, 5, 6]).unwrap();
    // Ids 4 and 5 were removed by an earlier compaction; 1 and 6 are pending.
    assert_eq!(ok.pending_deletes(), 2);
    assert_eq!(ok.len(), 3);
    assert_eq!(ok.next_id(), 7);
}

#[test]
#[should_panic(expected = "does not extend")]
fn a_stale_merge_cannot_be_installed() {
    let p = params(Quantization::None);
    let base = Arc::new(Hnsw::build(vec![0.0, 1.0, 2.0, 3.0], 1, &p).unwrap());
    let seg = Segments::new(base).appended(&[4.0]).unwrap();
    let first = seg.merge(&p).unwrap();
    let second = seg.merge(&p).unwrap();
    let seg = seg.rebase(first);
    let _ = seg.rebase(second);
}
