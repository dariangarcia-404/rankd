//! Codebook retraining at merge time: drifted inserts trigger it, inserts
//! from the trained distribution do not, and the retrained codebook survives
//! a snapshot.

use std::path::PathBuf;

use rankd::catalog::MergeConfig;
use rankd::{Engine, EngineConfig, NewItem};
use rankd_hnsw::Quantization;
use std::sync::atomic::Ordering;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny")
}

fn config(quantization: Quantization, snapshot: Option<PathBuf>) -> EngineConfig {
    let mut c = EngineConfig {
        snapshot,
        merge: MergeConfig {
            threshold: usize::MAX,
            retrain_min_items: 20,
            ..MergeConfig::default()
        },
        ..EngineConfig::default()
    };
    c.hnsw.quantization = quantization;
    c
}

/// Trained items' embeddings with a little noise: same distribution.
fn copies(e: &Engine, n: usize) -> Vec<NewItem> {
    let c = e.items();
    (0..n as u32)
        .map(|i| NewItem {
            embedding: c
                .index()
                .vector(i * 7)
                .iter()
                .enumerate()
                .map(|(d, x)| x + 0.001 * ((d as f32 * 0.7 + i as f32).sin()))
                .collect(),
            category: i % 4,
            log_popularity: 0.0,
            age: 0.0,
        })
        .collect()
}

/// Items pointing mostly along one axis each: far outside the per-dimension
/// ranges of the trained embeddings.
fn drifted(n: usize) -> Vec<NewItem> {
    (0..n)
        .map(|i| {
            let mut embedding = vec![0.01; 64];
            embedding[i % 64] = 1.0;
            embedding[(i * 7 + 3) % 64] = -0.6;
            NewItem {
                embedding,
                category: (i % 4) as u32,
                log_popularity: 0.0,
                age: 0.0,
            }
        })
        .collect()
}

#[test]
fn drifted_inserts_retrain_the_codebook_at_merge() {
    for q in [Quantization::Sq8, Quantization::Pq { subspaces: 16 }] {
        let dir = std::env::temp_dir().join(format!("rankd-drift-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let snap = dir.join("catalog.snap");
        let e = Engine::load(&fixture(), config(q, Some(snap.clone()))).unwrap();
        let stats = &e.catalog().stats;

        e.insert_items(&copies(&e, 40)).unwrap();
        e.catalog().merge_now().unwrap();
        let d = e.items().index().base().quantization_drift().unwrap();
        assert_eq!(d.new_items, 40);
        assert!(
            d.ratio() < 2.0,
            "{q:?}: in-distribution inserts drift {d:?}"
        );
        assert_eq!(stats.retrains.load(Ordering::Relaxed), 0);

        e.insert_items(&drifted(60)).unwrap();
        e.catalog().merge_now().unwrap();
        assert_eq!(stats.retrains.load(Ordering::Relaxed), 1, "{q:?}");
        let d = e.items().index().base().quantization_drift().unwrap();
        assert_eq!(d.new_items, 0, "retrained on every item");
        assert!(stats.drift_ratio_milli.load(Ordering::Relaxed) <= 1_000);
        assert_eq!(e.items().index().base().quantization(), q);
        e.items().index().base().check_invariants().unwrap();

        // The codebook's age is part of the snapshot.
        e.insert_items(&drifted(5)).unwrap();
        e.catalog().merge_now().unwrap();
        e.save_snapshot(false).unwrap();
        let back = Engine::load(&fixture(), config(q, Some(snap))).unwrap();
        assert_eq!(
            back.items().index().base().quantization_drift(),
            e.items().index().base().quantization_drift()
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn retraining_can_be_disabled() {
    let mut c = config(Quantization::Sq8, None);
    c.merge.retrain_ratio = 0.0;
    let e = Engine::load(&fixture(), c).unwrap();
    e.insert_items(&drifted(60)).unwrap();
    e.catalog().merge_now().unwrap();
    assert_eq!(e.catalog().stats.retrains.load(Ordering::Relaxed), 0);
    let d = e.items().index().base().quantization_drift().unwrap();
    assert_eq!(d.new_items, 60);
    assert!(d.ratio() > 2.0, "{d:?}");
}
