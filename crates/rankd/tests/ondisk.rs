//! Serving with the f32 vectors in a file (`VectorStorage::OnDisk`): the
//! same answers as with them in memory, through inserts, deletes, merges,
//! codebook retraining, snapshots and restarts.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use rankd::catalog::MergeConfig;
use rankd::{Engine, EngineConfig, EngineError, NewItem, Request, Scratch, VectorStorage};
use rankd_hnsw::Quantization;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny")
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rankd-ondisk-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn config(
    quantization: Quantization,
    vectors: VectorStorage,
    snapshot: Option<PathBuf>,
) -> EngineConfig {
    let mut c = EngineConfig {
        snapshot,
        vectors,
        merge: MergeConfig {
            threshold: usize::MAX,
            retrain_min_items: 20,
            threads: 1,
            ..MergeConfig::default()
        },
        ..EngineConfig::default()
    };
    c.hnsw.quantization = quantization;
    c.hnsw.threads = 1;
    c
}

fn on_disk(dir: &Path) -> VectorStorage {
    VectorStorage::OnDisk {
        dir: dir.to_owned(),
    }
}

/// Every user's list (items and scores) at two diversity settings.
fn answers(e: &Engine) -> Vec<rankd::Response> {
    let mut s = Scratch::default();
    let mut out = Vec::new();
    for user in 0..e.n_users() as u32 {
        for diversity in [0.0, 0.5] {
            let mut req = Request::for_user(user);
            req.diversity = diversity;
            req.k = 8;
            req.candidates = 40;
            let mut r = e.recommend(&req, &mut s).unwrap();
            r.timings = Default::default();
            out.push(r);
        }
    }
    out
}

fn items(n: usize, seed: u32, drifted: bool) -> Vec<NewItem> {
    (0..n as u32)
        .map(|i| {
            let mut embedding: Vec<f32> = (0..64)
                .map(|d| ((d as f32 * 0.37 + (i + seed) as f32 * 1.3).sin()) * 0.1)
                .collect();
            if drifted {
                embedding[(i as usize * 5) % 64] = 1.0;
            }
            NewItem {
                embedding,
                category: i % 4,
                log_popularity: 0.1,
                age: 0.2,
            }
        })
        .collect()
}

/// Both engines get the same changes; their answers must stay identical
/// and the on-disk one must never hold the graph's vectors in memory.
fn same_changes(memory: &Engine, disk: &Engine) {
    assert_eq!(answers(memory), answers(disk));
    for e in [memory, disk] {
        e.insert_items(&items(30, 1, false)).unwrap();
        for id in [3, 17, 301] {
            e.delete_item(id).unwrap();
        }
    }
    assert_eq!(answers(memory), answers(disk), "with an unmerged delta");
    for e in [memory, disk] {
        e.catalog().merge_now().unwrap();
    }
    assert!(disk.items().index().base().is_offloaded());
    assert_eq!(disk.items().index().base().stats().vector_bytes, 0);
    assert_eq!(answers(memory), answers(disk), "after a merge");
}

#[test]
fn on_disk_vectors_answer_like_resident_ones() {
    for q in [Quantization::Sq8, Quantization::Pq { subspaces: 16 }] {
        let dir = temp_dir("same");
        let memory = Engine::load(&fixture(), config(q, VectorStorage::Memory, None)).unwrap();
        let disk = Engine::load(&fixture(), config(q, on_disk(&dir), None)).unwrap();
        same_changes(&memory, &disk);
        let file = disk.items().index().base().vector_file().unwrap().clone();
        assert!(file.reads.load(Ordering::Relaxed) > 0);
        assert_eq!(file.read_errors.load(Ordering::Relaxed), 0);
        // The vector files are unlinked as soon as they are open.
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn drift_retrains_with_vectors_on_disk() {
    let dir = temp_dir("drift");
    let e = Engine::load(&fixture(), config(Quantization::Sq8, on_disk(&dir), None)).unwrap();
    e.insert_items(&items(60, 2, true)).unwrap();
    e.catalog().merge_now().unwrap();
    assert_eq!(e.catalog().stats.retrains.load(Ordering::Relaxed), 1);
    let base = e.items().index().base().clone();
    assert!(base.is_offloaded());
    assert_eq!(base.quantization_drift().unwrap().new_items, 0);
    base.check_invariants().unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A snapshot written with the vectors on disk is byte for byte the one
/// written with them in memory, and either storage can start from it.
#[test]
fn snapshots_stream_the_vectors_from_the_file() {
    let dir = temp_dir("snap");
    let (snap_m, snap_d) = (dir.join("memory.snap"), dir.join("disk.snap"));
    let vdir = dir.join("vectors");
    std::fs::create_dir_all(&vdir).unwrap();
    let q = Quantization::Sq8;
    let memory = Engine::load(
        &fixture(),
        config(q, VectorStorage::Memory, Some(snap_m.clone())),
    )
    .unwrap();
    let disk = Engine::load(&fixture(), config(q, on_disk(&vdir), Some(snap_d.clone()))).unwrap();
    same_changes(&memory, &disk);
    for e in [&memory, &disk] {
        e.insert_items(&items(5, 9, false)).unwrap();
        e.save_snapshot(false).unwrap();
    }
    assert!(std::fs::read(&snap_m).unwrap() == std::fs::read(&snap_d).unwrap());
    let want = answers(&memory);
    drop((memory, disk));
    let back_disk = Engine::load(&fixture(), config(q, on_disk(&vdir), Some(snap_m))).unwrap();
    assert!(back_disk.items().index().base().is_offloaded());
    assert_eq!(answers(&back_disk), want);
    let back_memory =
        Engine::load(&fixture(), config(q, VectorStorage::Memory, Some(snap_d))).unwrap();
    assert_eq!(answers(&back_memory), want);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn on_disk_needs_codes_and_a_directory() {
    let dir = temp_dir("refuse");
    let err =
        Engine::load(&fixture(), config(Quantization::None, on_disk(&dir), None)).unwrap_err();
    assert!(matches!(err, EngineError::Config(_)), "{err}");
    let missing = dir.join("missing");
    let err = Engine::load(
        &fixture(),
        config(Quantization::Sq8, on_disk(&missing), None),
    )
    .unwrap_err();
    assert!(matches!(err, EngineError::Config(_)), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}
