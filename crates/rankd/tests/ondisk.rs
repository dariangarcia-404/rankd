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

/// A merge that keeps failing (here: the vector directory is not writable)
/// is retried with exponential backoff, not in a tight loop, and succeeds
/// once the directory is writable again. Before the backoff the failure
/// counter rose by about 2,000 a second.
#[cfg(unix)]
#[test]
fn failing_merges_back_off_and_recover() {
    use std::os::unix::fs::PermissionsExt;
    use std::time::{Duration, Instant};

    let dir = temp_dir("backoff");
    let mut c = config(Quantization::Sq8, on_disk(&dir), None);
    c.merge.threshold = 5;
    c.merge.max_delta = 1_000;
    let e = Engine::load(&fixture(), c).unwrap();
    let set_mode = |mode| std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(mode));
    set_mode(0o555).unwrap();
    if std::fs::File::create(dir.join("probe")).is_ok() {
        // Running as root: permissions do not stop writes.
        set_mode(0o755).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        eprintln!("skipped: the directory stays writable (root?)");
        return;
    }
    let stats = &e.catalog().stats;
    e.insert_items(&items(5, 3, false)).unwrap();
    std::thread::sleep(Duration::from_millis(2_500));
    let failures = stats.merge_failures.load(Ordering::Relaxed);
    // Attempts at about 0 s, 1 s and 3 s.
    assert!((1..=3).contains(&failures), "{failures} failed merges");
    assert_eq!(stats.merges.load(Ordering::Relaxed), 0);
    assert_eq!(
        stats.merge_failures_in_a_row.load(Ordering::Relaxed),
        failures
    );
    assert!(stats.merge_retry_ms.load(Ordering::Relaxed) >= 1_000);
    assert_eq!(e.items().index().delta_len(), 5);
    // Inserts and requests carry on meanwhile.
    e.insert_items(&items(2, 9, false)).unwrap();
    assert_eq!(answers(&e).len(), 2 * e.n_users());

    set_mode(0o755).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while stats.merges.load(Ordering::Relaxed) == 0 {
        assert!(Instant::now() < deadline, "the merge did not recover");
        std::thread::sleep(Duration::from_millis(20));
    }
    while e.catalog().merging() || e.items().index().delta_len() > 0 {
        assert!(Instant::now() < deadline, "the delta was not merged");
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(stats.merge_failures_in_a_row.load(Ordering::Relaxed), 0);
    assert_eq!(stats.merge_retry_ms.load(Ordering::Relaxed), 0);
    assert!(stats.merge_failures.load(Ordering::Relaxed) <= 4);
    assert!(e.items().index().base().is_offloaded());
    std::fs::remove_dir_all(&dir).unwrap();
}
