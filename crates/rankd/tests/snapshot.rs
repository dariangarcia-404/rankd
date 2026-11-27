//! Catalog snapshots: round trips, atomic replacement, and rejection of
//! truncated, corrupted or mismatched files.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use proptest::prelude::*;
use rankd::catalog::MergeConfig;
use rankd::snapshot::{self, SnapshotError};
use rankd::{Engine, EngineConfig, EngineError, NewItem, Request, Scratch};
use rankd_hnsw::Quantization;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny")
}

/// A fresh, empty directory under the system temp dir.
fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rankd-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn config(snapshot: Option<PathBuf>) -> EngineConfig {
    EngineConfig {
        snapshot,
        // Merge in the test thread only (merge_now), so the catalog has a
        // known split between graph and delta.
        merge: MergeConfig {
            threshold: usize::MAX,
            max_delta: 10_000,
            threads: 1,
            ..MergeConfig::default()
        },
        ..EngineConfig::default()
    }
}

fn items(n: usize, dim: usize, seed: u64) -> Vec<NewItem> {
    let mut s = seed | 1;
    (0..n)
        .map(|i| {
            let embedding = (0..dim)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    (s % 1000) as f32 / 500.0 - 1.0
                })
                .collect();
            NewItem {
                embedding,
                category: (i % 4) as u32,
                log_popularity: i as f32 * 0.1,
                age: 0.5,
            }
        })
        .collect()
}

/// An engine with 40 inserted items merged into the graph and 15 more in
/// the delta.
fn grown_engine(snapshot: Option<PathBuf>) -> Engine {
    let e = Engine::load(&fixture(), config(snapshot)).unwrap();
    let dim = e.user_embedding(0).unwrap().len();
    e.insert_items(&items(40, dim, 1)).unwrap();
    assert_eq!(e.catalog().merge_now().unwrap().inserted, 40);
    e.insert_items(&items(15, dim, 2)).unwrap();
    assert_eq!(e.items().index().delta_len(), 15);
    e
}

fn assert_same_catalog(a: &Engine, b: &Engine) {
    let (ca, cb) = (a.items(), b.items());
    assert_eq!(ca.len(), cb.len());
    assert_eq!(ca.trained(), cb.trained());
    assert_eq!(ca.index().base_len(), cb.index().base_len());
    assert_eq!(ca.index().delta_len(), cb.index().delta_len());
    assert_eq!(ca.next_id(), cb.next_id());
    assert_eq!(ca.index().pending_deletes(), cb.index().pending_deletes());
    for id in 0..ca.next_id() {
        assert_eq!(ca.contains(id), cb.contains(id));
        assert_eq!(ca.index().get_vector(id), cb.index().get_vector(id));
        assert_eq!(ca.features(a.features(), id), cb.features(b.features(), id));
    }
    let mut s = Scratch::default();
    for user in [0, 3, 11, 42] {
        let mut req = Request::for_user(user);
        req.candidates = 300;
        let ra = a.recommend(&req, &mut s).unwrap();
        let rb = b.recommend(&req, &mut s).unwrap();
        assert_eq!(ra.items, rb.items);
    }
}

#[test]
fn snapshot_round_trips_graph_delta_and_features() {
    let dir = temp_dir("snap-roundtrip");
    let path = dir.join("catalog.snap");
    let e = grown_engine(Some(path.clone()));
    let saved = e.save_snapshot(false).unwrap().unwrap();
    assert_eq!(saved.items, 355);
    assert_eq!(saved.unmerged, 15);
    assert_eq!(std::fs::metadata(&path).unwrap().len(), saved.bytes);
    // Unchanged since the save: nothing written.
    assert!(e.save_snapshot(true).unwrap().is_none());

    let back = Engine::load(&fixture(), config(Some(path.clone()))).unwrap();
    assert!(back.index_build_time().is_none(), "loaded, not built");
    assert_same_catalog(&e, &back);

    // The loaded engine keeps working: inserts continue the ids, merges run.
    let dim = back.user_embedding(0).unwrap().len();
    let ids = back.insert_items(&items(3, dim, 3)).unwrap();
    assert_eq!(ids, 355..358);
    assert_eq!(back.catalog().merge_now().unwrap().inserted, 18);
    back.items().index().base().check_invariants().unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Deleted ids survive a restart: pending ones (still in the graph or the
/// delta) and ones a merge already removed.
#[test]
fn snapshot_keeps_deletes() {
    let dir = temp_dir("snap-deletes");
    let path = dir.join("catalog.snap");
    let e = grown_engine(Some(path.clone()));
    for id in [3, 120, 310, 330] {
        e.delete_item(id).unwrap(); // graph items (trained and merged)
    }
    e.catalog().merge_now().unwrap();
    for id in [5, 301, 345, 352] {
        e.delete_item(id).unwrap(); // graph and delta, pending
    }
    assert_eq!(e.items().index().pending_deletes(), 4);
    e.save_snapshot(false).unwrap();
    let back = Engine::load(&fixture(), config(Some(path))).unwrap();
    assert_same_catalog(&e, &back);
    assert_eq!(back.n_items(), 355 - 8);
    for id in [3, 5, 120, 352] {
        assert!(back.delete_item(id).is_err(), "{id} deleted twice");
    }
    let report = back.catalog().merge_now().unwrap();
    assert_eq!(report.removed, 4);
    back.items().index().base().check_invariants().unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn snapshot_loads_under_another_quantization() {
    let dir = temp_dir("snap-quant");
    let path = dir.join("catalog.snap");
    let e = grown_engine(Some(path.clone()));
    e.save_snapshot(false).unwrap();
    let mut c = config(Some(path));
    c.hnsw.quantization = Quantization::Sq8;
    let back = Engine::load(&fixture(), c).unwrap();
    assert_eq!(
        back.items().index().base().quantization(),
        Quantization::Sq8
    );
    assert_eq!(back.n_items(), e.n_items());
    // A full-width beam re-scored in f32 returns the same as the f32 walk.
    let mut req = Request::for_user(5);
    req.ef_search = Some(400);
    let mut s = Scratch::default();
    assert_eq!(
        e.recommend(&req, &mut s).unwrap().items,
        back.recommend(&req, &mut s).unwrap().items
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn snapshot_from_other_artifacts_is_refused() {
    let e = grown_engine(None);
    let mut buf = Vec::new();
    snapshot::write_to(&e.items(), e.manifest_crc(), &mut buf).unwrap();
    assert!(matches!(
        snapshot::decode(&buf, e.manifest_crc() ^ 1, 4),
        Err(SnapshotError::ArtifactsMismatch { .. })
    ));
    // Categories beyond the artifacts' range are refused too.
    assert!(matches!(
        snapshot::decode(&buf, e.manifest_crc(), 2),
        Err(SnapshotError::Corrupt(_))
    ));
    assert!(snapshot::decode(&buf, e.manifest_crc(), 4).is_ok());
}

#[test]
fn engine_without_snapshot_path_reports_it() {
    let e = Engine::load(&fixture(), config(None)).unwrap();
    assert!(matches!(
        e.save_snapshot(false),
        Err(EngineError::NoSnapshotPath)
    ));
}

/// A corrupt snapshot stops start-up with an error naming the file, rather
/// than silently starting from the artifacts and losing the inserted items.
#[test]
fn corrupt_snapshot_fails_engine_load() {
    let dir = temp_dir("snap-corrupt-load");
    let path = dir.join("catalog.snap");
    let e = grown_engine(Some(path.clone()));
    e.save_snapshot(false).unwrap();
    let mut bytes = std::fs::read(&path).unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0x40;
    std::fs::write(&path, &bytes).unwrap();
    match Engine::load(&fixture(), config(Some(path.clone()))) {
        Err(EngineError::Snapshot {
            source: SnapshotError::Checksum { .. },
            ..
        }) => {}
        other => panic!("{:?}", other.map(|_| ())),
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

fn old_and_new(dir: &Path) -> (PathBuf, Vec<u8>, Vec<u8>) {
    let path = dir.join("catalog.snap");
    let e = grown_engine(Some(path.clone()));
    e.save_snapshot(false).unwrap();
    let old = std::fs::read(&path).unwrap();
    let dim = e.user_embedding(0).unwrap().len();
    e.insert_items(&items(5, dim, 9)).unwrap();
    let mut new = Vec::new();
    snapshot::write_to(&e.items(), e.manifest_crc(), &mut new).unwrap();
    assert_ne!(old, new);
    (path, old, new)
}

/// A save that dies part-way through writing (here: the writer fails after
/// half the bytes) leaves the previous snapshot in place and no temporary
/// file behind.
#[test]
fn failed_write_leaves_previous_snapshot_intact() {
    let dir = temp_dir("snap-failed-write");
    let (path, old, new) = old_and_new(&dir);
    let err = snapshot::write_atomically(&path, |w| {
        w.write_all(&new[..new.len() / 2])?;
        Err(std::io::Error::other("simulated crash"))
    })
    .unwrap_err();
    assert_eq!(err.to_string(), "simulated crash");
    assert_eq!(std::fs::read(&path).unwrap(), old);
    let files: Vec<_> = std::fs::read_dir(&dir).unwrap().collect();
    assert_eq!(files.len(), 1, "temporary file left behind");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A process killed mid-save leaves a partial temporary file next to the
/// snapshot (no cleanup runs). The next start must load the previous
/// snapshot, and the next save must succeed.
#[test]
fn partial_temp_file_from_a_crash_is_ignored() {
    let dir = temp_dir("snap-crash");
    let (path, old, new) = old_and_new(&dir);
    std::fs::write(dir.join("catalog.snap.tmp.99999.0"), &new[..new.len() / 3]).unwrap();
    let back = Engine::load(&fixture(), config(Some(path.clone()))).unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), old);
    assert_eq!(back.n_items(), 355);
    let dim = back.user_embedding(0).unwrap().len();
    back.insert_items(&items(1, dim, 4)).unwrap();
    back.save_snapshot(true).unwrap().unwrap();
    let again = Engine::load(&fixture(), config(Some(path))).unwrap();
    assert_eq!(again.n_items(), 356);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The bytes of one snapshot and the manifest checksum, shared by the
/// property tests below.
fn sample() -> &'static (Vec<u8>, u32) {
    static SAMPLE: OnceLock<(Vec<u8>, u32)> = OnceLock::new();
    SAMPLE.get_or_init(|| {
        let mut c = config(None);
        c.hnsw.quantization = Quantization::Sq8;
        let e = Engine::load(&fixture(), c).unwrap();
        let dim = e.user_embedding(0).unwrap().len();
        e.insert_items(&items(20, dim, 5)).unwrap();
        e.catalog().merge_now().unwrap();
        e.insert_items(&items(7, dim, 6)).unwrap();
        let mut buf = Vec::new();
        snapshot::write_to(&e.items(), e.manifest_crc(), &mut buf).unwrap();
        (buf, e.manifest_crc())
    })
}

#[test]
fn every_truncation_is_rejected() {
    let (bytes, crc) = sample();
    assert!(snapshot::decode(bytes, *crc, 4).is_ok());
    for len in 0..bytes.len() {
        assert!(
            snapshot::decode(&bytes[..len], *crc, 4).is_err(),
            "truncated to {len} of {} bytes was accepted",
            bytes.len()
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 512, ..ProptestConfig::default() })]

    /// Any change of one to eight bytes anywhere in the file is detected,
    /// and never panics.
    #[test]
    fn corruption_is_rejected(
        flips in proptest::collection::vec((any::<prop::sample::Index>(), 1u8..=255), 1..8),
    ) {
        let (bytes, crc) = sample();
        let mut bad = bytes.clone();
        let len = bad.len();
        for (at, mask) in &flips {
            bad[at.index(len)] ^= mask;
        }
        prop_assume!(&bad != bytes);
        prop_assert!(snapshot::decode(&bad, *crc, 4).is_err());
    }

    /// Appending garbage is detected as well.
    #[test]
    fn trailing_garbage_is_rejected(extra in proptest::collection::vec(any::<u8>(), 1..64)) {
        let (bytes, crc) = sample();
        let mut bad = bytes.clone();
        bad.extend_from_slice(&extra);
        prop_assert!(snapshot::decode(&bad, *crc, 4).is_err());
    }
}
