//! Write-ahead log: replay on top of snapshots, truncation after a
//! snapshot, torn final records at every offset of a real log file, and
//! refusal of corrupt or mismatched logs.

use std::path::{Path, PathBuf};

use rankd::catalog::MergeConfig;
use rankd::wal::{self, FsyncPolicy};
use rankd::{Engine, EngineConfig, EngineError, NewItem, Request, Scratch, WalConfig};

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny")
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rankd-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn config(dir: &Path, fsync: FsyncPolicy) -> EngineConfig {
    EngineConfig {
        snapshot: Some(dir.join("catalog.snap")),
        wal: Some(WalConfig {
            path: dir.join("catalog.wal"),
            fsync,
        }),
        merge: MergeConfig {
            threshold: usize::MAX,
            max_delta: 10_000,
            threads: 1,
            ..MergeConfig::default()
        },
        ..EngineConfig::default()
    }
}

fn items(n: usize, seed: u64) -> Vec<NewItem> {
    let mut s = seed | 1;
    (0..n)
        .map(|i| NewItem {
            embedding: (0..64)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    (s % 1000) as f32 / 500.0 - 1.0
                })
                .collect(),
            category: (i % 4) as u32,
            log_popularity: i as f32 * 0.1,
            age: 0.5,
        })
        .collect()
}

/// Same live items with the same vectors and features, and the same
/// exact (full-width) recommendations; the split between graph and delta
/// may differ.
fn assert_same_items(a: &Engine, b: &Engine) {
    let (ca, cb) = (a.items(), b.items());
    assert_eq!(ca.len(), cb.len());
    assert_eq!(ca.next_id(), cb.next_id());
    assert_eq!(ca.seq(), cb.seq());
    for id in 0..ca.next_id() {
        assert_eq!(ca.contains(id), cb.contains(id), "id {id}");
        if ca.contains(id) {
            assert_eq!(ca.index().get_vector(id), cb.index().get_vector(id));
        }
        assert_eq!(ca.features(a.features(), id), cb.features(b.features(), id));
    }
    let mut s = Scratch::default();
    for user in [0, 3, 11, 42] {
        let mut req = Request::for_user(user);
        req.candidates = 300;
        req.ef_search = Some(1000);
        assert_eq!(
            a.recommend(&req, &mut s).unwrap().items,
            b.recommend(&req, &mut s).unwrap().items
        );
    }
}

/// Inserts, a merge, more inserts and deletes; nothing snapshotted after
/// start-up.
fn make_changes(e: &Engine) {
    e.insert_items(&items(40, 1)).unwrap();
    e.catalog().merge_now().unwrap();
    e.insert_items(&items(15, 2)).unwrap();
    for id in [3, 120, 310, 345, 352] {
        e.delete_item(id).unwrap();
    }
    e.insert_items(&items(2, 3)).unwrap();
}

#[test]
fn replay_restores_changes_made_after_the_snapshot() {
    for fsync in [
        FsyncPolicy::Always,
        FsyncPolicy::Interval(std::time::Duration::from_millis(5)),
        FsyncPolicy::Never,
    ] {
        let dir = temp_dir("wal-replay");
        let c = config(&dir, fsync);
        let e = Engine::load(&fixture(), c.clone()).unwrap();
        e.save_snapshot(false).unwrap();
        make_changes(&e);
        assert_eq!(e.items().seq(), 8);
        assert_eq!(e.wal().unwrap().last_seq(), 8);
        // No snapshot: the process "dies" here.
        let back = Engine::load(&fixture(), c.clone()).unwrap();
        let r = back.wal_replay().unwrap();
        assert_eq!((r.records, r.applied, r.torn_bytes), (8, 8, 0));
        assert_same_items(&e, &back);
        // Later changes continue the sequence, and a second restart sees
        // both generations of changes.
        back.insert_items(&items(1, 4)).unwrap();
        back.delete_item(7).unwrap();
        drop(back);
        let again = Engine::load(&fixture(), c).unwrap();
        assert_eq!(again.wal_replay().unwrap().applied, 10);
        assert_eq!(again.items().seq(), 10);
        assert_eq!(again.n_items(), 300 + 58 - 6);
        drop(e);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn snapshot_truncates_the_log_and_replay_skips_what_it_covers() {
    let dir = temp_dir("wal-truncate");
    let c = config(&dir, FsyncPolicy::Always);
    let wal_path = dir.join("catalog.wal");
    let e = Engine::load(&fixture(), c.clone()).unwrap();
    e.save_snapshot(false).unwrap();
    make_changes(&e);
    let before = std::fs::read(&wal_path).unwrap();
    assert!(before.len() > wal::HEADER_LEN);
    e.save_snapshot(false).unwrap();
    assert_eq!(
        std::fs::metadata(&wal_path).unwrap().len(),
        wal::HEADER_LEN as u64
    );
    e.insert_items(&items(3, 5)).unwrap();
    e.delete_item(301).unwrap();
    let back = Engine::load(&fixture(), c.clone()).unwrap();
    assert_eq!(back.wal_replay().unwrap().applied, 2);
    assert_same_items(&e, &back);
    drop(back);

    // A crash between the snapshot's rename and the truncation leaves the
    // covered records in the log: they are skipped, not applied twice.
    let mut stale = before.clone();
    stale.extend_from_slice(&std::fs::read(&wal_path).unwrap()[wal::HEADER_LEN..]);
    std::fs::write(&wal_path, &stale).unwrap();
    let back = Engine::load(&fixture(), c).unwrap();
    let r = back.wal_replay().unwrap();
    assert_eq!((r.records, r.applied), (10, 2));
    assert_same_items(&e, &back);
    drop((e, back));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Records written while a snapshot is being taken (after the catalog
/// version it saves) are kept when the log is cut back.
#[test]
fn truncation_keeps_records_after_the_snapshot() {
    let dir = temp_dir("wal-keep");
    let c = config(&dir, FsyncPolicy::Never);
    let e = Engine::load(&fixture(), c.clone()).unwrap();
    make_changes(&e);
    let wal = std::sync::Arc::clone(e.wal().unwrap());
    // Cut through change 4 only, as a snapshot of that version would.
    wal.truncate_through(4).unwrap();
    let bytes = std::fs::read(wal.path()).unwrap();
    let parsed = wal::parse(&bytes, e.manifest_crc(), 64).unwrap();
    let seqs: Vec<u64> = parsed.records.iter().map(|r| r.0).collect();
    assert_eq!(seqs, (5..=8).collect::<Vec<_>>());
    // Appends continue in the new file.
    e.delete_item(9).unwrap();
    let parsed = wal::parse(&std::fs::read(wal.path()).unwrap(), e.manifest_crc(), 64).unwrap();
    assert_eq!(parsed.records.last().unwrap().0, 9);
    drop(e);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The live state after each change, as `(next_id, live ids)`.
type State = (u32, Vec<u32>);

fn state(e: &Engine) -> State {
    let c = e.items();
    (
        c.next_id(),
        (0..c.next_id()).filter(|&id| c.contains(id)).collect(),
    )
}

/// Cuts a real log at every byte offset: start-up applies exactly the
/// records that are complete before the cut, drops the torn rest, and the
/// log accepts appends afterwards.
#[test]
fn every_truncation_offset_of_a_log_file() {
    let dir = temp_dir("wal-cuts");
    let c = config(&dir, FsyncPolicy::Never);
    let wal_path = dir.join("catalog.wal");
    let snap_path = dir.join("catalog.snap");
    let e = Engine::load(&fixture(), c.clone()).unwrap();
    e.save_snapshot(false).unwrap();
    let mut states = vec![state(&e)];
    let mut ends = vec![std::fs::metadata(&wal_path).unwrap().len() as usize];
    let mut step = |f: &dyn Fn(&Engine)| {
        f(&e);
        states.push(state(&e));
        ends.push(std::fs::metadata(&wal_path).unwrap().len() as usize);
    };
    step(&|e| {
        e.insert_items(&items(2, 1)).unwrap();
    });
    step(&|e| e.delete_item(5).unwrap());
    step(&|e| {
        e.insert_items(&items(1, 2)).unwrap();
    });
    step(&|e| e.delete_item(300).unwrap());
    step(&|e| e.delete_item(302).unwrap());
    step(&|e| {
        e.insert_items(&items(1, 3)).unwrap();
    });
    let full = std::fs::read(&wal_path).unwrap();
    let snapshot = std::fs::read(&snap_path).unwrap();
    assert_eq!(*ends.last().unwrap(), full.len());
    drop(e);

    for cut in 0..=full.len() {
        std::fs::write(&snap_path, &snapshot).unwrap();
        std::fs::write(&wal_path, &full[..cut]).unwrap();
        let back =
            Engine::load(&fixture(), c.clone()).unwrap_or_else(|err| panic!("cut at {cut}: {err}"));
        let complete = ends.iter().filter(|&&end| end <= cut).count().max(1) - 1;
        assert_eq!(state(&back), states[complete], "cut at {cut}");
        let r = back.wal_replay().unwrap();
        assert_eq!(r.applied, complete, "cut at {cut}");
        // The torn tail is gone from the file.
        let expect_len = ends[complete].max(wal::HEADER_LEN);
        assert_eq!(
            std::fs::metadata(&wal_path).unwrap().len() as usize,
            expect_len,
            "cut at {cut}"
        );
        if cut % 97 == 0 || cut == full.len() {
            // A change after recovery is logged after the good records and
            // survives the next restart.
            let next = back.items().next_id();
            assert_eq!(back.insert_items(&items(1, 9)).unwrap(), next..next + 1);
            drop(back);
            let again = Engine::load(&fixture(), c.clone()).unwrap();
            assert_eq!(again.wal_replay().unwrap().applied, complete + 1);
            assert!(again.items().contains(next));
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn corrupt_or_mismatched_logs_stop_start_up() {
    let dir = temp_dir("wal-corrupt");
    let c = config(&dir, FsyncPolicy::Never);
    let wal_path = dir.join("catalog.wal");
    let snap_path = dir.join("catalog.snap");
    let e = Engine::load(&fixture(), c.clone()).unwrap();
    e.save_snapshot(false).unwrap();
    make_changes(&e);
    drop(e);
    let full = std::fs::read(&wal_path).unwrap();
    let snapshot = std::fs::read(&snap_path).unwrap();
    let is_wal_error = |r: Result<Engine, EngineError>| matches!(r, Err(EngineError::Wal { .. }));

    // A flipped byte inside an early record (its payload checksum fails
    // with more records after it).
    let mut b = full.clone();
    b[wal::HEADER_LEN + wal::RECORD_HEADER_LEN + 40] ^= 1;
    std::fs::write(&wal_path, &b).unwrap();
    assert!(is_wal_error(Engine::load(&fixture(), c.clone())));
    // The refusal leaves the file alone for inspection.
    assert_eq!(std::fs::read(&wal_path).unwrap(), b);

    // Written with other artifacts.
    let mut b = full.clone();
    b[12] ^= 1;
    std::fs::write(&wal_path, &b).unwrap();
    assert!(is_wal_error(Engine::load(&fixture(), c.clone())));

    // Not a log.
    std::fs::write(&wal_path, b"definitely not a write-ahead log").unwrap();
    assert!(is_wal_error(Engine::load(&fixture(), c.clone())));

    // A log that starts after the snapshot ends: changes are missing (here
    // the snapshot was replaced by an older one).
    std::fs::write(&wal_path, &full).unwrap();
    let e = Engine::load(&fixture(), c.clone()).unwrap();
    e.save_snapshot(false).unwrap();
    e.delete_item(11).unwrap();
    drop(e);
    std::fs::write(&snap_path, &snapshot).unwrap();
    let err = Engine::load(&fixture(), c).unwrap_err();
    assert!(err.to_string().contains("missing"), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Replay is not subject to backpressure; it merges whenever the delta
/// reaches the limit instead.
#[test]
fn replay_merges_to_bound_the_delta() {
    let dir = temp_dir("wal-merge");
    let mut c = config(&dir, FsyncPolicy::Never);
    c.merge.max_delta = 20;
    let e = Engine::load(&fixture(), c.clone()).unwrap();
    for seed in 0..4 {
        e.insert_items(&items(15, seed)).unwrap();
        e.catalog().merge_now().unwrap();
    }
    drop(e);
    let back = Engine::load(&fixture(), c).unwrap();
    let r = back.wal_replay().unwrap();
    assert_eq!(r.applied, 4);
    assert!(r.merges >= 2, "{r:?}");
    assert!(back.items().index().delta_len() < 20);
    assert_eq!(back.n_items(), 360);
    back.items().index().base().check_invariants().unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A log whose records the snapshot entirely covers (and goes beyond) is
/// cut at start-up, so the next change does not leave a gap in its
/// numbering.
#[test]
fn a_log_the_snapshot_covers_is_cut_at_start_up() {
    let dir = temp_dir("wal-covered");
    let c = config(&dir, FsyncPolicy::Never);
    let wal_path = dir.join("catalog.wal");
    let e = Engine::load(&fixture(), c.clone()).unwrap();
    make_changes(&e);
    let old = std::fs::read(&wal_path).unwrap();
    e.delete_item(9).unwrap();
    e.save_snapshot(false).unwrap();
    drop(e);
    // As if the cut after the snapshot never happened and the last record
    // were lost: the log ends at 8, the snapshot holds 9.
    std::fs::write(&wal_path, &old).unwrap();
    let back = Engine::load(&fixture(), c.clone()).unwrap();
    assert_eq!(back.wal_replay().unwrap().applied, 0);
    assert_eq!(
        std::fs::metadata(&wal_path).unwrap().len(),
        wal::HEADER_LEN as u64
    );
    back.delete_item(10).unwrap();
    drop(back);
    let again = Engine::load(&fixture(), c).unwrap();
    assert_eq!(again.wal_replay().unwrap().applied, 1);
    assert_eq!(again.items().seq(), 10);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A damaged length field in a real log is reported, whichever record it
/// is in, and the file is left alone; version 1 could only drop it and
/// everything after it as a torn append.
#[test]
fn a_damaged_record_header_stops_start_up() {
    let dir = temp_dir("wal-header");
    let c = config(&dir, FsyncPolicy::Never);
    let wal_path = dir.join("catalog.wal");
    let snap_path = dir.join("catalog.snap");
    let e = Engine::load(&fixture(), c.clone()).unwrap();
    e.save_snapshot(false).unwrap();
    make_changes(&e);
    drop(e);
    let full = std::fs::read(&wal_path).unwrap();
    let snapshot = std::fs::read(&snap_path).unwrap();
    let mut starts = vec![wal::HEADER_LEN];
    while *starts.last().unwrap() < full.len() {
        let at = *starts.last().unwrap();
        let len = u32::from_le_bytes(full[at..at + 4].try_into().unwrap()) as usize;
        starts.push(at + wal::RECORD_HEADER_LEN + len);
    }
    starts.pop();
    for &at in &starts {
        let mut b = full.clone();
        // Past the end of the file.
        b[at..at + 4].copy_from_slice(&(full.len() as u32).to_le_bytes());
        std::fs::write(&snap_path, &snapshot).unwrap();
        std::fs::write(&wal_path, &b).unwrap();
        let err = Engine::load(&fixture(), c.clone()).unwrap_err();
        assert!(
            matches!(&err, EngineError::Wal { message, .. } if message.contains("header checksum")),
            "record at {at}: {err}"
        );
        assert_eq!(std::fs::read(&wal_path).unwrap(), b);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A version 1 log from an older build is replayed and rewritten in the
/// current format.
#[test]
fn a_version_1_log_is_replayed_and_migrated() {
    let dir = temp_dir("wal-v1");
    let c = config(&dir, FsyncPolicy::Never);
    let wal_path = dir.join("catalog.wal");
    let e = Engine::load(&fixture(), c.clone()).unwrap();
    e.save_snapshot(false).unwrap();
    make_changes(&e);
    let reference = state(&e);
    let crc = e.manifest_crc();
    drop(e);
    let full = std::fs::read(&wal_path).unwrap();
    let mut v1 = wal::encode_header_version(wal::VERSION_1, crc).to_vec();
    let mut at = wal::HEADER_LEN;
    while at < full.len() {
        let len = u32::from_le_bytes(full[at..at + 4].try_into().unwrap()) as usize;
        let end = at + wal::RECORD_HEADER_LEN + len;
        v1.extend(wal::reframe_v1(&full[at..end]));
        at = end;
    }
    std::fs::write(&wal_path, &v1).unwrap();
    let back = Engine::load(&fixture(), c.clone()).unwrap();
    let r = back.wal_replay().unwrap();
    assert_eq!(r.migrated_from, Some(wal::VERSION_1));
    assert_eq!(state(&back), reference);
    assert_eq!(std::fs::read(&wal_path).unwrap(), full);
    back.delete_item(9).unwrap();
    drop(back);
    let again = Engine::load(&fixture(), c).unwrap();
    assert_eq!(again.wal_replay().unwrap().migrated_from, None);
    assert!(!again.items().contains(9));
    std::fs::remove_dir_all(&dir).unwrap();
}
