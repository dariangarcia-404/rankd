//! Write-ahead log of catalog changes made since the last snapshot.
//!
//! Every insert batch and every delete is appended to the log, under the
//! catalog's writer lock and before the change is published, with a
//! sequence number one above the previous change's. A snapshot records the
//! sequence number of the last change it contains; on start-up the log is
//! replayed on top of the snapshot from the next number on, and after each
//! successful snapshot the records it covers are cut from the log.
//!
//! # Format (little-endian)
//!
//! ```text
//! header:  "RKDWAL\0\0"  u32 version  u32 manifest CRC-32
//! record:  u32 payload length  u64 sequence number
//!          u32 CRC-32 of (length, sequence number, payload)  payload
//! payload: u8 1 (insert)  u32 first id  u32 items  u32 dim
//!              items * dim f32 (normalised embeddings)
//!              items u32 categories  items f32 log-popularity  items f32 age
//!          u8 2 (delete)  u32 id
//! ```
//!
//! # Torn writes
//!
//! A crash can leave the last record incomplete. While reading, a record
//! whose header or payload runs past the end of the file, or whose checksum
//! fails while nothing but zero bytes follows it, is a torn write: it is
//! dropped (never applied) and cut off the file before anything is
//! appended. A checksum failure with data after it, a gap in the sequence
//! numbers or a record that does not decode is corruption, and start-up
//! stops rather than silently losing the changes after it.
//!
//! # Durability ([`FsyncPolicy`])
//!
//! A record is written with one `write` call before the change becomes
//! visible, so it survives the process being killed whatever the policy.
//! What the policy decides is when the record reaches stable storage, which
//! is what a power loss or kernel crash needs: `Always` flushes before the
//! request is acknowledged (concurrent writers share one flush, "group
//! commit"); `Interval` flushes from a background thread every few
//! milliseconds, so up to one interval of acknowledged changes can be lost;
//! `Never` leaves it to the operating system. On macOS a flush is
//! `fcntl(F_FULLFSYNC)` (what `File::sync_data` does there), which also
//! empties the drive's write cache.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::{Duration, Instant};

use crate::snapshot::{Crc32, sync_dir};

const MAGIC: &[u8; 8] = b"RKDWAL\0\0";
pub const VERSION: u32 = 1;
/// File header: magic, version, manifest CRC.
pub const HEADER_LEN: usize = 16;
/// Record header: length, sequence number, CRC.
pub const RECORD_HEADER_LEN: usize = 16;
/// Largest payload a reader accepts (an insert of 1,000 items of 4,096
/// dimensions is about 16 MB).
const MAX_PAYLOAD: usize = 64 << 20;

const KIND_INSERT: u8 = 1;
const KIND_DELETE: u8 = 2;

/// When appended records are flushed to stable storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FsyncPolicy {
    /// Before every write is acknowledged (writers waiting at the same time
    /// share a flush).
    Always,
    /// From a background thread at this interval.
    Interval(Duration),
    /// Never explicitly; the operating system writes the page cache back.
    Never,
}

#[derive(Debug, thiserror::Error)]
pub enum WalError {
    #[error("i/o: {0}")]
    Io(#[from] io::Error),
    #[error("not a rankd write-ahead log (bad magic)")]
    BadMagic,
    #[error("unsupported write-ahead log version {0}")]
    UnsupportedVersion(u32),
    #[error(
        "write-ahead log was written with different artifacts (manifest checksum {log:#010x}, artifacts {artifacts:#010x})"
    )]
    ArtifactsMismatch { log: u32, artifacts: u32 },
    #[error("corrupt at byte {offset}: {message}")]
    Corrupt { offset: usize, message: String },
    #[error("the write-ahead log failed earlier ({0}); writes are refused until restart")]
    Failed(String),
}

/// A change recorded in the log.
#[derive(Debug, Clone, PartialEq)]
pub enum WalOp {
    /// Items with ids `first_id..first_id + category.len()`.
    Insert {
        first_id: u32,
        /// Row-major, normalised.
        rows: Vec<f32>,
        category: Vec<u32>,
        log_popularity: Vec<f32>,
        age: Vec<f32>,
    },
    Delete {
        id: u32,
    },
}

/// A log read back from disk.
#[derive(Debug, Clone, PartialEq)]
pub struct Parsed {
    /// Records in order, with their sequence numbers (consecutive).
    pub records: Vec<(u64, WalOp)>,
    /// Bytes up to the end of the last good record.
    pub valid_len: usize,
    /// Bytes after it: a torn final record (or zero fill) that was dropped.
    pub torn_bytes: usize,
}

fn crc_of(len: u32, seq: u64, payload: &[u8]) -> u32 {
    let mut c = Crc32::new();
    c.update(&len.to_le_bytes());
    c.update(&seq.to_le_bytes());
    c.update(payload);
    c.finish()
}

fn frame(seq: u64, payload: &[u8]) -> Vec<u8> {
    let len = u32::try_from(payload.len()).expect("payload below 4 GB");
    let mut out = Vec::with_capacity(RECORD_HEADER_LEN + payload.len());
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&seq.to_le_bytes());
    out.extend_from_slice(&crc_of(len, seq, payload).to_le_bytes());
    out.extend_from_slice(payload);
    out
}

/// The framed record for an insert of `rows` (row-major, `dim` columns)
/// with the given features, ids from `first_id`.
#[must_use]
pub fn encode_insert(
    seq: u64,
    first_id: u32,
    dim: usize,
    rows: &[f32],
    category: &[u32],
    log_popularity: &[f32],
    age: &[f32],
) -> Vec<u8> {
    let n = category.len();
    debug_assert!(rows.len() == n * dim && log_popularity.len() == n && age.len() == n);
    let mut p = Vec::with_capacity(13 + 4 * (rows.len() + 3 * n));
    p.push(KIND_INSERT);
    p.extend_from_slice(&first_id.to_le_bytes());
    p.extend_from_slice(&(n as u32).to_le_bytes());
    p.extend_from_slice(&(dim as u32).to_le_bytes());
    for x in rows {
        p.extend_from_slice(&x.to_le_bytes());
    }
    for x in category {
        p.extend_from_slice(&x.to_le_bytes());
    }
    for x in log_popularity.iter().chain(age) {
        p.extend_from_slice(&x.to_le_bytes());
    }
    frame(seq, &p)
}

/// The framed record for a delete.
#[must_use]
pub fn encode_delete(seq: u64, id: u32) -> Vec<u8> {
    let mut p = Vec::with_capacity(5);
    p.push(KIND_DELETE);
    p.extend_from_slice(&id.to_le_bytes());
    frame(seq, &p)
}

#[must_use]
pub fn encode_header(manifest_crc: u32) -> [u8; HEADER_LEN] {
    let mut h = [0u8; HEADER_LEN];
    h[..8].copy_from_slice(MAGIC);
    h[8..12].copy_from_slice(&VERSION.to_le_bytes());
    h[12..].copy_from_slice(&manifest_crc.to_le_bytes());
    h
}

fn decode_payload(p: &[u8], dim: usize) -> Result<WalOp, String> {
    let (&kind, mut r) = p.split_first().ok_or("empty payload")?;
    let mut u32_at = || -> Result<u32, String> {
        let (head, rest) = r.split_first_chunk::<4>().ok_or("payload too short")?;
        r = rest;
        Ok(u32::from_le_bytes(*head))
    };
    match kind {
        KIND_DELETE => {
            let id = u32_at()?;
            if !r.is_empty() {
                return Err("trailing bytes after a delete".into());
            }
            Ok(WalOp::Delete { id })
        }
        KIND_INSERT => {
            let first_id = u32_at()?;
            let n = u32_at()? as usize;
            let d = u32_at()? as usize;
            if d != dim {
                return Err(format!("insert of dimension {d}, the index has {dim}"));
            }
            let words = n
                .checked_mul(dim + 3)
                .filter(|&w| w.checked_mul(4) == Some(r.len()))
                .ok_or("insert payload length does not match its item count")?;
            let all: Vec<[u8; 4]> = r.as_chunks::<4>().0.to_vec();
            debug_assert_eq!(all.len(), words);
            let f = |s: &[[u8; 4]]| s.iter().map(|b| f32::from_le_bytes(*b)).collect::<Vec<_>>();
            let rows_end = n * dim;
            let rows = f(&all[..rows_end]);
            let category = all[rows_end..rows_end + n]
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect();
            let log_popularity = f(&all[rows_end + n..rows_end + 2 * n]);
            let age = f(&all[rows_end + 2 * n..]);
            if n == 0 {
                return Err("insert of no items".into());
            }
            Ok(WalOp::Insert {
                first_id,
                rows,
                category,
                log_popularity,
                age,
            })
        }
        k => Err(format!("unknown record kind {k}")),
    }
}

/// Parses a whole log file. See the module docs for what counts as a torn
/// write and what as corruption.
pub fn parse(bytes: &[u8], manifest_crc: u32, dim: usize) -> Result<Parsed, WalError> {
    if bytes.len() < HEADER_LEN {
        // Creation itself was torn (the header is written and flushed
        // before any record), so the log holds nothing.
        if MAGIC.starts_with(&bytes[..bytes.len().min(8)]) || bytes.iter().all(|&b| b == 0) {
            return Ok(Parsed {
                records: Vec::new(),
                valid_len: 0,
                torn_bytes: bytes.len(),
            });
        }
        return Err(WalError::BadMagic);
    }
    if &bytes[..8] != MAGIC {
        return Err(WalError::BadMagic);
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().expect("4 bytes"));
    if version != VERSION {
        return Err(WalError::UnsupportedVersion(version));
    }
    let log = u32::from_le_bytes(bytes[12..16].try_into().expect("4 bytes"));
    if log != manifest_crc {
        return Err(WalError::ArtifactsMismatch {
            log,
            artifacts: manifest_crc,
        });
    }
    let mut records: Vec<(u64, WalOp)> = Vec::new();
    let mut at = HEADER_LEN;
    let torn = |at: usize, records| Parsed {
        records,
        valid_len: at,
        torn_bytes: bytes.len() - at,
    };
    while at < bytes.len() {
        let rest = &bytes[at..];
        if rest.len() < RECORD_HEADER_LEN {
            return Ok(torn(at, records));
        }
        let len = u32::from_le_bytes(rest[..4].try_into().expect("4 bytes"));
        let seq = u64::from_le_bytes(rest[4..12].try_into().expect("8 bytes"));
        let stored = u32::from_le_bytes(rest[12..16].try_into().expect("4 bytes"));
        if len as usize > MAX_PAYLOAD {
            // No writer produces this; a torn append cannot either (the
            // header is written whole, or is zero fill).
            return Err(WalError::Corrupt {
                offset: at,
                message: format!("record of {len} bytes"),
            });
        }
        let end = RECORD_HEADER_LEN + len as usize;
        if rest.len() < end {
            // Runs past the end of the file: an incomplete append.
            return Ok(torn(at, records));
        }
        let payload = &rest[RECORD_HEADER_LEN..end];
        if crc_of(len, seq, payload) != stored {
            if rest[end..].iter().all(|&b| b == 0) {
                return Ok(torn(at, records));
            }
            return Err(WalError::Corrupt {
                offset: at,
                message: "checksum mismatch before the end of the log".into(),
            });
        }
        let corrupt = |message: String| WalError::Corrupt {
            offset: at,
            message,
        };
        if let Some(&(prev, _)) = records.last()
            && seq != prev + 1
        {
            return Err(corrupt(format!(
                "sequence number {seq} follows {prev} (records are missing)"
            )));
        }
        let op = decode_payload(payload, dim).map_err(corrupt)?;
        records.push((seq, op));
        at += end;
    }
    Ok(torn(at, records))
}

/// Counters for `/metrics`.
#[derive(Debug, Default)]
pub struct WalStats {
    pub records: AtomicU64,
    pub bytes: AtomicU64,
    pub fsyncs: AtomicU64,
    pub fsync_ns_total: AtomicU64,
    pub truncations: AtomicU64,
    /// Current file size.
    pub file_bytes: AtomicU64,
}

#[derive(Debug)]
struct Inner {
    file: Arc<File>,
    len: u64,
    /// Sequence number of the last record written (0 before any).
    last_seq: u64,
    failed: Option<String>,
}

/// An open log, appended to by the catalog's writers.
#[derive(Debug)]
pub struct Wal {
    path: PathBuf,
    manifest_crc: u32,
    dim: usize,
    policy: FsyncPolicy,
    inner: Mutex<Inner>,
    /// Records up to this sequence number are on stable storage.
    synced_seq: AtomicU64,
    /// One flush at a time; writers that queue behind it usually find their
    /// record already flushed.
    sync_lock: Mutex<()>,
    pub stats: WalStats,
}

/// What [`Wal::open`] found.
#[derive(Debug)]
pub struct Opened {
    pub wal: Arc<Wal>,
    pub records: Vec<(u64, WalOp)>,
    /// Bytes of a torn final record that were dropped and cut off.
    pub torn_bytes: usize,
}

fn open_append(path: &Path) -> io::Result<File> {
    OpenOptions::new().append(true).open(path)
}

impl Wal {
    /// Opens the log at `path`, creating it if absent. Returns its records
    /// for replay; a torn final record is cut off the file first.
    pub fn open(
        path: &Path,
        manifest_crc: u32,
        dim: usize,
        policy: FsyncPolicy,
    ) -> Result<Opened, WalError> {
        let bytes = match fs::read(path) {
            Ok(b) => b,
            Err(e) if e.kind() == io::ErrorKind::NotFound => Vec::new(),
            Err(e) => return Err(e.into()),
        };
        let parsed = parse(&bytes, manifest_crc, dim)?;
        let len = if parsed.valid_len < HEADER_LEN {
            // New (or torn at creation): write a header and make the file
            // itself durable.
            let mut f = File::create(path)?;
            f.write_all(&encode_header(manifest_crc))?;
            f.sync_all()?;
            sync_dir(path)?;
            HEADER_LEN as u64
        } else {
            if parsed.torn_bytes > 0 {
                let f = OpenOptions::new().write(true).open(path)?;
                f.set_len(parsed.valid_len as u64)?;
                f.sync_all()?;
            }
            parsed.valid_len as u64
        };
        let last_seq = parsed.records.last().map_or(0, |r| r.0);
        let wal = Arc::new(Self {
            path: path.to_owned(),
            manifest_crc,
            dim,
            policy,
            inner: Mutex::new(Inner {
                file: Arc::new(open_append(path)?),
                len,
                last_seq,
                failed: None,
            }),
            synced_seq: AtomicU64::new(last_seq),
            sync_lock: Mutex::new(()),
            stats: WalStats::default(),
        });
        wal.stats.file_bytes.store(len, Ordering::Relaxed);
        if let FsyncPolicy::Interval(every) = policy {
            Self::start_flusher(Arc::downgrade(&wal), every);
        }
        Ok(Opened {
            wal,
            records: parsed.records,
            torn_bytes: parsed.torn_bytes,
        })
    }

    fn start_flusher(wal: Weak<Self>, every: Duration) {
        let spawned = std::thread::Builder::new()
            .name("rankd-wal-flush".into())
            .spawn(move || {
                loop {
                    std::thread::sleep(every);
                    let Some(wal) = wal.upgrade() else { return };
                    let last = wal.last_seq();
                    if last > wal.synced_seq.load(Ordering::Acquire)
                        && let Err(e) = wal.sync_through(last)
                    {
                        tracing::error!(error = %e, "write-ahead log flush failed");
                    }
                }
            });
        if let Err(e) = spawned {
            tracing::error!(error = %e, "could not start the write-ahead log flusher");
        }
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[must_use]
    pub fn policy(&self) -> FsyncPolicy {
        self.policy
    }

    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Sequence number of the last record written.
    #[must_use]
    pub fn last_seq(&self) -> u64 {
        self.lock().last_seq
    }

    /// Sets the sequence number the next record must follow (after replay,
    /// when the log was empty, to the snapshot's).
    pub fn set_last_seq(&self, seq: u64) {
        let mut inner = self.lock();
        inner.last_seq = seq;
        self.synced_seq.fetch_max(seq, Ordering::AcqRel);
    }

    /// Appends one framed record (from [`encode_insert`] or
    /// [`encode_delete`]) with one `write` call. On failure the file is cut
    /// back to its previous length; if even that fails, the log refuses all
    /// further writes.
    pub fn append(&self, seq: u64, record: &[u8]) -> Result<(), WalError> {
        let mut inner = self.lock();
        if let Some(f) = &inner.failed {
            return Err(WalError::Failed(f.clone()));
        }
        debug_assert_eq!(seq, inner.last_seq + 1, "sequence numbers are consecutive");
        let file = Arc::clone(&inner.file);
        if let Err(e) = (&*file).write_all(record) {
            if let Err(e2) = file.set_len(inner.len) {
                inner.failed = Some(format!(
                    "append failed ({e}), then truncation failed ({e2})"
                ));
            }
            return Err(e.into());
        }
        inner.len += record.len() as u64;
        inner.last_seq = seq;
        self.stats.records.fetch_add(1, Ordering::Relaxed);
        self.stats
            .bytes
            .fetch_add(record.len() as u64, Ordering::Relaxed);
        self.stats.file_bytes.store(inner.len, Ordering::Relaxed);
        Ok(())
    }

    /// Makes record `seq` durable if the policy says writes wait for it.
    pub fn commit(&self, seq: u64) -> Result<(), WalError> {
        match self.policy {
            FsyncPolicy::Always => self.sync_through(seq),
            FsyncPolicy::Interval(_) | FsyncPolicy::Never => Ok(()),
        }
    }

    /// Flushes the file unless records through `seq` already are.
    pub fn sync_through(&self, seq: u64) -> Result<(), WalError> {
        if self.synced_seq.load(Ordering::Acquire) >= seq {
            return Ok(());
        }
        let _s = self
            .sync_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if self.synced_seq.load(Ordering::Acquire) >= seq {
            return Ok(()); // flushed by the writer we queued behind
        }
        let (file, target) = {
            let inner = self.lock();
            if let Some(f) = &inner.failed {
                return Err(WalError::Failed(f.clone()));
            }
            (Arc::clone(&inner.file), inner.last_seq)
        };
        let start = Instant::now();
        if let Err(e) = file.sync_data() {
            // After a failed fsync the kernel may have dropped the dirty
            // pages, so a retry proving nothing; stop accepting writes.
            self.lock().failed = Some(format!("fsync failed: {e}"));
            return Err(e.into());
        }
        self.stats.fsyncs.fetch_add(1, Ordering::Relaxed);
        self.stats.fsync_ns_total.fetch_add(
            u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.synced_seq.fetch_max(target, Ordering::AcqRel);
        Ok(())
    }

    /// Flushes everything written so far.
    pub fn sync_all(&self) -> Result<(), WalError> {
        self.sync_through(self.last_seq())
    }

    /// Drops the records with sequence numbers up to `seq` (contained in a
    /// snapshot that is already durable). Appends wait meanwhile. If no
    /// later record exists the file is cut back to its header; otherwise
    /// the later records are copied to a new file that replaces it
    /// atomically. A crash in between is harmless: replay skips records the
    /// snapshot already contains.
    pub fn truncate_through(&self, seq: u64) -> Result<(), WalError> {
        let mut inner = self.lock();
        if let Some(f) = &inner.failed {
            return Err(WalError::Failed(f.clone()));
        }
        if inner.len == HEADER_LEN as u64 {
            return Ok(());
        }
        if inner.last_seq <= seq {
            inner.file.set_len(HEADER_LEN as u64)?;
            inner.file.sync_all()?;
            inner.len = HEADER_LEN as u64;
        } else {
            let bytes = fs::read(&self.path)?;
            let parsed = parse(&bytes, self.manifest_crc, self.dim)?;
            let mut at = HEADER_LEN;
            for (s, _) in &parsed.records {
                if *s > seq {
                    break;
                }
                let len = u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"));
                at += RECORD_HEADER_LEN + len as usize;
            }
            let keep = &bytes[at..parsed.valid_len];
            crate::snapshot::write_atomically(&self.path, |w| {
                w.write_all(&encode_header(self.manifest_crc))?;
                w.write_all(keep)
            })?;
            inner.file = Arc::new(open_append(&self.path)?);
            inner.len = (HEADER_LEN + keep.len()) as u64;
        }
        // Everything left in the file has been flushed.
        self.synced_seq.fetch_max(inner.last_seq, Ordering::AcqRel);
        self.stats.truncations.fetch_add(1, Ordering::Relaxed);
        self.stats.file_bytes.store(inner.len, Ordering::Relaxed);
        Ok(())
    }

    /// Bytes in the file.
    #[must_use]
    pub fn file_len(&self) -> u64 {
        self.lock().len
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Vec<u8> {
        let mut b = encode_header(7).to_vec();
        b.extend(encode_insert(
            1,
            100,
            2,
            &[0.6, 0.8, 1.0, 0.0],
            &[3, 1],
            &[0.5, 0.0],
            &[0.25, 1.0],
        ));
        b.extend(encode_delete(2, 100));
        b.extend(encode_delete(3, 4));
        b
    }

    #[test]
    fn round_trip() {
        let p = parse(&sample(), 7, 2).unwrap();
        assert_eq!(p.torn_bytes, 0);
        assert_eq!(p.valid_len, sample().len());
        assert_eq!(
            p.records,
            vec![
                (
                    1,
                    WalOp::Insert {
                        first_id: 100,
                        rows: vec![0.6, 0.8, 1.0, 0.0],
                        category: vec![3, 1],
                        log_popularity: vec![0.5, 0.0],
                        age: vec![0.25, 1.0],
                    }
                ),
                (2, WalOp::Delete { id: 100 }),
                (3, WalOp::Delete { id: 4 }),
            ]
        );
        assert!(matches!(
            parse(&sample(), 8, 2),
            Err(WalError::ArtifactsMismatch { .. })
        ));
        assert!(matches!(
            parse(&sample(), 7, 3),
            Err(WalError::Corrupt { .. })
        ));
    }

    /// Every prefix of a log parses to the records that are complete in it,
    /// never to a partial one.
    #[test]
    fn every_truncation_offset_drops_only_the_torn_record() {
        let full = sample();
        let whole = parse(&full, 7, 2).unwrap().records;
        let ends: Vec<usize> = {
            let mut at = HEADER_LEN;
            let mut v = vec![at];
            while at < full.len() {
                let len = u32::from_le_bytes(full[at..at + 4].try_into().unwrap()) as usize;
                at += RECORD_HEADER_LEN + len;
                v.push(at);
            }
            v
        };
        for cut in 0..=full.len() {
            let p = parse(&full[..cut], 7, 2).unwrap();
            let complete = ends.iter().filter(|&&e| e <= cut).count().saturating_sub(1);
            assert_eq!(p.records, whole[..complete], "cut at {cut}");
            assert_eq!(p.valid_len + p.torn_bytes, cut);
            // Zero fill after the cut (a file extended but never written)
            // is torn too. (The fill can restore a record whose missing
            // bytes were zeros, which is then whole and checksums.)
            let mut padded = full[..cut].to_vec();
            padded.resize(cut + 40, 0);
            if cut >= HEADER_LEN {
                let p = parse(&padded, 7, 2).unwrap();
                assert!(p.records.len() >= complete, "cut at {cut} + zeros");
                assert_eq!(p.records, whole[..p.records.len()], "cut at {cut} + zeros");
            }
        }
    }

    #[test]
    fn corruption_before_the_end_is_an_error() {
        let full = sample();
        let mut flips = 0;
        for i in HEADER_LEN..full.len() {
            let mut b = full.clone();
            b[i] ^= 0x10;
            match parse(&b, 7, 2) {
                // A flip in the last record looks like a torn write, or (in
                // a length field) like a record running past the end.
                Ok(p) => assert!(p.records.len() < 3, "flip at {i} went unnoticed"),
                Err(WalError::Corrupt { .. }) => flips += 1,
                Err(e) => panic!("flip at {i}: {e}"),
            }
        }
        assert!(flips > 0);
        // A sequence gap is corruption even with valid checksums.
        let mut b = encode_header(7).to_vec();
        b.extend(encode_delete(1, 1));
        b.extend(encode_delete(3, 2));
        assert!(matches!(parse(&b, 7, 2), Err(WalError::Corrupt { .. })));
        assert!(matches!(
            parse(b"NOTAWAL!xxxxxxxx", 7, 2),
            Err(WalError::BadMagic)
        ));
    }
}
