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
//! header:  "RKDWAL\0\0"  u32 version (2)  u32 manifest CRC-32
//! record:  u32 payload length  u64 sequence number
//!          u32 payload checksum: CRC-32 of the payload
//!          u32 header checksum: CRC-32 of (length, sequence number,
//!              payload checksum)
//!          payload
//! payload: u8 1 (insert)  u32 first id  u32 items  u32 dim
//!              items * dim f32 (normalised embeddings)
//!              items u32 categories  items f32 log-popularity  items f32 age
//!          u8 2 (delete)  u32 id
//! ```
//!
//! # Torn writes
//!
//! A crash can leave the last record incomplete. While reading, a record
//! is a torn write, dropped (never applied) and cut off the file before
//! anything is appended, when
//!
//! * fewer than [`RECORD_HEADER_LEN`] bytes are left;
//! * its header checksum fails and nothing but zero bytes follows the
//!   header (a payload always starts with a non-zero kind byte, so a whole
//!   record never looks like this);
//! * its header checksum holds but the payload it announces runs past the
//!   end of the file;
//! * its payload checksum fails and nothing but zero bytes follows it.
//!
//! Anything else that fails is corruption, and start-up stops rather than
//! silently losing the changes after it: a header checksum failure with
//! data after the header (in particular a corrupted length field, which
//! version 1 could not tell from a torn append), a payload checksum failure
//! with data after it, a gap in the sequence numbers, or a record that does
//! not decode.
//!
//! # Versions
//!
//! Version 1 records had one checksum over header and payload, so a length
//! field corrupted to point past the end of the file looked like a torn
//! final append. [`Wal::open`] still reads version 1 logs (with the old
//! rules) and rewrites them as version 2 before appending; logs with a
//! newer version are refused.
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
pub const VERSION: u32 = 2;
/// The previous format, still read (and migrated) by [`Wal::open`].
pub const VERSION_1: u32 = 1;
/// File header: magic, version, manifest CRC.
pub const HEADER_LEN: usize = 16;
/// Record header: length, sequence number, header CRC, payload CRC.
pub const RECORD_HEADER_LEN: usize = 20;
/// Record header of version 1: length, sequence number, CRC.
pub const RECORD_HEADER_LEN_V1: usize = 16;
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
    /// File offset just past each record in `records`.
    pub ends: Vec<usize>,
    /// Format version of the file (0 if it held no complete header).
    pub version: u32,
}

/// Version 1 record checksum: over length, sequence number and payload.
fn crc_v1(len: u32, seq: u64, payload: &[u8]) -> u32 {
    let mut c = Crc32::new();
    c.update(&len.to_le_bytes());
    c.update(&seq.to_le_bytes());
    c.update(payload);
    c.finish()
}

/// Version 2 header checksum: over the other 16 header bytes (length,
/// sequence number, payload checksum).
fn header_crc(head: &[u8]) -> u32 {
    Crc32::checksum(&head[..16])
}

fn frame(seq: u64, payload: &[u8]) -> Vec<u8> {
    let len = u32::try_from(payload.len()).expect("payload below 4 GB");
    let mut out = Vec::with_capacity(RECORD_HEADER_LEN + payload.len());
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&seq.to_le_bytes());
    out.extend_from_slice(&Crc32::checksum(payload).to_le_bytes());
    let h = header_crc(&out);
    out.extend_from_slice(&h.to_le_bytes());
    out.extend_from_slice(payload);
    out
}

/// A record in the version 1 framing (for migration tests and tools that
/// need to produce old logs).
#[doc(hidden)]
#[must_use]
pub fn reframe_v1(record: &[u8]) -> Vec<u8> {
    let len = u32::from_le_bytes(record[..4].try_into().expect("4 bytes"));
    let seq = u64::from_le_bytes(record[4..12].try_into().expect("8 bytes"));
    let payload = &record[RECORD_HEADER_LEN..];
    let mut out = Vec::with_capacity(RECORD_HEADER_LEN_V1 + payload.len());
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&seq.to_le_bytes());
    out.extend_from_slice(&crc_v1(len, seq, payload).to_le_bytes());
    out.extend_from_slice(payload);
    out
}

/// The framed record for `op`.
#[must_use]
pub fn encode_op(seq: u64, dim: usize, op: &WalOp) -> Vec<u8> {
    match op {
        WalOp::Insert {
            first_id,
            rows,
            category,
            log_popularity,
            age,
        } => encode_insert(seq, *first_id, dim, rows, category, log_popularity, age),
        WalOp::Delete { id } => encode_delete(seq, *id),
    }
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
    encode_header_version(VERSION, manifest_crc)
}

/// A file header claiming `version` (for migration tests).
#[doc(hidden)]
#[must_use]
pub fn encode_header_version(version: u32, manifest_crc: u32) -> [u8; HEADER_LEN] {
    let mut h = [0u8; HEADER_LEN];
    h[..8].copy_from_slice(MAGIC);
    h[8..12].copy_from_slice(&version.to_le_bytes());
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

/// Parses a whole log file (version 1 or 2). See the module docs for what
/// counts as a torn write and what as corruption.
pub fn parse(bytes: &[u8], manifest_crc: u32, dim: usize) -> Result<Parsed, WalError> {
    if bytes.len() < HEADER_LEN {
        // Creation itself was torn (the header is written and flushed
        // before any record), so the log holds nothing.
        if MAGIC.starts_with(&bytes[..bytes.len().min(8)]) || bytes.iter().all(|&b| b == 0) {
            return Ok(Parsed {
                records: Vec::new(),
                valid_len: 0,
                torn_bytes: bytes.len(),
                ends: Vec::new(),
                version: 0,
            });
        }
        return Err(WalError::BadMagic);
    }
    if &bytes[..8] != MAGIC {
        return Err(WalError::BadMagic);
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().expect("4 bytes"));
    if version != VERSION && version != VERSION_1 {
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
    let mut ends = Vec::new();
    let mut at = HEADER_LEN;
    let zeros = |s: &[u8]| s.iter().all(|&b| b == 0);
    while at < bytes.len() {
        let rest = &bytes[at..];
        let step = if version == VERSION {
            next_v2(rest)
        } else {
            next_v1(rest)
        };
        let corrupt = |message: String| WalError::Corrupt {
            offset: at,
            message,
        };
        let (seq, payload, end) = match step {
            Step::Record { seq, payload, end } => (seq, payload, end),
            Step::Torn => break,
            Step::BadPayloadCrc { end } => {
                if zeros(&rest[end..]) {
                    break;
                }
                return Err(corrupt(
                    "payload checksum mismatch before the end of the log".into(),
                ));
            }
            Step::Corrupt(message) => return Err(corrupt(message)),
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
        ends.push(at);
    }
    Ok(Parsed {
        records,
        valid_len: at,
        torn_bytes: bytes.len() - at,
        ends,
        version,
    })
}

/// What the bytes at a record boundary hold.
enum Step<'a> {
    Record {
        seq: u64,
        payload: &'a [u8],
        /// Record length including its header.
        end: usize,
    },
    /// An incomplete final append.
    Torn,
    /// A complete record whose payload checksum fails: torn if only zeros
    /// follow, corruption otherwise.
    BadPayloadCrc {
        end: usize,
    },
    Corrupt(String),
}

fn next_v2(rest: &[u8]) -> Step<'_> {
    if rest.len() < RECORD_HEADER_LEN {
        return Step::Torn;
    }
    let len = u32::from_le_bytes(rest[..4].try_into().expect("4 bytes"));
    let seq = u64::from_le_bytes(rest[4..12].try_into().expect("8 bytes"));
    let stored_payload = u32::from_le_bytes(rest[12..16].try_into().expect("4 bytes"));
    let stored_header = u32::from_le_bytes(rest[16..20].try_into().expect("4 bytes"));
    if header_crc(rest) != stored_header {
        // A header that was only partly written is followed by nothing (or
        // by zero fill). A whole record always has a payload whose first
        // byte, the kind, is non-zero, so data after a bad header means the
        // header itself was damaged: in particular its length field.
        if rest[RECORD_HEADER_LEN..].iter().all(|&b| b == 0) {
            return Step::Torn;
        }
        return Step::Corrupt(
            "record header checksum mismatch (length, sequence number or payload checksum damaged)"
                .into(),
        );
    }
    if len as usize > MAX_PAYLOAD {
        // The header checksum holds, so a writer produced this; none does.
        return Step::Corrupt(format!("record of {len} bytes"));
    }
    let end = RECORD_HEADER_LEN + len as usize;
    if rest.len() < end {
        // The header is intact, so its length is right: the payload was
        // not all written.
        return Step::Torn;
    }
    let payload = &rest[RECORD_HEADER_LEN..end];
    if Crc32::checksum(payload) != stored_payload {
        return Step::BadPayloadCrc { end };
    }
    Step::Record { seq, payload, end }
}

/// Version 1 framing: one checksum over header and payload, so a damaged
/// length that points past the end of the file reads as a torn append.
fn next_v1(rest: &[u8]) -> Step<'_> {
    if rest.len() < RECORD_HEADER_LEN_V1 {
        return Step::Torn;
    }
    let len = u32::from_le_bytes(rest[..4].try_into().expect("4 bytes"));
    let seq = u64::from_le_bytes(rest[4..12].try_into().expect("8 bytes"));
    let stored = u32::from_le_bytes(rest[12..16].try_into().expect("4 bytes"));
    if len as usize > MAX_PAYLOAD {
        return Step::Corrupt(format!("record of {len} bytes"));
    }
    let end = RECORD_HEADER_LEN_V1 + len as usize;
    if rest.len() < end {
        return Step::Torn;
    }
    let payload = &rest[RECORD_HEADER_LEN_V1..end];
    if crc_v1(len, seq, payload) != stored {
        return Step::BadPayloadCrc { end };
    }
    Step::Record { seq, payload, end }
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
    /// The file was in this older format and has been rewritten in the
    /// current one.
    pub migrated_from: Option<u32>,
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
        let mut migrated_from = None;
        let len = if parsed.version == VERSION_1 {
            // Rewrite in the current framing (atomically: a crash leaves
            // the old file, which is read again next time), so that every
            // record appended from now on has a header checksum and the
            // file has one format throughout. A torn tail is dropped.
            let mut out = encode_header(manifest_crc).to_vec();
            for (seq, op) in &parsed.records {
                out.extend(encode_op(*seq, dim, op));
            }
            crate::snapshot::write_atomically(path, |w| w.write_all(&out))?;
            migrated_from = Some(VERSION_1);
            out.len() as u64
        } else if parsed.valid_len < HEADER_LEN {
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
            migrated_from,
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

    /// Records appended but not yet on stable storage: the write-ahead
    /// log's lag behind acknowledged changes (0 under `always`, up to one
    /// interval's worth under `interval`).
    pub fn unsynced_records(&self) -> u64 {
        let last = self.last_seq();
        last.saturating_sub(self.synced_seq.load(Ordering::Acquire))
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
            let covered = parsed.records.iter().filter(|(s, _)| *s <= seq).count();
            let at = if covered == 0 {
                HEADER_LEN
            } else {
                parsed.ends[covered - 1]
            };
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

    fn records() -> Vec<Vec<u8>> {
        vec![
            encode_insert(
                1,
                100,
                2,
                &[0.6, 0.8, 1.0, 0.0],
                &[3, 1],
                &[0.5, 0.0],
                &[0.25, 1.0],
            ),
            encode_delete(2, 100),
            encode_delete(3, 4),
        ]
    }

    fn sample() -> Vec<u8> {
        let mut b = encode_header(7).to_vec();
        for r in records() {
            b.extend(r);
        }
        b
    }

    fn sample_v1() -> Vec<u8> {
        let mut b = encode_header_version(VERSION_1, 7).to_vec();
        for r in records() {
            b.extend(reframe_v1(&r));
        }
        b
    }

    /// Offsets of the record boundaries (header end, then each record end).
    fn boundaries(full: &[u8], header_len: usize) -> Vec<usize> {
        let mut at = HEADER_LEN;
        let mut v = vec![at];
        while at < full.len() {
            let len = u32::from_le_bytes(full[at..at + 4].try_into().unwrap()) as usize;
            at += header_len + len;
            v.push(at);
        }
        v
    }

    fn temp_file(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rankd-walunit-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir.join("log.wal")
    }

    #[test]
    fn round_trip() {
        let p = parse(&sample(), 7, 2).unwrap();
        assert_eq!(p.torn_bytes, 0);
        assert_eq!(p.version, VERSION);
        assert_eq!(p.valid_len, sample().len());
        assert_eq!(p.ends, boundaries(&sample(), RECORD_HEADER_LEN)[1..]);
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
        for (seq, op) in &p.records {
            assert_eq!(encode_op(*seq, 2, op), records()[*seq as usize - 1]);
        }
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
    /// never to a partial one, in both versions.
    #[test]
    fn every_truncation_offset_drops_only_the_torn_record() {
        for (full, header_len) in [
            (sample(), RECORD_HEADER_LEN),
            (sample_v1(), RECORD_HEADER_LEN_V1),
        ] {
            let whole = parse(&full, 7, 2).unwrap().records;
            assert_eq!(whole.len(), 3);
            let ends = boundaries(&full, header_len);
            for cut in 0..=full.len() {
                let p = parse(&full[..cut], 7, 2).unwrap();
                let complete = ends.iter().filter(|&&e| e <= cut).count().saturating_sub(1);
                assert_eq!(p.records, whole[..complete], "cut at {cut}");
                assert_eq!(p.valid_len + p.torn_bytes, cut);
                let expect = if cut < HEADER_LEN { 0 } else { ends[complete] };
                assert_eq!(p.valid_len, expect, "cut at {cut}");
                // Zero fill after the cut (a file extended but never
                // written) is torn too. (The fill can restore a record whose
                // missing bytes were zeros, which is then whole and
                // checksums.)
                let mut padded = full[..cut].to_vec();
                padded.resize(cut + 40, 0);
                if cut >= HEADER_LEN {
                    let p = parse(&padded, 7, 2).unwrap();
                    assert!(p.records.len() >= complete, "cut at {cut} + zeros");
                    assert_eq!(p.records, whole[..p.records.len()], "cut at {cut} + zeros");
                }
            }
        }
    }

    /// Damage to any byte of any record header, last record included, is
    /// reported as corruption: never dropped as a torn append.
    #[test]
    fn every_header_corruption_is_reported() {
        let full = sample();
        let ends = boundaries(&full, RECORD_HEADER_LEN);
        let mut cases = 0;
        for &start in &ends[..ends.len() - 1] {
            for i in start..start + RECORD_HEADER_LEN {
                for bit in 0..8 {
                    let mut b = full.clone();
                    b[i] ^= 1 << bit;
                    let r = parse(&b, 7, 2);
                    assert!(
                        matches!(r, Err(WalError::Corrupt { offset, .. }) if offset == start),
                        "flip of bit {bit} at {i} (record at {start}): {r:?}"
                    );
                    cases += 1;
                }
                // A whole byte replaced, too.
                for v in [0x00, 0xff] {
                    let mut b = full.clone();
                    if b[i] == v {
                        continue;
                    }
                    b[i] = v;
                    assert!(
                        matches!(parse(&b, 7, 2), Err(WalError::Corrupt { .. })),
                        "byte {i} set to {v:#x}"
                    );
                }
            }
        }
        assert_eq!(cases, 3 * RECORD_HEADER_LEN * 8);
    }

    /// The case version 1 got wrong: a length that points past the end of
    /// the file, in the first and in the last record.
    #[test]
    fn a_length_past_the_end_is_corruption_not_a_torn_append() {
        let full = sample();
        let ends = boundaries(&full, RECORD_HEADER_LEN);
        for &start in &ends[..ends.len() - 1] {
            let mut b = full.clone();
            b[start..start + 4].copy_from_slice(&(10_000u32).to_le_bytes());
            assert!(matches!(
                parse(&b, 7, 2),
                Err(WalError::Corrupt { offset, .. }) if offset == start
            ));
            // Version 1 cannot tell: it drops the record and everything after.
            let mut v1 = sample_v1();
            let s1 = boundaries(&v1, RECORD_HEADER_LEN_V1)
                [ends.iter().position(|&e| e == start).unwrap()];
            v1[s1..s1 + 4].copy_from_slice(&(10_000u32).to_le_bytes());
            let p = parse(&v1, 7, 2).unwrap();
            assert_eq!(p.valid_len, s1);
        }
    }

    #[test]
    fn payload_corruption_before_the_end_is_an_error() {
        let full = sample();
        let ends = boundaries(&full, RECORD_HEADER_LEN);
        for w in ends.windows(2) {
            let last = w[1] == full.len();
            for i in w[0] + RECORD_HEADER_LEN..w[1] {
                let mut b = full.clone();
                b[i] ^= 0x10;
                match parse(&b, 7, 2) {
                    // A damaged last payload with nothing after it is
                    // indistinguishable from a torn append.
                    Ok(p) => {
                        assert!(last, "flip at {i} went unnoticed");
                        assert_eq!(p.records.len(), 2);
                    }
                    Err(WalError::Corrupt { offset, .. }) => {
                        assert!(!last, "flip at {i}");
                        assert_eq!(offset, w[0]);
                    }
                    Err(e) => panic!("flip at {i}: {e}"),
                }
            }
        }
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

    #[test]
    fn newer_versions_are_refused() {
        let mut b = sample();
        b[8..12].copy_from_slice(&3u32.to_le_bytes());
        assert!(matches!(
            parse(&b, 7, 2),
            Err(WalError::UnsupportedVersion(3))
        ));
        let path = temp_file("newer");
        fs::write(&path, &b).unwrap();
        assert!(matches!(
            Wal::open(&path, 7, 2, FsyncPolicy::Never),
            Err(WalError::UnsupportedVersion(3))
        ));
        // Left alone.
        assert_eq!(fs::read(&path).unwrap(), b);
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    /// A version 1 log (also with a torn tail) is read with the old rules,
    /// rewritten as version 2, and appended to in the new format.
    #[test]
    fn version_1_logs_are_migrated() {
        let v1 = sample_v1();
        for tail in [0, 7] {
            let path = temp_file(&format!("v1-{tail}"));
            fs::write(&path, &v1[..v1.len() - tail]).unwrap();
            let opened = Wal::open(&path, 7, 2, FsyncPolicy::Never).unwrap();
            assert_eq!(opened.migrated_from, Some(VERSION_1));
            let n = if tail == 0 { 3 } else { 2 };
            assert_eq!(opened.records, parse(&sample(), 7, 2).unwrap().records[..n]);
            let wal = opened.wal;
            let seq = n as u64 + 1;
            wal.append(seq, &encode_delete(seq, 9)).unwrap();
            drop(wal);
            let bytes = fs::read(&path).unwrap();
            let p = parse(&bytes, 7, 2).unwrap();
            assert_eq!(p.version, VERSION);
            assert_eq!(p.torn_bytes, 0);
            assert_eq!(p.records.len(), n + 1);
            assert_eq!(p.records[n], (seq, WalOp::Delete { id: 9 }));
            // Opening again finds nothing to migrate.
            let again = Wal::open(&path, 7, 2, FsyncPolicy::Never).unwrap();
            assert_eq!(again.migrated_from, None);
            assert_eq!(again.records, p.records);
            fs::remove_dir_all(path.parent().unwrap()).unwrap();
        }
    }
}
