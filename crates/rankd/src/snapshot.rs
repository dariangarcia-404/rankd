//! Durable snapshots of the item catalog.
//!
//! A snapshot holds everything that changes at runtime: the frozen graph
//! (with its vectors, quantisation codes and labels), the unmerged delta,
//! the deleted ids, and the ranker features of inserted items. The models and trained features come
//! from the artifacts directory and are not copied; a fingerprint of the
//! artifacts' manifest is stored instead, and a snapshot taken with other
//! artifacts is refused.
//!
//! # Format (little-endian)
//!
//! ```text
//! "RKDSNAP\0"  u32 version  u32 manifest CRC-32
//! u64 trained items
//! u64 sequence number of the last change contained                (v3)
//! index        (rankd-hnsw format, self-delimiting, validated on load)
//! u64 id of the first delta row                                  (v2)
//! u64 delta rows, then rows * dim f32
//! u64 deleted ids, then the ids as u32, ascending                (v2)
//! u64 inserted items, then their category u32s, log-popularity f32s, age f32s
//! trailer:     u64 bytes before the trailer, u32 CRC-32 of those bytes, "RKDSEND\0"
//! ```
//!
//! # Durability
//!
//! [`save`] streams the snapshot into a temporary file in the target's
//! directory, `fsync`s it, renames it over the target and `fsync`s the
//! directory. A crash at any point leaves either the previous snapshot or
//! the new one under the target name, never a partial file; a temporary file
//! left behind by a crash is ignored (and overwritten by the next save).
//! [`load`] reads the whole file, checks the trailer, length and checksum
//! before parsing anything, then validates the structure (the index's graph
//! invariants, array lengths, feature ranges), so truncated or corrupted
//! files fail with an error instead of loading wrong data or panicking later.

use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rankd_hnsw::{Hnsw, Segments};

use crate::catalog::{Catalog, InsertedFeatures};

const MAGIC: &[u8; 8] = b"RKDSNAP\0";
const END_MAGIC: &[u8; 8] = b"RKDSEND\0";
pub const VERSION: u32 = 3;
const TRAILER_LEN: usize = 8 + 4 + 8;

#[derive(Debug, thiserror::Error)]
pub enum SnapshotError {
    #[error("i/o: {0}")]
    Io(#[from] io::Error),
    #[error("not a rankd snapshot (bad magic)")]
    BadMagic,
    #[error("unsupported snapshot version {0} (this build reads 1 to {VERSION})")]
    UnsupportedVersion(u32),
    #[error("truncated: {0}")]
    Truncated(String),
    #[error("checksum mismatch: stored {stored:#010x}, computed {computed:#010x}")]
    Checksum { stored: u32, computed: u32 },
    #[error(
        "snapshot was taken with different artifacts (manifest checksum {snapshot:#010x}, artifacts {artifacts:#010x})"
    )]
    ArtifactsMismatch { snapshot: u32, artifacts: u32 },
    #[error("corrupt: {0}")]
    Corrupt(String),
}

/// What [`save`] wrote.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SavedSnapshot {
    pub bytes: u64,
    pub items: usize,
    pub unmerged: usize,
}

/// CRC-32 (IEEE 802.3, reflected, as in zlib), table-driven, eight bytes per
/// step ("slicing-by-8").
#[derive(Debug, Clone)]
pub struct Crc32 {
    state: u32,
}

const fn crc_tables() -> [[u32; 256]; 8] {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut i = 0;
    while i < 256 {
        let mut s = 1;
        while s < 8 {
            let prev = t[s - 1][i];
            t[s][i] = (prev >> 8) ^ t[0][(prev & 0xFF) as usize];
            s += 1;
        }
        i += 1;
    }
    t
}

static CRC_TABLES: [[u32; 256]; 8] = crc_tables();

impl Default for Crc32 {
    fn default() -> Self {
        Self::new()
    }
}

impl Crc32 {
    #[must_use]
    pub fn new() -> Self {
        Self { state: !0 }
    }

    pub fn update(&mut self, bytes: &[u8]) {
        let t = &CRC_TABLES;
        let mut c = self.state;
        let (blocks, tail) = bytes.as_chunks::<8>();
        for b in blocks {
            let lo = c ^ u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            let hi = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
            c = t[7][(lo & 0xFF) as usize]
                ^ t[6][((lo >> 8) & 0xFF) as usize]
                ^ t[5][((lo >> 16) & 0xFF) as usize]
                ^ t[4][(lo >> 24) as usize]
                ^ t[3][(hi & 0xFF) as usize]
                ^ t[2][((hi >> 8) & 0xFF) as usize]
                ^ t[1][((hi >> 16) & 0xFF) as usize]
                ^ t[0][(hi >> 24) as usize];
        }
        for &b in tail {
            c = (c >> 8) ^ t[0][((c ^ u32::from(b)) & 0xFF) as usize];
        }
        self.state = c;
    }

    #[must_use]
    pub fn finish(&self) -> u32 {
        !self.state
    }

    #[must_use]
    pub fn checksum(bytes: &[u8]) -> u32 {
        let mut c = Self::new();
        c.update(bytes);
        c.finish()
    }
}

/// A writer that counts and checksums what passes through it.
struct Checksummed<W> {
    inner: W,
    crc: Crc32,
    len: u64,
}

impl<W: Write> Write for Checksummed<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.crc.update(&buf[..n]);
        self.len += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

fn put_u64<W: Write>(w: &mut W, x: usize) -> io::Result<()> {
    w.write_all(&(x as u64).to_le_bytes())
}

fn put_words<W: Write, T: Copy>(w: &mut W, xs: &[T], conv: fn(T) -> [u8; 4]) -> io::Result<()> {
    for &x in xs {
        w.write_all(&conv(x))?;
    }
    Ok(())
}

/// Writes `catalog` in the snapshot format, trailer included.
pub fn write_to<W: Write>(catalog: &Catalog, manifest_crc: u32, w: W) -> io::Result<u64> {
    let mut w = Checksummed {
        inner: w,
        crc: Crc32::new(),
        len: 0,
    };
    w.write_all(MAGIC)?;
    w.write_all(&VERSION.to_le_bytes())?;
    w.write_all(&manifest_crc.to_le_bytes())?;
    put_u64(&mut w, catalog.trained)?;
    w.write_all(&catalog.seq.to_le_bytes())?;
    catalog.index.base().write_to(&mut w)?;
    put_u64(&mut w, catalog.index.delta_first() as usize)?;
    put_u64(&mut w, catalog.index.delta_len())?;
    for chunk in catalog.index.delta().chunks() {
        put_words(&mut w, chunk, f32::to_le_bytes)?;
    }
    put_u64(&mut w, catalog.index.deleted_count())?;
    for id in catalog.index.deleted_ids() {
        w.write_all(&id.to_le_bytes())?;
    }
    let f = &catalog.inserted;
    put_u64(&mut w, f.len())?;
    for c in f.category.chunks() {
        put_words(&mut w, c, u32::to_le_bytes)?;
    }
    for c in f.log_popularity.chunks() {
        put_words(&mut w, c, f32::to_le_bytes)?;
    }
    for c in f.age.chunks() {
        put_words(&mut w, c, f32::to_le_bytes)?;
    }
    let (len, crc) = (w.len, w.crc.finish());
    let mut inner = w.inner;
    inner.write_all(&len.to_le_bytes())?;
    inner.write_all(&crc.to_le_bytes())?;
    inner.write_all(END_MAGIC)?;
    inner.flush()?;
    Ok(len + TRAILER_LEN as u64)
}

/// Distinguishes temporary files of concurrent saves within one process.
static SAVE_COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(
        ".tmp.{}.{}",
        std::process::id(),
        SAVE_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    path.with_file_name(name)
}

/// Atomically replaces `path` with whatever `write` produces: the bytes go
/// to a temporary file in the same directory, which is flushed to disk and
/// then renamed over `path`; the directory is flushed last so the rename
/// itself is durable. If `write` fails, `path` is untouched and the
/// temporary file is removed.
pub fn write_atomically(
    path: &Path,
    write: impl FnOnce(&mut dyn Write) -> io::Result<()>,
) -> io::Result<()> {
    let tmp = temp_path(path);
    let result = (|| {
        let file = File::create(&tmp)?;
        let mut w = BufWriter::with_capacity(1 << 20, file);
        write(&mut w)?;
        let file = w.into_inner().map_err(io::IntoInnerError::into_error)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, path)?;
        sync_dir(path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

/// Flushes the directory entry of `path` (needed for a rename to survive a
/// power loss on POSIX file systems).
pub(crate) fn sync_dir(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        let dir = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        File::open(dir)?.sync_all()
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        Ok(())
    }
}

/// Writes a snapshot of `catalog` to `path` atomically (see the module docs).
pub fn save(
    catalog: &Catalog,
    manifest_crc: u32,
    path: &Path,
) -> Result<SavedSnapshot, SnapshotError> {
    let mut bytes = 0;
    write_atomically(path, |w| {
        bytes = write_to(catalog, manifest_crc, w)?;
        Ok(())
    })?;
    Ok(SavedSnapshot {
        bytes,
        items: catalog.len(),
        unmerged: catalog.index.delta_len(),
    })
}

/// Reads a snapshot file; see [`decode`].
pub fn load(path: &Path, manifest_crc: u32, n_categories: usize) -> Result<Catalog, SnapshotError> {
    let bytes = fs::read(path)?;
    decode(&bytes, manifest_crc, n_categories)
}

/// Parses and validates a snapshot held in memory. `manifest_crc` must match
/// the one it was written with; inserted items' categories must be below
/// `n_categories`.
pub fn decode(
    bytes: &[u8],
    manifest_crc: u32,
    n_categories: usize,
) -> Result<Catalog, SnapshotError> {
    if bytes.len() < MAGIC.len() + 8 + TRAILER_LEN {
        return Err(SnapshotError::Truncated(format!(
            "{} bytes is shorter than any snapshot",
            bytes.len()
        )));
    }
    if &bytes[..8] != MAGIC {
        return Err(SnapshotError::BadMagic);
    }
    let (body, trailer) = bytes.split_at(bytes.len() - TRAILER_LEN);
    if &trailer[12..] != END_MAGIC {
        return Err(SnapshotError::Truncated(
            "end marker missing (incomplete write?)".into(),
        ));
    }
    let stored_len = u64::from_le_bytes(trailer[..8].try_into().expect("8 bytes"));
    if stored_len != body.len() as u64 {
        return Err(SnapshotError::Truncated(format!(
            "trailer records {stored_len} bytes, file has {}",
            body.len()
        )));
    }
    let stored = u32::from_le_bytes(trailer[8..12].try_into().expect("4 bytes"));
    let computed = Crc32::checksum(body);
    if stored != computed {
        return Err(SnapshotError::Checksum { stored, computed });
    }

    // The bytes are what was written; from here on, errors mean a writer
    // bug or a deliberately crafted file, and are still reported, not
    // trusted.
    let r = &mut &body[8..];
    let version = read_u32(r)?;
    if !(1..=VERSION).contains(&version) {
        return Err(SnapshotError::UnsupportedVersion(version));
    }
    let snapshot_crc = read_u32(r)?;
    if snapshot_crc != manifest_crc {
        return Err(SnapshotError::ArtifactsMismatch {
            snapshot: snapshot_crc,
            artifacts: manifest_crc,
        });
    }
    let trained = read_len(r)?;
    let seq = if version >= 3 { read_len(r)? as u64 } else { 0 };
    let index = Hnsw::read_from(r).map_err(|e| SnapshotError::Corrupt(e.to_string()))?;
    let dim = index.dim();
    let delta_first = if version >= 2 {
        u32::try_from(read_len(r)?)
            .map_err(|_| SnapshotError::Corrupt("delta id out of range".into()))?
    } else {
        index.next_label()
    };
    let delta_rows = read_len(r)?;
    let delta = read_words(r, delta_rows.checked_mul(dim), f32::from_le_bytes)?;
    let deleted = if version >= 2 {
        let n = read_len(r)?;
        read_words(r, Some(n), u32::from_le_bytes)?
    } else {
        Vec::new()
    };
    if deleted.windows(2).any(|w| w[0] >= w[1]) {
        return Err(SnapshotError::Corrupt("deleted ids not ascending".into()));
    }
    let index = Segments::from_parts(std::sync::Arc::new(index), delta_first, &delta, &deleted)
        .map_err(SnapshotError::Corrupt)?;
    let inserted = read_len(r)?;
    if trained.checked_add(inserted) != Some(index.next_id() as usize) {
        return Err(SnapshotError::Corrupt(format!(
            "{trained} trained + {inserted} inserted items, but ids up to {}",
            index.next_id()
        )));
    }
    let category = read_words(r, Some(inserted), u32::from_le_bytes)?;
    if let Some(c) = category.iter().find(|&&c| c as usize >= n_categories) {
        return Err(SnapshotError::Corrupt(format!(
            "category {c} out of range (artifacts have {n_categories})"
        )));
    }
    let log_popularity = read_words(r, Some(inserted), f32::from_le_bytes)?;
    let age = read_words(r, Some(inserted), f32::from_le_bytes)?;
    if !log_popularity.iter().chain(&age).all(|x| x.is_finite()) {
        return Err(SnapshotError::Corrupt("non-finite item feature".into()));
    }
    if !r.is_empty() {
        return Err(SnapshotError::Corrupt(format!(
            "{} unexpected bytes after the data",
            r.len()
        )));
    }
    let mut features = InsertedFeatures::new();
    features.category = features.category.appended(&category);
    features.log_popularity = features.log_popularity.appended(&log_popularity);
    features.age = features.age.appended(&age);
    Ok(Catalog {
        index,
        trained,
        inserted: features,
        seq,
    })
}

fn truncated() -> SnapshotError {
    SnapshotError::Truncated("unexpected end of data".into())
}

fn read_u32(r: &mut &[u8]) -> Result<u32, SnapshotError> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|_| truncated())?;
    Ok(u32::from_le_bytes(b))
}

fn read_len(r: &mut &[u8]) -> Result<usize, SnapshotError> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|_| truncated())?;
    usize::try_from(u64::from_le_bytes(b))
        .map_err(|_| SnapshotError::Corrupt("length overflows usize".into()))
}

/// `n` 4-byte words; `None` means the size computation overflowed.
fn read_words<T>(
    r: &mut &[u8],
    n: Option<usize>,
    conv: fn([u8; 4]) -> T,
) -> Result<Vec<T>, SnapshotError> {
    let bytes = n
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| SnapshotError::Corrupt("size overflow".into()))?;
    if r.len() < bytes {
        return Err(truncated());
    }
    let (head, rest) = r.split_at(bytes);
    *r = rest;
    Ok(head.as_chunks::<4>().0.iter().map(|c| conv(*c)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_matches_known_values() {
        assert_eq!(Crc32::checksum(b""), 0);
        assert_eq!(Crc32::checksum(b"123456789"), 0xCBF4_3926);
        let data: Vec<u8> = (0..1000u32).map(|i| (i * 7 % 251) as u8).collect();
        // Incremental updates at odd split points agree with one pass.
        let mut c = Crc32::new();
        for part in data.chunks(13) {
            c.update(part);
        }
        assert_eq!(c.finish(), Crc32::checksum(&data));
        // Bytewise reference.
        let mut r = !0u32;
        for &b in &data {
            r ^= u32::from(b);
            for _ in 0..8 {
                r = if r & 1 != 0 {
                    0xEDB8_8320 ^ (r >> 1)
                } else {
                    r >> 1
                };
            }
        }
        assert_eq!(!r, Crc32::checksum(&data));
    }
}
