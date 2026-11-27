//! Binary serialisation of a frozen index.
//!
//! Little-endian, versioned, no padding. Loading validates every structural
//! invariant ([`Hnsw::check_invariants`]) before returning, so the query path
//! can index arrays without further checks on untrusted files.
//!
//! Version 2 appends the quantiser after the f32 vectors: a `u32` kind (0
//! none, 1 SQ8, 2 PQ), then for SQ8 `lo` and `step` (`dim` f32 each), for PQ
//! the subspace count (`u64`) and the centroids, then the codes; then the
//! node labels: a `u32` flag (0: node `i` is labelled `i`; 1: `len` `u32`
//! labels follow). Version 3 adds, after the codes, the `u32` label below
//! which nodes were in the data the codebook was learned from (version 2
//! files are read as if every node was). Version 1 files (no quantiser,
//! identity labels) are still read. Quantiser kind 3 is OPQ: like PQ, with
//! the `dim x dim` f32 rotation between the subspace count and the
//! centroids.

use std::fmt;
use std::io::{self, Read, Write};

use std::sync::Arc;

use crate::quant::{Codebook, PQ_CENTROIDS, Quantized};
use crate::{Hnsw, Metric};

const MAGIC: &[u8; 8] = b"RKDHNSW\0";
const VERSION: u32 = 3;

#[derive(Debug)]
pub enum LoadError {
    Io(io::Error),
    BadMagic,
    UnsupportedVersion(u32),
    Corrupt(String),
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "i/o error: {e}"),
            Self::BadMagic => write!(f, "not an rankd HNSW index file"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported index format version {v}"),
            Self::Corrupt(msg) => write!(f, "corrupt index file: {msg}"),
        }
    }
}

impl std::error::Error for LoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for LoadError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

fn put_u32s<W: Write>(w: &mut W, xs: &[u32]) -> io::Result<()> {
    for x in xs {
        w.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<usize, LoadError> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    usize::try_from(u64::from_le_bytes(b))
        .map_err(|_| LoadError::Corrupt("size overflows usize".into()))
}

/// Reads `n` 4-byte little-endian words, failing cleanly (rather than
/// aborting on allocation) if a corrupt header claims an absurd size. Reads
/// through a small buffer, so loading never holds a second, byte-sized copy
/// of an array.
fn read_words<R: Read, T>(
    r: &mut R,
    n: usize,
    conv: fn([u8; 4]) -> T,
) -> Result<Vec<T>, LoadError> {
    const CHUNK_WORDS: usize = 16 * 1024;
    n.checked_mul(4)
        .ok_or_else(|| LoadError::Corrupt("array size overflow".into()))?;
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| LoadError::Corrupt(format!("cannot allocate {n} words")))?;
    let mut buf = vec![0u8; 4 * CHUNK_WORDS.min(n)];
    while out.len() < n {
        let words = (n - out.len()).min(CHUNK_WORDS);
        let bytes = &mut buf[..4 * words];
        r.read_exact(bytes).map_err(|e| match e.kind() {
            io::ErrorKind::UnexpectedEof => LoadError::Corrupt("unexpected end of file".into()),
            _ => LoadError::Io(e),
        })?;
        out.extend(bytes.as_chunks::<4>().0.iter().map(|c| conv(*c)));
    }
    Ok(out)
}

fn put_f32s<W: Write>(w: &mut W, xs: &[f32]) -> io::Result<()> {
    for x in xs {
        w.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

fn read_bytes<R: Read>(r: &mut R, n: usize) -> Result<Vec<u8>, LoadError> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(n)
        .map_err(|_| LoadError::Corrupt(format!("cannot allocate {n} bytes")))?;
    r.take(n as u64).read_to_end(&mut buf)?;
    if buf.len() != n {
        return Err(LoadError::Corrupt("unexpected end of file".into()));
    }
    Ok(buf)
}

fn read_quantizer<R: Read>(
    r: &mut R,
    dim: usize,
    len: usize,
    version: u32,
) -> Result<Option<Quantized>, LoadError> {
    let codebook = match read_u32(r)? {
        0 => return Ok(None),
        1 => {
            let lo = read_words(r, dim, f32::from_le_bytes)?;
            let step = read_words(r, dim, f32::from_le_bytes)?;
            if !lo.iter().all(|x| x.is_finite()) || !step.iter().all(|s| s.is_finite() && *s > 0.0)
            {
                return Err(LoadError::Corrupt("invalid SQ8 scales".into()));
            }
            Codebook::Sq8 {
                lo: lo.into_boxed_slice(),
                step: step.into_boxed_slice(),
            }
        }
        kind @ (2 | 3) => {
            let subspaces = read_u64(r)?;
            if subspaces == 0 || !dim.is_multiple_of(subspaces) {
                return Err(LoadError::Corrupt("invalid PQ subspace count".into()));
            }
            let sub_dim = dim / subspaces;
            let rotation = if kind == 3 {
                let rot = read_words(r, dim * dim, f32::from_le_bytes)?;
                if !rot.iter().all(|x| x.is_finite()) {
                    return Err(LoadError::Corrupt("invalid OPQ rotation".into()));
                }
                Some(rot.into_boxed_slice())
            } else {
                None
            };
            let centroids = read_words(r, subspaces * PQ_CENTROIDS * sub_dim, f32::from_le_bytes)?;
            Codebook::Pq {
                subspaces,
                sub_dim,
                centroids: centroids.into_boxed_slice(),
                rotation,
            }
        }
        other => return Err(LoadError::Corrupt(format!("unknown quantiser {other}"))),
    };
    let code_len = len
        .checked_mul(codebook.code_len())
        .ok_or_else(|| LoadError::Corrupt("size overflow".into()))?;
    let codes = read_bytes(r, code_len)?;
    // Version 2: set to the next label once the labels are read.
    let trained_below = if version >= 3 { read_u32(r)? } else { u32::MAX };
    Ok(Some(Quantized {
        codebook: Arc::new(codebook),
        codes: codes.into_boxed_slice(),
        trained_below,
    }))
}

impl Hnsw {
    /// Writes the index in the rankd binary format.
    pub fn write_to<W: Write>(&self, w: &mut W) -> io::Result<()> {
        w.write_all(MAGIC)?;
        w.write_all(&VERSION.to_le_bytes())?;
        let metric: u32 = match self.metric {
            Metric::InnerProduct => 0,
            Metric::L2 => 1,
        };
        w.write_all(&metric.to_le_bytes())?;
        for v in [
            self.dim,
            self.len,
            self.m,
            self.ef_construction,
            self.upper.len(),
        ] {
            w.write_all(&(v as u64).to_le_bytes())?;
        }
        w.write_all(&self.entry_point.to_le_bytes())?;
        w.write_all(&(self.max_level as u32).to_le_bytes())?;
        w.write_all(&self.levels)?;
        put_u32s(w, &self.upper_offsets)?;
        put_u32s(w, &self.upper)?;
        put_u32s(w, &self.layer0)?;
        match self.vector_file() {
            None => put_f32s(w, &self.vectors)?,
            // The file holds the same little-endian rows.
            Some(file) => file.copy_rows_to(w)?,
        }
        match self.quant.as_ref() {
            None => w.write_all(&0u32.to_le_bytes())?,
            Some(q) => {
                match &*q.codebook {
                    Codebook::Sq8 { lo, step } => {
                        w.write_all(&1u32.to_le_bytes())?;
                        put_f32s(w, lo)?;
                        put_f32s(w, step)?;
                    }
                    Codebook::Pq {
                        subspaces,
                        centroids,
                        rotation,
                        ..
                    } => {
                        // Kind 3 (OPQ) adds the rotation before the centroids.
                        let kind: u32 = if rotation.is_some() { 3 } else { 2 };
                        w.write_all(&kind.to_le_bytes())?;
                        w.write_all(&(*subspaces as u64).to_le_bytes())?;
                        if let Some(r) = rotation {
                            put_f32s(w, r)?;
                        }
                        put_f32s(w, centroids)?;
                    }
                }
                w.write_all(&q.codes)?;
                w.write_all(&q.trained_below.to_le_bytes())?;
            }
        }
        match &self.labels {
            None => w.write_all(&0u32.to_le_bytes())?,
            Some(labels) => {
                w.write_all(&1u32.to_le_bytes())?;
                put_u32s(w, labels)?;
            }
        }
        Ok(())
    }

    /// Reads an index written by [`write_to`](Self::write_to) and validates it.
    pub fn read_from<R: Read>(r: &mut R) -> Result<Self, LoadError> {
        Self::read_impl(r, true)
    }

    /// Reads an index, skipping (never allocating) the f32 vectors unless
    /// `vectors`; without them the result is only fit to become a
    /// [`crate::CodeIndex`].
    pub(crate) fn read_impl<R: Read>(r: &mut R, vectors: bool) -> Result<Self, LoadError> {
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(LoadError::BadMagic);
        }
        let version = read_u32(r)?;
        if !(1..=VERSION).contains(&version) {
            return Err(LoadError::UnsupportedVersion(version));
        }
        let metric = match read_u32(r)? {
            0 => Metric::InnerProduct,
            1 => Metric::L2,
            other => return Err(LoadError::Corrupt(format!("unknown metric {other}"))),
        };
        let dim = read_u64(r)?;
        let len = read_u64(r)?;
        let m = read_u64(r)?;
        let ef_construction = read_u64(r)?;
        let upper_len = read_u64(r)?;
        let entry_point = read_u32(r)?;
        let max_level = read_u32(r)? as usize;
        if dim == 0 || m < 2 || u32::try_from(len).is_err() {
            return Err(LoadError::Corrupt("invalid header".into()));
        }
        let overflow = || LoadError::Corrupt("size overflow".into());
        let l0_len = len.checked_mul(1 + 2 * m).ok_or_else(overflow)?;
        let vec_len = len.checked_mul(dim).ok_or_else(overflow)?;

        let mut levels = Vec::new();
        levels
            .try_reserve_exact(len)
            .map_err(|_| LoadError::Corrupt("cannot allocate levels".into()))?;
        r.take(len as u64).read_to_end(&mut levels)?;
        if levels.len() != len {
            return Err(LoadError::Corrupt("unexpected end of file".into()));
        }
        let upper_offsets = read_words(r, len, u32::from_le_bytes)?;
        let upper = read_words(r, upper_len, u32::from_le_bytes)?;
        let layer0 = read_words(r, l0_len, u32::from_le_bytes)?;
        let vectors = if vectors {
            read_words(r, vec_len, f32::from_le_bytes)?
        } else {
            let bytes = vec_len.checked_mul(4).ok_or_else(overflow)? as u64;
            if io::copy(&mut r.take(bytes), &mut io::sink())? != bytes {
                return Err(LoadError::Corrupt("unexpected end of file".into()));
            }
            Vec::new()
        };
        let keep_vectors = !vectors.is_empty() || vec_len == 0;
        let (quant, labels) = if version >= 2 {
            let quant = read_quantizer(r, dim, len, version)?;
            let labels = match read_u32(r)? {
                0 => None,
                1 => Some(read_words(r, len, u32::from_le_bytes)?.into_boxed_slice()),
                other => return Err(LoadError::Corrupt(format!("unknown label flag {other}"))),
            };
            (quant, labels)
        } else {
            (None, None)
        };

        let index = Self {
            dim,
            len,
            metric,
            m,
            ef_construction,
            vectors: vectors.into_boxed_slice(),
            layer0: layer0.into_boxed_slice(),
            levels: levels.into_boxed_slice(),
            upper_offsets: upper_offsets.into_boxed_slice(),
            upper: upper.into_boxed_slice(),
            entry_point,
            max_level,
            quant,
            labels: None,
            nodes: None,
            offload: None,
        };
        // Validate the labels before deriving the reverse map from them.
        let mut index = index;
        if let Some(l) = &labels
            && (l.len() != len || l.windows(2).any(|w| w[0] >= w[1]) || l.last() == Some(&u32::MAX))
        {
            return Err(LoadError::Corrupt("invalid labels".into()));
        }
        index.set_labels(labels);
        let next = index.next_label();
        if let Some(q) = &mut index.quant {
            q.trained_below = q.trained_below.min(next);
        }
        index
            .check_invariants_impl(keep_vectors)
            .map_err(LoadError::Corrupt)?;
        Ok(index)
    }
}

#[cfg(test)]
mod tests {
    use crate::{Hnsw, HnswParams, LoadError, Metric};

    fn sample() -> Hnsw {
        let dim = 6;
        let data: Vec<f32> = (0..600 * dim)
            .map(|i| ((i * 37) % 101) as f32 / 101.0)
            .collect();
        let p = HnswParams {
            metric: Metric::L2,
            threads: 1,
            m: 6,
            ..HnswParams::default()
        };
        Hnsw::build(data, dim, &p).unwrap()
    }

    #[test]
    fn round_trip_preserves_search_results() {
        let idx = sample();
        let mut buf = Vec::new();
        idx.write_to(&mut buf).unwrap();
        let back = Hnsw::read_from(&mut buf.as_slice()).unwrap();
        for id in [0u32, 17, 599] {
            let q = idx.vector(id);
            assert_eq!(idx.search(q, 10, 50), back.search(q, 10, 50));
        }
    }

    #[test]
    fn quantized_round_trip_and_truncation() {
        use crate::Quantization;
        for q in [
            Quantization::Sq8,
            Quantization::Pq { subspaces: 3 },
            Quantization::Opq { subspaces: 3 },
        ] {
            let idx = sample().with_quantization(q).unwrap();
            let mut buf = Vec::new();
            idx.write_to(&mut buf).unwrap();
            let back = Hnsw::read_from(&mut buf.as_slice()).unwrap();
            assert_eq!(back.quantization(), q);
            for id in [0u32, 17, 599] {
                let v = idx.vector(id);
                assert_eq!(idx.search(v, 10, 50), back.search(v, 10, 50));
            }
            for cut in [1, 100, buf.len() / 2] {
                assert!(Hnsw::read_from(&mut &buf[..buf.len() - cut]).is_err());
            }
        }
    }

    #[test]
    fn codebook_age_round_trips_and_version_2_reads_as_trained_on_all() {
        use crate::{HnswParams, Quantization};
        let p = HnswParams {
            m: 6,
            metric: Metric::L2,
            threads: 1,
            ..HnswParams::default()
        };
        let base = sample().with_quantization(Quantization::Sq8).unwrap();
        let extra: Vec<f32> = base.vectors()[..40 * base.dim()]
            .iter()
            .map(|x| x * 3.0)
            .collect();
        let grown = base.extend(&extra, &p).unwrap();
        let drift = grown.quantization_drift().unwrap();
        assert_eq!(drift.new_items, 40);
        let mut buf = Vec::new();
        grown.write_to(&mut buf).unwrap();
        let back = Hnsw::read_from(&mut buf.as_slice()).unwrap();
        assert_eq!(back.quantization_drift(), Some(drift));
        // Version 2: no codebook age after the codes (the last word is the
        // label flag).
        let n = buf.len();
        buf.drain(n - 8..n - 4);
        buf[8..12].copy_from_slice(&2u32.to_le_bytes());
        let v2 = Hnsw::read_from(&mut buf.as_slice()).unwrap();
        assert_eq!(v2.quantization_drift().unwrap().new_items, 0);
    }

    #[test]
    fn reads_version_1_files() {
        let idx = sample();
        let mut buf = Vec::new();
        idx.write_to(&mut buf).unwrap();
        // A version 1 file is a version 2 file without quantiser or labels,
        // minus the trailing kind and flag words.
        buf.truncate(buf.len() - 8);
        buf[8..12].copy_from_slice(&1u32.to_le_bytes());
        let back = Hnsw::read_from(&mut buf.as_slice()).unwrap();
        let q = idx.vector(5);
        assert_eq!(idx.search(q, 10, 50), back.search(q, 10, 50));
    }

    #[test]
    fn rejects_truncated_and_garbled_files() {
        let idx = sample();
        let mut buf = Vec::new();
        idx.write_to(&mut buf).unwrap();
        let truncated = &buf[..buf.len() - 3];
        assert!(Hnsw::read_from(&mut &truncated[..]).is_err());
        let mut bad = buf.clone();
        bad[0] = b'X';
        assert!(matches!(
            Hnsw::read_from(&mut bad.as_slice()),
            Err(LoadError::BadMagic)
        ));
        // Corrupt a neighbour id in the base layer: must be caught by validation.
        let mut corrupt = buf.clone();
        let vec_bytes = idx.len() * idx.dim() * 4;
        // Layout tail: base layer, vectors, quantiser kind, label flag.
        let l0_start = buf.len() - 8 - vec_bytes - idx.len() * (1 + 2 * idx.m()) * 4;
        corrupt[l0_start + 4..l0_start + 8].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            Hnsw::read_from(&mut corrupt.as_slice()),
            Err(LoadError::Corrupt(_))
        ));
    }
}
