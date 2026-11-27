//! An index that keeps only the graph and the codes in memory.
//!
//! A quantised [`Hnsw`] keeps the f32 vectors resident beside the codes,
//! for the re-score of the beam and for construction, so codes add memory
//! instead of saving it. [`CodeIndex`] is the read-only form that drops
//! them: the graph walk runs on the codes as before, and the beam is then
//!
//! * re-scored exactly with rows read from a [`VectorFile`] on disk with
//!   positioned reads (`pread`; the workspace forbids `unsafe`, so no
//!   `mmap`), only for the best `rerank` candidates by code distance; or
//! * returned with its code distances (no f32 at all).
//!
//! What stays resident per item is the graph (about `4 * (1 + 2m)` bytes
//! plus the upper layers), the code and the label. The vector file's pages
//! that queries touch end up in the operating system's page cache, which is
//! not part of the process's resident set and is given back under memory
//! pressure; a cold read costs an SSD access instead.
//!
//! A `CodeIndex` cannot be extended, merged or compacted; those need the
//! f32 vectors and run on the [`Hnsw`] it was made from.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::distance::{Distance, InnerProductDistance, L2Distance, Metric};
use crate::quant::Quantized;
use crate::search::{Layers, SearchScratch};
use crate::{BuildError, Hnsw, LoadError, Neighbor, Quantization, walk_codes};

const MAGIC: &[u8; 8] = b"RKDVEC\0\0";
const HEADER_LEN: u64 = 24;

/// Row-major f32 vectors in a file, read one row at a time.
///
/// Format: `"RKDVEC\0\0"`, `u64` dimension, `u64` rows, then the rows as
/// little-endian f32 in node order.
#[derive(Debug)]
pub struct VectorFile {
    file: File,
    dim: usize,
    rows: usize,
    /// Rows read since opening.
    pub reads: AtomicU64,
}

impl VectorFile {
    /// Writes `vectors` (`dim` columns, row-major) to `path`.
    pub fn create(path: &Path, vectors: &[f32], dim: usize) -> io::Result<()> {
        assert!(dim > 0 && vectors.len().is_multiple_of(dim));
        let mut w = BufWriter::new(File::create(path)?);
        w.write_all(MAGIC)?;
        w.write_all(&(dim as u64).to_le_bytes())?;
        w.write_all(&((vectors.len() / dim) as u64).to_le_bytes())?;
        for x in vectors {
            w.write_all(&x.to_le_bytes())?;
        }
        w.into_inner()
            .map_err(io::IntoInnerError::into_error)?
            .sync_all()
    }

    /// Opens a file written by [`create`](Self::create), checking its header
    /// and length.
    pub fn open(path: &Path) -> io::Result<Self> {
        use std::os::unix::fs::FileExt;
        let file = File::open(path)?;
        let mut h = [0u8; HEADER_LEN as usize];
        file.read_exact_at(&mut h, 0)?;
        let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_owned());
        if &h[..8] != MAGIC {
            return Err(bad("not a rankd vector file"));
        }
        let dim = u64::from_le_bytes(h[8..16].try_into().expect("8 bytes")) as usize;
        let rows = u64::from_le_bytes(h[16..24].try_into().expect("8 bytes")) as usize;
        let expect = (dim as u64)
            .checked_mul(rows as u64)
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_add(HEADER_LEN));
        if dim == 0 || expect != Some(file.metadata()?.len()) {
            return Err(bad("vector file length does not match its header"));
        }
        Ok(Self {
            file,
            dim,
            rows,
            reads: AtomicU64::new(0),
        })
    }

    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Reads row `row` into `out` (`dim` long), using `bytes` as the read
    /// buffer.
    pub fn read_row(&self, row: usize, bytes: &mut Vec<u8>, out: &mut [f32]) -> io::Result<()> {
        use std::os::unix::fs::FileExt;
        assert!(row < self.rows && out.len() == self.dim);
        bytes.resize(self.dim * 4, 0);
        self.file
            .read_exact_at(bytes, HEADER_LEN + (row * self.dim * 4) as u64)?;
        for (o, b) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *o = f32::from_le_bytes(*b);
        }
        self.reads.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

/// Where a [`CodeIndex`] gets exact distances for the final beam.
#[derive(Debug)]
pub enum Rerank {
    /// Nowhere: results carry the code distances.
    None,
    /// From rows of this file (in node order), for the best `depth`
    /// candidates by code distance (`depth` is raised to `k`).
    File { vectors: VectorFile, depth: usize },
}

/// A read-only quantised index without the f32 vectors in memory. See the
/// module docs.
#[derive(Debug)]
pub struct CodeIndex {
    dim: usize,
    len: usize,
    metric: Metric,
    m: usize,
    layer0: Box<[u32]>,
    upper_offsets: Box<[u32]>,
    upper: Box<[u32]>,
    entry_point: u32,
    max_level: usize,
    quant: Quantized,
    labels: Option<Box<[u32]>>,
    rerank: Rerank,
}

impl Layers for CodeIndex {
    type Links<'a> = &'a [u32];

    #[inline(always)]
    fn links(&self, node: u32, level: usize) -> &[u32] {
        let (data, base) = if level == 0 {
            (&*self.layer0, node as usize * (1 + 2 * self.m))
        } else {
            let base = self.upper_offsets[node as usize] as usize + (level - 1) * (1 + self.m);
            (&*self.upper, base)
        };
        let count = data[base] as usize;
        &data[base + 1..base + 1 + count]
    }
}

/// Bytes the parts of a [`CodeIndex`] keep in memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CodeIndexBytes {
    pub graph: usize,
    pub codes: usize,
    pub codebook: usize,
    pub labels: usize,
}

impl CodeIndexBytes {
    #[must_use]
    pub fn total(&self) -> usize {
        self.graph + self.codes + self.codebook + self.labels
    }
}

impl Hnsw {
    /// Writes the vectors, in node order, as a [`VectorFile`] for
    /// [`CodeIndex`] re-scoring.
    pub fn write_vector_file(&self, path: &Path) -> io::Result<()> {
        VectorFile::create(path, &self.vectors, self.dim)
    }

    /// This index without its f32 vectors (they are freed): the graph, the
    /// codes and the labels, searched on the codes and re-scored through
    /// `rerank`. Fails without quantisation, or if a rerank file does not
    /// match the index's size.
    pub fn into_code_index(self, rerank: Rerank) -> Result<CodeIndex, BuildError> {
        let Some(quant) = self.quant else {
            return Err(BuildError::InvalidParam(
                "a code index needs a quantised index",
            ));
        };
        if let Rerank::File { vectors, .. } = &rerank
            && (vectors.dim() != self.dim || vectors.rows() != self.len)
        {
            return Err(BuildError::InvalidParam(
                "the vector file does not match the index",
            ));
        }
        Ok(CodeIndex {
            dim: self.dim,
            len: self.len,
            metric: self.metric,
            m: self.m,
            layer0: self.layer0,
            upper_offsets: self.upper_offsets,
            upper: self.upper,
            entry_point: self.entry_point,
            max_level: self.max_level,
            quant,
            labels: self.labels,
            rerank,
        })
    }
}

impl CodeIndex {
    /// Reads an index written by [`Hnsw::write_to`] straight into a code
    /// index: the f32 vectors in the file are skipped, never allocated. The
    /// file must hold a quantised index; the structure is validated as for
    /// [`Hnsw::read_from`].
    pub fn read_from<R: io::Read>(r: &mut R, rerank: Rerank) -> Result<Self, LoadError> {
        let index = Hnsw::read_impl(r, false)?;
        index
            .into_code_index(rerank)
            .map_err(|e| LoadError::Corrupt(e.to_string()))
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[must_use]
    pub fn quantization(&self) -> Quantization {
        self.quant.codebook.kind()
    }

    #[must_use]
    pub fn rerank(&self) -> &Rerank {
        &self.rerank
    }

    /// What it keeps in memory.
    #[must_use]
    pub fn resident_bytes(&self) -> CodeIndexBytes {
        CodeIndexBytes {
            graph: 4 * (self.layer0.len() + self.upper_offsets.len() + self.upper.len()),
            codes: self.quant.codes.len(),
            codebook: self.quant.codebook.bytes(),
            labels: self.labels.as_ref().map_or(0, |l| 4 * l.len()),
        }
    }

    /// The `k` approximate nearest neighbours of `query` (labels), closest
    /// first. Distances are exact for re-scored results and code distances
    /// otherwise.
    ///
    /// # Panics
    /// Panics if `query.len() != self.dim()`.
    pub fn search(&self, query: &[f32], k: usize, ef: usize) -> io::Result<Vec<Neighbor>> {
        let mut out = Vec::with_capacity(k);
        let mut scratch = CodeSearchScratch::default();
        self.search_with(query, k, ef, &mut scratch, &mut out)?;
        Ok(out)
    }

    /// Allocation-free search (once `scratch` has grown).
    ///
    /// # Panics
    /// Panics if `query.len() != self.dim()`.
    pub fn search_with(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
        scratch: &mut CodeSearchScratch,
        out: &mut Vec<Neighbor>,
    ) -> io::Result<()> {
        let depth = match &self.rerank {
            Rerank::File { depth, .. } => *depth,
            Rerank::None => 0,
        };
        self.search_with_depth(query, k, ef, depth, scratch, out)
    }

    /// [`search_with`](Self::search_with), re-scoring the best `depth`
    /// candidates (at least `k`) instead of the configured number. Without
    /// a vector file, `depth` is ignored.
    ///
    /// # Panics
    /// Panics if `query.len() != self.dim()`.
    pub fn search_with_depth(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
        depth: usize,
        scratch: &mut CodeSearchScratch,
        out: &mut Vec<Neighbor>,
    ) -> io::Result<()> {
        assert_eq!(query.len(), self.dim, "query dimension mismatch");
        out.clear();
        if self.len == 0 || k == 0 {
            return Ok(());
        }
        let ef = ef.max(k);
        let s = &mut scratch.search;
        walk_codes(
            self,
            self.entry_point,
            self.max_level,
            &self.quant,
            self.metric,
            query,
            ef,
            &|_| true,
            s,
        );
        out.extend(s.results.drain().map(|c| Neighbor {
            id: c.id,
            distance: c.dist,
        }));
        let by_distance =
            |a: &Neighbor, b: &Neighbor| a.distance.total_cmp(&b.distance).then(a.id.cmp(&b.id));
        out.sort_unstable_by(by_distance);
        if let Rerank::File { vectors, .. } = &self.rerank {
            out.truncate(depth.max(k));
            scratch.row.resize(self.dim, 0.0);
            for n in out.iter_mut() {
                vectors.read_row(n.id as usize, &mut scratch.bytes, &mut scratch.row)?;
                n.distance = match self.metric {
                    Metric::InnerProduct => InnerProductDistance::eval(query, &scratch.row),
                    Metric::L2 => L2Distance::eval(query, &scratch.row),
                };
            }
            out.sort_unstable_by(by_distance);
        }
        out.truncate(k);
        if let Some(labels) = &self.labels {
            for n in out.iter_mut() {
                n.id = labels[n.id as usize];
            }
        }
        Ok(())
    }
}

/// Per-thread buffers for [`CodeIndex::search_with`].
#[derive(Debug, Default)]
pub struct CodeSearchScratch {
    search: SearchScratch,
    bytes: Vec<u8>,
    row: Vec<f32>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;
    use crate::{HnswParams, normalize};

    fn data(n: usize, dim: usize) -> Vec<f32> {
        let mut r = SplitMix64::new(11);
        let mut v: Vec<f32> = (0..n * dim).map(|_| r.next_f64() as f32 - 0.5).collect();
        for row in v.chunks_exact_mut(dim) {
            normalize(row);
        }
        v
    }

    fn temp(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("rankd-hnsw-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("vectors")
    }

    /// With the whole beam re-scored from the file, results equal the
    /// resident quantised index's, labels and exact distances included;
    /// after compaction too (labels no longer the node numbers).
    #[test]
    fn file_rerank_matches_the_resident_index() {
        let dim = 16;
        let params = HnswParams {
            metric: Metric::InnerProduct,
            ..HnswParams::default()
        };
        for quant in [Quantization::Sq8, Quantization::Pq { subspaces: 4 }] {
            let built = Hnsw::build(data(2_000, dim), dim, &params)
                .unwrap()
                .with_quantization(quant)
                .unwrap();
            let compacted = built.compact(|id| id % 7 == 0, &params);
            for index in [built, compacted] {
                let path = temp(&format!("rerank-{}", index.len()));
                index.write_vector_file(&path).unwrap();
                let queries = data(50, dim);
                let resident: Vec<_> = queries
                    .chunks_exact(dim)
                    .map(|q| index.search(q, 10, 40))
                    .collect();
                let codes = index
                    .clone()
                    .into_code_index(Rerank::File {
                        vectors: VectorFile::open(&path).unwrap(),
                        depth: usize::MAX,
                    })
                    .unwrap();
                for (q, want) in queries.chunks_exact(dim).zip(&resident) {
                    assert_eq!(&codes.search(q, 10, 40).unwrap(), want);
                }
                let Rerank::File { vectors, .. } = codes.rerank() else {
                    unreachable!()
                };
                assert_eq!(vectors.reads.load(Ordering::Relaxed), 50 * 40);
                // Code distances only: same candidates, approximate order.
                let bare = index.clone().into_code_index(Rerank::None).unwrap();
                let mut total = 0.0;
                for (q, want) in queries.chunks_exact(dim).zip(&resident) {
                    let got = bare.search(q, 10, 40).unwrap();
                    assert_eq!(got.len(), 10);
                    // Code distances are not comparable with exact ones,
                    // so compare ids.
                    let hits = got
                        .iter()
                        .filter(|n| want.iter().any(|w| w.id == n.id))
                        .count();
                    total += hits as f64 / 10.0;
                }
                assert!(total / 50.0 > 0.5, "{quant:?}: {}", total / 50.0);
                assert!(
                    bare.resident_bytes().total()
                        < index.stats().graph_bytes + index.stats().code_bytes + 64 * 1024
                );
                std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
            }
        }
    }

    /// Loading straight from an index file gives the same results as
    /// converting the loaded index, and refuses unquantised or corrupt files.
    #[test]
    fn read_from_skips_the_vectors() {
        let dim = 16;
        let params = HnswParams::default();
        let index = Hnsw::build(data(1_000, dim), dim, &params)
            .unwrap()
            .with_quantization(Quantization::Sq8)
            .unwrap();
        let mut bytes = Vec::new();
        index.write_to(&mut bytes).unwrap();
        let loaded = CodeIndex::read_from(&mut &bytes[..], Rerank::None).unwrap();
        let converted = index.clone().into_code_index(Rerank::None).unwrap();
        assert_eq!(loaded.resident_bytes(), converted.resident_bytes());
        for q in data(20, dim).chunks_exact(dim) {
            assert_eq!(
                loaded.search(q, 10, 32).unwrap(),
                converted.search(q, 10, 32).unwrap()
            );
        }
        assert!(CodeIndex::read_from(&mut &bytes[..bytes.len() - 3], Rerank::None).is_err());
        let mut plain = Vec::new();
        index
            .with_quantization(Quantization::None)
            .unwrap()
            .write_to(&mut plain)
            .unwrap();
        assert!(CodeIndex::read_from(&mut &plain[..], Rerank::None).is_err());
    }

    #[test]
    fn mismatched_files_and_unquantised_indexes_are_refused() {
        let dim = 8;
        let params = HnswParams::default();
        let plain = Hnsw::build(data(300, dim), dim, &params).unwrap();
        assert!(plain.clone().into_code_index(Rerank::None).is_err());
        let path = temp("mismatch");
        VectorFile::create(&path, &data(10, dim), dim).unwrap();
        let q = plain.with_quantization(Quantization::Sq8).unwrap();
        assert!(
            q.into_code_index(Rerank::File {
                vectors: VectorFile::open(&path).unwrap(),
                depth: 10,
            })
            .is_err()
        );
        // A truncated file is refused at open.
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
        assert!(VectorFile::open(&path).is_err());
        std::fs::write(&path, b"not a vector file at all, no").unwrap();
        assert!(VectorFile::open(&path).is_err());
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}
