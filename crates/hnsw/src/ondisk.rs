//! Indexes that keep the f32 vectors in a file instead of in memory.
//!
//! A quantised [`Hnsw`] keeps the f32 vectors resident beside the codes,
//! for the re-score of the beam and for construction, so codes add memory
//! instead of saving it. Two ways to drop them:
//!
//! * [`Hnsw::offload_vectors`] moves them to a [`VectorFile`]: the index
//!   still walks on its codes and re-scores the whole beam exactly, with
//!   rows read from the file by positioned reads (`pread`; the workspace
//!   forbids `unsafe`, so no `mmap`). It can be written out
//!   ([`Hnsw::write_to`] streams the rows from the file), and
//!   [`Hnsw::with_vectors_loaded`] gives back a resident copy for the
//!   operations that need every vector (extension, compaction, retraining
//!   the codebook). The serving engine uses this form.
//! * [`CodeIndex`] is a read-only form that re-scores only the best
//!   `rerank` candidates by code distance, or none at all.
//!
//! What stays resident per item is the graph (about `4 * (1 + 2m)` bytes
//! plus the upper layers), the code and the label. The vector file's pages
//! that queries touch end up in the operating system's page cache, which is
//! not part of the process's resident set and is given back under memory
//! pressure; a cold read costs an SSD access instead.

use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::distance::{Distance, InnerProductDistance, L2Distance, Metric};
use crate::quant::Quantized;
use crate::search::{Layers, SearchScratch};
use crate::{BuildError, Hnsw, LoadError, Neighbor, Quantization, walk_codes};

const MAGIC: &[u8; 8] = b"RKDVEC\0\0";
const HEADER_LEN: u64 = 24;

/// Reads exactly `buf.len()` bytes at `offset`, without moving a file
/// cursor (so concurrent readers need no lock).
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
    }
    #[cfg(windows)]
    {
        let (mut buf, mut offset) = (buf, offset);
        while !buf.is_empty() {
            match std::os::windows::fs::FileExt::seek_read(file, buf, offset) {
                Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
                Ok(n) => {
                    buf = &mut buf[n..];
                    offset += n as u64;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
    // No positional reads elsewhere (wasm32 has no files at all): an
    // offloaded index cannot be used there, every other feature can.
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, buf, offset);
        Err(io::ErrorKind::Unsupported.into())
    }
}

/// Distinguishes temporary vector files within one process.
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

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
    /// Reads that failed (a search then keeps the code distance).
    pub read_errors: AtomicU64,
}

fn write_header_and_rows<W: Write>(w: &mut W, vectors: &[f32], dim: usize) -> io::Result<()> {
    w.write_all(MAGIC)?;
    w.write_all(&(dim as u64).to_le_bytes())?;
    w.write_all(&((vectors.len() / dim) as u64).to_le_bytes())?;
    for x in vectors {
        w.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

impl VectorFile {
    /// Writes `vectors` (`dim` columns, row-major) to `path`.
    pub fn create(path: &Path, vectors: &[f32], dim: usize) -> io::Result<()> {
        assert!(dim > 0 && vectors.len().is_multiple_of(dim));
        let mut w = BufWriter::new(File::create(path)?);
        write_header_and_rows(&mut w, vectors, dim)?;
        w.into_inner()
            .map_err(io::IntoInnerError::into_error)?
            .sync_all()
    }

    /// Writes `vectors` to a new file in `dir` and opens it; on Unix the
    /// file is unlinked as soon as it is created, so it lives exactly as
    /// long as the returned value keeps it open; only a crash between the
    /// `open` and the unlink leaves it behind (`rankd serve` removes such
    /// files at start-up; the name carries the process id). Not flushed to stable storage: it is a
    /// cache of data held elsewhere (a snapshot or the artifacts).
    pub fn create_temporary(dir: &Path, vectors: &[f32], dim: usize) -> io::Result<Self> {
        assert!(dim > 0 && vectors.len().is_multiple_of(dim));
        let path = dir.join(format!(
            ".rankd-vectors-{}-{}",
            std::process::id(),
            TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)?;
        // Unlinked before anything is written, so that a crash in the middle
        // of the write leaves nothing behind.
        #[cfg(unix)]
        std::fs::remove_file(&path)?;
        let mut w = BufWriter::with_capacity(1 << 20, &file);
        write_header_and_rows(&mut w, vectors, dim)?;
        w.flush()?;
        drop(w);
        Self::from_file(file)
    }

    /// Opens a file written by [`create`](Self::create), checking its header
    /// and length.
    pub fn open(path: &Path) -> io::Result<Self> {
        Self::from_file(File::open(path)?)
    }

    /// [`open`](Self::open) on a file that is already open (for example
    /// with caching options set on it).
    pub fn from_file(file: File) -> io::Result<Self> {
        let mut h = [0u8; HEADER_LEN as usize];
        read_exact_at(&file, &mut h, 0)?;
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
            read_errors: AtomicU64::new(0),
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

    /// The open file (to set caching options on it, for instance).
    #[must_use]
    pub fn file(&self) -> &File {
        &self.file
    }

    /// Bytes of row data (the file without its header).
    #[must_use]
    pub fn data_bytes(&self) -> u64 {
        (self.rows * self.dim * 4) as u64
    }

    /// Reads row `row` into `out` (`dim` long), using `bytes` as the read
    /// buffer.
    pub fn read_row(&self, row: usize, bytes: &mut Vec<u8>, out: &mut [f32]) -> io::Result<()> {
        assert!(row < self.rows && out.len() == self.dim);
        bytes.resize(self.dim * 4, 0);
        let result = read_exact_at(&self.file, bytes, HEADER_LEN + (row * self.dim * 4) as u64);
        if let Err(e) = result {
            self.read_errors.fetch_add(1, Ordering::Relaxed);
            return Err(e);
        }
        for (o, b) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *o = f32::from_le_bytes(*b);
        }
        self.reads.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Copies the row data (little-endian f32, row-major) to `w`, in large
    /// sequential reads.
    pub fn copy_rows_to<W: Write + ?Sized>(&self, w: &mut W) -> io::Result<()> {
        let mut buf = vec![0u8; 1 << 20];
        let (mut at, end) = (HEADER_LEN, HEADER_LEN + self.data_bytes());
        while at < end {
            let n = buf.len().min((end - at) as usize);
            read_exact_at(&self.file, &mut buf[..n], at)?;
            w.write_all(&buf[..n])?;
            at += n as u64;
        }
        Ok(())
    }

    /// Every row, read into memory.
    pub fn read_all(&self) -> io::Result<Vec<f32>> {
        let mut bytes = Vec::with_capacity(self.data_bytes() as usize);
        self.copy_rows_to(&mut bytes)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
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
    ///
    /// # Panics
    /// Panics if the vectors are offloaded (use their file).
    pub fn write_vector_file(&self, path: &Path) -> io::Result<()> {
        assert!(!self.is_offloaded(), "the vectors are already in a file");
        VectorFile::create(path, &self.vectors, self.dim)
    }

    /// This index with its f32 vectors freed and read from `file` (which
    /// must hold them in node order) whenever they are needed: the graph
    /// walk runs on the codes and the whole beam is re-scored with rows
    /// read from the file, so results are the same as with the vectors in
    /// memory. Fails without quantisation or if the file does not match.
    /// Already offloaded: the file is replaced.
    pub fn offload_vectors(mut self, file: VectorFile) -> Result<Self, BuildError> {
        if self.quant.is_none() {
            return Err(BuildError::InvalidParam(
                "offloading the vectors needs a quantised index",
            ));
        }
        if file.dim() != self.dim || file.rows() != self.len {
            return Err(BuildError::InvalidParam(
                "the vector file does not match the index",
            ));
        }
        self.vectors = Box::default();
        self.offload = Some(Arc::new(file));
        Ok(self)
    }

    /// [`offload_vectors`](Self::offload_vectors) to a new temporary file
    /// in `dir` (see [`VectorFile::create_temporary`]).
    pub fn offload_to_dir(self, dir: &Path) -> Result<Self, BuildError> {
        if self.is_offloaded() {
            return Ok(self);
        }
        let file = VectorFile::create_temporary(dir, &self.vectors, self.dim)
            .map_err(|e| BuildError::Io(e.to_string()))?;
        self.offload_vectors(file)
    }

    /// Whether the f32 vectors are in a file rather than in memory.
    #[must_use]
    pub fn is_offloaded(&self) -> bool {
        self.offload.is_some()
    }

    /// The file holding the vectors, if they are offloaded.
    #[must_use]
    pub fn vector_file(&self) -> Option<&Arc<VectorFile>> {
        self.offload.as_ref()
    }

    /// A copy with every vector in memory (read from the file if they are
    /// offloaded; a plain clone otherwise).
    pub fn with_vectors_loaded(&self) -> io::Result<Self> {
        let Some(file) = &self.offload else {
            return Ok(self.clone());
        };
        let vectors = file.read_all()?.into_boxed_slice();
        Ok(Self {
            vectors,
            offload: None,
            ..self.clone()
        })
    }

    /// Copies the vector labelled `label` into `out`, from memory or from
    /// the file; `bytes` is the read buffer. `Ok(false)` if no node carries
    /// the label.
    pub fn read_vector(
        &self,
        label: u32,
        bytes: &mut Vec<u8>,
        out: &mut [f32],
    ) -> io::Result<bool> {
        let Some(node) = self.node(label) else {
            return Ok(false);
        };
        match &self.offload {
            Some(file) => file.read_row(node as usize, bytes, out)?,
            None => out.copy_from_slice(self.view().get(node)),
        }
        Ok(true)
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

    /// An index with its vectors offloaded to a temporary file answers
    /// exactly as with them in memory, writes the same bytes, merges
    /// (inserts and deletes) to the same graph, and refuses what needs
    /// resident vectors.
    #[test]
    fn offloaded_vectors_behave_like_resident_ones() {
        use crate::Segments;
        let dim = 16;
        let dir = temp("offload").parent().unwrap().to_owned();
        let params = HnswParams {
            metric: Metric::InnerProduct,
            threads: 1,
            ..HnswParams::default()
        };
        let resident = Hnsw::build(data(1_500, dim), dim, &params)
            .unwrap()
            .with_quantization(Quantization::Sq8)
            .unwrap();
        let off = resident.clone().offload_to_dir(&dir).unwrap();
        // The temporary file is already unlinked.
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        assert!(off.is_offloaded() && off.vectors().is_empty());
        assert_eq!(off.stats().vector_bytes, 0);
        assert_eq!(off.stats().offloaded_vector_bytes, 1_500 * dim * 4);
        off.check_invariants().unwrap();
        let queries = data(40, dim);
        for q in queries.chunks_exact(dim) {
            assert_eq!(off.search(q, 10, 32), resident.search(q, 10, 32));
            assert_eq!(off.exact_search(q, 5), resident.exact_search(q, 5));
        }
        // The re-score's rows are kept for the caller, by label.
        let mut scratch = SearchScratch::default();
        let mut hits = Vec::new();
        let compacted = off
            .with_vectors_loaded()
            .unwrap()
            .compact(|id| id % 3 == 0, &params)
            .offload_to_dir(&dir)
            .unwrap();
        compacted.search_with(&queries[..dim], 10, 32, &|_| true, &mut scratch, &mut hits);
        for h in &hits {
            assert_eq!(scratch.rescored_row(h.id).unwrap(), resident.vector(h.id));
        }
        assert!(scratch.rescored_row(0).is_none(), "deleted, never read");
        resident.search_with(&queries[..dim], 10, 32, &|_| true, &mut scratch, &mut hits);
        assert!(
            scratch.rescored_row(hits[0].id).is_none(),
            "resident: nothing read"
        );
        let reads = off.vector_file().unwrap().reads.load(Ordering::Relaxed);
        assert!(reads >= 40 * 32, "{reads}");
        let (mut bytes, mut row) = (Vec::new(), vec![0.0; dim]);
        assert!(off.read_vector(7, &mut bytes, &mut row).unwrap());
        assert_eq!(&row[..], resident.vector(7));
        assert!(!off.read_vector(1_500, &mut bytes, &mut row).unwrap());
        assert_eq!(off.quantization_drift(), resident.quantization_drift());

        let (mut a, mut b) = (Vec::new(), Vec::new());
        resident.write_to(&mut a).unwrap();
        off.write_to(&mut b).unwrap();
        assert!(a == b, "offloaded index serialises differently");
        assert_eq!(
            off.with_vectors_loaded().unwrap().vectors(),
            resident.vectors()
        );

        // Needs the vectors in memory: refused, not silently wrong.
        assert!(off.extend(&data(3, dim), &params).is_err());
        assert!(off.clone().retrain_quantization(1).is_err());
        assert!(off.clone().with_quantization(Quantization::None).is_err());
        assert!(off.clone().into_code_index(Rerank::None).is_ok());

        // A merge of an offloaded graph loads the vectors for the merge and
        // builds the same graph as one from the resident index.
        let mk = |base: Hnsw| {
            let mut s = Segments::new(std::sync::Arc::new(base));
            s = s.appended(&data(60, dim)[..]).unwrap();
            for id in [3, 99, 1_000, 1_510] {
                s = s.delete(id).unwrap();
            }
            let merged = s.merge(&params).unwrap();
            assert!(!merged.index.is_offloaded());
            s.rebase(merged)
        };
        let (m1, m2) = (mk(resident.clone()), mk(off.clone()));
        for q in queries.chunks_exact(dim) {
            assert_eq!(m1.search(q, 10, 32), m2.search(q, 10, 32));
        }
        // Offloading the merged graph again keeps its answers.
        let again = Segments::new(std::sync::Arc::new(
            (**m2.base()).clone().offload_to_dir(&dir).unwrap(),
        ));
        for q in queries.chunks_exact(dim) {
            assert_eq!(again.search(q, 10, 32), m2.search(q, 10, 32));
        }
        let mut out = vec![0.0; dim];
        assert!(again.read_vector(1_501, &mut bytes, &mut out).unwrap());
        assert_eq!(&out[..], m1.vector(1_501));
        // Unquantised indexes cannot offload their vectors.
        let plain = Hnsw::build(data(100, dim), dim, &params).unwrap();
        assert!(plain.offload_to_dir(&dir).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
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
