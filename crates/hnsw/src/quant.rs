//! Compressed vectors for the graph walk.
//!
//! A quantised index keeps two copies of every vector: the f32 original and
//! a compact code. The graph walk (greedy descent and the base-layer beam)
//! computes distances on the codes only; the `ef` nodes left in the beam are
//! then re-scored with the f32 vectors and the best `k` returned, so the
//! distances a caller sees are always exact. Construction, repair and merges
//! use the f32 vectors, so the graph is the same whatever the quantisation.
//!
//! Two codecs:
//!
//! * **SQ8**: per-dimension affine scalar quantisation to one byte,
//!   `x ≈ lo[d] + step[d] * c`, with `lo` and `step` from the per-dimension
//!   range of the data the index was built on (values outside it, from later
//!   inserts, are clamped). Distances are asymmetric: the query stays f32
//!   and is folded into per-dimension weights once per query, so the kernel
//!   is a multiply-add over `u8 -> f32` conversions (see
//!   [`crate::distance::dot_u8`]).
//! * **PQ**: product quantisation (Jégou et al., 2011). The vector is split
//!   into `subspaces` contiguous slices, each replaced by the index of the
//!   nearest of 256 centroids learned by k-means on that slice, so a code is
//!   `subspaces` bytes. Distances use asymmetric lookup tables: one table of
//!   256 partial distances per subspace is computed per query, and a node's
//!   distance is the sum of `subspaces` table lookups.
//! * **OPQ**: PQ after a learned orthogonal rotation `R` (Ge et al., 2013,
//!   the non-parametric variant): alternately train PQ on `R x` and set `R`
//!   to the rotation that best maps the vectors onto their reconstructions
//!   (orthogonal Procrustes, solved as the polar factor of `sum y x^T` by
//!   Newton-Schulz iteration). Since `R` is orthogonal, inner products and
//!   L2 distances are unchanged by it, so a query is rotated once and then
//!   scored with ordinary PQ tables.

use std::sync::Arc;

use crate::BuildError;
use crate::distance::{Metric, dot, dot_u8, l2_squared, l2_u8};
use crate::rng::SplitMix64;
use crate::search::QueryDistance;

/// How the vectors searched by the graph walk are stored.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Quantization {
    /// Full-precision f32 (4 bytes per dimension).
    #[default]
    None,
    /// One byte per dimension, per-dimension affine scale.
    Sq8,
    /// `subspaces` bytes per vector; `dim` must be a multiple of `subspaces`.
    Pq { subspaces: usize },
    /// PQ after a learned rotation; same code size as `Pq`.
    Opq { subspaces: usize },
}

impl Quantization {
    /// Bytes of code per vector of `dim` dimensions (0 for `None`).
    #[must_use]
    pub fn code_len(self, dim: usize) -> usize {
        match self {
            Self::None => 0,
            Self::Sq8 => dim,
            Self::Pq { subspaces } | Self::Opq { subspaces } => subspaces,
        }
    }
}

/// Centroids per PQ subspace; codes are one byte.
pub(crate) const PQ_CENTROIDS: usize = 256;
/// Most vectors k-means sees per subspace.
const PQ_TRAIN_SAMPLE: usize = 32_768;
const PQ_ITERATIONS: usize = 20;
/// Alternations of PQ training and rotation update for OPQ.
const OPQ_ROUNDS: usize = 8;

/// Parameters learned from the data at build time.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Codebook {
    Sq8 {
        lo: Box<[f32]>,
        step: Box<[f32]>,
    },
    Pq {
        subspaces: usize,
        sub_dim: usize,
        /// `[subspace][centroid][sub_dim]`, row-major.
        centroids: Box<[f32]>,
        /// OPQ: `dim x dim` orthogonal matrix, row-major; vectors are
        /// encoded and queries scored as `R x`.
        rotation: Option<Box<[f32]>>,
    },
}

/// `R x` for a row-major `dim x dim` matrix.
pub(crate) fn rotate(r: &[f32], x: &[f32], out: &mut Vec<f32>) {
    out.clear();
    out.extend(r.chunks_exact(x.len()).map(|row| dot(row, x)));
}

/// The codebook plus one code per vector.
#[derive(Clone, Debug)]
pub(crate) struct Quantized {
    pub codebook: Arc<Codebook>,
    /// `len * code_len` bytes, row-major.
    pub codes: Box<[u8]>,
    /// Nodes labelled below this were in the data the codebook was learned
    /// from; later ones were only encoded with it.
    pub trained_below: u32,
}

/// How well an index's codebook fits the vectors added after it was
/// learned, measured by squared quantisation error `|v - decode(code(v))|^2`
/// (see [`crate::Hnsw::quantization_drift`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuantizationDrift {
    /// Mean error over (a sample of) the vectors it was learned from.
    pub trained_error: f32,
    /// Mean error over (a sample of) the vectors added since.
    pub new_error: f32,
    /// Vectors added since it was learned.
    pub new_items: usize,
}

impl QuantizationDrift {
    /// `new_error / trained_error`: 1 when the new vectors are encoded as
    /// well as the old, larger as the data drifts away from the codebook.
    #[must_use]
    pub fn ratio(&self) -> f32 {
        if self.new_items == 0 {
            return 1.0;
        }
        self.new_error / self.trained_error.max(f32::MIN_POSITIVE)
    }
}

impl Codebook {
    /// Learns a codebook for `kind` from `data` (`dim`-dimensional rows).
    /// Returns `None` for [`Quantization::None`].
    pub fn train(
        kind: Quantization,
        data: &[f32],
        dim: usize,
        seed: u64,
        threads: usize,
    ) -> Result<Option<Self>, BuildError> {
        match kind {
            Quantization::None => Ok(None),
            Quantization::Sq8 => Ok(Some(Self::train_sq8(data, dim))),
            Quantization::Pq { subspaces } | Quantization::Opq { subspaces } => {
                if subspaces == 0 || !dim.is_multiple_of(subspaces) {
                    return Err(BuildError::InvalidParam(
                        "PQ subspaces must be positive and divide the dimension",
                    ));
                }
                if matches!(kind, Quantization::Opq { .. }) {
                    return Ok(Some(Self::train_opq(data, dim, subspaces, seed, threads)));
                }
                Ok(Some(Self::train_pq(data, dim, subspaces, seed, threads)))
            }
        }
    }

    /// OPQ: alternate PQ training on the rotated sample and the Procrustes
    /// update of the rotation, starting from the identity.
    fn train_opq(data: &[f32], dim: usize, subspaces: usize, seed: u64, threads: usize) -> Self {
        let n = data.len() / dim;
        let mut rng = SplitMix64::new(seed ^ 0x4F50_515F_524F_5441);
        let sample: Vec<f32> = if n <= PQ_TRAIN_SAMPLE {
            data.to_vec()
        } else {
            (0..PQ_TRAIN_SAMPLE)
                .flat_map(|_| {
                    let i = (rng.next_u64() % n as u64) as usize;
                    data[i * dim..(i + 1) * dim].iter().copied()
                })
                .collect()
        };
        let mut r: Vec<f32> = (0..dim * dim)
            .map(|i| if i / dim == i % dim { 1.0 } else { 0.0 })
            .collect();
        let mut rotated = vec![0.0f32; sample.len()];
        let mut buf = Vec::with_capacity(dim);
        let rotate_all = |r: &[f32], rotated: &mut [f32], buf: &mut Vec<f32>| {
            for (x, out) in sample.chunks_exact(dim).zip(rotated.chunks_exact_mut(dim)) {
                rotate(r, x, buf);
                out.copy_from_slice(buf);
            }
        };
        for round in 0..OPQ_ROUNDS {
            rotate_all(&r, &mut rotated, &mut buf);
            let pq = Self::train_pq(
                &rotated,
                dim,
                subspaces,
                seed.wrapping_add(round as u64),
                threads,
            );
            // M = sum_i y_i x_i^T, with y_i the reconstruction of R x_i.
            let mut m = vec![0.0f64; dim * dim];
            let mut code = vec![0u8; subspaces];
            let mut y = Vec::with_capacity(dim);
            for (x, xr) in sample.chunks_exact(dim).zip(rotated.chunks_exact(dim)) {
                pq.encode(xr, &mut code);
                pq.decode(&code, &mut y);
                for (row, &yi) in m.chunks_exact_mut(dim).zip(&y) {
                    for (mij, &xj) in row.iter_mut().zip(x) {
                        *mij += f64::from(yi) * f64::from(xj);
                    }
                }
            }
            if let Some(next) = polar(&m, dim) {
                r = next.iter().map(|&v| v as f32).collect();
            } else {
                break;
            }
        }
        rotate_all(&r, &mut rotated, &mut buf);
        let Self::Pq {
            sub_dim, centroids, ..
        } = Self::train_pq(
            &rotated,
            dim,
            subspaces,
            seed.wrapping_add(OPQ_ROUNDS as u64),
            threads,
        )
        else {
            unreachable!("train_pq returns PQ")
        };
        Self::Pq {
            subspaces,
            sub_dim,
            centroids,
            rotation: Some(r.into_boxed_slice()),
        }
    }

    fn train_sq8(data: &[f32], dim: usize) -> Self {
        let mut lo = vec![f32::INFINITY; dim];
        let mut hi = vec![f32::NEG_INFINITY; dim];
        for v in data.chunks_exact(dim) {
            for ((l, h), &x) in lo.iter_mut().zip(&mut hi).zip(v) {
                *l = l.min(x);
                *h = h.max(x);
            }
        }
        let step = lo
            .iter_mut()
            .zip(&hi)
            .map(|(l, &h)| {
                if !l.is_finite() {
                    // No data: any finite range will do.
                    *l = 0.0;
                    return 1.0;
                }
                let s = (h - *l) / 255.0;
                if s > 0.0 { s } else { 1.0 }
            })
            .collect::<Vec<f32>>();
        Self::Sq8 {
            lo: lo.into_boxed_slice(),
            step: step.into_boxed_slice(),
        }
    }

    fn train_pq(data: &[f32], dim: usize, subspaces: usize, seed: u64, threads: usize) -> Self {
        let sub_dim = dim / subspaces;
        let n = data.len() / dim;
        // A fixed random sample, shared by all subspaces.
        let mut rng = SplitMix64::new(seed ^ 0x5051_5F54_5241_494E);
        let sample: Vec<usize> = if n <= PQ_TRAIN_SAMPLE {
            (0..n).collect()
        } else {
            (0..PQ_TRAIN_SAMPLE)
                .map(|_| (rng.next_u64() % n as u64) as usize)
                .collect()
        };
        let mut centroids = vec![0.0f32; subspaces * PQ_CENTROIDS * sub_dim];
        let threads = threads.clamp(1, subspaces);
        let per = subspaces.div_ceil(threads);
        std::thread::scope(|s| {
            for (t, block) in centroids
                .chunks_mut(per * PQ_CENTROIDS * sub_dim)
                .enumerate()
            {
                let sample = &sample;
                s.spawn(move || {
                    for (j, out) in block.chunks_exact_mut(PQ_CENTROIDS * sub_dim).enumerate() {
                        let sub = t * per + j;
                        let points: Vec<f32> = sample
                            .iter()
                            .flat_map(|&i| {
                                let start = i * dim + sub * sub_dim;
                                data[start..start + sub_dim].iter().copied()
                            })
                            .collect();
                        kmeans(&points, sub_dim, out, seed.wrapping_add(sub as u64));
                    }
                });
            }
        });
        Self::Pq {
            subspaces,
            sub_dim,
            centroids: centroids.into_boxed_slice(),
            rotation: None,
        }
    }

    pub fn kind(&self) -> Quantization {
        match self {
            Self::Sq8 { .. } => Quantization::Sq8,
            Self::Pq {
                subspaces,
                rotation: None,
                ..
            } => Quantization::Pq {
                subspaces: *subspaces,
            },
            Self::Pq { subspaces, .. } => Quantization::Opq {
                subspaces: *subspaces,
            },
        }
    }

    /// Bytes of code per vector.
    pub fn code_len(&self) -> usize {
        match self {
            Self::Sq8 { lo, .. } => lo.len(),
            Self::Pq { subspaces, .. } => *subspaces,
        }
    }

    /// Memory held by the codebook itself.
    pub fn bytes(&self) -> usize {
        match self {
            Self::Sq8 { lo, step } => 4 * (lo.len() + step.len()),
            Self::Pq {
                centroids,
                rotation,
                ..
            } => 4 * (centroids.len() + rotation.as_ref().map_or(0, |r| r.len())),
        }
    }

    /// Writes the code of `v` to `out` (`code_len()` bytes).
    pub fn encode(&self, v: &[f32], out: &mut [u8]) {
        match self {
            Self::Sq8 { lo, step } => {
                for (((o, &x), &l), &s) in out.iter_mut().zip(v).zip(&**lo).zip(&**step) {
                    *o = ((x - l) / s).round().clamp(0.0, 255.0) as u8;
                }
            }
            Self::Pq {
                sub_dim,
                centroids,
                rotation,
                ..
            } => {
                let mut buf = Vec::new();
                let v = match rotation {
                    Some(r) => {
                        rotate(r, v, &mut buf);
                        &buf[..]
                    }
                    None => v,
                };
                for ((o, x), cents) in out
                    .iter_mut()
                    .zip(v.chunks_exact(*sub_dim))
                    .zip(centroids.chunks_exact(PQ_CENTROIDS * sub_dim))
                {
                    *o = nearest(x, cents, *sub_dim) as u8;
                }
            }
        }
    }

    /// Codes for every row of `data`.
    pub fn encode_all(&self, data: &[f32], dim: usize) -> Vec<u8> {
        let len = self.code_len();
        let mut codes = vec![0u8; data.len() / dim * len];
        if len > 0 {
            for (v, out) in data.chunks_exact(dim).zip(codes.chunks_exact_mut(len)) {
                self.encode(v, out);
            }
        }
        codes
    }

    /// Squared L2 distance between `v` and the vector `code` stands for.
    pub fn error(&self, v: &[f32], code: &[u8]) -> f32 {
        match self {
            Self::Sq8 { lo, step } => v
                .iter()
                .zip(code)
                .zip(lo.iter().zip(&**step))
                .map(|((&x, &c), (&l, &s))| {
                    let d = x - (l + s * f32::from(c));
                    d * d
                })
                .sum(),
            Self::Pq {
                sub_dim,
                centroids,
                rotation,
                ..
            } => {
                // `R` is orthogonal: |v - R^T y| = |R v - y|.
                let mut buf = Vec::new();
                let v = match rotation {
                    Some(r) => {
                        rotate(r, v, &mut buf);
                        &buf[..]
                    }
                    None => v,
                };
                v.chunks_exact(*sub_dim)
                    .zip(code)
                    .enumerate()
                    .map(|(s, (x, &c))| {
                        let start = (s * PQ_CENTROIDS + c as usize) * sub_dim;
                        l2_squared(x, &centroids[start..start + sub_dim])
                    })
                    .sum()
            }
        }
    }

    /// The approximate vector a code stands for (for OPQ, in the rotated
    /// space: `R` times it).
    pub fn decode(&self, code: &[u8], out: &mut Vec<f32>) {
        out.clear();
        match self {
            Self::Sq8 { lo, step } => {
                out.extend(
                    code.iter()
                        .zip(lo.iter().zip(&**step))
                        .map(|(&c, (&l, &s))| l + s * f32::from(c)),
                );
            }
            Self::Pq {
                sub_dim, centroids, ..
            } => {
                for (s, &c) in code.iter().enumerate() {
                    let start = (s * PQ_CENTROIDS + c as usize) * sub_dim;
                    out.extend_from_slice(&centroids[start..start + sub_dim]);
                }
            }
        }
    }

    /// Folds `query` into `buf` for [`CodeDistance`]: per-dimension weights
    /// for SQ8, lookup tables for PQ. Returns the constant term.
    pub fn prepare(&self, metric: Metric, query: &[f32], buf: &mut Vec<f32>) -> f32 {
        buf.clear();
        match (self, metric) {
            // 1 - <q, lo + step * c> = (1 - <q, lo>) + sum(-q * step * c)
            (Self::Sq8 { lo, step }, Metric::InnerProduct) => {
                buf.extend(query.iter().zip(&**step).map(|(&q, &s)| -q * s));
                1.0 - dot(query, lo)
            }
            // |q - lo - step * c|^2 = sum(step^2 * ((q - lo) / step - c)^2)
            (Self::Sq8 { lo, step }, Metric::L2) => {
                buf.extend(
                    query
                        .iter()
                        .zip(lo.iter().zip(&**step))
                        .map(|(&q, (&l, &s))| (q - l) / s),
                );
                buf.extend(step.iter().map(|&s| s * s));
                0.0
            }
            (
                Self::Pq {
                    sub_dim,
                    centroids,
                    rotation,
                    ..
                },
                metric,
            ) => {
                let mut rotated = Vec::new();
                let query = match rotation {
                    Some(r) => {
                        rotate(r, query, &mut rotated);
                        &rotated[..]
                    }
                    None => query,
                };
                for (q, cents) in query
                    .chunks_exact(*sub_dim)
                    .zip(centroids.chunks_exact(PQ_CENTROIDS * sub_dim))
                {
                    buf.extend(cents.chunks_exact(*sub_dim).map(|c| match metric {
                        Metric::InnerProduct => -dot(q, c),
                        Metric::L2 => l2_squared(q, c),
                    }));
                }
                match metric {
                    Metric::InnerProduct => 1.0,
                    Metric::L2 => 0.0,
                }
            }
        }
    }
}

/// Index of the centroid in `cents` (rows of `d`) nearest to `x` by L2.
fn nearest(x: &[f32], cents: &[f32], d: usize) -> usize {
    let mut best = (f32::INFINITY, 0);
    for (j, c) in cents.chunks_exact(d).enumerate() {
        let dist = l2_squared(x, c);
        if dist < best.0 {
            best = (dist, j);
        }
    }
    best.1
}

/// Lloyd's k-means with `PQ_CENTROIDS` centroids over `points` (rows of
/// `d`), written to `out`. Initial centroids are distinct random points; a
/// centroid that loses all its points is re-seeded on a random point. With
/// fewer points than centroids, the points are repeated.
fn kmeans(points: &[f32], d: usize, out: &mut [f32], seed: u64) {
    let n = points.len() / d;
    if n == 0 {
        out.fill(0.0);
        return;
    }
    let mut rng = SplitMix64::new(seed);
    // Partial Fisher-Yates shuffle for distinct initial points.
    let mut order: Vec<usize> = (0..n).collect();
    for (j, c) in out.chunks_exact_mut(d).enumerate() {
        let pick = if j < n {
            let r = j + (rng.next_u64() % (n - j) as u64) as usize;
            order.swap(j, r);
            order[j]
        } else {
            order[j % n]
        };
        c.copy_from_slice(&points[pick * d..(pick + 1) * d]);
    }
    if n <= PQ_CENTROIDS {
        return; // every point is a centroid
    }
    let mut assign = vec![0usize; n];
    let mut sums = vec![0.0f64; PQ_CENTROIDS * d];
    let mut counts = vec![0usize; PQ_CENTROIDS];
    for _ in 0..PQ_ITERATIONS {
        let mut changed = 0usize;
        for (i, p) in points.chunks_exact(d).enumerate() {
            let a = nearest(p, out, d);
            changed += usize::from(a != assign[i]);
            assign[i] = a;
        }
        sums.fill(0.0);
        counts.fill(0);
        for (p, &a) in points.chunks_exact(d).zip(&assign) {
            counts[a] += 1;
            for (s, &x) in sums[a * d..(a + 1) * d].iter_mut().zip(p) {
                *s += f64::from(x);
            }
        }
        for (j, c) in out.chunks_exact_mut(d).enumerate() {
            if counts[j] == 0 {
                let r = (rng.next_u64() % n as u64) as usize;
                c.copy_from_slice(&points[r * d..(r + 1) * d]);
            } else {
                let inv = 1.0 / counts[j] as f64;
                for (x, &s) in c.iter_mut().zip(&sums[j * d..(j + 1) * d]) {
                    *x = (s * inv) as f32;
                }
            }
        }
        if changed == 0 {
            break;
        }
    }
}

/// The orthogonal polar factor `U V^T` of `m` (`dim x dim`, row-major,
/// `m = U S V^T`), by Newton-Schulz iteration `A <- A (3I - A^T A) / 2`
/// from `m / |m|_F` (singular values in (0, 1], so it converges). A small
/// ridge keeps a rank-deficient `m` invertible. `None` if it does not
/// converge to an orthogonal matrix.
fn polar(m: &[f64], dim: usize) -> Option<Vec<f64>> {
    let mut a = m.to_vec();
    let trace: f64 = (0..dim).map(|i| a[i * dim + i].abs()).sum();
    let ridge = 1e-6 * trace.max(1e-12) / dim as f64;
    for i in 0..dim {
        a[i * dim + i] += ridge;
    }
    let norm = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    if !norm.is_finite() || norm == 0.0 {
        return None;
    }
    for x in &mut a {
        *x /= norm;
    }
    let mut ata = vec![0.0f64; dim * dim];
    let mut next = vec![0.0f64; dim * dim];
    for _ in 0..500 {
        // ata = A^T A
        for i in 0..dim {
            for j in 0..dim {
                ata[i * dim + j] = (0..dim).map(|k| a[k * dim + i] * a[k * dim + j]).sum();
            }
        }
        let err: f64 = (0..dim * dim)
            .map(|ij| {
                let e = ata[ij] - if ij / dim == ij % dim { 1.0 } else { 0.0 };
                e * e
            })
            .sum::<f64>()
            .sqrt();
        if err < 1e-10 {
            return Some(a);
        }
        // next = A (3I - ata) / 2
        for i in 0..dim {
            for j in 0..dim {
                next[i * dim + j] = 0.5
                    * (0..dim)
                        .map(|k| {
                            let t = if k == j { 3.0 } else { 0.0 } - ata[k * dim + j];
                            a[i * dim + k] * t
                        })
                        .sum::<f64>();
            }
        }
        std::mem::swap(&mut a, &mut next);
    }
    None
}

/// SQ8 distance for [`Metric::InnerProduct`]: `offset + <w, code>`.
pub(crate) struct Sq8Ip<'a> {
    pub codes: &'a [u8],
    pub weights: &'a [f32],
    pub offset: f32,
}

/// SQ8 distance for [`Metric::L2`]: `sum(w * (q - code)^2)`.
pub(crate) struct Sq8L2<'a> {
    pub codes: &'a [u8],
    pub query: &'a [f32],
    pub weights: &'a [f32],
}

/// PQ distance: `offset + sum_s table[s][code[s]]`.
pub(crate) struct PqDistance<'a> {
    pub codes: &'a [u8],
    pub tables: &'a [[f32; PQ_CENTROIDS]],
    pub offset: f32,
}

impl QueryDistance for Sq8Ip<'_> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.codes.len() / self.weights.len()
    }

    #[inline(always)]
    fn dist(&self, id: u32) -> f32 {
        let d = self.weights.len();
        let start = id as usize * d;
        self.offset + dot_u8(self.weights, &self.codes[start..start + d])
    }
}

impl QueryDistance for Sq8L2<'_> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.codes.len() / self.query.len()
    }

    #[inline(always)]
    fn dist(&self, id: u32) -> f32 {
        let d = self.query.len();
        let start = id as usize * d;
        l2_u8(self.query, self.weights, &self.codes[start..start + d])
    }
}

impl QueryDistance for PqDistance<'_> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.codes.len() / self.tables.len()
    }

    #[inline(always)]
    fn dist(&self, id: u32) -> f32 {
        let s = self.tables.len();
        let start = id as usize * s;
        let code = &self.codes[start..start + s];
        // Four partial sums break the dependency chain between lookups.
        let mut acc = [0.0f32; 4];
        let (tables, tail_tables) = self.tables.as_chunks::<4>();
        let (codes, tail_codes) = code.as_chunks::<4>();
        for (t, c) in tables.iter().zip(codes) {
            for i in 0..4 {
                acc[i] += t[i][c[i] as usize];
            }
        }
        let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
        for (t, &c) in tail_tables.iter().zip(tail_codes) {
            sum += t[c as usize];
        }
        self.offset + sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::normalize;

    fn unit_vectors(n: usize, dim: usize, seed: u64) -> Vec<f32> {
        let mut r = SplitMix64::new(seed);
        let mut data: Vec<f32> = (0..n * dim).map(|_| r.next_f64() as f32 - 0.5).collect();
        for v in data.chunks_exact_mut(dim) {
            normalize(v);
        }
        data
    }

    #[test]
    fn sq8_round_trip_error_is_within_half_a_step() {
        let dim = 16;
        let data = unit_vectors(500, dim, 1);
        let cb = Codebook::train(Quantization::Sq8, &data, dim, 0, 1)
            .unwrap()
            .unwrap();
        let Codebook::Sq8 { step, .. } = &cb else {
            unreachable!()
        };
        let mut code = vec![0u8; dim];
        let mut back = Vec::new();
        for v in data.chunks_exact(dim) {
            cb.encode(v, &mut code);
            cb.decode(&code, &mut back);
            for ((x, y), s) in v.iter().zip(&back).zip(&**step) {
                assert!((x - y).abs() <= 0.5 * s + 1e-6, "{x} vs {y}");
            }
        }
    }

    #[test]
    fn prepared_distances_match_decoded_vectors() {
        let dim = 16;
        let data = unit_vectors(400, dim, 2);
        let queries = unit_vectors(5, dim, 3);
        for kind in [
            Quantization::Sq8,
            Quantization::Pq { subspaces: 4 },
            Quantization::Opq { subspaces: 4 },
        ] {
            let cb = Codebook::train(kind, &data, dim, 7, 2).unwrap().unwrap();
            assert_eq!(cb.kind(), kind);
            let codes = cb.encode_all(&data, dim);
            for metric in [Metric::InnerProduct, Metric::L2] {
                for q in queries.chunks_exact(dim) {
                    let mut buf = Vec::new();
                    let offset = cb.prepare(metric, q, &mut buf);
                    // OPQ decodes into the rotated space.
                    let mut rq = Vec::new();
                    let q = match &cb {
                        Codebook::Pq {
                            rotation: Some(r), ..
                        } => {
                            rotate(r, q, &mut rq);
                            &rq[..]
                        }
                        _ => q,
                    };
                    let mut decoded = Vec::new();
                    for id in 0..400u32 {
                        let len = cb.code_len();
                        let code = &codes[id as usize * len..(id as usize + 1) * len];
                        cb.decode(code, &mut decoded);
                        let want = metric.distance(q, &decoded);
                        let got = match (&cb, metric) {
                            (Codebook::Sq8 { .. }, Metric::InnerProduct) => Sq8Ip {
                                codes: &codes,
                                weights: &buf,
                                offset,
                            }
                            .dist(id),
                            (Codebook::Sq8 { .. }, Metric::L2) => Sq8L2 {
                                codes: &codes,
                                query: &buf[..dim],
                                weights: &buf[dim..],
                            }
                            .dist(id),
                            (Codebook::Pq { .. }, _) => PqDistance {
                                codes: &codes,
                                tables: buf.as_chunks::<PQ_CENTROIDS>().0,
                                offset,
                            }
                            .dist(id),
                        };
                        assert!(
                            (want - got).abs() < 1e-4,
                            "{kind:?} {metric:?}: {want} vs {got}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn polar_factor_is_orthogonal_and_recovers_a_rotation() {
        let dim = 6;
        // A random orthogonal matrix (Gram-Schmidt), scaled per column.
        let mut r = SplitMix64::new(9);
        let mut q: Vec<Vec<f64>> = Vec::new();
        while q.len() < dim {
            let mut v: Vec<f64> = (0..dim).map(|_| r.next_f64() - 0.5).collect();
            for u in &q {
                let d: f64 = v.iter().zip(u).map(|(a, b)| a * b).sum();
                for (x, y) in v.iter_mut().zip(u) {
                    *x -= d * y;
                }
            }
            let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            q.push(v.iter().map(|x| x / n).collect());
        }
        // m = Q S with S = diag(1..dim): its polar factor is Q.
        let m: Vec<f64> = (0..dim * dim)
            .map(|ij| q[ij / dim][ij % dim] * (1 + ij % dim) as f64)
            .collect();
        let p = polar(&m, dim).unwrap();
        for ij in 0..dim * dim {
            assert!((p[ij] - q[ij / dim][ij % dim]).abs() < 1e-5, "{ij}");
        }
    }

    /// On data whose variance sits in a few correlated directions spread
    /// over every subspace, the learned rotation lowers PQ's error.
    #[test]
    fn opq_lowers_the_error_on_correlated_data() {
        let dim = 16;
        let n = 4_000;
        let mut r = SplitMix64::new(5);
        let basis: Vec<f32> = (0..2 * dim).map(|_| r.next_f64() as f32 - 0.5).collect();
        let data: Vec<f32> = (0..n)
            .flat_map(|_| {
                let a = (r.next_f64() as f32 - 0.5) * 4.0;
                let b = (r.next_f64() as f32 - 0.5) * 2.0;
                let noise: Vec<f32> = (0..dim)
                    .map(|_| (r.next_f64() as f32 - 0.5) * 0.05)
                    .collect();
                (0..dim)
                    .map(|d| a * basis[d] + b * basis[dim + d] + noise[d])
                    .collect::<Vec<_>>()
            })
            .collect();
        let mse = |kind| {
            let cb = Codebook::train(kind, &data, dim, 3, 4).unwrap().unwrap();
            let codes = cb.encode_all(&data, dim);
            data.chunks_exact(dim)
                .zip(codes.chunks_exact(cb.code_len()))
                .map(|(v, c)| f64::from(cb.error(v, c)))
                .sum::<f64>()
                / n as f64
        };
        let pq = mse(Quantization::Pq { subspaces: 8 });
        let opq = mse(Quantization::Opq { subspaces: 8 });
        assert!(opq < pq, "OPQ {opq} vs PQ {pq}");
    }

    #[test]
    fn pq_reconstruction_beats_a_single_centroid() {
        let dim = 8;
        let data = unit_vectors(3_000, dim, 4);
        let cb = Codebook::train(Quantization::Pq { subspaces: 4 }, &data, dim, 1, 4)
            .unwrap()
            .unwrap();
        let codes = cb.encode_all(&data, dim);
        let mut decoded = Vec::new();
        let mut err = 0.0f64;
        for (v, c) in data.chunks_exact(dim).zip(codes.as_chunks::<4>().0) {
            cb.decode(c, &mut decoded);
            err += f64::from(l2_squared(v, &decoded));
        }
        // Unit vectors have expected squared norm 1 around a zero mean; 256
        // centroids per 2-d slice must do far better than that.
        let mse = err / 3_000.0;
        assert!(mse < 0.05, "mse {mse}");
    }

    #[test]
    fn pq_rejects_subspaces_that_do_not_divide_dim() {
        let data = unit_vectors(10, 6, 5);
        assert!(Codebook::train(Quantization::Pq { subspaces: 4 }, &data, 6, 0, 1).is_err());
        assert!(Codebook::train(Quantization::Pq { subspaces: 0 }, &data, 6, 0, 1).is_err());
    }

    #[test]
    fn tiny_and_empty_inputs_train() {
        for n in [0, 1, 3] {
            let data = unit_vectors(n, 4, 6);
            for kind in [Quantization::Sq8, Quantization::Pq { subspaces: 2 }] {
                let cb = Codebook::train(kind, &data, 4, 0, 1).unwrap().unwrap();
                assert!(cb.encode_all(&data, 4).len() == n * cb.code_len());
            }
        }
    }
}
