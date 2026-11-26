//! Dense layers and embedding tables.

use rankd_hnsw::distance::{LANES, dot, mul_add};

/// Row strides of weights and activations are padded to a multiple of this
/// many floats (one 64-byte line), so every dot product runs over whole SIMD
/// chunks with no scalar tail. Padding columns are zero in both the weights
/// and the activations, so they contribute nothing.
pub const PAD: usize = LANES;

#[must_use]
pub fn padded(n: usize) -> usize {
    n.div_ceil(PAD) * PAD
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Identity,
    Relu,
}

impl Activation {
    #[inline(always)]
    fn apply(self, x: f32) -> f32 {
        match self {
            Self::Identity => x,
            Self::Relu => x.max(0.0),
        }
    }
}

/// Output columns computed per register tile.
const TILE: usize = 16;

/// `y = act(x W^T + b)`, the semantics of `torch.nn.Linear`.
///
/// # Kernel
///
/// Weights are stored transposed and split into column tiles of 16 outputs:
/// `tiles[t][i]` holds `W[16t .. 16t+16, i]`. For a block of four input rows,
/// the kernel keeps a 4 x 16 block of outputs in registers (16 NEON
/// registers) and walks the input dimension once, doing a broadcast-scalar
/// fused multiply-add per row per step:
///
/// ```text
/// acc[r][0..16] += x[r][i] * tiles[t][i][0..16]      for i in 0..in_dim
/// ```
///
/// Each weight vector loaded is used four times, and there is no horizontal
/// reduction, so LLVM vectorises it without reassociating floating-point sums.
/// This runs about 2.5x faster than one vectorised dot product per output
/// (measured with `cargo bench -p rankd --bench ranker`).
///
/// Layers with fewer than [`TILE`] outputs (the final logit) use plain
/// vectorised dot products instead, so a 1-wide layer does not pay for 16.
#[derive(Clone, Debug)]
pub struct Linear {
    in_dim: usize,
    out_dim: usize,
    kernel: Kernel,
    act: Activation,
}

#[derive(Clone, Debug)]
enum Kernel {
    /// `tiles.len() == n_tiles * in_dim`; tile `t` is `tiles[t*in_dim..(t+1)*in_dim]`.
    Tiled {
        tiles: Vec<[f32; TILE]>,
        bias: Vec<[f32; TILE]>,
    },
    /// `rows` is `[out_dim, in_pad]` with zero padding; inputs must be padded too.
    Rows {
        rows: Vec<f32>,
        in_pad: usize,
        bias: Vec<f32>,
    },
}

impl Linear {
    /// From PyTorch layout: `weight` is `[out_dim, in_dim]`, `bias` is `[out_dim]`.
    ///
    /// # Panics
    /// Panics if the buffer lengths do not match the dimensions (callers check
    /// shapes when loading).
    #[must_use]
    pub fn new(
        weight: &[f32],
        bias: Vec<f32>,
        in_dim: usize,
        out_dim: usize,
        act: Activation,
    ) -> Self {
        assert_eq!(weight.len(), in_dim * out_dim, "weight shape");
        assert_eq!(bias.len(), out_dim, "bias shape");
        let kernel = if out_dim >= TILE {
            let n_tiles = out_dim.div_ceil(TILE);
            let mut tiles = vec![[0.0f32; TILE]; n_tiles * in_dim];
            let mut tile_bias = vec![[0.0f32; TILE]; n_tiles];
            for o in 0..out_dim {
                let (t, j) = (o / TILE, o % TILE);
                for i in 0..in_dim {
                    tiles[t * in_dim + i][j] = weight[o * in_dim + i];
                }
                tile_bias[t][j] = bias[o];
            }
            Kernel::Tiled {
                tiles,
                bias: tile_bias,
            }
        } else {
            let in_pad = padded(in_dim);
            let mut rows = vec![0.0; out_dim * in_pad];
            for (dst, src) in rows
                .chunks_exact_mut(in_pad)
                .zip(weight.chunks_exact(in_dim))
            {
                dst[..in_dim].copy_from_slice(src);
            }
            Kernel::Rows { rows, in_pad, bias }
        };
        Self {
            in_dim,
            out_dim,
            kernel,
            act,
        }
    }

    #[must_use]
    pub fn in_dim(&self) -> usize {
        self.in_dim
    }

    /// Row stride the input buffer must use: `in_dim` padded to [`PAD`].
    /// Padding columns must be zero.
    #[must_use]
    pub fn in_stride(&self) -> usize {
        padded(self.in_dim)
    }

    #[must_use]
    pub fn out_dim(&self) -> usize {
        self.out_dim
    }

    /// Applies the layer to `batch` rows of `input` (row stride
    /// [`in_stride`](Self::in_stride)), writing `out_dim` values per row into
    /// `output` with row stride `out_stride`. Columns of `output` beyond
    /// `out_dim` are not touched.
    ///
    /// # Panics
    /// Panics if the buffers are too short for `batch` rows.
    pub fn forward(&self, input: &[f32], batch: usize, output: &mut [f32], out_stride: usize) {
        let in_stride = self.in_stride();
        assert!(input.len() >= batch * in_stride, "input too short");
        assert!(out_stride >= self.out_dim, "output stride too small");
        assert!(
            batch == 0 || output.len() >= (batch - 1) * out_stride + self.out_dim,
            "output too short"
        );
        let rows = &input[..batch * in_stride];
        match &self.kernel {
            Kernel::Tiled { tiles, bias } => {
                self.forward_tiled(tiles, bias, rows, output, out_stride)
            }
            Kernel::Rows {
                rows: w,
                in_pad,
                bias,
            } => {
                for (r, x) in rows.chunks_exact(*in_pad).enumerate() {
                    let out = &mut output[r * out_stride..r * out_stride + self.out_dim];
                    for ((o, wr), &b) in out.iter_mut().zip(w.chunks_exact(*in_pad)).zip(bias) {
                        *o = self.act.apply(dot(x, wr) + b);
                    }
                }
            }
        }
    }

    fn forward_tiled(
        &self,
        tiles: &[[f32; TILE]],
        bias: &[[f32; TILE]],
        rows: &[f32],
        output: &mut [f32],
        out_stride: usize,
    ) {
        let in_stride = self.in_stride();
        let n = self.in_dim;
        let write = |output: &mut [f32], row: usize, t: usize, acc: &[f32; TILE]| {
            let start = t * TILE;
            let width = TILE.min(self.out_dim - start);
            let dst = &mut output[row * out_stride + start..row * out_stride + start + width];
            for (d, &v) in dst.iter_mut().zip(acc) {
                *d = self.act.apply(v);
            }
        };
        let mut blocks = rows.chunks_exact(4 * in_stride);
        let mut row = 0;
        for block in blocks.by_ref() {
            let x0 = &block[..n];
            let x1 = &block[in_stride..in_stride + n];
            let x2 = &block[2 * in_stride..2 * in_stride + n];
            let x3 = &block[3 * in_stride..3 * in_stride + n];
            for (t, (tile, b)) in tiles.chunks_exact(n).zip(bias).enumerate() {
                let (mut a0, mut a1, mut a2, mut a3) = (*b, *b, *b, *b);
                // Separate named accumulators: an `[[f32; 16]; 4]` array here
                // defeats LLVM's SLP vectoriser and spills to the stack.
                for ((w, (&s0, &s1)), (&s2, &s3)) in
                    tile.iter().zip(x0.iter().zip(x1)).zip(x2.iter().zip(x3))
                {
                    for j in 0..TILE {
                        a0[j] = mul_add(s0, w[j], a0[j]);
                    }
                    for j in 0..TILE {
                        a1[j] = mul_add(s1, w[j], a1[j]);
                    }
                    for j in 0..TILE {
                        a2[j] = mul_add(s2, w[j], a2[j]);
                    }
                    for j in 0..TILE {
                        a3[j] = mul_add(s3, w[j], a3[j]);
                    }
                }
                write(output, row, t, &a0);
                write(output, row + 1, t, &a1);
                write(output, row + 2, t, &a2);
                write(output, row + 3, t, &a3);
            }
            row += 4;
        }
        for x in blocks.remainder().chunks_exact(in_stride) {
            let x = &x[..n];
            for (t, (tile, b)) in tiles.chunks_exact(n).zip(bias).enumerate() {
                let mut a = *b;
                for (w, &s) in tile.iter().zip(x) {
                    for j in 0..TILE {
                        a[j] = mul_add(s, w[j], a[j]);
                    }
                }
                write(output, row, t, &a);
            }
            row += 1;
        }
    }
}

/// A row-major `[rows, dim]` embedding table.
#[derive(Clone, Debug)]
pub struct Embedding {
    rows: usize,
    dim: usize,
    data: Vec<f32>,
}

impl Embedding {
    /// # Panics
    /// Panics if `data.len() != rows * dim`.
    #[must_use]
    pub fn new(data: Vec<f32>, rows: usize, dim: usize) -> Self {
        assert_eq!(data.len(), rows * dim, "embedding shape");
        Self { rows, dim, data }
    }

    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// # Panics
    /// Panics if `id >= rows`; callers validate ids at the API boundary.
    #[inline]
    #[must_use]
    pub fn row(&self, id: u32) -> &[f32] {
        let start = id as usize * self.dim;
        &self.data[start..start + self.dim]
    }

    #[must_use]
    pub fn bytes(&self) -> usize {
        self.data.len() * size_of::<f32>()
    }

    /// The table with one more row, the mean of the existing rows: a
    /// cold-start embedding for ids the model never saw.
    #[must_use]
    pub fn with_mean_row(mut self) -> Self {
        let mut mean = vec![0.0f64; self.dim];
        for row in self.data.chunks_exact(self.dim) {
            for (m, &x) in mean.iter_mut().zip(row) {
                *m += f64::from(x);
            }
        }
        let n = self.rows.max(1) as f64;
        self.data.extend(mean.iter().map(|&m| (m / n) as f32));
        self.rows += 1;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(x: &[f32], w: &[f32], b: &[f32], in_dim: usize, relu: bool) -> Vec<f32> {
        let mut out = Vec::new();
        for row in x.chunks_exact(in_dim) {
            for (wr, bias) in w.chunks_exact(in_dim).zip(b) {
                let v: f64 = row
                    .iter()
                    .zip(wr)
                    .map(|(a, c)| f64::from(*a) * f64::from(*c))
                    .sum::<f64>()
                    + f64::from(*bias);
                out.push(if relu { v.max(0.0) as f32 } else { v as f32 });
            }
        }
        out
    }

    #[test]
    fn forward_matches_reference_for_all_shapes_and_batch_remainders() {
        // Covers both kernels (out < 16 uses row dot products, out >= 16 the
        // tiled kernel), partial last tiles, and every batch % 4 remainder.
        for (in_dim, out_dim) in [(5, 1), (21, 7), (5, 16), (21, 37), (48, 64), (3, 130)] {
            let w: Vec<f32> = (0..in_dim * out_dim)
                .map(|i| ((i * 13) % 17) as f32 / 17.0 - 0.5)
                .collect();
            let b: Vec<f32> = (0..out_dim).map(|i| (i % 9) as f32 * 0.1 - 0.3).collect();
            for act in [Activation::Identity, Activation::Relu] {
                let layer = Linear::new(&w, b.clone(), in_dim, out_dim, act);
                for batch in 0..11 {
                    let x: Vec<f32> = (0..batch * in_dim)
                        .map(|i| ((i * 7) % 23) as f32 / 23.0 - 0.4)
                        .collect();
                    let mut xp = vec![0.0; batch * layer.in_stride()];
                    for (dst, src) in xp
                        .chunks_exact_mut(layer.in_stride())
                        .zip(x.chunks_exact(in_dim))
                    {
                        dst[..in_dim].copy_from_slice(src);
                    }
                    let stride = out_dim + 3;
                    let mut out = vec![f32::NAN; batch * stride];
                    layer.forward(&xp, batch, &mut out, stride);
                    let expected = reference(&x, &w, &b, in_dim, act == Activation::Relu);
                    for r in 0..batch {
                        for o in 0..out_dim {
                            let got = out[r * stride + o];
                            let want = expected[r * out_dim + o];
                            assert!(
                                (got - want).abs() < 1e-5,
                                "{in_dim}->{out_dim} batch {batch} row {r} out {o}: {got} vs {want}"
                            );
                        }
                        // Columns past out_dim are left alone.
                        assert!(out[r * stride + out_dim].is_nan());
                    }
                }
            }
        }
    }
}
