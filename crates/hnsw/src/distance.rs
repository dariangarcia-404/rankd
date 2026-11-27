//! Distance kernels.
//!
//! `std::simd` is not stable, so the kernels are written for LLVM's loop
//! vectoriser instead: the reduction is split over [`LANES`] independent
//! accumulators. Floating-point addition is not associative, so LLVM will not
//! reorder a single-accumulator sum (`iter().map(..).sum()`) into SIMD lanes on
//! its own; giving it independent partial sums makes the vectorisation legal
//! without `-ffast-math`. On aarch64 the 16 accumulators become four 128-bit
//! NEON registers; on x86-64 with AVX2, two 256-bit registers.
//!
//! `benches/distance.rs` compares these kernels with the naive iterator form.

/// Number of independent partial sums. 16 f32 = 64 bytes, one cache line.
pub const LANES: usize = 16;

/// `a * b + c`, fused where the target has a native fused multiply-add
/// (always on aarch64; on x86-64 when built with the `fma` target feature).
/// Elsewhere `f32::mul_add` would fall back to a slow libm call, so it is
/// computed unfused instead.
#[inline(always)]
#[must_use]
pub fn mul_add(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))]
    {
        a * b + c
    }
}

/// Inner product of two equal-length slices.
///
/// # Panics
/// Panics if the lengths differ.
#[inline]
#[must_use]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot: length mismatch");
    let (a_chunks, a_tail) = a.as_chunks::<LANES>();
    let (b_chunks, b_tail) = b.as_chunks::<LANES>();
    let mut acc = [0.0f32; LANES];
    for (x, y) in a_chunks.iter().zip(b_chunks) {
        for i in 0..LANES {
            acc[i] = mul_add(x[i], y[i], acc[i]);
        }
    }
    let mut tail = 0.0f32;
    for (x, y) in a_tail.iter().zip(b_tail) {
        tail = mul_add(*x, *y, tail);
    }
    reduce(acc) + tail
}

/// Squared Euclidean distance of two equal-length slices.
///
/// # Panics
/// Panics if the lengths differ.
#[inline]
#[must_use]
pub fn l2_squared(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "l2_squared: length mismatch");
    let (a_chunks, a_tail) = a.as_chunks::<LANES>();
    let (b_chunks, b_tail) = b.as_chunks::<LANES>();
    let mut acc = [0.0f32; LANES];
    for (x, y) in a_chunks.iter().zip(b_chunks) {
        for i in 0..LANES {
            let d = x[i] - y[i];
            acc[i] = mul_add(d, d, acc[i]);
        }
    }
    let mut tail = 0.0f32;
    for (x, y) in a_tail.iter().zip(b_tail) {
        let d = x - y;
        tail += d * d;
    }
    reduce(acc) + tail
}

/// `<w, c>` with the bytes of `c` widened to f32: the SQ8 kernel, with the
/// query already folded into `w` (see `crate::quant`).
///
/// # Panics
/// Panics if the lengths differ.
#[inline]
#[must_use]
pub fn dot_u8(w: &[f32], c: &[u8]) -> f32 {
    assert_eq!(w.len(), c.len(), "dot_u8: length mismatch");
    let (w_chunks, w_tail) = w.as_chunks::<LANES>();
    let (c_chunks, c_tail) = c.as_chunks::<LANES>();
    let mut acc = [0.0f32; LANES];
    for (x, y) in w_chunks.iter().zip(c_chunks) {
        for i in 0..LANES {
            acc[i] = mul_add(x[i], f32::from(y[i]), acc[i]);
        }
    }
    let mut tail = 0.0f32;
    for (x, y) in w_tail.iter().zip(c_tail) {
        tail = mul_add(*x, f32::from(*y), tail);
    }
    reduce(acc) + tail
}

/// `sum(w * (q - c)^2)` with the bytes of `c` widened to f32: the SQ8 L2
/// kernel, with `q` already in code units (see `crate::quant`).
///
/// # Panics
/// Panics if the lengths differ.
#[inline]
#[must_use]
pub fn l2_u8(q: &[f32], w: &[f32], c: &[u8]) -> f32 {
    assert!(
        q.len() == c.len() && w.len() == c.len(),
        "l2_u8: length mismatch"
    );
    let (q_chunks, q_tail) = q.as_chunks::<LANES>();
    let (w_chunks, w_tail) = w.as_chunks::<LANES>();
    let (c_chunks, c_tail) = c.as_chunks::<LANES>();
    let mut acc = [0.0f32; LANES];
    for ((x, wt), y) in q_chunks.iter().zip(w_chunks).zip(c_chunks) {
        for i in 0..LANES {
            let d = x[i] - f32::from(y[i]);
            acc[i] = mul_add(wt[i] * d, d, acc[i]);
        }
    }
    let mut tail = 0.0f32;
    for ((x, wt), y) in q_tail.iter().zip(w_tail).zip(c_tail) {
        let d = x - f32::from(*y);
        tail += wt * d * d;
    }
    reduce(acc) + tail
}

/// Pairwise tree reduction; keeps the summation order fixed and the error low.
#[inline]
fn reduce(mut acc: [f32; LANES]) -> f32 {
    let mut width = LANES / 2;
    while width > 0 {
        for i in 0..width {
            acc[i] += acc[i + width];
        }
        width /= 2;
    }
    acc[0]
}

/// Reference implementation: the straightforward iterator sum. LLVM keeps this
/// scalar because it may not reassociate floating-point additions.
#[inline]
#[must_use]
pub fn dot_naive(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Squared L2 norm.
#[inline]
#[must_use]
pub fn norm_squared(a: &[f32]) -> f32 {
    dot(a, a)
}

/// Scales `v` to unit L2 norm in place. Zero vectors are left unchanged.
pub fn normalize(v: &mut [f32]) {
    let n = norm_squared(v).sqrt();
    if n > 0.0 {
        let inv = 1.0 / n;
        for x in v {
            *x *= inv;
        }
    }
}

/// The dissimilarity function an index is built with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Metric {
    /// `1 - <a, b>`. For unit-norm vectors this is cosine distance; for
    /// unnormalised vectors it still orders candidates by inner product, but
    /// graph quality degrades because the triangle inequality no longer holds.
    InnerProduct,
    /// Squared Euclidean distance.
    L2,
}

impl Metric {
    #[inline]
    #[must_use]
    pub fn distance(self, a: &[f32], b: &[f32]) -> f32 {
        match self {
            Metric::InnerProduct => 1.0 - dot(a, b),
            Metric::L2 => l2_squared(a, b),
        }
    }
}

/// Compile-time metric selection, so the search loop is monomorphised and the
/// distance call is inlined rather than dispatched through a `match` per pair.
pub(crate) trait Distance: Copy + Send + Sync + 'static {
    fn eval(a: &[f32], b: &[f32]) -> f32;
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct InnerProductDistance;

#[derive(Clone, Copy, Debug)]
pub(crate) struct L2Distance;

impl Distance for InnerProductDistance {
    #[inline(always)]
    fn eval(a: &[f32], b: &[f32]) -> f32 {
        1.0 - dot(a, b)
    }
}

impl Distance for L2Distance {
    #[inline(always)]
    fn eval(a: &[f32], b: &[f32]) -> f32 {
        l2_squared(a, b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seq(n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 7 + 3) % 11) as f32 * scale - 1.0)
            .collect()
    }

    #[test]
    fn dot_matches_naive_for_all_tail_lengths() {
        for n in 0..70 {
            let a = seq(n, 0.25);
            let b = seq(n, -0.125);
            let fast = dot(&a, &b);
            let slow: f64 = a
                .iter()
                .zip(&b)
                .map(|(x, y)| f64::from(*x) * f64::from(*y))
                .sum();
            assert!(
                (f64::from(fast) - slow).abs() < 1e-4,
                "n={n}: {fast} vs {slow}"
            );
        }
    }

    #[test]
    fn l2_matches_definition() {
        for n in [0, 1, 15, 16, 17, 64, 100] {
            let a = seq(n, 0.5);
            let b = seq(n, 0.3);
            let expected: f32 = a.iter().zip(&b).map(|(x, y)| (x - y) * (x - y)).sum();
            assert!((l2_squared(&a, &b) - expected).abs() < 1e-3);
        }
    }

    #[test]
    fn byte_kernels_match_definitions() {
        for n in [0, 1, 15, 16, 17, 64, 100] {
            let w = seq(n, 0.25);
            let q = seq(n, 3.0);
            let c: Vec<u8> = (0..n).map(|i| ((i * 37) % 256) as u8).collect();
            let dot_ref: f32 = w.iter().zip(&c).map(|(x, &y)| x * f32::from(y)).sum();
            assert!((dot_u8(&w, &c) - dot_ref).abs() < 1e-2 * dot_ref.abs().max(1.0));
            let l2_ref: f32 = q
                .iter()
                .zip(&w)
                .zip(&c)
                .map(|((x, wt), &y)| wt * (x - f32::from(y)).powi(2))
                .sum();
            assert!((l2_u8(&q, &w, &c) - l2_ref).abs() < 1e-3 * l2_ref.abs().max(1.0));
        }
    }

    #[test]
    fn normalize_gives_unit_norm_and_keeps_zero() {
        let mut v = seq(33, 0.7);
        normalize(&mut v);
        assert!((norm_squared(&v) - 1.0).abs() < 1e-5);
        let mut z = vec![0.0; 8];
        normalize(&mut z);
        assert!(z.iter().all(|&x| x == 0.0));
    }

    #[test]
    #[should_panic(expected = "length mismatch")]
    fn dot_rejects_mismatched_lengths() {
        let _ = dot(&[1.0, 2.0], &[1.0]);
    }
}
