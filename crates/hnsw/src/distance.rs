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

/// 2^-100 (a norm of about 8.9e-16). Below this squared norm the f32 sum of
/// squares may have lost precision to underflowing products (each off by at
/// most 2^-149), so [`normalize`] recomputes it in f64. Far below the norm
/// of any ordinary embedding.
const MIN_F32_NORM_SQUARED: f32 = f32::from_bits((127 - 100) << 23);

/// Scales `v` to unit L2 norm in place and returns `true`, or returns
/// `false` and leaves `v` unchanged if it cannot be: all zeros, or a
/// non-finite value.
///
/// The squared norm is first summed in f32 with the vectorised [`dot`].
/// When that sum overflowed (values above about 1.8e19 in 64 dimensions) or
/// is so small that it may have underflowed (subnormal values), the norm is
/// computed again in f64, where neither can happen for any finite f32
/// input, and the row is scaled in f64. Every other input takes the f32
/// path, so ordinary embeddings normalise exactly as they always have.
pub fn normalize(v: &mut [f32]) -> bool {
    let n2 = norm_squared(v);
    if n2.is_finite() && n2 >= MIN_F32_NORM_SQUARED {
        // n2 is at most f32::MAX, so n is at most about 1.8e19 and its
        // reciprocal at least about 5e-20: both normal.
        let inv = 1.0 / n2.sqrt();
        for x in v {
            *x *= inv;
        }
        return true;
    }
    // Squares of finite f32 values lie in [2^-298, 2^256]: no f64 overflow
    // or underflow, for any length that fits in memory.
    let n2: f64 = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    if !(n2.is_finite() && n2 > 0.0) {
        return false;
    }
    let inv = 1.0 / n2.sqrt();
    for x in v {
        // The largest component becomes at least 1/sqrt(len), so the row
        // cannot round to all zeros.
        *x = (f64::from(*x) * inv) as f32;
    }
    true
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
        assert!(normalize(&mut v));
        assert!((norm_squared(&v) - 1.0).abs() < 1e-5);
        let mut z = vec![0.0; 8];
        assert!(!normalize(&mut z));
        assert!(z.iter().all(|&x| x == 0.0));
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut v = vec![1.0; 8];
            v[3] = bad;
            let before = v.clone();
            assert!(!normalize(&mut v));
            assert_eq!(
                v.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                before.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
        }
    }

    /// Values whose f32 sum of squares overflows (it used to give an inf
    /// norm and an all-zero row) or underflows (it used to leave the row
    /// unnormalised) still give a unit vector in the right direction.
    #[test]
    fn normalize_handles_huge_and_subnormal_values() {
        let tiny = f32::from_bits(1); // 1.4e-45, the smallest subnormal
        for (value, dim) in [
            (1.0f32, 64),
            (2e19, 64),
            (1e38, 64),
            (f32::MAX, 64),
            (-f32::MAX, 3),
            (tiny, 64),
            (1e-40, 64),
            (1e-30, 7),
            (f32::MAX, 1),
            (tiny, 1),
        ] {
            let mut v = vec![value; dim];
            assert!(normalize(&mut v), "{value:e} x {dim}");
            let n2: f64 = v.iter().map(|&x| f64::from(x).powi(2)).sum();
            assert!((n2 - 1.0).abs() < 1e-5, "{value:e} x {dim}: {n2}");
            let want = value.signum() / (dim as f32).sqrt();
            assert!(
                v.iter().all(|&x| (x - want).abs() < 1e-6),
                "{value:e}: {v:?}"
            );
        }
        // Mixed magnitudes: the huge component dominates.
        let mut v = vec![tiny; 16];
        v[5] = 3e38;
        assert!(normalize(&mut v));
        assert_eq!(v[5], 1.0);
        // One component overflowing alone, the rest ordinary.
        let mut v = vec![1.0f32; 64];
        v[0] = 1e30;
        assert!(normalize(&mut v));
        assert!((v[0] - 1.0).abs() < 1e-6 && v[1] > 0.0);
    }

    /// The previous implementation (f32 sum of squares only), for the
    /// bit-for-bit comparison below.
    fn normalize_f32_only(v: &mut [f32]) {
        let n = norm_squared(v).sqrt();
        if n > 0.0 {
            let inv = 1.0 / n;
            for x in v {
                *x *= inv;
            }
        }
    }

    /// Ordinary inputs (finite f32 norm, far from underflow) take the f32
    /// path and come out bit-identical to the previous implementation, so
    /// existing indexes, benchmarks and snapshots do not change.
    #[test]
    fn normalize_is_unchanged_for_ordinary_inputs() {
        let mut rng = crate::rng::SplitMix64::new(0x0123_4567);
        for case in 0..2_000 {
            let dim = [1, 3, 16, 17, 64, 100, 768][case % 7];
            let scale = [1e-6f32, 1e-3, 0.01, 1.0, 37.0, 1e6, 1e18][case / 7 % 7];
            let v: Vec<f32> = (0..dim)
                .map(|_| ((rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale)
                .collect();
            let nonzero = v.iter().any(|&x| x != 0.0);
            let (mut a, mut b) = (v.clone(), v);
            normalize_f32_only(&mut a);
            assert_eq!(normalize(&mut b), nonzero);
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(&a),
                bits(&b),
                "case {case}: dim {dim}, scale {scale:e}"
            );
        }
    }

    #[test]
    #[should_panic(expected = "length mismatch")]
    fn dot_rejects_mismatched_lengths() {
        let _ = dot(&[1.0, 2.0], &[1.0]);
    }
}
