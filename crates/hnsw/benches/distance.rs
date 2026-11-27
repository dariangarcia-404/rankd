//! Verifies that the multi-accumulator kernels vectorise: compare against the
//! single-accumulator iterator sum, which LLVM must keep scalar.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rankd_hnsw::distance::{dot, dot_naive, dot_u8, l2_squared};

fn data(n: usize, salt: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 31 + salt) % 113) as f32 / 113.0 - 0.5)
        .collect()
}

fn bench(c: &mut Criterion) {
    let mut g = c.benchmark_group("distance");
    for dim in [32usize, 64, 128, 256, 768] {
        let (a, b) = (data(dim, 1), data(dim, 7));
        g.throughput(Throughput::Elements(dim as u64));
        g.bench_with_input(BenchmarkId::new("dot_naive", dim), &dim, |bch, _| {
            bch.iter(|| dot_naive(black_box(&a), black_box(&b)));
        });
        g.bench_with_input(BenchmarkId::new("dot", dim), &dim, |bch, _| {
            bch.iter(|| dot(black_box(&a), black_box(&b)));
        });
        g.bench_with_input(BenchmarkId::new("l2_squared", dim), &dim, |bch, _| {
            bch.iter(|| l2_squared(black_box(&a), black_box(&b)));
        });
        let codes: Vec<u8> = (0..dim).map(|i| (i * 37 % 256) as u8).collect();
        g.bench_with_input(BenchmarkId::new("dot_u8 (sq8)", dim), &dim, |bch, _| {
            bch.iter(|| dot_u8(black_box(&a), black_box(&codes)));
        });
    }
    g.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
