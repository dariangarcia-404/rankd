//! Search latency at several beam widths, and build throughput, on clustered
//! unit vectors (64-d, 50k points). The serving-relevant numbers on the trained
//! item embeddings come from `cargo run --release --bin index-bench`.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use rankd_hnsw::{Hnsw, HnswParams, Metric, SearchScratch, normalize};

const DIM: usize = 64;

/// Unit vectors scattered around 32 random centres.
fn clustered(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    let mut rnd = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    let centres: Vec<f32> = (0..32 * DIM).map(|_| rnd()).collect();
    let mut out = Vec::with_capacity(n * DIM);
    for i in 0..n {
        let c = &centres[(i % 32) * DIM..(i % 32 + 1) * DIM];
        let mut v: Vec<f32> = c.iter().map(|x| x + 0.6 * rnd()).collect();
        normalize(&mut v);
        out.extend_from_slice(&v);
    }
    out
}

fn search(c: &mut Criterion) {
    let index = Hnsw::build(clustered(50_000, 1), DIM, &HnswParams::default()).unwrap();
    let queries = clustered(256, 99);
    let mut g = c.benchmark_group("hnsw_search_50k_d64");
    for ef in [16usize, 64, 256] {
        g.bench_with_input(BenchmarkId::new("k10_ef", ef), &ef, |b, &ef| {
            let mut scratch = SearchScratch::new();
            let mut out = Vec::new();
            let mut qi = 0;
            b.iter(|| {
                let q = &queries[qi * DIM..(qi + 1) * DIM];
                qi = (qi + 1) % 256;
                index.search_with(black_box(q), 10, ef, &|_| true, &mut scratch, &mut out);
                black_box(out.len())
            });
        });
    }
    g.bench_function("exact_k10", |b| {
        let mut qi = 0;
        b.iter(|| {
            let q = &queries[qi * DIM..(qi + 1) * DIM];
            qi = (qi + 1) % 256;
            black_box(index.exact_search(black_box(q), 10))
        });
    });
    g.finish();
}

fn build(c: &mut Criterion) {
    let data = clustered(10_000, 5);
    let mut g = c.benchmark_group("hnsw_build_10k_d64");
    g.sample_size(10);
    for threads in [1usize, 8] {
        g.bench_with_input(
            BenchmarkId::new("threads", threads),
            &threads,
            |b, &threads| {
                let p = HnswParams {
                    threads,
                    metric: Metric::InnerProduct,
                    ..HnswParams::default()
                };
                b.iter(|| Hnsw::build(data.clone(), DIM, &p).unwrap());
            },
        );
    }
    g.finish();
}

criterion_group!(benches, search, build);
criterion_main!(benches);
