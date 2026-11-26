//! Ranker forward pass by batch size, and the dense-layer kernel against a
//! one-dot-product-per-output baseline.
//!
//! Uses the committed tiny fixture: its embedding tables are small, but the
//! MLP shapes (5-64-32 bottom, 42-128-64-1 top, 32-d embeddings) are the
//! same as the full model's, so per-candidate compute is identical.

use std::hint::black_box;
use std::path::PathBuf;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rankd::artifacts::Manifest;
use rankd::model::{Activation, Linear, Ranker, RankerBatch, RankerScratch};
use rankd_hnsw::dot;

fn ranker(c: &mut Criterion) {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny");
    let manifest = Manifest::load(&dir).unwrap();
    let ranker = Ranker::load(&dir, &manifest).unwrap();
    let mut g = c.benchmark_group("ranker_forward");
    for batch in [1usize, 16, 64, 200, 1000] {
        let dense: Vec<f32> = (0..batch * ranker.n_dense())
            .map(|i| (i % 11) as f32 * 0.3)
            .collect();
        let users = vec![3u32; batch];
        let items: Vec<u32> = (0..batch as u32)
            .map(|i| i % manifest.n_items as u32)
            .collect();
        let segs = vec![1u32; batch];
        let cats: Vec<u32> = (0..batch as u32)
            .map(|i| i % manifest.n_categories as u32)
            .collect();
        let input = RankerBatch {
            dense: &dense,
            user_id: &users,
            item_id: &items,
            user_segment: &segs,
            item_category: &cats,
        };
        let mut scratch = RankerScratch::default();
        let mut out = Vec::new();
        g.throughput(Throughput::Elements(batch as u64));
        g.bench_with_input(BenchmarkId::from_parameter(batch), &batch, |b, _| {
            b.iter(|| {
                ranker
                    .forward(black_box(&input), &mut scratch, &mut out)
                    .unwrap();
                black_box(out[0])
            });
        });
    }
    g.finish();
}

fn dense_layer(c: &mut Criterion) {
    let (batch, fan_in, fan_out) = (200usize, 128usize, 64usize);
    let w: Vec<f32> = (0..fan_in * fan_out)
        .map(|i| (i % 13) as f32 * 0.01)
        .collect();
    let bias = vec![0.1f32; fan_out];
    let x: Vec<f32> = (0..batch * fan_in).map(|i| (i % 7) as f32 * 0.1).collect();
    let layer = Linear::new(&w, bias.clone(), fan_in, fan_out, Activation::Relu);
    let mut y = vec![0.0f32; batch * fan_out];
    let mut g = c.benchmark_group("dense_200x128x64");
    g.throughput(Throughput::Elements((batch * fan_in * fan_out) as u64));
    g.bench_function("tiled_fma", |b| {
        b.iter(|| layer.forward(black_box(&x), batch, &mut y, fan_out));
    });
    g.bench_function("dot_per_output", |b| {
        b.iter(|| {
            for (xr, yr) in black_box(&x)
                .chunks_exact(fan_in)
                .zip(y.chunks_exact_mut(fan_out))
            {
                for ((o, wr), bb) in yr.iter_mut().zip(w.chunks_exact(fan_in)).zip(&bias) {
                    *o = (dot(xr, wr) + bb).max(0.0);
                }
            }
        });
    });
    g.finish();
}

criterion_group!(benches, ranker, dense_layer);
criterion_main!(benches);
