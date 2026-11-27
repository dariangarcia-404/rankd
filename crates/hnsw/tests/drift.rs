//! Codebook drift: vectors inserted after the SQ8 ranges or PQ centroids
//! were learned, from a region the build data never covered, are encoded
//! badly; the drift measure sees it, and retraining restores recall.

use rankd_hnsw::{Hnsw, HnswParams, Metric, Quantization, exact_search, normalize, recall_at_k};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn gauss(&mut self) -> f32 {
        let s: f32 = (0..4)
            .map(|_| (self.next() >> 40) as f32 / (1u64 << 24) as f32)
            .sum();
        (s - 2.0) * 3f32.sqrt()
    }
}

const DIM: usize = 32;

/// `n` unit vectors around `clusters` random centres whose energy lies in
/// dimensions `dims` (the rest is small noise).
fn clustered(rng: &mut Rng, n: usize, clusters: usize, dims: std::ops::Range<usize>) -> Vec<f32> {
    let centres: Vec<Vec<f32>> = (0..clusters)
        .map(|_| {
            (0..DIM)
                .map(|d| if dims.contains(&d) { rng.gauss() } else { 0.0 })
                .collect()
        })
        .collect();
    let mut out = Vec::with_capacity(n * DIM);
    for i in 0..n {
        let c = &centres[i % clusters];
        let mut v: Vec<f32> = c
            .iter()
            .enumerate()
            .map(|(d, &x)| {
                let spread = if dims.contains(&d) { 0.35 } else { 0.02 };
                x + spread * rng.gauss()
            })
            .collect();
        normalize(&mut v);
        out.extend(v);
    }
    out
}

fn recall(index: &Hnsw, all: &[f32], queries: &[f32], k: usize, ef: usize) -> f64 {
    let mut total = 0.0;
    for q in queries.as_chunks::<DIM>().0 {
        let truth = exact_search(all, DIM, Metric::InnerProduct, q, k);
        total += recall_at_k(&index.search(q, k, ef), &truth);
    }
    total / (queries.len() / DIM) as f64
}

#[test]
fn retraining_restores_recall_on_drifted_inserts() {
    let params = HnswParams {
        m: 8,
        ef_construction: 100,
        metric: Metric::InnerProduct,
        threads: 2,
        ..HnswParams::default()
    };
    for (quantization, ef) in [
        (Quantization::Sq8, 16),
        (Quantization::Pq { subspaces: 8 }, 32),
    ] {
        let mut rng = Rng(0x00C0_FFEE);
        // Build data lives in dimensions 0..16; the inserts in 16..32.
        let old = clustered(&mut rng, 3_000, 30, 0..16);
        let new = clustered(&mut rng, 1_500, 15, 16..32);
        let base = Hnsw::build(
            old.clone(),
            DIM,
            &HnswParams {
                quantization,
                ..params.clone()
            },
        )
        .unwrap();
        let undrifted = base.extend(&old[..300 * DIM], &params).unwrap();
        let grown = base.extend(&new, &params).unwrap();
        let mut all = old.clone();
        all.extend_from_slice(&new);
        // Queries near the new items.
        let queries: Vec<f32> = new
            .as_chunks::<DIM>()
            .0
            .iter()
            .step_by(15)
            .flat_map(|v| {
                let mut q: Vec<f32> = v.iter().map(|&x| x + 0.05 * rng.gauss()).collect();
                normalize(&mut q);
                q
            })
            .collect();

        let in_dist = undrifted.quantization_drift().unwrap();
        let drift = grown.quantization_drift().unwrap();
        let before = recall(&grown, &all, &queries, 10, ef);
        let retrained = grown.retrain_quantization(2).unwrap();
        let after = recall(&retrained, &all, &queries, 10, ef);
        let f32_walk = recall(
            &retrained
                .clone()
                .with_quantization(Quantization::None)
                .unwrap(),
            &all,
            &queries,
            10,
            ef,
        );
        let fresh = Hnsw::build(
            all.clone(),
            DIM,
            &HnswParams {
                quantization,
                ..params.clone()
            },
        )
        .unwrap();
        let fresh_recall = recall(&fresh, &all, &queries, 10, ef);
        eprintln!(
            "{quantization:?} ef={ef}: drift ratio in-distribution {:.2}, drifted {:.1}; \
             recall@10 before {before:.3}, after retraining {after:.3}, \
             f32 walk {f32_walk:.3}, fresh build {fresh_recall:.3}",
            in_dist.ratio(),
            drift.ratio()
        );
        assert!(in_dist.ratio() < 1.5, "{in_dist:?}");
        assert_eq!(drift.new_items, 1_500);
        assert!(drift.ratio() > 4.0, "{drift:?}");
        assert!(after > before + 0.05, "{before} -> {after}");
        assert!(
            after >= fresh_recall - 0.02,
            "{after} vs fresh {fresh_recall}"
        );
        let d = retrained.quantization_drift().unwrap();
        assert_eq!(d.new_items, 0);
        retrained.check_invariants().unwrap();
    }
}
