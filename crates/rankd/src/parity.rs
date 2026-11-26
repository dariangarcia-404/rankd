//! Numerical parity between the Rust forward passes and PyTorch.
//!
//! `export.py` writes random inputs and the float32 CPU outputs of the PyTorch
//! models to `parity.safetensors`; this module recomputes them in Rust.

use std::path::Path;

use crate::artifacts::{ArtifactError, Manifest, TensorFile};
use crate::model::{Ranker, RankerBatch, RankerScratch, UserTower};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErrorStats {
    pub n: usize,
    pub max_abs: f64,
    pub mean_abs: f64,
    /// Max of |a - b| / max(|b|, 1e-3).
    pub max_rel: f64,
}

impl ErrorStats {
    #[must_use]
    pub fn compare(ours: &[f32], reference: &[f32]) -> Self {
        assert_eq!(ours.len(), reference.len());
        let mut max_abs: f64 = 0.0;
        let mut sum_abs: f64 = 0.0;
        let mut max_rel: f64 = 0.0;
        for (&a, &b) in ours.iter().zip(reference) {
            let d = (f64::from(a) - f64::from(b)).abs();
            max_abs = max_abs.max(d);
            sum_abs += d;
            max_rel = max_rel.max(d / f64::from(b).abs().max(1e-3));
        }
        Self {
            n: ours.len(),
            max_abs,
            mean_abs: if ours.is_empty() {
                0.0
            } else {
                sum_abs / ours.len() as f64
            },
            max_rel,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParityReport {
    /// Ranker logits.
    pub ranker: ErrorStats,
    /// Ranker click probabilities (sigmoid of the logits).
    pub ranker_prob: ErrorStats,
    /// User tower embedding components.
    pub user_tower: ErrorStats,
}

/// Recomputes the parity fixture in `dir` with the Rust models.
pub fn check(dir: &Path) -> Result<ParityReport, ArtifactError> {
    let manifest = Manifest::load(dir)?;
    let ranker = Ranker::load(dir, &manifest)?;
    let tower = UserTower::load(dir, &manifest)?;
    let mut f = TensorFile::load(dir, &manifest.parity.file)?;
    let logits_ref = f.take_f32("ranker_logits", &[parity_rows(&f)?])?;
    let n = logits_ref.len();
    let dense = f.take_f32("dense", &[n, ranker.n_dense()])?;
    let user_id = f.take_ids("user_id", &[n], manifest.n_users)?;
    let item_id = f.take_ids("item_id", &[n], manifest.n_items)?;
    let user_segment = f.take_ids("user_segment", &[n], manifest.n_segments)?;
    let item_category = f.take_ids("item_category", &[n], manifest.n_categories)?;
    let user_ref = f.take_f32("user_embeddings", &[n, tower.dim()])?;

    let batch = RankerBatch {
        dense: &dense,
        user_id: &user_id,
        item_id: &item_id,
        user_segment: &user_segment,
        item_category: &item_category,
    };
    let mut logits = Vec::new();
    ranker
        .forward(&batch, &mut RankerScratch::default(), &mut logits)
        .map_err(|e| ArtifactError::Invalid(e.to_string()))?;

    let mut users = vec![0.0; n * tower.dim()];
    for (r, out) in users.chunks_exact_mut(tower.dim()).enumerate() {
        tower.embed(user_id[r], user_segment[r], out);
    }
    let sigmoid = |v: &[f32]| {
        v.iter()
            .map(|x| 1.0 / (1.0 + (-x).exp()))
            .collect::<Vec<f32>>()
    };
    Ok(ParityReport {
        ranker: ErrorStats::compare(&logits, &logits_ref),
        ranker_prob: ErrorStats::compare(&sigmoid(&logits), &sigmoid(&logits_ref)),
        user_tower: ErrorStats::compare(&users, &user_ref),
    })
}

fn parity_rows(f: &TensorFile) -> Result<usize, ArtifactError> {
    f.shape("ranker_logits")
        .and_then(|s| s.first().copied())
        .ok_or_else(|| ArtifactError::Invalid("parity fixture has no ranker_logits".into()))
}
