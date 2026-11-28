//! The user side of the two-tower model, mirroring `Tower.forward` in
//! `train/rankd_train/models.py`: `normalize(fc2(relu(fc1([id_emb; seg_emb]))))`.

use std::path::Path;

use rankd_hnsw::distance::norm_squared;

use super::linear::{Activation, Embedding, Linear, padded};
use crate::artifacts::{ArtifactError, Manifest, TensorFile};

#[derive(Debug, Clone)]
pub struct UserTower {
    id_emb: Embedding,
    seg_emb: Embedding,
    fc1: Linear,
    fc2: Linear,
}

impl UserTower {
    pub fn load(dir: &Path, manifest: &Manifest) -> Result<Self, ArtifactError> {
        Self::from_tensors(TensorFile::load(dir, &manifest.user_tower.file)?, manifest)
    }

    /// Builds the tower from an already parsed tensor file, with the same
    /// checks as [`load`](Self::load).
    pub fn from_tensors(mut f: TensorFile, manifest: &Manifest) -> Result<Self, ArtifactError> {
        let s = &manifest.user_tower;
        let id_emb = Embedding::new(
            f.take_f32("id_emb.weight", &[manifest.n_users, s.id_dim])?,
            manifest.n_users,
            s.id_dim,
        );
        let seg_emb = Embedding::new(
            f.take_f32("cat_emb.weight", &[manifest.n_segments, s.cat_dim])?,
            manifest.n_segments,
            s.cat_dim,
        );
        let fan_in = s.id_dim + s.cat_dim;
        let fc1 = Linear::new(
            &f.take_f32("fc1.weight", &[s.hidden, fan_in])?,
            f.take_f32("fc1.bias", &[s.hidden])?,
            fan_in,
            s.hidden,
            Activation::Relu,
        );
        let fc2 = Linear::new(
            &f.take_f32("fc2.weight", &[s.dim, s.hidden])?,
            f.take_f32("fc2.bias", &[s.dim])?,
            s.hidden,
            s.dim,
            Activation::Identity,
        );
        if s.dim != manifest.item_embeddings.dim {
            return Err(ArtifactError::Invalid(format!(
                "user tower dim {} != item embedding dim {}",
                s.dim, manifest.item_embeddings.dim
            )));
        }
        Ok(Self {
            id_emb,
            seg_emb,
            fc1,
            fc2,
        })
    }

    #[must_use]
    pub fn dim(&self) -> usize {
        self.fc2.out_dim()
    }

    #[must_use]
    pub fn n_users(&self) -> usize {
        self.id_emb.rows()
    }

    #[must_use]
    pub fn n_segments(&self) -> usize {
        self.seg_emb.rows()
    }

    /// Computes the L2-normalised embedding of one user into `out`.
    ///
    /// # Panics
    /// Panics if `user` or `segment` is out of range or `out.len() != dim()`;
    /// the pipeline validates both before calling.
    pub fn embed(&self, user: u32, segment: u32, out: &mut [f32]) {
        assert_eq!(out.len(), self.dim(), "output dimension");
        let id_dim = self.id_emb.dim();
        let mut x = vec![0.0f32; self.fc1.in_stride()];
        x[..id_dim].copy_from_slice(self.id_emb.row(user));
        x[id_dim..id_dim + self.seg_emb.dim()].copy_from_slice(self.seg_emb.row(segment));
        let hidden = padded(self.fc1.out_dim());
        let mut h = vec![0.0f32; hidden];
        self.fc1.forward(&x, 1, &mut h, hidden);
        let dim = out.len();
        self.fc2.forward(&h, 1, out, dim);
        // torch.nn.functional.normalize: x / max(||x||, eps), eps = 1e-12.
        let inv = 1.0 / norm_squared(out).sqrt().max(1e-12);
        for v in out {
            *v *= inv;
        }
    }
}
