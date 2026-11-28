//! DLRM-style ranker, mirroring `DLRM.forward` in `train/rankd_train/models.py`.

use std::path::Path;

use rankd_hnsw::distance::dot;

use super::linear::{Activation, Embedding, Linear, padded};
use crate::artifacts::{ArtifactError, Manifest, TensorFile};

/// Number of vectors entering the interaction: the bottom-MLP output plus four
/// sparse embeddings (user id, item id, user segment, item category).
const N_VEC: usize = 5;
/// Strict upper triangle of the 5 x 5 Gram matrix.
const N_INTER: usize = N_VEC * (N_VEC - 1) / 2;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum RankError {
    #[error("batch columns disagree: dense has {dense_rows} rows, ids have {ids} entries")]
    ShapeMismatch { dense_rows: usize, ids: usize },
    #[error("dense input length {len} is not a multiple of {n_dense}")]
    DenseShape { len: usize, n_dense: usize },
    #[error("{table} id {id} out of range (table has {rows} rows)")]
    IdOutOfRange {
        table: &'static str,
        id: u32,
        rows: usize,
    },
}

/// One batch of ranker inputs, column-wise. `dense` is row-major
/// `[batch, n_dense]` in the manifest's feature order, unstandardised.
#[derive(Debug, Clone, Copy)]
pub struct RankerBatch<'a> {
    pub dense: &'a [f32],
    pub user_id: &'a [u32],
    pub item_id: &'a [u32],
    pub user_segment: &'a [u32],
    pub item_category: &'a [u32],
}

impl RankerBatch<'_> {
    #[must_use]
    pub fn len(&self) -> usize {
        self.item_id.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.item_id.is_empty()
    }
}

/// Reusable activation buffers. Grow to the largest batch seen, then the
/// forward pass allocates nothing.
#[derive(Debug, Default)]
pub struct RankerScratch {
    a: Vec<f32>,
    b: Vec<f32>,
    top_in: Vec<f32>,
}

/// Sizes `buf` to `len` zeros. Zeroing keeps the padding columns at zero.
fn zeroed(buf: &mut Vec<f32>, len: usize) -> &mut [f32] {
    buf.clear();
    buf.resize(len, 0.0);
    buf
}

#[derive(Debug, Clone)]
pub struct Ranker {
    n_dense: usize,
    emb_dim: usize,
    dense_mean: Vec<f32>,
    dense_inv_std: Vec<f32>,
    user_id: Embedding,
    item_id: Embedding,
    user_segment: Embedding,
    item_category: Embedding,
    bottom: Vec<Linear>,
    top: Vec<Linear>,
}

impl Ranker {
    pub fn load(dir: &Path, manifest: &Manifest) -> Result<Self, ArtifactError> {
        Self::from_tensors(TensorFile::load(dir, &manifest.ranker.file)?, manifest)
    }

    /// Builds the ranker from an already parsed tensor file (for callers
    /// without a filesystem, such as the wasm32 demo), with the same checks
    /// as [`load`](Self::load).
    pub fn from_tensors(mut f: TensorFile, manifest: &Manifest) -> Result<Self, ArtifactError> {
        let spec = &manifest.ranker;
        let d = spec.emb_dim;
        let n_dense = manifest.dense_features.len();
        if spec.bottom.first() != Some(&n_dense) || spec.bottom.last() != Some(&d) {
            return Err(ArtifactError::Invalid(format!(
                "ranker bottom MLP {:?} must map {n_dense} dense features to emb_dim {d}",
                spec.bottom
            )));
        }
        if spec.top.first() != Some(&(d + N_INTER)) || spec.top.last() != Some(&1) {
            return Err(ArtifactError::Invalid(format!(
                "ranker top MLP {:?} must map {} inputs to 1 logit",
                spec.top,
                d + N_INTER
            )));
        }
        let mut table = |name: &str, rows: usize| -> Result<Embedding, ArtifactError> {
            Ok(Embedding::new(
                f.take_f32(&format!("{name}.weight"), &[rows, d])?,
                rows,
                d,
            ))
        };
        let user_id = table("user_id", manifest.n_users)?;
        // One extra row, the mean item embedding, scores items inserted at
        // serving time (see `cold_start_item`).
        let item_id = table("item_id", manifest.n_items)?.with_mean_row();
        let user_segment = table("user_segment", manifest.n_segments)?;
        let item_category = table("item_category", manifest.n_categories)?;

        let mut mlp = |prefix: &str,
                       dims: &[usize],
                       last_act: Activation|
         -> Result<Vec<Linear>, ArtifactError> {
            let n = dims.len() - 1;
            (0..n)
                .map(|i| {
                    let (fan_in, fan_out) = (dims[i], dims[i + 1]);
                    let w = f.take_f32(&format!("{prefix}.{i}.weight"), &[fan_out, fan_in])?;
                    let b = f.take_f32(&format!("{prefix}.{i}.bias"), &[fan_out])?;
                    let act = if i + 1 == n {
                        last_act
                    } else {
                        Activation::Relu
                    };
                    Ok(Linear::new(&w, b, fan_in, fan_out, act))
                })
                .collect()
        };
        // DLRM applies ReLU after every bottom layer, including the last.
        let bottom = mlp("bottom", &spec.bottom, Activation::Relu)?;
        let top = mlp("top", &spec.top, Activation::Identity)?;

        let dense_mean = f.take_f32("dense_mean", &[n_dense])?;
        let dense_std = f.take_f32("dense_std", &[n_dense])?;
        if let Some(s) = dense_std.iter().find(|s| !(s.is_finite() && **s > 0.0)) {
            return Err(ArtifactError::Invalid(format!("dense_std contains {s}")));
        }
        Ok(Self {
            n_dense,
            emb_dim: d,
            dense_mean,
            dense_inv_std: dense_std.iter().map(|s| 1.0 / s).collect(),
            user_id,
            item_id,
            user_segment,
            item_category,
            bottom,
            top,
        })
    }

    /// The item-id row used for items the ranker was not trained on (the
    /// mean of the trained item embeddings).
    #[must_use]
    pub fn cold_start_item(&self) -> u32 {
        (self.item_id.rows() - 1) as u32
    }

    #[must_use]
    pub fn n_dense(&self) -> usize {
        self.n_dense
    }

    /// Multiply-adds per scored candidate, for reporting throughput.
    #[must_use]
    pub fn macs_per_row(&self) -> usize {
        let mlp: usize = self
            .bottom
            .iter()
            .chain(&self.top)
            .map(|l| l.in_dim() * l.out_dim())
            .sum();
        mlp + N_INTER * self.emb_dim
    }

    #[must_use]
    pub fn parameter_bytes(&self) -> usize {
        let tables = [
            &self.user_id,
            &self.item_id,
            &self.user_segment,
            &self.item_category,
        ];
        let mlp: usize = self
            .bottom
            .iter()
            .chain(&self.top)
            .map(|l| (l.in_dim() + 1) * l.out_dim())
            .sum();
        tables.iter().map(|t| t.bytes()).sum::<usize>() + mlp * size_of::<f32>()
    }

    fn validate(&self, batch: &RankerBatch<'_>) -> Result<(), RankError> {
        let n = batch.len();
        if !batch.dense.len().is_multiple_of(self.n_dense) {
            return Err(RankError::DenseShape {
                len: batch.dense.len(),
                n_dense: self.n_dense,
            });
        }
        let dense_rows = batch.dense.len() / self.n_dense;
        for len in [
            dense_rows,
            batch.user_id.len(),
            batch.user_segment.len(),
            batch.item_category.len(),
        ] {
            if len != n {
                return Err(RankError::ShapeMismatch { dense_rows, ids: n });
            }
        }
        let checks: [(&'static str, &[u32], &Embedding); 4] = [
            ("user", batch.user_id, &self.user_id),
            ("item", batch.item_id, &self.item_id),
            ("segment", batch.user_segment, &self.user_segment),
            ("category", batch.item_category, &self.item_category),
        ];
        for (table, ids, emb) in checks {
            if let Some(&id) = ids.iter().find(|&&id| id as usize >= emb.rows()) {
                return Err(RankError::IdOutOfRange {
                    table,
                    id,
                    rows: emb.rows(),
                });
            }
        }
        Ok(())
    }

    /// Scores a batch, writing one logit per row to `logits` (resized).
    pub fn forward(
        &self,
        batch: &RankerBatch<'_>,
        scratch: &mut RankerScratch,
        logits: &mut Vec<f32>,
    ) -> Result<(), RankError> {
        self.validate(batch)?;
        let n = batch.len();
        let d = self.emb_dim;

        // 1. Standardise dense features into a padded buffer.
        let stride0 = self.bottom[0].in_stride();
        let x = zeroed(&mut scratch.a, n * stride0);
        for (dst, src) in x
            .chunks_exact_mut(stride0)
            .zip(batch.dense.chunks_exact(self.n_dense))
        {
            for ((o, &v), (&m, &s)) in dst
                .iter_mut()
                .zip(src)
                .zip(self.dense_mean.iter().zip(&self.dense_inv_std))
            {
                *o = (v - m) * s;
            }
        }

        // 2. Bottom MLP. The last layer writes straight into the first `d`
        //    columns of the top MLP's input buffer.
        let top_stride = self.top[0].in_stride();
        let (mut cur, mut next) = (&mut scratch.a, &mut scratch.b);
        for (i, layer) in self.bottom.iter().enumerate() {
            if i + 1 == self.bottom.len() {
                let out = zeroed(&mut scratch.top_in, n * top_stride);
                layer.forward(cur, n, out, top_stride);
            } else {
                let stride = padded(layer.out_dim());
                let out = zeroed(next, n * stride);
                layer.forward(cur, n, out, stride);
                std::mem::swap(&mut cur, &mut next);
            }
        }

        // 3. Pairwise dot products of [x, user, item, segment, category],
        //    in row-major upper-triangle order (matches torch.triu_indices).
        for (r, row) in scratch.top_in.chunks_exact_mut(top_stride).enumerate() {
            let (xs, inter) = row.split_at_mut(d);
            let v: [&[f32]; N_VEC] = [
                xs,
                self.user_id.row(batch.user_id[r]),
                self.item_id.row(batch.item_id[r]),
                self.user_segment.row(batch.user_segment[r]),
                self.item_category.row(batch.item_category[r]),
            ];
            let mut k = 0;
            for i in 0..N_VEC {
                for j in i + 1..N_VEC {
                    inter[k] = dot(v[i], v[j]);
                    k += 1;
                }
            }
        }

        // 4. Top MLP, ping-ponging between the two scratch buffers; the last
        //    layer has a single output column and writes the logits.
        #[derive(Clone, Copy)]
        enum Buf {
            TopIn,
            A,
            B,
        }
        let mut input = Buf::TopIn;
        let last = self.top.len() - 1;
        for (i, layer) in self.top.iter().enumerate() {
            let target = if matches!(input, Buf::A) {
                Buf::B
            } else {
                Buf::A
            };
            let (src, dst) = match (input, target) {
                (Buf::TopIn, _) => (&scratch.top_in, &mut scratch.a),
                (Buf::A, _) => (&scratch.a, &mut scratch.b),
                (Buf::B, _) => (&scratch.b, &mut scratch.a),
            };
            if i == last {
                logits.clear();
                logits.resize(n, 0.0);
                layer.forward(src, n, logits, 1);
            } else {
                let stride = padded(layer.out_dim());
                layer.forward(src, n, zeroed(dst, n * stride), stride);
                input = target;
            }
        }
        Ok(())
    }
}
