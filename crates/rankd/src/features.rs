//! In-memory feature store: per-user and per-item feature columns.
//!
//! Stored column-wise (struct of arrays). The ranker reads a handful of
//! columns for a few hundred candidate items per request, so each column read
//! touches only the cache lines it needs.

use std::path::Path;

use crate::artifacts::{ArtifactError, Manifest, TensorFile};

#[derive(Debug, Clone)]
pub struct FeatureStore {
    pub user_segment: Vec<u32>,
    pub user_log_activity: Vec<f32>,
    pub item_category: Vec<u32>,
    pub item_log_popularity: Vec<f32>,
    pub item_age: Vec<f32>,
}

impl FeatureStore {
    pub fn load(dir: &Path, manifest: &Manifest) -> Result<Self, ArtifactError> {
        let mut f = TensorFile::load(dir, &manifest.features.file)?;
        let (nu, ni) = (manifest.n_users, manifest.n_items);
        Ok(Self {
            user_segment: f.take_ids("user_segment", &[nu], manifest.n_segments)?,
            user_log_activity: f.take_f32("user_log_activity", &[nu])?,
            item_category: f.take_ids("item_category", &[ni], manifest.n_categories)?,
            item_log_popularity: f.take_f32("item_log_popularity", &[ni])?,
            item_age: f.take_f32("item_age", &[ni])?,
        })
    }

    #[must_use]
    pub fn n_users(&self) -> usize {
        self.user_segment.len()
    }

    #[must_use]
    pub fn n_items(&self) -> usize {
        self.item_category.len()
    }
}
