//! Loading the artifacts written by `train/rankd_train/export.py`.
//!
//! Every tensor is checked for dtype and shape against the manifest when it is
//! loaded, so a mismatched export fails at startup with a message naming the
//! tensor, never later with an index-out-of-bounds on the request path.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;

/// The export format version this build understands.
pub const FORMAT_VERSION: u32 = 1;

#[derive(Debug, thiserror::Error)]
pub enum ArtifactError {
    #[error("reading {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("parsing manifest {path}: {source}")]
    Manifest {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("manifest format version {found} is not supported (expected {FORMAT_VERSION})")]
    Version { found: u32 },
    #[error("{file}: {source}")]
    SafeTensors {
        file: String,
        #[source]
        source: safetensors::SafeTensorError,
    },
    #[error("{file}: tensor `{name}` is missing")]
    Missing { file: String, name: String },
    #[error("{file}: tensor `{name}` has dtype {found:?}, expected {expected:?}")]
    Dtype {
        file: String,
        name: String,
        found: Dtype,
        expected: Dtype,
    },
    #[error("{file}: tensor `{name}` has shape {found:?}, expected {expected:?}")]
    Shape {
        file: String,
        name: String,
        found: Vec<usize>,
        expected: Vec<usize>,
    },
    #[error("{0}")]
    Invalid(String),
}

#[derive(Debug, Clone, Deserialize)]
pub struct FileRef {
    pub file: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ItemEmbeddingsSpec {
    pub file: String,
    pub dim: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct UserTowerSpec {
    pub file: String,
    pub id_dim: usize,
    pub cat_dim: usize,
    pub hidden: usize,
    pub dim: usize,
    pub temperature: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RankerSpec {
    pub file: String,
    pub emb_dim: usize,
    /// Layer widths including the input, e.g. `[5, 64, 32]`.
    pub bottom: Vec<usize>,
    /// Layer widths including the input, e.g. `[42, 128, 64, 1]`.
    pub top: Vec<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Manifest {
    pub format_version: u32,
    pub n_users: usize,
    pub n_items: usize,
    pub n_segments: usize,
    pub n_categories: usize,
    pub dense_features: Vec<String>,
    pub item_embeddings: ItemEmbeddingsSpec,
    pub user_tower: UserTowerSpec,
    pub ranker: RankerSpec,
    pub features: FileRef,
    pub parity: FileRef,
    #[serde(default)]
    pub metrics: serde_json::Value,
}

/// The dense feature order the Rust side assembles. Must match
/// `DENSE_FEATURES` in `train/rankd_train/data.py`.
pub const DENSE_FEATURES: [&str; 5] = [
    "user_log_activity",
    "item_log_popularity",
    "item_age",
    "retrieval_score",
    "position",
];

impl Manifest {
    pub fn load(dir: &Path) -> Result<Self, ArtifactError> {
        let path = dir.join("manifest.json");
        let text = fs::read_to_string(&path).map_err(|source| ArtifactError::Io {
            path: path.clone(),
            source,
        })?;
        let manifest: Self = serde_json::from_str(&text)
            .map_err(|source| ArtifactError::Manifest { path, source })?;
        if manifest.format_version != FORMAT_VERSION {
            return Err(ArtifactError::Version {
                found: manifest.format_version,
            });
        }
        if manifest.dense_features != DENSE_FEATURES {
            return Err(ArtifactError::Invalid(format!(
                "dense feature order {:?} does not match this build's {:?}",
                manifest.dense_features, DENSE_FEATURES
            )));
        }
        Ok(manifest)
    }
}

/// Tensors from one safetensors file, copied into owned, typed buffers.
#[derive(Debug)]
pub struct TensorFile {
    name: String,
    f32s: HashMap<String, (Vec<usize>, Vec<f32>)>,
    i32s: HashMap<String, (Vec<usize>, Vec<i32>)>,
}

impl TensorFile {
    pub fn load(dir: &Path, file: &str) -> Result<Self, ArtifactError> {
        let path = dir.join(file);
        let bytes = fs::read(&path).map_err(|source| ArtifactError::Io { path, source })?;
        Self::parse(file, &bytes)
    }

    pub fn parse(file: &str, bytes: &[u8]) -> Result<Self, ArtifactError> {
        let st = SafeTensors::deserialize(bytes).map_err(|source| ArtifactError::SafeTensors {
            file: file.to_owned(),
            source,
        })?;
        let mut out = Self {
            name: file.to_owned(),
            f32s: HashMap::new(),
            i32s: HashMap::new(),
        };
        for (name, view) in st.tensors() {
            let shape = view.shape().to_vec();
            // safetensors is little-endian by specification.
            let (words, _) = view.data().as_chunks::<4>();
            match view.dtype() {
                Dtype::F32 => {
                    let data = words.iter().map(|w| f32::from_le_bytes(*w)).collect();
                    out.f32s.insert(name, (shape, data));
                }
                Dtype::I32 => {
                    let data = words.iter().map(|w| i32::from_le_bytes(*w)).collect();
                    out.i32s.insert(name, (shape, data));
                }
                // Other dtypes (e.g. int64 buffers) are not used by the
                // serving path; they are reported if something asks for them.
                _ => {}
            }
        }
        Ok(out)
    }

    fn check_shape(
        &self,
        name: &str,
        found: &[usize],
        expected: &[usize],
    ) -> Result<(), ArtifactError> {
        if found == expected {
            Ok(())
        } else {
            Err(ArtifactError::Shape {
                file: self.name.clone(),
                name: name.to_owned(),
                found: found.to_vec(),
                expected: expected.to_vec(),
            })
        }
    }

    fn missing(&self, name: &str, expected: Dtype) -> ArtifactError {
        if self.f32s.contains_key(name) || self.i32s.contains_key(name) {
            let found = if self.f32s.contains_key(name) {
                Dtype::F32
            } else {
                Dtype::I32
            };
            ArtifactError::Dtype {
                file: self.name.clone(),
                name: name.to_owned(),
                found,
                expected,
            }
        } else {
            ArtifactError::Missing {
                file: self.name.clone(),
                name: name.to_owned(),
            }
        }
    }

    /// The shape of a tensor, if present.
    #[must_use]
    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.f32s
            .get(name)
            .map(|(s, _)| s.as_slice())
            .or_else(|| self.i32s.get(name).map(|(s, _)| s.as_slice()))
    }

    /// Removes and returns an f32 tensor of exactly `shape`.
    pub fn take_f32(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>, ArtifactError> {
        let (found, data) = self
            .f32s
            .remove(name)
            .ok_or_else(|| self.missing(name, Dtype::F32))?;
        self.check_shape(name, &found, shape)?;
        Ok(data)
    }

    /// Removes and returns an i32 tensor of exactly `shape`.
    pub fn take_i32(&mut self, name: &str, shape: &[usize]) -> Result<Vec<i32>, ArtifactError> {
        let (found, data) = self
            .i32s
            .remove(name)
            .ok_or_else(|| self.missing(name, Dtype::I32))?;
        self.check_shape(name, &found, shape)?;
        Ok(data)
    }

    /// Like [`take_i32`](Self::take_i32), additionally requiring every value
    /// to lie in `0..upper`, and returning them as `u32` ids.
    pub fn take_ids(
        &mut self,
        name: &str,
        shape: &[usize],
        upper: usize,
    ) -> Result<Vec<u32>, ArtifactError> {
        let raw = self.take_i32(name, shape)?;
        raw.iter()
            .map(|&v| {
                usize::try_from(v)
                    .ok()
                    .filter(|&u| u < upper)
                    .map(|u| u as u32)
                    .ok_or_else(|| {
                        ArtifactError::Invalid(format!(
                            "{}: `{name}` value {v} outside 0..{upper}",
                            self.name
                        ))
                    })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_missing_and_misshapen_tensors() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny");
        let manifest = Manifest::load(&dir).unwrap();
        let mut f = TensorFile::load(&dir, &manifest.item_embeddings.file).unwrap();
        assert!(matches!(
            f.take_f32("item_embeddings", &[1, 2]),
            Err(ArtifactError::Shape { .. })
        ));
        let mut f = TensorFile::load(&dir, &manifest.features.file).unwrap();
        assert!(matches!(
            f.take_f32("nope", &[1]),
            Err(ArtifactError::Missing { .. })
        ));
        assert!(matches!(
            f.take_f32("item_category", &[manifest.n_items]),
            Err(ArtifactError::Dtype { .. })
        ));
        assert!(matches!(
            f.take_ids("item_category", &[manifest.n_items], 1),
            Err(ArtifactError::Invalid(_))
        ));
    }

    #[test]
    fn rejects_garbage_files() {
        assert!(matches!(
            TensorFile::parse("x", b"not a safetensors file"),
            Err(ArtifactError::SafeTensors { .. })
        ));
    }
}
