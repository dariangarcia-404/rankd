//! Pure-Rust forward passes for the exported PyTorch models.
//!
//! The ops needed are small: embedding lookup, dense layers, ReLU, pairwise
//! dot products and L2 normalisation. Writing them directly keeps the serving
//! binary free of a C++ runtime, lets the ranker reuse buffers across requests
//! with no allocation, and makes the numerics easy to audit against PyTorch.

mod linear;
mod ranker;
mod user_tower;

pub use linear::{Activation, Embedding, Linear, PAD, padded};
pub use ranker::{RankError, Ranker, RankerBatch, RankerScratch};
pub use user_tower::UserTower;
