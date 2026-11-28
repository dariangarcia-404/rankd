//! rankd: a two-stage recommender serving engine.
//!
//! ```text
//! user id -> user tower -> HNSW top-N -> feature join -> DLRM scores -> MMR -> top-K
//! ```
//!
//! [`Engine`] owns everything needed to answer a request and is shared
//! across threads; the item catalog grows at runtime without locking
//! readers ([`catalog`]). Per-request buffers live in [`Scratch`].

pub mod artifacts;
pub mod auth;
pub mod catalog;
pub mod features;
pub mod metrics;
pub mod mmr;
pub mod model;
pub mod parity;
pub mod pipeline;
pub mod server;
pub mod snapshot;
pub mod tls;
pub mod wal;

pub use catalog::{InsertError, NewItem};
pub use pipeline::{
    Engine, EngineConfig, EngineError, Recommendation, ReplayReport, Request, Response, Scratch,
    StageTimings, VectorStorage, WalConfig,
};

/// The index build seed for trial `seed` of a repeated benchmark (0: the
/// library default); `rankd serve --build-seed`, `loadgen` and
/// `index-bench --seed` derive the same graph from the same number.
#[must_use]
pub fn build_seed(seed: u64) -> u64 {
    rankd_hnsw::HnswParams::default().seed ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}
