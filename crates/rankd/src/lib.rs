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
#[cfg(feature = "server")]
pub mod auth;
#[cfg(feature = "server")]
pub mod catalog;
pub mod features;
#[cfg(feature = "server")]
pub mod metrics;
pub mod mmr;
pub mod model;
pub mod parity;
#[cfg(feature = "server")]
pub mod pipeline;
#[cfg(feature = "server")]
pub mod server;
#[cfg(feature = "server")]
pub mod snapshot;
#[cfg(feature = "server")]
pub mod tls;
#[cfg(feature = "server")]
pub mod wal;

#[cfg(feature = "server")]
pub use catalog::{InsertError, NewItem};
#[cfg(feature = "server")]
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
