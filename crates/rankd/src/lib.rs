//! rankd: a two-stage recommender serving engine.
//!
//! ```text
//! user id -> user tower -> HNSW top-N -> feature join -> DLRM scores -> MMR -> top-K
//! ```
//!
//! [`Engine`] owns everything needed to answer a request and is shared
//! read-only across threads; per-request buffers live in [`Scratch`].

pub mod artifacts;
pub mod features;
pub mod metrics;
pub mod mmr;
pub mod model;
pub mod parity;
pub mod pipeline;
pub mod server;

pub use pipeline::{
    Engine, EngineConfig, EngineError, Recommendation, Request, Response, Scratch, StageTimings,
};
