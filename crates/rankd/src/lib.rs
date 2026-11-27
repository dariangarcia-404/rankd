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
