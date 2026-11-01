#![deny(warnings)]
#![forbid(unsafe_code)]
//! Pure domain rules and models; depends on no I/O crates.

pub mod authz;
pub mod billing;
pub mod cost;
pub mod credential;
pub mod error;
pub mod ids;
pub mod limits;
pub mod money;
pub mod net;
pub mod ratelimit;
pub mod resource;
pub mod router;
pub mod scope;
pub mod secret_ref;
mod serde_pairs;
pub mod state;
pub mod usage;

/// A persisted name that matches no variant of the target enum.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unknown variant `{0}`")]
pub struct UnknownVariant(pub String);
