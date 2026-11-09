#![deny(warnings)]
#![forbid(unsafe_code)]
//! Shared plumbing of integration drivers (design §8.19.6): the policy-bound egress every
//! destination is sent through, the one classification of a destination's answer and the
//! request signing. Driver families depend on this crate and never on each other.

use std::sync::Arc;

pub mod classify;
pub mod destination;
pub mod egress;
pub mod schema;
pub mod sink;
pub mod tokens;

mod schema_table_gen;

pub use egress::{EgressConfig, EgressFactory, RESPONSE_LIMIT};
pub use tokens::{CloudTokens, TokenError};

/// What the composition root hands every driver constructor. Drivers that need a shared service
/// add it here when they land, so the generated registry keeps one constructor shape.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct DriverDeps {
    /// The token chain of the cloud sinks, `None` where the drivers use the SDK chains.
    pub cloud_tokens: Option<Arc<dyn CloudTokens>>,
}
