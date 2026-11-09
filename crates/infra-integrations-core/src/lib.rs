#![deny(warnings)]
#![forbid(unsafe_code)]
//! Shared plumbing of integration drivers (design §8.19.6): the policy-bound egress every
//! destination is sent through, the one classification of a destination's answer and the
//! request signing. Driver families depend on this crate and never on each other.

use std::sync::Arc;

use litellm_ports::egress::EgressProvider;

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
#[derive(Clone, Default)]
#[non_exhaustive]
pub struct DriverDeps {
    /// Egress for an origin the destination names only at send time (a presigned upload url, an
    /// OAuth token host). It applies the destination scope's url policy to that origin, so a driver
    /// never reaches an address its scope may not. `None` makes such a driver refuse to send.
    pub egress: Option<Arc<dyn EgressProvider>>,
    /// The token chain of the cloud sinks, `None` where the drivers use the SDK chains.
    pub cloud_tokens: Option<Arc<dyn CloudTokens>>,
}

impl std::fmt::Debug for DriverDeps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DriverDeps")
            .field("egress", &self.egress.is_some())
            .field("cloud_tokens", &self.cloud_tokens)
            .finish()
    }
}
