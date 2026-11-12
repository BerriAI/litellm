#![deny(warnings)]
#![forbid(unsafe_code)]
//! Upstream MCP client side (design §8.10.9): rmcp over the single outbound HTTP client.

pub mod auth;
pub mod connector;
pub mod events;
pub mod http;
pub mod oauth;
pub mod sse;
pub mod store;

mod failure;
mod sse_limit;

pub use auth::{
    AuthBuildError, BuiltAuth, HeaderBuilder, HeaderSpec, InboundHeaders, ResolvedSecret,
    SigV4Signer,
};
pub use connector::{ConnectorConfig, McpUpstreamConnector, credential_fingerprint};
pub use events::{EventStoreFault, GatewayEventStore, SessionScope};
pub use failure::FailureClass;
pub use http::{BackendCredential, BackendError, BackendLimits, GatewayHttpBackend};
pub use sse::{LegacySseTransport, SseContext, SseError};
pub use store::{GatewaySessionStore, SessionStoreFault};
