#![deny(warnings)]
#![forbid(unsafe_code)]
//! Upstream MCP client side (design §8.10.9): rmcp over the single outbound HTTP client.

pub mod auth;
pub mod connector;
pub mod events;
pub mod handoff;
pub mod http;
pub mod manager;
pub mod oauth;
pub mod openapi;
pub mod ownership;
pub mod relay;
pub mod sse;
pub mod stdio;
pub mod store;

mod failure;
mod sse_limit;

pub use auth::{
    AuthBuildError, BuiltAuth, HeaderBuilder, HeaderSpec, InboundHeaders, JwtSigner,
    McpUpstreamHeaders, McpUpstreamTokens, ResolvedSecret, SigV4Signer,
};
pub use connector::{ConnectorConfig, McpUpstreamConnector, credential_fingerprint};
pub use events::{EventStoreFault, GatewayEventStore, SessionScope};
pub use failure::FailureClass;
pub use handoff::{ClientResponseSink, InstanceChannel, spawn_listener};
pub use http::{BackendCredential, BackendError, BackendLimits, GatewayHttpBackend};
pub use manager::{GatewaySessionConfig, GatewaySessionManager, ManagerError, ResponseRoute};
pub use openapi::{
    OpenApiConfig, OpenApiConnector, OpenApiSpecSource, RepoSpecSource, SpecLoadError,
};
pub use ownership::{OwnershipConfig, OwnershipLayer, OwnershipService, SessionOrigin};
pub use relay::{InstanceRevoker, RedisLegacyRelay};
pub use sse::{LegacySseTransport, SseContext, SseError};
pub use stdio::{RoutedConnector, StdioConnectorConfig, StdioUpstreamConnector};
pub use store::{GatewaySessionStore, SessionStoreFault};
