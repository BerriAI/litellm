#![deny(warnings)]
#![forbid(unsafe_code)]
// PF5: the only crate allowed to build reqwest clients (clippy.toml bans it everywhere else).
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]
//! The single outbound HTTP client (§8.14): every request passes `UrlPolicy` on the URL and on
//! every address the host resolves to, and the connection is made only to the checked addresses.

mod agent_outbound;
mod client;
mod documents;
mod error;
pub mod k8s;
pub mod multipart;
pub mod passthrough;
pub mod passthrough_socket;
mod policy;
pub mod record;
mod resolver;
pub mod runner;
mod stream;
mod txt;
pub mod ui_plugin;
mod upload;
pub mod ws;

pub use agent_outbound::HttpAgentOutbound;
pub use client::{
    ClientIdentity, ClientTimeouts, ConnectionReuse, Egress, HttpClients, HttpConfig,
    OrgHostnameTargets, OutboundClient, OutboundResponse, PoolKey, TlsProfile, TrustRoots,
};
pub use documents::HttpDocumentFetcher;
pub use error::{HttpError, PolicyViolation};
pub use policy::UrlPolicy;
pub use resolver::{Lookup, NameResolver, PolicyLookup, ResolveError, SystemResolver};
pub use txt::TxtResolver;
pub use upload::{UploadBody, UploadSource};
