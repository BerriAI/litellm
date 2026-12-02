//! MCP gateway domain rules (design §8.10): tool name coding, server definitions, upstream
//! authentication variants, permission merge, filter chain, pinning, outcomes and prices. Pure
//! functions, no I/O.

pub mod auth;
pub mod continuation;
pub mod cursor;
pub mod event_id;
pub mod exposure;
pub mod filter;
pub mod name;
pub mod openapi;
pub mod outcome;
pub mod permission;
pub mod pin;
pub mod price;
pub mod server;
pub mod semantic;
pub mod session;
pub mod stdio;
pub mod variable;

/// A server-to-client JSON-RPC notification or request carried on a session stream.
#[derive(Clone, PartialEq)]
pub struct ServerEvent {
    pub method: String,
    pub params: serde_json::Value,
}

impl std::fmt::Debug for ServerEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ServerEvent")
            .field("method", &self.method)
            .finish_non_exhaustive()
    }
}
