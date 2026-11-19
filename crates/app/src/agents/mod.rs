//! The agent registry (design §8.23.7).

pub mod kill_switch;
pub mod service;

pub use kill_switch::{AgentCredentials, CredentialOwner, CredentialsUnavailable, Fired};
pub use service::{
    AgentDeps, AgentError, AgentService, AgentTimeouts, CredentialEdit, CredentialEdits,
    DiscoverRequest, DiscoveryMode, ListQuery, Listed, MASK, SEARCH_TOP_K_DEFAULT,
    SEARCH_TOP_K_MAX, SearchQuery,
};
