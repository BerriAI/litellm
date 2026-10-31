//! Explicit state machines (§6.6). Every transition is a function returning
//! `Result`; illegal combinations are reported, never ignored.

pub mod api_key;
pub mod async_job;
pub mod deployment;
pub mod license;
pub mod managed_resource;
pub mod mcp_session;
pub mod plugin;
pub mod request;
pub mod response;
pub mod session;

/// An event that is not legal in the current state; shared by all state machines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("invalid transition: event {event} in state {from}")]
pub struct InvalidTransition {
    pub from: &'static str,
    pub event: &'static str,
}
