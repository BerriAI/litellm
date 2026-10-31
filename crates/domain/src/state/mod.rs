//! Explicit state machines (§6.6). Every transition is a function returning
//! `Result`; illegal combinations are reported, never ignored.

pub mod api_key;
pub mod deployment;
pub mod plugin;
pub mod request;

/// An event that is not legal in the current state; shared by all state machines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("invalid transition: event {event} in state {from}")]
pub struct InvalidTransition {
    pub from: &'static str,
    pub event: &'static str,
}
