//! MCP session lifecycle (§6.6, §8.10.5). A terminated session stays as a tombstone until idle timeout.

use serde::{Deserialize, Serialize};

use super::InvalidTransition;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpSessionState {
    Active,
    Terminated,
}

impl McpSessionState {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Terminated => "terminated",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpSessionEvent {
    Terminate,
}

impl McpSessionEvent {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Terminate => "terminate",
        }
    }
}

pub fn transition(
    from: McpSessionState,
    event: McpSessionEvent,
) -> Result<McpSessionState, InvalidTransition> {
    use McpSessionEvent as E;
    use McpSessionState as S;
    match (from, event) {
        (S::Active, E::Terminate) => Ok(S::Terminated),
        _ => Err(InvalidTransition {
            from: from.name(),
            event: event.name(),
        }),
    }
}
