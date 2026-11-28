//! Per-server list outcomes (design §8.10.6): a sanitized class, never a URL or a body.

use serde::Serialize;

use crate::ids::McpServerId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ServerOutcome {
    Ok { tool_count: u32 },
    Timeout,
    Unreachable,
    UpstreamError,
    AuthRequired,
    Internal,
}

impl ServerOutcome {
    pub fn is_ok(&self) -> bool {
        matches!(self, ServerOutcome::Ok { .. })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Summary {
    AllOk,
    Partial,
    AllFailed,
}

pub fn summarize(outcomes: &[(McpServerId, ServerOutcome)]) -> Summary {
    let ok = outcomes.iter().filter(|(_, o)| o.is_ok()).count();
    match (ok, outcomes.len()) {
        (_, 0) => Summary::AllOk,
        (0, _) => Summary::AllFailed,
        (n, total) if n == total => Summary::AllOk,
        _ => Summary::Partial,
    }
}
