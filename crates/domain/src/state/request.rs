//! Request lifecycle (§6.6). A cache hit or mock completes at step 5b without dispatch (§4.2).

use serde::{Deserialize, Serialize};

use super::InvalidTransition;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequestState {
    Accepted,
    Admitted,
    Dispatched,
    Streaming,
    Completed,
    Rejected,
    Failed,
    ClientCancelled,
    AbortedByPlugin,
    BlockedByGuardrail,
}

impl RequestState {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Accepted => "accepted",
            Self::Admitted => "admitted",
            Self::Dispatched => "dispatched",
            Self::Streaming => "streaming",
            Self::Completed => "completed",
            Self::Rejected => "rejected",
            Self::Failed => "failed",
            Self::ClientCancelled => "client_cancelled",
            Self::AbortedByPlugin => "aborted_by_plugin",
            Self::BlockedByGuardrail => "blocked_by_guardrail",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestEvent {
    Admit,
    Dispatch,
    FirstContent,
    Complete,
    Reject,
    Fail,
    ClientCancel,
    PluginAbort,
    GuardrailBlock,
}

impl RequestEvent {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Admit => "admit",
            Self::Dispatch => "dispatch",
            Self::FirstContent => "first_content",
            Self::Complete => "complete",
            Self::Reject => "reject",
            Self::Fail => "fail",
            Self::ClientCancel => "client_cancel",
            Self::PluginAbort => "plugin_abort",
            Self::GuardrailBlock => "guardrail_block",
        }
    }
}

pub fn transition(
    from: RequestState,
    event: RequestEvent,
) -> Result<RequestState, InvalidTransition> {
    use RequestEvent as E;
    use RequestState as S;
    match (from, event) {
        (S::Accepted, E::Admit) => Ok(S::Admitted),
        (S::Accepted, E::Reject) => Ok(S::Rejected),
        (S::Admitted, E::Dispatch) => Ok(S::Dispatched),
        (S::Admitted | S::Dispatched | S::Streaming, E::Complete) => Ok(S::Completed),
        (S::Dispatched, E::FirstContent) => Ok(S::Streaming),
        (S::Accepted | S::Admitted | S::Dispatched | S::Streaming, E::Fail) => Ok(S::Failed),
        (S::Accepted | S::Admitted | S::Dispatched | S::Streaming, E::ClientCancel) => {
            Ok(S::ClientCancelled)
        }
        (S::Accepted | S::Admitted | S::Dispatched | S::Streaming, E::PluginAbort) => {
            Ok(S::AbortedByPlugin)
        }
        (S::Accepted | S::Admitted, E::GuardrailBlock) => Ok(S::BlockedByGuardrail),
        _ => Err(InvalidTransition {
            from: from.name(),
            event: event.name(),
        }),
    }
}
