//! Background Responses rules (design §8.18.4.1): which requests may run in the background, what
//! a cancel does to a resource in each state, and what the loss of the executor makes of one.

use super::store_policy::{StorePolicy, effective_store};
use crate::state::response::{ResponseEvent, ResponseState};

/// `error.code` of a resource whose executor was lost (the lease expired, the upstream stream
/// cannot be resumed).
pub const GATEWAY_EXECUTION_LOST: &str = "gateway_execution_lost";
/// `error.code` of a resource still running when the shutdown grace ran out.
pub const GATEWAY_SHUTDOWN: &str = "gateway_shutdown";
/// `incomplete_details.reason` of a resource whose cancellation nobody confirmed: the executor
/// did not answer, so nothing proves the upstream stopped.
pub const CANCELLATION_UNCONFIRMED: &str = "cancellation_unconfirmed";

/// Why a request for background mode is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackgroundRefusal {
    /// The response would not be stored: the client said `store=false`, the team forces it, or the
    /// caller has no owner the resource could belong to.
    RequiresStore,
}

/// Whether a request with `background=true` may run: the resource is materialised as a row while
/// it generates, so it must be stored (`stored_owner`: the caller has a key and an owner).
pub fn admit_background(
    requested_store: Option<bool>,
    policy: &StorePolicy,
    stored_owner: bool,
) -> Result<(), BackgroundRefusal> {
    if effective_store(requested_store, policy) && stored_owner {
        Ok(())
    } else {
        Err(BackgroundRefusal::RequiresStore)
    }
}

/// Whether the resource is still being generated (a row of a background response that has no
/// terminal state yet).
pub fn is_generating(state: ResponseState) -> bool {
    matches!(state, ResponseState::Queued | ResponseState::InProgress)
}

/// What `POST /v1/responses/{id}/cancel` does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CancelAction {
    /// A generating background resource: record the request and tell the executor.
    Request,
    /// A resource that already has a terminal state: answer with it, changing nothing.
    Final,
    /// A resource whose generation the gateway does not run in the background: refused.
    NotBackground,
}

/// The action for a resource in `state` (an effective state the caller may address).
pub fn cancel_action(background: bool, state: ResponseState) -> CancelAction {
    if !is_generating(state) {
        CancelAction::Final
    } else if background {
        CancelAction::Request
    } else {
        CancelAction::NotBackground
    }
}

/// What the loss of the executor of a generating resource makes of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Loss {
    /// Nobody asked to cancel: the resource failed (`gateway_execution_lost`).
    ExecutorLost,
    /// A cancel was requested and the executor never confirmed it: the resource is cancelled
    /// (`cancellation_unconfirmed`).
    CancellationUnconfirmed,
}

impl Loss {
    /// The lifecycle event the loss applies to the resource.
    pub fn event(self) -> ResponseEvent {
        match self {
            Loss::ExecutorLost => ResponseEvent::ExecutorLost,
            Loss::CancellationUnconfirmed => ResponseEvent::Cancel,
        }
    }
}

/// The loss to apply to a resource in `state`, `None` when it already reached a terminal state
/// (a resource the executor did finish is never changed by recovery).
pub fn loss_of(state: ResponseState, cancel_requested: bool) -> Option<Loss> {
    if !is_generating(state) {
        return None;
    }
    Some(if cancel_requested {
        Loss::CancellationUnconfirmed
    } else {
        Loss::ExecutorLost
    })
}
