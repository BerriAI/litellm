//! The error of a pipeline run (design §6.5). The protocol-specific response mapping lives in
//! `api-http` (plan Task 24); this type only says what went wrong.

use litellm_domain::controls::ControlError;
use litellm_domain::ids::ModelGroupId;
use litellm_ports::provider::{Protocol, UpstreamError};

use crate::admission::AdmissionFailure;
use crate::auth::AuthError;
use crate::bridge::BridgeError;
use crate::plugins::PluginRejection;
use crate::router::RouterError;

#[derive(Debug, thiserror::Error)]
pub enum AppError {
    #[error(transparent)]
    Auth(#[from] AuthError),
    #[error(transparent)]
    Control(#[from] ControlError),
    #[error("invalid request: {reason}")]
    InvalidRequest { reason: String },
    #[error(transparent)]
    Admission(#[from] AdmissionFailure),
    #[error("model not found")]
    ModelNotFound,
    /// The resolved group's stored settings do not load (E-T9-1).
    #[error("model group {group} is unavailable")]
    ModelUnavailable { group: ModelGroupId },
    #[error(transparent)]
    Routing(#[from] RouterError),
    /// The last failure of the attempts that were made.
    #[error(transparent)]
    Upstream(#[from] UpstreamError),
    #[error(transparent)]
    Plugin(#[from] PluginRejection),
    /// The request cannot be bridged to the target protocol (a client error).
    #[error(transparent)]
    Bridge(#[from] BridgeError),
    /// A blocking `during_call` plugin was stopped before its verdict, so the verdict cannot be
    /// attributed to one plugin (E-T18-1).
    #[error("a plugin check did not complete")]
    PluginAborted,
    /// The ledger did not confirm the settlement after the retries; nothing was returned.
    #[error("settlement was not confirmed")]
    SettlementUnavailable,
    /// The ledger left operations uncertain; they await manual resolution (§8.7.1).
    #[error("settlement left operations uncertain")]
    SettlementUncertain,
    #[error("the client went away before the call was dispatched")]
    Cancelled,
    #[error(
        "serving {from:?} requests with a {to:?} deployment needs a bridge response direction that is not available yet"
    )]
    BridgeUnavailable { from: Protocol, to: Protocol },
    #[error("internal error: {0}")]
    Internal(&'static str),
}

impl AppError {
    /// Whether the caller, not the gateway or an upstream, is at fault (a 4xx class). The
    /// request metrics use it; the HTTP mapping of plan Task 24 must agree.
    pub fn is_client_fault(&self) -> bool {
        match self {
            AppError::Control(_)
            | AppError::InvalidRequest { .. }
            | AppError::ModelNotFound
            | AppError::Bridge(_)
            | AppError::Cancelled => true,
            AppError::Auth(error) => match error {
                AuthError::Unauthenticated
                | AuthError::Throttled { .. }
                | AuthError::Forbidden
                | AuthError::Conflict
                | AuthError::Validation(_)
                | AuthError::LicenseRequired { .. }
                | AuthError::CsrfFailed => true,
                AuthError::NotReady | AuthError::Persistence(_) | AuthError::Unavailable => false,
            },
            AppError::Plugin(PluginRejection::Rejected { status, .. }) => {
                (400..500).contains(status)
            }
            AppError::Plugin(PluginRejection::RequiresReauthorization { .. }) => true,
            AppError::Admission(failure) => failure.to_domain().is_some(),
            AppError::Routing(error) => {
                matches!(
                    error,
                    RouterError::NoAuthorizedCandidate | RouterError::PinnedTargetUnavailable
                ) || matches!(error, RouterError::Unavailable(u) if u.status == 429)
            }
            AppError::Upstream(error) => matches!(
                error.class,
                litellm_domain::router::UpstreamErrorClass::BadRequest
                    | litellm_domain::router::UpstreamErrorClass::ContextWindow
                    | litellm_domain::router::UpstreamErrorClass::ContentPolicy
            ),
            AppError::ModelUnavailable { .. }
            | AppError::PluginAborted
            | AppError::SettlementUnavailable
            | AppError::SettlementUncertain
            | AppError::BridgeUnavailable { .. }
            | AppError::Internal(_) => false,
        }
    }
}
