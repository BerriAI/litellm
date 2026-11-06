//! The error of a pipeline run (design §6.5). The protocol-specific response mapping lives in
//! `api-http` (plan Task 24); this type only says what went wrong.

use litellm_domain::controls::ControlError;
use litellm_domain::guardrails::block::GuardrailBlocked;
use litellm_domain::guardrails::failure::GuardrailUnavailable;
use litellm_domain::ids::ModelGroupId;
use litellm_ports::provider::{Protocol, UpstreamError};

use crate::admission::AdmissionFailure;
use crate::auth::AuthError;
use crate::bridge::BridgeError;
use crate::guardrails::errors::PipelineBlocked;
use crate::guardrails::view::GuardrailProtocolUnsupported;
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
    /// The request body exceeds the edge's limit (413).
    #[error("the request body exceeds the limit of {limit_bytes} bytes")]
    PayloadTooLarge { limit_bytes: usize },
    /// The body stopped arriving before it was complete (408).
    #[error("the request body did not arrive in time")]
    BodyTimeout,
    /// An unauthenticated route is over its per-address limit (429); `retry_after` is when the
    /// window frees a slot, `None` when waiting does not help.
    #[error("too many requests from this address")]
    EdgeRateLimited {
        retry_after: Option<std::time::Duration>,
    },
    /// The counter of an unauthenticated route could not be read, so the request is refused (503).
    #[error("the rate limiter is unavailable")]
    LimiterUnavailable,
    /// The instance is draining and takes no new inference work (503).
    #[error("the instance is shutting down")]
    ShuttingDown,
    /// A guardrail refused the request or the response (§8.20.6).
    #[error(transparent)]
    GuardrailBlocked(Box<GuardrailBlocked>),
    /// A guardrail pipeline refused the request (§8.20.6).
    #[error(transparent)]
    GuardrailPipelineBlocked(Box<PipelineBlocked>),
    /// A fail-closed guardrail could not give a verdict; `retry_after` is the time the circuit
    /// breaker has left (§8.20.4).
    #[error("a guardrail is unavailable")]
    GuardrailUnavailable {
        cause: GuardrailUnavailable,
        retry_after: Option<std::time::Duration>,
    },
    #[error(transparent)]
    GuardrailProtocolUnsupported(#[from] GuardrailProtocolUnsupported),
    #[error("the team may not modify guardrails")]
    GuardrailModificationForbidden,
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
            | AppError::Cancelled
            | AppError::PayloadTooLarge { .. }
            | AppError::BodyTimeout
            | AppError::EdgeRateLimited { .. }
            | AppError::GuardrailBlocked(_)
            | AppError::GuardrailPipelineBlocked(_)
            | AppError::GuardrailProtocolUnsupported(_)
            | AppError::GuardrailModificationForbidden => true,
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
            | AppError::LimiterUnavailable
            | AppError::ShuttingDown
            | AppError::GuardrailUnavailable { .. }
            | AppError::Internal(_) => false,
        }
    }
}
