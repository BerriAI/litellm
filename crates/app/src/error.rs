//! The error of a pipeline run (design §6.5). The protocol-specific response mapping lives in
//! `api-http` (plan Task 24); this type only says what went wrong.

use litellm_domain::controls::ControlError;
use litellm_domain::guardrails::block::GuardrailBlocked;
use litellm_domain::guardrails::failure::GuardrailUnavailable;
use litellm_domain::ids::ModelGroupId;
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::{Protocol, UpstreamError};

use crate::admission::AdmissionFailure;
use crate::auth::AuthError;
use crate::bridge::BridgeError;
use crate::guardrails::errors::PipelineBlocked;
use crate::guardrails::resolver::GuardrailBindError;
use crate::guardrails::view::GuardrailProtocolUnsupported;
use crate::platform::error::PlatformError;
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
    /// A resource that does not exist for this caller. Missing, foreign, deleted and expired are one
    /// answer, so the existence of an id never leaks (§6.5).
    #[error("not found")]
    NotFound,
    #[error("the resource is not ready")]
    ResourceNotReady,
    #[error("the job cannot be cancelled in its current state")]
    JobNotCancellable,
    #[error("background mode requires response storage")]
    BackgroundRequiresStore,
    /// This instance already runs its limit of background executions (429).
    #[error("too many background responses are running on this instance")]
    BackgroundCapacity,
    #[error("the file type is not supported")]
    UnsupportedMediaType,
    #[error("the model does not support provider-stored conversations")]
    ConversationNotSupported,
    /// The resolved group's stored settings do not load (E-T9-1).
    #[error("model group {group} is unavailable")]
    ModelUnavailable { group: ModelGroupId },
    #[error(transparent)]
    Routing(#[from] RouterError),
    /// The last failure of the attempts that were made.
    #[error(transparent)]
    Upstream(#[from] UpstreamError),
    /// The last failure of the attempts that were made, when every fallback left was skipped
    /// because its output capacity is below the output cap the client asked for (user ruling
    /// 2026-12-06, ruling 97): answered as `Upstream`, and the response says how many were skipped.
    #[error(
        "{error} ({skipped} fallback groups skipped: their output capacity is below the requested cap)"
    )]
    UpstreamFallbacksSkipped { error: UpstreamError, skipped: u32 },
    #[error(transparent)]
    Plugin(#[from] PluginRejection),
    #[error(transparent)]
    Platform(#[from] PlatformError),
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
    /// A PDF is over `[rag] pdf_buffer_limit`, the most that is buffered for extraction (413).
    #[error("the PDF is larger than the {limit_bytes} bytes that are buffered for extraction")]
    PdfTooLargeForInlineExtraction { limit_bytes: usize },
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
    /// The request names a guardrail it cannot use, or a mounted instance cannot be bound (400, 503).
    #[error(transparent)]
    GuardrailBind(GuardrailBindError),
    #[error("internal error: {0}")]
    Internal(&'static str),
}

impl AppError {
    /// Whether the caller, not the gateway or an upstream, is at fault (a 4xx class). The
    /// request metrics use it; the HTTP mapping of plan Task 24 must agree.
    pub fn is_client_fault(&self) -> bool {
        match self {
            AppError::GuardrailBind(error) => error.status() < 500,
            AppError::Platform(error) => error.status() < 500,
            AppError::Control(_)
            | AppError::InvalidRequest { .. }
            | AppError::ModelNotFound
            | AppError::NotFound
            | AppError::ResourceNotReady
            | AppError::JobNotCancellable
            | AppError::BackgroundRequiresStore
            | AppError::BackgroundCapacity
            | AppError::UnsupportedMediaType
            | AppError::ConversationNotSupported
            | AppError::Bridge(_)
            | AppError::Cancelled
            | AppError::PayloadTooLarge { .. }
            | AppError::PdfTooLargeForInlineExtraction { .. }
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
                    RouterError::NoAuthorizedCandidate
                        | RouterError::PinnedTargetUnavailable
                        | RouterError::NoDeploymentsWithTagRouting
                        | RouterError::QueueFull { .. }
                        | RouterError::InvalidPriority
                ) || matches!(error, RouterError::Unavailable(u) if u.status == 429)
            }
            AppError::Upstream(error) | AppError::UpstreamFallbacksSkipped { error, .. } => {
                matches!(
                    error.class,
                    litellm_domain::router::UpstreamErrorClass::BadRequest
                        | litellm_domain::router::UpstreamErrorClass::ContextWindow
                        | litellm_domain::router::UpstreamErrorClass::ContentPolicy
                )
            }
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

impl From<GuardrailBindError> for AppError {
    fn from(error: GuardrailBindError) -> AppError {
        match error {
            GuardrailBindError::LicenseRequired { feature } => {
                AppError::Auth(AuthError::LicenseRequired { feature })
            }
            GuardrailBindError::ModificationForbidden(_) => {
                AppError::GuardrailModificationForbidden
            }
            GuardrailBindError::ProtocolUnsupported(error) => {
                AppError::GuardrailProtocolUnsupported(error)
            }
            error => AppError::GuardrailBind(error),
        }
    }
}

const INTERNAL_MESSAGE: &str = "internal error";
const UNAVAILABLE_MESSAGE: &str = "the service is temporarily unavailable";
const BACKLOG_MESSAGE: &str = "the service is temporarily unable to accept this request";
const PLUGIN_MESSAGE_MAX: usize = 512;
const PLUGIN_FALLBACK_MESSAGE: &str = "the request was rejected by a plugin";
const GUARDRAIL_UNAVAILABLE_MESSAGE: &str = "the guardrail check is temporarily unavailable";
const MODIFICATION_FORBIDDEN_MESSAGE: &str =
    "Your team does not have permission to modify guardrails.";

impl AppError {
    /// The text a client may read, in an HTTP error and in a response object the gateway stores:
    /// variants that carry internal detail get a fixed sentence, and the detail goes to the log.
    pub fn client_message(&self) -> String {
        match self {
            AppError::Auth(e) => match e {
                AuthError::Validation(_) => "invalid request".to_owned(),
                AuthError::Persistence(_) => UNAVAILABLE_MESSAGE.to_owned(),
                AuthError::Unauthenticated
                | AuthError::Throttled { .. }
                | AuthError::Forbidden
                | AuthError::NotReady
                | AuthError::Conflict
                | AuthError::LicenseRequired { .. }
                | AuthError::Unavailable
                | AuthError::CsrfFailed => e.to_string(),
            },
            AppError::Admission(AdmissionFailure::InvalidPlan(_)) | AppError::Internal(_) => {
                INTERNAL_MESSAGE.to_owned()
            }
            AppError::Admission(AdmissionFailure::BacklogBlocked(_)) => BACKLOG_MESSAGE.to_owned(),
            AppError::ModelUnavailable { .. } => "the model is temporarily unavailable".to_owned(),
            AppError::Upstream(e) | AppError::UpstreamFallbacksSkipped { error: e, .. } => {
                upstream_message(e.class).to_owned()
            }
            AppError::Plugin(PluginRejection::Rejected { message, .. }) => plugin_message(message),
            AppError::Plugin(PluginRejection::RequiresReauthorization { .. }) => {
                "a plugin changed fields that require a new authorization".to_owned()
            }
            AppError::InvalidRequest { reason } => reason.clone(),
            AppError::LimiterUnavailable => UNAVAILABLE_MESSAGE.to_owned(),
            AppError::GuardrailBlocked(blocked) => blocked.public_reason(),
            AppError::GuardrailPipelineBlocked(blocked) => blocked.message(),
            AppError::GuardrailUnavailable { .. } => GUARDRAIL_UNAVAILABLE_MESSAGE.to_owned(),
            AppError::GuardrailModificationForbidden => MODIFICATION_FORBIDDEN_MESSAGE.to_owned(),
            AppError::GuardrailProtocolUnsupported(e) => e.to_string(),
            AppError::GuardrailBind(error) if error.status() < 500 => error.to_string(),
            AppError::Platform(error) => error.to_string(),
            AppError::GuardrailBind(_) => GUARDRAIL_UNAVAILABLE_MESSAGE.to_owned(),
            AppError::Control(_)
            | AppError::Admission(_)
            | AppError::ModelNotFound
            | AppError::NotFound
            | AppError::ResourceNotReady
            | AppError::JobNotCancellable
            | AppError::BackgroundRequiresStore
            | AppError::BackgroundCapacity
            | AppError::UnsupportedMediaType
            | AppError::ConversationNotSupported
            | AppError::Routing(_)
            | AppError::PluginAborted
            | AppError::SettlementUnavailable
            | AppError::SettlementUncertain
            | AppError::Cancelled
            | AppError::Bridge(_)
            | AppError::BridgeUnavailable { .. }
            | AppError::PayloadTooLarge { .. }
            | AppError::PdfTooLargeForInlineExtraction { .. }
            | AppError::BodyTimeout
            | AppError::EdgeRateLimited { .. }
            | AppError::ShuttingDown => self.to_string(),
        }
    }
}

/// Plugin text is the plugin's own, so it is bounded and stripped of control characters.
pub fn plugin_text(text: &str, max: usize) -> String {
    text.chars().filter(|c| !c.is_control()).take(max).collect()
}

/// The page size or result count a caller asked for, `default` when it asked for none. A value
/// outside `1..=max` is refused with a 400, never clamped (design §8.21.14 skeleton
/// convention: caps refuse, on the admin and the data plane alike).
pub fn bounded_count<T>(
    requested: Option<T>,
    default: T,
    max: T,
    field: &str,
) -> Result<T, AppError>
where
    T: Copy + PartialOrd + From<u8> + std::fmt::Display,
{
    let Some(value) = requested else {
        return Ok(default);
    };
    if value >= T::from(1) && value <= max {
        Ok(value)
    } else {
        Err(AppError::InvalidRequest {
            reason: format!("`{field}` must be a number from 1 to {max}"),
        })
    }
}

fn plugin_message(message: &str) -> String {
    let message = plugin_text(message, PLUGIN_MESSAGE_MAX);
    if message.trim().is_empty() {
        PLUGIN_FALLBACK_MESSAGE.to_owned()
    } else {
        message
    }
}

fn upstream_message(class: UpstreamErrorClass) -> &'static str {
    match class {
        UpstreamErrorClass::RateLimited => "the upstream provider is rate limiting requests",
        UpstreamErrorClass::Auth => "the gateway could not authenticate with the upstream provider",
        UpstreamErrorClass::PaymentRequired => {
            "the upstream provider refused the request for billing reasons"
        }
        UpstreamErrorClass::NotFound => {
            "the upstream provider does not know the requested model or resource"
        }
        UpstreamErrorClass::Timeout => "the upstream provider did not answer in time",
        UpstreamErrorClass::ContextWindow => "the request exceeds the context window of the model",
        UpstreamErrorClass::ContentPolicy => {
            "the request was refused by the content policy of the upstream provider"
        }
        UpstreamErrorClass::BadRequest => "the upstream provider rejected the request",
        UpstreamErrorClass::Server => "the upstream provider failed to process the request",
        UpstreamErrorClass::Overloaded => "the upstream provider is overloaded",
        UpstreamErrorClass::Connection => "the upstream provider could not be reached",
    }
}
