//! Protocol error responses (design §6.5, §4.3, appendix A.3.3.1; plan Task 24, D10).
//!
//! [`status_and_code`] is the one place that decides an [`AppError`]'s HTTP status and code;
//! other surfaces (the management API) change the envelope and reuse it. [`render`] writes the
//! OpenAI or Anthropic error body and the headers that belong to it. A response never carries
//! internal text: details of defects, storage and upstream failures go to the log only.

use std::time::Duration;

use axum::body::Bytes;
use http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use litellm_app::admission::AdmissionFailure;
use litellm_app::auth::AuthError;
use litellm_app::bridge::BridgeError;
use litellm_app::error::AppError;
use litellm_app::error::plugin_text;
use litellm_app::guardrails::errors::{PipelineBlocked, details_field, guardrail_field};
use litellm_app::guardrails::view::GuardrailProtocolUnsupported;
use litellm_app::plugins::PluginRejection;
use litellm_app::router::RouterError;
use litellm_domain::admission::headers::{RateLimitHeaders, v3_scope_name};
use litellm_domain::controls::ControlError;
use litellm_domain::guardrails::block::GuardrailBlocked;
use litellm_domain::guardrails::failure::GuardrailUnavailable;
use litellm_domain::guardrails::verdict::{BlockPresentation, BlockStatus};
use litellm_domain::router::UpstreamErrorClass;
use serde_json::{Map, Value, json};

/// What a 429 or 503 without a known recovery time asks the client to wait.
const DEFAULT_RETRY_AFTER: Duration = Duration::from_secs(1);
/// How many fallback groups were skipped because their output capacity is below the client's cap
/// (user ruling 2026-12-06, ruling 97); sent with the last upstream error when every one left was.
const FALLBACKS_SKIPPED_HEADER: &str = "x-litellm-fallbacks-skipped-for-capacity";
/// 499, the status for a client that closed the connection before the answer.
const CLIENT_CLOSED_REQUEST: StatusCode = match StatusCode::from_u16(499) {
    Ok(status) => status,
    Err(_) => StatusCode::BAD_REQUEST,
};
const PLUGIN_CODE_MAX: usize = 64;
const PLUGIN_FALLBACK_CODE: &str = "plugin_rejected";

/// Every code [`status_and_code`] can return. A plugin verdict that uses one of them is shown
/// as `plugin_rejected`, so a plugin cannot pose as the gateway.
pub const RESERVED_CODES: &[&str] = &[
    "invalid_control",
    "invalid_request",
    "model_not_found",
    "model_unavailable",
    "plugin_aborted",
    "settlement_unavailable",
    "settlement_uncertain",
    "client_closed_request",
    "bridge_unavailable",
    "internal_error",
    "unauthenticated",
    "auth_throttled",
    "forbidden",
    "not_ready",
    "already_initialized",
    "persistence_unavailable",
    "license_required",
    "auth_unavailable",
    "csrf_failed",
    "no_deployment_available",
    "pinned_target_unavailable",
    "no_authorized_deployment",
    "upstream_rate_limited",
    "upstream_auth",
    "upstream_payment_required",
    "upstream_not_found",
    "upstream_timeout",
    "context_window_exceeded",
    "content_policy_violation",
    "upstream_bad_request",
    "upstream_server",
    "upstream_overloaded",
    "upstream_connection",
    "plugin_rejected",
    "plugin_reauthorization_required",
    "unsupported_parameter",
    "n_not_supported",
    "max_tokens_required",
    "malformed_parameter",
    "rate_limited",
    "limit_is_zero",
    "budget_exceeded",
    "cost_unbounded",
    "model_not_allowed",
    "blocked",
    "expired",
    "tag_not_allowed",
    "end_user_capacity_exceeded",
    "end_user_auto_create_disabled",
    "request_exceeds_ptu_share",
    "billing_backlog_exceeded",
    "deployment_contract_paused",
    "concurrency_unavailable",
    "ratelimit_unavailable",
    "lease_lost",
    "payload_too_large",
    "request_timeout",
    "rate_limiter_unavailable",
    "shutting_down",
    "maintenance",
    "previous_response_not_found",
    "previous_response_not_completed",
    "batch_input_changed",
    "invalid_plan",
    "guardrail_unavailable",
    "guardrail_protocol_unsupported",
    "guardrail_modification_forbidden",
    "guardrail_pipeline_blocked",
    "unknown_guardrail",
    "guardrail_consent_required",
    "guardrail_param_not_overridable",
    "not_found",
    "resource_not_ready",
    "job_not_cancellable",
    "background_requires_store",
    "background_capacity",
    "unsupported_file_type",
    "conversation_not_supported",
    "cache_control_forbidden",
    "pdf_too_large_for_inline_extraction",
    "prompt_render_error",
    "prompt_source_unavailable",
    "policy_unresolvable",
    "smart_route_target_forbidden",
    "session_state_lost",
    "sandbox_unavailable",
    "harness_install_failed",
    "turn_in_progress",
    "sandbox_budget_exceeded",
    "streaming_not_supported",
    "queue_full",
    "no_deployments_with_tag_routing",
    "no_deployments_with_provider_budget_routing",
    "invalid_priority",
];

/// The error dialect of the endpoint that was called.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorProtocol {
    OpenAi,
    Anthropic,
    Google,
}

/// The family of a status, which picks the `type` of each protocol.
#[derive(Debug, Clone, Copy)]
enum Kind {
    Authentication,
    Permission,
    NotFound,
    Conflict,
    Billing,
    InvalidRequest,
    TooLarge,
    RateLimit,
    Server,
    Unavailable,
    Timeout,
    Overloaded,
}

impl Kind {
    fn of(error: &AppError, status: StatusCode) -> Kind {
        if matches!(
            error,
            AppError::Upstream(u) | AppError::UpstreamFallbacksSkipped { error: u, .. }
                if u.class == UpstreamErrorClass::Overloaded
        ) {
            return Kind::Overloaded;
        }
        Kind::of_status(status)
    }

    fn of_status(status: StatusCode) -> Kind {
        match status.as_u16() {
            401 => Kind::Authentication,
            402 => Kind::Billing,
            403 => Kind::Permission,
            404 => Kind::NotFound,
            409 => Kind::Conflict,
            413 => Kind::TooLarge,
            429 => Kind::RateLimit,
            503 => Kind::Unavailable,
            504 => Kind::Timeout,
            400..=499 => Kind::InvalidRequest,
            _ => Kind::Server,
        }
    }

    fn openai(self) -> &'static str {
        match self {
            Kind::Authentication => "authentication_error",
            Kind::Permission => "permission_error",
            Kind::NotFound => "not_found_error",
            Kind::Conflict => "conflict",
            Kind::Billing => "insufficient_quota",
            Kind::InvalidRequest | Kind::TooLarge => "invalid_request_error",
            Kind::RateLimit => "rate_limit_error",
            Kind::Server | Kind::Unavailable | Kind::Timeout | Kind::Overloaded => "server_error",
        }
    }

    fn google(self) -> &'static str {
        match self {
            Kind::Authentication => "UNAUTHENTICATED",
            Kind::Permission => "PERMISSION_DENIED",
            Kind::NotFound => "NOT_FOUND",
            Kind::Conflict => "ABORTED",
            Kind::Billing | Kind::RateLimit => "RESOURCE_EXHAUSTED",
            Kind::InvalidRequest | Kind::TooLarge => "INVALID_ARGUMENT",
            Kind::Server => "INTERNAL",
            Kind::Unavailable | Kind::Overloaded => "UNAVAILABLE",
            Kind::Timeout => "DEADLINE_EXCEEDED",
        }
    }

    fn anthropic(self) -> &'static str {
        match self {
            Kind::Authentication => "authentication_error",
            Kind::Permission => "permission_error",
            Kind::NotFound => "not_found_error",
            Kind::Conflict | Kind::InvalidRequest => "invalid_request_error",
            Kind::Billing => "billing_error",
            Kind::TooLarge => "request_too_large",
            Kind::RateLimit => "rate_limit_error",
            Kind::Server | Kind::Unavailable => "api_error",
            Kind::Timeout => "timeout_error",
            Kind::Overloaded => "overloaded_error",
        }
    }
}

/// The HTTP status and the error code of `error`. Every variant is named: a new one does not
/// compile until it is mapped. The code of a plugin verdict is the plugin's own and is read from
/// the variant by [`render`].
pub fn status_and_code(error: &AppError) -> (StatusCode, &'static str) {
    match error {
        AppError::Auth(e) => auth_status_and_code(e),
        AppError::Control(ControlError::CacheControlForbidden { .. }) => {
            (StatusCode::FORBIDDEN, "cache_control_forbidden")
        }
        AppError::Control(_) => (StatusCode::BAD_REQUEST, "invalid_control"),
        AppError::InvalidRequest { .. } => (StatusCode::BAD_REQUEST, "invalid_request"),
        AppError::Admission(failure) => (admission_status(failure), failure.code()),
        AppError::ModelNotFound => (StatusCode::NOT_FOUND, "model_not_found"),
        AppError::NotFound => (StatusCode::NOT_FOUND, "not_found"),
        AppError::ResourceNotReady => (StatusCode::CONFLICT, "resource_not_ready"),
        AppError::JobNotCancellable => (StatusCode::CONFLICT, "job_not_cancellable"),
        AppError::BackgroundRequiresStore => (StatusCode::BAD_REQUEST, "background_requires_store"),
        AppError::BackgroundCapacity => (StatusCode::TOO_MANY_REQUESTS, "background_capacity"),
        AppError::UnsupportedMediaType => {
            (StatusCode::UNSUPPORTED_MEDIA_TYPE, "unsupported_file_type")
        }
        AppError::ConversationNotSupported => {
            (StatusCode::BAD_REQUEST, "conversation_not_supported")
        }
        AppError::ModelUnavailable { .. } => (StatusCode::SERVICE_UNAVAILABLE, "model_unavailable"),
        AppError::Routing(e) => routing(e),
        AppError::Upstream(e) | AppError::UpstreamFallbacksSkipped { error: e, .. } => {
            upstream(e.class)
        }
        AppError::Plugin(e) => plugin(e),
        AppError::Platform(e) => (
            StatusCode::from_u16(e.status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
            e.code(),
        ),
        AppError::PluginAborted => (StatusCode::SERVICE_UNAVAILABLE, "plugin_aborted"),
        AppError::SettlementUnavailable => {
            (StatusCode::SERVICE_UNAVAILABLE, "settlement_unavailable")
        }
        AppError::SettlementUncertain => {
            (StatusCode::INTERNAL_SERVER_ERROR, "settlement_uncertain")
        }
        AppError::Cancelled => (CLIENT_CLOSED_REQUEST, "client_closed_request"),
        AppError::Bridge(e) => (StatusCode::BAD_REQUEST, bridge_code(e)),
        AppError::BridgeUnavailable { .. } => (StatusCode::NOT_IMPLEMENTED, "bridge_unavailable"),
        AppError::PayloadTooLarge { .. } => (StatusCode::PAYLOAD_TOO_LARGE, "payload_too_large"),
        AppError::PdfTooLargeForInlineExtraction { .. } => (
            StatusCode::PAYLOAD_TOO_LARGE,
            "pdf_too_large_for_inline_extraction",
        ),
        AppError::BodyTimeout => (StatusCode::REQUEST_TIMEOUT, "request_timeout"),
        AppError::EdgeRateLimited { .. } => (StatusCode::TOO_MANY_REQUESTS, "rate_limited"),
        AppError::LimiterUnavailable => {
            (StatusCode::SERVICE_UNAVAILABLE, "rate_limiter_unavailable")
        }
        AppError::ShuttingDown => (StatusCode::SERVICE_UNAVAILABLE, "shutting_down"),
        AppError::GuardrailBlocked(blocked) => (
            StatusCode::from_u16(block_status(blocked)).unwrap_or(StatusCode::BAD_REQUEST),
            "content_policy_violation",
        ),
        AppError::GuardrailPipelineBlocked(_) => {
            (StatusCode::BAD_REQUEST, "guardrail_pipeline_blocked")
        }
        AppError::GuardrailUnavailable { .. } => {
            (StatusCode::SERVICE_UNAVAILABLE, GuardrailUnavailable::CODE)
        }
        AppError::GuardrailProtocolUnsupported(_) => {
            (StatusCode::BAD_REQUEST, GuardrailProtocolUnsupported::CODE)
        }
        AppError::GuardrailModificationForbidden => {
            (StatusCode::FORBIDDEN, "guardrail_modification_forbidden")
        }
        AppError::GuardrailBind(error) => (
            StatusCode::from_u16(error.status()).unwrap_or(StatusCode::SERVICE_UNAVAILABLE),
            error.code(),
        ),
        AppError::Internal(_) => (StatusCode::INTERNAL_SERVER_ERROR, "internal_error"),
    }
}

/// A block that reaches [`render`] with the content-filter presentation is a caller error (the
/// pipeline answers it with [`crate::content_filter`]); it is refused as a plain 400.
fn block_status(blocked: &GuardrailBlocked) -> u16 {
    match blocked.presentation {
        BlockPresentation::Error { status } => status.code(),
        BlockPresentation::ContentFilter => BlockStatus::BadRequest.code(),
    }
}

/// The HTTP status and the error code of an authentication failure; the management envelope
/// reads them from here too.
pub(crate) fn auth_status_and_code(error: &AuthError) -> (StatusCode, &'static str) {
    match error {
        AuthError::Unauthenticated => (StatusCode::UNAUTHORIZED, "unauthenticated"),
        AuthError::Throttled { .. } => (StatusCode::TOO_MANY_REQUESTS, "auth_throttled"),
        AuthError::Forbidden => (StatusCode::FORBIDDEN, "forbidden"),
        AuthError::NotReady => (StatusCode::SERVICE_UNAVAILABLE, "not_ready"),
        AuthError::Conflict => (StatusCode::CONFLICT, "already_initialized"),
        AuthError::Validation(_) => (StatusCode::BAD_REQUEST, "invalid_request"),
        AuthError::Persistence(_) => (StatusCode::SERVICE_UNAVAILABLE, "persistence_unavailable"),
        AuthError::LicenseRequired { .. } => (StatusCode::FORBIDDEN, "license_required"),
        AuthError::Unavailable => (StatusCode::SERVICE_UNAVAILABLE, "auth_unavailable"),
        AuthError::CsrfFailed => (StatusCode::FORBIDDEN, "csrf_failed"),
    }
}

fn admission_status(failure: &AdmissionFailure) -> StatusCode {
    match failure {
        AdmissionFailure::RateLimited(_) => StatusCode::TOO_MANY_REQUESTS,
        AdmissionFailure::BudgetExceeded { .. } | AdmissionFailure::Unboundable(_) => {
            StatusCode::PAYMENT_REQUIRED
        }
        AdmissionFailure::ModelNotAllowed
        | AdmissionFailure::Blocked(_)
        | AdmissionFailure::Expired(_)
        | AdmissionFailure::Forbidden
        | AdmissionFailure::EndUserCapacityExceeded
        | AdmissionFailure::EndUserAutoCreateDisabled => StatusCode::FORBIDDEN,
        AdmissionFailure::TagNotAllowed { .. }
        | AdmissionFailure::PtuShareExceeded(_)
        | AdmissionFailure::PreviousResponseNotCompleted => StatusCode::BAD_REQUEST,
        AdmissionFailure::PreviousResponseNotFound => StatusCode::NOT_FOUND,
        AdmissionFailure::BatchInputChanged => StatusCode::CONFLICT,
        AdmissionFailure::BacklogBlocked(_)
        | AdmissionFailure::ConcurrencyUnavailable
        | AdmissionFailure::RateLimiterUnavailable
        | AdmissionFailure::PersistenceUnavailable
        | AdmissionFailure::NotReady
        | AdmissionFailure::Maintenance
        | AdmissionFailure::LeaseLost => StatusCode::SERVICE_UNAVAILABLE,
        AdmissionFailure::InvalidPlan(_) => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

fn routing(error: &RouterError) -> (StatusCode, &'static str) {
    match error {
        RouterError::Unavailable(u) if u.status == StatusCode::TOO_MANY_REQUESTS.as_u16() => {
            (StatusCode::TOO_MANY_REQUESTS, "no_deployment_available")
        }
        RouterError::Unavailable(_) => (StatusCode::SERVICE_UNAVAILABLE, "no_deployment_available"),
        RouterError::PinnedTargetUnavailable => (StatusCode::CONFLICT, "pinned_target_unavailable"),
        RouterError::NoAuthorizedCandidate => (StatusCode::FORBIDDEN, "no_authorized_deployment"),
        RouterError::NoDeploymentsWithTagRouting => {
            (StatusCode::BAD_REQUEST, "no_deployments_with_tag_routing")
        }
        RouterError::NoDeploymentsWithProviderBudgetRouting => (
            StatusCode::SERVICE_UNAVAILABLE,
            "no_deployments_with_provider_budget_routing",
        ),
        RouterError::QueueFull { .. } => (StatusCode::TOO_MANY_REQUESTS, "queue_full"),
        RouterError::InvalidPriority => (StatusCode::BAD_REQUEST, "invalid_priority"),
    }
}

/// An upstream authentication or payment failure is the platform's credential problem, so it is
/// a 502 and never the client's 401 or 402.
fn upstream(class: UpstreamErrorClass) -> (StatusCode, &'static str) {
    match class {
        UpstreamErrorClass::RateLimited => (StatusCode::TOO_MANY_REQUESTS, "upstream_rate_limited"),
        UpstreamErrorClass::Auth => (StatusCode::BAD_GATEWAY, "upstream_auth"),
        UpstreamErrorClass::PaymentRequired => {
            (StatusCode::BAD_GATEWAY, "upstream_payment_required")
        }
        UpstreamErrorClass::NotFound => (StatusCode::NOT_FOUND, "upstream_not_found"),
        UpstreamErrorClass::Timeout => (StatusCode::GATEWAY_TIMEOUT, "upstream_timeout"),
        UpstreamErrorClass::ContextWindow => (StatusCode::BAD_REQUEST, "context_window_exceeded"),
        UpstreamErrorClass::ContentPolicy => (StatusCode::BAD_REQUEST, "content_policy_violation"),
        UpstreamErrorClass::BadRequest => (StatusCode::BAD_REQUEST, "upstream_bad_request"),
        UpstreamErrorClass::Server => (StatusCode::BAD_GATEWAY, "upstream_server"),
        UpstreamErrorClass::Overloaded => (StatusCode::SERVICE_UNAVAILABLE, "upstream_overloaded"),
        UpstreamErrorClass::Connection => (StatusCode::BAD_GATEWAY, "upstream_connection"),
    }
}

/// A plugin verdict keeps its status only inside 400..=599.
fn plugin(rejection: &PluginRejection) -> (StatusCode, &'static str) {
    match rejection {
        PluginRejection::Rejected { status, .. } => {
            let status = StatusCode::from_u16(*status)
                .ok()
                .filter(|s| s.is_client_error() || s.is_server_error())
                .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
            (status, "plugin_rejected")
        }
        PluginRejection::RequiresReauthorization { .. } => {
            (StatusCode::FORBIDDEN, "plugin_reauthorization_required")
        }
    }
}

fn bridge_code(error: &BridgeError) -> &'static str {
    match error {
        BridgeError::Unsupported { .. } => "unsupported_parameter",
        BridgeError::NGreaterThanOne => "n_not_supported",
        BridgeError::OutputCapRequired => "max_tokens_required",
        BridgeError::Malformed { .. } => "malformed_parameter",
        BridgeError::ThinkingBudgetNotBelowOutputCap { .. } => "thinking_budget_above_limit",
    }
}

fn control_name(error: &ControlError) -> &str {
    match error {
        ControlError::Unknown { name, .. }
        | ControlError::Conflict { name }
        | ControlError::Widening { name }
        | ControlError::NotPermitted { name, .. }
        | ControlError::Rejected { name }
        | ControlError::CacheControlForbidden { name }
        | ControlError::TooLarge { name, .. }
        | ControlError::Invalid { name } => name,
    }
}

/// The request parameter the error is about (OpenAI `param`).
fn param(error: &AppError) -> Option<&str> {
    match error {
        AppError::Control(e) => Some(control_name(e)),
        AppError::Bridge(
            BridgeError::Unsupported { field }
            | BridgeError::Malformed { field }
            | BridgeError::ThinkingBudgetNotBelowOutputCap { field, .. },
        ) => Some(field),
        AppError::Bridge(BridgeError::NGreaterThanOne) => Some("n"),
        AppError::Bridge(BridgeError::OutputCapRequired) => Some("max_tokens"),
        AppError::Admission(
            AdmissionFailure::PreviousResponseNotFound
            | AdmissionFailure::PreviousResponseNotCompleted,
        ) => Some("previous_response_id"),
        _ => None,
    }
}

fn plugin_code(code: &str) -> String {
    let code = plugin_text(code, PLUGIN_CODE_MAX);
    if code.is_empty() || RESERVED_CODES.contains(&code.as_str()) {
        PLUGIN_FALLBACK_CODE.to_owned()
    } else {
        code
    }
}

/// Fields that only some errors carry: the rejecting scope of a 429 and the unlicensed feature.
fn extras(error: &AppError) -> Map<String, Value> {
    match error {
        AppError::Admission(AdmissionFailure::RateLimited(r)) => Map::from_iter([(
            "scope".to_owned(),
            json!({"type": v3_scope_name(r.scope.kind), "id": r.scope.id}),
        )]),
        AppError::Auth(AuthError::LicenseRequired { feature }) => {
            Map::from_iter([("feature_id".to_owned(), json!(feature.id()))])
        }
        AppError::UpstreamFallbacksSkipped { skipped, .. } => {
            Map::from_iter([("fallbacks_skipped_for_capacity".to_owned(), json!(skipped))])
        }
        _ => Map::new(),
    }
}

fn guardrail_block_body(
    blocked: &GuardrailBlocked,
    protocol: ErrorProtocol,
    status: StatusCode,
    code: &str,
) -> Value {
    let message = blocked.public_reason();
    match protocol {
        ErrorProtocol::OpenAi => json!({
            "error": {
                "message": message,
                "type": "guardrail_blocked",
                "code": code,
                "param": null,
                "guardrail": guardrail_field(blocked),
                "details": details_field(blocked),
            },
        }),
        ErrorProtocol::Anthropic => json!({
            "type": "error",
            "error": {
                "type": Kind::of_status(status).anthropic(),
                "message": message,
                "guardrail": guardrail_field(blocked),
            },
        }),
        ErrorProtocol::Google => json!({
            "error": {
                "code": status.as_u16(),
                "message": message,
                "status": Kind::of_status(status).google(),
                "guardrail": guardrail_field(blocked),
            },
        }),
    }
}

fn pipeline_body(blocked: &PipelineBlocked, protocol: ErrorProtocol) -> Value {
    match protocol {
        ErrorProtocol::OpenAi => json!({
            "error": {
                "message": blocked.message(),
                "type": "guardrail_pipeline_error",
                "pipeline_context": blocked.context(),
            },
        }),
        ErrorProtocol::Anthropic => json!({
            "type": "error",
            "error": {
                "type": Kind::InvalidRequest.anthropic(),
                "message": blocked.message(),
                "pipeline_context": blocked.context(),
            },
        }),
        ErrorProtocol::Google => json!({
            "error": {
                "code": StatusCode::BAD_REQUEST.as_u16(),
                "message": blocked.message(),
                "status": Kind::InvalidRequest.google(),
                "pipeline_context": blocked.context(),
            },
        }),
    }
}

fn body(error: &AppError, protocol: ErrorProtocol, status: StatusCode, code: &str) -> Value {
    match error {
        AppError::GuardrailBlocked(blocked) => {
            return guardrail_block_body(blocked, protocol, status, code);
        }
        AppError::GuardrailPipelineBlocked(blocked) => return pipeline_body(blocked, protocol),
        _ => {}
    }
    let code = match error {
        AppError::Plugin(PluginRejection::Rejected { code, .. }) => plugin_code(code),
        _ => code.to_owned(),
    };
    envelope(
        protocol,
        Kind::of(error, status),
        &Fields {
            code: &code,
            message: &error.client_message(),
            param: param(error),
            extras: extras(error),
            status: status.as_u16(),
        },
    )
}

struct Fields<'a> {
    status: u16,
    code: &'a str,
    message: &'a str,
    param: Option<&'a str>,
    extras: Map<String, Value>,
}

/// The JSON error body of `protocol`: OpenAI's `error` object with `code`, Anthropic's typed
/// envelope without it.
fn envelope(protocol: ErrorProtocol, kind: Kind, fields: &Fields<'_>) -> Value {
    match protocol {
        ErrorProtocol::OpenAi => {
            let mut detail = Map::from_iter([
                ("message".to_owned(), json!(fields.message)),
                ("type".to_owned(), json!(kind.openai())),
                ("param".to_owned(), json!(fields.param)),
                ("code".to_owned(), json!(fields.code)),
            ]);
            detail.extend(fields.extras.clone());
            json!({ "error": detail })
        }
        ErrorProtocol::Anthropic => json!({
            "type": "error",
            "error": {"type": kind.anthropic(), "message": fields.message},
        }),
        ErrorProtocol::Google => json!({
            "error": {
                "code": fields.status,
                "message": fields.message,
                "status": kind.google(),
            },
        }),
    }
}

fn retry_headers(headers: &mut HeaderMap, wait: Duration) {
    let millis = u64::try_from(wait.as_millis()).unwrap_or(u64::MAX);
    headers.insert(
        header::RETRY_AFTER,
        HeaderValue::from(millis.div_ceil(1_000)),
    );
    headers.insert(
        HeaderName::from_static("retry-after-ms"),
        HeaderValue::from(millis),
    );
}

/// The wait a response asks for: the error's own when it knows one, otherwise the default. A
/// limit configured as 0 never recovers by waiting, so it asks for none.
pub(crate) fn retry_wait(error: &AppError, status: StatusCode) -> Option<Duration> {
    if !matches!(
        status,
        StatusCode::TOO_MANY_REQUESTS | StatusCode::SERVICE_UNAVAILABLE
    ) {
        return None;
    }
    let known = match error {
        AppError::Admission(AdmissionFailure::RateLimited(r)) => {
            if r.limit_is_zero {
                return None;
            }
            r.retry_after.map(|a| Duration::from_secs(a.secs))
        }
        AppError::Auth(AuthError::Throttled { retry_after }) => {
            Some(Duration::from_secs(retry_after.secs))
        }
        AppError::Routing(RouterError::Unavailable(u)) => {
            Some(Duration::from_secs(u.retry_after_s)).filter(|d| !d.is_zero())
        }
        AppError::Routing(RouterError::QueueFull { retry_after_s }) => {
            Some(Duration::from_secs(*retry_after_s))
        }
        AppError::Upstream(u) | AppError::UpstreamFallbacksSkipped { error: u, .. } => {
            u.retry_after
        }
        AppError::GuardrailUnavailable { retry_after, .. } => *retry_after,
        AppError::Platform(e) => e.retry_after(),
        AppError::EdgeRateLimited { retry_after: None } => return None,
        AppError::EdgeRateLimited { retry_after } => *retry_after,
        _ => None,
    };
    Some(known.unwrap_or(DEFAULT_RETRY_AFTER))
}

/// The rate-limit headers of an admission (success) or of its rejection (429), as written on
/// the response.
pub fn ratelimit_headers(source: &RateLimitHeaders) -> HeaderMap {
    let mut headers = HeaderMap::new();
    for (name, value) in source.generic.iter().chain(&source.per_scope) {
        match (
            HeaderName::from_bytes(name.as_bytes()),
            HeaderValue::from_str(value),
        ) {
            (Ok(name), Ok(value)) => {
                headers.insert(name, value);
            }
            _ => tracing::warn!(header = %name, "a rate-limit header is not a valid HTTP header"),
        }
    }
    headers
}

pub(crate) fn log_internal(error: &AppError) {
    match error {
        AppError::Admission(AdmissionFailure::InvalidPlan(detail)) => {
            tracing::error!(code = "invalid_plan", detail = %detail, "the call plan contradicts what was admitted");
        }
        AppError::Admission(AdmissionFailure::BacklogBlocked(blocked)) => {
            tracing::warn!(detail = %blocked, "admission blocked by the billing backlog");
        }
        AppError::Internal(detail) => {
            tracing::error!(detail = %detail, "internal error");
        }
        AppError::GuardrailUnavailable { cause, .. } => {
            tracing::warn!(cause = ?cause.cause, "a fail-closed guardrail could not give a verdict");
        }
        AppError::GuardrailBind(error) if error.status() >= 500 => {
            tracing::error!(%error, "a mounted guardrail cannot be bound");
        }
        AppError::Auth(AuthError::Persistence(detail)) => {
            tracing::error!(detail = %detail, "authentication storage failed");
        }
        _ => {}
    }
}

/// The status, headers and JSON body of `error` in the dialect of `protocol`.
pub fn render(error: &AppError, protocol: ErrorProtocol) -> (StatusCode, HeaderMap, Bytes) {
    log_internal(error);
    let (status, code) = status_and_code(error);
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    if let AppError::Admission(AdmissionFailure::RateLimited(r)) = error {
        headers.extend(ratelimit_headers(&r.headers));
        headers.insert(
            HeaderName::from_static("rate_limit_type"),
            HeaderValue::from_static(r.limit_type()),
        );
        if let Some(at) = r.reset_at
            && let Ok(at) = HeaderValue::from_str(&at.to_string())
        {
            headers.insert(HeaderName::from_static("reset_at"), at);
        }
    }
    if let AppError::UpstreamFallbacksSkipped { skipped, .. } = error {
        headers.insert(
            HeaderName::from_static(FALLBACKS_SKIPPED_HEADER),
            HeaderValue::from(*skipped),
        );
    }
    if let Some(wait) = retry_wait(error, status) {
        retry_headers(&mut headers, wait);
    }
    let body = Bytes::from(body(error, protocol, status, code).to_string());
    (status, headers, body)
}
