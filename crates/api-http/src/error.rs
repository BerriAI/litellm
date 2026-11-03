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
use litellm_app::plugins::PluginRejection;
use litellm_app::router::RouterError;
use litellm_domain::admission::headers::{RateLimitHeaders, v3_scope_name};
use litellm_domain::controls::ControlError;
use litellm_domain::router::UpstreamErrorClass;
use serde_json::{Map, Value, json};

/// What a 429 or 503 without a known recovery time asks the client to wait.
const DEFAULT_RETRY_AFTER: Duration = Duration::from_secs(1);
/// 499, the status for a client that closed the connection before the answer.
const CLIENT_CLOSED_REQUEST: StatusCode = match StatusCode::from_u16(499) {
    Ok(status) => status,
    Err(_) => StatusCode::BAD_REQUEST,
};
const INTERNAL_MESSAGE: &str = "internal error";
const UNAVAILABLE_MESSAGE: &str = "the service is temporarily unavailable";
const BACKLOG_MESSAGE: &str = "the service is temporarily unable to accept this request";
const PLUGIN_CODE_MAX: usize = 64;
const PLUGIN_MESSAGE_MAX: usize = 512;
const PLUGIN_FALLBACK_CODE: &str = "plugin_rejected";
const PLUGIN_FALLBACK_MESSAGE: &str = "the request was rejected by a plugin";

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
    "invalid_plan",
];

/// The error dialect of the endpoint that was called.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorProtocol {
    OpenAi,
    Anthropic,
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
        if matches!(error, AppError::Upstream(u) if u.class == UpstreamErrorClass::Overloaded) {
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
        AppError::Auth(e) => auth(e),
        AppError::Control(_) => (StatusCode::BAD_REQUEST, "invalid_control"),
        AppError::InvalidRequest { .. } => (StatusCode::BAD_REQUEST, "invalid_request"),
        AppError::Admission(failure) => (admission_status(failure), failure.code()),
        AppError::ModelNotFound => (StatusCode::NOT_FOUND, "model_not_found"),
        AppError::ModelUnavailable { .. } => (StatusCode::SERVICE_UNAVAILABLE, "model_unavailable"),
        AppError::Routing(e) => routing(e),
        AppError::Upstream(e) => upstream(e.class),
        AppError::Plugin(e) => plugin(e),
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
        AppError::Internal(_) => (StatusCode::INTERNAL_SERVER_ERROR, "internal_error"),
    }
}

fn auth(error: &AuthError) -> (StatusCode, &'static str) {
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
        AdmissionFailure::TagNotAllowed { .. } | AdmissionFailure::PtuShareExceeded(_) => {
            StatusCode::BAD_REQUEST
        }
        AdmissionFailure::BacklogBlocked(_)
        | AdmissionFailure::ConcurrencyUnavailable
        | AdmissionFailure::RateLimiterUnavailable
        | AdmissionFailure::PersistenceUnavailable
        | AdmissionFailure::NotReady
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
    }
}

fn control_name(error: &ControlError) -> &str {
    match error {
        ControlError::Unknown { name, .. }
        | ControlError::Conflict { name }
        | ControlError::Widening { name }
        | ControlError::NotPermitted { name, .. }
        | ControlError::Rejected { name }
        | ControlError::TooLarge { name, .. }
        | ControlError::Invalid { name } => name,
    }
}

/// The request parameter the error is about (OpenAI `param`).
fn param(error: &AppError) -> Option<&str> {
    match error {
        AppError::Control(e) => Some(control_name(e)),
        AppError::Bridge(BridgeError::Unsupported { field } | BridgeError::Malformed { field }) => {
            Some(field)
        }
        AppError::Bridge(BridgeError::NGreaterThanOne) => Some("n"),
        AppError::Bridge(BridgeError::OutputCapRequired) => Some("max_tokens"),
        _ => None,
    }
}

/// The text a client may read. Variants that carry internal detail get a fixed sentence.
fn message(error: &AppError) -> String {
    match error {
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
        AppError::Upstream(e) => upstream_message(e.class).to_owned(),
        AppError::Plugin(PluginRejection::Rejected { message, .. }) => plugin_message(message),
        AppError::Plugin(PluginRejection::RequiresReauthorization { .. }) => {
            "a plugin changed fields that require a new authorization".to_owned()
        }
        AppError::InvalidRequest { reason } => reason.clone(),
        AppError::Control(_)
        | AppError::Admission(_)
        | AppError::ModelNotFound
        | AppError::Routing(_)
        | AppError::PluginAborted
        | AppError::SettlementUnavailable
        | AppError::SettlementUncertain
        | AppError::Cancelled
        | AppError::Bridge(_)
        | AppError::BridgeUnavailable { .. } => error.to_string(),
    }
}

/// Plugin text is the plugin's own, so it is bounded and stripped of control characters.
fn plugin_text(text: &str, max: usize) -> String {
    text.chars().filter(|c| !c.is_control()).take(max).collect()
}

fn plugin_code(code: &str) -> String {
    let code = plugin_text(code, PLUGIN_CODE_MAX);
    if code.is_empty() || RESERVED_CODES.contains(&code.as_str()) {
        PLUGIN_FALLBACK_CODE.to_owned()
    } else {
        code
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
        _ => Map::new(),
    }
}

fn body(error: &AppError, protocol: ErrorProtocol, status: StatusCode, code: &str) -> Value {
    let code = match error {
        AppError::Plugin(PluginRejection::Rejected { code, .. }) => plugin_code(code),
        _ => code.to_owned(),
    };
    envelope(
        protocol,
        Kind::of(error, status),
        &Fields {
            code: &code,
            message: &message(error),
            param: param(error),
            extras: extras(error),
        },
    )
}

struct Fields<'a> {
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

/// A refusal of the HTTP edge before the pipeline runs, which no [`AppError`] names: the request
/// is too large, the unauthenticated route is over its limit, or the instance is draining.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeRefusal {
    PayloadTooLarge {
        limit_bytes: usize,
    },
    /// 429; `retry_after` is when the limit frees a slot, `None` when waiting does not help.
    RateLimited {
        retry_after: Option<Duration>,
    },
    LimiterUnavailable,
    ShuttingDown,
}

impl EdgeRefusal {
    fn status_code_message(self) -> (StatusCode, &'static str, String) {
        match self {
            EdgeRefusal::PayloadTooLarge { limit_bytes } => (
                StatusCode::PAYLOAD_TOO_LARGE,
                "payload_too_large",
                format!("the request body exceeds the limit of {limit_bytes} bytes"),
            ),
            EdgeRefusal::RateLimited { .. } => (
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limited",
                "too many requests from this address".to_owned(),
            ),
            EdgeRefusal::LimiterUnavailable => (
                StatusCode::SERVICE_UNAVAILABLE,
                "rate_limiter_unavailable",
                UNAVAILABLE_MESSAGE.to_owned(),
            ),
            EdgeRefusal::ShuttingDown => (
                StatusCode::SERVICE_UNAVAILABLE,
                "shutting_down",
                "the instance is shutting down".to_owned(),
            ),
        }
    }
}

/// The status, headers and JSON body of `refusal` in the dialect of `protocol`.
pub fn render_refusal(
    refusal: EdgeRefusal,
    protocol: ErrorProtocol,
) -> (StatusCode, HeaderMap, Bytes) {
    let (status, code, text) = refusal.status_code_message();
    let mut headers = HeaderMap::new();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    match refusal {
        EdgeRefusal::RateLimited { retry_after } => {
            if let Some(wait) = retry_after {
                retry_headers(&mut headers, wait);
            }
        }
        EdgeRefusal::LimiterUnavailable | EdgeRefusal::ShuttingDown => {
            retry_headers(&mut headers, DEFAULT_RETRY_AFTER);
        }
        EdgeRefusal::PayloadTooLarge { .. } => {}
    }
    let kind = Kind::of_status(status);
    let fields = Fields {
        code,
        message: &text,
        param: None,
        extras: Map::new(),
    };
    let body = Bytes::from(envelope(protocol, kind, &fields).to_string());
    (status, headers, body)
}

/// The wait a response asks for: the error's own when it knows one, otherwise the default. A
/// limit configured as 0 never recovers by waiting, so it asks for none.
fn retry_wait(error: &AppError, status: StatusCode) -> Option<Duration> {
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
        AppError::Upstream(u) => u.retry_after,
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

fn log_internal(error: &AppError) {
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
    if let Some(wait) = retry_wait(error, status) {
        retry_headers(&mut headers, wait);
    }
    let body = Bytes::from(body(error, protocol, status, code).to_string());
    (status, headers, body)
}
