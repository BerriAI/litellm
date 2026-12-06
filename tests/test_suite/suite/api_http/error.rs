//! The protocol error mapping of `api_http::error` (design §6.5, §4.3, plan D10, Task 24): every
//! `AppError` and `AdmissionFailure` variant has a status, a code and a type per protocol; 429 and
//! 503 carry `Retry-After`; nothing internal reaches a client.

use std::time::Duration;

use axum::body::Bytes;
use axum::http::{HeaderMap, StatusCode};
use litellm_api_http::error::{ErrorProtocol, RESERVED_CODES, render, status_and_code};
use litellm_app::admission::backlog::BacklogBlocked;
use litellm_app::admission::{AdmissionFailure, RateLimitRejection};
use litellm_app::auth::AuthError;
use litellm_app::bridge::BridgeError;
use litellm_app::error::AppError;
use litellm_app::plugins::PluginRejection;
use litellm_app::router::RouterError;
use litellm_domain::admission::headers::RateLimitHeaders;
use litellm_domain::admission::priority::PtuShareExceeded;
use litellm_domain::controls::ControlError;
use litellm_domain::controls::rules::ControlRule;
use litellm_domain::cost::bound::Unboundable;
use litellm_domain::ids::ModelGroupId;
use litellm_domain::license::feature::FeatureId;
use litellm_domain::limits::{LimitScope, ScopeKind};
use litellm_domain::ratelimit::RetryAfter;
use litellm_domain::router::UpstreamErrorClass;
use litellm_domain::router::unavailable::Unavailable;
use litellm_ports::limits::LimitKind;
use litellm_ports::provider::{Protocol, UpstreamError};
use serde_json::Value;
use ulid::Ulid;

use crate::support::capture_logs;

fn scope() -> LimitScope {
    LimitScope::owner(ScopeKind::Key, "key-1")
}

fn rejection(retry: Option<u64>, limit_is_zero: bool) -> AdmissionFailure {
    AdmissionFailure::RateLimited(Box::new(RateLimitRejection {
        scope: scope(),
        kind: LimitKind::Requests,
        retry_after: retry.map(|secs| RetryAfter { secs }),
        reset_at: retry.map(|_| "2026-11-03T12:00:05Z".parse().unwrap()),
        limit_is_zero,
        headers: RateLimitHeaders {
            generic: vec![
                ("x-ratelimit-limit-requests".to_owned(), "10".to_owned()),
                ("x-ratelimit-remaining-requests".to_owned(), "0".to_owned()),
            ],
            per_scope: vec![(
                "x-ratelimit-api_key-limit-requests".to_owned(),
                "10".to_owned(),
            )],
        },
        message: "Rate limit exceeded for api_key: key-1. Limit type: requests.".to_owned(),
    }))
}

fn upstream(class: UpstreamErrorClass) -> UpstreamError {
    UpstreamError {
        class,
        status: Some(500),
        provider_code: Some("provider-secret-code".to_owned()),
        retry_after: None,
        sent: true,
    }
}

fn plugin_verdict(status: u16) -> AppError {
    AppError::Plugin(PluginRejection::Rejected {
        plugin_id: "guard".to_owned(),
        status,
        code: "blocked_by_policy".to_owned(),
        message: "the policy refused this".to_owned(),
        detail: None,
    })
}

fn json(bytes: &Bytes) -> Value {
    serde_json::from_slice(bytes).unwrap()
}

fn header<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(name).map(|v| v.to_str().unwrap())
}

struct Row {
    error: AppError,
    status: u16,
    code: &'static str,
    body_code: &'static str,
    openai: &'static str,
    anthropic: &'static str,
}

fn row(
    error: impl Into<AppError>,
    status: u16,
    code: &'static str,
    openai: &'static str,
    anthropic: &'static str,
) -> Row {
    Row {
        error: error.into(),
        status,
        code,
        body_code: code,
        openai,
        anthropic,
    }
}

fn ptu() -> PtuShareExceeded {
    PtuShareExceeded {
        estimate: 300,
        allowed: 250,
    }
}

fn control_errors() -> Vec<ControlError> {
    let name = || "temperature".to_owned();
    vec![
        ControlError::Unknown {
            name: name(),
            replacement: None,
        },
        ControlError::Conflict { name: name() },
        ControlError::Widening { name: name() },
        ControlError::NotPermitted {
            name: name(),
            rule: ControlRule::Rejected,
        },
        ControlError::Rejected { name: name() },
        ControlError::TooLarge {
            name: name(),
            max: 8,
        },
        ControlError::Invalid { name: name() },
    ]
}

fn auth_rows() -> Vec<Row> {
    vec![
        row(
            AuthError::Unauthenticated,
            401,
            "unauthenticated",
            "authentication_error",
            "authentication_error",
        ),
        row(
            AuthError::Throttled {
                retry_after: RetryAfter { secs: 30 },
            },
            429,
            "auth_throttled",
            "rate_limit_error",
            "rate_limit_error",
        ),
        row(
            AuthError::Forbidden,
            403,
            "forbidden",
            "permission_error",
            "permission_error",
        ),
        row(
            AuthError::NotReady,
            503,
            "not_ready",
            "server_error",
            "api_error",
        ),
        row(
            AuthError::Conflict,
            409,
            "already_initialized",
            "conflict",
            "invalid_request_error",
        ),
        row(
            AuthError::Validation("master key too short".to_owned()),
            400,
            "invalid_request",
            "invalid_request_error",
            "invalid_request_error",
        ),
        row(
            AuthError::Persistence("connection refused".to_owned()),
            503,
            "persistence_unavailable",
            "server_error",
            "api_error",
        ),
        row(
            AuthError::LicenseRequired {
                feature: FeatureId::SamlSso,
            },
            403,
            "license_required",
            "permission_error",
            "permission_error",
        ),
        row(
            AuthError::Unavailable,
            503,
            "auth_unavailable",
            "server_error",
            "api_error",
        ),
        row(
            AuthError::CsrfFailed,
            403,
            "csrf_failed",
            "permission_error",
            "permission_error",
        ),
    ]
}

fn admission_rows() -> Vec<Row> {
    let rate =
        |a: AdmissionFailure, code| row(a, 429, code, "rate_limit_error", "rate_limit_error");
    let forbidden =
        |a: AdmissionFailure, code| row(a, 403, code, "permission_error", "permission_error");
    let invalid = |a: AdmissionFailure, code| {
        row(
            a,
            400,
            code,
            "invalid_request_error",
            "invalid_request_error",
        )
    };
    let unavailable = |a: AdmissionFailure, code| row(a, 503, code, "server_error", "api_error");
    let billing =
        |a: AdmissionFailure, code| row(a, 402, code, "insufficient_quota", "billing_error");
    vec![
        rate(rejection(Some(5), false), "rate_limited"),
        rate(rejection(None, true), "limit_is_zero"),
        billing(
            AdmissionFailure::BudgetExceeded { scope: scope() },
            "budget_exceeded",
        ),
        billing(
            AdmissionFailure::Unboundable(Unboundable {
                unit: "tokens",
                reason: "overflow",
            }),
            "cost_unbounded",
        ),
        forbidden(AdmissionFailure::ModelNotAllowed, "model_not_allowed"),
        forbidden(AdmissionFailure::Blocked(scope()), "blocked"),
        forbidden(AdmissionFailure::Expired(scope()), "expired"),
        forbidden(AdmissionFailure::Forbidden, "forbidden"),
        forbidden(
            AdmissionFailure::EndUserCapacityExceeded,
            "end_user_capacity_exceeded",
        ),
        forbidden(
            AdmissionFailure::EndUserAutoCreateDisabled,
            "end_user_auto_create_disabled",
        ),
        invalid(
            AdmissionFailure::TagNotAllowed {
                tag: "gold".to_owned(),
            },
            "tag_not_allowed",
        ),
        invalid(
            AdmissionFailure::PtuShareExceeded(ptu()),
            "request_exceeds_ptu_share",
        ),
        unavailable(
            AdmissionFailure::BacklogBlocked(BacklogBlocked::Org),
            "billing_backlog_exceeded",
        ),
        unavailable(
            AdmissionFailure::BacklogBlocked(BacklogBlocked::OrgUnplaced),
            "billing_backlog_exceeded",
        ),
        unavailable(
            AdmissionFailure::BacklogBlocked(BacklogBlocked::Platform),
            "billing_backlog_exceeded",
        ),
        unavailable(
            AdmissionFailure::BacklogBlocked(BacklogBlocked::ContractPaused),
            "deployment_contract_paused",
        ),
        unavailable(
            AdmissionFailure::ConcurrencyUnavailable,
            "concurrency_unavailable",
        ),
        unavailable(
            AdmissionFailure::RateLimiterUnavailable,
            "ratelimit_unavailable",
        ),
        unavailable(
            AdmissionFailure::PersistenceUnavailable,
            "persistence_unavailable",
        ),
        unavailable(AdmissionFailure::NotReady, "not_ready"),
        unavailable(AdmissionFailure::Maintenance, "maintenance"),
        unavailable(AdmissionFailure::LeaseLost, "lease_lost"),
        row(
            AdmissionFailure::PreviousResponseNotFound,
            404,
            "previous_response_not_found",
            "not_found_error",
            "not_found_error",
        ),
        invalid(
            AdmissionFailure::PreviousResponseNotCompleted,
            "previous_response_not_completed",
        ),
        row(
            AdmissionFailure::BatchInputChanged,
            409,
            "batch_input_changed",
            "conflict",
            "invalid_request_error",
        ),
        row(
            AdmissionFailure::InvalidPlan("op 3 has no parent".to_owned()),
            500,
            "invalid_plan",
            "server_error",
            "api_error",
        ),
    ]
}

fn control_rows() -> Vec<Row> {
    let mut rows: Vec<Row> = control_errors()
        .into_iter()
        .map(|e| {
            row(
                e,
                400,
                "invalid_control",
                "invalid_request_error",
                "invalid_request_error",
            )
        })
        .collect();
    rows.push(row(
        ControlError::CacheControlForbidden {
            name: "cache.ttl".to_owned(),
        },
        403,
        "cache_control_forbidden",
        "permission_error",
        "permission_error",
    ));
    rows
}

fn upstream_rows() -> Vec<Row> {
    let up = |class, status, code, openai, anthropic| {
        row(upstream(class), status, code, openai, anthropic)
    };
    vec![
        up(
            UpstreamErrorClass::RateLimited,
            429,
            "upstream_rate_limited",
            "rate_limit_error",
            "rate_limit_error",
        ),
        up(
            UpstreamErrorClass::Auth,
            502,
            "upstream_auth",
            "server_error",
            "api_error",
        ),
        up(
            UpstreamErrorClass::PaymentRequired,
            502,
            "upstream_payment_required",
            "server_error",
            "api_error",
        ),
        up(
            UpstreamErrorClass::NotFound,
            404,
            "upstream_not_found",
            "not_found_error",
            "not_found_error",
        ),
        up(
            UpstreamErrorClass::Timeout,
            504,
            "upstream_timeout",
            "server_error",
            "timeout_error",
        ),
        up(
            UpstreamErrorClass::ContextWindow,
            400,
            "context_window_exceeded",
            "invalid_request_error",
            "invalid_request_error",
        ),
        up(
            UpstreamErrorClass::ContentPolicy,
            400,
            "content_policy_violation",
            "invalid_request_error",
            "invalid_request_error",
        ),
        up(
            UpstreamErrorClass::BadRequest,
            400,
            "upstream_bad_request",
            "invalid_request_error",
            "invalid_request_error",
        ),
        up(
            UpstreamErrorClass::Server,
            502,
            "upstream_server",
            "server_error",
            "api_error",
        ),
        up(
            UpstreamErrorClass::Overloaded,
            503,
            "upstream_overloaded",
            "server_error",
            "overloaded_error",
        ),
        up(
            UpstreamErrorClass::Connection,
            502,
            "upstream_connection",
            "server_error",
            "api_error",
        ),
    ]
}

fn other_rows() -> Vec<Row> {
    let bridge = |e: BridgeError, code| {
        row(
            e,
            400,
            code,
            "invalid_request_error",
            "invalid_request_error",
        )
    };
    let mut verdict = row(
        plugin_verdict(451),
        451,
        "plugin_rejected",
        "invalid_request_error",
        "invalid_request_error",
    );
    verdict.body_code = "blocked_by_policy";
    vec![
        row(
            AppError::InvalidRequest {
                reason: "bad".to_owned(),
            },
            400,
            "invalid_request",
            "invalid_request_error",
            "invalid_request_error",
        ),
        row(
            AppError::ModelNotFound,
            404,
            "model_not_found",
            "not_found_error",
            "not_found_error",
        ),
        row(
            AppError::ModelUnavailable {
                group: ModelGroupId::new(Ulid::new()),
            },
            503,
            "model_unavailable",
            "server_error",
            "api_error",
        ),
        row(
            RouterError::Unavailable(Unavailable {
                status: 429,
                retry_after_s: 3,
            }),
            429,
            "no_deployment_available",
            "rate_limit_error",
            "rate_limit_error",
        ),
        row(
            RouterError::Unavailable(Unavailable {
                status: 503,
                retry_after_s: 0,
            }),
            503,
            "no_deployment_available",
            "server_error",
            "api_error",
        ),
        row(
            RouterError::PinnedTargetUnavailable,
            409,
            "pinned_target_unavailable",
            "conflict",
            "invalid_request_error",
        ),
        row(
            RouterError::NoAuthorizedCandidate,
            403,
            "no_authorized_deployment",
            "permission_error",
            "permission_error",
        ),
        row(
            RouterError::NoDeploymentsWithTagRouting,
            400,
            "no_deployments_with_tag_routing",
            "invalid_request_error",
            "invalid_request_error",
        ),
        row(
            RouterError::NoDeploymentsWithProviderBudgetRouting,
            503,
            "no_deployments_with_provider_budget_routing",
            "server_error",
            "api_error",
        ),
        row(
            RouterError::QueueFull { retry_after_s: 2 },
            429,
            "queue_full",
            "rate_limit_error",
            "rate_limit_error",
        ),
        row(
            RouterError::InvalidPriority,
            400,
            "invalid_priority",
            "invalid_request_error",
            "invalid_request_error",
        ),
        verdict,
        row(
            PluginRejection::RequiresReauthorization {
                plugin_id: "guard".to_owned(),
            },
            403,
            "plugin_reauthorization_required",
            "permission_error",
            "permission_error",
        ),
        row(
            AppError::PluginAborted,
            503,
            "plugin_aborted",
            "server_error",
            "api_error",
        ),
        row(
            AppError::SettlementUnavailable,
            503,
            "settlement_unavailable",
            "server_error",
            "api_error",
        ),
        row(
            AppError::SettlementUncertain,
            500,
            "settlement_uncertain",
            "server_error",
            "api_error",
        ),
        row(
            AppError::Cancelled,
            499,
            "client_closed_request",
            "invalid_request_error",
            "invalid_request_error",
        ),
        row(
            AppError::BridgeUnavailable {
                from: Protocol::Messages,
                to: Protocol::Chat,
            },
            501,
            "bridge_unavailable",
            "server_error",
            "api_error",
        ),
        row(
            AppError::BridgeUnavailable {
                from: Protocol::Chat,
                to: Protocol::Messages,
            },
            501,
            "bridge_unavailable",
            "server_error",
            "api_error",
        ),
        bridge(
            BridgeError::Unsupported {
                field: "top_k".to_owned(),
            },
            "unsupported_parameter",
        ),
        bridge(BridgeError::NGreaterThanOne, "n_not_supported"),
        bridge(BridgeError::OutputCapRequired, "max_tokens_required"),
        bridge(
            BridgeError::Malformed {
                field: "tools".to_owned(),
            },
            "malformed_parameter",
        ),
        row(
            AppError::Internal("the deployment has no usable url"),
            500,
            "internal_error",
            "server_error",
            "api_error",
        ),
        row(
            AppError::PayloadTooLarge { limit_bytes: 1024 },
            413,
            "payload_too_large",
            "invalid_request_error",
            "request_too_large",
        ),
        row(
            AppError::PdfTooLargeForInlineExtraction { limit_bytes: 1024 },
            413,
            "pdf_too_large_for_inline_extraction",
            "invalid_request_error",
            "request_too_large",
        ),
        row(
            AppError::BodyTimeout,
            408,
            "request_timeout",
            "invalid_request_error",
            "invalid_request_error",
        ),
        row(
            AppError::EdgeRateLimited {
                retry_after: Some(Duration::from_secs(2)),
            },
            429,
            "rate_limited",
            "rate_limit_error",
            "rate_limit_error",
        ),
        row(
            AppError::NotFound,
            404,
            "not_found",
            "not_found_error",
            "not_found_error",
        ),
        row(
            AppError::ResourceNotReady,
            409,
            "resource_not_ready",
            "conflict",
            "invalid_request_error",
        ),
        row(
            AppError::JobNotCancellable,
            409,
            "job_not_cancellable",
            "conflict",
            "invalid_request_error",
        ),
        row(
            AppError::BackgroundRequiresStore,
            400,
            "background_requires_store",
            "invalid_request_error",
            "invalid_request_error",
        ),
        row(
            AppError::BackgroundCapacity,
            429,
            "background_capacity",
            "rate_limit_error",
            "rate_limit_error",
        ),
        row(
            AppError::UnsupportedMediaType,
            415,
            "unsupported_file_type",
            "invalid_request_error",
            "invalid_request_error",
        ),
        row(
            AppError::ConversationNotSupported,
            400,
            "conversation_not_supported",
            "invalid_request_error",
            "invalid_request_error",
        ),
        row(
            AppError::LimiterUnavailable,
            503,
            "rate_limiter_unavailable",
            "server_error",
            "api_error",
        ),
        row(
            AppError::ShuttingDown,
            503,
            "shutting_down",
            "server_error",
            "api_error",
        ),
    ]
}

/// Adding a variant to any of these enums stops this function from compiling, and so forces a
/// row (and a mapping) for it.
fn variants_are_enumerated(e: &AppError) {
    match e {
        AppError::Auth(a) => match a {
            AuthError::Unauthenticated
            | AuthError::Throttled { .. }
            | AuthError::Forbidden
            | AuthError::NotReady
            | AuthError::Conflict
            | AuthError::Validation(_)
            | AuthError::Persistence(_)
            | AuthError::LicenseRequired { .. }
            | AuthError::Unavailable
            | AuthError::CsrfFailed => {}
        },
        AppError::Control(c) => match c {
            ControlError::Unknown { .. }
            | ControlError::Conflict { .. }
            | ControlError::Widening { .. }
            | ControlError::NotPermitted { .. }
            | ControlError::Rejected { .. }
            | ControlError::CacheControlForbidden { .. }
            | ControlError::TooLarge { .. }
            | ControlError::Invalid { .. } => {}
        },
        AppError::Admission(a) => match a {
            AdmissionFailure::RateLimited(_)
            | AdmissionFailure::BudgetExceeded { .. }
            | AdmissionFailure::ModelNotAllowed
            | AdmissionFailure::Blocked(_)
            | AdmissionFailure::Expired(_)
            | AdmissionFailure::TagNotAllowed { .. }
            | AdmissionFailure::Forbidden
            | AdmissionFailure::EndUserCapacityExceeded
            | AdmissionFailure::EndUserAutoCreateDisabled
            | AdmissionFailure::PtuShareExceeded(_)
            | AdmissionFailure::BacklogBlocked(_)
            | AdmissionFailure::ConcurrencyUnavailable
            | AdmissionFailure::RateLimiterUnavailable
            | AdmissionFailure::PersistenceUnavailable
            | AdmissionFailure::NotReady
            | AdmissionFailure::Maintenance
            | AdmissionFailure::LeaseLost
            | AdmissionFailure::Unboundable(_)
            | AdmissionFailure::PreviousResponseNotFound
            | AdmissionFailure::PreviousResponseNotCompleted
            | AdmissionFailure::BatchInputChanged
            | AdmissionFailure::InvalidPlan(_) => {}
        },
        AppError::Routing(r) => match r {
            RouterError::Unavailable(_)
            | RouterError::PinnedTargetUnavailable
            | RouterError::NoAuthorizedCandidate
            | RouterError::NoDeploymentsWithTagRouting
            | RouterError::NoDeploymentsWithProviderBudgetRouting
            | RouterError::QueueFull { .. }
            | RouterError::InvalidPriority => {}
        },
        AppError::Upstream(u) | AppError::UpstreamFallbacksSkipped { error: u, .. } => {
            match u.class {
                UpstreamErrorClass::RateLimited
                | UpstreamErrorClass::Auth
                | UpstreamErrorClass::PaymentRequired
                | UpstreamErrorClass::NotFound
                | UpstreamErrorClass::Timeout
                | UpstreamErrorClass::ContextWindow
                | UpstreamErrorClass::ContentPolicy
                | UpstreamErrorClass::BadRequest
                | UpstreamErrorClass::Server
                | UpstreamErrorClass::Overloaded
                | UpstreamErrorClass::Connection => {}
            }
        }
        AppError::Plugin(p) => match p {
            PluginRejection::Rejected { .. } | PluginRejection::RequiresReauthorization { .. } => {}
        },
        AppError::Bridge(b) => match b {
            BridgeError::Unsupported { .. }
            | BridgeError::NGreaterThanOne
            | BridgeError::OutputCapRequired
            | BridgeError::Malformed { .. } => {}
        },
        AppError::InvalidRequest { .. }
        | AppError::ModelNotFound
        | AppError::NotFound
        | AppError::ResourceNotReady
        | AppError::JobNotCancellable
        | AppError::BackgroundRequiresStore
        | AppError::BackgroundCapacity
        | AppError::UnsupportedMediaType
        | AppError::ConversationNotSupported
        | AppError::ModelUnavailable { .. }
        | AppError::PluginAborted
        | AppError::SettlementUnavailable
        | AppError::SettlementUncertain
        | AppError::Cancelled
        | AppError::BridgeUnavailable { .. }
        | AppError::PayloadTooLarge { .. }
        | AppError::PdfTooLargeForInlineExtraction { .. }
        | AppError::BodyTimeout
        | AppError::EdgeRateLimited { .. }
        | AppError::LimiterUnavailable
        | AppError::ShuttingDown
        | AppError::GuardrailBlocked(_)
        | AppError::GuardrailPipelineBlocked(_)
        | AppError::GuardrailUnavailable { .. }
        | AppError::GuardrailProtocolUnsupported(_)
        | AppError::GuardrailModificationForbidden
        | AppError::GuardrailBind(_)
        | AppError::Platform(_)
        | AppError::Internal(_) => {}
    }
}

fn all_rows() -> Vec<Row> {
    [
        auth_rows(),
        admission_rows(),
        control_rows(),
        upstream_rows(),
        other_rows(),
    ]
    .into_iter()
    .flatten()
    .collect()
}

#[test]
fn every_variant_has_a_mapping() {
    let rows = all_rows();
    assert!(rows.len() > 60, "{} rows", rows.len());
    for r in &rows {
        variants_are_enumerated(&r.error);
        let label = format!("{:?}", r.error);

        let (status, code) = status_and_code(&r.error);
        assert_eq!((status.as_u16(), code), (r.status, r.code), "{label}");

        let (status, headers, body) = render(&r.error, ErrorProtocol::OpenAi);
        assert_eq!(status.as_u16(), r.status, "{label}");
        assert_eq!(header(&headers, "content-type"), Some("application/json"));
        let body = json(&body);
        assert_eq!(body["error"]["type"], r.openai, "{label}");
        assert_eq!(body["error"]["code"], r.body_code, "{label}");
        assert!(
            body["error"]["message"]
                .as_str()
                .is_some_and(|m| !m.is_empty()),
            "{label}"
        );

        let (status, headers, body) = render(&r.error, ErrorProtocol::Anthropic);
        assert_eq!(status.as_u16(), r.status, "{label}");
        assert_eq!(header(&headers, "content-type"), Some("application/json"));
        let body = json(&body);
        assert_eq!(body["type"], "error", "{label}");
        assert_eq!(body["error"]["type"], r.anthropic, "{label}");
        assert!(
            body["error"]["message"]
                .as_str()
                .is_some_and(|m| !m.is_empty()),
            "{label}"
        );
    }
}

#[test]
fn every_admission_failure_code_is_the_admission_code() {
    for r in admission_rows() {
        let AppError::Admission(failure) = &r.error else {
            panic!("not an admission row: {:?}", r.error);
        };
        assert_eq!(status_and_code(&r.error).1, failure.code(), "{failure:?}");
    }
}

#[test]
fn retry_after_headers_on_429_and_503() {
    let (status, headers, _) = render(&rejection(Some(5), false).into(), ErrorProtocol::OpenAi);
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(header(&headers, "retry-after"), Some("5"));
    assert_eq!(header(&headers, "retry-after-ms"), Some("5000"));
    assert_eq!(header(&headers, "rate_limit_type"), Some("requests"));
    assert_eq!(header(&headers, "reset_at"), Some("2026-11-03T12:00:05Z"));
    assert_eq!(header(&headers, "x-ratelimit-limit-requests"), Some("10"));
    assert_eq!(
        header(&headers, "x-ratelimit-remaining-requests"),
        Some("0")
    );
    assert_eq!(
        header(&headers, "x-ratelimit-api_key-limit-requests"),
        Some("10")
    );

    let (status, headers, _) = render(&AdmissionFailure::NotReady.into(), ErrorProtocol::Anthropic);
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(header(&headers, "retry-after"), Some("1"));
    assert_eq!(header(&headers, "retry-after-ms"), Some("1000"));

    let unavailable = RouterError::Unavailable(Unavailable {
        status: 503,
        retry_after_s: 7,
    });
    let (_, headers, _) = render(&unavailable.into(), ErrorProtocol::OpenAi);
    assert_eq!(header(&headers, "retry-after"), Some("7"));
    assert_eq!(header(&headers, "retry-after-ms"), Some("7000"));

    let throttled = AuthError::Throttled {
        retry_after: RetryAfter { secs: 30 },
    };
    let (_, headers, _) = render(&throttled.into(), ErrorProtocol::OpenAi);
    assert_eq!(header(&headers, "retry-after"), Some("30"));

    let mut limited = upstream(UpstreamErrorClass::RateLimited);
    limited.retry_after = Some(Duration::from_millis(2_500));
    let (_, headers, _) = render(&limited.into(), ErrorProtocol::OpenAi);
    assert_eq!(header(&headers, "retry-after"), Some("3"));
    assert_eq!(header(&headers, "retry-after-ms"), Some("2500"));
}

#[test]
fn the_edge_limit_asks_for_the_wait_it_knows_and_none_when_waiting_does_not_help() {
    let limited = |retry_after| AppError::EdgeRateLimited { retry_after };
    let (_, headers, _) = render(
        &limited(Some(Duration::from_millis(1_500))),
        ErrorProtocol::OpenAi,
    );
    assert_eq!(header(&headers, "retry-after"), Some("2"));
    assert_eq!(header(&headers, "retry-after-ms"), Some("1500"));
    let (status, headers, _) = render(&limited(None), ErrorProtocol::OpenAi);
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert!(!headers.contains_key("retry-after") && !headers.contains_key("retry-after-ms"));
    let (_, headers, _) = render(&AppError::ShuttingDown, ErrorProtocol::OpenAi);
    assert_eq!(header(&headers, "retry-after"), Some("1"));
}

#[test]
fn only_429_and_503_carry_retry_after_and_a_zero_limit_has_none() {
    for r in all_rows() {
        let (status, headers, _) = render(&r.error, ErrorProtocol::OpenAi);
        let waits = matches!(status.as_u16(), 429 | 503) && r.code != "limit_is_zero";
        assert_eq!(headers.contains_key("retry-after"), waits, "{:?}", r.error);
        assert_eq!(
            headers.contains_key("retry-after-ms"),
            waits,
            "{:?}",
            r.error
        );
    }
    let (status, headers, body) = render(&rejection(None, true).into(), ErrorProtocol::OpenAi);
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert!(!headers.contains_key("retry-after") && !headers.contains_key("retry-after-ms"));
    assert!(!headers.contains_key("reset_at"));
    assert_eq!(json(&body)["error"]["code"], "limit_is_zero");
}

#[test]
fn invalid_plan_is_500_and_logged() {
    let (logs, _guard) = capture_logs();
    let error = AppError::from(AdmissionFailure::InvalidPlan(
        "op 3 has no parent".to_owned(),
    ));
    let (status, _, body) = render(&error, ErrorProtocol::OpenAi);
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(json(&body)["error"]["code"], "invalid_plan");
    assert!(!String::from_utf8_lossy(&body).contains("op 3"));
    let text = logs.text();
    let line = text.lines().find(|l| l.contains("invalid_plan")).unwrap();
    assert!(
        line.contains("ERROR") && line.contains("op 3 has no parent"),
        "{text}"
    );
}

#[test]
fn internal_details_never_reach_the_client() {
    let secrets = [
        "provider-secret-code",
        "/etc/litellm/secret.toml",
        "postgres://user:hunter2@db",
        "sk-live-abc",
        "op 3 has no parent",
        "connection refused",
        "master key too short",
    ];
    let errors: Vec<AppError> = vec![
        AppError::Internal("the deployment has no usable url"),
        AdmissionFailure::InvalidPlan("postgres://user:hunter2@db op 3 has no parent".to_owned())
            .into(),
        AuthError::Persistence("connection refused /etc/litellm/secret.toml".to_owned()).into(),
        AuthError::Validation("master key too short sk-live-abc".to_owned()).into(),
        upstream(UpstreamErrorClass::Server).into(),
        upstream(UpstreamErrorClass::BadRequest).into(),
    ];
    for error in errors {
        for protocol in [ErrorProtocol::OpenAi, ErrorProtocol::Anthropic] {
            let (_, headers, body) = render(&error, protocol);
            let text = format!("{}{headers:?}", String::from_utf8_lossy(&body));
            for secret in secrets {
                assert!(!text.contains(secret), "{error:?} leaked {secret}: {text}");
            }
        }
    }
}

#[test]
fn plugin_verdicts_are_confined_to_client_and_server_error_statuses() {
    for (given, expected) in [
        (400, 400),
        (451, 451),
        (599, 599),
        (200, 500),
        (399, 500),
        (600, 500),
        (0, 500),
    ] {
        let error = plugin_verdict(given);
        assert_eq!(status_and_code(&error).0.as_u16(), expected, "{given}");
        assert_eq!(
            render(&error, ErrorProtocol::OpenAi).0.as_u16(),
            expected,
            "{given}"
        );
    }
    let body = json(&render(&plugin_verdict(451), ErrorProtocol::OpenAi).2);
    assert_eq!(body["error"]["code"], "blocked_by_policy");
    assert_eq!(body["error"]["message"], "the policy refused this");
    assert!(
        !body.to_string().contains("guard"),
        "the plugin id leaked: {body}"
    );
}

#[test]
fn bridge_unavailable_is_a_server_error_and_an_unbridgeable_request_is_a_client_error() {
    let unavailable = AppError::BridgeUnavailable {
        from: Protocol::Messages,
        to: Protocol::Chat,
    };
    let (status, _, body) = render(&unavailable, ErrorProtocol::OpenAi);
    assert!(status.is_server_error(), "{status}");
    let body = json(&body);
    assert_eq!(body["error"]["type"], "server_error");
    assert_eq!(body["error"]["code"], "bridge_unavailable");
    assert!(!unavailable.is_client_fault());

    let unbridgeable = AppError::Bridge(BridgeError::NGreaterThanOne);
    let (status, _, body) = render(&unbridgeable, ErrorProtocol::OpenAi);
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let body = json(&body);
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["param"], "n");
    assert!(unbridgeable.is_client_fault());

    for (error, param) in [
        (
            BridgeError::Unsupported {
                field: "top_k".to_owned(),
            },
            "top_k",
        ),
        (
            BridgeError::Malformed {
                field: "tools".to_owned(),
            },
            "tools",
        ),
        (BridgeError::OutputCapRequired, "max_tokens"),
    ] {
        let body = json(&render(&AppError::Bridge(error), ErrorProtocol::OpenAi).2);
        assert_eq!(body["error"]["param"], param);
    }
}

#[test]
fn an_upstream_auth_failure_is_not_the_clients_401() {
    let error = AppError::Upstream(upstream(UpstreamErrorClass::Auth));
    let (status, _, body) = render(&error, ErrorProtocol::OpenAi);
    assert_eq!(status, StatusCode::BAD_GATEWAY);
    assert_ne!(json(&body)["error"]["type"], "authentication_error");
}

#[test]
fn bodies_name_the_scope_the_feature_and_the_parameter() {
    let body = json(&render(&rejection(Some(5), false).into(), ErrorProtocol::OpenAi).2);
    assert_eq!(body["error"]["scope"]["type"], "api_key");
    assert_eq!(body["error"]["scope"]["id"], "key-1");
    assert_eq!(
        body["error"]["message"],
        "Rate limit exceeded for api_key: key-1. Limit type: requests."
    );

    let licensed = AuthError::LicenseRequired {
        feature: FeatureId::SamlSso,
    };
    let body = json(&render(&licensed.into(), ErrorProtocol::OpenAi).2);
    assert_eq!(body["error"]["feature_id"], FeatureId::SamlSso.id());

    let control = ControlError::Widening {
        name: "temperature".to_owned(),
    };
    let body = json(&render(&control.into(), ErrorProtocol::OpenAi).2);
    assert_eq!(body["error"]["param"], "temperature");

    let anthropic = json(&render(&rejection(Some(5), false).into(), ErrorProtocol::Anthropic).2);
    assert!(anthropic["error"].get("scope").is_none(), "{anthropic}");
}

#[test]
fn a_plugin_cannot_pose_as_the_gateway_or_flood_the_body() {
    let verdict = |code: &str, message: &str| {
        AppError::Plugin(PluginRejection::Rejected {
            plugin_id: "guard".to_owned(),
            status: 451,
            code: code.to_owned(),
            message: message.to_owned(),
            detail: None,
        })
    };
    let body_of = |e: AppError| json(&render(&e, ErrorProtocol::OpenAi).2);

    let spoofed = body_of(verdict("rate_limited", "no"));
    assert_eq!(spoofed["error"]["code"], "plugin_rejected");

    let long = body_of(verdict(
        &"c".repeat(100),
        &format!("line one\n\u{7}{}", "m".repeat(1_000)),
    ));
    assert_eq!(long["error"]["code"], "c".repeat(64));
    let message = long["error"]["message"].as_str().unwrap();
    assert_eq!(message.chars().count(), 512);
    assert!(message.starts_with("line one") && !message.chars().any(char::is_control));

    let blank = body_of(verdict("\n", "\t "));
    assert_eq!(blank["error"]["code"], "plugin_rejected");
    assert!(
        !blank["error"]["message"]
            .as_str()
            .unwrap()
            .trim()
            .is_empty()
    );

    let own = body_of(verdict("plugin_timeout", "plugin did not respond in time"));
    assert_eq!(own["error"]["code"], "plugin_timeout");
}

#[test]
fn every_gateway_code_is_reserved_against_plugins() {
    for r in all_rows() {
        let code = status_and_code(&r.error).1;
        assert!(RESERVED_CODES.contains(&code), "{code} is not reserved");
    }
}

#[test]
fn the_client_fault_classification_agrees_with_the_status() {
    for r in all_rows() {
        let upstream_not_caller = matches!(
            &r.error,
            AppError::Upstream(u) if matches!(
                u.class,
                UpstreamErrorClass::RateLimited | UpstreamErrorClass::NotFound
            )
        );
        let (status, _) = status_and_code(&r.error);
        assert_eq!(
            r.error.is_client_fault(),
            status.is_client_error() && !upstream_not_caller,
            "{:?} answers {status}",
            r.error
        );
    }
}

#[test]
fn a_backlog_block_does_not_describe_the_billing_state() {
    for blocked in [
        BacklogBlocked::Org,
        BacklogBlocked::OrgUnplaced,
        BacklogBlocked::Platform,
        BacklogBlocked::ContractPaused,
    ] {
        let error = AppError::from(AdmissionFailure::BacklogBlocked(blocked));
        for protocol in [ErrorProtocol::OpenAi, ErrorProtocol::Anthropic] {
            let text = String::from_utf8_lossy(&render(&error, protocol).2).to_lowercase();
            assert!(
                !text.contains("uncertain") && !text.contains("organization"),
                "{text}"
            );
        }
    }
}

#[test]
fn previous_response_errors_name_their_param_and_never_the_cause() {
    for (failure, status, code) in [
        (
            AdmissionFailure::PreviousResponseNotFound,
            404,
            "previous_response_not_found",
        ),
        (
            AdmissionFailure::PreviousResponseNotCompleted,
            400,
            "previous_response_not_completed",
        ),
    ] {
        let (got, _, body) = render(&AppError::Admission(failure), ErrorProtocol::OpenAi);
        assert_eq!(got.as_u16(), status);
        let body: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["error"]["code"], code);
        assert_eq!(body["error"]["param"], "previous_response_id");
    }
}

#[test]
fn p4_error_mappings_match_6_5_table() {
    let table = [
        (
            AppError::ResourceNotReady,
            409,
            "resource_not_ready",
            "conflict",
        ),
        (
            AppError::JobNotCancellable,
            409,
            "job_not_cancellable",
            "conflict",
        ),
        (
            AppError::BackgroundRequiresStore,
            400,
            "background_requires_store",
            "invalid_request_error",
        ),
        (
            AppError::BackgroundCapacity,
            429,
            "background_capacity",
            "rate_limit_error",
        ),
        (
            AppError::UnsupportedMediaType,
            415,
            "unsupported_file_type",
            "invalid_request_error",
        ),
        (AppError::NotFound, 404, "not_found", "not_found_error"),
        (
            AppError::ConversationNotSupported,
            400,
            "conversation_not_supported",
            "invalid_request_error",
        ),
    ];
    for (error, status, code, openai) in table {
        let (got, got_code) = status_and_code(&error);
        assert_eq!((got.as_u16(), got_code), (status, code), "{error:?}");
        assert!(
            RESERVED_CODES.contains(&code),
            "{code} can be posed as by a plugin"
        );
        let (_, _, body) = render(&error, ErrorProtocol::OpenAi);
        let body = json(&body);
        assert_eq!(body["error"]["type"], openai, "{error:?}");
        assert_eq!(body["error"]["code"], code, "{error:?}");
    }
}

/// User ruling 2026-12-06 (ruling 97): when every fallback left was skipped because its output
/// capacity is below the client's cap, the caller gets the original upstream error (same status
/// and code) plus how many were skipped, in a header and in the error body.
#[test]
fn an_upstream_error_after_skipped_fallbacks_says_how_many_were_skipped() {
    let plain = AppError::Upstream(upstream(UpstreamErrorClass::Server));
    let skipped = AppError::UpstreamFallbacksSkipped {
        error: upstream(UpstreamErrorClass::Server),
        skipped: 2,
    };
    assert_eq!(status_and_code(&skipped), status_and_code(&plain));
    let (status, headers, body) = render(&skipped, ErrorProtocol::OpenAi);
    assert_eq!(status, render(&plain, ErrorProtocol::OpenAi).0);
    assert_eq!(
        header(&headers, "x-litellm-fallbacks-skipped-for-capacity"),
        Some("2")
    );
    let body = json(&body);
    assert_eq!(body["error"]["fallbacks_skipped_for_capacity"], 2, "{body}");
    let (_, plain_headers, _) = render(&plain, ErrorProtocol::OpenAi);
    assert!(!plain_headers.contains_key("x-litellm-fallbacks-skipped-for-capacity"));
}
