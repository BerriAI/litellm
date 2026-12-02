//! The platform errors (plan P9 Task 4b): one status and one code per variant, the same in the
//! OpenAI and the Anthropic error shape, with nothing of the request in the text.

use std::collections::BTreeSet;
use std::time::Duration;

use axum::http::{HeaderMap, StatusCode};
use litellm_api_http::error::{ErrorProtocol, RESERVED_CODES, render, status_and_code};
use litellm_app::error::AppError;
use litellm_app::platform::error::{PlatformError, RenderReason};
use serde_json::Value;

const QUEUE_WAIT: Duration = Duration::from_secs(3);

fn all() -> Vec<PlatformError> {
    vec![
        PlatformError::PromptRender {
            reason: RenderReason::MissingVariable,
        },
        PlatformError::PromptRender {
            reason: RenderReason::LimitExceeded,
        },
        PlatformError::PromptRender {
            reason: RenderReason::RoleMarkerInjection,
        },
        PlatformError::PromptRender {
            reason: RenderReason::Invalid,
        },
        PlatformError::PromptSourceUnavailable,
        PlatformError::PolicyUnresolvable,
        PlatformError::SmartRouteTargetForbidden,
        PlatformError::SessionStateLost,
        PlatformError::SandboxUnavailable,
        PlatformError::HarnessInstallFailed,
        PlatformError::StreamingNotSupported,
        PlatformError::PdfTooLargeForInlineExtraction,
        PlatformError::QueueFull {
            retry_after: QUEUE_WAIT,
        },
        PlatformError::NoDeploymentsWithTagRouting,
        PlatformError::NoDeploymentsWithProviderBudgetRouting { retry_after: None },
    ]
}

fn json(body: &[u8]) -> Value {
    serde_json::from_slice(body).unwrap()
}

fn header<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(name).map(|v| v.to_str().unwrap())
}

#[test]
fn every_platform_error_has_a_stable_status_and_code_in_the_openai_and_anthropic_shapes() {
    let expected: [(PlatformError, u16, &str, &str, &str); 12] = [
        (
            PlatformError::PromptRender {
                reason: RenderReason::Invalid,
            },
            400,
            "prompt_render_error",
            "invalid_request_error",
            "invalid_request_error",
        ),
        (
            PlatformError::PromptSourceUnavailable,
            502,
            "prompt_source_unavailable",
            "server_error",
            "api_error",
        ),
        (
            PlatformError::PolicyUnresolvable,
            503,
            "policy_unresolvable",
            "server_error",
            "api_error",
        ),
        (
            PlatformError::SmartRouteTargetForbidden,
            403,
            "smart_route_target_forbidden",
            "permission_error",
            "permission_error",
        ),
        (
            PlatformError::SessionStateLost,
            409,
            "session_state_lost",
            "conflict",
            "invalid_request_error",
        ),
        (
            PlatformError::SandboxUnavailable,
            503,
            "sandbox_unavailable",
            "server_error",
            "api_error",
        ),
        (
            PlatformError::HarnessInstallFailed,
            503,
            "harness_install_failed",
            "server_error",
            "api_error",
        ),
        (
            PlatformError::StreamingNotSupported,
            400,
            "streaming_not_supported",
            "invalid_request_error",
            "invalid_request_error",
        ),
        (
            PlatformError::PdfTooLargeForInlineExtraction,
            413,
            "pdf_too_large_for_inline_extraction",
            "invalid_request_error",
            "request_too_large",
        ),
        (
            PlatformError::QueueFull {
                retry_after: QUEUE_WAIT,
            },
            429,
            "queue_full",
            "rate_limit_error",
            "rate_limit_error",
        ),
        (
            PlatformError::NoDeploymentsWithTagRouting,
            400,
            "no_deployments_with_tag_routing",
            "invalid_request_error",
            "invalid_request_error",
        ),
        (
            PlatformError::NoDeploymentsWithProviderBudgetRouting { retry_after: None },
            503,
            "no_deployments_with_provider_budget_routing",
            "server_error",
            "api_error",
        ),
    ];
    for (error, status, code, openai, anthropic) in expected {
        let app = AppError::from(error.clone());
        assert_eq!(
            status_and_code(&app),
            (StatusCode::from_u16(status).unwrap(), code)
        );
        assert_eq!((error.status(), error.code()), (status, code));
        let (got, _, body) = render(&app, ErrorProtocol::OpenAi);
        let body = json(&body);
        assert_eq!(got.as_u16(), status, "{code}");
        assert_eq!(body["error"]["code"], code);
        assert_eq!(body["error"]["type"], openai, "{code}");
        let (got, _, body) = render(&app, ErrorProtocol::Anthropic);
        let body = json(&body);
        assert_eq!(got.as_u16(), status, "{code}");
        assert_eq!(body["type"], "error");
        assert_eq!(body["error"]["type"], anthropic, "{code}");
    }
}

#[test]
fn platform_error_display_and_debug_never_contain_request_content() {
    for error in all() {
        let debug = format!("{error:?}");
        assert!(!debug.contains('"'), "{debug}");
        let (_, _, body) = render(&AppError::from(error.clone()), ErrorProtocol::OpenAi);
        assert_eq!(
            json(&body)["error"]["message"],
            Value::String(error.to_string())
        );
    }
    let injected = PlatformError::PromptRender {
        reason: RenderReason::RoleMarkerInjection,
    };
    assert!(!injected.to_string().contains("System:"));
}

#[test]
fn platform_error_codes_are_unique_and_disjoint_from_existing_app_error_codes() {
    let errors = all();
    let codes: BTreeSet<&str> = errors.iter().map(PlatformError::code).collect();
    let distinct = errors
        .iter()
        .filter(|e| !matches!(e, PlatformError::PromptRender { .. }))
        .count()
        + 1;
    assert_eq!(codes.len(), distinct);
    let taken: BTreeSet<&str> = [
        "not_found",
        "internal_error",
        "invalid_request",
        "rate_limited",
        "guardrail_pipeline_blocked",
        "shutting_down",
    ]
    .into_iter()
    .collect();
    assert!(
        codes.is_disjoint(&taken),
        "{:?}",
        codes.intersection(&taken)
    );
    let unreserved: Vec<&&str> = codes
        .iter()
        .filter(|c| !RESERVED_CODES.contains(c))
        .collect();
    assert!(
        unreserved.is_empty(),
        "plugins could pose as {unreserved:?}"
    );
}

#[test]
fn queue_full_carries_retry_after() {
    let (status, headers, _) = render(
        &AppError::from(PlatformError::QueueFull {
            retry_after: QUEUE_WAIT,
        }),
        ErrorProtocol::OpenAi,
    );
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(header(&headers, "retry-after"), Some("3"));
    assert_eq!(header(&headers, "retry-after-ms"), Some("3000"));
    let budget = |wait| {
        render(
            &AppError::from(PlatformError::NoDeploymentsWithProviderBudgetRouting {
                retry_after: wait,
            }),
            ErrorProtocol::OpenAi,
        )
        .1
    };
    assert_eq!(
        header(&budget(Some(Duration::from_secs(7))), "retry-after"),
        Some("7")
    );
    assert!(budget(None).contains_key("retry-after"));
    let (_, headers, _) = render(
        &AppError::from(PlatformError::NoDeploymentsWithTagRouting),
        ErrorProtocol::OpenAi,
    );
    assert!(!headers.contains_key("retry-after"));
}
