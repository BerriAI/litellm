//! The Claude Code gateway surface (design §8.23.12, §8.23.13, §8.23.24; plan P9 Task 53).
//!
//! * `POST /v1/traces` and `POST /v1/logs` answer 410: telemetry goes straight to the user's own
//!   OpenTelemetry backend, the gateway does not ingest it (`GET /v1/traces*` is the trace read
//!   API and is not affected).
//! * `POST /claude_code_gateway/v1/{traces,logs,metrics}` authenticate as an inference caller,
//!   read the body only up to the configured cap and discard it.
//! * `/claude_code_gateway/...` carries aliases of the OAuth authorization server, `messages`,
//!   `messages/count_tokens` and `models`. An alias rewrites the path and hands the request to
//!   the canonical router, so authentication, admission and billing are the canonical ones and
//!   no pipeline is copied. Only the listed pairs exist (allowlist); `managed/settings` is not
//!   implemented because the design defines no semantics for it.

use std::net::SocketAddr;
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::extract::{ConnectInfo, Request, State};
use axum::response::Response;
use axum::routing::MethodFilter;
use axum::routing::{MethodRouter, on, post};
use futures_util::StreamExt;
use http::request::Parts;
use http::uri::PathAndQuery;
use http::{HeaderValue, StatusCode, Uri, header};
use litellm_app::error::AppError;
use litellm_app::identity::api_auth::ApiAuthentication;
use serde_json::json;
use tower::ServiceExt;

use crate::auth::credentials;
use crate::client_ip::{TrustedProxies, request_context};
use crate::error::ErrorProtocol;
use crate::inference::fail;
use crate::ops::json_response;

const TELEMETRY_ROUTE: &str = "/claude_code_gateway/v1/traces";

/// What the telemetry sink authenticates with and how much of a body it reads.
pub struct TelemetryApi<A: ApiAuthentication> {
    pub auth: Arc<A>,
    pub trusted_proxies: TrustedProxies,
    pub identity_header_names: Vec<String>,
    pub webhook_header_names: Vec<String>,
    /// Most body bytes read of one telemetry post; a larger body is refused with 413.
    pub max_body_bytes: usize,
}

/// `POST /v1/traces` and `POST /v1/logs` (410) and the three authenticated discard sinks.
pub fn telemetry_router<A>(api: TelemetryApi<A>) -> Router
where
    A: ApiAuthentication + 'static,
{
    Router::new()
        .route("/v1/traces", post(ingest_is_gone))
        .route("/v1/logs", post(ingest_is_gone))
        .route("/claude_code_gateway/v1/traces", post(discard::<A>))
        .route("/claude_code_gateway/v1/logs", post(discard::<A>))
        .route("/claude_code_gateway/v1/metrics", post(discard::<A>))
        .with_state(Arc::new(api))
}

/// The `/claude_code_gateway` aliases of `canonical`, the router that serves the whole data
/// plane (and, on an instance that has both planes, the OAuth authorization server).
pub fn alias_router(canonical: &Router) -> Router {
    Router::new()
        .route(
            "/claude_code_gateway/.well-known/oauth-authorization-server",
            forward(
                canonical,
                MethodFilter::GET,
                "/.well-known/oauth-authorization-server",
            ),
        )
        .route(
            "/claude_code_gateway/oauth/device_authorization",
            forward(canonical, MethodFilter::POST, "/oauth/device_authorization"),
        )
        .route(
            "/claude_code_gateway/oauth/token",
            forward(canonical, MethodFilter::POST, "/token"),
        )
        .route(
            "/claude_code_gateway/oauth/revoke",
            forward(canonical, MethodFilter::POST, "/revoke"),
        )
        .route(
            "/claude_code_gateway/v1/messages",
            forward(canonical, MethodFilter::POST, "/v1/messages"),
        )
        .route(
            "/claude_code_gateway/v1/messages/count_tokens",
            forward(canonical, MethodFilter::POST, "/v1/messages/count_tokens"),
        )
        .route(
            "/claude_code_gateway/v1/models",
            forward(canonical, MethodFilter::GET, "/v1/models"),
        )
}

fn forward(canonical: &Router, filter: MethodFilter, target: &'static str) -> MethodRouter {
    let canonical = canonical.clone();
    on(filter, move |request: Request| {
        let canonical = canonical.clone();
        async move { dispatch(canonical, target, request).await }
    })
}

/// Hands `request` to `canonical` as a request for `target`, keeping the query.
async fn dispatch(canonical: Router, target: &'static str, request: Request) -> Response {
    let (mut parts, body) = request.into_parts();
    let path_and_query = match parts.uri.query() {
        Some(query) => format!("{target}?{query}"),
        None => target.to_owned(),
    };
    let Some(uri) = rewritten(&parts.uri, &path_and_query) else {
        return refusal(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_uri",
            "the request target is not valid",
        );
    };
    parts.uri = uri;
    match canonical.oneshot(Request::from_parts(parts, body)).await {
        Ok(response) => response,
        Err(never) => match never {},
    }
}

fn rewritten(uri: &Uri, path_and_query: &str) -> Option<Uri> {
    let path_and_query = path_and_query.parse::<PathAndQuery>().ok()?;
    let mut parts = uri.clone().into_parts();
    parts.path_and_query = Some(path_and_query);
    Uri::from_parts(parts).ok()
}

fn refusal(status: StatusCode, kind: &str, code: &str, message: &str) -> Response {
    let body = json!({"error": {"message": message, "type": kind, "code": code}});
    let mut response = json_response(status, &body);
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}

async fn ingest_is_gone() -> Response {
    refusal(
        StatusCode::GONE,
        "invalid_request_error",
        "telemetry_ingest_removed",
        "the gateway does not ingest OpenTelemetry data: send traces and logs directly to your \
         own OpenTelemetry backend",
    )
}

async fn authenticate<A>(api: &TelemetryApi<A>, parts: &Parts) -> Result<(), AppError>
where
    A: ApiAuthentication + 'static,
{
    let creds = credentials(&parts.headers)?;
    let peer = parts
        .extensions
        .get::<ConnectInfo<SocketAddr>>()
        .map(|connected| connected.0)
        .ok_or(AppError::Internal("the peer address is not available"))?;
    let ctx = request_context(
        parts,
        peer,
        &api.trusted_proxies,
        TELEMETRY_ROUTE,
        &api.identity_header_names,
        &api.webhook_header_names,
    );
    api.auth
        .authenticate_inference(creds.as_ref(), &ctx)
        .await?;
    Ok(())
}

async fn discard<A>(State(api): State<Arc<TelemetryApi<A>>>, request: Request) -> Response
where
    A: ApiAuthentication + 'static,
{
    let (parts, body) = request.into_parts();
    if let Err(error) = authenticate(&api, &parts).await {
        return fail(&error, ErrorProtocol::OpenAi);
    }
    let too_large = || {
        fail(
            &AppError::PayloadTooLarge {
                limit_bytes: api.max_body_bytes,
            },
            ErrorProtocol::OpenAi,
        )
    };
    let declared = parts
        .headers
        .get(header::CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|text| text.parse::<usize>().ok());
    if declared.is_some_and(|length| length > api.max_body_bytes) {
        return too_large();
    }
    match drain(body, api.max_body_bytes).await {
        Drained::Within => json_response(StatusCode::OK, &json!({})),
        Drained::TooLarge => too_large(),
        Drained::Unreadable => fail(
            &AppError::InvalidRequest {
                reason: "the request body could not be read".to_owned(),
            },
            ErrorProtocol::OpenAi,
        ),
    }
}

enum Drained {
    Within,
    TooLarge,
    Unreadable,
}

/// Reads and drops `body` chunk by chunk and stops at the first byte past `cap`: nothing is kept,
/// so the memory held is one chunk whatever the sender posts.
async fn drain(body: Body, cap: usize) -> Drained {
    let mut stream = body.into_data_stream();
    let mut seen = 0usize;
    while let Some(chunk) = stream.next().await {
        let Ok(chunk) = chunk else {
            return Drained::Unreadable;
        };
        seen = seen.saturating_add(chunk.len());
        if seen > cap {
            return Drained::TooLarge;
        }
    }
    Drained::Within
}
